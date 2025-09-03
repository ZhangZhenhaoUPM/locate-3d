import argparse
from copy import deepcopy

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from locate3d_data.locate3d_dataset import Locate3DDataset
from models.student_locate3d import StudentLocate3D
from models.model_utils.iou3d import xyzxyz_to_center_dims, center_dims_to_xyzxyz, iou3d_axis_aligned
from models.model_utils.pf import ParticleFilter3D, PFParams


def pick_best_query(pred_logits: torch.Tensor) -> int:
    """
    Pick the best query index from text alignment logits.
    Simple heuristic: take the query with highest mean sigmoid over tokens.
    pred_logits: (B, Q, T)
    """
    score = pred_logits.sigmoid().mean(dim=-1)  # (B, Q)
    best = score.argmax(dim=-1)
    return best.item(), score[0, best].item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="config/locate_3d.yaml")
    parser.add_argument("--annotations", default="locate3d_data/dataset/val.json")
    parser.add_argument("--scannet_dir", default="[scannet_dir]")
    parser.add_argument("--scannetpp_dir", default="[scannetpp_dir]")
    parser.add_argument("--arkit_dir", default="[arkit_dir]")
    parser.add_argument("--cache", default="cache")
    parser.add_argument("--num_particles", type=int, default=256)
    parser.add_argument("--strategy", choices=["A", "B"], default="B")
    parser.add_argument("--beta_iou", type=float, default=5.0)
    parser.add_argument("--lambda_sem", type=float, default=0.3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = OmegaConf.load(args.cfg)

    # Build dataset and model
    ds = Locate3DDataset(
        annotations_fpath=args.annotations,
        return_featurized_pointcloud=True,
        scannet_data_dir=args.scannet_dir,
        scannetpp_data_dir=args.scannetpp_dir,
        arkitscenes_data_dir=args.arkit_dir,
        cache_path=args.cache,
    )
    model = StudentLocate3D(deepcopy(cfg))  # assumes weights already trained/loaded
    model.eval()

    # Take a single sample
    sample = ds[0]
    scene = sample["featurized_sensor_pointcloud"]
    text = sample["lang_data"]["text_caption"]

    with torch.no_grad():
        out = model.forward(scene, text)
        best_idx, sem_score = pick_best_query(out["pred_logits"])  # semantic confidence proxy
        det_box = out["pred_boxes_mean"][0, best_idx]  # xyzxyz
        det_center, det_dims = xyzxyz_to_center_dims(det_box.unsqueeze(0))
        det_center = det_center.squeeze(0)
        det_dims = det_dims.squeeze(0)

    # Init PF around detection mean
    pf = ParticleFilter3D(
        det_center, det_dims,
        PFParams(
            num_particles=args.num_particles,
            strategy=args.strategy,
            beta_iou=args.beta_iou,
            lambda_sem=args.lambda_sem,
        ),
    )

    # Simulate one predict-update cycle
    pf.predict()
    pf.update(det_box, sem_score)
    ess = pf.effective_sample_size().item()
    est_center, est_dims = pf.estimate()
    est_box = center_dims_to_xyzxyz(est_center.unsqueeze(0), est_dims.unsqueeze(0)).squeeze(0)

    iou_after = iou3d_axis_aligned(det_box.unsqueeze(0), est_box.unsqueeze(0)).item()

    print({
        "best_query": best_idx,
        "semantic_score": round(float(sem_score), 4),
        "ESS": round(ess, 2),
        "IoU(det, PF_est)": round(iou_after, 4),
        "est_center": est_center.tolist(),
        "est_dims": est_dims.tolist(),
    })


if __name__ == "__main__":
    main()

