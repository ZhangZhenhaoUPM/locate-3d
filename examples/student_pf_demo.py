import argparse
from copy import deepcopy

import torch
import torch.nn.functional as F
try:
    from omegaconf import OmegaConf  # type: ignore
except Exception:
    OmegaConf = None

from models.student_locate3d import StudentLocate3D
from models.model_utils.student_iou3d import xyzxyz_to_center_dims, center_dims_to_xyzxyz, iou3d_axis_aligned
from models.model_utils.student_pf import ParticleFilter3D, PFParams
from examples.student_config import load_run_cfg
from examples.student_mock_data import MockDataset


def pick_best_query(pred_logits: torch.Tensor) -> int:
    score = pred_logits.sigmoid().mean(dim=-1)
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
    parser.add_argument("--student_ckpt", type=str, default="student_locate3d_distilled.pt")
    parser.add_argument("--run_cfg", default=None)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--dataset", choices=["locate3d","rh2","mock"], default="mock")
    parser.add_argument("--rh2_db", default="rh2/rh.db")
    parser.add_argument("--rh2_root", default="rh2_files")
    args = parser.parse_args()
    if args.run_cfg:
        run = load_run_cfg(args.run_cfg)
        for k, v in run.items():
            if hasattr(args, k):
                setattr(args, k, v)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if OmegaConf is not None:
        cfg = OmegaConf.load(args.cfg)
    else:
        cfg = {"encoder": {"mock": True, "mock_num_points": 256}, "decoder": {"d_model": 256, "input_feat_dim": 256, "num_queries": 64, "num_decoder_layers": 2, "transformer_n_heads": 8, "transformer_dim_feedforward": 1024, "transformer_dropout": 0.1, "transformer_max_drop_path": 0.0, "transformer_use_checkpointing": False, "freeze_text_encoder": True, "text_encoder": "mock"}}

    if args.dataset == "rh2":
        from locate3d_data.robotathome2_dataset import RobotAtHome2Dataset
        ds = RobotAtHome2Dataset(
            rh2_db_path=args.rh2_db,
            rh2_files_root=args.rh2_root,
            split="val",
        )
    elif args.mock:
        ds = MockDataset(length=1)
        if isinstance(cfg, dict):
            cfg.setdefault("encoder", {}).update({"mock": True})
            cfg.setdefault("decoder", {}).update({"text_encoder": "mock"})
        else:
            cfg.encoder.mock = True
            cfg.decoder.text_encoder = "mock"
    else:
        from locate3d_data.locate3d_dataset import Locate3DDataset
        ds = Locate3DDataset(
            annotations_fpath=args.annotations,
            return_featurized_pointcloud=True,
            scannet_data_dir=args.scannet_dir,
            scannetpp_data_dir=args.scannetpp_dir,
            arkitscenes_data_dir=args.arkit_dir,
            cache_path=args.cache,
        )
    model = StudentLocate3D(deepcopy(cfg))
    try:
        model.load_from_checkpoint(args.student_ckpt)
        print({"msg": "Loaded student checkpoint", "path": args.student_ckpt})
    except Exception as e:
        print(f"Warning: could not load student ckpt: {e}")
    model.eval()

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

    pf = ParticleFilter3D(
        det_center, det_dims,
        PFParams(num_particles=args.num_particles, strategy=args.strategy, beta_iou=args.beta_iou, lambda_sem=args.lambda_sem),
    )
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
