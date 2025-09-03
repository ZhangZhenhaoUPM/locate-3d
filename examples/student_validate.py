import argparse
from copy import deepcopy

import torch
try:
    from omegaconf import OmegaConf  # type: ignore
except Exception:
    OmegaConf = None

from models.student_locate3d import StudentLocate3D
from examples.student_config import load_run_cfg
from models.model_utils.student_iou3d import iou3d_axis_aligned


def gt_to_xyzxyz(gt_boxes_tensor: torch.Tensor) -> torch.Tensor:
    mins = gt_boxes_tensor[:, :, 0]
    maxs = gt_boxes_tensor[:, :, 1]
    return torch.cat([mins, maxs], dim=-1)


def pick_best_query(pred_logits: torch.Tensor) -> int:
    score = pred_logits.sigmoid().mean(dim=-1)
    best = score.argmax(dim=-1)
    return best.item(), score[0, best].item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="config/locate_3d.yaml")
    parser.add_argument("--student_ckpt", default="student_locate3d_distilled.pt")
    parser.add_argument("--run_cfg", default=None)
    parser.add_argument("--annotations", default="locate3d_data/dataset/val.json")
    parser.add_argument("--scannet_dir", default="[scannet_dir]")
    parser.add_argument("--scannetpp_dir", default="[scannetpp_dir]")
    parser.add_argument("--arkit_dir", default="[arkit_dir]")
    parser.add_argument("--cache", default="cache")
    parser.add_argument("--dataset", choices=["locate3d","rh2"], default="locate3d")
    parser.add_argument("--rh2_db", default="rh2/rh.db")
    parser.add_argument("--rh2_root", default="rh2_files")
    parser.add_argument("--limit", type=int, default=20)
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
    except Exception as e:
        print(f"Warning: could not load ckpt: {e}")

    model.eval()
    total_iou = 0.0
    count = 0

    for i in range(min(args.limit, len(ds))):
        sample = ds[i]
        out = model.forward(sample["featurized_sensor_pointcloud"], sample["lang_data"]["text_caption"])
        best_idx, sem = pick_best_query(out["pred_logits"]) 
        pred_box = out["pred_boxes_mean"][0, best_idx]
        gt_boxes = sample["lang_data"].get("gt_boxes")
        if gt_boxes is None:
            continue
        gt_xyzxyz = gt_to_xyzxyz(gt_boxes)
        gt_target = gt_xyzxyz[0]
        iou = iou3d_axis_aligned(pred_box.unsqueeze(0), gt_target.unsqueeze(0)).item()
        total_iou += iou
        count += 1

    if count > 0:
        print({"samples": count, "mIoU": round(total_iou / count, 4)})
    else:
        print("No GT available to compute IoU.")


if __name__ == "__main__":
    main()
