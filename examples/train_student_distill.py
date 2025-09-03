import argparse
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from omegaconf import OmegaConf

from models.locate_3d import Locate3D
from models.student_locate3d import StudentLocate3D
from locate3d_data.locate3d_dataset import Locate3DDataset
from models.model_utils.uncertainty import combined_bbox_nll


def xyzxyz_to_center_dims(xyzxyz: torch.Tensor):
    # xyzxyz: (..., 6) as (x1,y1,z1,x2,y2,z2)
    x1, y1, z1, x2, y2, z2 = torch.split(xyzxyz, 1, dim=-1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    cz = (z1 + z2) * 0.5
    w = (x2 - x1).abs()
    h = (y2 - y1).abs()
    d = (z2 - z1).abs()
    center = torch.cat([cx, cy, cz], dim=-1)
    dims = torch.cat([w, h, d], dim=-1)
    return center, dims


def build_dataloaders(args):
    ds = Locate3DDataset(
        annotations_fpath=args.annotations,
        return_featurized_pointcloud=True,
        scannet_data_dir=args.scannet_dir,
        scannetpp_data_dir=args.scannetpp_dir,
        arkitscenes_data_dir=args.arkit_dir,
        cache_path=args.cache,
    )
    return DataLoader(ds, batch_size=1, shuffle=True)


def distill_step(teacher: Locate3D, student: StudentLocate3D, batch, cfg, device):
    scene = batch["featurized_sensor_pointcloud"]
    text = batch["lang_data"]["text_caption"]

    # Teacher forward (no grad)
    with torch.no_grad():
        t_out = teacher.forward(scene, text)
        t_logits = t_out["pred_logits"]  # (B, Q, T)
        t_masks = t_out["pred_masks"]    # (B, Q, N)
        t_boxes = t_out["pred_boxes"]    # (B, Q, 6) xyzxyz

    # Student forward
    s_out = student.forward(scene, text)
    s_logits = s_out["pred_logits"]
    s_masks = s_out["pred_masks"]
    s_box_params = s_out["pred_box_params"]

    # Bbox distillation: use teacher mean boxes as targets
    t_center, t_dims = xyzxyz_to_center_dims(t_boxes)
    loss_bbox_nll = combined_bbox_nll(
        s_box_params["mu_center"],
        s_box_params["logvar_center"],
        s_box_params["mu_dims"],
        s_box_params["logvar_dims"],
        t_center.detach(),
        t_dims.detach(),
        center_weight=1.0,
        dims_weight=0.5,
    )

    # Mask distillation (BCE with logits); detach teacher
    loss_mask = F.binary_cross_entropy_with_logits(
        s_masks, t_masks.detach(), reduction="mean"
    )

    # Logit distillation (KL-div). Use temperature
    T = getattr(args, "logit_temperature", 2.0)
    t_prob = F.softmax(t_logits / T, dim=-1)
    s_logprob = F.log_softmax(s_logits / T, dim=-1)
    loss_kd = F.kl_div(s_logprob, t_prob.detach(), reduction="batchmean") * (T * T)

    loss = loss_bbox_nll + 0.5 * loss_mask + 0.1 * loss_kd
    return loss, {
        "loss": loss.item(),
        "bbox_nll": float(loss_bbox_nll.item()),
        "mask": float(loss_mask.item()),
        "logit_kd": float(loss_kd.item()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="config/locate_3d.yaml")
    parser.add_argument("--teacher_ckpt", type=str, required=False, help="Path to teacher ckpt")
    parser.add_argument("--annotations", default="locate3d_data/dataset/train.json")
    parser.add_argument("--scannet_dir", default="[scannet_dir]")
    parser.add_argument("--scannetpp_dir", default="[scannetpp_dir]")
    parser.add_argument("--arkit_dir", default="[arkit_dir]")
    parser.add_argument("--cache", default="cache")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--logit_temperature", type=float, default=2.0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = OmegaConf.load(args.cfg)

    teacher = Locate3D(deepcopy(cfg)).to(device)
    student = StudentLocate3D(deepcopy(cfg)).to(device)

    # Freeze teacher
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # Optionally load teacher weights
    if args.teacher_ckpt:
        try:
            teacher.load_from_checkpoint(args.teacher_ckpt)
        except Exception as e:
            print(f"Warning: failed to load teacher ckpt: {e}")

    # Optimizer
    optim = torch.optim.AdamW(student.parameters(), lr=args.lr)

    loader = build_dataloaders(args)
    student.train()
    for epoch in range(args.epochs):
        for i, batch in enumerate(loader):
            loss, logs = distill_step(teacher, student, batch, cfg, device)
            optim.zero_grad()
            loss.backward()
            optim.step()

            if i % 10 == 0:
                print({"epoch": epoch, "step": i, **logs})

    # Save student weights
    out_ckpt = "student_locate3d_distilled.pt"
    try:
        torch.save({"state_dict": student.state_dict(), "cfg": cfg}, out_ckpt)
        print({"msg": "Saved student checkpoint", "path": out_ckpt})
    except Exception as e:
        print(f"Warning: failed to save checkpoint: {e}")

    print("Finished distillation run.")


if __name__ == "__main__":
    main()
