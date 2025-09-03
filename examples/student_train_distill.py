import argparse
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    from omegaconf import OmegaConf  # type: ignore
except Exception:  # pragma: no cover
    OmegaConf = None

from models.student_locate3d import StudentLocate3D
from examples.student_config import load_run_cfg
from models.model_utils.student_uncertainty import combined_bbox_nll
from examples.student_mock_data import MockDataset


def xyzxyz_to_center_dims(xyzxyz: torch.Tensor):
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
    if args.mock:
        ds = MockDataset(length=32)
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
    return DataLoader(ds, batch_size=1, shuffle=True)


def distill_step(teacher: torch.nn.Module, student: torch.nn.Module, batch, cfg, device, temperature: float = 2.0):
    scene = batch["featurized_sensor_pointcloud"]
    text = batch["lang_data"]["text_caption"]

    with torch.no_grad():
        t_out = teacher.forward(scene, text)
        t_logits = t_out["pred_logits"]
        t_masks = t_out["pred_masks"]
        t_boxes = t_out.get("pred_boxes") or t_out.get("pred_boxes_mean")

    s_out = student.forward(scene, text)
    s_logits = s_out["pred_logits"]
    s_masks = s_out["pred_masks"]
    s_box_params = s_out["pred_box_params"]

    t_center, t_dims = xyzxyz_to_center_dims(t_boxes)
    loss_bbox_nll = combined_bbox_nll(
        s_box_params["mu_center"], s_box_params["logvar_center"],
        s_box_params["mu_dims"], s_box_params["logvar_dims"],
        t_center.detach(), t_dims.detach(), center_weight=1.0, dims_weight=0.5,
    )

    loss_mask = F.binary_cross_entropy_with_logits(s_masks, t_masks.detach(), reduction="mean")
    T = float(temperature)
    t_prob = F.softmax(t_logits / T, dim=-1)
    s_logprob = F.log_softmax(s_logits / T, dim=-1)
    loss_kd = F.kl_div(s_logprob, t_prob.detach(), reduction="batchmean") * (T * T)

    loss = loss_bbox_nll + 0.5 * loss_mask + 0.1 * loss_kd
    return loss, {"loss": float(loss.item()), "bbox_nll": float(loss_bbox_nll.item()), "mask": float(loss_mask.item()), "logit_kd": float(loss_kd.item())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="config/locate_3d.yaml")
    parser.add_argument("--run_cfg", default=None, help="YAML/JSON run config for dataset + hyperparams")
    parser.add_argument("--teacher_ckpt", type=str, required=False)
    parser.add_argument("--annotations", default="locate3d_data/dataset/train.json")
    parser.add_argument("--scannet_dir", default="[scannet_dir]")
    parser.add_argument("--scannetpp_dir", default="[scannetpp_dir]")
    parser.add_argument("--arkit_dir", default="[arkit_dir]")
    parser.add_argument("--cache", default="cache")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--logit_temperature", type=float, default=2.0)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--dataset", choices=["locate3d","rh2","mock"], default="locate3d")
    parser.add_argument("--rh2_db", default="rh2/rh.db")
    parser.add_argument("--rh2_root", default="rh2_files")
    parser.add_argument("--rh2_homes", nargs='*', default=None)
    parser.add_argument("--rh2_rooms_per_home", type=int, default=1)
    args = parser.parse_args()
    # Merge run_cfg if provided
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

    # Force mock encoder/text for RH2 plan A
    if args.dataset == "rh2":
        if OmegaConf is not None and not isinstance(cfg, dict):
            cfg.encoder.mock = True
            cfg.decoder.text_encoder = "mock"
        else:
            cfg.setdefault("encoder", {}).update({"mock": True})
            cfg.setdefault("decoder", {}).update({"text_encoder": "mock"})

    if args.mock or args.dataset in ("mock", "rh2"):
        if OmegaConf is not None:
            cfg = OmegaConf.load(args.cfg)
        if isinstance(cfg, dict):
            cfg.setdefault("encoder", {}).update({"mock": True})
            cfg.setdefault("decoder", {}).update({"text_encoder": "mock"})
            cfg["decoder"]["num_decoder_layers"] = max(2, int(cfg["decoder"].get("num_decoder_layers", 2)))
        else:
            cfg.encoder.mock = True
            cfg.decoder.text_encoder = "mock"
            cfg.decoder.num_decoder_layers = max(2, int(getattr(cfg.decoder, "num_decoder_layers", 2)))
        teacher = StudentLocate3D(deepcopy(cfg)).to(device)
        student = StudentLocate3D(deepcopy(cfg)).to(device)
    else:
        from models.locate_3d import Locate3D  # type: ignore
        teacher = Locate3D(deepcopy(cfg)).to(device)
        student = StudentLocate3D(deepcopy(cfg)).to(device)

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    if args.teacher_ckpt and not (args.mock or args.dataset in ("mock", "rh2")):
        try:
            teacher.load_from_checkpoint(args.teacher_ckpt)
        except Exception as e:
            print(f"Warning: failed to load teacher ckpt: {e}")

    optim = torch.optim.AdamW(student.parameters(), lr=args.lr)

    if args.dataset == "rh2":
        from locate3d_data.robotathome2_dataset import RobotAtHome2Dataset
        ds = RobotAtHome2Dataset(
            rh2_db_path=args.rh2_db,
            rh2_files_root=args.rh2_root,
            split="train",
            homes=args.rh2_homes,
            rooms_per_home=args.rh2_rooms_per_home,
            return_featurized_pointcloud=True,
            cache_path=args.cache,
        )
        loader = DataLoader(ds, batch_size=1, shuffle=True)
    else:
        loader = build_dataloaders(args)
    student.train()
    for epoch in range(args.epochs):
        for i, batch in enumerate(loader):
            loss, logs = distill_step(teacher, student, batch, cfg, device, temperature=args.logit_temperature)
            optim.zero_grad()
            loss.backward()
            optim.step()
            if i % 10 == 0:
                print({"epoch": epoch, "step": i, **logs})

    out_ckpt = "student_locate3d_distilled.pt"
    try:
        torch.save({"state_dict": student.state_dict(), "cfg": cfg}, out_ckpt)
        print({"msg": "Saved student checkpoint", "path": out_ckpt})
    except Exception as e:
        print(f"Warning: failed to save checkpoint: {e}")
    print("Finished distillation run.")


if __name__ == "__main__":
    main()
