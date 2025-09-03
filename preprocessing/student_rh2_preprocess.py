import argparse
import os
import torch
import numpy as np

from locate3d_data.robotathome2_dataset import RobotAtHome2Dataset
from models.model_utils.student_harmonic import HarmonicEmbedding
from preprocessing.student_rh2_calib import RH2Calibration


def build_simple_features(points: torch.Tensor, rgb: torch.Tensor, clip_dim: int = 768, dino_dim: int = 768):
    # Minimal RGB harmonic embedding -> linear projection
    he = HarmonicEmbedding(n_harmonic_functions=16, append_original=True)
    with torch.no_grad():
        rgb = torch.clamp(rgb, 0.0, 1.0)
        emb = he(rgb)
    # Two linear maps (random fixed) for demo; you can replace with real CLIP/DINO extraction
    # Here we use a deterministic projection via a fixed random seed
    torch.manual_seed(42)
    Wc = torch.randn(emb.shape[-1], clip_dim) / np.sqrt(emb.shape[-1])
    Wd = torch.randn(emb.shape[-1], dino_dim) / np.sqrt(emb.shape[-1])
    features_clip = emb @ Wc
    features_dino = emb @ Wd
    return features_clip.float(), features_dino.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rh2_db', default='rh2/rh.db')
    ap.add_argument('--rh2_root', default='rh2_files')
    ap.add_argument('--homes', nargs='*', default=['alma'])
    ap.add_argument('--rooms_per_home', type=int, default=1)
    ap.add_argument('--cache_path', default='cache')
    ap.add_argument('--max_points', type=int, default=50000)
    ap.add_argument('--camera_cfg', default='locate-3d/config/student_rh2_camera.yaml')
    ap.add_argument('--clip_dim', type=int, default=768)
    ap.add_argument('--dino_dim', type=int, default=768)
    args = ap.parse_args()

    ds = RobotAtHome2Dataset(
        rh2_db_path=args.rh2_db,
        rh2_files_root=args.rh2_root,
        split='train',
        homes=args.homes,
        rooms_per_home=args.rooms_per_home,
        max_points_per_scene=args.max_points,
    )
    calib = RH2Calibration(args.camera_cfg)
    K, W, H = calib.get_intrinsics()
    out_dir = os.path.join(args.cache_path, 'RH2')
    os.makedirs(out_dir, exist_ok=True)

    for i in range(len(ds)):
        sample = ds[i]
        scene_name = sample['scene_name']
        # Re-read scene txt to also get rgb (if present); otherwise synthesize rgb from coordinates for demo
        # For now, use zeros rgb as placeholder; adapt to your RGB source if available.
        points = sample['featurized_sensor_pointcloud']['points']  # [N,3]
        N = points.shape[0]
        rgb = torch.ones(N, 3) * 0.5  # placeholder mid-gray; replace with actual color if available
        fclip, fdino = build_simple_features(points, rgb, clip_dim=args.clip_dim, dino_dim=args.dino_dim)

        out = {
            'points': points,
            'rgb': rgb,
            'features_clip': fclip,
            'features_dino': fdino,
            'K': K,
        }
        out_path = os.path.join(out_dir, f'{scene_name}.pt')
        torch.save(out, out_path)
        print({'saved': out_path, 'N': int(N)})


if __name__ == '__main__':
    main()
