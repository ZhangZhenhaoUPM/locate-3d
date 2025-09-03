import math
import yaml
import torch


def euler_zyx_to_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> torch.Tensor:
    """Z(yaw) -> Y(pitch) -> X(roll) degrees to 3x3 rotation matrix."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    roll = math.radians(roll_deg)

    cz, sz = math.cos(yaw), math.sin(yaw)
    cy, sy = math.cos(pitch), math.sin(pitch)
    cx, sx = math.cos(roll), math.sin(roll)

    Rz = torch.tensor([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    Ry = torch.tensor([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=torch.float32)
    Rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=torch.float32)
    R = Rz @ Ry @ Rx
    return R


class RH2Calibration:
    def __init__(self, cfg_path: str):
        with open(cfg_path, 'r') as f:
            self.cfg = yaml.safe_load(f) or {}

    def get_intrinsics(self):
        intr = self.cfg.get('intrinsics', {})
        W = int(intr.get('width', 320))
        H = int(intr.get('height', 240))
        fx = float(intr.get('fx'))
        fy = float(intr.get('fy'))
        cx = float(intr.get('cx'))
        cy = float(intr.get('cy'))
        K = torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=torch.float32)
        return K, W, H

    def get_extrinsics(self, home_name: str, sensor_name: str) -> torch.Tensor:
        ex = self.cfg.get('extrinsics', {})
        group = 'sarmis' if 'sarmis' in (home_name or '').lower() else 'others'
        mp = ex.get(group, {})
        p = mp.get(sensor_name)
        if p is None:
            # fallback to RGBD_1 mapping
            p = next(iter(mp.values()))
        tx = float(p.get('pose_x', 0.0))
        ty = float(p.get('pose_y', 0.0))
        tz = float(p.get('pose_z', 0.0))
        yaw = float(p.get('yaw', 0.0))
        pitch = float(p.get('pitch', 0.0))
        roll = float(p.get('roll', 0.0))
        R = euler_zyx_to_matrix(yaw, pitch, roll)
        T = torch.eye(4, dtype=torch.float32)
        T[:3, :3] = R
        T[:3, 3] = torch.tensor([tx, ty, tz], dtype=torch.float32)
        return T

