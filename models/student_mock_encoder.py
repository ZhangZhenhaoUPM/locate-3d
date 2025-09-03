import torch
import torch.nn as nn


class MockEncoder3D(nn.Module):
    """
    Lightweight stand-in for Encoder3DJEPA for dry-runs.
    Generates synthetic per-point features and passes through input points if provided.
    """

    def __init__(self, out_feat_dim: int = 256, num_points: int = 512):
        super().__init__()
        self.out_feat_dim = out_feat_dim
        self.num_points = num_points
        self.lin = nn.Linear(out_feat_dim, out_feat_dim)

    def forward(self, featurized_scene_dict):
        # If caller provides points, keep them; else synthesize a cube pointcloud
        device = self.lin.weight.device
        if featurized_scene_dict and "points" in featurized_scene_dict:
            points = featurized_scene_dict["points"].to(device)
            if points.dim() == 2:
                pass
            elif points.dim() == 3:
                points = points[0]
            else:
                points = torch.randn(self.num_points, 3, device=device)
            num_points = points.shape[0]
        else:
            points = torch.rand(self.num_points, 3, device=device) * 2 - 1
            num_points = self.num_points

        feats = torch.randn(num_points, self.out_feat_dim, device=device)
        feats = self.lin(feats)

        return {
            "features": feats,
            "points": points,
        }
