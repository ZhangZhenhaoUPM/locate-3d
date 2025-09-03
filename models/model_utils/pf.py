import torch
from dataclasses import dataclass
from typing import Optional

from .iou3d import center_dims_to_xyzxyz, iou3d_axis_aligned


@dataclass
class PFParams:
    num_particles: int = 256
    process_std_center: float = 0.05  # meters
    process_std_dims: float = 0.01
    strategy: str = "A"  # "A" direct IoU weighting, "B" exp(beta * IoU)
    beta_iou: float = 5.0
    lambda_sem: float = 0.3  # semantic influence strength in [0,1]


class ParticleFilter3D:
    """
    Minimal PF over axis-aligned (cx,cy,cz,w,h,d) with observation as a single axis-aligned box
    (mean) plus a semantic score in [0,1].
    """

    def __init__(self, center: torch.Tensor, dims: torch.Tensor, params: PFParams):
        device = center.device
        N = params.num_particles
        self.params = params

        self.center = center.unsqueeze(0).repeat(N, 1) + torch.randn(N, 3, device=device) * params.process_std_center
        self.dims = dims.unsqueeze(0).repeat(N, 1) + torch.randn(N, 3, device=device) * params.process_std_dims
        self.dims = self.dims.clamp_min(1e-3)
        self.weights = torch.full((N,), 1.0 / N, device=device)

    def predict(self):
        self.center = self.center + torch.randn_like(self.center) * self.params.process_std_center
        noise_dims = torch.randn_like(self.dims) * self.params.process_std_dims
        self.dims = (self.dims + noise_dims).clamp_min(1e-3)

    def update(self, det_box_xyzxyz: torch.Tensor, sem_score: float):
        # Compute IoU with each particle
        part_boxes = center_dims_to_xyzxyz(self.center, self.dims)
        iou = iou3d_axis_aligned(part_boxes, det_box_xyzxyz.unsqueeze(0)).squeeze(-1)

        if self.params.strategy == "A":
            like = (iou + 1e-6)
        else:  # Strategy B
            like = torch.exp(self.params.beta_iou * iou)

        # Semantic fusion
        like = like * ((1 - self.params.lambda_sem) + self.params.lambda_sem * sem_score)

        self.weights = self.weights * like
        self.weights = self.weights / (self.weights.sum() + 1e-12)

    def effective_sample_size(self):
        return 1.0 / (torch.square(self.weights).sum() + 1e-12)

    def resample(self):
        N = self.weights.shape[0]
        cdf = torch.cumsum(self.weights, dim=0)
        u0 = torch.rand((), device=self.weights.device) / N
        us = u0 + torch.arange(N, device=self.weights.device, dtype=self.weights.dtype) / N
        idx = torch.searchsorted(cdf, us)
        self.center = self.center[idx]
        self.dims = self.dims[idx]
        self.weights = torch.full_like(self.weights, 1.0 / N)

    def estimate(self):
        mu_center = (self.center * self.weights.unsqueeze(-1)).sum(dim=0)
        mu_dims = (self.dims * self.weights.unsqueeze(-1)).sum(dim=0)
        return mu_center, mu_dims

