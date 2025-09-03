import torch
import torch.nn as nn
import torch.nn.functional as F


class ProbabilisticBBoxHead(nn.Module):
    """
    Predicts Gaussian parameters for 3D bbox center (x,y,z) and size (w,h,d).
    Outputs mean and log-variance for each parameter (diagonal covariance).

    Interface mirrors the existing BBoxHead but returns a dict with fields:
      - mu_center: (B, Q, 3)
      - mu_dims:   (B, Q, 3)
      - logvar_center: (B, Q, 3)
      - logvar_dims:   (B, Q, 3)
    """

    def __init__(self, d_model: int, num_heads: int = 16, dropout: float = 0.1):
        super().__init__()
        self.query_projector = nn.Linear(d_model, d_model * 2)
        self.xyz_projector = nn.Linear(3, d_model)
        self.feature_projector = nn.Identity()

        self.cross_attention = nn.MultiheadAttention(
            d_model * 2, num_heads=num_heads, dropout=dropout, batch_first=True
        )

        out_dim = d_model * 2
        self.shared = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
        )

        # Separate heads for means and log-variances
        self.head_mu = nn.Linear(d_model, 6)       # cx,cy,cz, w,h,d (means)
        self.head_logvar = nn.Linear(d_model, 6)   # log-variances

    def forward(self, query_feats, ptc_feats, ptc_xyz, ptc_mask=None):
        # Prepare inputs
        q = self.query_projector(query_feats)
        xyz = self.xyz_projector(ptc_xyz)
        f = self.feature_projector(ptc_feats)
        kv = torch.cat([f, xyz], dim=-1)

        attn = self.cross_attention(q, kv, kv, key_padding_mask=ptc_mask, need_weights=False)[0]
        h = self.shared(attn)

        mu = self.head_mu(h)
        logvar = self.head_logvar(h)

        mu_center = mu[..., :3]
        mu_dims = F.softplus(mu[..., 3:])  # sizes must be positive

        # stabilize log-variances; optional clamp to avoid extreme values
        logvar_center = torch.clamp(logvar[..., :3], min=-10.0, max=10.0)
        logvar_dims = torch.clamp(logvar[..., 3:], min=-10.0, max=10.0)

        return {
            "mu_center": mu_center,
            "mu_dims": mu_dims,
            "logvar_center": logvar_center,
            "logvar_dims": logvar_dims,
        }

