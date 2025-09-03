import torch
import torch.nn as nn


class HarmonicEmbedding(nn.Module):
    """
    Minimal replacement for pytorch3d.renderer.implicit.harmonic_embedding.HarmonicEmbedding
    Applies sinusoidal positional encoding to last dimension.

    n_harmonic_functions: number of frequencies per channel.
    """

    def __init__(self, n_harmonic_functions: int = 16, append_original: bool = True):
        super().__init__()
        self.n_harmonic_functions = n_harmonic_functions
        self.append_original = append_original
        # Frequencies: 1, 2, 4, ..., 2^{n-1}
        freqs = 2.0 ** torch.arange(n_harmonic_functions)
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., C)
        # return: (..., C * 2 * n_harmonic + (C if append_original))
        # scale to [0,1] if input appears to be 0-255 rgb already handled by caller
        # Compute sin/cos for each frequency
        # shape broadcasting: (..., C) * (n,) -> (..., C, n)
        x_exp = x.unsqueeze(-1) * self.freqs  # (..., C, n)
        sin = torch.sin(x_exp)
        cos = torch.cos(x_exp)
        emb = torch.cat([sin, cos], dim=-1)  # (..., C, 2n)
        emb = emb.reshape(*x.shape[:-1], -1)  # (..., C*2n)
        if self.append_original:
            emb = torch.cat([x, emb], dim=-1)
        return emb

