import torch
import torch.nn.functional as F


def gaussian_nll(mu: torch.Tensor, logvar: torch.Tensor, target: torch.Tensor, reduce: bool = True, eps: float = 1e-6):
    """
    Element-wise Gaussian negative log-likelihood for diagonal covariance.

    Args:
        mu: (..., D) mean
        logvar: (..., D) log variance
        target: (..., D) target value
        reduce: if True, mean over last dim; otherwise return per-dim
        eps: numerical stability for exp/log

    Returns:
        NLL tensor with shape (...,) if reduce else (..., D)
    """
    var = (logvar).exp() + eps
    sq = (target - mu) ** 2
    nll = 0.5 * (sq / var + logvar)
    return nll.mean(dim=-1) if reduce else nll


def combined_bbox_nll(
    pred_mu_center: torch.Tensor,
    pred_logvar_center: torch.Tensor,
    pred_mu_dims: torch.Tensor,
    pred_logvar_dims: torch.Tensor,
    target_center: torch.Tensor,
    target_dims: torch.Tensor,
    center_weight: float = 1.0,
    dims_weight: float = 0.5,
):
    """
    NLL for 3D bbox parameters modeled as independent Gaussians.

    Args:
        pred_mu_center: (..., 3)
        pred_logvar_center: (..., 3)
        pred_mu_dims: (..., 3)
        pred_logvar_dims: (..., 3)
        target_center: (..., 3)
        target_dims: (..., 3)
        center_weight: weight for center term
        dims_weight: weight for dims term

    Returns:
        Scalar tensor (mean over batch)
    """
    nll_center = gaussian_nll(pred_mu_center, pred_logvar_center, target_center, reduce=True)
    nll_dims = gaussian_nll(pred_mu_dims, pred_logvar_dims, target_dims, reduce=True)
    loss = center_weight * nll_center + dims_weight * nll_dims
    return loss.mean()

