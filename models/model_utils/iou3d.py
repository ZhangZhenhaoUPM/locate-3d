import torch


def center_dims_to_xyzxyz(center: torch.Tensor, dims: torch.Tensor) -> torch.Tensor:
    """
    Convert (cx,cy,cz) and (w,h,d) to (x1,y1,z1,x2,y2,z2). All axis-aligned.
    Supports broadcasting.
    """
    half = dims * 0.5
    min_xyz = center - half
    max_xyz = center + half
    return torch.cat([min_xyz, max_xyz], dim=-1)


def xyzxyz_to_center_dims(box: torch.Tensor):
    x1, y1, z1, x2, y2, z2 = torch.split(box, 1, dim=-1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    cz = (z1 + z2) * 0.5
    w = (x2 - x1).clamp(min=0)
    h = (y2 - y1).clamp(min=0)
    d = (z2 - z1).clamp(min=0)
    center = torch.cat([cx, cy, cz], dim=-1)
    dims = torch.cat([w, h, d], dim=-1)
    return center, dims


def iou3d_axis_aligned(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Compute pairwise IoU between two sets of axis-aligned 3D boxes.
    boxes: (..., 6) in xyzxyz
    Returns tensor with broadcasted shape of pairwise IoUs.
    """
    # Ensure shapes are compatible for broadcasting
    b1 = boxes1.unsqueeze(-2)  # (..., 1, 6)
    b2 = boxes2.unsqueeze(-3)  # (..., 1, 6) -> aligned to pairwise

    x1 = torch.maximum(b1[..., 0], b2[..., 0])
    y1 = torch.maximum(b1[..., 1], b2[..., 1])
    z1 = torch.maximum(b1[..., 2], b2[..., 2])
    x2 = torch.minimum(b1[..., 3], b2[..., 3])
    y2 = torch.minimum(b1[..., 4], b2[..., 4])
    z2 = torch.minimum(b1[..., 5], b2[..., 5])

    inter_w = (x2 - x1).clamp(min=0)
    inter_h = (y2 - y1).clamp(min=0)
    inter_d = (z2 - z1).clamp(min=0)
    inter = inter_w * inter_h * inter_d

    vol1 = (b1[..., 3] - b1[..., 0]).clamp(min=0) * (
        (b1[..., 4] - b1[..., 1]).clamp(min=0)
    ) * (b1[..., 5] - b1[..., 2]).clamp(min=0)
    vol2 = (b2[..., 3] - b2[..., 0]).clamp(min=0) * (
        (b2[..., 4] - b2[..., 1]).clamp(min=0)
    ) * (b2[..., 5] - b2[..., 2]).clamp(min=0)
    union = vol1 + vol2 - inter + 1e-9
    return inter / union

