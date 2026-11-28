"""Phase 5 - training objectives.

    l1           Model A:  L = L1(missing rows)
    edge         Model B1: L = L1 + lambda * L_edge
    motion_edge  Model B2: L = L1 + lambda * L_edge_w, where the Sobel edge error
                           is weighted by (1 + beta * motion), motion being the
                           ground-truth change between the two source frames.
                           Edges on moving objects - where combing happens -
                           therefore count more. This is the project's proposed
                           motion-aware edge-preserving objective.

The motion map comes from the ground truth and is used only inside the loss,
never as a model input, so it does not leak target information at test time.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 4.0
_SOBEL_Y = _SOBEL_X.t().contiguous()


def rgb_to_gray(x: torch.Tensor) -> torch.Tensor:
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def sobel(x: torch.Tensor):
    g = F.pad(rgb_to_gray(x), (1, 1, 1, 1), mode="replicate")
    kx = _SOBEL_X.to(x)[None, None]
    ky = _SOBEL_Y.to(x)[None, None]
    return F.conv2d(g, kx), F.conv2d(g, ky)


def masked_l1(pred: torch.Tensor, target: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    miss = (1.0 - known).expand_as(pred)
    return (torch.abs(pred - target) * miss).sum() / miss.sum().clamp_min(1.0)


def edge_loss(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    pgx, pgy = sobel(pred)
    tgx, tgy = sobel(target)
    err = torch.abs(pgx - tgx) + torch.abs(pgy - tgy)
    if weight is None:
        return err.mean()
    return (err * weight).sum() / weight.sum().clamp_min(1e-6)


def motion_weight(motion: torch.Tensor, beta: float, norm: float = 0.1, dilate: int = 3) -> torch.Tensor:
    """1 + beta * clamp(motion / norm, 0, 1), dilated so both the old and new
    position of a moving edge are emphasised."""
    m = torch.clamp(motion / norm, 0.0, 1.0)
    if dilate > 0:
        m = F.max_pool2d(m, 2 * dilate + 1, stride=1, padding=dilate)
    return 1.0 + beta * m


class DeinterlaceLoss(nn.Module):
    def __init__(self, kind: str = "l1", lambda_edge: float = 0.1, motion_beta: float = 4.0):
        super().__init__()
        if kind not in ("l1", "edge", "motion_edge"):
            raise ValueError(f"Unknown loss: {kind}")
        self.kind, self.lambda_edge, self.motion_beta = kind, lambda_edge, motion_beta

    def forward(self, pred, target, known, motion=None):
        rec = masked_l1(pred, target, known)
        parts = {"l1": rec.detach()}
        total = rec
        if self.kind == "edge":
            e = edge_loss(pred, target)
            total = total + self.lambda_edge * e
            parts["edge"] = e.detach()
        elif self.kind == "motion_edge":
            if motion is None:
                raise ValueError("motion_edge loss needs the motion map")
            e = edge_loss(pred, target, motion_weight(motion, self.motion_beta))
            total = total + self.lambda_edge * e
            parts["edge"] = e.detach()
        parts["total"] = total.detach()
        return total, parts
