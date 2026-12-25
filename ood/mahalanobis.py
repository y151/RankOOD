"""Shared-covariance Gaussian feature-space OOD scoring."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def fit_gaussian(z_train: torch.Tensor, y_train: torch.Tensor, C: int,
                 shrinkage: float = 0.1, eps: float = 1e-8
                 ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if z_train.ndim != 2 or y_train.shape != (len(z_train),):
        raise ValueError("Expected z_train(N,D) and y_train(N)")
    if not 0.0 <= shrinkage <= 1.0 or C < 2:
        raise ValueError("Invalid shrinkage or class count")
    z = F.normalize(z_train.float(), dim=1)
    means = []
    residuals = []
    for c in range(C):
        rows = z[y_train == c]
        if len(rows) == 0:
            raise ValueError("Class %d has no feature samples" % c)
        mean = rows.mean(dim=0)
        means.append(mean)
        residuals.append(rows - mean)
    means_t = torch.stack(means)
    residual = torch.cat(residuals, dim=0)
    covariance = residual.T @ residual / max(len(residual) - C, 1)
    scale = covariance.diagonal().mean().clamp_min(eps)
    eye = torch.eye(covariance.shape[0], dtype=covariance.dtype,
                    device=covariance.device)
    covariance = (1.0 - shrinkage) * covariance + shrinkage * scale * eye + eps * eye
    covariance_inv = torch.linalg.inv(covariance)
    return means_t.detach(), covariance.detach(), covariance_inv.detach()


def mahalanobis_score(z: torch.Tensor, means: torch.Tensor,
                      covariance_inv: torch.Tensor) -> torch.Tensor:
    """Return nearest-class squared Mahalanobis distance (larger means more OOD)."""
    z = F.normalize(z.float(), dim=1)
    delta = z[:, None, :] - means[None, :, :]
    distances = torch.einsum("ncd,de,nce->nc", delta, covariance_inv, delta)
    return distances.amin(dim=1)
