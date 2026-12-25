"""Class-specific Hard-Concrete spectral gates."""
from __future__ import annotations

import torch
import torch.nn as nn


def _row_minmax(value: torch.Tensor) -> torch.Tensor:
    low = value.amin(dim=1, keepdim=True)
    span = value.amax(dim=1, keepdim=True) - low
    return torch.where(span > 1e-12, (value - low) / span.clamp_min(1e-12),
                       torch.zeros_like(value))


class ClassWiseGate(nn.Module):
    def __init__(self, S: torch.Tensor, gamma: float = 4.0, beta0: float = -1.0,
                 tau0: float = 1.0, tau_min: float = 0.1,
                 l: float = -0.1, r: float = 1.1):
        super().__init__()
        if S.ndim != 2 or S.shape[0] < 2 or S.shape[1] < 1:
            raise ValueError("S must have shape (C,B)")
        if tau0 <= 0 or tau_min <= 0 or tau_min > tau0 or l >= 0 or r <= 0:
            raise ValueError("Invalid Hard-Concrete temperature or stretch bounds")
        self.alpha = nn.Parameter(gamma * _row_minmax(S.detach().float()) + beta0)
        self.register_buffer("tau", torch.tensor(float(tau0)))
        self.tau0, self.tau_min, self.l, self.r = tau0, tau_min, l, r

    def hard_mask(self, idx: torch.Tensor) -> torch.Tensor:
        idx = torch.as_tensor(idx, dtype=torch.long, device=self.alpha.device)
        mask = (torch.sigmoid(self.alpha[idx]) >= 0.5).to(self.alpha.dtype)
        return mask

    def shared_mask(self) -> torch.Tensor:
        return (torch.sigmoid(self.alpha) >= 0.5).any(dim=0).to(self.alpha.dtype)

    def forward(self, y: torch.Tensor = None, idx: torch.Tensor = None) -> torch.Tensor:
        labels = y if y is not None else idx
        if labels is None:
            raise ValueError("Provide class labels (y) during training or class indices at inference")
        labels = torch.as_tensor(labels, dtype=torch.long, device=self.alpha.device)
        if not bool(((labels >= 0) & (labels < self.alpha.shape[0])).all()):
            raise ValueError("Class index is out of range")
        if not self.training:
            return self.hard_mask(labels)
        alpha = self.alpha[labels]
        u = torch.rand_like(alpha).clamp_(1e-6, 1.0 - 1e-6)
        s = torch.sigmoid((torch.log(u) - torch.log1p(-u) + alpha) / self.tau)
        stretched = s * (self.r - self.l) + self.l
        return stretched.clamp(0.0, 1.0)

    def l0_pen(self) -> torch.Tensor:
        return torch.sigmoid(self.alpha - self.tau * torch.log(
            self.alpha.new_tensor(-self.l / self.r))).sum()

    def tv_pen(self) -> torch.Tensor:
        if self.alpha.shape[1] < 2:
            return self.alpha.new_zeros(())
        return (self.alpha[:, 1:] - self.alpha[:, :-1]).abs().mean()

    def jaccard_pen(self) -> torch.Tensor:
        # Soft Jaccard keeps this overlap penalty differentiable during learning.
        probs = torch.sigmoid(self.alpha)
        terms = []
        for i in range(len(probs)):
            for j in range(i + 1, len(probs)):
                intersection = torch.minimum(probs[i], probs[j]).sum()
                union = torch.maximum(probs[i], probs[j]).sum().clamp_min(1e-8)
                terms.append(intersection / union)
        return torch.stack(terms).mean() if terms else self.alpha.new_zeros(())

    def anneal_tau(self, epoch: int, T: int) -> None:
        if T <= 0:
            raise ValueError("T must be positive")
        fraction = min(max(float(epoch) / max(T - 1, 1), 0.0), 1.0)
        self.tau.fill_(self.tau0 + fraction * (self.tau_min - self.tau0))


def mask_input(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    if x.shape[-1] != g.shape[-1]:
        raise ValueError("Input and gate band dimensions do not match")
    return x * g
