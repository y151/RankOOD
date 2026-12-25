"""Validation-only score normalization, fusion, and FPR calibration."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def fit_conformal(s_rank: np.ndarray, s_maha: np.ndarray,
                  is_ood: np.ndarray, fpr: float = 0.05
                  ) -> Dict[str, object]:
    """Fit score fusion and a low-tail ID threshold on validation only.

    Both inputs are oriented as ID scores (larger is more ID): RankOOD-S and
    negative Mahalanobis distance. A low score is therefore rejected as OOD.
    """
    rank = np.asarray(s_rank, dtype=np.float64)
    maha = -np.asarray(s_maha, dtype=np.float64)
    labels = np.asarray(is_ood, dtype=bool)
    if rank.ndim != 1 or maha.shape != rank.shape or labels.shape != rank.shape:
        raise ValueError("Validation scores and labels must be aligned 1D arrays")
    id_mask, ood_mask = ~labels, labels
    if not id_mask.any() or not ood_mask.any():
        raise ValueError("Validation calibration requires both ID and pseudo-OOD samples")
    center = np.array([rank[id_mask].mean(), maha[id_mask].mean()])
    scale = np.array([rank[id_mask].std(), maha[id_mask].std()])
    scale = np.maximum(scale, 1e-8)
    normalized = (np.column_stack((rank, maha)) - center) / scale
    separation = normalized[id_mask].mean(axis=0) - normalized[ood_mask].mean(axis=0)
    weights = np.maximum(separation, 0.0)
    if weights.sum() <= 1e-12:
        weights = np.ones(2, dtype=np.float64)
    weights /= weights.sum()
    fused = normalized @ weights
    threshold = float(np.quantile(fused[id_mask], fpr))
    return {
        "center": center, "scale": scale, "weights": weights,
        "threshold": threshold, "fpr": float(fpr),
    }


def apply_conformal(s_rank: np.ndarray, s_maha: np.ndarray,
                    calibration: Dict[str, object]) -> Tuple[np.ndarray, np.ndarray]:
    rank = np.asarray(s_rank, dtype=np.float64)
    maha = -np.asarray(s_maha, dtype=np.float64)
    center = np.asarray(calibration["center"])
    scale = np.asarray(calibration["scale"])
    weights = np.asarray(calibration["weights"])
    normalized = (np.column_stack((rank, maha)) - center) / scale
    fused = normalized @ weights
    # The fused components are both oriented toward ID, so reject the low tail.
    return fused, fused < float(calibration["threshold"])
