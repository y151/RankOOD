"""Offline class-conditional spectral ranking and weighted distances."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch


def _as_numpy(Xf, yf):
    x = Xf.detach().cpu().numpy() if torch.is_tensor(Xf) else np.asarray(Xf)
    y = yf.detach().cpu().numpy() if torch.is_tensor(yf) else np.asarray(yf)
    if x.ndim != 2 or y.shape != (len(x),) or len(x) == 0:
        raise ValueError("Expected non-empty Xf(N,B) and yf(N)")
    if not np.isfinite(x).all():
        raise ValueError("Spectral features contain NaN or infinite values")
    return x.astype(np.float64, copy=False), y.astype(np.int64, copy=False)


def _minmax_rows(values: np.ndarray) -> np.ndarray:
    low = values.min(axis=1, keepdims=True)
    span = values.max(axis=1, keepdims=True) - low
    return np.divide(values - low, span, out=np.zeros_like(values), where=span > 1e-12)


def _nearest_k_squared(query: np.ndarray, candidate: np.ndarray, k: int,
                       query_ids: np.ndarray = None,
                       candidate_ids: np.ndarray = None,
                       candidate_sorted: bool = False) -> np.ndarray:
    """Exact 1D nearest-neighbor squared distances via sorted local candidates."""
    if candidate_sorted:
        sorted_values = candidate
    else:
        order = np.argsort(candidate, kind="mergesort")
        sorted_values = candidate[order]
        if candidate_ids is not None:
            candidate_ids = candidate_ids[order]
    pos = np.searchsorted(sorted_values, query, side="left")
    offsets = np.arange(-k - 1, k + 1, dtype=np.int64)
    indices = pos[:, None] + offsets[None, :]
    valid = (indices >= 0) & (indices < len(sorted_values))
    clipped = np.clip(indices, 0, max(len(sorted_values) - 1, 0))
    values = sorted_values[clipped]
    sq = (values - query[:, None]) ** 2
    if query_ids is not None and candidate_ids is not None:
        valid &= candidate_ids[clipped] != query_ids[:, None]
    sq[~valid] = np.inf
    take = min(k, sq.shape[1])
    nearest = np.partition(sq, take - 1, axis=1)[:, :take]
    counts = np.maximum(np.isfinite(nearest).sum(axis=1), 1)
    nearest[~np.isfinite(nearest)] = 0.0
    return nearest.sum(axis=1) / counts


def _relief_ovr(x: np.ndarray, y: np.ndarray, C: int, k: int = 10) -> np.ndarray:
    """Per-class OvR ReliefF difference from k nearest hits and misses."""
    n, bands = x.shape
    result = np.zeros((C, bands), dtype=np.float64)
    ids = np.arange(n)
    for c in range(C):
        positive = y == c
        negative = ~positive
        if not positive.any() or not negative.any():
            continue
        for b in range(bands):
            column = x[:, b]
            order = np.argsort(column, kind="mergesort")
            positive_ids = order[y[order] == c]
            negative_ids = order[y[order] != c]
            positive_values, negative_values = column[positive_ids], column[negative_ids]
            hit = _nearest_k_squared(positive_values, positive_values, k,
                                     positive_ids, positive_ids, candidate_sorted=True)
            miss = _nearest_k_squared(positive_values, negative_values, k,
                                      positive_ids, negative_ids, candidate_sorted=True)
            # ReliefF OvR: a feature is useful when nearest misses differ more
            # than nearest hits. Squared scalar differences are the requested metric.
            result[c, b] = max(float(miss.mean() - hit.mean()), 0.0)
    return result


def classwise_scores(Xf, yf, C: int, alpha: float = 0.5) -> torch.Tensor:
    """Compute fused JM and OvR-ReliefF scores S(C,B) on supplied ID train data."""
    if not 0.0 <= alpha <= 1.0 or C < 2:
        raise ValueError("alpha must be in [0,1] and C must be at least 2")
    x, y = _as_numpy(Xf, yf)
    if np.any((y < 0) | (y >= C)):
        raise ValueError("Labels must be contiguous class indices in [0,C)")
    means = np.zeros((C, x.shape[1]), dtype=np.float64)
    variances = np.zeros_like(means)
    for c in range(C):
        rows = x[y == c]
        if len(rows) == 0:
            raise ValueError("Class %d has no ID training samples" % c)
        means[c] = rows.mean(axis=0)
        variances[c] = rows.var(axis=0)
    rest_mean = np.zeros_like(means)
    rest_var = np.zeros_like(means)
    for c in range(C):
        rows = x[y != c]
        rest_mean[c] = rows.mean(axis=0)
        rest_var[c] = rows.var(axis=0)
    sigma_c = np.sqrt(np.maximum(variances, 1e-12))
    sigma_r = np.sqrt(np.maximum(rest_var, 1e-12))
    pooled = np.maximum((variances + rest_var) / 2.0, 1e-12)
    bhattacharyya = ((means - rest_mean) ** 2) / (8.0 * pooled)
    bhattacharyya += 0.5 * np.log(pooled / np.maximum(sigma_c * sigma_r, 1e-12))
    jm = np.sqrt(np.maximum(2.0 * (1.0 - np.exp(-np.maximum(bhattacharyya, 0.0))), 0.0))
    relief = _relief_ovr(x, y, C)
    scores = alpha * _minmax_rows(jm) + (1.0 - alpha) * _minmax_rows(relief)
    scores = _minmax_rows(scores)
    result = torch.as_tensor(scores, dtype=torch.float32)
    if torch.is_tensor(Xf):
        result = result.to(device=Xf.device)
    return result


def band_correlation(Xf) -> torch.Tensor:
    x = Xf.detach().cpu().numpy() if torch.is_tensor(Xf) else np.asarray(Xf)
    corr = np.corrcoef(np.asarray(x, dtype=np.float64), rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 1.0)
    out = torch.as_tensor(corr, dtype=torch.float32)
    return out.to(Xf.device) if torch.is_tensor(Xf) else out


def mmr_select(S_c: torch.Tensor, rho: torch.Tensor, lam: float = 0.7,
               cum_ratio: float = 0.85) -> Tuple[torch.Tensor, torch.Tensor]:
    if S_c.ndim != 1 or rho.shape != (S_c.numel(), S_c.numel()):
        raise ValueError("Expected S_c(B) and rho(B,B)")
    if not 0.0 <= lam <= 1.0 or not 0.0 < cum_ratio <= 1.0:
        raise ValueError("lam must be in [0,1] and cum_ratio in (0,1]")
    scores = S_c.detach().float()
    bands = scores.numel()
    total = scores.sum()
    selected: List[int] = []
    selected_scores: List[torch.Tensor] = []
    remaining = torch.ones(bands, dtype=torch.bool, device=scores.device)
    target = float(cum_ratio)
    accumulated = 0.0
    # Continue through zero-valued tails only when all scores are zero.
    while bool(remaining.any()):
        if selected:
            redundancy = rho[:, selected].abs().amax(dim=1)
        else:
            redundancy = torch.zeros_like(scores)
        objective = lam * scores - (1.0 - lam) * redundancy
        objective = objective.masked_fill(~remaining, -torch.inf)
        index = int(objective.argmax().item())
        selected.append(index)
        selected_scores.append(scores[index])
        remaining[index] = False
        accumulated += float(scores[index].item())
        if float(total.item()) > 0 and accumulated / float(total.item()) >= target:
            break
    ids = torch.as_tensor(selected, dtype=torch.long, device=scores.device)
    vals = torch.stack(selected_scores)
    return ids, vals


def weighted_spectral_distance(Xf, yf, B_c_list: List[torch.Tensor],
                               S_c_sel_list: List[torch.Tensor], C: int,
                               eps: float = 1e-8) -> torch.Tensor:
    x, y = _as_numpy(Xf, yf)
    if len(B_c_list) != C or len(S_c_sel_list) != C:
        raise ValueError("One selected-band list is required per class")
    means, stds = [], []
    for c in range(C):
        rows = x[y == c]
        if len(rows) == 0:
            raise ValueError("Class %d has no ID training samples" % c)
        means.append(rows.mean(axis=0))
        stds.append(rows.std(axis=0))
    means, stds = np.stack(means), np.stack(stds)
    result = np.zeros((C, C), dtype=np.float64)
    device = B_c_list[0].device if B_c_list else torch.device("cpu")
    for c in range(C):
        bands = B_c_list[c].detach().cpu().numpy().astype(np.int64)
        weights = S_c_sel_list[c].detach().cpu().numpy().astype(np.float64)
        if len(bands) != len(weights) or len(bands) == 0:
            raise ValueError("Selected bands and weights must be non-empty and aligned")
        if len(np.unique(bands)) != len(bands):
            raise ValueError("Selected band indices must be unique")
        diff = (means[:, bands] - means[c, bands]) / np.maximum(stds[c, bands], eps)
        result[c] = np.sqrt(np.maximum((weights[None, :] * diff ** 2).sum(axis=1), 0.0))
        if not np.isclose(result[c, c], 0.0, atol=1e-6):
            raise AssertionError("Distance diagonal must be zero")
    distance = torch.as_tensor(result, dtype=torch.float32, device=device)
    print("||D - D.T||_F = %.8f" % torch.linalg.norm(distance - distance.T).item())
    return distance.detach()
