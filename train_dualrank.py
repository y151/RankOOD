#!/usr/bin/env python3
"""Train the HSI class-wise spectral-gate + dual-rank RankOOD model."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import kendalltau

import rankood
from data.hsi_loader import flatten, load_hsi, normalize, spatial_split
from losses.dual_rank import build_pair_sets, dual_ranking_consistency_loss
from modules.gate import ClassWiseGate, mask_input
from ood.mahalanobis import fit_gaussian
from rank.classwise_spectral import (band_correlation, classwise_scores,
                                     mmr_select, weighted_spectral_distance)


class SpectralMLP(nn.Module):
    """Pixel-spectrum backbone with an explicit penultimate feature output."""

    def __init__(self, bands: int, classes: int, width: int = 256,
                 feature_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(bands, width), nn.LayerNorm(width), nn.GELU(),
            nn.Linear(width, feature_dim), nn.LayerNorm(feature_dim), nn.GELU(),
        )
        self.classifier = nn.Linear(feature_dim, classes)

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        return self.classifier(z), z


def _batches(n: int, batch_size: int, device: torch.device, shuffle: bool):
    indices = torch.randperm(n, device=device) if shuffle else torch.arange(n, device=device)
    for start in range(0, n, batch_size):
        yield indices[start:start + batch_size]


@torch.no_grad()
def _forward_two_pass(model, gate, x, shared_mask, batch_size: int):
    logits_out, features_out = [], []
    gate.eval()
    model.eval()
    for start in range(0, len(x), batch_size):
        xb = x[start:start + batch_size]
        coarse, _ = model(mask_input(xb, shared_mask))
        chat = coarse.argmax(dim=1)
        fine, z = model(mask_input(xb, gate.hard_mask(chat)))
        logits_out.append(fine)
        features_out.append(z)
    return torch.cat(logits_out), torch.cat(features_out)


@torch.no_grad()
def _forward_labeled(model, gate, x, y, batch_size: int):
    logits_out, features_out = [], []
    gate.eval()
    model.eval()
    for start in range(0, len(x), batch_size):
        xb, yb = x[start:start + batch_size], y[start:start + batch_size]
        logits, z = model(mask_input(xb, gate.hard_mask(yb)))
        logits_out.append(logits)
        features_out.append(z)
    return torch.cat(logits_out), torch.cat(features_out)


def _validation_oa(model, gate, x, y, shared_mask, batch_size: int,
                   use_two_pass: bool = True) -> float:
    if use_two_pass:
        logits, _ = _forward_two_pass(model, gate, x, shared_mask, batch_size)
    else:
        model.eval()
        with torch.no_grad():
            logits, _ = model(mask_input(x, shared_mask))
    return float((logits.argmax(dim=1) == y).float().mean().item())


def _fit_rank_weights(val_logits: torch.Tensor, val_y: torch.Tensor,
                      val_is_ood: torch.Tensor, canonical: torch.Tensor,
                      ref: torch.Tensor, gamma: float) -> torch.Tensor:
    """Fit linear RankOOD rank weights using validation ID and pseudo-OOD only."""
    C, K = canonical.shape
    columns = []
    for rank_idx in range(K):
        basis = torch.zeros(K, dtype=val_logits.dtype, device=val_logits.device)
        basis[rank_idx] = 1.0
        columns.append(rankood.rankood_id_score(val_logits, canonical, ref, gamma, basis))
    components = torch.stack(columns, dim=1)
    x = components.detach().cpu().numpy()
    y = (~val_is_ood.detach().cpu().numpy().astype(bool)).astype(np.float64)
    if not (y == 0).any() or not (y == 1).any():
        return torch.full((K,), 1.0 / K, dtype=torch.float32, device=val_logits.device)
    # Linear regression to ID-vs-OOD labels, constrained to non-negative rank weights.
    centered = x - x.mean(axis=0, keepdims=True)
    target = y - y.mean()
    weights = np.linalg.lstsq(centered, target, rcond=None)[0]
    weights = np.maximum(weights, 0.0)
    if weights.sum() <= 1e-12:
        weights = np.ones(K, dtype=np.float64)
    weights /= weights.sum()
    return torch.as_tensor(weights, dtype=torch.float32, device=val_logits.device)


def train_fold(X: np.ndarray, Y: np.ndarray, train_region: np.ndarray,
               val_region: np.ndarray, held_out_class: int,
               config: Optional[Dict] = None, device=None) -> Dict[str, object]:
    """Train a single LOCO fold; held-out pixels never enter any training statistic."""
    cfg = {
        "alpha": 0.5, "lam": 0.7, "cum_ratio": 0.85, "gamma": 4.0,
        "beta0": -1.0, "tau0": 1.0, "tau_min": 0.1, "l": -0.1, "r": 1.1,
        "margin": 0.2, "M": 10, "lam1": 0.5, "lam2": 0.3, "lam3": 0.1,
        "shrinkage": 0.1, "eps": 1e-8, "gamma_rank": 1.5,
        "ref_percentile": 95.0, "epochs_warmup": 30, "epochs_joint": 30,
        "batch_size": 256, "lr": 1e-3, "width": 256, "feature_dim": 128,
        "patience": 8, "seed": 0,
    }
    if config:
        cfg.update(config)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    all_classes = np.unique(Y[Y > 0])
    id_classes = [int(c) for c in all_classes if int(c) != int(held_out_class)]
    if len(id_classes) < 2:
        raise ValueError("LOCO requires at least two ID classes")
    class_to_index = {c: i for i, c in enumerate(id_classes)}

    x_train, y_train_raw, _ = flatten(X, Y, train_region & (Y != held_out_class) & (Y > 0))
    train_keep = np.isin(y_train_raw, id_classes)
    x_train, y_train_raw = x_train[train_keep], y_train_raw[train_keep]
    y_train = np.asarray([class_to_index[int(c)] for c in y_train_raw], dtype=np.int64)
    x_val, y_val_raw, val_coord = flatten(X, Y, val_region & (Y > 0))
    val_ood_np = y_val_raw == held_out_class
    val_id_np = ~val_ood_np
    val_keep = val_id_np | val_ood_np
    x_val, y_val_raw, val_ood_np = x_val[val_keep], y_val_raw[val_keep], val_ood_np[val_keep]
    y_val = np.asarray([class_to_index.get(int(c), -1) for c in y_val_raw], dtype=np.int64)
    if len(x_train) == 0 or not val_id_np.any() or not val_ood_np.any():
        raise ValueError("Spatial train/val regions must contain ID train and both ID/OOD val data")

    x_all = np.concatenate((x_train, x_val), axis=0)
    train_selector = np.arange(len(x_all)) < len(x_train)
    x_all, scaler = normalize(x_all, train_selector)
    x_train, x_val = x_all[:len(x_train)], x_all[len(x_train):]
    torch.manual_seed(int(cfg["seed"]))
    torch.cuda.manual_seed_all(int(cfg["seed"])) if torch.cuda.is_available() else None
    xt = torch.as_tensor(x_train, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y_train, dtype=torch.long, device=device)
    xv = torch.as_tensor(x_val, dtype=torch.float32, device=device)
    yv = torch.as_tensor(y_val, dtype=torch.long, device=device)
    val_is_ood = torch.as_tensor(val_ood_np, dtype=torch.bool, device=device)
    C, bands = len(id_classes), xt.shape[1]

    # Phase A: all offline statistics use only this fold's ID train pixels.
    S = cfg.get("_S_cache")
    if S is None:
        S = classwise_scores(xt, yt, C, alpha=cfg["alpha"]).to(device)
    else:
        S = S.to(device)
    rho = cfg.get("_rho_cache")
    if rho is None:
        rho = band_correlation(xt).to(device)
    else:
        rho = rho.to(device)
    selected = [mmr_select(S[c], rho, cfg["lam"], cfg["cum_ratio"]) for c in range(C)]
    B_c_list = [entry[0] for entry in selected]
    S_c_sel_list = [entry[1] for entry in selected]
    variant = cfg.get("ablation")
    if variant == "random_bands":
        generator = torch.Generator(device=device).manual_seed(int(cfg["seed"]))
        for c in range(C):
            count = len(B_c_list[c])
            bands_c = torch.randperm(bands, generator=generator, device=device)[:count]
            B_c_list[c] = bands_c
            S_c_sel_list[c] = S[c, bands_c]
    distance_bands, distance_weights = B_c_list, S_c_sel_list
    if variant == "full_band_D":
        distance_bands = [torch.arange(bands, device=device) for _ in range(C)]
        distance_weights = [S[c] for c in range(C)]
    D = weighted_spectral_distance(xt, yt, distance_bands, distance_weights, C,
                                   eps=cfg["eps"]).to(device).detach()
    shared = torch.zeros(bands, dtype=xt.dtype, device=device)
    for bands_c in B_c_list:
        shared[bands_c] = 1.0
    cache_dir = cfg.get("cache_dir")
    if cache_dir:
        cache_variant = cfg.get("ablation", "ours")
        cache_path = Path(cache_dir) / (
            "loco_%d_%s_spectral.pt" % (int(held_out_class), cache_variant))
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "S": S.detach().cpu(),
            "B_c_list": [v.detach().cpu() for v in B_c_list],
            "S_c_sel_list": [v.detach().cpu() for v in S_c_sel_list],
            "B_shared": shared.detach().cpu(),
            "rho": rho.detach().cpu(),
            "D": D.detach().cpu(),
            "held_out_class": int(held_out_class),
        }, cache_path)
    gate = ClassWiseGate(S, gamma=cfg["gamma"], beta0=cfg["beta0"],
                         tau0=cfg["tau0"], tau_min=cfg["tau_min"],
                         l=cfg["l"], r=cfg["r"]).to(device)
    model = SpectralMLP(bands, C, cfg["width"], cfg["feature_dim"]).to(device)
    optimizer = torch.optim.AdamW(list(model.parameters()) + [gate.alpha],
                                  lr=cfg["lr"], weight_decay=1e-4)

    def run_epoch(use_dual: bool, pair_sets=None, dual_const=None, epoch=0, total=1):
        model.train()
        gate.train()
        gate.anneal_tau(epoch, total)
        for indices in _batches(len(xt), int(cfg["batch_size"]), device, True):
            xb, yb = xt[indices], yt[indices]
            logits, _ = model(mask_input(xb, gate(y=yb)))
            loss = F.cross_entropy(logits, yb)
            if use_dual:
                loss = loss + cfg["lam1"] * rankood.listmle_loss(logits, canonical[yb])
                loss = loss + cfg.get("dual_weight", cfg["lam2"]) * dual_const
                gate_loss = gate.l0_pen() + gate.tv_pen() + gate.jaccard_pen()
                loss = loss + cfg["lam3"] * gate_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    # Phase B: CE-only warm-up, followed by canonical rankings from ID train logits.
    for epoch in range(int(cfg["epochs_warmup"])):
        run_epoch(False, epoch=epoch, total=max(int(cfg["epochs_warmup"]), 1))
    with torch.no_grad():
        tr_logits, _ = _forward_labeled(model, gate, xt, yt, int(cfg["batch_size"]))
    canonical = rankood.compute_canonical(tr_logits, yt, C, C).detach()
    pi_list = canonical.cpu().tolist()
    pair_sets = build_pair_sets(pi_list, C, M=min(int(cfg["M"]), C))
    dual_const = dual_ranking_consistency_loss(D, pair_sets, m=cfg["margin"]).detach()

    # Phase C: CE + unchanged RankOOD ListMLE + fixed dual loss + gate regularizers.
    best_oa, best_state, stale = -1.0, None, 0
    for epoch in range(int(cfg["epochs_joint"])):
        run_epoch(True, pair_sets=pair_sets, dual_const=dual_const, epoch=epoch,
                  total=max(int(cfg["epochs_joint"]), 1))
        val_id = yv >= 0
        current_oa = _validation_oa(model, gate, xv[val_id], yv[val_id], shared,
                                    int(cfg["batch_size"]),
                                    bool(cfg.get("use_two_pass", True)))
        if current_oa > best_oa:
            best_oa, stale = current_oa, 0
            best_state = (copy.deepcopy(model.state_dict()), copy.deepcopy(gate.state_dict()))
        else:
            stale += 1
            if stale >= int(cfg["patience"]):
                break
    if best_state is not None:
        model.load_state_dict(best_state[0])
        gate.load_state_dict(best_state[1])

    # Fit feature Gaussian and Ref only after the final model is fixed.
    with torch.no_grad():
        tr_logits_final, z_train = _forward_labeled(
            model, gate, xt, yt, int(cfg["batch_size"]))
        ref = rankood.compute_ref_profiles(
            tr_logits_final, yt, canonical, C, C, cfg["ref_percentile"])
        mu, covariance, covariance_inv = fit_gaussian(
            z_train, yt, C, shrinkage=cfg["shrinkage"], eps=cfg["eps"])
        if cfg.get("use_two_pass", True):
            val_logits, val_features = _forward_two_pass(
                model, gate, xv, shared, int(cfg["batch_size"]))
        else:
            model.eval()
            val_logits, val_features = model(mask_input(xv, shared))
        rank_weights = _fit_rank_weights(val_logits, yv, val_is_ood,
                                         canonical, ref, cfg["gamma_rank"])

    jaccard = np.zeros((C, C), dtype=np.float64)
    hard = [set(torch.nonzero(gate.hard_mask(torch.tensor(c, device=device)),
                              as_tuple=False).flatten().cpu().tolist())
            for c in range(C)]
    for i in range(C):
        for j in range(C):
            union = hard[i] | hard[j]
            jaccard[i, j] = len(hard[i] & hard[j]) / max(len(union), 1)
    taus = []
    for c in range(C):
        rank_position = np.empty(C, dtype=np.float64)
        rank_position[np.asarray(pi_list[c], dtype=np.int64)] = np.arange(C)
        tau = kendalltau(rank_position, D[c].detach().cpu().numpy()).statistic
        taus.append(float(tau) if np.isfinite(tau) else 0.0)
    print("held-out=%d | L_dual=%.6f | mean Kendall tau=%.4f | mean gate Jaccard=%.4f"
          % (held_out_class, float(dual_const.item()), float(np.mean(taus)),
             float(jaccard[np.triu_indices(C, 1)].mean())))
    print("  Kendall tau by ID class: %s" % taus)
    print("  class-gate Jaccard matrix:\n%s" % np.array2string(jaccard, precision=3))
    for c, selected_bands in enumerate(B_c_list):
        print("  class %d top-10 selected bands: %s"
              % (id_classes[c], selected_bands[:10].detach().cpu().tolist()))

    return {
        "model": model, "gate": gate, "classes": id_classes,
        "canonical": canonical, "ref": ref, "rank_weights": rank_weights,
        "means": mu, "covariance": covariance, "covariance_inv": covariance_inv,
        "B_c_list": B_c_list, "S_c_sel_list": S_c_sel_list, "B_shared": shared,
        "S": S, "rho": rho, "D": D, "pair_sets": pair_sets,
        "dual_loss": dual_const, "pi_list": pi_list, "scaler": scaler,
        "rank_gamma": cfg["gamma_rank"], "val_logits": val_logits,
        "val_features": val_features, "val_is_ood": val_is_ood,
        "val_id_mask": yv >= 0, "val_y": yv, "val_x": xv,
        "val_coord": val_coord, "val_ood_np": val_ood_np,
        "jaccard": jaccard, "kendall_tau": taus,
    }


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="HSI .mat/.npy/.npz file")
    parser.add_argument("--label-path", default=None, help="Separate NPY/MAT label file")
    parser.add_argument("--held-out-class", type=int, required=True)
    parser.add_argument("--split-mode", choices=("row", "block"), default="row")
    parser.add_argument("--gap", type=int, default=4)
    parser.add_argument("--train-ratio", type=float, default=0.5)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--epochs-warmup", type=int, default=30)
    parser.add_argument("--epochs-joint", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="dualrank_fold.pt")
    parser.add_argument("--cache-dir", default="dualrank_cache")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    image, labels, background = load_hsi(args.data, args.label_path)
    train_region, val_region, _ = spatial_split(
        *labels.shape, mode=args.split_mode,
        ratio=(args.train_ratio, args.val_ratio, 1.0 - args.train_ratio - args.val_ratio),
        gap=args.gap)
    train_region &= ~background
    val_region &= ~background
    result = train_fold(image, labels, train_region, val_region, args.held_out_class,
                        {"epochs_warmup": args.epochs_warmup,
                         "epochs_joint": args.epochs_joint,
                         "batch_size": args.batch_size, "seed": args.seed,
                         "cache_dir": args.cache_dir})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": result["model"].state_dict(), "gate": result["gate"].state_dict(),
        "classes": result["classes"], "canonical": result["canonical"].cpu(),
        "ref": result["ref"].cpu(), "rank_weights": result["rank_weights"].cpu(),
        "means": result["means"].cpu(), "covariance_inv": result["covariance_inv"].cpu(),
        "B_shared": result["B_shared"].cpu(),
        "B_c_list": [v.cpu() for v in result["B_c_list"]],
        "scaler": result["scaler"], "held_out_class": args.held_out_class,
    }, output)
    print("Saved fold checkpoint: %s" % output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
