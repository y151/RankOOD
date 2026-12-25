#!/usr/bin/env python3
"""LOCO HSI open-set evaluation with validation-only conformal calibration."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from data.hsi_loader import flatten, load_hsi, spatial_split
from ood.conformal import apply_conformal, fit_conformal
from ood.mahalanobis import mahalanobis_score
from ood.refine import slic_refine
from modules.gate import mask_input
from train_dualrank import _forward_two_pass, train_fold
import rankood


def _rank_component_scores(logits, canonical, ref, gamma, weights):
    return rankood.rankood_id_score(logits, canonical, ref, gamma, weights)


def _get_pca_image(image: np.ndarray, labels: np.ndarray,
                   train_mask: np.ndarray, held_out_class: int,
                   components: int = 5) -> np.ndarray:
    train_select = train_mask & (labels > 0) & (labels != held_out_class)
    spectra = image[train_select]
    if not len(spectra):
        raise ValueError("No ID training pixels available to fit PCA")
    pca = PCA(n_components=min(components, image.shape[-1], len(spectra)),
              svd_solver="full")
    pca.fit(spectra)
    return pca.transform(image.reshape(-1, image.shape[-1])).reshape(
        image.shape[0], image.shape[1], -1).astype(np.float32)


def evaluate_loco(image: np.ndarray, labels: np.ndarray, background: np.ndarray,
                  train_region: np.ndarray, val_region: np.ndarray,
                  test_region: np.ndarray, held_out_class: int, config: dict,
                  device: torch.device, use_refine: bool = False,
                  run_ablations: bool = True, use_two_pass: bool = True):
    model_data = train_fold(image, labels, train_region, val_region,
                            held_out_class, config=config, device=device)
    classes = model_data["classes"]
    class_to_index = {c: i for i, c in enumerate(classes)}

    x_test, y_test_raw, coord = flatten(
        image, labels, test_region & ~background & (labels > 0))
    is_ood = y_test_raw == held_out_class
    y_test = np.asarray([class_to_index.get(int(c), -1) for c in y_test_raw])
    scaler = model_data["scaler"]
    x_test = (x_test - scaler["mean"]) / scaler["std"]
    xt = torch.as_tensor(x_test, dtype=torch.float32, device=device)
    test_id_mask = ~is_ood
    pc_image = (_get_pca_image(image, labels, train_region, held_out_class)
                if use_refine else None)

    def evaluate_model(data, variant):
        val_rank = _rank_component_scores(
            data["val_logits"], data["canonical"], data["ref"],
            data["rank_gamma"], data["rank_weights"])
        val_maha = mahalanobis_score(data["val_features"], data["means"],
                                     data["covariance_inv"])
        calibration = fit_conformal(
            val_rank.detach().cpu().numpy(), val_maha.detach().cpu().numpy(),
            data["val_is_ood"].detach().cpu().numpy(), fpr=0.05)
        val_fused, val_rejected = apply_conformal(
            val_rank.cpu().numpy(), val_maha.cpu().numpy(), calibration)
        val_is_ood = data["val_is_ood"].cpu().numpy()
        val_id = ~val_is_ood
        val_prediction = data["val_logits"].argmax(dim=1).cpu().numpy()
        val_labels = data["val_y"].cpu().numpy()
        val_accepted_id = val_id & ~val_rejected
        val_closed_oa = (float((val_prediction[val_accepted_id] ==
                                val_labels[val_accepted_id]).mean())
                         if val_accepted_id.any() else 0.0)
        val_auroc = float(roc_auc_score(val_is_ood.astype(np.int32), -val_fused))
        with torch.no_grad():
            if use_two_pass:
                logits, z = _forward_two_pass(
                    data["model"], data["gate"], xt, data["B_shared"],
                    int(config.get("batch_size", 256)))
            else:
                data["model"].eval()
                logits, z = data["model"](mask_input(xt, data["B_shared"]))
            rank_score = _rank_component_scores(
                logits, data["canonical"], data["ref"],
                data["rank_gamma"], data["rank_weights"])
            maha_score = mahalanobis_score(z, data["means"], data["covariance_inv"])
        fused, rejected = apply_conformal(rank_score.cpu().numpy(),
                                          maha_score.cpu().numpy(), calibration)
        if use_refine and variant == "DualRank":
            rejected = slic_refine(rejected, pc_image, coord, labels.shape)
        prediction = logits.argmax(dim=1).cpu().numpy()
        accepted_id = test_id_mask & ~rejected
        closed_oa = (float((prediction[accepted_id] == y_test[accepted_id]).mean())
                     if accepted_id.any() else 0.0)
        try:
            auroc = float(roc_auc_score(is_ood.astype(np.int32), -fused))
        except ValueError:
            auroc = float("nan")
        id_threshold = float(np.quantile(fused[test_id_mask], 0.05)) if test_id_mask.any() else float("nan")
        fpr95 = (float((fused[is_ood] >= id_threshold).mean())
                 if is_ood.any() and test_id_mask.any() else float("nan"))
        row = {
            "held_out_class": int(held_out_class), "variant": variant,
            "auroc": auroc, "fpr95": fpr95, "closed_oa_accepted": closed_oa,
            "val_auroc": val_auroc, "val_closed_oa_accepted": val_closed_oa,
            "accepted_id": int(accepted_id.sum()), "test_id": int(test_id_mask.sum()),
            "test_ood": int(is_ood.sum()), "val_threshold": float(calibration["threshold"]),
            "w_rank": float(calibration["weights"][0]), "w_maha": float(calibration["weights"][1]),
            "mean_k": float(np.mean([len(v) for v in data["B_c_list"]])),
            "mean_gate_jaccard": float(data["jaccard"][np.triu_indices(len(classes), 1)].mean()),
            "mean_kendall_tau": float(np.mean(data["kendall_tau"])),
            "dual_loss": float(data["dual_loss"].item()),
        }
        return row, logits, rank_score, maha_score, fused, rejected

    rows = []
    baseline, logits, rank_score, maha_score, fused, rejected = evaluate_model(model_data, "DualRank")
    rows.append(baseline)
    score_rows = []
    for name, score in (("CE+MSP", torch.softmax(logits, dim=1).amax(dim=1).cpu().numpy()),
                        ("+RankOOD", rank_score.cpu().numpy()),
                        ("+Maha", -maha_score.cpu().numpy()), ("+Conformal", fused)):
        try:
            score_rows.append((name, float(roc_auc_score(is_ood.astype(np.int32), -score))))
        except ValueError:
            score_rows.append((name, float("nan")))
    if use_refine:
        score_rows.append(("+Refine", float(roc_auc_score(
            is_ood.astype(np.int32), rejected.astype(np.float32)))))

    if run_ablations:
        variants = (("w/o Dual", {"ablation": "no_dual", "dual_weight": 0.0}),
                    ("random B_c", {"ablation": "random_bands"}),
                    ("all-band D", {"ablation": "full_band_D"}))
        for name, overrides in variants:
            variant_config = dict(config)
            variant_config.update(overrides)
            variant_config["_S_cache"] = model_data["S"]
            variant_config["_rho_cache"] = model_data["rho"]
            variant_data = train_fold(image, labels, train_region, val_region,
                                     held_out_class, config=variant_config,
                                     device=device)
            row, _, _, _, _, _ = evaluate_model(variant_data, name)
            rows.append(row)
    print("LOCO %d ablation AUROC: %s"
          % (held_out_class, {row["variant"]: row["auroc"] for row in rows}))
    print("  score-only AUROC on DualRank model: %s" % dict(score_rows))
    for row in rows:
        print("  %-12s AUROC=%.4f FPR95=%.4f accepted-ID OA=%.4f"
              % (row["variant"], row["auroc"], row["fpr95"], row["closed_oa_accepted"]))
    return rows


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="HSI .mat/.npy/.npz file")
    parser.add_argument("--label-path", default=None)
    parser.add_argument("--held-out-classes", type=int, nargs="*", default=None,
                        help="Default: run one LOCO fold per labeled class")
    parser.add_argument("--split-mode", choices=("row", "block"), default="row")
    parser.add_argument("--ratio", type=float, nargs=3, default=(0.5, 0.2, 0.3))
    parser.add_argument("--gap", type=int, default=4)
    parser.add_argument("--epochs-warmup", type=int, default=30)
    parser.add_argument("--epochs-joint", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--use-refine", action="store_true")
    parser.add_argument("--single-pass", action="store_true",
                        help="Use the shared B_shared mask for one-pass inference")
    parser.add_argument("--skip-ablations", action="store_true",
                        help="Skip separate w/o Dual, random B_c, and all-band D retraining")
    parser.add_argument("--output", default="dualrank_loco_results.csv")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    image, labels, background = load_hsi(args.data, args.label_path)
    train_region, val_region, test_region = spatial_split(
        *labels.shape, mode=args.split_mode, ratio=tuple(args.ratio), gap=args.gap)
    train_region &= ~background
    val_region &= ~background
    test_region &= ~background
    classes = sorted(int(c) for c in np.unique(labels[labels > 0]))
    held_out_classes = args.held_out_classes or classes
    unknown = sorted(set(held_out_classes) - set(classes))
    if unknown:
        raise ValueError("Unknown held-out classes: %s" % unknown)
    print("Spatial counts: train=%d val=%d test=%d gap/background=%d"
          % (int(train_region.sum()), int(val_region.sum()), int(test_region.sum()),
             int(labels.size - train_region.sum() - val_region.sum() - test_region.sum())))
    for c in classes:
        print("  class %d: train=%d val=%d test=%d"
              % (c, int((train_region & (labels == c)).sum()),
                 int((val_region & (labels == c)).sum()),
                 int((test_region & (labels == c)).sum())))
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    config = {"epochs_warmup": args.epochs_warmup, "epochs_joint": args.epochs_joint,
              "batch_size": args.batch_size, "seed": args.seed,
              "use_two_pass": not args.single_pass,
              "cache_dir": str(Path(args.output).parent / "dualrank_cache")}
    rows = []
    for held_out in held_out_classes:
        rows.extend(evaluate_loco(image, labels, background, train_region, val_region,
                                 test_region, held_out, config, device, args.use_refine,
                                 not args.skip_ablations, not args.single_pass))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    scalar_fields = list(rows[0])
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=scalar_fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in scalar_fields} for row in rows)
    print("Saved LOCO metrics to %s" % output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
