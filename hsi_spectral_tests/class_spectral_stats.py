#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""统计标注图中各类别原始光谱的逐波段均值和标准差。"""
from __future__ import annotations

import argparse
import csv
import html
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rankood import build_splits, load_longkou


def write_class_spectral_stats(
    img: np.ndarray, gt: np.ndarray, output_path: Path
) -> None:
    """Write one row per class and band, excluding unlabeled pixels (GT=0)."""
    if img.ndim != 3 or gt.ndim != 2 or img.shape[:2] != gt.shape:
        raise ValueError(
            "Expected img (H,W,B) and matching gt (H,W); "
            "got img=%s, gt=%s" % (img.shape, gt.shape)
        )

    labeled = gt > 0
    if not labeled.any():
        raise ValueError("Ground truth contains no labeled pixels (GT > 0)")
    if not np.isfinite(img[labeled]).all():
        raise ValueError("Labeled pixels contain NaN or infinite spectral values")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["class_id", "pixel_count", "band_index", "mean", "std"]
        )
        for class_id in np.unique(gt[labeled]):
            spectra = img[gt == class_id].astype(np.float64, copy=False)
            means = spectra.mean(axis=0)
            stds = spectra.std(axis=0)
            for band_index, (mean, std) in enumerate(zip(means, stds), start=1):
                writer.writerow(
                    [int(class_id), len(spectra), band_index, mean, std]
                )


def write_class_spectral_plots(
    img: np.ndarray,
    gt: np.ndarray,
    plot_dir: Path,
    samples_per_class: int = 40,
    seed: int = 0,
) -> None:
    """Write dependency-free SVG plots of sampled spectra and class statistics."""
    if samples_per_class < 0:
        raise ValueError("samples_per_class must be non-negative")
    plot_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    width, height = 1000, 620
    left, right, top, bottom = 90, 30, 75, 80
    plot_width, plot_height = width - left - right, height - top - bottom

    for class_id in np.unique(gt[gt > 0]):
        spectra = img[gt == class_id].astype(np.float64, copy=False)
        mean = spectra.mean(axis=0)
        std = spectra.std(axis=0)
        count = min(samples_per_class, len(spectra))
        if count:
            sample_indices = rng.choice(len(spectra), size=count, replace=False)
            samples = spectra[sample_indices]
        else:
            samples = np.empty((0, img.shape[2]), dtype=np.float64)

        low = float(np.min(np.concatenate((mean - std, samples.ravel()))))
        high = float(np.max(np.concatenate((mean + std, samples.ravel()))))
        if high == low:
            padding = max(abs(low) * 0.05, 1.0)
            low, high = low - padding, high + padding
        else:
            padding = (high - low) * 0.05
            low, high = low - padding, high + padding

        def point(index: int, value: float) -> tuple[float, float]:
            x = left + index * plot_width / max(img.shape[2] - 1, 1)
            y = top + (high - value) * plot_height / (high - low)
            return x, y

        def points(values: np.ndarray) -> str:
            return " ".join(
                "%.2f,%.2f" % point(index, float(value))
                for index, value in enumerate(values)
            )

        grid = []
        for fraction in np.linspace(0.0, 1.0, 6):
            y_value = high - fraction * (high - low)
            y = top + fraction * plot_height
            grid.append(
                '<line x1="%d" y1="%.2f" x2="%d" y2="%.2f" '
                'stroke="#dddddd"/><text x="%d" y="%.2f" '
                'text-anchor="end" font-size="13">%.4g</text>'
                % (left, y, width - right, y, left - 12, y + 4, y_value)
            )
        band_ticks = np.unique(
            np.linspace(1, img.shape[2], min(6, img.shape[2]), dtype=int)
        )
        for band in band_ticks:
            x, _ = point(int(band) - 1, low)
            grid.append(
                '<text x="%.2f" y="%d" text-anchor="middle" '
                'font-size="13">%d</text>' % (x, height - bottom + 24, band)
            )

        ribbon = " ".join(
            ["%.2f,%.2f" % point(i, float(v))
             for i, v in enumerate(mean + std)]
            + ["%.2f,%.2f" % point(i, float(v))
               for i, v in reversed(list(enumerate(mean - std)))]
        )
        sample_lines = "\n".join(
            '<polyline points="%s" fill="none" stroke="#7f9db9" '
            'stroke-opacity="0.28" stroke-width="1"/>'
            % points(sample)
            for sample in samples
        )
        title = html.escape(
            "Class %d: %d labeled pixels" % (class_id, len(spectra))
        )
        svg = """<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d"
 viewBox="0 0 %d %d">
<rect width="100%%" height="100%%" fill="white"/>
<text x="%d" y="36" font-size="21" font-family="sans-serif">%s</text>
%s
<polygon points="%s" fill="#f3a64a" fill-opacity="0.28"/>
%s
<polyline points="%s" fill="none" stroke="#d62728" stroke-width="3"/>
<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#333"/>
<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#333"/>
<text x="%d" y="%d" text-anchor="middle" font-size="15">Band index</text>
<text x="22" y="%d" text-anchor="middle" font-size="15"
 transform="rotate(-90 22 %d)">Spectral value</text>
<rect x="%d" y="48" width="14" height="10" fill="#f3a64a"
 fill-opacity="0.45"/><text x="%d" y="58" font-size="13">Mean ± 1 std</text>
<line x1="%d" y1="72" x2="%d" y2="72" stroke="#d62728" stroke-width="3"/>
<text x="%d" y="77" font-size="13">Class mean</text>
<line x1="%d" y1="92" x2="%d" y2="92" stroke="#7f9db9"
 stroke-opacity="0.6"/><text x="%d" y="97" font-size="13">
Sample pixels (n=%d)</text>
</svg>
""" % (
            width, height, width, height, left, title, "\n".join(grid), ribbon,
            sample_lines, points(mean), left, top + plot_height, width - right,
            top + plot_height, left, top, left, top + plot_height,
            left + plot_width / 2, height - 20, top + plot_height / 2,
            top + plot_height / 2, 570, 590, 700, 730, 740, 835, 865, 875,
            count,
        )
        output_path = plot_dir / ("class_%d.svg" % class_id)
        output_path.write_text(svg, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export per-class, per-band HSI spectral statistics."
    )
    parser.add_argument(
        "--data-dir",
        default="/data/why/project/imgs/WHU-Hi-HanChuan",
        help="Directory containing the image and ground-truth .mat files",
    )
    parser.add_argument("--img-name", default="WHU_Hi_HanChuan.mat")
    parser.add_argument("--gt-name", default="WHU_Hi_HanChuan_gt.mat")
    parser.add_argument(
        "--ood-classes",
        type=int,
        nargs="+",
        default=[10, 11, 12, 14, 15],
        help="Original GT class IDs treated as OOD and excluded from training",
    )
    parser.add_argument("--train-per-class", type=int, default=50)
    parser.add_argument("--val-per-class", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out",
        default="hsi_spectral_tests/class_spectral_stats.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--plot-dir",
        default="hsi_spectral_tests/class_spectral_plots",
        help="Directory for per-class SVG plots",
    )
    parser.add_argument(
        "--plot-samples",
        type=int,
        default=40,
        help="Number of individual pixel spectra to overlay per class",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.plot_samples < 0:
        raise ValueError("--plot-samples must be non-negative")
    img, gt = load_longkou(args.data_dir, args.img_name, args.gt_name)
    train, _, _, _, _ = build_splits(
        gt,
        args.ood_classes,
        args.seed,
        args.train_per_class,
        args.val_per_class,
    )
    train_coords = train[0]
    train_gt = np.zeros_like(gt)
    train_y, train_x = train_coords[:, 0], train_coords[:, 1]
    train_gt[train_y, train_x] = gt[train_y, train_x]

    output_path = Path(args.out)
    plot_dir = Path(args.plot_dir)
    write_class_spectral_stats(img, train_gt, output_path)
    write_class_spectral_plots(img, train_gt, plot_dir, args.plot_samples)
    for class_id in np.unique(train_gt[train_gt > 0]):
        print(
            "class %d: %d training pixels"
            % (class_id, int(np.count_nonzero(train_gt == class_id)))
        )
    print("Saved per-band mean/std to %s" % output_path)
    print("Saved per-class SVG plots to %s" % plot_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
