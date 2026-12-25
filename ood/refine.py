"""Optional SLIC superpixel refinement for spatial OOD score maps."""
from __future__ import annotations

import numpy as np


def slic_refine(ood_score: np.ndarray, pc_image: np.ndarray,
                coord: np.ndarray, shape, ratio: float = 0.6,
                n_segments: int = 400) -> np.ndarray:
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("ratio must be in [0,1]")
    try:
        from skimage.segmentation import slic
    except ImportError as exc:
        raise ImportError("SLIC refinement requires scikit-image") from exc
    scores = np.asarray(ood_score)
    coord = np.asarray(coord, dtype=np.int64)
    if pc_image.ndim != 3 or pc_image.shape[:2] != tuple(shape):
        raise ValueError("pc_image must have shape (H,W,components)")
    score_map = np.full(shape, np.nan, dtype=np.float32)
    score_map[coord[:, 0], coord[:, 1]] = scores
    ood_map = np.zeros(shape, dtype=bool)
    ood_map[coord[:, 0], coord[:, 1]] = scores.astype(bool)
    segments = slic(pc_image[..., :min(5, pc_image.shape[-1])],
                    n_segments=n_segments, start_label=0, channel_axis=-1)
    refined = ood_map.copy()
    for segment in np.unique(segments):
        pixels = segments == segment
        valid = pixels & np.isfinite(score_map)
        if valid.any() and float(ood_map[valid].mean()) >= ratio:
            refined[pixels] = True
    return refined[coord[:, 0], coord[:, 1]]
