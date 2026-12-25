"""Hyperspectral image loading and spatially disjoint data utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.io import loadmat


_IMAGE_KEYS = ("data", "img", "image", "cube", "hsi", "indian_pines_corrected",
               "pavia", "salinas", "whu_hi_longkou")
_LABEL_KEYS = ("gt", "label", "labels", "ground_truth", "y", "map")


def _find_array(items: Dict, ndim: int, names: Tuple[str, ...]) -> np.ndarray:
    candidates = [(k, v) for k, v in items.items()
                  if not k.startswith("__") and isinstance(v, np.ndarray)
                  and v.ndim == ndim]
    for name in names:
        for key, value in candidates:
            if key.lower() == name:
                return value
    if not candidates:
        raise ValueError("No %dD array found in input; keys=%s"
                         % (ndim, list(items)))
    if len(candidates) > 1:
        raise ValueError("Ambiguous %dD arrays; specify a MAT file with a known "
                         "image/label key (candidates=%s)"
                         % (ndim, [key for key, _ in candidates]))
    return candidates[0][1]


def _orient_image(image: np.ndarray, labels: np.ndarray):
    if image.shape[:2] == labels.T.shape and image.shape[:2] != labels.shape:
        labels = labels.T
    elif image.shape[1:] == labels.shape:
        image = image.transpose(1, 2, 0)
    elif image.shape[1:] == labels.T.shape:
        image = image.transpose(1, 2, 0)
        labels = labels.T
    if image.shape[:2] != labels.shape:
        raise ValueError("Image and label dimensions do not match: %s vs %s"
                         % (image.shape, labels.shape))
    return image, labels


def load_hsi(path: str, label_path: Optional[str] = None
             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load HSI as float32 (H,W,B), labels as int64 (H,W), and background mask.

    MAT files may contain both arrays or be paired image/GT files. NPY input may
    be a 3D image paired with ``*_gt.npy``/``*_labels.npy`` or a 4D array with
    the label plane as its final channel. NPZ archives are also accepted.
    """
    source = Path(path)
    if source.is_dir():
        mats = sorted(source.glob("*.mat"))
        if len(mats) == 1:
            source = mats[0]
        else:
            raise ValueError("Pass a specific HSI file; directory contains %d MAT files"
                             % len(mats))
    image = labels = None
    if source.suffix.lower() == ".mat":
        payload = loadmat(str(source))
        image = _find_array(payload, 3, _IMAGE_KEYS)
        try:
            labels = _find_array(payload, 2, _LABEL_KEYS)
        except ValueError:
            if label_path is None:
                # Common paired ground-truth naming, e.g. scene.mat -> scene_gt.mat.
                for suffix in ("_gt", "_labels", "_label"):
                    paired = source.with_name(source.stem + suffix + source.suffix)
                    if paired.exists():
                        labels = _find_array(loadmat(str(paired)), 2, _LABEL_KEYS)
                        break
    elif source.suffix.lower() == ".npz":
        with np.load(str(source)) as archive:
            image = _find_array(dict(archive), 3, _IMAGE_KEYS)
            labels = _find_array(dict(archive), 2, _LABEL_KEYS)
    elif source.suffix.lower() == ".npy":
        array = np.load(str(source), mmap_mode="r")
        if array.ndim == 4 and array.shape[-1] >= 2:
            image, labels = array[..., :-1], array[..., -1]
        elif array.ndim == 3:
            image = array
            if label_path is not None:
                labels = np.load(label_path)
            else:
                for suffix in ("_gt.npy", "_labels.npy", "_label.npy"):
                    paired = source.with_name(source.stem + suffix)
                    if paired.exists():
                        labels = np.load(str(paired))
                        break
        else:
            raise ValueError("NPY input must be an HxWxB image or HxWx(B+1) image/label array")
    else:
        raise ValueError("Supported HSI formats are .mat, .npy, and .npz: %s" % source)

    if label_path is not None and labels is None:
        label_file = Path(label_path)
        labels = (loadmat(str(label_file))[label_file.stem]
                  if label_file.suffix.lower() == ".mat"
                  else np.load(str(label_file)))
    if image is None or labels is None:
        raise ValueError("Could not locate both image and label arrays in %s" % source)
    labels = np.asarray(labels).squeeze().astype(np.int64)
    image, labels = _orient_image(np.asarray(image), labels)
    if image.shape[:2] != labels.shape:
        raise ValueError("Image and label dimensions do not match: %s vs %s"
                         % (image.shape, labels.shape))
    image = np.ascontiguousarray(image, dtype=np.float32)
    if not np.isfinite(image).all():
        raise ValueError("HSI contains NaN or infinite values")
    background = labels == 0
    return image, np.ascontiguousarray(labels), background


def spatial_split(height: int, width: int, mode: str = "row",
                  ratio: Tuple[float, float, float] = (0.5, 0.2, 0.3),
                  gap: int = 4) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split the image into contiguous spatial regions separated by ``gap``.

    ``row`` divides along image rows; ``block`` divides into vertical spatial
    strips. Gap pixels are intentionally absent from all masks.
    """
    if height <= 0 or width <= 0 or gap < 0:
        raise ValueError("height/width must be positive and gap non-negative")
    if mode not in ("row", "block"):
        raise ValueError("mode must be 'row' or 'block'")
    if len(ratio) != 3 or any(v <= 0 for v in ratio) or not np.isclose(sum(ratio), 1.0):
        raise ValueError("ratio must contain three positive values summing to one")
    size = height if mode == "row" else width
    usable = size - 2 * gap
    if usable < 3:
        raise ValueError("Spatial dimension is too small for requested gap")
    counts = np.floor(np.asarray(ratio) * usable).astype(int)
    counts[-1] = usable - int(counts[:2].sum())
    bounds = (0, counts[0], counts[0] + gap,
              counts[0] + gap + counts[1],
              counts[0] + 2 * gap + counts[1], size)
    masks = [np.zeros((height, width), dtype=bool) for _ in range(3)]
    for i, (start, end) in enumerate(((bounds[0], bounds[1]),
                                      (bounds[2], bounds[3]),
                                      (bounds[4], bounds[5]))):
        if mode == "row":
            masks[i][start:end, :] = True
        else:
            masks[i][:, start:end] = True
    if np.any(masks[0] & masks[1]) or np.any(masks[1] & masks[2]) or np.any(masks[0] & masks[2]):
        raise AssertionError("Spatial split masks overlap")
    return tuple(masks)


def flatten(X: np.ndarray, Y: np.ndarray, mask: np.ndarray
            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if X.ndim != 3 or Y.shape != X.shape[:2] or mask.shape != Y.shape:
        raise ValueError("Expected X(H,W,B), Y(H,W), and mask(H,W)")
    coord = np.argwhere(mask)
    return (np.ascontiguousarray(X[mask], dtype=np.float32),
            np.ascontiguousarray(Y[mask], dtype=np.int64), coord.astype(np.int64))


def normalize(Xf: np.ndarray, train_mask: np.ndarray):
    """Standardize each band using only rows selected by the train mask."""
    Xf = np.asarray(Xf, dtype=np.float32)
    train_mask = np.asarray(train_mask, dtype=bool)
    if Xf.ndim != 2 or train_mask.shape != (len(Xf),) or not train_mask.any():
        raise ValueError("train_mask must select at least one row of Xf")
    mean = Xf[train_mask].mean(axis=0, dtype=np.float64).astype(np.float32)
    std = Xf[train_mask].std(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(std, 1e-8)
    return (Xf - mean) / std, {"mean": mean, "std": std}
