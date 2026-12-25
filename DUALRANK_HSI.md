# Dual-rank HSI extension

The original RankOOD implementation remains in `rankood.py`. The added pipeline
uses pixel spectra (not ImageNet weights or RGB patches) and keeps the existing
canonical-ranking, ListMLE, and RankOOD-S functions as its ranking core.

```bash
python train_dualrank.py --data /path/to/scene.mat --held-out-class 3
python eval_ood.py --data /path/to/scene.mat --held-out-classes 3 5
```

`load_hsi` accepts a MAT file containing image/GT arrays, paired MAT files, an
NPZ archive, or an NPY cube paired with a `*_gt.npy` / `*_labels.npy` file.
`eval_ood.py` defaults to one LOCO fold per labeled class, spatial row splitting,
four-pixel gap bands, two-pass gating, and the requested three retrained
ablations. `--skip-ablations` reduces runtime; `--single-pass` uses only the
shared selected-band mask. SLIC refinement is optional and requires
`scikit-image`.

All spectral scores, band selections, distances, normalization, canonical
rankings, feature Gaussians, and reference profiles use ID training-region
pixels only. The validation region contains ID pixels and the held-out class for
calibration/early stopping. The test region is scored after calibration and
never updates model or threshold statistics. Gap pixels are excluded.
