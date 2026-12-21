# HSI 类内光谱特征实验

在此目录编写和保存用于检验同类别样本是否具有稳定、可区分光谱特征的实验代码。

## 按类别统计光谱

`class_spectral_stats.py` 使用 `rankood.py` 中的数据读取函数读取 `.mat` 影像和真值图，
使用 `rankood.py` 的 `build_splits` 和随机种子抽取每个 ID 类的训练像元（默认每类 50 个），
OOD 类和验证/测试像元不会参与统计。导出每个类别、每个原始波段的训练像元数、均值和标准差，
并为每类生成一张 SVG 光谱图。图中淡蓝线是随机抽取的单像元光谱，红线是类别均值，
橙色范围是均值 ± 1 个标准差。脚本不对光谱做 PCA 或标准化，以保留原始波段数值。
SVG 图可直接用浏览器打开。

```bash
python hsi_spectral_tests/class_spectral_stats.py \
  --data-dir /path/to/WHU-Hi-HanChuan \
  --img-name WHU_Hi_HanChuan.mat \
  --gt-name WHU_Hi_HanChuan_gt.mat \
  --ood-classes 10 11 12 14 15 \
  --train-per-class 50 \
  --val-per-class 50 \
  --seed 0 \
  --out hsi_spectral_tests/class_spectral_stats.csv
```

图像默认写入 `hsi_spectral_tests/class_spectral_plots/`，可用 `--plot-dir` 修改；
`--plot-samples` 可调整每类叠加的单像元曲线数量。数据集类别与 OOD 类别参数应和
`rankood.py` 运行配置一致；设相同 `--seed` 和划分参数即可使用同一批训练像元。
