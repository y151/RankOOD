# Nested feature PL-KD

这是基于 `rank_plkd.py` 的独立实验版本，原脚本保持不变。此版本加入浅/中/深层投影头、
逐层 EMA 类原型、条件 PL 排序蒸馏，以及基于原型的 OOD 分数。

从仓库根目录运行：

```bash
python rank_plkd_nested/rank_plkd_nested.py --smoke-test \
  --score-type feature_logitgap
```

`--score-type feature` 仅使用原型余弦相似度；
`--feature-layers`, `--feature-lambda`, `--feature-temp`,
`--feature-warmup-epochs`, and `--prototype-momentum` configure the feature
distillation and prototypes. `feature_logitgap` 只用 ID 验证集校准特征相似度与
LogitGap。
