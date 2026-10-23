# Group-aware thermal feature experiments

- Samples/groups: 808 / 95
- Device: cpu
- Protocol: 5-fold StratifiedGroupKFold; group joins filename capture prefixes and exact SHA-256 duplicates; each fold derives percentile label thresholds from training thermal_score values only; fold assignment stratified on original pseudo-labels

- dino_frozen_linear_probe out-of-fold: accuracy 0.5396; balanced accuracy 0.5384; macro F1 0.5391
  - Aggregate classifier fit time across five folds: 0.3827s; fold checkpoints: `fold_checkpoints/dino_frozen_linear_probe_fold1.joblib` through `fold5.joblib`.
- mobilenet_v2_frozen_linear_probe out-of-fold: accuracy 0.4319; balanced accuracy 0.4305; macro F1 0.4319
  - Aggregate classifier fit time across five folds: 0.3835s; fold checkpoints: `fold_checkpoints/mobilenet_v2_frozen_linear_probe_fold1.joblib` through `fold5.joblib`.
- palette_histogram_baseline out-of-fold: accuracy 0.5235; balanced accuracy 0.5212; macro F1 0.5199
  - Aggregate classifier fit time across five folds: 0.2028s; fold checkpoints: `fold_checkpoints/palette_histogram_baseline_fold1.joblib` through `fold5.joblib`.

Metrics measure agreement with fold-specific generated pseudo-labels, not expert-confirmed biological severity. Grouping is inferred from filenames plus exact duplicates; near-duplicates may remain.
