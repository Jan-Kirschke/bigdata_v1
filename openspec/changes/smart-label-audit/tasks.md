# Implementation Tasks: smart-label-audit

## 1. Step 1 & 2 – Embedding Extraction, OOF Scoring & Outlier Ranking
- [ ] 1.1 Implement frozen CNN feature extractor (`resnet18` / `efficientnet_b0`) returning L2-normalized embeddings for manifest rows
- [ ] 1.2 Implement leak-free 5-fold `StratifiedGroupKFold` Out-of-Fold `LogisticRegression` scoring (`class_weight="balanced"`)
- [ ] 1.3 Compute `mismatch_score`, `suggested_label`, `own_centroid_dist`, `nearest_other_dist`, and `min_all_dist` per image
- [ ] 1.4 Write `reports/label_suspects.csv` and formatted terminal summary (`format_label_audit_terminal`)

## 2. Step 3a – Human-in-the-Loop Suspect Gallery
- [ ] 2.1 Render `reports/label_suspects.html` showing the Top-N suspects with image, folder label, suggested label, OOF probabilities, and outlier flag
- [ ] 2.2 Add CLI entrypoint `python -m efc.audit.label_audit` (`--top`, `--backbone`, `--clean`, `--out`)

## 3. Step 3b – Non-Destructive Override Integration & Tests
- [ ] 3.1 Implement `apply_label_overrides()` in `src/efc/clean_split/` supporting `relabel` and `drop` from `splits/label_overrides.csv` with `allow_test_overrides=False` default guard
- [ ] 3.2 Wire optional `label_overrides_csv` into `RunConfig` / `run_pipeline()`
- [ ] 3.3 Add unit tests verifying OOF group isolation, synthetic mislabel ranking (suspect ranked top), and `splits/test.csv` protection
- [ ] 3.4 Run `python -m efc.audit.label_audit` on `dataset_05` and verify `blazer/RS2-1200332.jpg` or similar known outliers surface in Top-N
