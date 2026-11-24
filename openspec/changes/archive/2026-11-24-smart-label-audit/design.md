# Design: 3-Step Embedding & Out-of-Fold Label Audit

## Context

`dataset_05/` contains ~890 valid RGB-convertible `.jpg` images across 4 classes (`blazer`, `hoodie`, `jacket`, `other`). Training full CNNs repeatedly for label-noise detection on CPU takes several minutes per fold, whereas extracting frozen pretrained feature vectors takes < 5 seconds and running 5-fold `LogisticRegression` takes < 1 second.

## Architecture & Data Flow

```text
dataset_05/ + manifest (keep=True)
        │
        ▼  Step 1: Frozen CNN Embeddings (e.g. efficientnet_b0 avgpool, 1280-d)
   [N x D matrix]  ──►  Group/Stratified 5-Fold LogisticRegression (OOF probs)
        │                        │
        ▼                        ▼
  Step 2a: Embedding Outliers   Step 2b: Confident Learning Mismatch
  (cosine dist to centroids)    (P_oof(best_other) - P_oof(folder_label))
        │                        │
        └───────────┬────────────┘
                    ▼
  Step 3a: reports/label_suspects.csv + reports/label_suspects.html (Top-N review)
                    │  (Human inspects & verifies)
                    ▼
  Step 3b: splits/label_overrides.csv ──► Phase 2 manifest override (train/val safe)
```

## Key Technical Decisions

1. **Frozen Backbone Embeddings + `GroupKFold` / `StratifiedGroupKFold`**
   - Extract embeddings using `efficientnet_b0` (features + avgpool -> 1280-dim) or `resnet18` (512-dim), L2-normalized.
   - Use `StratifiedGroupKFold(n_splits=5)` grouped by `group_id` (`md5`/`dhash` from `manifest.py`) so duplicate pairs never leak across OOF folds.
   - Train `LogisticRegression(class_weight="balanced", max_iter=1000)` per fold to prevent majority classes (`other`, `jacket`) from suppressing `hoodie` scores.

2. **Two Orthogonal Suspect Signals**
   - **Mismatch Score (`mismatch_score`):** `max_{c != y} P_oof(c) - P_oof(y)`. Positive high values indicate likely folder mislabels (e.g. denim jacket in `blazer/`).
   - **Centroid Distance (`own_dist`, `nearest_other_dist`, `min_all_dist`):** Cosine distance to each class centroid computed strictly from training-fold embeddings in each fold.
     - `outlier_ratio = own_dist - nearest_other_dist` (> 0 means closer to another class).
     - `global_outlier = min_all_dist` (high value flags non-clothing / multi-item / corrupt photos).
   - Combined rank surfaces both mislabeled items and visual anomalies in the Top-N list.

3. **Non-Destructive Human-in-the-Loop Overrides (`splits/label_overrides.csv`)**
   - Schema: `rel_path,corrected_label,action,note` (`action` in `{relabel, drop}`).
   - Phase 2 (`apply_label_overrides(rows, overrides_csv, include_test=False)`) applies overrides in-memory on the manifest without touching `dataset_05/`.
   - **Evaluation Integrity Guard:** By default (`include_test=False`), overrides apply only to `train`/`val` (or pre-split non-test items) so `splits/test.csv` is never tuned to match model errors. Optionally, a separate `eval_overrides` flag can report *both* `raw_test` and `audited_test` metrics side by side.

## Risks / Mitigations

- **False positives on `hoodie` ↔ `jacket` boundary:** Heavy zip-hoodies or casual jackets legitimately sit near the decision boundary. Mitigation: never auto-relabel; require human confirmation in `label_overrides.csv`.
- **Single-class background bias:** As seen with `hoodie/RS2-1200415.jpg` and `other/RS2-1200523.jpg` (pink sheet background), pretrained features can pick up background similarity. Mitigation: `LogisticRegression` on balanced folds + visual inspection in `label_suspects.html` catches background-driven false alarms.
