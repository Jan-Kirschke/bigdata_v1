# Proposal: Smart 3-Step Label & Outlier Audit

## Why

Operator-sorted folders in `dataset_05/` contain mislabeled and anomalous items (already observed: a denim jacket `blazer/RS2-1200332.jpg` inside `blazer/`, plus 5 pitch-black frames and frequent `hoodie`/`jacket` boundary errors). Manually inspecting ~900 images is slow and error-prone, especially when label noise in the small `hoodie` class (91 valid images) degrades model training.

Instead of blind manual review or risky automatic relabeling, we can combine pretrained CNN embeddings, Out-of-Fold (OOF) cross-validation, and human-in-the-loop verification to surface the ~30–50 most suspicious items in seconds.

## What Changes

Implement a 3-step smart label-audit capability (`src/efc/audit/label_audit.py` + Phase 2 override integration):

1. **Step 1 – Frozen Embeddings & Out-of-Fold Scoring:** Extract L2-normalized feature vectors from a pretrained backbone (`efficientnet_b0` or `resnet18`) once per image and run group-stratified 5-fold `LogisticRegression` CV (`scikit-learn`) so every image receives unbiased Out-of-Fold class probabilities.
2. **Step 2 – Dual Suspect Ranking (Mismatch + Outlier):** Rank images by:
   - *Label-Mismatch Score (Confident Learning):* `max_{c != y} P_oof(c|x) - P_oof(y|x)` to detect items likely belonging to another class folder.
   - *Embedding-Outlier Score:* Cosine distance to own-class centroid vs. nearest foreign-class centroid (`own_dist - min_other_dist`) and global minimum centroid distance (`min_all_dist`) to flag off-distribution junk.
3. **Step 3 – Human-in-the-Loop Review & Non-Destructive Overrides:** Generate `reports/label_suspects.csv` and a visual review gallery `reports/label_suspects.html` for the Top-N candidates. Confirmed fixes are recorded in `splits/label_overrides.csv` (`relabel` or `drop`) and applied in Phase 2 (`src/efc/clean_split/`) without modifying `dataset_05/` and without biasing `splits/test.csv`.

## Impact

- Reuses installed dependencies (`torch`, `torchvision`, `scikit-learn`, `numpy`); zero new packages needed.
- `dataset_05/` remains strictly read-only.
- Frozen `splits/test.csv` remains protected from model-driven relabeling bias (train/val overrides and optional cleaned-test reporting are explicitly separated).
