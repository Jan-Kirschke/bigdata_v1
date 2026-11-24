# Label & Outlier Audit Specification

## Purpose

Detect likely mislabeled or off-distribution images in `dataset_05/` using leak-free Out-of-Fold scoring on frozen CNN embeddings and surface Top-N candidates for human review before any label override is applied.

## Requirements

### Requirement: Frozen Embedding Extraction & Out-of-Fold Scoring

The label audit module (`src/efc/audit/label_audit.py`) SHALL extract normalized feature vectors from a pretrained CNN backbone and compute leak-free Out-of-Fold class probabilities using `StratifiedGroupKFold` grouped by `group_id`.

#### Scenario: Computing OOF probabilities without duplicate leakage
- **WHEN** `run_label_audit(dataset_dir, clean_strategy="clean_v2")` executes
- **THEN** each kept image MUST receive Out-of-Fold probabilities `P_oof(c|x)` from a `LogisticRegression` fold that excluded both the image itself and all images sharing its `group_id`.

### Requirement: Dual Mismatch & Embedding-Outlier Ranking

The label audit module SHALL compute both a Confident-Learning label-mismatch score and cosine-distance embedding-outlier metrics for every audited image.

#### Scenario: Surfacing likely mislabels and off-distribution images
- **WHEN** OOF probabilities and class centroids are evaluated
- **THEN** the audit MUST compute `mismatch_score = max(P_oof[c != y]) - P_oof[y]`, `own_centroid_dist`, `nearest_other_dist`, and `min_all_dist`, ranking the most suspicious candidates first in `reports/label_suspects.csv`.

### Requirement: Visual Suspect Review Gallery

The label audit module SHALL render a static HTML review gallery (`reports/label_suspects.html`) for the Top-N candidates so a human can verify labels before any override is applied.

#### Scenario: Top-N suspect gallery displays evidence and suggested labels
- **WHEN** `python -m efc.audit.label_audit --top 40` finishes
- **THEN** `reports/label_suspects.html` MUST display each suspect photo with its current folder label, `suggested_label`, `mismatch_score`, OOF probabilities, and outlier score, without modifying any file in `dataset_05/`.
