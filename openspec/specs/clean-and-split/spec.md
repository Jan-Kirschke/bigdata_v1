# Clean and Split Specification (Phase 2)

## Purpose

Clean dataset entries non-destructively via manifests and produce leak-free, group-stratified splits with a frozen test manifest for fair experiment comparisons.

## Requirements

### Requirement: Non-Destructive Manifest Cleaning

The Phase 2 cleaner (`src/efc/clean_split/`) SHALL evaluate dataset entries via selectable cleaning steps without modifying `dataset_05/` on disk.

#### Scenario: Deduplication and defect filtering via manifest
- **WHEN** a cleaner strategy (e.g. `dedupe_md5`, `clean_v2`, `dedupe_all`, `drop_corrupt`, `drop_blank`, `drop_low_res`) is applied to the dataset scan
- **THEN** excluded items MUST be marked `keep=False` with a `drop_reason`, while raw files in `dataset_05/` remain untouched.

### Requirement: Leak-Free Stratified Splitting

The splitter SHALL assign train/val/test splits strictly before augmentation or oversampling, keeping any duplicate group (`group_id`) within a single split and persisting a frozen `splits/test.csv`.

#### Scenario: Frozen test split prevents leakage and enables fair comparison
- **WHEN** `assign_splits()` generates `splits/test.csv` from cleaned items
- **THEN** no `md5` or `dhash` group MAY span across `train`, `val`, and `test`, and subsequent experiment runs MUST evaluate against the same frozen `splits/test.csv`.

### Requirement: Non-Destructive Human-Verified Label Overrides

Phase 2 (`src/efc/clean_split/`) SHALL support an optional `splits/label_overrides.csv` manifest (`rel_path,corrected_label,action,note`) to apply human-verified `relabel` or `drop` decisions without altering `dataset_05/`.

#### Scenario: Applying train/val overrides while protecting frozen test evaluation
- **WHEN** `RunConfig.label_overrides_csv` is provided to `run_pipeline()`
- **THEN** `relabel` and `drop` actions MUST update only manifest rows in memory (`dataset_05/` untouched), and rows belonging to `splits/test.csv` MUST remain unmodified by default (`allow_test_overrides=False`) to prevent model-driven evaluation bias.
