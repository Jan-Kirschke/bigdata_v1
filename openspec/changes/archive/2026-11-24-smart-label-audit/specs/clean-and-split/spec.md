# Clean and Split Specification (Delta)

## ADDED Requirements

### Requirement: Non-Destructive Human-Verified Label Overrides

Phase 2 (`src/efc/clean_split/`) SHALL support an optional `splits/label_overrides.csv` manifest (`rel_path,corrected_label,action,note`) to apply human-verified `relabel` or `drop` decisions without altering `dataset_05/`.

#### Scenario: Applying train/val overrides while protecting frozen test evaluation
- **WHEN** `RunConfig.label_overrides_csv` is provided to `run_pipeline()`
- **THEN** `relabel` and `drop` actions MUST update only manifest rows in memory (`dataset_05/` untouched), and rows belonging to `splits/test.csv` MUST remain unmodified by default (`allow_test_overrides=False`) to prevent model-driven evaluation bias.
