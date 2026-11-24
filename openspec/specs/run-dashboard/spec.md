# TypeScript Run Comparison Dashboard Specification

## Purpose

Compare experiment runs, confusion matrices, decision-threshold cost trade-offs, and misclassified test images statically in the browser without a backend service.

## Requirements

### Requirement: Static Run Discovery & Comparison Table

The TypeScript dashboard (`dashboard/`) SHALL load `runs/index.json` and individual `runs/<run_id>/run.json` files statically (with no custom backend server) and render a sortable, filterable comparison table.

#### Scenario: Comparing runs by EFC business metrics
- **WHEN** a user opens the dashboard with multiple completed runs in `runs/`
- **THEN** the table MUST display `run_id`, `backbone`, `clean_strategy`, `loss`, `macro_f1`, `hoodie` recall, `outerwear_recall`, `false_negatives_outerwear`, and `wasted_care_minutes`, highlighting improvements/regressions against a selectable baseline run.

### Requirement: Side-by-Side Confusion Matrix & Threshold Explorer

The dashboard SHALL allow selecting two runs (Run A vs. Run B) to compare their `4x4` and `2x2` (`outerwear` vs. `other`) confusion matrices and `threshold_sweep` trade-off curves.

#### Scenario: Inspecting threshold trade-off between complaints and care-line minutes
- **WHEN** two runs are selected for comparison
- **THEN** the UI MUST render both confusion matrices and plot/list `outerwear_recall` vs. `wasted_care_minutes` across evaluated `other` thresholds.

### Requirement: Misclassification Error Inspector

The dashboard SHALL load `runs/<run_id>/predictions.csv` to display misclassified test images in a filterable grid.

#### Scenario: False negatives prioritized for visual review
- **WHEN** inspecting errors for a selected run
- **THEN** false-negative outerwear items (true `jacket`/`blazer`/`hoodie` predicted as `other`) MUST be filterable and sorted first with true label, predicted label, and class probabilities.
