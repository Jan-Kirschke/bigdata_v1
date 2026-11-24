# Training and Cost-Aware Evaluation Specification (Phases 3 & 4)

## Purpose

Provide registry-driven transfer-learning pipelines and cost-aware EFC evaluation metrics that persist immutable, dashboard-ready run artifacts.

## Requirements

### Requirement: Interchangeable Pipeline Method Registries

The training pipeline (`src/efc/training/` and `src/efc/pipeline.py`) SHALL expose selectable methods per phase (`clean_strategy`, `backbone`, `loss`, `augmentation`, `sampler`) via `RunConfig` so different pipeline combinations can be tested without duplicating training loops.

#### Scenario: Running an experiment swaps methods via RunConfig
- **WHEN** an experiment calls `run_pipeline(RunConfig(backbone="resnet18", loss="weighted_ce", ...))`
- **THEN** the pipeline MUST resolve the named components from their registries, normalize all input images to 3-channel RGB, and train on the train split only.

### Requirement: Cost-Aware Evaluation & Immutable Run Artifacts

The evaluator (`src/efc/evaluation/`) SHALL compute standard and EFC-business metrics and persist each run to an immutable directory `runs/<run_id>/`.

#### Scenario: Run output captures outerwear recall, care-line cost, and threshold sweep
- **WHEN** evaluation finishes on the validation and frozen test splits
- **THEN** `runs/<run_id>/run.json` MUST record `macro_f1`, `per_class_recall`, `outerwear_recall`, `false_negatives_outerwear`, `wasted_care_minutes` (`FP_other * 3`), a `4x4` `confusion_matrix`, and `threshold_sweep`, alongside `predictions.csv` and an updated `runs/index.json`.
