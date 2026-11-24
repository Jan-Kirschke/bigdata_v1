# Proposal: Modular ML Pipeline & TypeScript Run Comparison Dashboard

## Why

Phase 1 revealed critical dataset constraints in `dataset_05`:
- Severe class imbalance (`hoodie` = 92 files vs. `other` = 328, target ~300).
- Data hygiene issues (8 exact duplicate pairs, 8 CMYK 4-channel JPEGs, 3 `missing_eoi` files, 4 low-res `82x110` thumbnails, `.DS_Store`, `IMG_0815.HEIC`).
- Asymmetric EFC business cost: missing outerwear (`FN`) causes customer complaints, while unnecessary care-line routing (`FP`) costs only ~3 minutes.

To systematically test different cleaning strategies, split/oversampling methods, pretrained backbones, loss functions, and decision thresholds—and compare their trade-offs cleanly—we need a modular Python pipeline (`src/efc/`) paired with a static TypeScript comparison dashboard (`dashboard/`).

## What Changes

- **Phase 2 (`clean_split`)**: Manifest-based dataset cleaning (read-only `dataset_05/`), exact/near deduplication, CMYK-to-RGB normalization, and a single frozen stratified test split (`splits/test.csv`) for fair comparisons.
- **Phase 3 (`training`)**: Registry-driven training pipeline allowing per-phase method swapping (`backbone`, `loss`, `augmentation`, `sampler/class_weights`) via small experiment configs.
- **Phase 4 (`evaluation`)**: Cost-aware evaluation computing macro-F1, per-class recall (highlighting `hoodie`), binary `outerwear_recall`, `wasted_care_minutes` (`FP_other * 3`), and a validation threshold sweep.
- **Run Contract (`runs/`)**: Immutable per-run directories (`runs/<run_id>/run.json` + `predictions.csv`) indexed by `runs/index.json`.
- **Frontend (`dashboard/`)**: Static TypeScript + Vite web app reading `runs/` to compare runs in a sortable table, inspect side-by-side confusion matrices & threshold trade-offs, and review misclassified test photos (false negatives first).

## Impact

- `dataset_05/` remains unmodified and read-only.
- Existing `phase1/` scripts remain intact and compatible; Phase 2 consumes `phase1/issues.csv` or `scan_dataset()` directly.
- New directories to be created during implementation: `src/efc/`, `experiments/`, `splits/`, `runs/` (gitignored), `dashboard/`.
