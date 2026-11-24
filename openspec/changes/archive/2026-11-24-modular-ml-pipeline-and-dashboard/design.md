# Design: Modular Pipeline & Static Run Dashboard

## Context

The project runs locally in Python (experiments/training) and Node/TypeScript (comparison dashboard). Keeping Python and TypeScript decoupled via static JSON/CSV files under `runs/` avoids running a backend API or database while keeping every experiment reproducible and comparable.

## Architecture Overview

```text
assesment/
├── dataset_05/                 # Read-only raw images + README.txt
├── phase1/                     # Existing Phase 1 audit & gallery (kept working)
├── src/efc/                    # Modular pipeline package
│   ├── clean_split/            # Manifest builders, cleaners, frozen splitter
│   ├── training/               # Registries: backbones, augmentations, losses
│   ├── evaluation/             # Cost metrics, confusion matrix, threshold sweep
│   └── pipeline.py             # Runs config -> writes runs/<run_id>/
├── experiments/                # Small python scripts selecting method combinations
├── splits/                     # Frozen test manifest (test.csv) & train/val folds
├── runs/                       # Gitignored artifacts read by dashboard
│   ├── index.json
│   └── <run_id>/
│       ├── run.json
│       └── predictions.csv
└── dashboard/                  # Vite + TypeScript SPA
```

## Key Decisions

1. **Manifest-based cleaning (no raw file mutation)**
   - Cleaning steps filter or tag rows in an in-memory/CSV manifest (`rel_path, label, keep, drop_reason, group_id`) rather than deleting/overwriting files in `dataset_05/`.
   - CMYK/4ch conversion and resizing happen on-the-fly in the data loader or into a cached working copy if explicitly enabled.

2. **Frozen test split before any augmentation/oversampling**
   - `splits/test.csv` is generated once from deduplicated images using a fixed seed (`42`) and stratified sampling (~15–20% per class, ensuring `hoodie` has >= 14 test samples).
   - Duplicate groups (`md5` / `dhash`) share a `group_id` so duplicates never leak across train/val/test.

3. **Simple dict registries for interchangeable phase methods**
   - Avoid heavy ML frameworks (Hydra/MLflow/FastAPI). Each phase exposes plain Python functions registered in a dict (e.g., `BACKBONES["resnet18"]`, `LOSSES["weighted_ce"]`, `CLEANERS["dedupe_md5"]`).
   - An experiment is a declarative `RunConfig` dataclass passed to `run_pipeline(config)`.

4. **Static `run.json` + `index.json` contract for TypeScript**
   - Every completed run writes `runs/<run_id>/run.json` and `predictions.csv`, then atomically updates `runs/index.json`.
   - `run.json` contains: `run_id`, `created_at`, `config`, `split_info`, `metrics` (`macro_f1`, `outerwear_recall`, `per_class_recall`, `false_negatives_outerwear`, `wasted_care_minutes`), `confusion_matrix` (4x4, fixed class order `["blazer", "hoodie", "jacket", "other"]`), and `threshold_sweep` (`[{threshold, outerwear_recall, wasted_care_minutes, macro_f1}]`).
   - `dashboard/` serves/reads `runs/` statically via Vite (`public/runs` symlink or dev middleware pointing to `../runs` and `../dataset_05` for error-gallery thumbnails).

## Risks / Mitigations

- **Tiny `hoodie` class (92 images, 91 valid):** Test-set variance is high (~14–18 test hoodies). Mitigation: track `hoodie` recall explicitly per run and optionally record 5-fold CV mean/std in `run.json`.
- **Re-colouring artifacts from EFC:** Aggressive color jitter during training could blur class cues or hurt generalization. Mitigation: include `minimal` vs `color_robust` augmentation presets so the dashboard can verify whether color jitter helps or hurts.
