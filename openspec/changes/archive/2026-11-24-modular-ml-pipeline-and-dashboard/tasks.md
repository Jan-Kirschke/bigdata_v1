# Implementation Tasks: modular-ml-pipeline-and-dashboard

## 1. Environment & Project Scaffold
- [x] 1.1 Create Python environment (`venv` / `pyproject.toml`) with `pillow`, `numpy`, `torch`, `torchvision`, `scikit-learn`
- [x] 1.2 Re-run `python phase1/audit.py` with Pillow active to capture pixel-decode & `dhash` near-duplicate findings
- [x] 1.3 Create `src/efc/` package structure (`clean_split/`, `training/`, `evaluation/`, `pipeline.py`)

## 2. Phase 2 – Manifest Cleaning & Frozen Split
- [x] 2.1 Implement manifest builder reading `dataset_05/` + Phase 1 scan results without mutating raw files
- [x] 2.2 Implement interchangeable cleaner functions (`drop_non_jpg`, `drop_corrupt`, `dedupe_md5`, `dedupe_dhash`, `drop_low_res`)
- [x] 2.3 Implement leak-free stratified splitter grouping by duplicate hash and write frozen `splits/test.csv`
- [x] 2.4 Add unit tests verifying zero hash overlap across splits and read-only `dataset_05/`

## 3. Phase 3 & 4 – Modular Training, Cost Metrics & Run Artifacts
- [x] 3.1 Implement RGB-safe image loader (converting 4ch CMYK to RGB) and augmentation presets (`minimal`, `color_robust`)
- [x] 3.2 Implement backbone registry (`resnet18`, `efficientnet_b0`, `convnext_tiny`) and loss registry (`ce`, `weighted_ce`)
- [x] 3.3 Implement cost-aware evaluator (`outerwear_recall`, `false_negatives_outerwear`, `wasted_care_minutes`, `4x4` confusion matrix, `threshold_sweep`)
- [x] 3.4 Implement `run_pipeline(RunConfig)` writing `runs/<run_id>/run.json`, `predictions.csv`, and updating `runs/index.json`
- [x] 3.5 Run first baseline experiment (`experiments/baseline_resnet18.py`) and verify generated `runs/` artifacts with unit + smoke tests

## 4. TypeScript Run Comparison Dashboard
- [x] 4.1 Scaffold Vite + TypeScript app in `dashboard/` with strict types matching `run.json` and `index.json`
- [x] 4.2 Configure static serving/access to `../runs/` and `../dataset_05/` during local dev & build
- [x] 4.3 Build sortable Run Comparison table with baseline diff highlighting
- [x] 4.4 Build Side-by-Side Confusion Matrix (`4x4` + `2x2` Outerwear vs. `other`) and Threshold Explorer
- [x] 4.5 Build Error Inspector view from `predictions.csv` prioritizing false-negative outerwear items
- [x] 4.6 Verify TypeScript build (`npm run build`) and typecheck (`npx tsc --noEmit`) against sample/real `runs/` output
