# Data Audit Specification (Phase 1)

## Purpose

Verify whether `dataset_05` photos are technically sound, deduplicated, and visually fit for model training before any splitting or training occurs.

## Requirements

### Requirement: Technical Image & Metadata Inspection

The audit module (`src/efc/audit/audit.py`) SHALL inspect every file in `dataset_05` without external dependencies (with optional Pillow pixel decoding) and report class counts, image dimensions, channel counts, and structural JPEG defects.

#### Scenario: Dataset scan detects format, resolution, channel, blank, and header defects
- **WHEN** `scan_dataset(dataset_dir)` or `python -m efc.audit` runs on `dataset_05`
- **THEN** non-image root files (except `README.txt`), non-`.jpg` files (e.g. `.HEIC`), invalid/truncated JPEG markers, missing EOI markers, pitch-black/near-blank frames (`blank_image`), low-resolution images (`< 200px`), and non-RGB channel counts (`!= 3`, e.g. CMYK) MUST be recorded in `reports/issues.csv` and summarized in `reports/report.md` and terminal output.

### Requirement: Exact & Near Duplicate Detection

The audit module SHALL detect duplicate images via MD5 hashes (and 64-bit dHash when Pillow is installed), distinguishing same-class duplicates from cross-class label leakage.

#### Scenario: Cross-class and same-class duplicates are flagged separately
- **WHEN** two or more `.jpg` files share an identical MD5 or dHash across different class folders
- **THEN** `find_duplicates` MUST emit `exact_dup_cross_class` or `near_dup_cross_class` issues; duplicates within one class folder MUST be tagged `*_same_class`.

### Requirement: Modular Function API & Visual Audit Gallery

Audit functions (`inspect_image`, `find_duplicates`, `scan_dataset`, `run_audit`, `load_flagged_images`, `sample_class_images`, `build_gallery`) SHALL be importable from `efc.audit` and runnable independently of the CLI.

#### Scenario: Visual gallery highlights flagged images alongside class samples
- **WHEN** `build_gallery(...)` or `python -m efc.audit.gallery` runs
- **THEN** a standalone `reports/gallery.html` MUST be generated containing all flagged `.jpg` entries from `reports/issues.csv` plus seeded random samples per class.
