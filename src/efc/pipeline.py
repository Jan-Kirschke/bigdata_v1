"""End-to-end modular pipeline orchestrator: Phase 2 -> Phase 3 -> Phase 4 -> runs/."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .clean_split import CLASSES, apply_clean_strategy, apply_label_overrides, assign_splits, build_manifest
from .evaluation import evaluate_predictions, format_run_terminal, sweep_thresholds, write_run_artifacts
from .training import ManifestImageDataset, build_transforms, train_model


@dataclass
class RunConfig:
    run_name: str = "baseline"
    dataset_dir: Path = Path("dataset_05")
    splits_dir: Path = Path("splits")
    runs_dir: Path = Path("runs")
    clean_strategy: str = "dedupe_md5"
    label_overrides_csv: Path | None = None
    allow_test_overrides: bool = False
    split_seed: int = 42
    backbone: str = "resnet18"
    loss: str = "weighted_ce"
    augmentation: str = "minimal"
    sampler: str = "shuffle"
    pretrained: bool = True
    freeze_backbone: bool = False
    epochs: int = 5
    batch_size: int = 16
    lr: float = 3e-4
    img_size: int = 224
    other_threshold: float = 0.50


def run_pipeline(config: RunConfig, *, verbose: bool = True) -> dict[str, Any]:
    raw_manifest = build_manifest(config.dataset_dir)
    cleaned = apply_clean_strategy(raw_manifest, strategy=config.clean_strategy)
    frozen_test_csv = config.splits_dir / "test.csv"
    split_rows = assign_splits(cleaned, frozen_test_csv=frozen_test_csv, seed=config.split_seed)
    split_rows = apply_label_overrides(
        split_rows,
        config.label_overrides_csv,
        allow_test_overrides=config.allow_test_overrides,
    )

    split_counts = dict(Counter(r["split"] for r in split_rows))
    train_rows = [r for r in split_rows if r["split"] == "train"]
    val_rows = [r for r in split_rows if r["split"] == "val"]
    test_rows = [r for r in split_rows if r["split"] == "test"]

    train_tf, eval_tf = build_transforms(config.augmentation, img_size=config.img_size)
    train_ds = ManifestImageDataset(config.dataset_dir, train_rows, transform=train_tf)
    val_ds = ManifestImageDataset(config.dataset_dir, val_rows, transform=eval_tf)
    test_ds = ManifestImageDataset(config.dataset_dir, test_rows, transform=eval_tf)

    train_out = train_model(
        train_ds,
        val_ds,
        test_ds,
        backbone=config.backbone,
        loss_name=config.loss,
        sampler_name=config.sampler,
        pretrained=config.pretrained,
        freeze_backbone=config.freeze_backbone,
        epochs=config.epochs,
        batch_size=config.batch_size,
        lr=config.lr,
        seed=config.split_seed,
    )

    test_metrics = evaluate_predictions(
        train_out["test"]["labels"],
        train_out["test"]["probs"],
        other_threshold=config.other_threshold,
    )
    val_sweep = sweep_thresholds(train_out["val"]["labels"], train_out["val"]["probs"])

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{stamp}_{config.run_name}_{config.backbone}_{config.loss}"

    cfg_dict = asdict(config)
    for key in ("dataset_dir", "splits_dir", "runs_dir", "label_overrides_csv"):
        cfg_dict[key] = str(cfg_dict[key]) if cfg_dict[key] is not None else None

    payload = {
        "run_id": run_id,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "classes": list(CLASSES),
        "config": cfg_dict,
        "split_counts": split_counts,
        "history": train_out["history"],
        "metrics": {k: v for k, v in test_metrics.items() if k not in ("confusion_matrix", "binary_confusion_matrix")},
        "confusion_matrix": test_metrics["confusion_matrix"],
        "binary_confusion_matrix": test_metrics["binary_confusion_matrix"],
        "threshold_sweep": val_sweep,
    }

    run_dir = write_run_artifacts(
        config.runs_dir,
        payload,
        train_out["test"]["paths"],
        train_out["test"]["labels"],
        train_out["test"]["probs"],
        other_threshold=config.other_threshold,
    )
    if verbose:
        print(format_run_terminal(payload, run_dir))
    return payload
