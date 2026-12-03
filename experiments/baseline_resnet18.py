"""Baseline experiment runner: ResNet18 + weighted CrossEntropy + MD5 dedupe."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from efc import RunConfig, run_pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EFC classification experiment")
    parser.add_argument("--name", default="baseline")
    parser.add_argument("--clean", default="dedupe_md5")
    parser.add_argument("--backbone", default="resnet18")
    parser.add_argument("--loss", default="weighted_ce")
    parser.add_argument("--aug", default="minimal")
    parser.add_argument("--sampler", default="shuffle")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--overrides", type=Path, default=None)
    args = parser.parse_args()

    cfg = RunConfig(
        run_name=args.name,
        clean_strategy=args.clean,
        backbone=args.backbone,
        loss=args.loss,
        augmentation=args.aug,
        sampler=args.sampler,
        epochs=args.epochs,
        batch_size=args.batch_size,
        other_threshold=args.threshold,
        freeze_backbone=args.freeze_backbone,
        label_overrides_csv=args.overrides,
    )
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
