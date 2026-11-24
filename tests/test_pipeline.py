"""Unit and smoke tests for Phase 2-4 modular pipeline."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from efc.clean_split import apply_clean_strategy, assign_splits, build_manifest  # noqa: E402
from efc.evaluation import evaluate_predictions, sweep_thresholds  # noqa: E402
from efc.pipeline import RunConfig, run_pipeline  # noqa: E402


def _write_rgb_jpg(path: Path, color: tuple[int, ...], size: tuple[int, int] = (240, 240), mode: str = "RGB", seed: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new(mode, size, color)
    px = im.load()
    w, h = size
    for x in range(w):
        for y in range(0, h, 8):
            val = ((x * (seed + 3) + y * 5) % 200) + 20
            px[x, y] = (val, color[1], color[2], color[3]) if mode == "CMYK" else (val, (val + seed * 31) % 255, color[2])
    im.save(path, format="JPEG")


class PipelineTests(unittest.TestCase):
    def test_clean_split_no_leakage_and_readonly_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "dataset_05"
            for idx, cls in enumerate(("blazer", "hoodie", "jacket", "other")):
                for n in range(6):
                    _write_rgb_jpg(data / cls / f"{cls}_{n}.jpg", (30 * idx + n * 5, 80, 120), seed=idx * 10 + n + 1)
            # Exact duplicate across classes + non-jpg + CMYK image + blank black frame
            dup_bytes = (data / "jacket" / "jacket_0.jpg").read_bytes()
            (data / "other" / "dup_cross.jpg").write_bytes(dup_bytes)
            (data / "jacket" / "extra.HEIC").write_bytes(b"heic")
            _write_rgb_jpg(data / "blazer" / "cmyk.jpg", (20, 40, 60, 10), mode="CMYK", seed=99)
            Image.new("RGB", (240, 240), (0, 0, 0)).save(data / "other" / "black.jpg", format="JPEG")

            before_files = sorted(p.relative_to(data).as_posix() for p in data.rglob("*") if p.is_file())
            manifest = build_manifest(data)
            cleaned = apply_clean_strategy(manifest, strategy="clean_v2")
            black_row = next(r for r in cleaned if r["rel_path"] == "other/black.jpg")
            self.assertFalse(black_row["keep"])
            self.assertEqual(black_row["drop_reason"], "blank_image")
            frozen = root / "splits" / "test.csv"
            split_rows = assign_splits(cleaned, frozen_test_csv=frozen, seed=42)
            after_files = sorted(p.relative_to(data).as_posix() for p in data.rglob("*") if p.is_file())

            # Raw dataset untouched
            self.assertEqual(before_files, after_files)
            self.assertTrue(frozen.exists())

            # Zero hash/group overlap across splits
            groups_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
            for r in split_rows:
                if r["keep"]:
                    groups_by_split[r["split"]].add(r["group_id"])
            self.assertEqual(groups_by_split["train"] & groups_by_split["test"], set())
            self.assertEqual(groups_by_split["train"] & groups_by_split["val"], set())
            self.assertEqual(groups_by_split["val"] & groups_by_split["test"], set())

    def test_cost_metrics_and_threshold_sweep(self) -> None:
        # Classes: 0=blazer, 1=hoodie, 2=jacket, 3=other
        y_true = np.array([0, 1, 2, 3, 3])
        probs = np.array(
            [
                [0.70, 0.10, 0.10, 0.10],
                [0.10, 0.40, 0.05, 0.45],  # hoodie vs other=0.45
                [0.05, 0.05, 0.20, 0.70],  # FN at 0.5, rescued at 0.80
                [0.10, 0.10, 0.20, 0.60],  # TN at 0.5, FP at 0.80
                [0.05, 0.05, 0.05, 0.85],  # TN
            ]
        )
        m50 = evaluate_predictions(y_true, probs, other_threshold=0.50)
        self.assertEqual(m50["false_negatives_outerwear"], 1)
        self.assertEqual(m50["false_positives_other"], 0)
        self.assertEqual(m50["wasted_care_minutes"], 0)

        sweep = sweep_thresholds(y_true, probs, thresholds=[0.50, 0.80])
        self.assertEqual(sweep[0]["false_negatives_outerwear"], 1)
        self.assertEqual(sweep[1]["false_negatives_outerwear"], 0)
        self.assertEqual(sweep[1]["wasted_care_minutes"], 3)

    def test_end_to_end_smoke_run_writes_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "dataset_05"
            for idx, cls in enumerate(("blazer", "hoodie", "jacket", "other")):
                for n in range(6):
                    mode = "CMYK" if (cls == "blazer" and n == 0) else "RGB"
                    color = (idx * 50, 40, 40, 10) if mode == "CMYK" else (idx * 50 + n * 5, 100, 150)
                    _write_rgb_jpg(data / cls / f"{cls}_{n}.jpg", color, size=(224, 224), mode=mode, seed=idx * 10 + n + 1)

            cfg = RunConfig(
                run_name="smoke",
                dataset_dir=data,
                splits_dir=root / "splits",
                runs_dir=root / "runs",
                clean_strategy="dedupe_md5",
                backbone="resnet18",
                loss="weighted_ce",
                augmentation="minimal",
                pretrained=False,
                epochs=1,
                batch_size=4,
                img_size=64,
            )
            payload = run_pipeline(cfg, verbose=False)
            run_dir = root / "runs" / payload["run_id"]
            self.assertTrue((run_dir / "run.json").exists())
            self.assertTrue((run_dir / "predictions.csv").exists())
            index_data = json.loads((root / "runs" / "index.json").read_text(encoding="utf-8"))
            self.assertEqual(len(index_data["runs"]), 1)
            self.assertEqual(len(payload["confusion_matrix"]), 4)


if __name__ == "__main__":
    unittest.main()
