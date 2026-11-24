"""Unit tests for 3-step smart label audit and non-destructive label overrides."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from efc.audit import (
    format_label_audit_terminal,
    run_label_audit,
    score_label_suspects,
)
from efc.clean_split import apply_label_overrides


def _write_pattern_jpg(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (64, 64), (seed * 30 % 255, 80, 120))
    px = im.load()
    for x in range(64):
        for y in range(0, 64, 8):
            v = (x * (seed + 2) + y * 5) % 255
            px[x, y] = (v, (v + seed * 17) % 255, 90)
    im.save(path, format="JPEG")


class SmartLabelAuditTests(unittest.TestCase):
    def test_oof_ranking_surfaces_synthetic_mislabel_and_respects_groups(self) -> None:
        rng = np.random.default_rng(42)
        classes = ("blazer", "hoodie", "jacket", "other")
        rows = []
        vecs = []
        for c_idx, cls in enumerate(classes):
            base = np.zeros(16, dtype=np.float32)
            base[c_idx * 4 : (c_idx + 1) * 4] = 1.0
            for n in range(6):
                rows.append({"rel_path": f"{cls}/{cls}_{n}.jpg", "label": cls, "group_id": f"g_{cls}_{n}"})
                # Inject one deliberate mislabel: blazer_0 sits in the jacket cluster
                vec = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0], dtype=np.float32) if (cls == "blazer" and n == 0) else base
                noisy = vec + rng.normal(0, 0.05, size=16).astype(np.float32)
                vecs.append(noisy / np.linalg.norm(noisy))

        suspects = score_label_suspects(rows, np.vstack(vecs), n_splits=5, seed=42)
        top = suspects[0]
        self.assertEqual(top["rel_path"], "blazer/blazer_0.jpg")
        self.assertEqual(top["suggested_label"], "jacket")
        self.assertGreater(top["mismatch_score"], 0.2)

    def test_apply_label_overrides_protects_frozen_test_split(self) -> None:
        rows = [
            {"rel_path": "blazer/a.jpg", "label": "blazer", "keep": True, "drop_reason": "", "split": "train"},
            {"rel_path": "other/b.jpg", "label": "other", "keep": True, "drop_reason": "", "split": "val"},
            {"rel_path": "blazer/c.jpg", "label": "blazer", "keep": True, "drop_reason": "", "split": "test"},
            {"rel_path": "hoodie/d.jpg", "label": "hoodie", "keep": True, "drop_reason": "", "split": "train"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            ov = Path(tmp) / "label_overrides.csv"
            with ov.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["rel_path", "corrected_label", "action", "note"])
                w.writerow(["blazer/a.jpg", "jacket", "relabel", "actually denim jacket"])
                w.writerow(["other/b.jpg", "", "drop", "blank"])
                w.writerow(["blazer/c.jpg", "jacket", "relabel", "in frozen test"])
                w.writerow(["hoodie/d.jpg", "hoodie", "keep", "verified ok"])

            safe = apply_label_overrides(rows, ov, allow_test_overrides=False)
            self.assertEqual(safe[0]["label"], "jacket")
            self.assertFalse(safe[1]["keep"])
            self.assertEqual(safe[1]["split"], "dropped")
            self.assertEqual(safe[2]["label"], "blazer")  # protected!
            self.assertEqual(safe[3]["label"], "hoodie")
            self.assertTrue(safe[3]["keep"])

            with_test = apply_label_overrides(rows, ov, allow_test_overrides=True)
            self.assertEqual(with_test[2]["label"], "jacket")

    def test_run_label_audit_end_to_end_writes_csv_and_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "dataset_05"
            out = root / "reports"
            for idx, cls in enumerate(("blazer", "hoodie", "jacket", "other")):
                for n in range(5):
                    _write_pattern_jpg(data / cls / f"{cls}_{n}.jpg", idx * 10 + n + 1)

            res = run_label_audit(
                data,
                out,
                clean_strategy="clean_v2",
                backbone="resnet18",
                pretrained=False,
                top_n=10,
                n_splits=3,
            )
            self.assertEqual(res["total_checked"], 20)
            self.assertTrue((out / "label_suspects.csv").exists())
            self.assertTrue((out / "label_suspects.html").exists())
            term = format_label_audit_terminal(res["suspects"], res["total_checked"], "resnet18", out, color=False)
            self.assertIn("SMART LABEL & OUTLIER AUDIT", term)


if __name__ == "__main__":
    unittest.main()
