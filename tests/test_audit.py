"""Unit-Tests für modulare Phase-1-Funktionen, Terminal-Output und HTML-Galerie."""

from __future__ import annotations

import csv
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from efc.audit import (  # noqa: E402
    build_gallery,
    find_duplicates,
    format_audit_terminal,
    format_gallery_terminal,
    inspect_image,
    load_flagged_images,
    parse_jpeg_header,
    run_audit,
    sample_class_images,
    scan_dataset,
)


def make_fake_jpeg(width: int, height: int, channels: int = 3, with_eoi: bool = True) -> bytes:
    sof0 = b"\xff\xc0" + struct.pack(">HBHHB", 8, 8, height, width, channels)
    tail = b"\xff\xda\x00\x04\x00\x00" + (b"\xff\xd9" if with_eoi else b"\x00\x00")
    return b"\xff\xd8" + sof0 + tail


class Phase1Tests(unittest.TestCase):
    def test_parse_jpeg_header(self) -> None:
        self.assertEqual(parse_jpeg_header(make_fake_jpeg(330, 440, 3, True)), ("ok", 330, 440, 3))
        self.assertEqual(parse_jpeg_header(make_fake_jpeg(100, 120, 4, False)), ("missing_eoi", 100, 120, 4))
        self.assertEqual(parse_jpeg_header(b"not_a_jpeg")[0], "invalid_soi")

    def test_inspect_image_and_find_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.jpg"
            p.write_bytes(make_fake_jpeg(80, 100, 4, False))
            info = inspect_image(p, "jacket/bad.jpg")
            self.assertFalse(info["is_valid_jpg"])
            kinds = {k for _, k, _ in info["issues"]}
            self.assertTrue({"missing_eoi", "low_resolution", "non_rgb_channels"} <= kinds)

        groups, dup_issues = find_duplicates({"abc": ["jacket/a.jpg", "other/b.jpg"]})
        self.assertEqual(len(groups), 1)
        self.assertEqual({k for _, k, _ in dup_issues}, {"exact_dup_cross_class"})

    def test_audit_terminal_and_gallery_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "dataset"
            out = root / "out"
            (data / "jacket").mkdir(parents=True)
            (data / "other").mkdir(parents=True)
            (data / ".DS_Store").write_bytes(b"junk")

            dup_bytes = make_fake_jpeg(330, 440, 3, True)
            (data / "jacket" / "a.jpg").write_bytes(dup_bytes)
            (data / "other" / "b.jpg").write_bytes(dup_bytes)
            (data / "jacket" / "bad.jpg").write_bytes(make_fake_jpeg(80, 100, 4, False))
            (data / "jacket" / "raw.HEIC").write_bytes(b"heic")

            scan = scan_dataset(data)
            term = format_audit_terminal(scan, out, color=False)
            self.assertIn("PHASE 1 · DATA QUALITY AUDIT", term)
            self.assertIn("exact_dup_cross_class", term)

            summary = run_audit(data, out)
            self.assertEqual(summary["exact_dup_groups"], 1)
            self.assertEqual(summary["valid_jpg"]["jacket"], 1)

            with (out / "issues.csv").open(encoding="utf-8") as f:
                kinds = {r["issue_type"] for r in csv.DictReader(f)}
            self.assertTrue({"root_unexpected_file", "non_jpg_file", "missing_eoi", "low_resolution", "non_rgb_channels", "exact_dup_cross_class"} <= kinds)

            flagged = load_flagged_images(data, out / "issues.csv")
            sampled = sample_class_images(data, samples_per_class=2, seed=1)
            gal_term = format_gallery_terminal(len(flagged), sampled, 5, out / "gallery.html", seed=1, color=False)
            self.assertIn("PHASE 1 · VISUAL AUDIT GALLERY", gal_term)

            html_path = out / "gallery.html"
            cards = build_gallery(data, out / "issues.csv", html_path, samples_per_class=2, seed=1)
            self.assertGreaterEqual(cards, 3)
            self.assertIn("exact_dup_cross_class", html_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
