"""Phase 2: Non-destructive manifest builder backed by Phase 1 image inspection."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

# Allow importing phase1 when running from repo root without editable install
_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from phase1.audit import inspect_image  # noqa: E402

CLASSES = ("blazer", "hoodie", "jacket", "other")
MANIFEST_FIELDS = [
    "rel_path",
    "label",
    "is_jpg",
    "is_valid_jpg",
    "width",
    "height",
    "channels",
    "md5",
    "dhash",
    "issue_types",
    "group_id",
    "keep",
    "drop_reason",
    "split",
]


def _assign_group_ids(rows: list[dict[str, Any]]) -> None:
    """Links rows sharing identical md5 or dhash into a single leak-free group_id."""
    parent = list(range(len(rows)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen_md5: dict[str, int] = {}
    seen_dhash: dict[str, int] = {}
    for idx, row in enumerate(rows):
        if row["md5"]:
            if row["md5"] in seen_md5:
                union(idx, seen_md5[row["md5"]])
            else:
                seen_md5[row["md5"]] = idx
        if row["dhash"]:
            if row["dhash"] in seen_dhash:
                union(idx, seen_dhash[row["dhash"]])
            else:
                seen_dhash[row["dhash"]] = idx

    roots: dict[int, str] = {}
    for idx, row in enumerate(rows):
        r = find(idx)
        if r not in roots:
            roots[r] = row["md5"] or row["rel_path"]
        row["group_id"] = roots[r]


def build_manifest(dataset_dir: Path, min_dim: int = 200) -> list[dict[str, Any]]:
    """Scans dataset_dir read-only and returns one manifest dict per class file."""
    classes = sorted(p.name for p in dataset_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    rows: list[dict[str, Any]] = []
    for cls in classes:
        for p in sorted((dataset_dir / cls).iterdir()):
            if not p.is_file():
                continue
            rel = f"{cls}/{p.name}"
            info = inspect_image(p, rel, min_dim=min_dim)
            issue_types = sorted({kind for _, kind, _ in info["issues"]})
            rows.append(
                {
                    "rel_path": rel,
                    "label": cls,
                    "is_jpg": info["is_jpg"],
                    "is_valid_jpg": info["is_valid_jpg"],
                    "width": info["width"],
                    "height": info["height"],
                    "channels": info["channels"],
                    "md5": info["md5"] or "",
                    "dhash": info["dhash"] or "",
                    "issue_types": "|".join(issue_types),
                    "group_id": "",
                    "keep": True,
                    "drop_reason": "",
                    "split": "",
                }
            )
    _assign_group_ids(rows)
    return rows


def write_manifest_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in MANIFEST_FIELDS})
    return path


def read_manifest_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = []
        for raw in csv.DictReader(f):
            rows.append(
                {
                    "rel_path": raw["rel_path"],
                    "label": raw["label"],
                    "is_jpg": raw["is_jpg"] == "True",
                    "is_valid_jpg": raw["is_valid_jpg"] == "True",
                    "width": int(raw["width"]) if raw["width"] not in ("", "None") else None,
                    "height": int(raw["height"]) if raw["height"] not in ("", "None") else None,
                    "channels": int(raw["channels"]) if raw["channels"] not in ("", "None") else None,
                    "md5": raw["md5"],
                    "dhash": raw["dhash"],
                    "issue_types": raw["issue_types"],
                    "group_id": raw["group_id"],
                    "keep": raw["keep"] == "True",
                    "drop_reason": raw["drop_reason"],
                    "split": raw["split"],
                }
            )
    return rows
