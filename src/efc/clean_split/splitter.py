"""Phase 2: Leak-free stratified group splitting with frozen test manifest."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .manifest import read_manifest_csv, write_manifest_csv


def _group_by_id(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["keep"]:
            groups[row["group_id"] or row["rel_path"]].append(row)
    return list(groups.values())


def assign_splits(
    rows: list[dict[str, Any]],
    *,
    frozen_test_csv: Path | None = None,
    test_ratio: float = 0.18,
    val_ratio: float = 0.18,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Assigns train/val/test splits strictly by group_id without leakage."""
    for row in rows:
        row["split"] = "" if row["keep"] else "dropped"

    groups = _group_by_id(rows)
    test_group_ids: set[str] = set()

    if frozen_test_csv is not None and frozen_test_csv.exists():
        frozen_rows = read_manifest_csv(frozen_test_csv)
        frozen_paths = {r["rel_path"] for r in frozen_rows if r["split"] == "test"}
        frozen_groups = {r["group_id"] for r in frozen_rows if r["split"] == "test" and r["group_id"]}
        for grp in groups:
            gid = grp[0]["group_id"]
            if gid in frozen_groups or any(r["rel_path"] in frozen_paths for r in grp):
                test_group_ids.add(gid)
                for r in grp:
                    r["split"] = "test"

    rng = random.Random(seed)
    by_label: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    for grp in groups:
        gid = grp[0]["group_id"]
        if gid in test_group_ids:
            continue
        # Use sorted primary label for deterministic stratification across groups
        label = grp[0]["label"]
        by_label[label].append(grp)

    for label in sorted(by_label):
        label_groups = by_label[label]
        rng.shuffle(label_groups)
        total_items = sum(len(g) for g in label_groups)
        if not test_group_ids:
            n_test = max(1, round(total_items * test_ratio)) if total_items >= 5 else 0
            picked: list[list[dict[str, Any]]] = []
            picked_items = 0
            remaining: list[list[dict[str, Any]]] = []
            for grp in label_groups:
                if picked_items < n_test:
                    for r in grp:
                        r["split"] = "test"
                    picked.append(grp)
                    picked_items += len(grp)
                else:
                    remaining.append(grp)
            label_groups = remaining

        n_val = max(1, math.ceil(sum(len(g) for g in label_groups) * (val_ratio / max(1e-6, 1.0 - test_ratio)))) if len(label_groups) >= 2 else 0
        val_items = 0
        for grp in label_groups:
            split_name = "val" if val_items < n_val else "train"
            if split_name == "val":
                val_items += len(grp)
            for r in grp:
                r["split"] = split_name

    if frozen_test_csv is not None and not frozen_test_csv.exists():
        test_rows = [r for r in rows if r["split"] == "test"]
        write_manifest_csv(frozen_test_csv, test_rows)

    return rows
