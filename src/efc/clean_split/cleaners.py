"""Phase 2: Interchangeable manifest cleaning steps and strategy registry."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable

CleanerFn = Callable[[list[dict[str, Any]]], None]


def _mark_drop(row: dict[str, Any], reason: str) -> None:
    if row["keep"]:
        row["keep"] = False
        row["drop_reason"] = reason


def drop_non_jpg(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        if not row["is_jpg"]:
            _mark_drop(row, "non_jpg")


def drop_corrupt(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        issues = set(row["issue_types"].split("|")) if row["issue_types"] else set()
        if not row["is_valid_jpg"] or "pillow_decode_error" in issues:
            _mark_drop(row, "corrupt_jpg")


def drop_blank(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        issues = set(row["issue_types"].split("|")) if row["issue_types"] else set()
        if "blank_image" in issues:
            _mark_drop(row, "blank_image")


def drop_low_res(rows: list[dict[str, Any]], min_dim: int = 200) -> None:
    for row in rows:
        w, h = row["width"], row["height"]
        if w is not None and h is not None and (w < min_dim or h < min_dim):
            _mark_drop(row, "low_res")


def dedupe_md5(rows: list[dict[str, Any]]) -> None:
    seen: set[str] = set()
    for row in rows:
        if not row["keep"] or not row["md5"]:
            continue
        if row["md5"] in seen:
            _mark_drop(row, "dup_md5")
        else:
            seen.add(row["md5"])


def dedupe_dhash(rows: list[dict[str, Any]]) -> None:
    seen: set[str] = set()
    for row in rows:
        if not row["keep"] or not row["dhash"]:
            continue
        if row["dhash"] in seen:
            _mark_drop(row, "dup_dhash")
        else:
            seen.add(row["dhash"])


CLEANERS: dict[str, CleanerFn] = {
    "drop_non_jpg": drop_non_jpg,
    "drop_corrupt": drop_corrupt,
    "drop_blank": drop_blank,
    "drop_low_res": drop_low_res,
    "dedupe_md5": dedupe_md5,
    "dedupe_dhash": dedupe_dhash,
}

CLEAN_STRATEGIES: dict[str, list[str]] = {
    "minimal": ["drop_non_jpg", "drop_corrupt"],
    "dedupe_md5": ["drop_non_jpg", "drop_corrupt", "dedupe_md5"],
    "clean_v2": ["drop_non_jpg", "drop_corrupt", "drop_blank", "dedupe_md5"],
    "dedupe_all": ["drop_non_jpg", "drop_corrupt", "drop_blank", "dedupe_md5", "dedupe_dhash"],
    "strict": ["drop_non_jpg", "drop_corrupt", "drop_blank", "dedupe_md5", "dedupe_dhash", "drop_low_res"],
}


def apply_clean_strategy(rows: list[dict[str, Any]], strategy: str = "dedupe_md5") -> list[dict[str, Any]]:
    """Applies a named cleaner pipeline on a copy of rows and returns the updated manifest."""
    if strategy not in CLEAN_STRATEGIES:
        raise ValueError(f"Unknown clean strategy '{strategy}'. Available: {sorted(CLEAN_STRATEGIES)}")
    cleaned = deepcopy(rows)
    for step_name in CLEAN_STRATEGIES[strategy]:
        CLEANERS[step_name](cleaned)
    return cleaned
