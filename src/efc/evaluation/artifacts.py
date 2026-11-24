"""Phase 4: Immutable run artifact writer (run.json, predictions.csv, index.json) and terminal view."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..clean_split.manifest import CLASSES
from .metrics import OTHER_INDEX, predict_with_other_threshold


def write_run_artifacts(
    runs_dir: Path,
    run_payload: dict[str, Any],
    paths: list[str],
    y_true: np.ndarray,
    probs: np.ndarray,
    other_threshold: float,
) -> Path:
    run_id = run_payload["run_id"]
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    run_json_path = run_dir / "run.json"
    run_json_path.write_text(json.dumps(run_payload, indent=2), encoding="utf-8")

    y_pred = predict_with_other_threshold(probs, other_threshold=other_threshold)
    pred_csv_path = run_dir / "predictions.csv"
    with pred_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rel_path", "true_label", "pred_label", "is_correct", "error_type", *[f"prob_{c}" for c in CLASSES]])
        for i, rel_path in enumerate(paths):
            t_idx = int(y_true[i])
            p_idx = int(y_pred[i])
            t_lbl = CLASSES[t_idx]
            p_lbl = CLASSES[p_idx]
            is_correct = t_idx == p_idx
            if is_correct:
                err_type = "ok"
            elif t_idx != OTHER_INDEX and p_idx == OTHER_INDEX:
                err_type = "fn_outerwear"
            elif t_idx == OTHER_INDEX and p_idx != OTHER_INDEX:
                err_type = "fp_other"
            else:
                err_type = "outerwear_class_confusion"
            writer.writerow(
                [
                    rel_path,
                    t_lbl,
                    p_lbl,
                    str(is_correct).lower(),
                    err_type,
                    *[f"{float(probs[i, c]):.4f}" for c in range(len(CLASSES))],
                ]
            )

    # Rebuild runs/index.json cleanly from existing run.json files
    runs_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for child in sorted(runs_dir.iterdir(), reverse=True):
        rj = child / "run.json"
        if child.is_dir() and rj.exists():
            data = json.loads(rj.read_text(encoding="utf-8"))
            summaries.append(
                {
                    "run_id": data["run_id"],
                    "created_at": data["created_at"],
                    "config": data["config"],
                    "metrics": data["metrics"],
                }
            )
    (runs_dir / "index.json").write_text(json.dumps({"runs": summaries}, indent=2), encoding="utf-8")
    return run_dir


def format_run_terminal(run_payload: dict[str, Any], run_dir: Path | None = None) -> str:
    m = run_payload["metrics"]
    c = run_payload["config"]
    rec = m["per_class_recall"]
    sep = "=" * 66
    lines = [
        sep,
        f"  EFC PIPELINE RUN · {run_payload['run_id']}",
        sep,
        f"  Config       clean={c['clean_strategy']} | backbone={c['backbone']} | loss={c['loss']}",
        f"               aug={c['augmentation']} | sampler={c['sampler']} | other_t={c['other_threshold']}",
        f"  Splits       train={run_payload['split_counts'].get('train', 0)} | val={run_payload['split_counts'].get('val', 0)} | test={run_payload['split_counts'].get('test', 0)}",
        "-" * 66,
        f"  Macro-F1          {m['macro_f1']:.4f}   | Accuracy          {m['accuracy']:.4f}",
        f"  Outerwear-Recall  {m['outerwear_recall']:.4f}   | FN (Complaints)   {m['false_negatives_outerwear']}",
        f"  Wasted Care Min   {m['wasted_care_minutes']} min  | FP ('other'->care) {m['false_positives_other']}",
        "  Per-Class Recall  " + " | ".join(f"{k}={v:.2f}" for k, v in rec.items()),
    ]
    if run_dir is not None:
        lines.append(f"  Artifacts         {run_dir}")
    lines.append(sep)
    return "\n".join(lines)
