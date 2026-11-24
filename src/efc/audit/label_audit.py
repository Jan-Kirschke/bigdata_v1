"""Step 1-3: Frozen CNN embeddings, Out-of-Fold label mismatch scoring & outlier review gallery."""

from __future__ import annotations

import argparse
import csv
import html
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from ..clean_split import CLASSES, apply_clean_strategy, build_manifest
from ..training import ManifestImageDataset, build_backbone, build_transforms
from .audit import _paint, _supports_color


def _strip_head(model: nn.Module, backbone: str) -> nn.Module:
    if backbone == "resnet18":
        model.fc = nn.Identity()
    elif backbone == "efficientnet_b0":
        model.classifier[1] = nn.Identity()
    elif backbone == "convnext_tiny":
        model.classifier[2] = nn.Identity()
    else:
        raise ValueError(f"Unsupported backbone for embedding extraction: '{backbone}'")
    return model


@torch.no_grad()
def extract_embeddings(
    dataset_dir: Path,
    rows: list[dict[str, Any]],
    *,
    backbone: str = "efficientnet_b0",
    pretrained: bool = True,
    img_size: int = 224,
    batch_size: int = 32,
) -> np.ndarray:
    """Extracts L2-normalized frozen CNN feature vectors for manifest rows."""
    _, eval_tf = build_transforms("none", img_size=img_size)
    ds = ManifestImageDataset(dataset_dir, rows, transform=eval_tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _strip_head(build_backbone(backbone, pretrained=pretrained), backbone).to(device)
    model.eval()

    chunks: list[np.ndarray] = []
    for x, _, _ in loader:
        feats = model(x.to(device)).cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(feats, axis=1, keepdims=True)
        chunks.append(feats / np.maximum(norms, 1e-12))
    return np.vstack(chunks) if chunks else np.empty((0, 0), dtype=np.float32)


def score_label_suspects(
    rows: list[dict[str, Any]],
    embeddings: np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Scores each item using leak-free OOF probabilities and embedding centroid distances."""
    if len(rows) == 0:
        return []
    y = np.array([CLASSES.index(r["label"]) for r in rows], dtype=int)
    groups = np.array([r["group_id"] or r["rel_path"] for r in rows])
    num_classes = len(CLASSES)

    min_class_groups = min(len({groups[i] for i in range(len(rows)) if y[i] == c}) for c in set(y.tolist()))
    k = max(2, min(n_splits, min_class_groups))

    oof_probs = np.zeros((len(rows), num_classes), dtype=np.float64)
    dists = np.zeros((len(rows), num_classes), dtype=np.float64)

    splitter = StratifiedGroupKFold(n_splits=k)
    for train_idx, val_idx in splitter.split(embeddings, y, groups):
        clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
        clf.fit(embeddings[train_idx], y[train_idx])
        fold_probs = clf.predict_proba(embeddings[val_idx])
        for col, cls_idx in enumerate(clf.classes_):
            oof_probs[val_idx, int(cls_idx)] = fold_probs[:, col]

        centroids = np.zeros((num_classes, embeddings.shape[1]), dtype=np.float64)
        for c in range(num_classes):
            mask = y[train_idx] == c
            if np.any(mask):
                mean_vec = embeddings[train_idx][mask].mean(axis=0)
                norm = np.linalg.norm(mean_vec)
                centroids[c] = mean_vec / max(norm, 1e-12)
        # Cosine distance on L2-normalized embeddings
        dists[val_idx] = 1.0 - embeddings[val_idx] @ centroids.T

    suspects: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        true_idx = int(y[i])
        probs_i = oof_probs[i]
        other_indices = [c for c in range(num_classes) if c != true_idx]
        best_other = max(other_indices, key=lambda c: float(probs_i[c]))
        pred_idx = int(np.argmax(probs_i))

        own_prob = float(probs_i[true_idx])
        best_other_prob = float(probs_i[best_other])
        mismatch_score = best_other_prob - own_prob

        own_dist = float(dists[i, true_idx])
        nearest_other_dist = min(float(dists[i, c]) for c in other_indices)
        min_all_dist = float(np.min(dists[i]))
        centroid_margin = own_dist - nearest_other_dist
        suspect_score = mismatch_score + 0.5 * max(0.0, centroid_margin)

        suspects.append(
            {
                "rel_path": row["rel_path"],
                "folder_label": CLASSES[true_idx],
                "suggested_label": CLASSES[pred_idx],
                "best_other_label": CLASSES[best_other],
                "own_prob": round(own_prob, 4),
                "best_other_prob": round(best_other_prob, 4),
                "mismatch_score": round(mismatch_score, 4),
                "own_centroid_dist": round(own_dist, 4),
                "nearest_other_dist": round(nearest_other_dist, 4),
                "min_all_dist": round(min_all_dist, 4),
                "suspect_score": round(suspect_score, 4),
                "probs": {CLASSES[c]: round(float(probs_i[c]), 4) for c in range(num_classes)},
            }
        )

    suspects.sort(key=lambda s: (s["suspect_score"], s["min_all_dist"]), reverse=True)
    return suspects


def write_suspects_csv(out_csv: Path, suspects: list[dict[str, Any]]) -> Path:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "rank",
        "rel_path",
        "folder_label",
        "suggested_label",
        "mismatch_score",
        "suspect_score",
        "own_prob",
        "best_other_prob",
        "own_centroid_dist",
        "nearest_other_dist",
        "min_all_dist",
        *[f"prob_{c}" for c in CLASSES],
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for idx, s in enumerate(suspects, start=1):
            row = {k: s[k] for k in fields if k in s}
            row["rank"] = idx
            for c in CLASSES:
                row[f"prob_{c}"] = s["probs"][c]
            writer.writerow(row)
    return out_csv


def render_suspects_gallery(
    dataset_dir: Path,
    suspects: list[dict[str, Any]],
    out_html: Path,
    *,
    top_n: int = 40,
) -> int:
    out_html.parent.mkdir(parents=True, exist_ok=True)
    chosen = suspects[:top_n]
    cards: list[str] = []
    for idx, s in enumerate(chosen, start=1):
        src = os.path.relpath(dataset_dir / s["rel_path"], out_html.parent).replace("\\", "/")
        is_mismatch = s["suggested_label"] != s["folder_label"]
        badge_cls = "mismatch" if is_mismatch else "outlier"
        badge_txt = f"#{idx} {s['folder_label']} → {s['suggested_label']} (Δ={s['mismatch_score']:+.2f})" if is_mismatch else f"#{idx} Outlier (dist={s['min_all_dist']:.2f})"
        prob_bars = "".join(
            f"<div class='p'><span>{c}</span><div class='bar'><i style='width:{s['probs'][c]*100:.0f}%'></i></div><b>{s['probs'][c]*100:.0f}%</b></div>"
            for c in CLASSES
        )
        cards.append(
            "<div class='card'>"
            f"<img src='{html.escape(src)}' loading='lazy' alt='{html.escape(s['rel_path'])}'>"
            f"<div class='badge {badge_cls}'>{html.escape(badge_txt)}</div>"
            f"<div class='cap'>{html.escape(s['rel_path'])}</div>"
            f"{prob_bars}</div>"
        )

    doc = f"""<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8">
<title>Smart Label &amp; Outlier Audit – {html.escape(dataset_dir.name)}</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 24px; background: #f8fafc; color: #1e293b; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 12px; }}
  .card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px; font-size: 12px; }}
  .card img {{ width: 100%; height: 185px; object-fit: contain; background: #f1f5f9; }}
  .cap {{ margin: 6px 0; font-weight: 600; word-break: break-all; }}
  .badge {{ margin-top: 6px; padding: 3px 6px; border-radius: 4px; font-weight: 600; }}
  .mismatch {{ background: #fee2e2; color: #991b1b; }}
  .outlier {{ background: #fef3c7; color: #92400e; }}
  .p {{ display: flex; align-items: center; gap: 6px; margin-top: 3px; font-size: 11px; }}
  .p span {{ width: 42px; }}
  .bar {{ flex: 1; height: 6px; background: #e2e8f0; border-radius: 3px; overflow: hidden; }}
  .bar i {{ display: block; height: 100%; background: #0f62fe; }}
</style>
</head>
<body>
<h1>Smart Label &amp; Outlier Audit (Top {len(chosen)})</h1>
<p>Sortiert nach Out-of-Fold Label-Mismatch + Embedding-Outlier-Score. Bestätigte Korrekturen in <code>splits/label_overrides.csv</code> eintragen.</p>
<div class="grid">{''.join(cards)}</div>
</body>
</html>
"""
    out_html.write_text(doc, encoding="utf-8")
    return len(chosen)


def format_label_audit_terminal(
    suspects: list[dict[str, Any]],
    total_checked: int,
    backbone: str,
    out_dir: Path | None = None,
    *,
    top_n: int = 10,
    color: bool | None = None,
) -> str:
    use_color = _supports_color(color)
    sep = "=" * 72
    sub = "-" * 72
    mismatches = sum(1 for s in suspects if s["mismatch_score"] > 0)
    lines = [
        _paint(sep, "1;36", use_color),
        _paint(f"  SMART LABEL & OUTLIER AUDIT ({backbone}, n={total_checked})", "1;36", use_color),
        _paint(sep, "1;36", use_color),
        f"  {'Verdächtig':<14} {mismatches} Bilder mit OOF mismatch_score > 0",
        "",
        f"  {'#':>2}  {'Datei':<28} {'Ordner':<7} {'Vorschlag':<9} {'Mismatch':>8}  {'Dist'}",
        f"  {sub}",
    ]
    for idx, s in enumerate(suspects[:top_n], start=1):
        m_str = f"{s['mismatch_score']:+8.3f}"
        m_col = _paint(m_str, "31" if s["mismatch_score"] > 0.2 else "33", use_color)
        lines.append(
            f"  {idx:>2}  {s['rel_path']:<28.28} {s['folder_label']:<7} {s['suggested_label']:<9} {m_col}  {s['min_all_dist']:.3f}"
        )
    if out_dir is not None:
        lines += [
            "",
            f"  {'CSV':<14} {out_dir / 'label_suspects.csv'}",
            f"  {'Galerie':<14} {out_dir / 'label_suspects.html'}",
        ]
    lines.append(_paint(sep, "1;36", use_color))
    return "\n".join(lines)


def run_label_audit(
    dataset_dir: Path,
    out_dir: Path,
    *,
    clean_strategy: str = "clean_v2",
    backbone: str = "efficientnet_b0",
    pretrained: bool = True,
    top_n: int = 40,
    n_splits: int = 5,
    seed: int = 42,
    write_files: bool = True,
) -> dict[str, Any]:
    manifest = build_manifest(dataset_dir)
    cleaned = [r for r in apply_clean_strategy(manifest, strategy=clean_strategy) if r["keep"]]
    embeddings = extract_embeddings(dataset_dir, cleaned, backbone=backbone, pretrained=pretrained)
    suspects = score_label_suspects(cleaned, embeddings, n_splits=n_splits, seed=seed)
    if write_files:
        write_suspects_csv(out_dir / "label_suspects.csv", suspects)
        render_suspects_gallery(dataset_dir, suspects, out_dir / "label_suspects.html", top_n=top_n)
    return {
        "total_checked": len(cleaned),
        "mismatches": sum(1 for s in suspects if s["mismatch_score"] > 0),
        "suspects": suspects,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Smart 3-step OOF label & outlier audit")
    parser.add_argument("--data", type=Path, default=Path("dataset_05"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--clean", default="clean_v2")
    parser.add_argument("--backbone", default="efficientnet_b0")
    parser.add_argument("--top", type=int, default=40)
    args = parser.parse_args()
    res = run_label_audit(args.data, args.out, clean_strategy=args.clean, backbone=args.backbone, top_n=args.top)
    print(format_label_audit_terminal(res["suspects"], res["total_checked"], args.backbone, args.out))


if __name__ == "__main__":
    main()
