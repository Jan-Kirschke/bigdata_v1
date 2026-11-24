"""Phase 1: Modulares Modul für die statische HTML-Galerie zur visuellen Prüfung."""

from __future__ import annotations

import argparse
import csv
import html
import os
import random
import sys
from pathlib import Path

JPG_EXTS = (".jpg", ".jpeg")


def _supports_color(color: bool | None = None) -> bool:
    if color is not None:
        return color
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return sys.stdout.isatty()


def _paint(text: str, code: str, use_color: bool) -> str:
    return f"\033[{code}m{text}\033[0m" if use_color else text


def _img_card(rel_img_src: str, title: str, badge: str = "") -> str:
    badge_html = f"<div class='badge'>{html.escape(badge)}</div>" if badge else ""
    return (
        "<div class='card'>"
        f"<img src='{html.escape(rel_img_src)}' loading='lazy' alt='{html.escape(title)}'>"
        f"<div class='cap'>{html.escape(title)}</div>{badge_html}</div>"
    )


def load_flagged_images(dataset_dir: Path, issues_csv: Path) -> list[tuple[str, str, str]]:
    """Liest auffällige .jpg-Einträge aus issues.csv (falls vorhanden)."""
    if not issues_csv.exists():
        return []
    flagged: list[tuple[str, str, str]] = []
    with issues_csv.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rel = row["rel_path"]
            if rel.lower().endswith(JPG_EXTS) and (dataset_dir / rel).exists():
                flagged.append((rel, row["issue_type"], row["detail"]))
    return flagged


def sample_class_images(
    dataset_dir: Path,
    classes: list[str] | None = None,
    samples_per_class: int = 16,
    seed: int = 42,
) -> dict[str, tuple[int, list[Path]]]:
    """Zieht pro Klasse reproduzierbare .jpg-Stichproben: {klasse: (gesamt_jpg, [pfade])}."""
    rng = random.Random(seed)
    if classes is None:
        classes = sorted(p.name for p in dataset_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    sampled: dict[str, tuple[int, list[Path]]] = {}
    for cls in classes:
        imgs = sorted(p for p in (dataset_dir / cls).iterdir() if p.is_file() and p.suffix.lower() in JPG_EXTS)
        chosen = rng.sample(imgs, min(samples_per_class, len(imgs)))
        sampled[cls] = (len(imgs), chosen)
    return sampled


def render_gallery_html(
    dataset_dir: Path,
    out_html: Path,
    flagged: list[tuple[str, str, str]],
    sampled: dict[str, tuple[int, list[Path]]],
    samples_per_class: int = 16,
    seed: int = 42,
) -> tuple[str, int]:
    """Rendert HTML-Dokument und gibt (html_text, kartenanzahl) zurück."""
    sections: list[str] = []
    if flagged:
        cards = [
            _img_card(os.path.relpath(dataset_dir / rel, out_html.parent).replace("\\", "/"), rel, f"{kind}: {detail[:50]}")
            for rel, kind, detail in flagged
        ]
        sections.append(f"<h2>Auffällige Bilder ({len(flagged)})</h2><div class='grid'>{''.join(cards)}</div>")

    total_cards = len(flagged)
    for cls, (total_imgs, chosen) in sampled.items():
        cards = [
            _img_card(os.path.relpath(p, out_html.parent).replace("\\", "/"), f"{cls}/{p.name}")
            for p in chosen
        ]
        total_cards += len(cards)
        sections.append(
            f"<h2>Stichprobe: {html.escape(cls)} ({len(chosen)} von {total_imgs} .jpg)</h2>"
            f"<div class='grid'>{''.join(cards)}</div>"
        )

    doc = f"""<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8">
<title>Phase 1 Visual Audit – {html.escape(dataset_dir.name)}</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 24px; background: #fafafa; color: #222; }}
  h2 {{ margin-top: 32px; border-bottom: 1px solid #ddd; padding-bottom: 6px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 12px; }}
  .card {{ background: #fff; border: 1px solid #ddd; border-radius: 6px; padding: 8px; font-size: 12px; }}
  .card img {{ width: 100%; height: 180px; object-fit: contain; background: #f0f0f0; }}
  .cap {{ margin-top: 6px; font-weight: 600; word-break: break-all; }}
  .badge {{ margin-top: 4px; color: #9b1c1c; background: #fde8e8; padding: 2px 5px; border-radius: 4px; }}
</style>
</head>
<body>
<h1>Phase 1 – Visuelles Audit (Label- &amp; Qualitäts-Check)</h1>
<p>Seed={seed}, Stichproben pro Klasse={samples_per_class}. Prüfe besonders: Fehlsortierungen, Re-Colouring-Artefakte und abgeschnittene Bilder.</p>
{''.join(sections)}
</body>
</html>
"""
    return doc, total_cards


def format_gallery_terminal(
    flagged_count: int,
    sampled: dict[str, tuple[int, list[Path]]],
    total_cards: int,
    out_html: Path,
    seed: int = 42,
    *,
    color: bool | None = None,
) -> str:
    use_color = _supports_color(color)
    sep = "=" * 66
    sample_summary = " | ".join(f"{cls} ({len(chosen)}/{tot})" for cls, (tot, chosen) in sampled.items()) or "-"
    lines = [
        _paint(sep, "1;36", use_color),
        _paint("  PHASE 1 · VISUAL AUDIT GALLERY", "1;36", use_color),
        _paint(sep, "1;36", use_color),
        f"  {'Auffällig':<12} {flagged_count} Karten",
        f"  {'Stichproben':<12} {sample_summary}",
        f"  {'Seed':<12} {seed}",
        f"  {'Output':<12} {_paint(f'{total_cards} Karten -> {out_html}', '32', use_color)}",
        _paint(sep, "1;36", use_color),
    ]
    return "\n".join(lines)


def build_gallery(
    dataset_dir: Path,
    issues_csv: Path,
    out_html: Path,
    samples_per_class: int = 16,
    seed: int = 42,
) -> int:
    out_html.parent.mkdir(parents=True, exist_ok=True)
    flagged = load_flagged_images(dataset_dir, issues_csv)
    sampled = sample_class_images(dataset_dir, samples_per_class=samples_per_class, seed=seed)
    doc, total_cards = render_gallery_html(dataset_dir, out_html, flagged, sampled, samples_per_class, seed)
    out_html.write_text(doc, encoding="utf-8")
    return total_cards


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Visual Audit HTML Gallery")
    parser.add_argument("--data", type=Path, default=Path("dataset_05"))
    parser.add_argument("--issues", type=Path, default=Path("reports/issues.csv"))
    parser.add_argument("--out", type=Path, default=Path("reports/gallery.html"))
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    flagged = load_flagged_images(args.data, args.issues)
    sampled = sample_class_images(args.data, samples_per_class=args.samples, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    doc, count = render_gallery_html(args.data, args.out, flagged, sampled, args.samples, args.seed)
    args.out.write_text(doc, encoding="utf-8")
    print(format_gallery_terminal(len(flagged), sampled, count, args.out, seed=args.seed))


if __name__ == "__main__":
    main()
