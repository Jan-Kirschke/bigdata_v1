"""Phase 1: Modulares technisches & Metadaten-Audit für dataset_05 (Stdlib; optional Pillow)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    from PIL import Image, ImageStat  # optional: für Pixel-Decode, Blank-Check & dHash
except ImportError:
    Image = None
    ImageStat = None

TARGET_PER_CLASS = 300
JPG_EXTS = (".jpg", ".jpeg")

_SEVERITY = {
    "invalid_soi": ("ERROR", "31"),
    "truncated_marker": ("ERROR", "31"),
    "truncated_segment": ("ERROR", "31"),
    "invalid_sof": ("ERROR", "31"),
    "no_sof_marker": ("ERROR", "31"),
    "missing_eoi": ("ERROR", "31"),
    "pillow_decode_error": ("ERROR", "31"),
    "blank_image": ("ERROR", "31"),
    "exact_dup_cross_class": ("LEAKAGE", "31"),
    "near_dup_cross_class": ("LEAKAGE", "31"),
    "exact_dup_same_class": ("DUP", "35"),
    "near_dup_same_class": ("DUP", "35"),
    "non_rgb_channels": ("WARN", "33"),
    "low_resolution": ("WARN", "33"),
    "non_jpg_file": ("WARN", "33"),
    "root_unexpected_file": ("WARN", "33"),
}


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


def parse_jpeg_header(data: bytes) -> tuple[str, int | None, int | None, int | None]:
    """Prüft SOI/EOI und liest Breite, Höhe und Kanalzahl aus dem SOF-Marker."""
    if not data.startswith(b"\xff\xd8"):
        return ("invalid_soi", None, None, None)
    has_eoi = data.endswith(b"\xff\xd9")
    i = 2
    n = len(data)
    while i < n - 1:
        if data[i] != 0xFF:
            i += 1
            continue
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        if i + 2 > n:
            return ("truncated_marker", None, None, None)
        seg_len = struct.unpack(">H", data[i : i + 2])[0]
        if seg_len < 2 or i + seg_len > n:
            return ("truncated_segment", None, None, None)
        if marker in (0xC0, 0xC1, 0xC2):
            if seg_len < 8:
                return ("invalid_sof", None, None, None)
            _, h, w, channels = struct.unpack(">BHHB", data[i + 2 : i + 8])
            return ("ok" if has_eoi else "missing_eoi", w, h, channels)
        if marker == 0xDA:  # Start of Scan -> Bilddaten beginnen
            break
        i += seg_len
    return ("no_sof_marker", None, None, None)


def dhash_hex(path: Path) -> str | None:
    """Berechnet 64-Bit-Difference-Hash als Hex (nur wenn Pillow installiert ist)."""
    if Image is None:
        return None
    with Image.open(path) as im:
        im = im.convert("L").resize((9, 8))
        px = list(im.get_flattened_data() if hasattr(im, "get_flattened_data") else im.getdata())
    bits = 0
    for row in range(8):
        off = row * 9
        for col in range(8):
            bits = (bits << 1) | int(px[off + col] > px[off + col + 1])
    return f"{bits:016x}"


def inspect_image(path: Path, rel_path: str, min_dim: int = 200) -> dict[str, Any]:
    """Prüft eine einzelne Datei auf Format, JPEG-Header, Auflösung, Kanäle und Hashes."""
    issues: list[tuple[str, str, str]] = []
    if path.suffix.lower() not in JPG_EXTS:
        issues.append((rel_path, "non_jpg_file", f"Endung={path.suffix or '(keine)'}, {path.stat().st_size} B"))
        return {
            "rel_path": rel_path,
            "is_jpg": False,
            "is_valid_jpg": False,
            "width": None,
            "height": None,
            "channels": None,
            "md5": None,
            "dhash": None,
            "issues": issues,
        }

    data = path.read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    status, w, h, ch = parse_jpeg_header(data)
    if status != "ok":
        issues.append((rel_path, status, f"size={len(data)} B, dims={w}x{h}, ch={ch}"))
    if w is not None and h is not None and (w < min_dim or h < min_dim):
        issues.append((rel_path, "low_resolution", f"{w}x{h}"))
    if ch is not None and ch != 3:
        issues.append((rel_path, "non_rgb_channels", f"channels={ch} (z. B. CMYK/Gray)"))

    dh = None
    if Image is not None:
        try:
            with Image.open(path) as im:
                im.load()
                if ImageStat is not None:
                    stat = ImageStat.Stat(im.convert("L"))
                    if stat.stddev[0] < 12 or stat.mean[0] < 15 or stat.mean[0] > 245:
                        issues.append((rel_path, "blank_image", f"mean={stat.mean[0]:.1f}, std={stat.stddev[0]:.1f}"))
            dh = dhash_hex(path)
        except Exception as exc:
            issues.append((rel_path, "pillow_decode_error", str(exc)[:100]))

    return {
        "rel_path": rel_path,
        "is_jpg": True,
        "is_valid_jpg": status == "ok",
        "width": w,
        "height": h,
        "channels": ch,
        "md5": md5,
        "dhash": dh,
        "issues": issues,
    }


def find_duplicates(
    hash_map: dict[str, list[str]],
    same_class_kind: str = "exact_dup_same_class",
    cross_class_kind: str = "exact_dup_cross_class",
) -> tuple[list[list[str]], list[tuple[str, str, str]]]:
    """Gruppiert identische Hashes und unterscheidet Same-Class- vs. Cross-Class-Duplikate."""
    groups = [sorted(paths) for paths in hash_map.values() if len(paths) > 1]
    issues: list[tuple[str, str, str]] = []
    for group in groups:
        classes_in_group = {g.split("/")[0] for g in group}
        kind = cross_class_kind if len(classes_in_group) > 1 else same_class_kind
        joined = " | ".join(group)
        for rel in group:
            issues.append((rel, kind, joined))
    return groups, issues


def scan_dataset(dataset_dir: Path, min_dim: int = 200) -> dict[str, Any]:
    """Führt alle Phase-1-Checks im Speicher aus und gibt strukturierte Rohdaten zurück."""
    classes = sorted(p.name for p in dataset_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    root_junk = sorted(p.name for p in dataset_dir.iterdir() if p.is_file() and p.name != "README.txt")

    class_counts: Counter[str] = Counter()
    valid_jpg_counts: Counter[str] = Counter()
    dims: Counter[tuple[int | None, int | None]] = Counter()
    channels: Counter[int | None] = Counter()
    md5_map: dict[str, list[str]] = defaultdict(list)
    dhash_map: dict[str, list[str]] = defaultdict(list)
    issues: list[tuple[str, str, str]] = [(fn, "root_unexpected_file", "Nicht-README-Datei im Root") for fn in root_junk]

    for cls in classes:
        for p in sorted((dataset_dir / cls).iterdir()):
            if not p.is_file():
                continue
            class_counts[cls] += 1
            info = inspect_image(p, f"{cls}/{p.name}", min_dim=min_dim)
            issues.extend(info["issues"])
            if not info["is_jpg"]:
                continue
            if info["is_valid_jpg"]:
                valid_jpg_counts[cls] += 1
            dims[(info["width"], info["height"])] += 1
            channels[info["channels"]] += 1
            if info["md5"]:
                md5_map[info["md5"]].append(info["rel_path"])
            if info["dhash"]:
                dhash_map[info["dhash"]].append(info["rel_path"])

    exact_groups, exact_issues = find_duplicates(md5_map, "exact_dup_same_class", "exact_dup_cross_class")
    near_groups, near_issues = find_duplicates(dhash_map, "near_dup_same_class", "near_dup_cross_class")
    issues.extend(exact_issues)
    issues.extend(near_issues)

    return {
        "dataset": dataset_dir.name,
        "pillow_enabled": Image is not None,
        "root_junk": root_junk,
        "classes": {cls: class_counts[cls] for cls in classes},
        "valid_jpg": {cls: valid_jpg_counts[cls] for cls in classes},
        "dims": dims,
        "channels": channels,
        "exact_dup_groups_list": exact_groups,
        "near_dup_groups_list": near_groups,
        "issues": issues,
    }


def write_issues_csv(out_path: Path, issues: list[tuple[str, str, str]]) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rel_path", "issue_type", "detail"])
        writer.writerows(issues)
    return out_path


def write_report_md(out_path: Path, scan: dict[str, Any]) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    classes: dict[str, int] = scan["classes"]
    valid_jpg: dict[str, int] = scan["valid_jpg"]
    dims: Counter = scan["dims"]
    channels: Counter = scan["channels"]
    issues: list[tuple[str, str, str]] = scan["issues"]
    root_junk: list[str] = scan["root_junk"]

    lines = [
        f"# Phase 1 – Fit-for-Training Audit (`{scan['dataset']}`)",
        "",
        f"- **Pillow aktiv (Pixel-Decode & dHash):** {'Ja' if scan['pillow_enabled'] else 'Nein (nur Header/MD5 via Stdlib)'}",
        f"- **Unerwartete Root-Dateien:** {', '.join(root_junk) if root_junk else 'keine'}",
        "",
        "## 1. Klassenverteilung (Soll laut README: ~300)",
        "",
        "| Klasse | Dateien gesamt | Gültige `.jpg` | Abweichung zu 300 |",
        "|---|---:|---:|---:|",
    ]
    for cls, tot in classes.items():
        lines.append(f"| `{cls}` | {tot} | {valid_jpg.get(cls, 0)} | {tot - TARGET_PER_CLASS:+d} |")

    lines += [
        "",
        "## 2. Bildmaße & Kanäle (`.jpg`)",
        "",
        "- **Auflösungen (Top 10):** " + ", ".join(f"`{w}x{h}` ({n}x)" for (w, h), n in dims.most_common(10)),
        "- **Farbkanäle:** " + ", ".join(f"`{ch}ch` ({n}x)" for ch, n in channels.most_common()),
        "",
        "## 3. Auffälligkeiten & Duplikate",
        "",
        f"- **Geloggte Befunde in `issues.csv`:** {len(issues)}",
        f"- **Exakte MD5-Duplikatgruppen:** {len(scan['exact_dup_groups_list'])}",
    ]
    if scan["pillow_enabled"]:
        lines.append(f"- **Exakte dHash-Near-Duplicate-Gruppen:** {len(scan['near_dup_groups_list'])}")
    else:
        lines.append("- **Near-Duplicates (dHash):** nicht geprüft (`pip install pillow` für Pixel-Check).")

    issue_summary = Counter(kind for _, kind, _ in issues)
    if issue_summary:
        lines += ["", "| Befund-Typ | Anzahl |", "|---|---:|"]
        for kind, n in issue_summary.most_common():
            lines.append(f"| `{kind}` | {n} |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def format_audit_terminal(scan: dict[str, Any], out_dir: Path | None = None, *, color: bool | None = None) -> str:
    """Erzeugt eine kompakte, lesbare Terminal-Zusammenfassung für ein Audit-Ergebnis."""
    use_color = _supports_color(color)
    sep = "=" * 66
    sub = "-" * 66
    out = [
        _paint(sep, "1;36", use_color),
        _paint(f"  PHASE 1 · DATA QUALITY AUDIT  ({scan['dataset']})", "1;36", use_color),
        _paint(sep, "1;36", use_color),
        f"  {'Engine':<12} " + (
            _paint("Pillow aktiv (Pixel-Decode + dHash)", "32", use_color)
            if scan["pillow_enabled"]
            else _paint("Stdlib Header/MD5 (Pillow fehlt -> kein dHash)", "33", use_color)
        ),
        f"  {'Root-Junk':<12} " + (
            _paint(", ".join(scan["root_junk"]), "33", use_color) if scan["root_junk"] else _paint("keiner", "32", use_color)
        ),
        "",
        _paint(f"  Klassenverteilung (Soll: ~{TARGET_PER_CLASS})", "1", use_color),
        f"  {'Klasse':<10} {'Gesamt':>7} {'Gültig':>7} {'Diff':>7}   {'Anteil am Soll'}",
        f"  {sub}",
    ]

    for cls, tot in scan["classes"].items():
        ok = scan["valid_jpg"].get(cls, 0)
        diff = tot - TARGET_PER_CLASS
        pct = min(tot / TARGET_PER_CLASS, 1.0)
        filled = round(pct * 16)
        bar = "#" * filled + "." * (16 - filled)
        diff_code = "32" if diff >= 0 else ("31" if tot < 150 else "33")
        diff_str = _paint(f"{diff:+7d}", diff_code, use_color)
        out.append(f"  {cls:<10} {tot:>7} {ok:>7} {diff_str}   [{_paint(bar, diff_code, use_color)}] {tot * 100 // TARGET_PER_CLASS:>3}%")

    dims_str = ", ".join(f"{w}x{h} ({n})" for (w, h), n in scan["dims"].most_common(6)) or "-"
    ch_str = ", ".join(f"{ch}ch ({n})" for ch, n in scan["channels"].most_common()) or "-"
    out += [
        "",
        _paint("  Bildmaße & Kanäle (.jpg)", "1", use_color),
        f"  {'Auflösungen':<12} {dims_str}",
        f"  {'Farbkanäle':<12} {ch_str}",
        "",
        _paint(
            f"  Befunde & Duplikate  ({len(scan['issues'])} Einträge, {len(scan['exact_dup_groups_list'])} MD5-Gruppen)",
            "1",
            use_color,
        ),
    ]

    issue_summary = Counter(kind for _, kind, _ in scan["issues"])
    if not issue_summary:
        out.append("  " + _paint("Keine Auffälligkeiten gefunden.", "32", use_color))
    else:
        out.append(f"  {'Typ':<24} {'Anzahl':>6}   Status")
        out.append(f"  {sub}")
        for kind, n in issue_summary.most_common():
            tag, code = _SEVERITY.get(kind, ("INFO", "36"))
            out.append(f"  {kind:<24} {n:>6}   {_paint(f'[{tag}]', code, use_color)}")

    if out_dir is not None:
        out += [
            "",
            _paint("  Outputs", "1", use_color),
            f"  {'Report':<12} {out_dir / 'report.md'}",
            f"  {'Issues':<12} {out_dir / 'issues.csv'}",
        ]
    out.append(_paint(sep, "1;36", use_color))
    return "\n".join(out)


def run_audit(dataset_dir: Path, out_dir: Path, *, write_files: bool = True, min_dim: int = 200) -> dict[str, Any]:
    """Führt Scan, Report-Erstellung und Rückgabe einer kompakten Summary aus."""
    scan = scan_dataset(dataset_dir, min_dim=min_dim)
    if write_files:
        out_dir.mkdir(parents=True, exist_ok=True)
        write_issues_csv(out_dir / "issues.csv", scan["issues"])
        write_report_md(out_dir / "report.md", scan)
    return {
        "classes": scan["classes"],
        "valid_jpg": scan["valid_jpg"],
        "issues_count": len(scan["issues"]),
        "exact_dup_groups": len(scan["exact_dup_groups_list"]),
        "near_dup_groups": len(scan["near_dup_groups_list"]),
        "scan": scan,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Data Quality Audit")
    parser.add_argument("--data", type=Path, default=Path("dataset_05"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()
    result = run_audit(args.data, args.out)
    print(format_audit_terminal(result["scan"], args.out))


if __name__ == "__main__":
    main()
