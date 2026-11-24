"""Modulare Phase-1-Schnittstelle für interaktive Tests und Pipelines."""

from .audit import (
    dhash_hex,
    find_duplicates,
    format_audit_terminal,
    inspect_image,
    parse_jpeg_header,
    run_audit,
    scan_dataset,
    write_issues_csv,
    write_report_md,
)
from .gallery import (
    build_gallery,
    format_gallery_terminal,
    load_flagged_images,
    render_gallery_html,
    sample_class_images,
)
from .label_audit import (
    extract_embeddings,
    format_label_audit_terminal,
    render_suspects_gallery,
    run_label_audit,
    score_label_suspects,
    write_suspects_csv,
)

__all__ = [
    "build_gallery",
    "dhash_hex",
    "extract_embeddings",
    "find_duplicates",
    "format_audit_terminal",
    "format_gallery_terminal",
    "format_label_audit_terminal",
    "inspect_image",
    "load_flagged_images",
    "parse_jpeg_header",
    "render_gallery_html",
    "render_suspects_gallery",
    "run_audit",
    "run_label_audit",
    "sample_class_images",
    "scan_dataset",
    "score_label_suspects",
    "write_issues_csv",
    "write_report_md",
    "write_suspects_csv",
]
