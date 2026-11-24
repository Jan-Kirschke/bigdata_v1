# EFC Returns Classification (`dataset_05`)

Bildklassifikations-Projekt für die Retourenstation **RS-2 (Bonn)** der EFC: Anhand eines einzelnen Produktfotos soll entschieden werden, ob ein Artikel in die Care-Line (bürsten/dampfen) geht und als was (`jacket`, `blazer`, `hoodie`), oder ob es sich um `other` handelt.

## Geschäftskontext & Fehlerkosten

- **False Negative (`jacket`/`blazer`/`hoodie` -> `other`):** Zerknitterte Ware im Lager und **Kundenbeschwerden** (hohe Fehlerkosten → hoher Outerwear-Recall ist entscheidend).
- **False Positive (`other` -> Care-Line):** Unnötige Prüfung kostet nur **ca. 3 Minuten** (niedrige Fehlerkosten).
- **Klassenverteilung (`dataset_05`):** `blazer` (165), `hoodie` (92), `jacket` (319 inkl. `.DS_Store` & `.HEIC`), `other` (328).

## Projektstruktur

```text
.
├── dataset_05/          # Read-only Rohdaten (Bilder per .gitignore ausgeschlossen)
├── phase1/              # Phase 1: Modulares Daten-Audit, HTML-Galerie & Unit-Tests
│   ├── audit.py         # Technische Integrität, JPEG-Header, MD5/dHash-Duplikate
│   ├── gallery.py       # Statische Browser-Galerie für visuelle Stichproben
│   ├── test_phase1.py   # Unit-Tests (unittest)
│   ├── report.md        # Generierter Audit-Bericht
│   └── issues.csv       # Detaillierte Befundliste
└── openspec/            # Spezifikationen & geplante Änderungen (OpenSpec)
    ├── config.yaml
    ├── specs/data-audit/spec.md
    └── changes/modular-ml-pipeline-and-dashboard/
        ├── proposal.md  # Ziel & Scope für Phase 2-4 + TypeScript-Dashboard
        ├── design.md    # Architektur (src/efc/, runs/ JSON-Contract, dashboard/)
        ├── specs/       # Delta-Specs (clean-and-split, training-and-eval, run-dashboard)
        └── tasks.md     # Umsetzungs-Checkliste
```

## Quickstart (Phase 1)

Funktioniert ohne externe Pakete auf Python 3 (optional `pip install pillow` für Pixel-Decode & `dHash`-Near-Duplicates):

```powershell
# Unit-Tests ausführen
python -m unittest discover -s phase1 -v

# Technisches Audit ausführen -> erzeugt phase1/report.md & phase1/issues.csv
python phase1/audit.py

# Visuelle Stichproben-Galerie erzeugen -> phase1/gallery.html
python phase1/gallery.py
```

Module direkt in eigenen Tests/Notebooks verwenden:

```python
from pathlib import Path
from phase1 import scan_dataset, inspect_image, find_duplicates
```

## Nächste Schritte (OpenSpec)

Die Erweiterung auf austauschbare Cleaning-, Split-, Trainings- und Evaluations-Pipelines (`src/efc/`) sowie das statische TypeScript-Vergleichsdashboard (`dashboard/`) ist in [proposal.md](openspec/changes/modular-ml-pipeline-and-dashboard/proposal.md), [design.md](openspec/changes/modular-ml-pipeline-and-dashboard/design.md) und [tasks.md](openspec/changes/modular-ml-pipeline-and-dashboard/tasks.md) spezifiziert.
