# EFC Returns Classification (`dataset_05`)

Bildklassifikations-Projekt für die Retourenstation **RS-2 (Bonn)** der EFC: Anhand eines einzelnen Produktfotos soll entschieden werden, ob ein Artikel in die Care-Line (bürsten/dampfen) geht und als was (`jacket`, `blazer`, `hoodie`), oder ob es sich um `other` handelt.

## Geschäftskontext & Fehlerkosten

- **False Negative (`jacket`/`blazer`/`hoodie` -> `other`):** Zerknitterte Ware im Lager und **Kundenbeschwerden** (hohe Fehlerkosten → hoher Outerwear-Recall ist entscheidend).
- **False Positive (`other` -> Care-Line):** Unnötige Prüfung kostet nur **ca. 3 Minuten** (niedrige Fehlerkosten).
- **Klassenverteilung (`dataset_05`):** `blazer` (165), `hoodie` (92), `jacket` (319 inkl. `.DS_Store` & `.HEIC`), `other` (328).

## Projektstruktur

```text
.
├── dataset_05/                 # Read-only Rohdaten (Bilder per .gitignore ausgeschlossen)
├── src/efc/                    # Modulares Python-Paket (Phase 1-4)
│   ├── audit/                  # Phase 1: Daten-Audit, JPEG-Check, MD5/dHash & Galerie
│   ├── clean_split/            # Phase 2: Manifest-Cleaning, Deduplizierung & eingefrorener Test-Split
│   ├── training/               # Phase 3: RGB-Loader, Augmentations, Backbones & Losses
│   ├── evaluation/             # Phase 4: EFC-Kostenmetriken, Threshold-Sweep & runs/-Export
│   └── pipeline.py             # End-to-End Runner (`RunConfig` -> `run_pipeline`)
├── reports/                    # Audit-Berichte (`report.md`, `issues.csv`, `gallery.html`)
├── experiments/                # Schlanke Experiment-Skripte zum Methoden-Vergleich
├── splits/                     # Eingefrorener Test-Split (`test.csv`) für faire Vergleiche
├── runs/                       # Unveränderliche Run-Ergebnisse (`run.json`, `predictions.csv`, `index.json`)
├── dashboard/                  # TypeScript + Vite Vergleichs-Dashboard (statisch auf `runs/`)
├── tests/                      # Unit- & Smoke-Tests (Phase 1-4)
└── openspec/                   # Synchronisierte Spezifikationen (`specs/`) & Archiv
```

## Quickstart

### 1. Python-Environment (`.venv`)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install pillow numpy scikit-learn torch torchvision --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

### 2. Phase 1: Daten-Audit, visuelle Stichprobe & Smart Label-Audit
```powershell
.\.venv\Scripts\python.exe -m efc.audit
.\.venv\Scripts\python.exe -m efc.audit.gallery
.\.venv\Scripts\python.exe -m efc.audit.label_audit --top 40
```

### 3. Phase 2–4: Pipeline testen & Experiment starten
```powershell
# Alle Unit- und Smoke-Tests (Phase 1-4)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Baseline-Experiment ausführen (nutzt splits/test.csv und schreibt nach runs/<run_id>/)
.\.venv\Scripts\python.exe experiments/baseline_resnet18.py

# Alternative Pipeline-Kombination testen (ohne Code-Änderung)
.\.venv\Scripts\python.exe experiments/baseline_resnet18.py --name exp_color --backbone efficientnet_b0 --loss outerwear_boost --aug color_robust --threshold 0.70 --epochs 8
```

### 4. TypeScript-Dashboard starten
```powershell
cd dashboard
npm install
npm run dev
```
Das Dashboard liest `../runs/` und `../dataset_05/` direkt über die Vite-Dev-Middleware und bietet drei Ansichten: **Run-Vergleich** (sortierbar + Baseline-Diff), **Side-by-Side & Thresholds** (4×4/2×2 Confusion Matrix + Care-Kosten-Kurve) und **Fehler-Inspektor** (False Negatives zuerst).
