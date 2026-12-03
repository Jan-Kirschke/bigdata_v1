# EFC Returns Classification (`dataset_05`)

Bildklassifikations-Projekt für die Retourenstation **RS-2 (Bonn)** der EFC: Anhand eines einzelnen Produktfotos soll entschieden werden, ob ein Artikel in die Care-Line (bürsten/dampfen) geht und als was (`jacket`, `blazer`, `hoodie`), oder ob es sich um `other` handelt.

## Geschäftskontext & Fehlerkosten

- **False Negative (`jacket`/`blazer`/`hoodie` -> `other`):** Zerknitterte Ware im Lager und **Kundenbeschwerden** (hohe Fehlerkosten → hoher Outerwear-Recall ist entscheidend).
- **False Positive (`other` -> Care-Line):** Unnötige Prüfung kostet nur **ca. 3 Minuten** (niedrige Fehlerkosten).
- **Klassenverteilung (`dataset_05`):** `blazer` (165), `hoodie` (92), `jacket` (319 inkl. `.DS_Store` & `.HEIC`), `other` (328).

## Projektstruktur

```text
.
├── dataset_05/                 # Read-only Rohdaten (lokal entpacken, Bilder per .gitignore ausgeschlossen)
├── src/efc/                    # Modulares Python-Paket (Phase 1-4)
│   ├── audit/                  # Phase 1: Daten-Audit, JPEG-Check, MD5/dHash, Galerie & Label-Audit
│   ├── clean_split/            # Phase 2: Manifest-Cleaning, Deduplizierung & eingefrorener Test-Split
│   ├── training/               # Phase 3: RGB-Loader, Augmentations, Backbones & Losses
│   ├── evaluation/             # Phase 4: EFC-Kostenmetriken, Threshold-Sweep & runs/-Export
│   └── pipeline.py             # End-to-End Runner (`RunConfig` -> `run_pipeline`)
├── reports/                    # Audit-Berichte (`report.md`, `issues.csv`, `label_suspects.csv`)
├── experiments/                # Experiment-CLI (`baseline_resnet18.py`)
├── splits/                     # Eingefrorener Test-Split (`test.csv`) & geprüfte Korrekturen (`label_overrides.csv`)
├── runs/                       # Run-Ergebnisse (`run.json`, `predictions.csv`, `index.json`)
├── dashboard/                  # TypeScript + Vite Dashboard (6 Tabs auf `reports/`, `splits/`, `runs/`)
└── tests/                      # Unit- & Smoke-Tests (Phase 1-4)
```

## Quickstart für Teammitglieder

### 1. Bilddaten herunterladen & entpacken
1. `dataset_05.zip` im TH-Köln-Moodle herunterladen (Moodle-Login erforderlich):  
   https://elearning.iws.th-koeln.de/moodle/pluginfile.php/123482/mod_folder/content/0/dataset_05.zip?forcedownload=1
2. Das Archiv ins Projekt-Root entpacken (vorhandene `dataset_05/README.txt` kann bleiben/überschrieben werden), sodass die Klassenordner **direkt** unter `dataset_05/` liegen:
   ```text
   dataset_05/
   ├── blazer/
   ├── hoodie/
   ├── jacket/
   ├── other/
   └── README.txt
   ```
   *(Hinweis: Kein verschachteltes `dataset_05/dataset_05/`. Die Bilder werden niemals verändert und nicht in Git eingecheckt.)*

### 2. Python-Environment (`.venv`)
Benötigt Python `>= 3.11`.

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install pillow numpy scikit-learn torch torchvision --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

**macOS / Linux:**
```bash
python3 -m venv .venv
.venv/bin/python -m pip install pillow numpy scikit-learn torch torchvision
.venv/bin/python -m pip install -e . --no-deps
```
*(Auf Maschinen mit NVIDIA-GPU kann statt `--extra-index-url .../cpu` das normale `pip install -e .` genutzt werden.)*

### 3. Tests & Experimente starten
*(Auf macOS/Linux jeweils `.venv/bin/python` statt `.\.venv\Scripts\python.exe` verwenden.)*

```powershell
# Unit- und Smoke-Tests (laufen auch ohne entpacktes dataset_05)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Standard-Baseline (ohne Label-Overrides, schreibt nach runs/<run_id>/)
.\.venv\Scripts\python.exe experiments/baseline_resnet18.py

# Empfohlenes Setup mit sauberem Manifest + geprüften Label-Overrides
.\.venv\Scripts\python.exe experiments/baseline_resnet18.py `
  --name effnet_clean `
  --clean clean_v2 `
  --backbone efficientnet_b0 `
  --loss outerwear_boost `
  --aug color_robust `
  --sampler weighted `
  --overrides splits/label_overrides.csv `
  --threshold 0.70 `
  --epochs 8
```

Alle Experimente evaluieren automatisch auf demselben eingefrorenen Test-Split ([`splits/test.csv`](splits/test.csv)); `splits/label_overrides.csv` ändert standardmäßig nur `train`/`val`-Labels.

**Verfügbare CLI-Optionen in `experiments/baseline_resnet18.py`:**
- `--clean`: `minimal` | `dedupe_md5` (Default) | `clean_v2` | `dedupe_all` | `strict`
- `--backbone`: `resnet18` (Default) | `efficientnet_b0` | `convnext_tiny`
- `--loss`: `ce` | `weighted_ce` (Default) | `outerwear_boost`
- `--aug`: `none` | `minimal` (Default) | `color_robust`
- `--sampler`: `shuffle` (Default) | `weighted`
- `--epochs` (Default `4`), `--batch-size` (Default `16`), `--threshold` (Default `0.50`), `--freeze-backbone`, `--overrides <csv>`

### 4. TypeScript-Dashboard starten (`dashboard/`)
```powershell
cd dashboard
npm install
npm run dev
```
Das Dashboard liest `../runs/`, `../reports/`, `../splits/` und `../dataset_05/` direkt über die Vite-Dev-Middleware und führt in **6 Tabs** durch die gesamte Pipeline:
1. **Kontext & Rohdaten** (EFC-Briefing, Klassenverteilung)
2. **Daten-Audit & Cleaning** (`reports/issues.csv` & Cleaning-Strategien)
3. **Embedding Label-Audit** (`reports/label_suspects.csv` prüfen; Entscheidungen speichern direkt in `splits/label_overrides.csv`)
4. **Training & Run-Vergleich** (sortierbare Tabelle + Baseline-Diff auf `runs/`)
5. **Evaluation & Thresholds** (4×4/2×2 Confusion Matrix + Care-Kosten-Kurve)
6. **Fehler-Inspektor** (False Negatives & Fehlklassifikationen mit Bildvorschau)

### 5. Phase 1: Audits bei Bedarf neu erzeugen (optional)
Aktuelle Auswertungen liegen bereits in `reports/`. Zum Neu-Generieren (erfordert entpacktes `dataset_05/`):
```powershell
.\.venv\Scripts\python.exe -m efc.audit
.\.venv\Scripts\python.exe -m efc.audit.gallery
.\.venv\Scripts\python.exe -m efc.audit.label_audit --top 40
```
