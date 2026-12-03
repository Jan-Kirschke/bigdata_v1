# Phase 1 – Fit-for-Training Audit (`dataset_05`)

- **Pillow aktiv (Pixel-Decode & dHash):** Ja
- **Unerwartete Root-Dateien:** .DS_Store

## 1. Klassenverteilung (Soll laut README: ~300)

| Klasse | Dateien gesamt | Gültige `.jpg` | Abweichung zu 300 |
|---|---:|---:|---:|
| `blazer` | 165 | 165 | -135 |
| `hoodie` | 92 | 91 | -208 |
| `jacket` | 319 | 315 | +19 |
| `other` | 328 | 328 | +28 |

## 2. Bildmaße & Kanäle (`.jpg`)

- **Auflösungen (Top 10):** `330x440` (722x), `440x330` (165x), `360x480` (11x), `82x110` (4x)
- **Farbkanäle:** `3ch` (894x), `4ch` (8x)

## 3. Auffälligkeiten & Duplikate

- **Geloggte Befunde in `issues.csv`:** 67
- **Exakte MD5-Duplikatgruppen:** 8
- **Exakte dHash-Near-Duplicate-Gruppen:** 11

| Befund-Typ | Anzahl |
|---|---:|
| `near_dup_same_class` | 18 |
| `exact_dup_same_class` | 16 |
| `non_rgb_channels` | 8 |
| `near_dup_cross_class` | 7 |
| `blank_image` | 5 |
| `low_resolution` | 4 |
| `missing_eoi` | 3 |
| `pillow_decode_error` | 3 |
| `non_jpg_file` | 2 |
| `root_unexpected_file` | 1 |
