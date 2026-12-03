import "./style.css";
import type {
  AuditIssueRow,
  GarmentClass,
  LabelOverrideEntry,
  LabelSuspectRow,
  OverrideAction,
  PredictionRow,
  RunDetail,
  RunIndex,
  RunIndexEntry,
  ThresholdPoint,
} from "./types";

type TabKey = "overview" | "audit" | "labelaudit" | "compare" | "sidebyside" | "errors";
type AuditFilter = "suspects" | "pending" | "confirmed" | "rejected" | "all";
type SortField =
  | "run_id"
  | "outerwear_recall"
  | "hoodie_recall"
  | "macro_f1"
  | "false_negatives_outerwear"
  | "wasted_care_minutes";

const CLASSES: GarmentClass[] = ["blazer", "hoodie", "jacket", "other"];

const state = {
  tab: "overview" as TabKey,
  runs: [] as RunIndexEntry[],
  baselineId: "",
  filterText: "",
  sortField: "outerwear_recall" as SortField,
  sortAsc: false,
  runAId: "",
  runBId: "",
  errorRunId: "",
  errorFilter: "fn_outerwear" as "fn_outerwear" | "fp_other" | "outerwear_class_confusion" | "all_errors",
  detailCache: new Map<string, RunDetail>(),
  predCache: new Map<string, PredictionRow[]>(),
  contextLoaded: false,
  readmeText: "",
  reportMd: "",
  issues: [] as AuditIssueRow[],
  testCount: 0,
  issueTypeFilter: "all",
  auditLoaded: false,
  auditLoadError: "",
  auditSuspects: [] as LabelSuspectRow[],
  overrides: new Map<string, LabelOverrideEntry>(),
  auditFilter: "suspects" as AuditFilter,
  auditClass: "all" as "all" | GarmentClass,
  auditSearch: "",
  auditIndex: 0,
  auditSaveStatus: "",
  auditSaveIsError: false,
};

function esc(value: string): string {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
  return (await res.json()) as T;
}

async function loadRunDetail(runId: string): Promise<RunDetail> {
  const cached = state.detailCache.get(runId);
  if (cached) return cached;
  const detail = await fetchJson<RunDetail>(`/runs/${encodeURIComponent(runId)}/run.json`);
  state.detailCache.set(runId, detail);
  return detail;
}

async function loadPredictions(runId: string): Promise<PredictionRow[]> {
  const cached = state.predCache.get(runId);
  if (cached) return cached;
  const res = await fetch(`/runs/${encodeURIComponent(runId)}/predictions.csv`);
  if (!res.ok) throw new Error(`HTTP ${res.status} loading predictions.csv`);
  const text = await res.text();
  const lines = text.trim().split(/\r?\n/).slice(1);
  const rows: PredictionRow[] = lines
    .filter((l) => l.length > 0)
    .map((line) => {
      const [rel_path, true_label, pred_label, is_correct, error_type, p0, p1, p2, p3] = line.split(",");
      return {
        rel_path,
        true_label: true_label as GarmentClass,
        pred_label: pred_label as GarmentClass,
        is_correct: is_correct === "true",
        error_type: error_type as PredictionRow["error_type"],
        probs: {
          blazer: Number(p0),
          hoodie: Number(p1),
          jacket: Number(p2),
          other: Number(p3),
        },
      };
    });
  state.predCache.set(runId, rows);
  return rows;
}

function fmtDiff(val: number, base: number, higherBetter: boolean, digits = 3, unit = ""): string {
  if (!state.baselineId) return "";
  const delta = val - base;
  if (Math.abs(delta) < 1e-6) return "";
  const isGood = higherBetter ? delta > 0 : delta < 0;
  const sign = delta > 0 ? "+" : "";
  return `<span class="${isGood ? "diff-good" : "diff-bad"}">(${sign}${delta.toFixed(digits)}${unit})</span>`;
}

function getMetricValue(r: RunIndexEntry, field: SortField): number | string {
  switch (field) {
    case "run_id":
      return r.run_id;
    case "outerwear_recall":
      return r.metrics.outerwear_recall;
    case "hoodie_recall":
      return r.metrics.per_class_recall.hoodie ?? 0;
    case "macro_f1":
      return r.metrics.macro_f1;
    case "false_negatives_outerwear":
      return r.metrics.false_negatives_outerwear;
    case "wasted_care_minutes":
      return r.metrics.wasted_care_minutes;
  }
}

function explainBox(title: string, bodyHtml: string): string {
  return `<div class="explain-box"><strong>${esc(title)}</strong><p>${bodyHtml}</p></div>`;
}

function nextStepNav(nextTab: TabKey, label: string): string {
  return `<div class="step-nav"><button class="btn-next" data-goto-tab="${nextTab}">Weiter: ${esc(label)} →</button></div>`;
}

async function loadPipelineContext(): Promise<void> {
  if (state.contextLoaded) return;
  const [readmeRes, reportRes, issuesRes, testRes] = await Promise.all([
    fetch("/dataset_05/README.txt"),
    fetch("/reports/report.md"),
    fetch("/reports/issues.csv"),
    fetch("/splits/test.csv"),
  ]);
  state.readmeText = readmeRes.ok ? await readmeRes.text() : "dataset_05/README.txt nicht gefunden.";
  state.reportMd = reportRes.ok ? await reportRes.text() : "";
  if (issuesRes.ok) {
    state.issues = parseCsvRows(await issuesRes.text())
      .slice(1)
      .filter((r) => r.length >= 2)
      .map((r) => ({ rel_path: r[0] ?? "", issue_type: r[1] ?? "", detail: r[2] ?? "" }));
  }
  if (testRes.ok) {
    state.testCount = Math.max(0, parseCsvRows(await testRes.text()).length - 1);
  }
  state.contextLoaded = true;
}

function parseClassCountsFromReport(md: string): Array<{ cls: string; total: number; valid: number; delta: string }> {
  const rows: Array<{ cls: string; total: number; valid: number; delta: string }> = [];
  for (const line of md.split(/\r?\n/)) {
    const m = line.match(/^\|\s*`?(blazer|hoodie|jacket|other)`?\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([^|]+)\|/);
    if (m) rows.push({ cls: m[1], total: Number(m[2]), valid: Number(m[3]), delta: m[4].trim() });
  }
  return rows;
}

async function renderOverviewView(): Promise<string> {
  await loadPipelineContext();
  const classRows = parseClassCountsFromReport(state.reportMd);
  const totalFiles = classRows.reduce((s, r) => s + r.total, 0);
  const bestRun = [...state.runs].sort((a, b) => b.metrics.macro_f1 - a.metrics.macro_f1)[0];

  const steps: Array<{ tab: TabKey; num: string; title: string; desc: string }> = [
    { tab: "overview", num: "Schritt 1", title: "Kontext & Rohdaten", desc: "Aufgabe der Station RS-2, Fehlerkosten & Ausgangslage aus dataset_05/README.txt." },
    { tab: "audit", num: "Schritt 2", title: "Daten-Audit & Cleaning", desc: "Fit-for-Training-Prüfung (JPG, Kanäle, Blank, MD5/dHash-Duplikate) & Leak-freier Split." },
    { tab: "labelaudit", num: "Schritt 3", title: "Embedding Label-Audit", desc: "Frozen CNN + Out-of-Fold Score findet fehlbenannte Ordnerbilder ohne Test-Leakage." },
    { tab: "compare", num: "Schritt 4", title: "Training & Run-Vergleich", desc: "Backbones, Losses, Augmentations & Sampler systematisch gegen die Baseline testen." },
    { tab: "sidebyside", num: "Schritt 5", title: "Evaluation & Thresholds", desc: "4×4 & 2×2 Confusion-Matrix sowie Schwelle P(other) ≥ t für Kosten-Trade-off." },
    { tab: "errors", num: "Schritt 6", title: "Fehler-Inspektor", desc: "Konkrete Test-Fehlklassifikationen (FN zuerst) visuell prüfen für nächste Iterationen." },
  ];

  return `
    <section class="panel">
      ${explainBox(
        "Worum geht es in diesem Projekt? (Aufgabe aus dataset_05/README.txt)",
        "An der Retourenstation <b>RS-2 (Bonn)</b> fotografiert eine feste Kamera zurückgesendete Kleidung. Ein Modell soll anhand eines Fotos entscheiden, ob der Artikel in die <b>Care-Line (bürsten/dampfen)</b> muss und zu welcher Klasse er gehört (<code>blazer</code>, <code>hoodie</code>, <code>jacket</code>) – alles andere ist <code>other</code>. <b>Wichtig:</b> Bevor trainiert wird, musste geprüft werden, ob die Rohdaten überhaupt trainierbar sind."
      )}
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">False Negative (Outerwear → other)</div>
          <div class="kpi-val" style="color:var(--bad)">Hohe Kosten</div>
          <div class="kpi-sub">Zerknitterte Ware im Lager → Kundenbeschwerde</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">False Positive (other → Care-Line)</div>
          <div class="kpi-val" style="color:var(--warn)">~3 Minuten</div>
          <div class="kpi-sub">Niedrige Kosten (unnötiger Care-Line-Check)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Rohdaten gesamt / Test-Split</div>
          <div class="kpi-val">${totalFiles || "904"} Bilder</div>
          <div class="kpi-sub">Davon ${state.testCount || 161} fest in <code>splits/test.csv</code> eingefroren</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Aktuell bester Run (Macro-F1)</div>
          <div class="kpi-val" style="color:var(--good)">${bestRun ? bestRun.metrics.macro_f1.toFixed(3) : "–"}</div>
          <div class="kpi-sub">${bestRun ? `Outerwear-Recall ${(bestRun.metrics.outerwear_recall * 100).toFixed(1)}% (${esc(bestRun.config.backbone)})` : "Noch kein Run"}</div>
        </div>
      </div>
    </section>

    <section class="panel">
      <h3>Pipeline-Überblick (von links nach rechts durchklicken)</h3>
      <div class="pipeline-flow">
        ${steps
          .map(
            (s) => `
          <button class="flow-step" data-goto-tab="${s.tab}">
            <div class="flow-num">${s.num}</div>
            <div class="flow-title">${esc(s.title)}</div>
            <div class="flow-desc">${esc(s.desc)}</div>
          </button>`
          )
          .join("")}
      </div>
    </section>

    <div class="two-col">
      <section class="panel">
        <h3>Klassenverteilung vs. Stations-Notiz („~300 Fotos pro Klasse“)</h3>
        <p style="font-size:12px;color:var(--muted)">Die Stations-Notiz versprach ~300 Fotos je Klasse. Das Audit zeigt jedoch starke Unwucht – besonders <code>hoodie</code> ist stark unterrepräsentiert (91 gültige JPGs) → deshalb später <code>weighted</code> Sampler &amp; gewichtete Losses.</p>
        <table>
          <thead><tr><th>Klasse</th><th class="num">Dateien</th><th class="num">Gültige .jpg</th><th class="num">Abweichung zu 300</th></tr></thead>
          <tbody>
            ${
              classRows.length > 0
                ? classRows
                    .map(
                      (r) =>
                        `<tr><td><b>${esc(r.cls)}</b></td><td class="num">${r.total}</td><td class="num">${r.valid}</td><td class="num">${esc(r.delta)}</td></tr>`
                    )
                    .join("")
                : `<tr><td colspan="4" class="empty">reports/report.md nicht geladen</td></tr>`
            }
          </tbody>
        </table>
      </section>
      <section class="panel">
        <h3>Original-Briefing: <code>dataset_05/README.txt</code></h3>
        <p style="font-size:12px;color:var(--muted)">Hinweis aus „Image sources“: Bilder wurden von EFC u. a. <b>re-coloured</b> – daher testen wir im Training gezielt farb-robuste Augmentations (<code>color_robust</code>).</p>
        <pre class="readme-box">${esc(state.readmeText)}</pre>
      </section>
    </div>
    ${nextStepNav("audit", "2. Daten-Audit & Cleaning")}
  `;
}

const ISSUE_EXPLANATIONS: Record<string, string> = {
  near_dup_same_class: "Perceptual dHash identisch in gleicher Klasse → Risiko für Train/Test-Leakage ohne Group-Split.",
  exact_dup_same_class: "Byte-identisches Bild (gleiche MD5) → würde Trainings-Gewichte verzerren (mit dedupe_md5 entfernt).",
  near_dup_cross_class: "Gleiches Motiv (dHash) in verschiedenen Ordnern → Label-Konflikt! Per group_id gekoppelt.",
  non_rgb_channels: "4-Kanal-Bild (RGBA/CMYK) statt 3-Kanal RGB → im Dataset-Loader explizit zu RGB konvertiert.",
  blank_image: "Fast komplett einfarbig/leer (sehr niedrige Standardabweichung) → unbrauchbar, mit clean_v2 gedroppt.",
  low_resolution: "Sehr kleine Auflösung (z. B. 82×110) → optional per strict-Strategie filterbar.",
  missing_eoi: "JPEG-Endmarker fehlt (abgeschnittene Datei) → mit corrupt-Filter gedroppt.",
  pillow_decode_error: "Datei nicht dekodierbar → würde Training crashen, automatisch gedroppt.",
  non_jpg_file: "Kein .jpg (z. B. .HEIC oder .DS_Store) → von Pipeline ausgeschlossen.",
  root_unexpected_file: "Unerwartete Systemdatei (.DS_Store) im Dataset-Root → beim Einlesen ignoriert.",
};

async function renderAuditView(): Promise<string> {
  await loadPipelineContext();
  const counts = new Map<string, number>();
  for (const row of state.issues) {
    counts.set(row.issue_type, (counts.get(row.issue_type) ?? 0) + 1);
  }
  const typesSorted = [...counts.entries()].sort((a, b) => b[1] - a[1]);
  const filteredIssues =
    state.issueTypeFilter === "all"
      ? state.issues
      : state.issues.filter((i) => i.issue_type === state.issueTypeFilter);

  return `
    <section class="panel">
      ${explainBox(
        "Phase 1 & 2: Warum erst prüfen & bereinigen, bevor ein Modell trainiert wird?",
        "Rohe Ordnerbilder enthalten korrupte Dateien (.HEIC, abgeschnittene JPEGs), leere Bilder, 4-Kanal-Bilder und exakte/nahe Duplikate. Würde man direkt splitten, könnten identische Bilder gleichzeitig im Training und im Test landen (<b>Data Leakage</b>). Deshalb baut Phase 2 zuerst ein Manifest mit <code>MD5</code> + <code>dHash</code>, fasst Duplikate per Union-Find zu einer gemeinsamen <code>group_id</code> zusammen und friert den Test-Split einmalig in <code>splits/test.csv</code> ein."
      )}
      <div class="two-col">
        <div>
          <h3>Gefundene Datenprobleme (<code>reports/issues.csv</code>: ${state.issues.length} Befunde)</h3>
          <table>
            <thead><tr><th>Befund-Typ</th><th class="num">Anzahl</th><th>Warum relevant &amp; Maßnahme</th></tr></thead>
            <tbody>
              ${typesSorted
                .map(
                  ([type, n]) => `
                <tr>
                  <td><code>${esc(type)}</code></td>
                  <td class="num">${n}</td>
                  <td style="font-size:12px;color:var(--muted)">${esc(ISSUE_EXPLANATIONS[type] ?? "Im Audit protokolliert.")}</td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
        <div>
          <h3>Bereinigungs-Strategien (<code>src/efc/clean_split/cleaners.py</code>)</h3>
          <table>
            <thead><tr><th>Strategie</th><th>Enthaltene Filter-Schritte</th></tr></thead>
            <tbody>
              <tr><td><code>minimal</code></td><td>Drop Non-JPG &amp; korrupte JPEGs</td></tr>
              <tr><td><code>dedupe_md5</code></td><td>+ exakte MD5-Duplikate entfernen (Baseline)</td></tr>
              <tr><td><code>clean_v2</code></td><td>+ leere/einfarbige Bilder (<code>blank_image</code>) entfernen</td></tr>
              <tr><td><code>dedupe_all</code></td><td>+ dHash-Near-Duplicates entfernen</td></tr>
              <tr><td><code>strict</code></td><td>+ Low-Res (&lt; 200 px) entfernen</td></tr>
            </tbody>
          </table>
          <p style="font-size:12px;color:var(--muted);margin-top:10px">Wichtig: Alle Strategien arbeiten <b>non-destruktiv</b> auf einem Manifest im Speicher – in <code>dataset_05/</code> wird keine einzige Originaldatei gelöscht oder verschoben.</p>
        </div>
      </div>
    </section>

    <section class="panel">
      <div class="toolbar">
        <h3 style="margin:0;margin-right:auto">Einzelbefunde durchsuchen</h3>
        <label>
          Befund-Typ filtern
          <select id="issue-type-select">
            <option value="all" ${state.issueTypeFilter === "all" ? "selected" : ""}>Alle (${state.issues.length})</option>
            ${typesSorted.map(([t, n]) => `<option value="${esc(t)}" ${state.issueTypeFilter === t ? "selected" : ""}>${esc(t)} (${n})</option>`).join("")}
          </select>
        </label>
      </div>
      <div class="error-grid">
        ${filteredIssues
          .slice(0, 48)
          .map((item) => {
            const isJpg = item.rel_path.toLowerCase().endsWith(".jpg") && item.issue_type !== "pillow_decode_error";
            return `
            <article class="err-card">
              ${
                isJpg
                  ? `<img src="/dataset_05/${encodeURI(item.rel_path)}" loading="lazy" alt="${esc(item.rel_path)}" />`
                  : `<div class="empty" style="height:180px;display:flex;align-items:center;justify-content:center;background:#f1f5f9">Keine Bildvorschau<br/>(${esc(item.issue_type)})</div>`
              }
              <div class="err-body">
                <span class="badge badge-fp">${esc(item.issue_type)}</span>
                <div style="word-break:break-all;font-weight:600">${esc(item.rel_path)}</div>
                <div style="color:var(--muted);margin-top:4px">${esc(item.detail)}</div>
              </div>
            </article>`;
          })
          .join("")}
      </div>
      ${nextStepNav("labelaudit", "3. Embedding Label-Audit")}
    </section>
  `;
}

function renderCompareView(): string {
  const q = state.filterText.trim().toLowerCase();
  const filtered = state.runs.filter((r) => {
    if (!q) return true;
    const hay = `${r.run_id} ${r.config.backbone} ${r.config.clean_strategy} ${r.config.loss} ${r.config.augmentation}`.toLowerCase();
    return hay.includes(q);
  });

  const sorted = [...filtered].sort((a, b) => {
    const va = getMetricValue(a, state.sortField);
    const vb = getMetricValue(b, state.sortField);
    const cmp = typeof va === "string" && typeof vb === "string" ? va.localeCompare(vb) : Number(va) - Number(vb);
    return state.sortAsc ? cmp : -cmp;
  });

  const baseline = state.runs.find((r) => r.run_id === state.baselineId);
  const arrow = (f: SortField) => (state.sortField === f ? (state.sortAsc ? " ▲" : " ▼") : "");

  return `
    <section class="panel">
      ${explainBox(
        "Phase 3: Wie wurden die Modelle trainiert & verglichen?",
        "Alle Runs nutzen denselben eingefrorenen Test-Split (<code>splits/test.csv</code>) für faire Vergleiche. Wir testen systematisch <b>Frozen Backbone vs. Fine-Tuning</b>, stärkere Architekturen (<code>resnet18</code> → <code>efficientnet_b0</code>), <code>weighted</code> Sampling (wegen nur 91 Hoodies), <code>color_robust</code> Augmentations (wegen EFC-Re-Colouring) sowie gewichtete Losses. Wichtigste Kennzahlen sind <b>Outerwear Recall</b> (verhindert Beschwerden) und <b>Care Cost</b>."
      )}
      <div class="toolbar">
        <label>
          Filter (Run / Backbone / Loss / Clean)
          <input id="filter-input" type="search" value="${esc(state.filterText)}" placeholder="z. B. resnet18, weighted_ce..." />
        </label>
        <label>
          Baseline für Diff-Vergleich
          <select id="baseline-select">
            <option value="">(keine Baseline)</option>
            ${state.runs
              .map((r) => `<option value="${esc(r.run_id)}" ${r.run_id === state.baselineId ? "selected" : ""}>${esc(r.run_id)}</option>`)
              .join("")}
          </select>
        </label>
      </div>
      <div style="overflow-x:auto">
        <table>
          <thead>
            <tr>
              <th data-sort="run_id">Run ID${arrow("run_id")}</th>
              <th>Pipeline-Setup</th>
              <th class="num" data-sort="outerwear_recall">Outerwear Recall${arrow("outerwear_recall")}</th>
              <th class="num" data-sort="hoodie_recall">Hoodie Recall${arrow("hoodie_recall")}</th>
              <th class="num" data-sort="macro_f1">Macro F1${arrow("macro_f1")}</th>
              <th class="num" data-sort="false_negatives_outerwear">FN (Complaints)${arrow("false_negatives_outerwear")}</th>
              <th class="num" data-sort="wasted_care_minutes">Care Cost (Min)${arrow("wasted_care_minutes")}</th>
            </tr>
          </thead>
          <tbody>
            ${sorted
              .map((r) => {
                const hoodieRec = r.metrics.per_class_recall.hoodie ?? 0;
                const baseHoodie = baseline?.metrics.per_class_recall.hoodie ?? 0;
                return `
                  <tr>
                    <td><strong>${esc(r.run_id)}</strong></td>
                    <td>${esc(r.config.backbone)} · ${esc(r.config.loss)} · ${esc(r.config.clean_strategy)} · aug=${esc(r.config.augmentation)} · t=${r.config.other_threshold}</td>
                    <td class="num">${(r.metrics.outerwear_recall * 100).toFixed(1)}%${baseline ? fmtDiff(r.metrics.outerwear_recall * 100, baseline.metrics.outerwear_recall * 100, true, 1, "%") : ""}</td>
                    <td class="num">${(hoodieRec * 100).toFixed(1)}%${baseline ? fmtDiff(hoodieRec * 100, baseHoodie * 100, true, 1, "%") : ""}</td>
                    <td class="num">${r.metrics.macro_f1.toFixed(3)}${baseline ? fmtDiff(r.metrics.macro_f1, baseline.metrics.macro_f1, true, 3) : ""}</td>
                    <td class="num">${r.metrics.false_negatives_outerwear}${baseline ? fmtDiff(r.metrics.false_negatives_outerwear, baseline.metrics.false_negatives_outerwear, false, 0) : ""}</td>
                    <td class="num">${r.metrics.wasted_care_minutes} min${baseline ? fmtDiff(r.metrics.wasted_care_minutes, baseline.metrics.wasted_care_minutes, false, 0, "m") : ""}</td>
                  </tr>
                `;
              })
              .join("")}
          </tbody>
        </table>
      </div>
      ${nextStepNav("sidebyside", "5. Evaluation & Thresholds")}
    </section>
  `;
}

function renderConfusionTables(detail: RunDetail): string {
  const cm = detail.confusion_matrix;
  const bin = detail.binary_confusion_matrix;
  return `
    <h3>${esc(detail.run_id)}</h3>
    <p style="font-size:12px;color:var(--muted)">Macro-F1: <b>${detail.metrics.macro_f1.toFixed(3)}</b> · Outerwear-Recall: <b>${(detail.metrics.outerwear_recall * 100).toFixed(1)}%</b> · Care-Aufwand: <b>${detail.metrics.wasted_care_minutes} min</b></p>
    <h4>4×4 Confusion Matrix (Zeile = Wahrheit, Spalte = Vorhersage)</h4>
    <table class="cm-table">
      <thead><tr><th>True \\ Pred</th>${CLASSES.map((c) => `<th class="num">${c}</th>`).join("")}</tr></thead>
      <tbody>
        ${cm
          .map(
            (row, i) => `
          <tr>
            <th>${CLASSES[i]}</th>
            ${row
              .map((val, j) => {
                const cls = i === j ? "diag" : i < 3 && j === 3 && val > 0 ? "fn-cell" : i === 3 && j < 3 && val > 0 ? "fp-cell" : "";
                return `<td class="num ${cls}">${val}</td>`;
              })
              .join("")}
          </tr>
        `
          )
          .join("")}
      </tbody>
    </table>
    <h4 style="margin-top:14px">2×2 Business-Sicht (Outerwear vs. other)</h4>
    <table class="cm-table">
      <thead><tr><th></th><th class="num">Pred Outerwear</th><th class="num">Pred other</th></tr></thead>
      <tbody>
        <tr><th>True Outerwear</th><td class="num diag">${bin[0][0]} (TP)</td><td class="num fn-cell">${bin[0][1]} (FN · Beschwerde)</td></tr>
        <tr><th>True other</th><td class="num fp-cell">${bin[1][0]} (FP · ${bin[1][0] * 3} min)</td><td class="num diag">${bin[1][1]} (TN)</td></tr>
      </tbody>
    </table>
  `;
}

function renderThresholdSvg(sweepA: ThresholdPoint[], sweepB?: ThresholdPoint[]): string {
  const w = 520;
  const h = 210;
  const pad = 34;
  const maxMin = Math.max(
    15,
    ...sweepA.map((p) => p.wasted_care_minutes),
    ...(sweepB ? sweepB.map((p) => p.wasted_care_minutes) : [0])
  );
  const toX = (mins: number) => pad + (mins / maxMin) * (w - pad * 2);
  const toY = (rec: number) => h - pad - rec * (h - pad * 2);
  const line = (pts: ThresholdPoint[], color: string) => {
    const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${toX(p.wasted_care_minutes).toFixed(1)},${toY(p.outerwear_recall).toFixed(1)}`).join(" ");
    const dots = pts
      .map(
        (p) =>
          `<circle cx="${toX(p.wasted_care_minutes).toFixed(1)}" cy="${toY(p.outerwear_recall).toFixed(1)}" r="3.5" fill="${color}"><title>t=${p.threshold}: recall=${(p.outerwear_recall * 100).toFixed(1)}%, cost=${p.wasted_care_minutes}m</title></circle>`
      )
      .join("");
    return `<path d="${d}" fill="none" stroke="${color}" stroke-width="2" />${dots}`;
  };

  return `
    <svg viewBox="0 0 ${w} ${h}" style="width:100%;max-width:560px;background:#f8fafc;border:1px solid var(--border);border-radius:6px">
      <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="#94a3b8" />
      <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${h - pad}" stroke="#94a3b8" />
      <text x="${w / 2}" y="${h - 8}" text-anchor="middle" font-size="11" fill="#475569">Wasted Care Minutes (FP × 3 min)</text>
      <text x="12" y="${h / 2}" text-anchor="middle" transform="rotate(-90 12 ${h / 2})" font-size="11" fill="#475569">Outerwear Recall</text>
      ${line(sweepA, "#0f62fe")}
      ${sweepB ? line(sweepB, "#dc2626") : ""}
    </svg>
  `;
}

async function renderSideBySideView(): Promise<string> {
  const runA = await loadRunDetail(state.runAId);
  const runB = state.runBId && state.runBId !== state.runAId ? await loadRunDetail(state.runBId) : undefined;
  return `
    <section class="panel">
      ${explainBox(
        "Phase 4: Warum reichen Accuracy und Standard-Schwelle (0.50) nicht aus?",
        "Bei EFC RS-2 wiegt ein übersehenes Care-Line-Teil (<b>False Negative</b> → Kundenbeschwerde) viel schwerer als ein fälschlich geprüfter <code>other</code>-Artikel (<b>False Positive</b> → ~3 Min.). Deshalb betrachten wir neben der 4×4-Matrix auch die 2×2-Business-Sicht (<code>Outerwear vs. other</code>) und schieben die Entscheidungsschwelle <code>P(other) ≥ t</code> nach oben, bis der beste Kompromiss aus Recall und Care-Minuten erreicht ist."
      )}
      <div class="toolbar">
        <label>
          Run A (Blau)
          <select id="run-a-select">
            ${state.runs.map((r) => `<option value="${esc(r.run_id)}" ${r.run_id === state.runAId ? "selected" : ""}>${esc(r.run_id)}</option>`).join("")}
          </select>
        </label>
        <label>
          Run B (Rot, optional)
          <select id="run-b-select">
            <option value="">(kein Vergleich)</option>
            ${state.runs.map((r) => `<option value="${esc(r.run_id)}" ${r.run_id === state.runBId ? "selected" : ""}>${esc(r.run_id)}</option>`).join("")}
          </select>
        </label>
      </div>
      <div class="two-col">
        <div class="panel">${renderConfusionTables(runA)}</div>
        ${runB ? `<div class="panel">${renderConfusionTables(runB)}</div>` : ""}
      </div>
      <div class="panel">
        <h3>Threshold-Sweep auf Validation-Set: Outerwear-Recall vs. Care-Line-Aufwand</h3>
        <p style="font-size:12px;color:var(--muted)">Höhere Schwelle P(other) ≥ t senkt False Negatives (Kundenbeschwerden) auf Kosten von 3 Min./False-Positive.</p>
        ${renderThresholdSvg(runA.threshold_sweep, runB?.threshold_sweep)}
        <table style="margin-top:12px">
          <thead><tr><th>t (other)</th><th class="num">Run A Recall</th><th class="num">Run A FN</th><th class="num">Run A Cost</th>${runB ? `<th class="num">Run B Recall</th><th class="num">Run B Cost</th>` : ""}</tr></thead>
          <tbody>
            ${runA.threshold_sweep
              .map((p, idx) => {
                const pb = runB?.threshold_sweep[idx];
                return `<tr>
                  <td>${p.threshold.toFixed(2)}</td>
                  <td class="num">${(p.outerwear_recall * 100).toFixed(1)}%</td>
                  <td class="num">${p.false_negatives_outerwear}</td>
                  <td class="num">${p.wasted_care_minutes} min</td>
                  ${pb ? `<td class="num">${(pb.outerwear_recall * 100).toFixed(1)}%</td><td class="num">${pb.wasted_care_minutes} min</td>` : ""}
                </tr>`;
              })
              .join("")}
          </tbody>
        </table>
      </div>
      ${nextStepNav("errors", "6. Fehler-Inspektor")}
    </section>
  `;
}

async function renderErrorsView(): Promise<string> {
  const preds = await loadPredictions(state.errorRunId);
  const priority: Record<PredictionRow["error_type"], number> = {
    fn_outerwear: 0,
    fp_other: 1,
    outerwear_class_confusion: 2,
    ok: 3,
  };
  const errorsOnly = preds
    .filter((p) => !p.is_correct)
    .filter((p) => state.errorFilter === "all_errors" || p.error_type === state.errorFilter)
    .sort((a, b) => priority[a.error_type] - priority[b.error_type]);

  const badgeHtml = (err: PredictionRow["error_type"]) =>
    err === "fn_outerwear"
      ? `<span class="badge badge-fn">FN · Beschwerde-Risiko</span>`
      : err === "fp_other"
        ? `<span class="badge badge-fp">FP · ~3 Min. Care</span>`
        : `<span class="badge badge-conf">Outerwear-Verwechslung</span>`;

  return `
    <section class="panel">
      ${explainBox(
        "Schritt 6: Fehler-Inspektor (Test-Set) – Was lernt das Team aus Fehlern?",
        "Hier sehen wir jede konkrete Fehlklassifikation auf dem Test-Split, sortiert nach Geschäftskosten: <b>False Negatives</b> zuerst (Outerwear fälschlich als <code>other</code> → Beschwerde), dann <b>False Positives</b> (~3 Min. Care-Aufwand) und schließlich Verwechslungen innerhalb der Care-Line (<code>blazer ↔ jacket ↔ hoodie</code>)."
      )}
      <div class="toolbar">
        <label>
          Run auswählen
          <select id="err-run-select">
            ${state.runs.map((r) => `<option value="${esc(r.run_id)}" ${r.run_id === state.errorRunId ? "selected" : ""}>${esc(r.run_id)}</option>`).join("")}
          </select>
        </label>
        <div class="pill-group" id="err-filter-pills">
          <button class="pill ${state.errorFilter === "fn_outerwear" ? "active" : ""}" data-err="fn_outerwear">False Negatives (zuerst)</button>
          <button class="pill ${state.errorFilter === "fp_other" ? "active" : ""}" data-err="fp_other">False Positives (other)</button>
          <button class="pill ${state.errorFilter === "outerwear_class_confusion" ? "active" : ""}" data-err="outerwear_class_confusion">Outerwear-Klassenfehler</button>
          <button class="pill ${state.errorFilter === "all_errors" ? "active" : ""}" data-err="all_errors">Alle Fehler</button>
        </div>
      </div>
      ${
        errorsOnly.length === 0
          ? `<div class="empty">Keine Fehler in dieser Kategorie.</div>`
          : `<div class="error-grid">
              ${errorsOnly
                .map(
                  (row) => `
                <article class="err-card">
                  <img src="/dataset_05/${encodeURI(row.rel_path)}" loading="lazy" alt="${esc(row.rel_path)}" />
                  <div class="err-body">
                    ${badgeHtml(row.error_type)}
                    <div style="word-break:break-all;font-weight:600">${esc(row.rel_path)}</div>
                    <div style="margin:4px 0">True: <b>${row.true_label}</b> → Pred: <b>${row.pred_label}</b></div>
                    ${CLASSES.map(
                      (c) => `
                      <div class="prob-row">
                        <span style="width:46px">${c}</span>
                        <div class="prob-bar-wrap"><div class="prob-bar" style="width:${(row.probs[c] * 100).toFixed(0)}%"></div></div>
                        <span style="width:36px;text-align:right">${(row.probs[c] * 100).toFixed(0)}%</span>
                      </div>
                    `
                    ).join("")}
                  </div>
                </article>
              `
                )
                .join("")}
            </div>`
      }
    </section>
  `;
}

function parseCsvRows(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = "";
  let inQuotes = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"' && text[i + 1] === '"') {
        cell += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        cell += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\n") {
      row.push(cell);
      if (row.some((c) => c.length > 0)) rows.push(row);
      row = [];
      cell = "";
    } else if (ch !== "\r") {
      cell += ch;
    }
  }
  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    if (row.some((c) => c.length > 0)) rows.push(row);
  }
  return rows;
}

async function loadLabelAuditData(): Promise<void> {
  if (state.auditLoaded) return;
  try {
    const [susRes, testRes, ovRes] = await Promise.all([
      fetch("/reports/label_suspects.csv"),
      fetch("/splits/test.csv"),
      fetch("/splits/label_overrides.csv"),
    ]);
    if (!susRes.ok) throw new Error(`HTTP ${susRes.status} für /reports/label_suspects.csv`);

    const testSet = new Set<string>();
    if (testRes.ok) {
      const testRows = parseCsvRows(await testRes.text()).slice(1);
      for (const r of testRows) {
        if (r[0]) testSet.add(r[0].trim());
      }
    }

    const susRows = parseCsvRows(await susRes.text()).slice(1);
    state.auditSuspects = susRows
      .filter((r) => r.length >= 15 && !testSet.has(r[1]))
      .map((r) => ({
        rank: Number(r[0]),
        rel_path: r[1],
        folder_label: r[2] as GarmentClass,
        suggested_label: r[3] as GarmentClass,
        mismatch_score: Number(r[4]),
        suspect_score: Number(r[5]),
        min_all_dist: Number(r[10]),
        probs: {
          blazer: Number(r[11]),
          hoodie: Number(r[12]),
          jacket: Number(r[13]),
          other: Number(r[14]),
        },
      }));

    state.overrides.clear();
    if (ovRes.ok) {
      const ovRows = parseCsvRows(await ovRes.text()).slice(1);
      for (const r of ovRows) {
        const rel = (r[0] ?? "").trim();
        const action = (r[2] ?? "").trim() as OverrideAction;
        if (rel && (action === "relabel" || action === "drop" || action === "keep")) {
          state.overrides.set(rel, {
            rel_path: rel,
            corrected_label: (r[1] ?? "").trim() as GarmentClass | "",
            action,
            note: (r[3] ?? "").trim(),
          });
        }
      }
    }
    state.auditLoadError = "";
    state.auditLoaded = true;
  } catch (err) {
    state.auditLoadError = err instanceof Error ? err.message : "Fehler beim Laden von label_suspects.csv";
  }
}

function buildOverridesCsv(): string {
  const escCsv = (v: string) => (/[",\r\n]/.test(v) ? `"${v.replaceAll('"', '""')}"` : v);
  const lines = ["rel_path,corrected_label,action,note"];
  const entries = [...state.overrides.values()].sort((a, b) => a.rel_path.localeCompare(b.rel_path));
  for (const e of entries) {
    lines.push([e.rel_path, e.action === "drop" ? "" : e.corrected_label, e.action, e.note].map(escCsv).join(","));
  }
  return `${lines.join("\n")}\n`;
}

async function persistOverrides(): Promise<void> {
  const entries = [...state.overrides.values()].sort((a, b) => a.rel_path.localeCompare(b.rel_path));
  try {
    const res = await fetch("/api/label-overrides", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ entries }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.auditSaveStatus = `Gespeichert in splits/label_overrides.csv (${entries.length} Einträge)`;
    state.auditSaveIsError = false;
  } catch {
    state.auditSaveStatus = "Speicher-API nicht erreichbar – nutze CSV-Export.";
    state.auditSaveIsError = true;
  }
}

async function renderLabelAuditView(): Promise<string> {
  await loadLabelAuditData();
  if (state.auditLoadError) {
    return `<div class="panel empty">Fehler: ${esc(state.auditLoadError)}<br/>Starte zuerst <code>python -m efc.audit.label_audit</code>.</div>`;
  }

  const allTrVl = state.auditSuspects;
  const q = state.auditSearch.trim().toLowerCase();
  const suspectCount = allTrVl.filter((s) => s.mismatch_score > 0).length;
  let relabelCount = 0;
  let dropCount = 0;
  let keepCount = 0;
  for (const ov of state.overrides.values()) {
    if (ov.action === "relabel") relabelCount++;
    else if (ov.action === "drop") dropCount++;
    else if (ov.action === "keep") keepCount++;
  }

  const filtered = allTrVl.filter((s) => {
    const ov = state.overrides.get(s.rel_path);
    if (state.auditFilter === "suspects" && s.mismatch_score <= 0) return false;
    if (state.auditFilter === "pending" && (s.mismatch_score <= 0 || ov !== undefined)) return false;
    if (state.auditFilter === "confirmed" && ov?.action !== "relabel" && ov?.action !== "drop") return false;
    if (state.auditFilter === "rejected" && ov?.action !== "keep") return false;
    if (state.auditClass !== "all" && s.folder_label !== state.auditClass && s.suggested_label !== state.auditClass) {
      return false;
    }
    if (q && !`${s.rel_path} ${s.folder_label} ${s.suggested_label}`.toLowerCase().includes(q)) return false;
    return true;
  });

  if (filtered.length === 0) {
    state.auditIndex = 0;
  } else if (state.auditIndex >= filtered.length) {
    state.auditIndex = filtered.length - 1;
  } else if (state.auditIndex < 0) {
    state.auditIndex = 0;
  }
  const current = filtered[state.auditIndex];

  const renderSingleCard = (row: LabelSuspectRow) => {
    const ov = state.overrides.get(row.rel_path);
    const cardCls =
      ov?.action === "relabel"
        ? "decided-relabel"
        : ov?.action === "drop"
          ? "decided-drop"
          : ov?.action === "keep"
            ? "decided-keep"
            : "";
    const statusBadge =
      ov?.action === "relabel"
        ? `<span class="badge badge-ok">✓ Bestätigt → ${esc(ov.corrected_label)}</span>`
        : ov?.action === "drop"
          ? `<span class="badge badge-fn">Drop (aussortiert)</span>`
          : ov?.action === "keep"
            ? `<span class="badge badge-keep">✗ Widerlegt (bleibt ${esc(row.folder_label)})</span>`
            : row.mismatch_score > 0
              ? `<span class="badge badge-fp">#${row.rank} ${esc(row.folder_label)} → ${esc(row.suggested_label)} (${row.mismatch_score >= 0 ? "+" : ""}${row.mismatch_score.toFixed(2)})</span>`
              : `<span class="badge badge-conf">#${row.rank} ${esc(row.folder_label)} (dist=${row.min_all_dist.toFixed(2)})</span>`;

    const confirmActive = ov?.action === "relabel" && ov.corrected_label === row.suggested_label;
    const rejectActive = ov?.action === "keep";
    const dropActive = ov?.action === "drop";
    return `
      <div class="audit-single-nav">
        <button id="audit-prev" class="btn-sm" ${state.auditIndex <= 0 ? "disabled" : ""}>← Vorheriger</button>
        <span style="font-size:13px;color:var(--muted)">Artikel <b>${state.auditIndex + 1}</b> von <b>${filtered.length}</b> (Audit-Rang #${row.rank})</span>
        <button id="audit-next" class="btn-sm" ${state.auditIndex >= filtered.length - 1 ? "disabled" : ""}>Nächster →</button>
      </div>
      <article class="audit-single-card ${cardCls}" data-rel="${esc(row.rel_path)}">
        <img src="/dataset_05/${encodeURI(row.rel_path)}" alt="${esc(row.rel_path)}" />
        <div>
          ${statusBadge}
          <h3 style="margin:6px 0;word-break:break-all">${esc(row.rel_path)}</h3>
          <p style="margin:0 0 12px;color:var(--muted)">
            Aktueller Ordner: <b>${row.folder_label}</b> · Modell-Vorschlag: <b>${row.suggested_label}</b> ·
            Mismatch-Score: <b>${row.mismatch_score >= 0 ? "+" : ""}${row.mismatch_score.toFixed(3)}</b> ·
            Outlier-Distanz: <b>${row.min_all_dist.toFixed(3)}</b>
          </p>
          ${CLASSES.map(
            (c) => `
            <div class="prob-row" style="font-size:13px;margin-top:6px">
              <span style="width:58px">${c}</span>
              <div class="prob-bar-wrap" style="height:9px"><div class="prob-bar" style="width:${(row.probs[c] * 100).toFixed(0)}%"></div></div>
              <span style="width:44px;text-align:right">${(row.probs[c] * 100).toFixed(1)}%</span>
            </div>
          `
          ).join("")}
          <div class="audit-actions" style="margin-top:14px">
            <button class="btn-sm btn-confirm ${confirmActive ? "active" : ""}" data-act="confirm" data-rel="${esc(row.rel_path)}" data-target="${esc(row.suggested_label)}">✓ Bestätigen (${esc(row.suggested_label)})</button>
            <button class="btn-sm btn-reject ${rejectActive ? "active" : ""}" data-act="reject" data-rel="${esc(row.rel_path)}" data-folder="${esc(row.folder_label)}">✗ Widerlegen</button>
            <button class="btn-sm btn-drop ${dropActive ? "active" : ""}" data-act="drop" data-rel="${esc(row.rel_path)}">Drop</button>
            ${ov ? `<button class="btn-sm" data-act="reset" data-rel="${esc(row.rel_path)}">Reset</button>` : ""}
          </div>
          <select class="audit-select" style="max-width:260px;margin-top:10px" data-rel-select="${esc(row.rel_path)}">
            <option value="">Andere Klasse wählen…</option>
            ${CLASSES.map(
              (c) =>
                `<option value="${c}" ${ov?.action === "relabel" && ov.corrected_label === c ? "selected" : ""}>Relabel → ${c}</option>`
            ).join("")}
          </select>
        </div>
      </article>
    `;
  };

  return `
    <section class="panel">
      ${explainBox(
        "Schritt 3: Smart Label-Audit mit Frozen CNN Embeddings (nur Train/Val)",
        "<b>Warum?</b> Stations-Mitarbeitende haben Ordner von Hand sortiert – Fehl-Labels verwirren das Training. <b>Wie?</b> Ein vortrainiertes <code>efficientnet_b0</code> (ohne Training, Head entfernt) liefert L2-normierte Feature-Vektoren (Embeddings). Über 5-fach <code>StratifiedGroupKFold</code> (gruppiert nach <code>group_id</code>) schätzt eine <code>LogisticRegression</code> Out-of-Fold-Wahrscheinlichkeiten; dazu messen wir die Cosinus-Distanz zu den Klassen-Zentroiden. Der Test-Split bleibt ausgeblendet, Entscheidungen landen sicher in <code>splits/label_overrides.csv</code>."
      )}
      <div class="audit-summary">
        <div>
          <strong>TR/VL gesamt:</strong> ${allTrVl.length} (eingefrorener <code>splits/test.csv</code> ausgeblendet) ·
          <strong>Verdächtig (mismatch &gt; 0):</strong> ${suspectCount} ·
          <strong>Bestätigt:</strong> ${relabelCount} relabel / ${dropCount} drop ·
          <strong>Widerlegt:</strong> ${keepCount}
        </div>
        <div style="display:flex;align-items:center;gap:10px">
          ${state.auditSaveStatus ? `<span class="save-status ${state.auditSaveIsError ? "err" : ""}">${esc(state.auditSaveStatus)}</span>` : ""}
          <button id="audit-export-csv" class="btn-sm">CSV herunterladen</button>
        </div>
      </div>

      <div class="toolbar">
        <div class="pill-group" id="audit-filter-pills">
          <button class="pill ${state.auditFilter === "suspects" ? "active" : ""}" data-af="suspects">Verdächtig (${suspectCount})</button>
          <button class="pill ${state.auditFilter === "pending" ? "active" : ""}" data-af="pending">Offen</button>
          <button class="pill ${state.auditFilter === "confirmed" ? "active" : ""}" data-af="confirmed">Bestätigt (${relabelCount + dropCount})</button>
          <button class="pill ${state.auditFilter === "rejected" ? "active" : ""}" data-af="rejected">Widerlegt (${keepCount})</button>
          <button class="pill ${state.auditFilter === "all" ? "active" : ""}" data-af="all">Alle TR/VL (${allTrVl.length})</button>
        </div>
        <label>
          Klasse
          <select id="audit-class-select">
            <option value="all" ${state.auditClass === "all" ? "selected" : ""}>Alle Klassen</option>
            ${CLASSES.map((c) => `<option value="${c}" ${state.auditClass === c ? "selected" : ""}>${c}</option>`).join("")}
          </select>
        </label>
        <label>
          Suche
          <input id="audit-search-input" type="search" value="${esc(state.auditSearch)}" placeholder="Dateiname oder Klasse..." />
        </label>
      </div>

      ${current ? renderSingleCard(current) : `<div class="empty">Keine TR/VL-Kandidaten für diesen Filter.</div>`}
      ${nextStepNav("compare", "4. Training & Run-Vergleich")}
    </section>
  `;
}

async function render(): Promise<void> {
  const app = document.getElementById("app");
  if (!app) return;
  document.querySelectorAll<HTMLButtonElement>("#nav-tabs button").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === state.tab);
  });

  if (state.tab === "overview") {
    app.innerHTML = await renderOverviewView();
    return;
  }

  if (state.tab === "audit") {
    app.innerHTML = await renderAuditView();
    document.getElementById("issue-type-select")?.addEventListener("change", (e) => {
      state.issueTypeFilter = (e.target as HTMLSelectElement).value;
      void render();
    });
    return;
  }

  if (state.tab === "labelaudit") {
    app.innerHTML = await renderLabelAuditView();
    document.querySelectorAll<HTMLButtonElement>("#audit-filter-pills button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.auditFilter = btn.dataset.af as AuditFilter;
        state.auditIndex = 0;
        void render();
      });
    });
    document.getElementById("audit-class-select")?.addEventListener("change", (e) => {
      state.auditClass = (e.target as HTMLSelectElement).value as "all" | GarmentClass;
      state.auditIndex = 0;
      void render();
    });
    const searchEl = document.getElementById("audit-search-input") as HTMLInputElement | null;
    searchEl?.addEventListener("input", () => {
      const pos = searchEl.selectionStart ?? searchEl.value.length;
      state.auditSearch = searchEl.value;
      state.auditIndex = 0;
      void render().then(() => {
        const next = document.getElementById("audit-search-input") as HTMLInputElement | null;
        if (next) {
          next.focus();
          next.setSelectionRange(pos, pos);
        }
      });
    });
    document.getElementById("audit-prev")?.addEventListener("click", () => {
      state.auditIndex = Math.max(0, state.auditIndex - 1);
      void render();
    });
    document.getElementById("audit-next")?.addEventListener("click", () => {
      state.auditIndex += 1;
      void render();
    });
    document.getElementById("audit-export-csv")?.addEventListener("click", () => {
      const blob = new Blob([buildOverridesCsv()], { type: "text/csv;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "label_overrides.csv";
      a.click();
      URL.revokeObjectURL(url);
    });
    document.querySelectorAll<HTMLButtonElement>("[data-act]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const rel = btn.dataset.rel ?? "";
        const act = btn.dataset.act;
        if (!rel) return;
        if (act === "confirm") {
          const target = (btn.dataset.target ?? "") as GarmentClass;
          state.overrides.set(rel, { rel_path: rel, corrected_label: target, action: "relabel", note: "dashboard confirm" });
        } else if (act === "reject") {
          const folder = (btn.dataset.folder ?? "") as GarmentClass;
          state.overrides.set(rel, { rel_path: rel, corrected_label: folder, action: "keep", note: "dashboard reject" });
        } else if (act === "drop") {
          state.overrides.set(rel, { rel_path: rel, corrected_label: "", action: "drop", note: "dashboard drop" });
        } else if (act === "reset") {
          state.overrides.delete(rel);
        }
        if (act !== "reset" && state.auditFilter !== "pending") {
          state.auditIndex += 1;
        }
        void persistOverrides().then(() => render());
      });
    });
    document.querySelectorAll<HTMLSelectElement>("[data-rel-select]").forEach((sel) => {
      sel.addEventListener("change", () => {
        const rel = sel.dataset.relSelect ?? "";
        const target = sel.value as GarmentClass | "";
        if (!rel || !target) return;
        state.overrides.set(rel, { rel_path: rel, corrected_label: target, action: "relabel", note: "dashboard manual" });
        if (state.auditFilter !== "pending") {
          state.auditIndex += 1;
        }
        void persistOverrides().then(() => render());
      });
    });
    return;
  }

  if (state.runs.length === 0) {
    app.innerHTML = `<div class="panel empty">Keine Runs in <code>runs/index.json</code> gefunden. Starte zuerst <code>python experiments/baseline_resnet18.py</code>.</div>`;
    return;
  }

  if (state.tab === "compare") {
    app.innerHTML = renderCompareView();
    const filterEl = document.getElementById("filter-input") as HTMLInputElement | null;
    filterEl?.addEventListener("input", () => {
      const pos = filterEl.selectionStart ?? filterEl.value.length;
      state.filterText = filterEl.value;
      void render().then(() => {
        const next = document.getElementById("filter-input") as HTMLInputElement | null;
        if (next) {
          next.focus();
          next.setSelectionRange(pos, pos);
        }
      });
    });
    document.getElementById("baseline-select")?.addEventListener("change", (e) => {
      state.baselineId = (e.target as HTMLSelectElement).value;
      void render();
    });
    document.querySelectorAll<HTMLTableCellElement>("th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const field = th.dataset.sort as SortField;
        if (state.sortField === field) state.sortAsc = !state.sortAsc;
        else {
          state.sortField = field;
          state.sortAsc = field === "false_negatives_outerwear" || field === "wasted_care_minutes";
        }
        void render();
      });
    });
  } else if (state.tab === "sidebyside") {
    app.innerHTML = await renderSideBySideView();
    document.getElementById("run-a-select")?.addEventListener("change", (e) => {
      state.runAId = (e.target as HTMLSelectElement).value;
      void render();
    });
    document.getElementById("run-b-select")?.addEventListener("change", (e) => {
      state.runBId = (e.target as HTMLSelectElement).value;
      void render();
    });
  } else {
    app.innerHTML = await renderErrorsView();
    document.getElementById("err-run-select")?.addEventListener("change", (e) => {
      state.errorRunId = (e.target as HTMLSelectElement).value;
      void render();
    });
    document.querySelectorAll<HTMLButtonElement>("#err-filter-pills button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.errorFilter = btn.dataset.err as typeof state.errorFilter;
        void render();
      });
    });
  }
}

async function init(): Promise<void> {
  document.querySelectorAll<HTMLButtonElement>("#nav-tabs button").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.tab = btn.dataset.tab as TabKey;
      void render();
    });
  });
  document.getElementById("app")?.addEventListener("click", (e) => {
    const btn = (e.target as HTMLElement | null)?.closest<HTMLElement>("[data-goto-tab]");
    const nextTab = btn?.dataset.gotoTab as TabKey | undefined;
    if (!nextTab) return;
    state.tab = nextTab;
    window.scrollTo({ top: 0, behavior: "smooth" });
    void render();
  });

  try {
    const idx = await fetchJson<RunIndex>("/runs/index.json");
    state.runs = idx.runs;
    if (state.runs.length > 0) {
      state.baselineId = state.runs[state.runs.length - 1].run_id;
      state.runAId = state.runs[0].run_id;
      state.runBId = state.runs[1]?.run_id ?? "";
      state.errorRunId = state.runs[0].run_id;
    }
  } catch {
    state.runs = [];
  }
  await render();
}

void init();
