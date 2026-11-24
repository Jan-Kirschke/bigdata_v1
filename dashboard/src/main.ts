import "./style.css";
import type {
  GarmentClass,
  PredictionRow,
  RunDetail,
  RunIndex,
  RunIndexEntry,
  ThresholdPoint,
} from "./types";

type TabKey = "compare" | "sidebyside" | "errors";
type SortField =
  | "run_id"
  | "outerwear_recall"
  | "hoodie_recall"
  | "macro_f1"
  | "false_negatives_outerwear"
  | "wasted_care_minutes";

const CLASSES: GarmentClass[] = ["blazer", "hoodie", "jacket", "other"];

const state = {
  tab: "compare" as TabKey,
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

async function render(): Promise<void> {
  const app = document.getElementById("app");
  if (!app) return;
  document.querySelectorAll<HTMLButtonElement>("#nav-tabs button").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === state.tab);
  });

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
