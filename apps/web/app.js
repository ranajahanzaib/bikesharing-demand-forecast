"use strict";

const loadedRuns = [];
const input = document.querySelector("#file-input");
const numberFormat = new Intl.NumberFormat(undefined, {
  maximumFractionDigits: 2,
});
const dateFormat = new Intl.DateTimeFormat(undefined, {
  dateStyle: "medium",
  timeStyle: "short",
});
let toastTimer;
let selectedSeriesKey = "";

function showToast(message) {
  const toast = document.querySelector("#toast");
  toast.textContent = message;
  toast.classList.add("visible");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("visible"), 3500);
}

function esc(value) {
  return String(value ?? "").replace(
    /[&<>"']/g,
    (char) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        char
      ],
  );
}

function validateEvaluation(payload) {
  if (
    payload?.schema_version !== "1.0.0" ||
    !Array.isArray(payload.evaluations)
  )
    return false;
  return payload.evaluations.every(
    (row) =>
      row &&
      row.location_id &&
      row.target &&
      row.metrics &&
      Array.isArray(row.folds) &&
      row.folds.every(
        (fold) =>
          Array.isArray(fold.actuals) &&
          Array.isArray(fold.predictions) &&
          fold.actuals.length === fold.predictions.length,
      ),
  );
}

function validateForecast(payload) {
  return (
    payload?.schema_version === "1.0.0" &&
    Array.isArray(payload.forecasts) &&
    payload.forecasts.every(
      (point) =>
        point &&
        point.location_id &&
        point.target_timestamp &&
        Number.isFinite(point.point_prediction) &&
        Number.isInteger(point.horizon),
    )
  );
}

function colorFor(index) {
  return ["#6be0bb", "#70a8ff", "#efc976", "#c29cff", "#ff947b", "#8ad3ed"][
    index % 6
  ];
}

function addRun(payload, name) {
  const type = validateEvaluation(payload)
    ? "evaluation"
    : validateForecast(payload)
      ? "forecast"
      : null;
  if (!type)
    throw new Error(
      "Unsupported JSON format. Expected a Bikeshare Demand Forecast 1.0.0 result artifact.",
    );
  const run = {
    id: crypto.randomUUID(),
    name,
    type,
    payload,
    color: colorFor(loadedRuns.length),
  };
  loadedRuns.push(run);
  render();
}

function allEvaluations() {
  return loadedRuns
    .filter((run) => run.type === "evaluation")
    .flatMap((run) =>
      run.payload.evaluations.map((evaluation) => ({ ...evaluation, run })),
    );
}

function evaluationCohortKey(item) {
  return JSON.stringify([
    item.run.payload.input_sha256 || null,
    item.run.payload.membership_sha256 || null,
    item.spatial_resolution || null,
    item.hierarchy_method || null,
    item.location_id,
    item.target,
    item.metrics.n,
    item.folds.map((fold) => [
      fold.validation_start,
      fold.validation_end,
      fold.target_timestamps || null,
    ]),
  ]);
}

function allForecastPoints() {
  const run = [...loadedRuns]
    .reverse()
    .find((item) => item.type === "forecast");
  return run ? { run, points: run.payload.forecasts } : null;
}

function selectedEvaluation() {
  const list = allEvaluations();
  if (!list.length) return null;
  return (
    list.find(
      (item) =>
        JSON.stringify([item.run.id, item.location_id, item.target]) ===
        selectedSeriesKey,
    ) || list[list.length - 1]
  );
}

function updateSeriesSelector() {
  const select = document.querySelector("#series-select");
  const evaluations = allEvaluations();
  if (!evaluations.length) {
    select.disabled = true;
    select.innerHTML = "<option>No evaluation loaded</option>";
    selectedSeriesKey = "";
    return;
  }
  const current = selectedSeriesKey;
  const options = evaluations.map((item) => {
    const key = JSON.stringify([item.run.id, item.location_id, item.target]);
    return { key, item };
  });
  const params = new URLSearchParams(window.location.search);
  const paramModel = params.get("model");
  const paramLocation = params.get("location");
  let matchedKey = null;
  if (paramModel || paramLocation) {
    const match = options.find(
      ({ item }) =>
        (!paramModel || item.run.payload.model === paramModel) &&
        (!paramLocation || item.location_id === paramLocation),
    );
    if (match) matchedKey = match.key;
  }
  if (matchedKey) {
    selectedSeriesKey = matchedKey;
  } else if (!options.some((option) => option.key === selectedSeriesKey)) {
    selectedSeriesKey = options.some((option) => option.key === current)
      ? current
      : options.at(-1).key;
  }
  select.disabled = false;
  select.innerHTML = options
    .map(
      ({ key, item }) =>
        `<option value="${esc(key)}">${esc(item.run.payload.model)} · ${esc(item.location_id)} · ${esc(item.target)}</option>`,
    )
    .join("");
  select.value = selectedSeriesKey;
}

function fmtMetric(value, digits = 2) {
  return value === null ||
    value === undefined ||
    !Number.isFinite(Number(value))
    ? "—"
    : numberFormat.format(Number(value));
}

function renderMetrics(evaluation) {
  document.querySelector("#metric-mae").textContent = evaluation
    ? fmtMetric(evaluation.metrics.mae)
    : "—";
  document.querySelector("#metric-rmse").textContent = evaluation
    ? fmtMetric(evaluation.metrics.rmse)
    : "—";
  document.querySelector("#metric-wape").textContent =
    evaluation && evaluation.metrics.wape != null
      ? `${fmtMetric(Number(evaluation.metrics.wape) * 100)}%`
      : "—";
  document.querySelector("#metric-n").textContent = evaluation
    ? `${fmtMetric(evaluation.metrics.n, 0)} validation points · ${esc(evaluation.location_id)}`
    : "Awaiting evaluation";
  const skill = document.querySelector("#metric-skill");
  const baseline =
    evaluation &&
    allEvaluations().find(
      (item) =>
        item.run.payload.model === "seasonal_naive" &&
        item.run.id !== evaluation.run.id &&
        evaluationCohortKey(item) === evaluationCohortKey(evaluation),
    );
  const baselineError = baseline?.metrics.mae;
  skill.textContent =
    baselineError > 0
      ? `${fmtMetric((1 - evaluation.metrics.mae / baselineError) * 100)}%`
      : "—";
  skill.title =
    baselineError > 0
      ? `Skill = 1 − model MAE / matched seasonal-naive MAE (${fmtMetric(baselineError)}).`
      : "A matched seasonal-naive backtest with nonzero MAE is required.";
  const subtitle = document.querySelector("#chart-subtitle");
  subtitle.textContent = evaluation
    ? `${evaluation.run.payload.model} · ${evaluation.location_id} · ${evaluation.target} · ${evaluation.folds.length} rolling-origin folds`
    : "Import an evaluation to plot validation folds in chronological order.";
  document.querySelector("#chart-unit").textContent = evaluation
    ? `${evaluation.target.toUpperCase().replaceAll("_", " ")} / INTERVAL`
    : "TARGET VALUE / INTERVAL";
  const title = document.querySelector("#status-title");
  const copy = document.querySelector("#status-copy");
  if (evaluation) {
    title.textContent = "Measured evaluation loaded";
    copy.textContent = `Showing results from ${evaluation.run.name}. The validation set contains ${evaluation.metrics.n} points; interpret results within this evaluation cohort.`;
    document.querySelector("#as-of").textContent = evaluation.run.payload
      .created_at
      ? dateFormat.format(new Date(evaluation.run.payload.created_at))
      : "Artifact timestamp unavailable";
  } else if (allForecastPoints()) {
    title.textContent = "Forecast artifact loaded";
    copy.textContent =
      "Point estimates are shown from the imported artifact. No evaluation metrics or intervals are inferred.";
    document.querySelector("#as-of").textContent = "Forecast artifact";
  } else {
    title.textContent = "Ready for your first evaluation";
    copy.textContent =
      "Import a backtest JSON artifact to explore measured results. No sample metrics or forecasts are preloaded.";
    document.querySelector("#as-of").textContent = "No evaluation loaded";
  }
}

function renderChart(evaluation) {
  const container = document.querySelector("#backtest-chart");
  if (!evaluation) {
    container.innerHTML =
      '<div class="chart-empty"><span class="empty-glyph">⌁</span><strong>No evaluation data</strong><span>Your measured fold predictions will appear here.</span></div>';
    return;
  }
  const actuals = evaluation.folds.flatMap((fold) => fold.actuals.map(Number));
  const predictions = evaluation.folds.flatMap((fold) =>
    fold.predictions.map(Number),
  );
  const count = Math.min(actuals.length, predictions.length);
  if (!count) {
    container.innerHTML =
      '<div class="chart-empty"><strong>No validation points</strong><span>This evaluation artifact contains no evaluated observations.</span></div>';
    return;
  }
  const width = Math.max(450, container.clientWidth || 700),
    height = 215;
  const margin = { top: 10, right: 9, bottom: 25, left: 42 };
  const plotW = width - margin.left - margin.right,
    plotH = height - margin.top - margin.bottom;
  const maxValue = Math.max(
    1,
    ...actuals.slice(0, count),
    ...predictions.slice(0, count),
  );
  const x = (i) =>
    margin.left + (count === 1 ? plotW / 2 : (i * plotW) / (count - 1));
  const y = (value) => margin.top + plotH - (value / maxValue) * plotH;
  const pathFor = (values) =>
    values
      .slice(0, count)
      .map(
        (value, i) =>
          `${i ? "L" : "M"}${x(i).toFixed(1)},${y(value).toFixed(1)}`,
      )
      .join(" ");
  const ticks = 4;
  const grid = Array.from({ length: ticks + 1 }, (_, index) => {
    const value = (maxValue * (ticks - index)) / ticks;
    const ty = margin.top + (index * plotH) / ticks;
    return `<line class="grid-line" x1="${margin.left}" y1="${ty}" x2="${width - margin.right}" y2="${ty}"/><text class="axis-label" x="${margin.left - 7}" y="${ty + 3}" text-anchor="end">${esc(fmtMetric(value, 0))}</text>`;
  }).join("");
  const points = actuals
    .slice(0, count)
    .map(
      (value, i) =>
        `<circle class="chart-point" cx="${x(i)}" cy="${y(value)}" r="2.5" fill="#6be0bb"><title>Observed: ${esc(fmtMetric(value))}</title></circle>`,
    )
    .join("");
  container.innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Observed and predicted departures across ${count} rolling-origin validation points">${grid}<path class="series-actual" d="${pathFor(actuals)}"/><path class="series-predicted" d="${pathFor(predictions)}"/>${points}<text class="axis-label" x="${margin.left}" y="${height - 5}">1</text><text class="axis-label" x="${width - margin.right}" y="${height - 5}" text-anchor="end">${count}</text></svg>`;
}

function renderTimeline(evaluation) {
  const container = document.querySelector("#fold-timeline");
  if (!evaluation) {
    container.innerHTML =
      '<div class="timeline-empty">Fold boundaries will appear with a backtest artifact.</div>';
    return;
  }
  const parsed = evaluation.folds
    .map((fold) => ({
      fold,
      start: Date.parse(fold.train_start),
      trainEnd: Date.parse(fold.train_end),
      validStart: Date.parse(fold.validation_start),
      validEnd: Date.parse(fold.validation_end),
    }))
    .filter(
      (item) => Number.isFinite(item.start) && Number.isFinite(item.validEnd),
    );
  const min = Math.min(...parsed.map((item) => item.start)),
    max = Math.max(...parsed.map((item) => item.validEnd));
  const span = Math.max(1, max - min);
  container.innerHTML = `<div class="fold-list">${parsed
    .map((item, i) => {
      const trainEnd = Math.max(0, ((item.trainEnd - min) / span) * 100);
      const validStart = Math.max(0, ((item.validStart - min) / span) * 100);
      const validWidth = Math.max(
        1,
        ((item.validEnd - item.validStart) / span) * 100,
      );
      return `<div class="fold-row"><span class="fold-label">FOLD ${String(i + 1).padStart(2, "0")}</span><div class="fold-track" title="Train through ${esc(item.fold.train_end)}; validate ${esc(item.fold.validation_start)} to ${esc(item.fold.validation_end)}"><i class="fold-train" style="width:${trainEnd}%"></i><i class="fold-valid" style="left:${validStart}%;width:${validWidth}%"></i><i class="fold-origin" style="left:${validStart}%"></i></div><span class="fold-date">${new Date(item.validStart).toISOString().slice(5, 10)}</span></div>`;
    })
    .join("")}</div>`;
}

function renderComparisons() {
  const evaluations = allEvaluations();
  const container = document.querySelector("#model-list");
  if (!evaluations.length) {
    container.innerHTML =
      '<div class="list-empty">Import multiple backtest files to compare models.</div>';
    return;
  }
  const groups = new Map();
  for (const item of evaluations) {
    const key = evaluationCohortKey(item);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(item);
  }
  container.innerHTML = [...groups.values()]
    .map((cohort) => {
      const comparable =
        cohort.length > 1 &&
        cohort.every(
          (item) =>
            item.run.payload.input_sha256 && item.run.payload.configuration,
        );
      const notice = comparable
        ? "Matched input and validation cohort. Compare scores directly; the viewer does not automatically declare a winner."
        : "No matched model comparison for this cohort. Score shown without ranking.";
      const rows = cohort
        .map(
          (item) =>
            `<div class="model-row"><div class="model-name"><i class="model-color" style="background:${item.run.color}"></i><span><strong>${esc(item.run.payload.model)}</strong><small>${esc(item.location_id)} · ${esc(item.target)} · ${esc(item.run.name)}</small></span></div><div class="model-score"><small>MAE</small><b>${esc(fmtMetric(item.metrics.mae))}</b></div><div class="model-score"><small>RMSE</small><b>${esc(fmtMetric(item.metrics.rmse))}</b></div><div class="delta">${comparable ? `n=${esc(item.metrics.n)}` : "UNRANKED"}</div></div>`,
        )
        .join("");
      return `<div class="list-empty">${esc(notice)}</div>${rows}`;
    })
    .join("");
}

function renderRuns() {
  const container = document.querySelector("#run-list");
  const count = document.querySelector("#run-count");
  count.textContent = `${loadedRuns.length} ${loadedRuns.length === 1 ? "ARTIFACT" : "ARTIFACTS"} LOADED`;
  if (!loadedRuns.length) {
    container.innerHTML =
      '<div class="list-empty">No local artifacts loaded.</div>';
    return;
  }
  container.innerHTML = loadedRuns
    .map(
      (run) =>
        `<div class="run-item"><span class="run-type ${run.type === "forecast" ? "forecast" : ""}">${run.type === "forecast" ? "↗" : "⌁"}</span><div><strong title="${esc(run.name)}">${esc(run.name)}</strong><small>${esc(run.payload.model)} · ${run.type.toUpperCase()} · ${run.payload.created_at ? esc(dateFormat.format(new Date(run.payload.created_at))) : "NO TIMESTAMP"}</small></div><button class="run-remove" data-remove="${esc(run.id)}" aria-label="Remove ${esc(run.name)}">×</button></div>`,
    )
    .join("");
}

function renderForecastTable() {
  const result = allForecastPoints();
  const body = document.querySelector("#forecast-rows");
  const button = document.querySelector("#export-csv");
  if (!result || !result.points.length) {
    body.innerHTML =
      '<tr><td colspan="6" class="table-empty">No forecast points loaded. Import a forecast JSON artifact.</td></tr>';
    button.disabled = true;
    return;
  }
  button.disabled = false;
  const points = result.points.slice(0, 200);
  body.innerHTML = points
    .map(
      (point) =>
        `<tr><td>${esc(point.location_id)}</td><td>${esc(point.target)}</td><td>${esc(point.forecast_origin || "—")}</td><td>${esc(point.target_timestamp)}</td><td>+${esc(point.horizon)}</td><td class="right">${esc(fmtMetric(point.point_prediction))}</td></tr>`,
    )
    .join("");
  if (result.points.length > points.length)
    body.insertAdjacentHTML(
      "beforeend",
      `<tr><td colspan="6" class="table-empty">Showing first ${points.length} of ${result.points.length} points. Export CSV for the full artifact.</td></tr>`,
    );
}

function render() {
  updateSeriesSelector();
  const evaluation = selectedEvaluation();
  renderMetrics(evaluation);
  renderChart(evaluation);
  renderTimeline(evaluation);
  renderComparisons();
  renderRuns();
  renderForecastTable();
}

async function importFiles(files) {
  for (const file of files) {
    try {
      addRun(JSON.parse(await file.text()), file.name);
    } catch (error) {
      showToast(
        `${file.name}: ${error instanceof Error ? error.message : "Could not read artifact."}`,
      );
    }
  }
}

async function loadLocalArtifacts() {
  const response = await fetch("/api/artifacts", {
    credentials: "same-origin",
  });
  if (!response.ok) return;
  const index = await response.json();
  for (const artifact of index.artifacts || []) {
    const result = await fetch(
      `/api/artifacts/${encodeURIComponent(artifact.filename)}`,
      { credentials: "same-origin" },
    );
    if (!result.ok) continue;
    try {
      addRun(await result.json(), artifact.filename);
    } catch {
      showToast(`Skipped unsupported artifact: ${artifact.filename}`);
    }
  }
}

function exportForecastCsv() {
  const result = allForecastPoints();
  if (!result) return;
  const fields = [
    "location_id",
    "target",
    "forecast_origin",
    "target_timestamp",
    "horizon",
    "point_prediction",
  ];
  const quote = (value) => `"${String(value ?? "").replaceAll('"', '""')}"`;
  const body = [
    fields.join(","),
    ...result.points.map((point) =>
      fields.map((field) => quote(point[field])).join(","),
    ),
  ].join("\r\n");
  const url = URL.createObjectURL(
    new Blob([body], { type: "text/csv;charset=utf-8" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = `${result.run.name.replace(/[^a-z0-9_-]+/gi, "-")}-forecasts.csv`;
  link.click();
  URL.revokeObjectURL(url);
  showToast(`Exported ${result.points.length} forecast points.`);
}

document
  .querySelector("#load-run")
  .addEventListener("click", () => input.click());
input.addEventListener("change", async () => {
  await importFiles([...input.files]);
  input.value = "";
});
document.querySelector("#clear-runs").addEventListener("click", () => {
  loadedRuns.length = 0;
  render();
});
document.querySelector("#run-list").addEventListener("click", (event) => {
  const button = event.target.closest("[data-remove]");
  if (!button) return;
  const index = loadedRuns.findIndex((run) => run.id === button.dataset.remove);
  if (index >= 0) loadedRuns.splice(index, 1);
  render();
});
document
  .querySelector("#export-csv")
  .addEventListener("click", exportForecastCsv);
document.querySelector("#series-select").addEventListener("change", (event) => {
  selectedSeriesKey = event.target.value;
  render();
});
window.addEventListener("resize", () => renderChart(selectedEvaluation()));
window.addEventListener("hashchange", () => {
  document
    .querySelectorAll(".nav-item")
    .forEach((item) =>
      item.classList.toggle(
        "active",
        item.getAttribute("href") === location.hash,
      ),
    );
});
render();
loadLocalArtifacts().catch(() => {});
