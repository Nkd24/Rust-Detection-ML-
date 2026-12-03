// Frontend logic for Rust % Field Predictor & Statistics Dashboard

let cachedStats = null;
let lastPrediction = null;
let lastInputs = null;
let sessionHistory = [];
let currentErrMode = "rust";

function isDarkMode() {
  return document.documentElement.classList.contains("dark");
}

function plotlyBaseLayout(extra = {}) {
  const dark = isDarkMode();
  return Object.assign(
    {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { color: dark ? "#cbd5e1" : "#334155", size: 11 },
      margin: { t: 20, r: 16, b: 42, l: 48 },
      xaxis: {
        gridcolor: dark ? "#1e293b" : "#e2e8f0",
        zerolinecolor: dark ? "#334155" : "#cbd5e1",
      },
      yaxis: {
        gridcolor: dark ? "#1e293b" : "#e2e8f0",
        zerolinecolor: dark ? "#334155" : "#cbd5e1",
      },
      legend: { orientation: "h", y: 1.12, x: 0 },
    },
    extra
  );
}

function showToast(message, type = "error") {
  const container = document.getElementById("toast-container");
  const el = document.createElement("div");
  const colors =
    type === "error"
      ? "bg-rose-600 text-white"
      : type === "warning"
      ? "bg-amber-500 text-slate-950"
      : "bg-emerald-600 text-white";
  el.className = `px-4 py-2.5 rounded-xl shadow-lg text-xs font-semibold ${colors} transition-opacity duration-300`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    setTimeout(() => el.remove(), 300);
  }, 4000);
}

function toggleTheme() {
  const html = document.documentElement;
  html.classList.toggle("dark");
  const dark = isDarkMode();
  localStorage.setItem("rust_theme", dark ? "dark" : "light");
  document.getElementById("theme-icon").textContent = dark ? "☀️ Light" : "🌙 Dark";
  if (lastPrediction && lastInputs) {
    renderPredictContextCharts(lastInputs, lastPrediction);
  }
  if (cachedStats && !document.getElementById("page-stats").classList.contains("hidden")) {
    renderAllStatsCharts();
  }
}

function initTheme() {
  const saved = localStorage.getItem("rust_theme");
  if (saved === "light") {
    document.documentElement.classList.remove("dark");
  }
  const dark = isDarkMode();
  document.getElementById("theme-icon").textContent = dark ? "☀️ Light" : "🌙 Dark";
}

function switchTab(tab) {
  const predPage = document.getElementById("page-predict");
  const statsPage = document.getElementById("page-stats");
  const navPred = document.getElementById("nav-predict");
  const navStats = document.getElementById("nav-stats");

  if (tab === "predict") {
    predPage.classList.remove("hidden");
    statsPage.classList.add("hidden");
    navPred.classList.add("tab-active");
    navStats.classList.remove("tab-active");
  } else {
    predPage.classList.add("hidden");
    statsPage.classList.remove("hidden");
    navStats.classList.add("tab-active");
    navPred.classList.remove("tab-active");
    loadStatsIfNeeded();
  }
}

// Sync angle slider & input
const angleSlider = document.getElementById("angle_slider");
const angleInput = document.getElementById("angle_deg");
const angleDisplay = document.getElementById("angle-display");

angleSlider.addEventListener("input", () => {
  angleInput.value = angleSlider.value;
  angleDisplay.textContent = `${parseFloat(angleSlider.value).toFixed(1)}°`;
});
angleInput.addEventListener("input", () => {
  const v = parseFloat(angleInput.value);
  if (!Number.isNaN(v) && v >= 0 && v <= 360) {
    angleSlider.value = v;
    angleDisplay.textContent = `${v.toFixed(1)}°`;
  }
});

function getFormValues() {
  const ids = ["ex_re", "ex_im", "ey_re", "ey_im", "angle_deg"];
  const vals = {};
  for (const id of ids) {
    const v = parseFloat(document.getElementById(id).value);
    if (!Number.isFinite(v)) {
      throw new Error(`Invalid numeric value for ${id}`);
    }
    vals[id] = v;
  }
  if (vals.angle_deg < 0 || vals.angle_deg > 360) {
    throw new Error("Angle must be between 0 and 360 degrees.");
  }
  return vals;
}

document.getElementById("predict-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  await runPrediction(false);
});

async function runPrediction(keepGroundTruth = false) {
  let payload;
  try {
    payload = getFormValues();
  } catch (err) {
    showToast(err.message, "error");
    return;
  }

  if (!keepGroundTruth) {
    document.getElementById("sample-ground-truth").classList.add("hidden");
  }

  const spinner = document.getElementById("predict-spinner");
  const btn = document.getElementById("predict-btn");
  spinner.classList.remove("hidden");
  btn.disabled = true;

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Prediction request failed");
    }
    const data = await res.json();
    lastInputs = payload;
    lastPrediction = data;
    renderPredictionResult(payload, data);
    addToHistory(payload, data);
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    spinner.classList.add("hidden");
    btn.disabled = false;
  }
}

async function loadRandomExample() {
  try {
    const res = await fetch("/random-example");
    if (!res.ok) throw new Error("Failed to fetch random example");
    const row = await res.json();
    document.getElementById("ex_re").value = row.ex_re;
    document.getElementById("ex_im").value = row.ex_im;
    document.getElementById("ey_re").value = row.ey_re;
    document.getElementById("ey_im").value = row.ey_im;
    document.getElementById("angle_deg").value = row.angle_deg;
    angleSlider.value = row.angle_deg;
    angleDisplay.textContent = `${row.angle_deg.toFixed(1)}°`;

    const gtBox = document.getElementById("sample-ground-truth");
    gtBox.innerHTML = `Loaded sample from <strong>File #${row.file_id} (Group ${row.group})</strong> — True Rust: <strong class="font-mono">${row.actual_rust_pct}%</strong>`;
    gtBox.classList.remove("hidden");

    await runPrediction(true);
  } catch (err) {
    showToast(err.message, "error");
  }
}

function severityStyle(severity) {
  switch (severity) {
    case "Low":
      return { badge: "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-300", bar: "#10b981" };
    case "Moderate":
      return { badge: "bg-amber-100 text-amber-800 dark:bg-amber-900/50 dark:text-amber-300", bar: "#f59e0b" };
    case "High":
      return { badge: "bg-orange-100 text-orange-800 dark:bg-orange-900/50 dark:text-orange-300", bar: "#f97316" };
    default:
      return { badge: "bg-rose-100 text-rose-800 dark:bg-rose-900/50 dark:text-rose-300", bar: "#ef4444" };
  }
}

function renderPredictionResult(inputs, data) {
  document.getElementById("result-placeholder").classList.add("hidden");
  document.getElementById("result-content").classList.remove("hidden");

  document.getElementById("res-rust").textContent = data.predicted_rust_pct.toFixed(1);
  document.getElementById("res-interval").textContent = `${data.interval_low.toFixed(1)}% to ${data.interval_high.toFixed(1)}%`;

  const sev = severityStyle(data.severity);
  const sevBadge = document.getElementById("res-severity-badge");
  sevBadge.textContent = `${data.severity} Rust`;
  sevBadge.className = `px-3 py-1 rounded-full text-xs font-bold uppercase tracking-wide ${sev.badge}`;

  const grpProb = data.group_pred === "B" ? data.prob_group_b * 100 : (1 - data.prob_group_b) * 100;
  document.getElementById("res-group-badge").textContent = `Group ${data.group_pred} (${grpProb.toFixed(1)}% match)`;

  const bar = document.getElementById("res-gauge-bar");
  bar.style.width = `${Math.max(0, Math.min(100, data.predicted_rust_pct))}%`;
  bar.style.backgroundColor = sev.bar;

  const band = document.getElementById("res-interval-band");
  band.style.left = `${Math.max(0, data.interval_low)}%`;
  band.style.width = `${Math.max(1, data.interval_high - data.interval_low)}%`;

  document.getElementById("res-conf-note").textContent = data.confidence_note;

  const warnBox = document.getElementById("res-warnings");
  if (data.out_of_range_warnings && data.out_of_range_warnings.length > 0) {
    warnBox.innerHTML = `<strong>Out-of-Range Warning:</strong> ${data.out_of_range_warnings.join(" | ")}`;
    warnBox.classList.remove("hidden");
    showToast("Inputs are outside the training distribution range.", "warning");
  } else {
    warnBox.classList.add("hidden");
  }

  renderPredictContextCharts(inputs, data);
}

function renderPredictContextCharts(inputs, data) {
  const phasors = data.context?.phasors || {};
  const r0 = phasors.rust_0;
  const r100 = phasors.rust_100;

  const phasorTraces = [];
  if (r0 && r100) {
    phasorTraces.push(
      {
        x: [r0.ex_re, r100.ex_re],
        y: [r0.ex_im, r100.ex_im],
        mode: "lines+markers",
        name: "Ex Ref (0%→100%)",
        line: { color: "#06b6d4", dash: "dot", width: 2 },
        marker: { size: [7, 9], symbol: ["circle-open", "square"] },
      },
      {
        x: [r0.ey_re, r100.ey_re],
        y: [r0.ey_im, r100.ey_im],
        mode: "lines+markers",
        name: "Ey Ref (0%→100%)",
        line: { color: "#6366f1", dash: "dot", width: 2 },
        marker: { size: [7, 9], symbol: ["circle-open", "square"] },
      }
    );
  }
  phasorTraces.push(
    {
      x: [inputs.ex_re],
      y: [inputs.ex_im],
      mode: "markers",
      name: "Input Ex",
      marker: { color: "#06b6d4", size: 12, symbol: "star", line: { width: 1, color: "#fff" } },
    },
    {
      x: [inputs.ey_re],
      y: [inputs.ey_im],
      mode: "markers",
      name: "Input Ey",
      marker: { color: "#f43f5e", size: 12, symbol: "star", line: { width: 1, color: "#fff" } },
    }
  );

  Plotly.newPlot(
    "chart-phasor",
    phasorTraces,
    plotlyBaseLayout({
      xaxis: { ...plotlyBaseLayout().xaxis, title: "Re(E)" },
      yaxis: { ...plotlyBaseLayout().yaxis, title: "Im(E)", scaleanchor: "x", scaleratio: 1 },
    }),
    { responsive: true, displayModeBar: false }
  );

  // |E| vs Rust curve at matched angle
  const curve = data.context?.curve || { rust: [], mag_ex: [], mag_ey: [] };
  const inMagEx = Math.hypot(inputs.ex_re, inputs.ex_im);
  const inMagEy = Math.hypot(inputs.ey_re, inputs.ey_im);

  const curveTraces = [
    {
      x: curve.rust,
      y: curve.mag_ex,
      mode: "lines",
      name: "Ref |Ex|",
      line: { color: "#06b6d4", width: 2.5 },
    },
    {
      x: curve.rust,
      y: curve.mag_ey,
      mode: "lines",
      name: "Ref |Ey|",
      line: { color: "#6366f1", width: 2.5 },
    },
    {
      x: [data.predicted_rust_pct, data.predicted_rust_pct],
      y: [inMagEx, inMagEy],
      mode: "markers",
      name: "Your Input @ Pred",
      marker: { color: ["#06b6d4", "#f43f5e"], size: 10, symbol: "diamond" },
    },
  ];

  Plotly.newPlot(
    "chart-angle-curve",
    curveTraces,
    plotlyBaseLayout({
      xaxis: { ...plotlyBaseLayout().xaxis, title: "Rust %", range: [0, 100] },
      yaxis: { ...plotlyBaseLayout().yaxis, title: "|E| Magnitude" },
      shapes: [
        {
          type: "rect",
          xref: "x",
          yref: "paper",
          x0: data.interval_low,
          x1: data.interval_high,
          y0: 0,
          y1: 1,
          fillcolor: "rgba(99, 102, 241, 0.14)",
          line: { width: 0 },
        },
        {
          type: "line",
          xref: "x",
          yref: "paper",
          x0: data.predicted_rust_pct,
          x1: data.predicted_rust_pct,
          y0: 0,
          y1: 1,
          line: { color: "#f43f5e", width: 1.5, dash: "dash" },
        },
      ],
    }),
    { responsive: true, displayModeBar: false }
  );
}

function addToHistory(inputs, data) {
  sessionHistory.unshift({
    time: new Date().toLocaleTimeString(),
    inputs,
    data,
  });
  sessionHistory = sessionHistory.slice(0, 20);
  renderHistory();
}

function clearHistory() {
  sessionHistory = [];
  renderHistory();
}

function loadHistoryItem(idx) {
  const item = sessionHistory[idx];
  if (!item) return;
  document.getElementById("ex_re").value = item.inputs.ex_re;
  document.getElementById("ex_im").value = item.inputs.ex_im;
  document.getElementById("ey_re").value = item.inputs.ey_re;
  document.getElementById("ey_im").value = item.inputs.ey_im;
  document.getElementById("angle_deg").value = item.inputs.angle_deg;
  angleSlider.value = item.inputs.angle_deg;
  angleDisplay.textContent = `${item.inputs.angle_deg.toFixed(1)}°`;
  renderPredictionResult(item.inputs, item.data);
}

function renderHistory() {
  const tbody = document.getElementById("history-body");
  if (sessionHistory.length === 0) {
    tbody.innerHTML = '<tr><td colspan="8" class="py-4 text-center text-slate-400">No predictions yet in this session.</td></tr>';
    return;
  }
  tbody.innerHTML = sessionHistory
    .map((item, idx) => {
      const { inputs, data, time } = item;
      const sev = severityStyle(data.severity);
      return `<tr onclick="loadHistoryItem(${idx})" class="hover:bg-slate-50 dark:hover:bg-slate-800/60 cursor-pointer">
        <td class="py-2 pr-3 font-mono text-slate-400">${time}</td>
        <td class="py-2 pr-3 font-mono">(${inputs.ex_re.toFixed(3)}, ${inputs.ex_im.toFixed(3)})</td>
        <td class="py-2 pr-3 font-mono">(${inputs.ey_re.toFixed(3)}, ${inputs.ey_im.toFixed(3)})</td>
        <td class="py-2 pr-3 font-mono">${inputs.angle_deg.toFixed(1)}°</td>
        <td class="py-2 pr-3 font-bold">${data.predicted_rust_pct.toFixed(1)}%</td>
        <td class="py-2 pr-3 font-mono">[${data.interval_low.toFixed(1)}, ${data.interval_high.toFixed(1)}]</td>
        <td class="py-2 pr-3">Group ${data.group_pred}</td>
        <td class="py-2"><span class="px-2 py-0.5 rounded-full text-[11px] font-semibold ${sev.badge}">${data.severity}</span></td>
      </tr>`;
    })
    .join("");
}

async function runBatchPredict() {
  const fileInput = document.getElementById("batch-file");
  if (!fileInput.files || fileInput.files.length === 0) {
    showToast("Please choose a CSV file first.", "warning");
    return;
  }
  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  try {
    const res = await fetch("/predict-batch?format=csv", {
      method: "POST",
      body: formData,
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Batch prediction failed");
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "rust_predictions.csv";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);

    const sum = document.getElementById("batch-summary");
    sum.textContent = "Batch predictions downloaded as rust_predictions.csv";
    sum.classList.remove("hidden");
    showToast("Batch prediction completed!", "success");
  } catch (err) {
    showToast(err.message, "error");
  }
}

// ==================== PAGE 2: STATISTICS ====================

async function loadStatsIfNeeded() {
  if (cachedStats) {
    renderAllStatsCharts();
    return;
  }
  try {
    const res = await fetch("/stats");
    if (!res.ok) throw new Error("Failed to load stats");
    cachedStats = await res.json();
    document.getElementById("stats-loading").classList.add("hidden");
    document.getElementById("stats-content").classList.remove("hidden");
    populateStatsHeader();
    renderAllStatsCharts();
  } catch (err) {
    showToast(err.message, "error");
  }
}

function populateStatsHeader() {
  const ov = cachedStats.dataset.overview;
  const cv = cachedStats.model.cv_ensemble;
  const test = cachedStats.model.final_test;

  const cards = [
    { label: "Total Rows", value: ov.total_rows.toLocaleString(), sub: `${ov.total_files} xlsx (${ov.experiments} exp)` },
    { label: "Angular Grid", value: `${ov.angles_per_experiment}`, sub: `${ov.angle_step_deg}° step [0–356.4°]` },
    { label: "Rust Levels", value: `${ov.rust_levels}`, sub: `${ov.rust_step_pct}% step [0–100%]` },
    { label: "Group-CV MAE", value: `${cv.mae.toFixed(2)}%`, sub: `R² = ${cv.r2.toFixed(3)} (vs 8.50 base)` },
    { label: "Final Test MAE", value: `${test.mae.toFixed(2)}%`, sub: `RMSE = ${test.rmse.toFixed(2)}%` },
    { label: "90% Coverage", value: `${(cachedStats.model.conformal_interval.oof_coverage * 100).toFixed(1)}%`, sub: `Calibrated CQR` },
  ];

  document.getElementById("kpi-cards").innerHTML = cards
    .map(
      (c) => `<div class="bg-white dark:bg-slate-900 rounded-xl border border-slate-200 dark:border-slate-800 p-4 shadow-sm">
        <div class="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">${c.label}</div>
        <div class="text-2xl font-extrabold mt-1">${c.value}</div>
        <div class="text-xs text-slate-500 dark:text-slate-400 mt-0.5">${c.sub}</div>
      </div>`
    )
    .join("");

  const groups = cachedStats.dataset.groups;
  document.getElementById("group-cards").innerHTML = ["A", "B"]
    .map((g) => {
      const info = groups[g];
      const badge =
        g === "A"
          ? "bg-blue-100 text-blue-800 dark:bg-blue-900/40 dark:text-blue-300"
          : "bg-rose-100 text-rose-800 dark:bg-rose-900/40 dark:text-rose-300";
      const desc =
        g === "A"
          ? "Large angle variation (std 0.30–0.53) and strong 0→100% rust swing (~0.11–0.28), with ~0.03 inter-file noise."
          : "Almost deterministic across files (~0.002 noise), but static background (~0.18–0.23 std) dwarfs the ~0.004 rust swing.";
      return `<div class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-5 shadow-sm">
        <div class="flex items-center justify-between mb-2">
          <span class="px-2.5 py-0.5 rounded-full text-xs font-bold ${badge}">Group ${g}</span>
          <span class="text-xs font-mono text-slate-500">Files: [${info.file_ids.join(", ")}] (${info.n_rows.toLocaleString()} rows)</span>
        </div>
        <p class="text-xs text-slate-600 dark:text-slate-300">${desc}</p>
        <div class="grid grid-cols-2 gap-2 mt-3 text-xs font-mono">
          <div class="p-2 rounded bg-slate-50 dark:bg-slate-800/70">ey_im swing: <strong>${info.mean_swing_0_to_100.ey_im}</strong></div>
          <div class="p-2 rounded bg-slate-50 dark:bg-slate-800/70">ey_im noise: <strong>${info.mean_inter_file_std.ey_im}</strong></div>
        </div>
      </div>`;
    })
    .join("");

  // Model Comparison Table
  const rows = cachedStats.model.comparison;
  document.getElementById("model-comparison-body").innerHTML = rows
    .map((r) => {
      const hl = r.highlight ? "bg-indigo-50/70 dark:bg-indigo-950/30 font-semibold" : "";
      return `<tr class="${hl}">
        <td class="py-2.5 pr-4">${r.model}</td>
        <td class="py-2.5 pr-4 font-mono">${r.mae.toFixed(3)}</td>
        <td class="py-2.5 pr-4 font-mono">${r.rmse.toFixed(3)}</td>
        <td class="py-2.5 pr-4 font-mono">${r.r2 !== null && r.r2 !== undefined ? r.r2.toFixed(4) : "—"}</td>
        <td class="py-2.5 pr-4 font-mono">${r.mae_group_A !== null && r.mae_group_A !== undefined ? r.mae_group_A.toFixed(3) : "—"}</td>
        <td class="py-2.5 font-mono">${r.mae_group_B !== null && r.mae_group_B !== undefined ? r.mae_group_B.toFixed(3) : "—"}</td>
      </tr>`;
    })
    .join("");

  // Limitations
  document.getElementById("limitations-list").innerHTML = cachedStats.model.limitations
    .map((l) => `<li>${l}</li>`)
    .join("");
}

function renderAllStatsCharts() {
  if (!cachedStats) return;
  renderPredVsTrue();
  renderResiduals();
  renderErrorBreakdown(currentErrMode);
  renderFeatureImportance();
  renderDistributionPlot();
  renderCorrelationHeatmap();
  renderSignalVsRust();
  renderPolarPlot();
}

function renderPredVsTrue() {
  const s = cachedStats.model.scatter_sample;
  const xA = [], yA = [], xB = [], yB = [];
  for (let i = 0; i < s.y_true.length; i++) {
    if (s.group[i] === "A") {
      xA.push(s.y_true[i]);
      yA.push(s.y_pred[i]);
    } else {
      xB.push(s.y_true[i]);
      yB.push(s.y_pred[i]);
    }
  }
  Plotly.newPlot(
    "chart-pred-true",
    [
      { x: xA, y: yA, mode: "markers", type: "scattergl", name: "Group A", marker: { color: "#3b82f6", size: 4, opacity: 0.45 } },
      { x: xB, y: yB, mode: "markers", type: "scattergl", name: "Group B", marker: { color: "#ef4444", size: 4, opacity: 0.45 } },
      { x: [0, 100], y: [0, 100], mode: "lines", name: "Ideal y=x", line: { color: "#94a3b8", dash: "dash", width: 1.5 } },
    ],
    plotlyBaseLayout({
      xaxis: { ...plotlyBaseLayout().xaxis, title: "True Rust %", range: [0, 100] },
      yaxis: { ...plotlyBaseLayout().yaxis, title: "Predicted Rust %", range: [0, 100] },
    }),
    { responsive: true, displayModeBar: false }
  );
}

function renderResiduals() {
  const rh = cachedStats.model.residual_hist;
  Plotly.newPlot(
    "chart-residuals",
    [
      { x: rh.A.centers, y: rh.A.counts, type: "bar", name: "Group A", marker: { color: "rgba(59,130,246,0.65)" } },
      { x: rh.B.centers, y: rh.B.counts, type: "bar", name: "Group B", marker: { color: "rgba(239,68,68,0.65)" } },
    ],
    plotlyBaseLayout({
      barmode: "overlay",
      xaxis: { ...plotlyBaseLayout().xaxis, title: "Residual (Predicted - True Rust %)" },
      yaxis: { ...plotlyBaseLayout().yaxis, title: "Count" },
    }),
    { responsive: true, displayModeBar: false }
  );
}

function renderErrorBreakdown(mode) {
  currentErrMode = mode;
  for (const m of ["rust", "angle", "file"]) {
    const btn = document.getElementById(`err-btn-${m}`);
    if (m === mode) {
      btn.className = "px-2.5 py-1 rounded text-xs font-semibold bg-indigo-600 text-white cursor-pointer";
    } else {
      btn.className = "px-2.5 py-1 rounded text-xs font-semibold bg-slate-200 dark:bg-slate-800 cursor-pointer";
    }
  }

  const cv = cachedStats.model.cv_ensemble;
  const test = cachedStats.model.final_test;
  let x = [], y = [], colors = "#0ea5e9", xTitle = "";

  if (mode === "rust") {
    x = cv.by_rust_bin.map((b) => b.bin);
    y = cv.by_rust_bin.map((b) => b.mae);
    xTitle = "Rust % Bin";
  } else if (mode === "angle") {
    x = cv.by_angle_sector.map((b) => b.sector);
    y = cv.by_angle_sector.map((b) => b.mae);
    xTitle = "Angle Sector (deg)";
  } else {
    const pfCv = cv.per_file || {};
    const pfTest = test.per_file || {};
    const entries = [];
    for (const fid of Object.keys(pfCv)) {
      entries.push({ label: `F${fid} (CV)`, mae: pfCv[fid].mae, test: false });
    }
    for (const fid of Object.keys(pfTest)) {
      entries.push({ label: `F${fid} (Test)`, mae: pfTest[fid].mae, test: true });
    }
    x = entries.map((e) => e.label);
    y = entries.map((e) => e.mae);
    colors = entries.map((e) => (e.test ? "#f59e0b" : "#0ea5e9"));
    xTitle = "Experiment File";
  }

  Plotly.newPlot(
    "chart-error-breakdown",
    [{ x, y, type: "bar", marker: { color: colors } }],
    plotlyBaseLayout({
      xaxis: { ...plotlyBaseLayout().xaxis, title: xTitle },
      yaxis: { ...plotlyBaseLayout().yaxis, title: "MAE (Rust %)" },
    }),
    { responsive: true, displayModeBar: false }
  );
}

function renderFeatureImportance() {
  const top = cachedStats.model.feature_importance.slice(0, 18).reverse();
  Plotly.newPlot(
    "chart-feat-imp",
    [
      {
        x: top.map((t) => t.importance),
        y: top.map((t) => t.feature),
        type: "bar",
        orientation: "h",
        marker: { color: "#6366f1" },
      },
    ],
    plotlyBaseLayout({
      margin: { t: 10, r: 16, b: 36, l: 135 },
      xaxis: { ...plotlyBaseLayout().xaxis, title: "Normalized Importance (%)" },
    }),
    { responsive: true, displayModeBar: false }
  );
}

function renderDistributionPlot() {
  const ch = document.getElementById("dist-channel-select").value;
  const dist = cachedStats.dataset.distributions[ch];
  Plotly.newPlot(
    "chart-dist",
    [
      { x: dist.A.centers, y: dist.A.counts, type: "bar", name: "Group A", marker: { color: "rgba(59,130,246,0.65)" } },
      { x: dist.B.centers, y: dist.B.counts, type: "bar", name: "Group B", marker: { color: "rgba(239,68,68,0.65)" } },
    ],
    plotlyBaseLayout({
      barmode: "overlay",
      xaxis: { ...plotlyBaseLayout().xaxis, title: ch },
      yaxis: { ...plotlyBaseLayout().yaxis, title: "Count" },
    }),
    { responsive: true, displayModeBar: false }
  );
}

function renderCorrelationHeatmap() {
  const corr = cachedStats.dataset.correlation;
  Plotly.newPlot(
    "chart-corr",
    [
      {
        z: corr.matrix,
        x: corr.labels,
        y: corr.labels,
        type: "heatmap",
        colorscale: "RdBu",
        zmin: -1,
        zmax: 1,
      },
    ],
    plotlyBaseLayout({
      margin: { t: 15, r: 15, b: 65, l: 75 },
    }),
    { responsive: true, displayModeBar: false }
  );
}

function renderSignalVsRust() {
  const ch = document.getElementById("rust-curve-channel").value;
  const sr = cachedStats.dataset.signal_vs_rust;
  const traces = [];

  for (const [grp, color, fill] of [
    ["A", "#3b82f6", "rgba(59,130,246,0.16)"],
    ["B", "#ef4444", "rgba(239,68,68,0.16)"],
  ]) {
    const d = sr[grp][ch];
    const upper = d.mean.map((m, i) => m + d.std[i]);
    const lower = d.mean.map((m, i) => m - d.std[i]);
    traces.push(
      {
        x: d.rust.concat([...d.rust].reverse()),
        y: upper.concat(lower.reverse()),
        fill: "toself",
        fillcolor: fill,
        line: { color: "transparent" },
        name: `Group ${grp} ±1 std`,
        showlegend: false,
        type: "scatter",
      },
      {
        x: d.rust,
        y: d.mean,
        mode: "lines",
        name: `Group ${grp} mean`,
        line: { color, width: 2.5 },
      }
    );
  }

  Plotly.newPlot(
    "chart-signal-rust",
    traces,
    plotlyBaseLayout({
      xaxis: { ...plotlyBaseLayout().xaxis, title: "Rust %" },
      yaxis: { ...plotlyBaseLayout().yaxis, title: ch },
    }),
    { responsive: true, displayModeBar: false }
  );
}

function renderPolarPlot() {
  const grp = document.getElementById("polar-group-select").value;
  const p = cachedStats.dataset.polar[grp];
  const theta = p.angles_deg.concat([p.angles_deg[0]]);
  const levels = ["0", "25", "50", "75", "100"];
  const colors = ["#10b981", "#06b6d4", "#6366f1", "#f59e0b", "#ef4444"];

  const traces = levels.map((lvl, idx) => {
    const r = p.by_rust[lvl].mag_ey;
    return {
      type: "scatterpolar",
      r: r.concat([r[0]]),
      theta,
      mode: "lines",
      name: `${lvl}%`,
      line: { color: colors[idx], width: 2 },
    };
  });

  const dark = isDarkMode();
  Plotly.newPlot(
    "chart-polar",
    traces,
    {
      paper_bgcolor: "rgba(0,0,0,0)",
      font: { color: dark ? "#cbd5e1" : "#334155", size: 11 },
      margin: { t: 30, r: 30, b: 30, l: 30 },
      polar: {
        bgcolor: "rgba(0,0,0,0)",
        radialaxis: { gridcolor: dark ? "#334155" : "#cbd5e1" },
        angularaxis: { gridcolor: dark ? "#334155" : "#cbd5e1" },
      },
      legend: { orientation: "h", y: -0.15, x: 0.1 },
    },
    { responsive: true, displayModeBar: false }
  );
}

initTheme();
