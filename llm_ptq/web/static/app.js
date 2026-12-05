const state = {
  configs: [],
  runs: [],
  activeJobId: null,
  pollTimers: new Map(),
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

// ---------------------------------------------------------------------------
// Navigation
// ---------------------------------------------------------------------------

const TAB_TITLES = {
  dashboard: "Dashboard & Accuracy-Drop Reports",
  runner: "Run Quantization Pipeline",
  sweep: "Hyperparameter Sweep Studio",
  calib: "Calibration Data Studio",
  playground: "Side-by-Side Model Playground",
  system: "Checkpoints, Background Jobs & Unit Tests",
};

$$(".nav-item").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$(".nav-item").forEach((b) => b.classList.remove("active"));
    $$(".tab-content").forEach((t) => t.classList.remove("active"));
    btn.classList.add("active");
    const tab = btn.dataset.tab;
    $(`#tab-${tab}`).classList.add("active");
    $("#page-title").textContent = TAB_TITLES[tab] || "LLM PTQ Studio";
  });
});

// ---------------------------------------------------------------------------
// API Helper
// ---------------------------------------------------------------------------

async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) {
    const err = await res.text();
    throw new Error(err || `HTTP ${res.status}`);
  }
  return res.json();
}

// ---------------------------------------------------------------------------
// System Info
// ---------------------------------------------------------------------------

async function loadSystem() {
  try {
    const sys = await api("/api/system");
    $("#sys-device").textContent = sys.cuda_available
      ? `CUDA (${sys.gpus[0]?.name || "GPU"})`
      : "CPU Only";
    $("#sys-torch").textContent = sys.torch;
    $("#sys-hf").textContent = sys.transformers;

    const pills = Object.entries(sys.backends)
      .map(([k, ok]) => `<span class="pill ${ok ? "ok" : "off"}">${k}</span>`)
      .join("");
    $("#backend-pills").innerHTML = pills;
  } catch (e) {
    console.error("Failed to load system info:", e);
  }
}

// ---------------------------------------------------------------------------
// Dashboard: Results, SVG Charts, Plots, Report
// ---------------------------------------------------------------------------

async function loadResults(source = null) {
  const sel = $("#results-source-select");
  const file = source || sel.value || "results.json";
  const data = await api(`/api/results?source=${encodeURIComponent(file)}`);

  // Populate source dropdown
  const files = data.available_files || [];
  if (files.length) {
    sel.innerHTML = files
      .map((f) => `<option value="${f}" ${f === (data.source || file) ? "selected" : ""}>${f}</option>`)
      .join("");
  } else {
    sel.innerHTML = `<option value="results.json">results.json (none yet)</option>`;
  }

  state.runs = data.runs || [];
  const activeJson = data.source || file;
  const activeCsv = activeJson.replace(/\.json$/, ".csv");
  const activeMd = activeJson.includes("sweep") ? "sweep_accuracy_drop_report.md" : "accuracy_drop_report.md";
  $("#dl-json").href = `/api/download/${encodeURIComponent(activeJson)}`;
  $("#dl-csv").href = `/api/download/${encodeURIComponent(activeCsv)}`;
  $("#dl-md").href = `/api/download/${encodeURIComponent(activeMd)}`;

  renderKPIs(state.runs);
  renderTable(state.runs);
  renderScatterSVG("#chart-ppl", state.runs, "compression_ratio", "perplexity", "Compression (×)", "Perplexity ↓", true);
  renderScatterSVG("#chart-speed", state.runs, "compression_ratio", "tokens_per_second", "Compression (×)", "Tok/s ↑", false);

  $("#report-md-preview").textContent = data.report_md || "No Markdown report found yet.";
}

function renderKPIs(runs) {
  $("#kpi-count").textContent = runs.length || "0";
  if (!runs.length) {
    $("#kpi-compress").textContent = "—";
    $("#kpi-dppl").textContent = "—";
    $("#kpi-speed").textContent = "—";
    return;
  }

  const maxCR = Math.max(...runs.map((r) => r.compression_ratio || 1));
  $("#kpi-compress").textContent = `${maxCR.toFixed(2)}×`;

  const quantRuns = runs.filter((r) => r.bits !== 16 && r.bits !== 32 && r.perplexity_delta != null);
  if (quantRuns.length) {
    const minDppl = Math.min(...quantRuns.map((r) => r.perplexity_delta));
    $("#kpi-dppl").textContent = `${minDppl >= 0 ? "+" : ""}${minDppl.toFixed(2)}`;
  } else {
    $("#kpi-dppl").textContent = "—";
  }

  const maxTps = Math.max(...runs.map((r) => r.tokens_per_second || 0));
  $("#kpi-speed").textContent = `${maxTps.toFixed(1)} tok/s`;
}

function renderTable(runs) {
  const tbody = $("#results-table tbody");
  if (!runs.length) {
    tbody.innerHTML = `<tr><td colspan="10" class="muted">No runs recorded yet. Launch a quantization run!</td></tr>`;
    return;
  }
  tbody.innerHTML = runs
    .map((r) => {
      const ppl = r.perplexity != null ? r.perplexity.toFixed(2) : "—";
      const dppl = r.perplexity_delta != null ? r.perplexity_delta : null;
      let dpplBadge = "—";
      if (dppl !== null) {
        const cls = Math.abs(dppl) < 1 ? "good" : Math.abs(dppl) < 60 ? "warn" : "bad";
        dpplBadge = `<span class="badge ${cls}">${dppl >= 0 ? "+" : ""}${dppl.toFixed(2)}</span>`;
      }
      const grp = r.group_size === -1 ? "per-ch" : `g${r.group_size}`;
      const packed = r.packed_size_mb != null ? r.packed_size_mb.toFixed(1) : (r.model_size_mb != null ? r.model_size_mb.toFixed(1) : "—");
      const cr = r.compression_ratio != null ? `${r.compression_ratio.toFixed(2)}×` : "—";
      const tps = r.tokens_per_second != null ? r.tokens_per_second.toFixed(1) : "—";
      const ttft = r.latency_first_token_ms != null ? r.latency_first_token_ms.toFixed(1) : "—";
      const qt = r.quantization_time_s != null ? r.quantization_time_s.toFixed(2) : "—";

      return `<tr>
        <td><strong>${r.method}</strong></td>
        <td>${r.bits}b</td>
        <td>${grp}</td>
        <td>${ppl}</td>
        <td>${dpplBadge}</td>
        <td>${packed}</td>
        <td>${cr}</td>
        <td>${tps}</td>
        <td>${ttft}</td>
        <td>${qt}</td>
      </tr>`;
    })
    .join("");
}

function renderScatterSVG(containerSel, runs, xKey, yKey, xLabel, yLabel, logY = false) {
  const el = $(containerSel);
  const pts = runs.filter((r) => r[xKey] != null && r[yKey] != null);
  if (!pts.length) {
    el.innerHTML = `<div class="muted">No data points available.</div>`;
    return;
  }

  const W = 540, H = 240, padL = 58, padR = 24, padT = 20, padB = 38;
  const xs = pts.map((p) => p[xKey]);
  const ysRaw = pts.map((p) => p[yKey]);
  const ys = logY ? ysRaw.map((v) => Math.log10(Math.max(v, 1))) : ysRaw;

  const minX = Math.min(...xs) * 0.9, maxX = Math.max(...xs) * 1.08;
  const minY = Math.min(...ys) * 0.95, maxY = Math.max(...ys) * 1.05 || 1;

  const sx = (v) => padL + ((v - minX) / (maxX - minX || 1)) * (W - padL - padR);
  const sy = (v) => H - padB - ((v - minY) / (maxY - minY || 1)) * (H - padT - padB);

  const colors = ["#58a6ff", "#3fb950", "#d29922", "#f85149", "#bc8cff", "#39c5cf"];
  const dots = pts
    .map((p, i) => {
      const cx = sx(p[xKey]);
      const cy = sy(logY ? Math.log10(Math.max(p[yKey], 1)) : p[yKey]);
      const c = colors[i % colors.length];
      return `
        <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="6" fill="${c}" stroke="#0d1117" stroke-width="1.5">
          <title>${p.method}: ${xLabel}=${p[xKey].toFixed(2)}, ${yLabel}=${p[yKey].toFixed(2)}</title>
        </circle>
        <text x="${(cx + 8).toFixed(1)}" y="${(cy + 3).toFixed(1)}" fill="#c9d1d9" font-size="10">${p.method}</text>
      `;
    })
    .join("");

  el.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#30363d" />
      <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#30363d" />
      <text x="${W / 2}" y="${H - 8}" text-anchor="middle" fill="#8b949e" font-size="11">${xLabel}</text>
      <text x="14" y="${H / 2}" text-anchor="middle" fill="#8b949e" font-size="11" transform="rotate(-90 14 ${H / 2})">${yLabel}${logY ? " (log10)" : ""}</text>
      ${dots}
    </svg>
  `;
}

async function loadPlots() {
  const data = await api("/api/plots");
  const grid = $("#plots-grid");
  if (!data.plots.length) {
    grid.innerHTML = `<div class="muted">No PNG plots generated yet. Click "Regenerate Plots".</div>`;
    return;
  }
  const ts = Date.now();
  grid.innerHTML = data.plots
    .map(
      (p) => `
      <div class="plot-item">
        <img src="${p.url}?t=${ts}" alt="${p.name}" />
        <div class="plot-caption">${p.name} (${p.size_kb} KB)</div>
      </div>`
    )
    .join("");
}

$("#results-source-select").addEventListener("change", (e) => loadResults(e.target.value));
$("#btn-refresh-all").addEventListener("click", () => {
  loadSystem();
  loadResults();
  loadPlots();
  loadCheckpoints();
  loadJobs();
});

$("#btn-regen-plots").addEventListener("click", async () => {
  try {
    const jsonFile = $("#results-source-select").value || "results.json";
    const csvFile = jsonFile.replace(/\.json$/, ".csv");
    const res = await api(`/api/plots/generate?csv_file=${encodeURIComponent(csvFile)}`, { method: "POST" });
    watchJob(res.job_id, null, () => loadPlots());
  } catch (e) {
    alert(`Plot generation failed: ${e.message}`);
  }
});

// ---------------------------------------------------------------------------
// YAML Configs & Runner
// ---------------------------------------------------------------------------

async function loadConfigs() {
  const data = await api("/api/configs");
  state.configs = data.configs || [];

  const nonSweep = state.configs.filter((c) => !c.is_sweep);
  const sweep = state.configs.filter((c) => c.is_sweep);

  $("#yaml-preset-select").innerHTML = nonSweep
    .map((c) => `<option value="${c.name}">${c.name}</option>`)
    .join("");
  if (nonSweep.length) {
    $("#yaml-editor").value = nonSweep[0].content;
    $("#yaml-save-name").value = nonSweep[0].name;
  }

  $("#sweep-preset-select").innerHTML = sweep
    .map((c) => `<option value="${c.name}">${c.name}</option>`)
    .join("");
  $("#sweep-base-select").innerHTML = nonSweep
    .map((c) => `<option value="llm_ptq/configs/${c.name}">${c.name}</option>`)
    .join("");
  if (sweep.length) {
    $("#sweep-yaml-editor").value = sweep[0].content;
  }
}

$("#yaml-preset-select").addEventListener("change", (e) => {
  const found = state.configs.find((c) => c.name === e.target.value);
  if (found) {
    $("#yaml-editor").value = found.content;
    $("#yaml-save-name").value = found.name;
  }
});

$("#sweep-preset-select").addEventListener("change", (e) => {
  const found = state.configs.find((c) => c.name === e.target.value);
  if (found) $("#sweep-yaml-editor").value = found.content;
});

function syncFormToYaml() {
  const model = $("#run-model").value.trim() || "gpt2";
  const method = $("#cfg-method").value;
  const bits = $("#cfg-bits").value;
  const gs = $("#cfg-group").value;
  const sym = $("#cfg-sym").value;
  const ao = $("#cfg-act-order").value;
  const csrc = $("#cfg-calib-source").value;
  const csamp = $("#cfg-calib-samples").value;
  const cseq = $("#cfg-calib-seqlen").value;

  $("#yaml-editor").value = `model_id: "${model}"
output_dir: "results/${method}_${bits}bit"
run_fp16_baseline: true
device: "auto"

eval_tasks:
  - hellaswag
  - arc_easy

calibration:
  source: "${csrc}"
  n_samples: ${csamp}
  seq_len: ${cseq}
  seed: 42

quantization:
  method: "${method}"
  bits: ${bits}
  group_size: ${gs}
  sym: ${sym}
  act_order: ${ao}
`;
}

["#run-model", "#cfg-method", "#cfg-bits", "#cfg-group", "#cfg-sym", "#cfg-act-order", "#cfg-calib-source", "#cfg-calib-samples", "#cfg-calib-seqlen"].forEach(
  (id) => $(id).addEventListener("change", () => {
    if ($("#run-mode").value === "full_pipeline") syncFormToYaml();
  })
);

$("#run-mode").addEventListener("change", (e) => {
  const mode = e.target.value;
  $("#full-pipeline-opts").classList.toggle("hidden", mode !== "full_pipeline");
  $("#demo-opts").classList.toggle("hidden", mode !== "cpu_demo");
  if (mode === "full_pipeline") syncFormToYaml();
});

$("#btn-save-yaml").addEventListener("click", async () => {
  const name = $("#yaml-save-name").value.trim();
  const content = $("#yaml-editor").value;
  if (!name) return alert("Enter a filename (e.g. my_config.yaml)");
  await api("/api/configs", {
    method: "POST",
    body: JSON.stringify({ name, content }),
  });
  await loadConfigs();
  alert(`Saved ${name}`);
});

$("#btn-launch-pipeline").addEventListener("click", async () => {
  const mode = $("#run-mode").value;
  const payload = {
    mode,
    model_id: $("#run-model").value.trim() || "gpt2",
    max_tokens: parseInt($("#run-max-tokens").value, 10) || 1024,
    local_only: $("#run-local-only").value === "true",
    yaml_content: mode === "full_pipeline" ? $("#yaml-editor").value : null,
  };
  $("#runner-console").textContent = "Launching job…\n";
  try {
    const res = await api("/api/run/pipeline", { method: "POST", body: JSON.stringify(payload) });
    watchJob(res.job_id, "#runner-console", () => {
      loadResults();
      loadCheckpoints();
      loadJobs();
    });
  } catch (e) {
    $("#runner-console").textContent += `[ERROR] ${e.message}\n`;
  }
});

$("#btn-cancel-job").addEventListener("click", async () => {
  if (!state.activeJobId) return;
  await api(`/api/jobs/${state.activeJobId}/cancel`, { method: "POST" });
});

// ---------------------------------------------------------------------------
// Sweep Studio
// ---------------------------------------------------------------------------

$("#btn-build-sweep-yaml").addEventListener("click", () => {
  const base = $("#sweep-base-select").value;
  const bits = $$(".sw-bits:checked").map((x) => parseInt(x.value, 10));
  const gs = $$(".sw-gs:checked").map((x) => parseInt(x.value, 10));
  const ao = $$(".sw-ao:checked").map((x) => x.value === "true");

  $("#sweep-yaml-editor").value = `base_config: "${base}"

grid:
  quantization.bits: [${bits.join(", ")}]
  quantization.group_size: [${gs.join(", ")}]
  quantization.act_order: [${ao.join(", ")}]
`;
});

$("#btn-launch-sweep").addEventListener("click", async () => {
  const yaml_content = $("#sweep-yaml-editor").value;
  $("#sweep-console").textContent = "Launching grid sweep…\n";
  try {
    const res = await api("/api/run/sweep", { method: "POST", body: JSON.stringify({ yaml_content }) });
    watchJob(res.job_id, "#sweep-console", () => {
      loadResults("sweep_results.json");
      loadJobs();
    });
  } catch (e) {
    $("#sweep-console").textContent += `[ERROR] ${e.message}\n`;
  }
});

// ---------------------------------------------------------------------------
// Calibration Studio
// ---------------------------------------------------------------------------

$("#btn-preview-calib").addEventListener("click", async () => {
  const payload = {
    model_id: $("#calib-model").value.trim() || "gpt2",
    n_samples: parseInt($("#calib-n").value, 10) || 4,
    seq_len: parseInt($("#calib-seqlen").value, 10) || 64,
    strategy: $("#calib-strategy").value,
    text: $("#calib-text").value,
  };
  $("#calib-stats").textContent = "Tokenizing and selecting…";
  try {
    const res = await api("/api/calibration/preview", { method: "POST", body: JSON.stringify(payload) });
    $("#calib-stats").textContent = `Pool: ${res.pool_size} chunks | Selected: ${res.selected_count} samples | Strategy: ${res.strategy} | SeqLen: ${res.seq_len}`;
    $("#calib-chunks").innerHTML = res.previews
      .map(
        (p) => `
        <div class="chunk-card">
          <div class="muted">Sample #${p.index + 1} (${p.n_tokens} tokens)</div>
          <div>${escapeHtml(p.text_preview)}</div>
        </div>`
      )
      .join("");
  } catch (e) {
    $("#calib-stats").textContent = `Error: ${e.message}`;
  }
});

// ---------------------------------------------------------------------------
// Side-by-Side Playground
// ---------------------------------------------------------------------------

$("#btn-pg-generate").addEventListener("click", async () => {
  const ckpt = $("#pg-checkpoint").value;
  if (!ckpt) return alert("No quantized checkpoint available yet.");
  $("#pg-base-out").textContent = "Generating…";
  $("#pg-quant-out").textContent = "Generating…";
  try {
    const res = await api("/api/playground/generate", {
      method: "POST",
      body: JSON.stringify({
        baseline_model: $("#pg-baseline").value.trim() || "gpt2",
        checkpoint_name: ckpt,
        prompt: $("#pg-prompt").value,
        max_new_tokens: parseInt($("#pg-tokens").value, 10) || 40,
      }),
    });
    $("#pg-base-out").textContent = res.baseline.output_text;
    $("#pg-base-meta").textContent = `${res.baseline.tokens_per_second} tok/s · ${res.baseline.latency_ms} ms`;
    $("#pg-quant-out").textContent = res.quantized.output_text;
    $("#pg-quant-meta").textContent = `${res.quantized.tokens_per_second} tok/s · ${res.quantized.latency_ms} ms`;
  } catch (e) {
    $("#pg-base-out").textContent = `Error: ${e.message}`;
    $("#pg-quant-out").textContent = "";
  }
});

// ---------------------------------------------------------------------------
// Checkpoints, Tests & Jobs
// ---------------------------------------------------------------------------

async function loadCheckpoints() {
  const data = await api("/api/checkpoints");
  const ckpts = data.checkpoints || [];

  $("#pg-checkpoint").innerHTML = ckpts.length
    ? ckpts.map((c) => `<option value="${c.name}">${c.name} (${c.size_mb} MB)</option>`).join("")
    : `<option value="">No checkpoints saved</option>`;

  const list = $("#checkpoints-list");
  if (!ckpts.length) {
    list.innerHTML = `<div class="muted">No checkpoints saved in results/checkpoints/ yet.</div>`;
    return;
  }
  list.innerHTML = ckpts
    .map(
      (c) => `
      <div class="ckpt-card">
        <div>
          <strong>${c.name}</strong>
          <div class="muted">${c.size_mb} MB · ${c.files.join(", ")}</div>
        </div>
        <button class="btn btn-danger btn-sm" onclick="deleteCheckpoint('${c.name}')">Delete</button>
      </div>`
    )
    .join("");
}

window.deleteCheckpoint = async (name) => {
  await api(`/api/checkpoints/${encodeURIComponent(name)}`, { method: "DELETE" });
  loadCheckpoints();
};

$("#btn-run-tests").addEventListener("click", async () => {
  $("#test-console").textContent = "Running pytest llm_ptq/tests/ …\n";
  const res = await api("/api/tests/run", { method: "POST" });
  watchJob(res.job_id, "#test-console", () => loadJobs());
});

async function loadJobs() {
  const data = await api("/api/jobs");
  const tbody = $("#jobs-table tbody");
  const jobs = data.jobs || [];
  if (!jobs.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="muted">No jobs launched in this session.</td></tr>`;
    return;
  }
  tbody.innerHTML = jobs
    .map((j) => {
      const cls = j.status === "completed" ? "good" : j.status === "running" ? "warn" : "bad";
      return `<tr>
        <td><code>${j.id}</code></td>
        <td>${j.kind}</td>
        <td><span class="badge ${cls}">${j.status}</span></td>
        <td>${j.return_code ?? "—"}</td>
        <td>${j.log_lines}</td>
        <td><code>${escapeHtml(j.command)}</code></td>
      </tr>`;
    })
    .join("");
}

function watchJob(jobId, consoleSel, onDone) {
  state.activeJobId = jobId;
  let offset = 0;
  const pill = $("#active-job-pill");
  pill.textContent = `Running job ${jobId}…`;
  pill.classList.remove("hidden");
  $("#btn-cancel-job").classList.remove("hidden");

  if (state.pollTimers.has(jobId)) clearInterval(state.pollTimers.get(jobId));
  const timer = setInterval(async () => {
    try {
      const job = await api(`/api/jobs/${jobId}?offset=${offset}`);
      if (job.logs.length && consoleSel) {
        const con = $(consoleSel);
        con.textContent += job.logs.join("\n") + "\n";
        con.scrollTop = con.scrollHeight;
      }
      offset = job.total_lines;
      if (job.status !== "running") {
        clearInterval(timer);
        state.pollTimers.delete(jobId);
        if (state.activeJobId === jobId) state.activeJobId = null;
        if (state.pollTimers.size === 0) {
          pill.classList.add("hidden");
          $("#btn-cancel-job").classList.add("hidden");
        }
        if (onDone) onDone(job);
      }
    } catch (e) {
      clearInterval(timer);
      state.pollTimers.delete(jobId);
    }
  }, 1000);
  state.pollTimers.set(jobId, timer);
}

function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------

(async function init() {
  await Promise.all([
    loadSystem(),
    loadResults(),
    loadPlots(),
    loadConfigs(),
    loadCheckpoints(),
    loadJobs(),
  ]);
})();
