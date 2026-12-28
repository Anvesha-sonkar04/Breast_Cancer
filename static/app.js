(() => {
  "use strict";

  const state = {
    meta: null,
    activeTab: "paste",
    activeGroup: "mean",
    formValues: new Array(30).fill(""),
    activeSample: null,
    batchFile: null,
    batchCsvDownload: "",
  };

  const els = {
    tabs: document.querySelectorAll(".tab"),
    sampleStrip: document.getElementById("sample-strip"),
    sampleButtons: document.getElementById("sample-buttons"),
    btnClear: document.getElementById("btn-clear"),

    panelPaste: document.getElementById("panel-paste"),
    csvInput: document.getElementById("csv-input"),
    tokenCounter: document.getElementById("token-counter"),
    pasteError: document.getElementById("paste-error"),
    btnPredictPaste: document.getElementById("btn-predict-paste"),
    btnSyncToForm: document.getElementById("btn-sync-to-form"),

    panelForm: document.getElementById("panel-form"),
    groupTabs: document.querySelectorAll(".group-tab"),
    groupFields: document.getElementById("group-fields"),
    featureForm: document.getElementById("feature-form"),
    formError: document.getElementById("form-error"),
    btnFillMedians: document.getElementById("btn-fill-medians"),
    btnCopyCsv: document.getElementById("btn-copy-csv"),
    btnPredictForm: document.getElementById("btn-predict-form"),

    panelBatch: document.getElementById("panel-batch"),
    dropzone: document.getElementById("dropzone"),
    dropzoneTitle: document.getElementById("dropzone-title"),
    batchFileInput: document.getElementById("batch-file"),
    batchError: document.getElementById("batch-error"),
    btnRunBatch: document.getElementById("btn-run-batch"),
    btnDownloadBatch: document.getElementById("btn-download-batch"),
    batchResults: document.getElementById("batch-results"),
    batchSummary: document.getElementById("batch-summary"),
    batchThead: document.getElementById("batch-thead"),
    batchTbody: document.getElementById("batch-tbody"),
    batchTruncatedNote: document.getElementById("batch-truncated-note"),

    sampleOriginBadge: document.getElementById("sample-origin-badge"),
    resultEmpty: document.getElementById("result-empty"),
    resultContent: document.getElementById("result-content"),
    verdictBox: document.getElementById("verdict-box"),
    verdictEyebrow: document.getElementById("verdict-eyebrow"),
    verdictTitle: document.getElementById("verdict-title"),
    verdictChip: document.getElementById("verdict-chip"),
    verdictSub: document.getElementById("verdict-sub"),
    probBenignPct: document.getElementById("prob-benign-pct"),
    probBenignBar: document.getElementById("prob-benign-bar"),
    probMalignantPct: document.getElementById("prob-malignant-pct"),
    probMalignantBar: document.getElementById("prob-malignant-bar"),
    signalsList: document.getElementById("signals-list"),

    archSubtitle: document.getElementById("arch-subtitle"),
    kpiGrid: document.getElementById("kpi-grid"),
    confusionMatrix: document.getElementById("confusion-matrix"),
    lossChart: document.getElementById("loss-chart"),
    archDetails: document.getElementById("arch-details"),

    toast: document.getElementById("toast"),
  };

  let toastTimer = null;
  function showToast(msg) {
    els.toast.textContent = msg;
    els.toast.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => els.toast.classList.add("hidden"), 2400);
  }

  function showError(el, msg) {
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  function parseTokens(raw) {
    const cleaned = raw.trim().replace(/^[\(\[\{]+|[\)\]\}]+$/g, "").trim();
    if (!cleaned) return [];
    return cleaned.split(/[\s,;]+/).filter(Boolean);
  }

  function updateTokenCounter() {
    const tokens = parseTokens(els.csvInput.value);
    const n = tokens.length;
    els.tokenCounter.textContent = `${n} / 30 values`;
    els.tokenCounter.classList.remove("valid", "invalid");
    if (n === 30) {
      const allNums = tokens.every((t) => Number.isFinite(Number(t)));
      els.tokenCounter.classList.add(allNums ? "valid" : "invalid");
    } else if (n > 0) {
      els.tokenCounter.classList.add("invalid");
    }
  }

  function formatNumber(val, maxDec = 4) {
    const num = Number(val);
    if (!Number.isFinite(num)) return String(val);
    if (Math.abs(num) >= 100) return num.toFixed(1);
    if (Math.abs(num) >= 10) return num.toFixed(2);
    return Number(num.toFixed(maxDec)).toString();
  }

  function pct(p) {
    const val = p * 100;
    if (val > 0 && val < 0.1) return `${val.toFixed(2)}%`;
    if (val > 99.9 && val < 100) return `${val.toFixed(2)}%`;
    return `${val.toFixed(1)}%`;
  }

  function escapeHtml(str) {
    return String(str).replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    })[ch]);
  }

  function switchTab(tabName) {
    state.activeTab = tabName;
    els.tabs.forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    els.panelPaste.classList.toggle("hidden", tabName !== "paste");
    els.panelForm.classList.toggle("hidden", tabName !== "form");
    els.panelBatch.classList.toggle("hidden", tabName !== "batch");
    els.sampleStrip.classList.toggle("hidden", tabName === "batch");
  }

  function renderGroupFields() {
    if (!state.meta) return;
    const groupMeta = state.meta.features.filter((f) => f.group === state.activeGroup);
    els.groupFields.innerHTML = "";
    groupMeta.forEach((fm) => {
      const wrap = document.createElement("div");
      wrap.className = "feature-field";
      const currentVal = state.formValues[fm.index];
      wrap.innerHTML = `
        <label for="feat-${fm.index}">
          <span>${escapeHtml(fm.label)}</span>
          <span class="feature-range">${formatNumber(fm.min, 3)}–${formatNumber(fm.max, 3)}</span>
        </label>
        <input
          type="number"
          step="any"
          id="feat-${fm.index}"
          data-index="${fm.index}"
          value="${currentVal !== "" ? escapeHtml(currentVal) : ""}"
          placeholder="e.g. ${formatNumber(fm.median, 4)}"
        />
        <span class="feature-desc">${escapeHtml(fm.description)}</span>
      `;
      const input = wrap.querySelector("input");
      input.addEventListener("input", (e) => {
        state.formValues[fm.index] = e.target.value;
        state.activeSample = null;
        highlightSampleChip(null);
      });
      els.groupFields.appendChild(wrap);
    });
  }

  function highlightSampleChip(key) {
    els.sampleButtons.querySelectorAll(".sample-chip").forEach((b) => {
      b.classList.toggle("active", b.dataset.key === key);
    });
  }

  function loadSample(sample, autoPredict = true) {
    state.activeSample = sample;
    state.formValues = sample.features.map((v) => String(v));
    els.csvInput.value = sample.csv_row;
    updateTokenCounter();
    renderGroupFields();
    highlightSampleChip(sample.key);
    showError(els.pasteError, "");
    showError(els.formError, "");
    if (autoPredict) {
      runPrediction({ features: sample.features }, sample);
    }
  }

  function clearInputs() {
    state.activeSample = null;
    state.formValues = new Array(30).fill("");
    els.csvInput.value = "";
    updateTokenCounter();
    renderGroupFields();
    highlightSampleChip(null);
    showError(els.pasteError, "");
    showError(els.formError, "");
    els.sampleOriginBadge.classList.add("hidden");
    els.resultContent.classList.add("hidden");
    els.resultEmpty.classList.remove("hidden");
  }

  function setLoading(btn, loading, idleText) {
    const label = btn.querySelector(".btn-label");
    btn.disabled = loading;
    if (label) label.textContent = loading ? "Predicting…" : idleText;
  }

  async function runPrediction(payload, sampleInfo = null) {
    const activeBtn = state.activeTab === "form" ? els.btnPredictForm : els.btnPredictPaste;
    const errorEl = state.activeTab === "form" ? els.formError : els.pasteError;
    showError(errorEl, "");
    setLoading(activeBtn, true, "Run Prediction");

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        showError(errorEl, data.error || "Prediction failed.");
        return;
      }
      renderResult(data, sampleInfo);
    } catch (err) {
      showError(errorEl, `Could not reach the local server: ${err.message}`);
    } finally {
      setLoading(activeBtn, false, "Run Prediction");
    }
  }

  function renderResult(data, sampleInfo) {
    els.resultEmpty.classList.add("hidden");
    els.resultContent.classList.remove("hidden");

    const isBenign = data.prediction_label === 1;
    els.verdictBox.className = `verdict-box ${isBenign ? "benign" : "malignant"}`;
    els.verdictEyebrow.textContent = `PREDICTED CLASS · LABEL ${data.prediction_label}`;
    els.verdictTitle.textContent = data.diagnosis;

    els.verdictChip.className = `verdict-chip ${data.risk_code}`;
    els.verdictChip.textContent = data.risk_tier;

    let subText = `Model confidence: ${pct(data.confidence)}`;
    if (sampleInfo) {
      const matched = sampleInfo.true_label === data.prediction_label;
      subText += ` · Actual test label: ${sampleInfo.true_label_name} (${matched ? "match" : "mismatch"})`;
      els.sampleOriginBadge.textContent = `ID #${sampleInfo.patient_id}`;
      els.sampleOriginBadge.classList.remove("hidden");
    } else {
      els.sampleOriginBadge.textContent = "Custom input";
      els.sampleOriginBadge.classList.remove("hidden");
    }
    els.verdictSub.textContent = subText;

    const pBen = data.probabilities.benign;
    const pMal = data.probabilities.malignant;
    els.probBenignPct.textContent = pct(pBen);
    els.probMalignantPct.textContent = pct(pMal);
    // Force transition cleanly
    requestAnimationFrame(() => {
      els.probBenignBar.style.width = `${(pBen * 100).toFixed(1)}%`;
      els.probMalignantBar.style.width = `${(pMal * 100).toFixed(1)}%`;
    });

    // Top feature signals
    els.signalsList.innerHTML = "";
    (data.top_features || []).forEach((s) => {
      const item = document.createElement("div");
      item.className = "signal-item";
      const dirLabel = s.direction === "malignant" ? "toward Malignant" : "toward Benign";
      item.title = `${s.label}: ${s.value} (Benign avg ${s.mean_benign}, Malignant avg ${s.mean_malignant})`;
      item.innerHTML = `
        <div class="signal-row-top">
          <span class="signal-name">${escapeHtml(s.label)}</span>
          <span class="signal-vals">${formatNumber(s.value, 4)} &middot; ${dirLabel}</span>
        </div>
        <div class="signal-track">
          <div class="signal-bar ${s.direction}" style="width: ${s.strength_pct}%"></div>
        </div>
      `;
      els.signalsList.appendChild(item);
    });
  }

  function renderInsights(meta) {
    const m = meta.metrics;
    const d = meta.dataset;
    const a = meta.architecture;

    els.archSubtitle.textContent = `${d.name} (${d.total_rows} samples · ${d.class_counts.benign} benign, ${d.class_counts.malignant} malignant)`;

    const kpis = [
      { label: "Test Accuracy", value: pct(m.test_accuracy), note: `Colab Keras: ${pct(a.colab_keras_test_accuracy)}` },
      { label: "ROC-AUC", value: m.roc_auc.toFixed(4), note: "Held-out test split" },
      { label: "Malignant Recall", value: pct(m.recall_malignant), note: `Precision: ${pct(m.precision_malignant)}` },
      { label: "Test Log Loss", value: m.test_loss.toFixed(4), note: m.brier_score !== undefined ? `Brier: ${m.brier_score.toFixed(4)}` : `Macro F1: ${m.f1_macro.toFixed(3)}` },
      { label: "Train / Test", value: `${d.train_rows} / ${d.test_rows}`, note: `${d.num_features} scaled features` },
    ];
    els.kpiGrid.innerHTML = kpis
      .map(
        (k) => `
        <div class="kpi-card">
          <div class="kpi-label">${escapeHtml(k.label)}</div>
          <div class="kpi-value">${escapeHtml(k.value)}</div>
          <div class="kpi-note">${escapeHtml(k.note)}</div>
        </div>`
      )
      .join("");

    // Confusion Matrix [[TN_or_TP_M, FN_M], [FP_M, T_B]]
    // rows = True [Malignant, Benign], cols = Pred [Malignant, Benign]
    const [[mm, mb], [bm, bb]] = m.confusion_matrix;
    els.confusionMatrix.innerHTML = `
      <div class="cm-grid">
        <div></div>
        <div class="cm-axis-top">Pred Malignant</div>
        <div class="cm-axis-top">Pred Benign</div>

        <div class="cm-axis-side">True<br>Malignant</div>
        <div class="cm-cell good">
          <div class="cm-num">${mm}</div>
          <div class="cm-tag">Caught Malignant</div>
        </div>
        <div class="cm-cell err">
          <div class="cm-num">${mb}</div>
          <div class="cm-tag">Missed Malignant</div>
        </div>

        <div class="cm-axis-side">True<br>Benign</div>
        <div class="cm-cell err">
          <div class="cm-num">${bm}</div>
          <div class="cm-tag">False Alarm</div>
        </div>
        <div class="cm-cell good">
          <div class="cm-num">${bb}</div>
          <div class="cm-tag">Correct Benign</div>
        </div>
      </div>
    `;

    renderLossChart(meta.loss_curve || []);

    els.archDetails.innerHTML = `
      <div class="arch-item"><strong>Layers:</strong> ${escapeHtml(a.layers)}</div>
      <div class="arch-item"><strong>Optimizer:</strong> ${escapeHtml(a.optimizer)} (${a.epochs_run} epochs)</div>
      <div class="arch-item"><strong>Scaler:</strong> ${escapeHtml(a.scaler)}</div>
      <div class="arch-item"><strong>Split:</strong> ${escapeHtml(a.split)}</div>
      <div class="arch-item"><strong>Runtime:</strong> ${escapeHtml(a.runtime)}</div>
    `;
  }

  function renderLossChart(curve) {
    if (!curve.length) {
      els.lossChart.textContent = "No loss curve available.";
      return;
    }
    const W = 460;
    const H = 210;
    const pad = { top: 14, right: 16, bottom: 30, left: 42 };
    const innerW = W - pad.left - pad.right;
    const innerH = H - pad.top - pad.bottom;

    const maxEpoch = curve[curve.length - 1].epoch;
    const maxLoss = Math.max(...curve.map((p) => p.loss), 0.1);
    const yMax = Math.ceil(maxLoss * 10) / 10;

    const x = (ep) => pad.left + ((ep - 1) / Math.max(maxEpoch - 1, 1)) * innerW;
    const y = (loss) => pad.top + innerH - (loss / yMax) * innerH;

    const pathD = curve
      .map((p, i) => `${i === 0 ? "M" : "L"}${x(p.epoch).toFixed(1)},${y(p.loss).toFixed(1)}`)
      .join(" ");
    const areaD = `${pathD} L${x(maxEpoch).toFixed(1)},${(pad.top + innerH).toFixed(1)} L${pad.left},${(pad.top + innerH).toFixed(1)} Z`;

    const yTicks = [0, yMax * 0.5, yMax];
    const gridSvg = yTicks
      .map((v) => {
        const yy = y(v).toFixed(1);
        return `
          <line x1="${pad.left}" y1="${yy}" x2="${W - pad.right}" y2="${yy}" stroke="#e2e8f0" stroke-dasharray="3 3"/>
          <text x="${pad.left - 8}" y="${(Number(yy) + 4).toFixed(1)}" text-anchor="end" fill="#64748b" font-size="10">${v.toFixed(2)}</text>
        `;
      })
      .join("");

    els.lossChart.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Training loss curve over ${maxEpoch} epochs">
        <defs>
          <linearGradient id="lossGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#0d9488" stop-opacity="0.22"/>
            <stop offset="100%" stop-color="#0d9488" stop-opacity="0.01"/>
          </linearGradient>
        </defs>
        ${gridSvg}
        <path d="${areaD}" fill="url(#lossGrad)"/>
        <path d="${pathD}" fill="none" stroke="#0f766e" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>
        <text x="${pad.left}" y="${H - 8}" fill="#64748b" font-size="10">Epoch 1</text>
        <text x="${(pad.left + innerW / 2).toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="#64748b" font-size="10">Epoch</text>
        <text x="${W - pad.right}" y="${H - 8}" text-anchor="end" fill="#64748b" font-size="10">${maxEpoch}</text>
      </svg>
    `;
  }

  function setBatchFile(file) {
    state.batchFile = file;
    showError(els.batchError, "");
    if (!file) {
      els.dropzoneTitle.textContent = "Drop a CSV file here, or click to browse";
      els.btnRunBatch.disabled = true;
      return;
    }
    els.dropzoneTitle.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
    els.btnRunBatch.disabled = false;
  }

  async function runBatchScoring() {
    if (!state.batchFile) return;
    showError(els.batchError, "");
    els.btnRunBatch.disabled = true;
    els.btnRunBatch.textContent = "Scoring…";

    const formData = new FormData();
    formData.append("file", state.batchFile);

    try {
      const res = await fetch("/api/predict-batch", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        showError(els.batchError, data.error || "Batch prediction failed.");
        return;
      }
      renderBatchResults(data);
    } catch (err) {
      showError(els.batchError, `Could not score file: ${err.message}`);
    } finally {
      els.btnRunBatch.disabled = false;
      els.btnRunBatch.textContent = "Score CSV File";
    }
  }

  function renderBatchResults(data) {
    state.batchCsvDownload = data.csv_download;
    els.btnDownloadBatch.classList.remove("hidden");
    els.batchResults.classList.remove("hidden");

    const stats = [
      { label: "Total Rows", val: data.total },
      { label: "Malignant", val: data.malignant },
      { label: "Benign", val: data.benign },
    ];
    if (data.has_actual && data.accuracy !== null) {
      stats.push({ label: "Accuracy", val: pct(data.accuracy) });
    }
    els.batchSummary.innerHTML = stats
      .map(
        (s) => `
        <div class="batch-stat">
          <div class="stat-label">${escapeHtml(s.label)}</div>
          <div class="stat-val">${escapeHtml(s.val)}</div>
        </div>`
      )
      .join("");

    els.batchThead.innerHTML = `
      <tr>
        <th>Row</th>
        <th>ID</th>
        <th>Predicted</th>
        <th>P(Malignant)</th>
        <th>P(Benign)</th>
        ${data.has_actual ? "<th>Actual</th><th>Match</th>" : ""}
      </tr>
    `;

    els.batchTbody.innerHTML = data.preview
      .map((r) => {
        const cls = r.prediction === "Benign" ? "tag-benign" : "tag-malignant";
        return `
          <tr>
            <td>${r.row}</td>
            <td>${escapeHtml(r.id)}</td>
            <td><span class="tag ${cls}">${r.prediction}</span></td>
            <td>${pct(r.prob_malignant)}</td>
            <td>${pct(r.prob_benign)}</td>
            ${
              data.has_actual
                ? `<td>${escapeHtml(r.actual)}</td><td>${r.match ? "✓" : "✗"}</td>`
                : ""
            }
          </tr>`;
      })
      .join("");

    if (data.preview_truncated) {
      els.batchTruncatedNote.textContent = `Showing first 100 of ${data.total} rows. Download the CSV for all predictions.`;
      els.batchTruncatedNote.classList.remove("hidden");
    } else {
      els.batchTruncatedNote.classList.add("hidden");
    }
  }

  function bindEvents() {
    els.tabs.forEach((btn) =>
      btn.addEventListener("click", () => switchTab(btn.dataset.tab))
    );

    els.groupTabs.forEach((btn) =>
      btn.addEventListener("click", () => {
        state.activeGroup = btn.dataset.group;
        els.groupTabs.forEach((t) =>
          t.classList.toggle("active", t.dataset.group === state.activeGroup)
        );
        renderGroupFields();
      })
    );

    els.btnClear.addEventListener("click", clearInputs);

    els.csvInput.addEventListener("input", () => {
      state.activeSample = null;
      highlightSampleChip(null);
      updateTokenCounter();
      showError(els.pasteError, "");
    });

    els.btnPredictPaste.addEventListener("click", () => {
      runPrediction({ csv_row: els.csvInput.value }, null);
    });

    els.btnSyncToForm.addEventListener("click", () => {
      const tokens = parseTokens(els.csvInput.value);
      if (tokens.length !== 30 || !tokens.every((t) => Number.isFinite(Number(t)))) {
        showError(els.pasteError, "Enter 30 valid numbers first to open them in the guided form.");
        return;
      }
      state.formValues = tokens.slice();
      renderGroupFields();
      switchTab("form");
      showToast("Loaded 30 values into the guided form");
    });

    els.btnFillMedians.addEventListener("click", () => {
      if (!state.meta) return;
      state.formValues = state.meta.features.map((f) => String(f.median));
      state.activeSample = null;
      highlightSampleChip(null);
      renderGroupFields();
      showError(els.formError, "");
      showToast("Filled dataset median values");
    });

    els.btnCopyCsv.addEventListener("click", async () => {
      const row = state.formValues.map((v) => v.trim()).join(",");
      try {
        await navigator.clipboard.writeText(row);
        showToast("Copied 30 values to clipboard");
      } catch {
        els.csvInput.value = row;
        updateTokenCounter();
        switchTab("paste");
        showToast("Copied values to Paste tab");
      }
    });

    els.featureForm.addEventListener("submit", (e) => {
      e.preventDefault();
      const missing = [];
      const nums = [];
      for (let i = 0; i < 30; i++) {
        const raw = String(state.formValues[i] ?? "").trim();
        if (raw === "" || !Number.isFinite(Number(raw))) {
          missing.push(state.meta.features[i].label);
        } else {
          nums.push(Number(raw));
        }
      }
      if (missing.length > 0) {
        const preview = missing.slice(0, 3).join(", ");
        const suffix = missing.length > 3 ? ` (+${missing.length - 3} more)` : "";
        showError(els.formError, `Please enter valid numbers for: ${preview}${suffix}.`);
        return;
      }
      els.csvInput.value = nums.join(",");
      updateTokenCounter();
      runPrediction({ features: nums }, null);
    });

    // Batch upload events
    els.batchFileInput.addEventListener("change", (e) => {
      setBatchFile(e.target.files[0] || null);
    });
    ["dragenter", "dragover"].forEach((evt) =>
      els.dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        els.dropzone.classList.add("dragover");
      })
    );
    ["dragleave", "drop"].forEach((evt) =>
      els.dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        els.dropzone.classList.remove("dragover");
      })
    );
    els.dropzone.addEventListener("drop", (e) => {
      const file = e.dataTransfer.files[0];
      if (file) setBatchFile(file);
    });
    els.btnRunBatch.addEventListener("click", runBatchScoring);
    els.btnDownloadBatch.addEventListener("click", () => {
      if (!state.batchCsvDownload) return;
      const blob = new Blob([state.batchCsvDownload], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "breast_cancer_predictions.csv";
      a.click();
      URL.revokeObjectURL(url);
    });
  }

  async function init() {
    bindEvents();
    try {
      const res = await fetch("/api/meta");
      const meta = await res.json();
      state.meta = meta;

      // Render sample buttons
      els.sampleButtons.innerHTML = "";
      meta.samples.forEach((sample) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `sample-chip ${sample.key}`;
        btn.dataset.key = sample.key;
        btn.textContent = sample.title;
        btn.title = sample.subtitle;
        btn.addEventListener("click", () => loadSample(sample, true));
        els.sampleButtons.appendChild(btn);
      });

      renderGroupFields();
      renderInsights(meta);

      // Load the first sample immediately so the user sees a live result on open
      if (meta.samples.length > 0) {
        loadSample(meta.samples[0], true);
      }
    } catch (err) {
      showError(els.pasteError, `Failed to load model metadata: ${err.message}`);
    }
  }

  init();
})();
