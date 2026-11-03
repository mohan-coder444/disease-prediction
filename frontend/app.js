/* All-in-One Disease Prediction — console behaviour */

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const state = {
  file: null,
  organ: "auto",
  busy: false,
  taxonomy: null,
  history: [],
};

const els = {
  dropzone: $("#dropzone"),
  fileInput: $("#fileInput"),
  preview: $("#preview"),
  dropPrompt: $("#dropPrompt"),
  fileMeta: $("#fileMeta"),
  analyze: $("#analyze"),
  sweep: $("#sweep"),
  hint: $("#hint"),
  emptyResult: $("#emptyResult"),
  result: $("#result"),
  organName: $("#organName"),
  modality: $("#modality"),
  verdict: $("#verdict"),
  verdictNote: $("#verdictNote"),
  confidenceValue: $("#confidenceValue"),
  confidenceBar: $("#confidenceBar"),
  routing: $("#routing"),
  probTable: $("#probTable"),
  latency: $("#latency"),
  history: $("#history"),
  clearHistory: $("#clearHistory"),
  modelDots: $("#modelDots"),
  modelCount: $("#modelCount"),
  toast: $("#toast"),
};

const ORGAN_LABEL = { auto: "Auto", brain: "Brain", bone: "Bone", chest: "Chest", kidney: "Kidney" };

function toast(message) {
  els.toast.textContent = message;
  els.toast.classList.add("is-visible");
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => els.toast.classList.remove("is-visible"), 4200);
}

async function api(path, options) {
  const response = await fetch(path, options);
  const isJson = (response.headers.get("content-type") || "").includes("application/json");
  const body = isJson ? await response.json() : null;
  if (!response.ok) {
    const detail = body && body.detail ? body.detail : `Request failed (${response.status})`;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return body;
}

/* ---------------- readiness ---------------- */

async function loadModels() {
  try {
    const status = await api("/api/models");
    els.modelDots.innerHTML = "";
    for (const [name, meta] of Object.entries(status.models)) {
      const dot = document.createElement("span");
      dot.className = `dot-model ${meta.trained ? "is-ready" : "is-missing"}`;
      dot.title = `${name}: ${meta.trained ? "ready" : "not trained"}`;
      els.modelDots.appendChild(dot);
    }
    const ready = Object.values(status.models).filter((m) => m.trained).length;
    els.modelCount.textContent = `${ready}/${Object.keys(status.models).length} ready`;
    if (!status.ready) {
      els.hint.textContent = "Some models are missing. Train them with scripts/train_all.sh.";
    }
  } catch (error) {
    els.modelCount.textContent = "API offline";
    toast("Cannot reach the API. Is the server running?");
  }
}

async function loadTaxonomy() {
  try {
    state.taxonomy = await api("/api/taxonomy");
  } catch {
    state.taxonomy = null;
  }
}

function organLabel(organ) {
  const meta = state.taxonomy && state.taxonomy.organs.find((o) => o.key === organ);
  return meta ? meta.label : ORGAN_LABEL[organ] || organ;
}

function organModality(organ) {
  const meta = state.taxonomy && state.taxonomy.organs.find((o) => o.key === organ);
  return meta ? meta.modality : "";
}

/* ---------------- file selection ---------------- */

function setFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    toast("That file is not an image. Use PNG, JPEG, WEBP, BMP or TIFF.");
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    toast("Image is larger than 10 MB.");
    return;
  }
  state.file = file;
  const url = URL.createObjectURL(file);
  els.preview.src = url;
  els.preview.hidden = false;
  els.dropPrompt.hidden = true;
  els.fileMeta.textContent = `${file.name} · ${(file.size / 1024).toFixed(0)} KB`;
  els.analyze.disabled = false;
  els.emptyResult.hidden = false;
  els.result.hidden = true;
  els.latency.textContent = "ready";
}

els.dropzone.addEventListener("click", () => els.fileInput.click());
els.dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    els.fileInput.click();
  }
});
els.fileInput.addEventListener("change", () => setFile(els.fileInput.files[0]));

for (const type of ["dragenter", "dragover"]) {
  els.dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    els.dropzone.classList.add("is-dragover");
  });
}
for (const type of ["dragleave", "drop"]) {
  els.dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    els.dropzone.classList.remove("is-dragover");
  });
}
els.dropzone.addEventListener("drop", (event) => {
  setFile(event.dataTransfer.files[0]);
});

/* ---------------- organ picker ---------------- */

$("#organPicker").addEventListener("click", (event) => {
  const button = event.target.closest(".seg");
  if (!button) return;
  state.organ = button.dataset.organ;
  $$(".seg").forEach((seg) => seg.classList.toggle("is-active", seg === button));
  els.hint.textContent =
    state.organ === "auto"
      ? "Auto routes the image to an organ, then hands it to that organ's specialist model."
      : `Forced route: ${ORGAN_LABEL[state.organ]}. The router is skipped.`;
});

/* ---------------- analysis ---------------- */

els.analyze.addEventListener("click", analyze);

async function analyze() {
  if (!state.file || state.busy) return;
  state.busy = true;
  els.analyze.disabled = true;
  els.sweep.hidden = false;
  els.latency.textContent = "analyzing…";

  try {
    const form = new FormData();
    form.append("file", state.file);
    form.append("organ", state.organ);
    const result = await api("/api/predict", { method: "POST", body: form });
    renderResult(result);
    els.latency.textContent = `${result.timings_ms.total.toFixed(0)} ms`;
    await loadHistory();
  } catch (error) {
    els.latency.textContent = "error";
    toast(error.message);
  } finally {
    state.busy = false;
    els.sweep.hidden = true;
    els.analyze.disabled = !state.file;
  }
}

function pct(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function renderResult(result) {
  els.emptyResult.hidden = true;
  els.result.hidden = false;

  const organ = result.organ;
  const routeConfidence =
    result.routing && result.routing.confidence != null ? ` · routed ${pct(result.routing.confidence)}` : " · manual route";
  els.organName.textContent = organLabel(organ);
  els.modality.textContent = `${result.modality || organModality(organ) || "image"}${routeConfidence}`;

  els.verdict.textContent = result.prediction_label || result.prediction;
  els.verdict.className = `verdict ${result.healthy ? "is-clear" : "is-flag"}`;
  els.verdictNote.textContent = result.healthy
    ? `No finding consistent with ${result.prediction_label.toLowerCase()} was detected. This is not a clinical clearance.`
    : `The specialist classified this scan as ${result.prediction_label.toLowerCase()}. Treat as a screening signal only.`;

  const confidence = Number(result.confidence) || 0;
  els.confidenceValue.textContent = pct(confidence);
  els.confidenceBar.style.width = `${Math.max(2, confidence * 100)}%`;
  els.confidenceBar.style.background = result.healthy
    ? "linear-gradient(90deg, #4f7f7a, #52b3a6)"
    : "linear-gradient(90deg, #7d5a3a, #e2a44a)";

  renderRouting(result.routing);
  renderProbabilities(result.probabilities || [], confidence);
}

function renderRouting(routing) {
  els.routing.innerHTML = "";
  if (!routing || !routing.probabilities) {
    const note = document.createElement("div");
    note.className = "routing-seg";
    note.innerHTML = `<span>router skipped</span>`;
    els.routing.appendChild(note);
    return;
  }
  for (const item of routing.probabilities) {
    const seg = document.createElement("div");
    seg.className = `routing-seg ${item.organ === routing.organ ? "is-top" : ""}`;
    const fill = document.createElement("i");
    fill.style.width = `${Math.max(1, item.probability * 100)}%`;
    const label = document.createElement("span");
    label.textContent = `${item.organ} ${(item.probability * 100).toFixed(0)}%`;
    seg.append(fill, label);
    els.routing.appendChild(seg);
  }
}

function renderProbabilities(probabilities, topConfidence) {
  els.probTable.innerHTML = "";
  probabilities.forEach((item, index) => {
    const row = document.createElement("div");
    row.className = `prob-row ${index === 0 ? "is-top" : ""}`;
    row.innerHTML = `
      <span class="prob-label"><b>${escapeHtml(item.label || item.class)}</b>
        <span class="prob-bar"><i style="width:${Math.max(1, item.probability * 100)}%"></i></span>
      </span>
      <span class="prob-value">${pct(item.probability)}</span>`;
    els.probTable.appendChild(row);
  });
}

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (ch) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

/* ---------------- history ---------------- */

async function loadHistory() {
  try {
    const data = await api("/api/history?limit=20");
    state.history = data.items;
    if (!data.items.length) {
      els.history.innerHTML = '<p class="muted">No analyses yet.</p>';
      return;
    }
    els.history.innerHTML = "";
    for (const item of data.items) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "history-card";
      card.innerHTML = `
        <img src="${item.image_url}" alt="" loading="lazy" />
        <span class="history-meta">
          <strong>${escapeHtml(item.prediction_label)}</strong>
          <span>${escapeHtml(organLabel(item.organ))} · ${pct(item.confidence)} · ${timeAgo(item.created_at)}</span>
        </span>`;
      card.addEventListener("click", () => recall(item));
      els.history.appendChild(card);
    }
  } catch (error) {
    els.history.innerHTML = '<p class="muted">History unavailable.</p>';
  }
}

function recall(item) {
  els.preview.src = item.image_url;
  els.preview.hidden = false;
  els.dropPrompt.hidden = true;
  renderResult(item);
  els.latency.textContent = "recalled";
}

function timeAgo(iso) {
  if (!iso) return "just now";
  // The API returns naive UTC timestamps (SQLite drops the offset), so add "Z"
  // when no timezone is present or the browser reads them as local time.
  const hasZone = /[zZ]$|[+-]\d{2}:?\d{2}$/.test(iso);
  const seconds = Math.floor((Date.now() - new Date(hasZone ? iso : `${iso}Z`).getTime()) / 1000);
  if (seconds < 60) return "just now";
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)}h ago`;
  return `${Math.floor(seconds / 86400)}d ago`;
}

els.clearHistory.addEventListener("click", async () => {
  if (!state.history.length) return;
  if (!confirm("Delete all saved analyses?")) return;
  try {
    await api("/api/history", { method: "DELETE" });
    await loadHistory();
    toast("History cleared.");
  } catch (error) {
    toast(error.message);
  }
});

/* ---------------- boot ---------------- */

(async function boot() {
  await loadTaxonomy();
  await loadModels();
  await loadHistory();
  // Deep link: /#latest opens the most recent saved analysis.
  if (location.hash === "#latest" && state.history.length) {
    recall(state.history[0]);
  }
})();
