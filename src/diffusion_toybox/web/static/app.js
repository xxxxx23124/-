const state = {
  schema: null,
  config: null,
  currentRunId: null,
  pollTimer: null,
};

const CURRENT_RUN_STORAGE_KEY = "diffusionToybox.currentRunId";

const form = document.querySelector("#config-form");
const toast = document.querySelector("#toast");
const savedList = document.querySelector("#saved-config-list");
const runSummary = document.querySelector("#run-summary");
const metricsOutput = document.querySelector("#metrics-output");
const logOutput = document.querySelector("#log-output");
const sampleBox = document.querySelector("#sample-box");
const stopButton = document.querySelector("#stop-run");
const refreshButton = document.querySelector("#refresh-run");

function showToast(message) {
  toast.textContent = message;
  toast.hidden = false;
  window.clearTimeout(showToast.timer);
  showToast.timer = window.setTimeout(() => {
    toast.hidden = true;
  }, 2600);
}

function rememberRunId(runId) {
  if (!runId) {
    return;
  }
  try {
    window.localStorage.setItem(CURRENT_RUN_STORAGE_KEY, runId);
  } catch (_) {
    // The page can still work if the browser blocks localStorage.
  }
}

function loadRememberedRunId() {
  try {
    return window.localStorage.getItem(CURRENT_RUN_STORAGE_KEY);
  } catch (_) {
    return null;
  }
}

function clearRememberedRunId() {
  try {
    window.localStorage.removeItem(CURRENT_RUN_STORAGE_KEY);
  } catch (_) {
    // Ignore storage errors; the server state is still the source of truth.
  }
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const payload = await response.json();
      detail = payload.detail || detail;
    } catch (_) {
      // Keep the HTTP status text when the response is not JSON.
    }
    const error = new Error(detail);
    error.status = response.status;
    throw error;
  }
  return response.json();
}

function fieldId(groupKey, fieldKey) {
  return `${groupKey}__${fieldKey}`;
}

function stringifyValue(value) {
  if (value === null || value === undefined) {
    return "";
  }
  if (Array.isArray(value) || typeof value === "object") {
    return JSON.stringify(value);
  }
  return String(value);
}

function createInput(groupKey, field, value) {
  const id = fieldId(groupKey, field.key);
  if (field.type === "boolean") {
    const wrapper = document.createElement("div");
    wrapper.className = "checkbox-row";
    const input = document.createElement("input");
    input.type = "checkbox";
    input.id = id;
    input.dataset.group = groupKey;
    input.dataset.key = field.key;
    input.dataset.type = field.type;
    input.checked = Boolean(value);
    const label = document.createElement("label");
    label.htmlFor = id;
    label.textContent = field.label || field.key;
    wrapper.append(input, label);
    return wrapper;
  }

  const input = field.type === "list" ? document.createElement("textarea") : document.createElement("input");
  input.id = id;
  input.dataset.group = groupKey;
  input.dataset.key = field.key;
  input.dataset.type = field.type;
  input.dataset.nullable = field.nullable ? "true" : "false";
  input.value = stringifyValue(value);
  if (field.type === "integer" || field.type === "number") {
    input.type = "number";
    input.step = field.type === "integer" ? "1" : "any";
  } else if (field.type !== "list") {
    input.type = "text";
  }
  return input;
}

function renderConfigForm() {
  form.innerHTML = "";
  for (const group of state.schema.groups) {
    const fieldset = document.createElement("fieldset");
    fieldset.className = "config-group";

    const legend = document.createElement("legend");
    legend.textContent = group.title || group.key;
    fieldset.appendChild(legend);

    if (group.description) {
      const description = document.createElement("p");
      description.className = "group-description";
      description.textContent = group.description;
      fieldset.appendChild(description);
    }

    const grid = document.createElement("div");
    grid.className = "field-grid";
    for (const field of group.fields) {
      const value = state.config?.[group.key]?.[field.key];
      const container = document.createElement("div");
      container.className = `field ${field.type === "boolean" ? "checkbox-field" : ""}`;

      if (field.type === "boolean") {
        container.appendChild(createInput(group.key, field, value));
      } else {
        const label = document.createElement("label");
        label.htmlFor = fieldId(group.key, field.key);
        label.textContent = field.label || field.key;
        container.append(label, createInput(group.key, field, value));
      }

      const help = document.createElement("div");
      help.className = "field-help";
      help.textContent = field.help || "";
      container.appendChild(help);
      grid.appendChild(container);
    }

    fieldset.appendChild(grid);
    form.appendChild(fieldset);
  }
}

function parseInput(input) {
  const type = input.dataset.type;
  const nullable = input.dataset.nullable === "true";
  if (type === "boolean") {
    return input.checked;
  }

  const raw = input.value.trim();
  if (nullable && (raw === "" || raw.toLowerCase() === "null" || raw.toLowerCase() === "none")) {
    return null;
  }
  if (type === "integer") {
    return Number.parseInt(raw, 10);
  }
  if (type === "number") {
    return Number(raw);
  }
  if (type === "list") {
    return raw === "" && nullable ? null : JSON.parse(raw);
  }
  return raw;
}

function collectConfig() {
  const next = {};
  for (const group of state.schema.groups) {
    next[group.key] = {};
  }
  for (const input of form.querySelectorAll("input, textarea")) {
    next[input.dataset.group][input.dataset.key] = parseInput(input);
  }
  state.config = next;
  return next;
}

async function loadDefaultConfig() {
  state.config = await api("/api/config/default");
  renderConfigForm();
  showToast("已加载默认配置");
}

async function refreshSavedConfigs() {
  const configs = await api("/api/config/saved");
  savedList.innerHTML = "";
  const empty = document.createElement("option");
  empty.value = "";
  empty.textContent = configs.length ? "选择一个配置" : "暂无保存配置";
  savedList.appendChild(empty);
  for (const item of configs) {
    const option = document.createElement("option");
    option.value = item.name;
    option.textContent = item.name;
    savedList.appendChild(option);
  }
}

async function saveCurrentConfig() {
  const config = collectConfig();
  const name = document.querySelector("#config-name").value || "train_config";
  const result = await api("/api/config/save", {
    method: "POST",
    body: JSON.stringify({ name, config }),
  });
  await refreshSavedConfigs();
  showToast(`已保存到 ${result.path}`);
}

async function loadSavedConfig() {
  const name = savedList.value;
  if (!name) {
    showToast("请先选择一个已保存配置");
    return;
  }
  state.config = await api(`/api/config/saved/${encodeURIComponent(name)}`);
  renderConfigForm();
  showToast(`已加载 ${name}`);
}

function renderRunStatus(run) {
  state.currentRunId = run.run_id;
  rememberRunId(run.run_id);
  runSummary.innerHTML = `
    <strong>${run.status}</strong><br>
    Run ID: ${run.run_id}<br>
    Output: ${run.output_dir}<br>
    Config: ${run.config_path}<br>
    Return code: ${run.return_code ?? "-"}
  `;
  metricsOutput.textContent = run.latest_metrics ? JSON.stringify(run.latest_metrics, null, 2) : "暂无指标。";
  logOutput.textContent = run.log_tail || "暂无日志。";
  stopButton.disabled = run.status !== "running";
  refreshButton.disabled = false;

  if (run.latest_sample) {
    sampleBox.innerHTML = "";
    const img = document.createElement("img");
    img.alt = "Latest sample";
    img.src = `/api/runs/${encodeURIComponent(run.run_id)}/sample/latest?t=${Date.now()}`;
    sampleBox.appendChild(img);
  } else {
    sampleBox.textContent = "暂无 sample。";
  }
}

function clearRunStatus(message = "还没有启动训练。") {
  state.currentRunId = null;
  clearRememberedRunId();
  runSummary.textContent = message;
  metricsOutput.textContent = "暂无指标。";
  logOutput.textContent = "暂无日志。";
  sampleBox.textContent = "暂无 sample。";
  stopButton.disabled = true;
  refreshButton.disabled = true;
}

function stopRunPolling() {
  window.clearInterval(state.pollTimer);
  state.pollTimer = null;
}

function syncRunPolling(run) {
  stopRunPolling();
  if (run.status === "running") {
    state.pollTimer = window.setInterval(() => {
      refreshCurrentRun().catch((error) => showToast(error.message));
    }, 2500);
  }
}

async function refreshCurrentRun() {
  if (!state.currentRunId) {
    return;
  }
  let run;
  try {
    run = await api(`/api/runs/${encodeURIComponent(state.currentRunId)}`);
  } catch (error) {
    if (error.status === 404) {
      stopRunPolling();
      clearRunStatus("没有找到已记录的训练。请重新启动训练或刷新后端。此情况通常发生在 Web 后端重启后。");
      return;
    }
    throw error;
  }
  renderRunStatus(run);
  if (run.status !== "running") {
    stopRunPolling();
  }
}

async function findRunToRestore() {
  const rememberedRunId = loadRememberedRunId();
  if (rememberedRunId) {
    try {
      return await api(`/api/runs/${encodeURIComponent(rememberedRunId)}`);
    } catch (error) {
      if (error.status !== 404) {
        throw error;
      }
      clearRememberedRunId();
    }
  }

  const runs = await api("/api/runs");
  if (!Array.isArray(runs) || runs.length === 0) {
    return null;
  }
  return runs.find((run) => run.status === "running") || runs[0];
}

async function restoreRunStatus() {
  const run = await findRunToRestore();
  if (!run) {
    return;
  }
  renderRunStatus(run);
  syncRunPolling(run);
  if (run.status === "running") {
    showToast("已恢复正在训练的状态");
  }
}

async function startRun() {
  const config = collectConfig();
  const run = await api("/api/runs", {
    method: "POST",
    body: JSON.stringify({ config }),
  });
  renderRunStatus(run);
  showToast("训练已启动");
  syncRunPolling(run);
}

async function stopRun() {
  if (!state.currentRunId) {
    return;
  }
  const run = await api(`/api/runs/${encodeURIComponent(state.currentRunId)}/stop`, { method: "POST" });
  renderRunStatus(run);
  syncRunPolling(run);
  showToast("已请求停止训练");
}

function bindActions() {
  document.querySelector("#reload-default").addEventListener("click", () => loadDefaultConfig().catch((error) => showToast(error.message)));
  document.querySelector("#save-config").addEventListener("click", () => saveCurrentConfig().catch((error) => showToast(error.message)));
  document.querySelector("#load-saved").addEventListener("click", () => loadSavedConfig().catch((error) => showToast(error.message)));
  document.querySelector("#start-run").addEventListener("click", () => startRun().catch((error) => showToast(error.message)));
  stopButton.addEventListener("click", () => stopRun().catch((error) => showToast(error.message)));
  refreshButton.addEventListener("click", () => refreshCurrentRun().catch((error) => showToast(error.message)));
}

async function init() {
  bindActions();
  const [schema, config] = await Promise.all([
    api("/api/config/schema"),
    api("/api/config/default"),
  ]);
  state.schema = schema;
  state.config = config;
  renderConfigForm();
  await refreshSavedConfigs();
  await restoreRunStatus();
}

init().catch((error) => showToast(error.message));