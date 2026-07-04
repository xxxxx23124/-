import { useEffect, useMemo, useState } from "react";
import {
  CheckCircle2,
  FileText,
  Gauge,
  ImageIcon,
  LoaderCircle,
  Play,
  RefreshCw,
  Save,
  Square,
} from "lucide-react";
import { ApiError, client } from "./api";
import type { ConfigSchema, ConfigValue, RunEvent, RunRecord, SchemaField, TrainConfig } from "./types";

const STATUS_LABEL: Record<string, string> = {
  running: "运行中",
  stopping: "停止中",
  stopped: "已停止",
  finished: "已完成",
  failed: "失败",
  interrupted: "已中断",
  unknown: "未知",
};

function cloneConfig(config: TrainConfig): TrainConfig {
  return JSON.parse(JSON.stringify(config)) as TrainConfig;
}

function valueToText(value: ConfigValue): string {
  if (value === null || value === undefined) return "";
  if (Array.isArray(value) || typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function parseFieldValue(field: SchemaField, raw: string, checked: boolean): ConfigValue {
  if (field.type === "boolean") return checked;
  const text = raw.trim();
  if (field.nullable && (text === "" || text.toLowerCase() === "null" || text.toLowerCase() === "none")) {
    return null;
  }
  if (field.type === "integer") {
    return text === "" ? "" : Number.parseInt(text, 10);
  }
  if (field.type === "number") {
    return text === "" ? "" : Number(text);
  }
  if (field.type === "list") {
    if (text === "" && field.nullable) return null;
    try {
      return JSON.parse(text) as ConfigValue;
    } catch {
      return raw;
    }
  }
  return raw;
}

function formatTime(seconds: number): string {
  return new Date(seconds * 1000).toLocaleString();
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  return `${(bytes / 1024 / 1024 / 1024).toFixed(1)} GB`;
}

function errorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    if (Array.isArray(error.detail)) {
      return error.detail.map((item) => item.msg ?? JSON.stringify(item)).join("\n");
    }
    return typeof error.detail === "string" ? error.detail : JSON.stringify(error.detail);
  }
  if (error instanceof Error) return error.message;
  return String(error);
}

function validationMap(error: unknown): Record<string, string> {
  if (!(error instanceof ApiError) || !Array.isArray(error.detail)) return {};
  const out: Record<string, string> = {};
  for (const item of error.detail) {
    const loc = Array.isArray(item.loc) ? item.loc.filter((part: unknown) => part !== "body" && part !== "config") : [];
    if (loc.length >= 2) out[`${loc[0]}.${loc[1]}`] = item.msg;
  }
  return out;
}

function StatusPill({ status }: { status: string }) {
  return <span className={`status status-${status}`}>{STATUS_LABEL[status] ?? status}</span>;
}

function ToolbarButton({
  title,
  onClick,
  disabled,
  busy,
  children,
}: {
  title: string;
  onClick: () => void;
  disabled?: boolean;
  busy?: boolean;
  children: React.ReactNode;
}) {
  return (
    <button className="icon-button" type="button" title={title} aria-label={title} onClick={onClick} disabled={disabled || busy}>
      {busy ? <LoaderCircle className="spin" size={17} /> : children}
    </button>
  );
}

function ConfigEditor({
  schema,
  config,
  activeGroup,
  errors,
  onActiveGroup,
  onChange,
}: {
  schema: ConfigSchema;
  config: TrainConfig;
  activeGroup: keyof TrainConfig;
  errors: Record<string, string>;
  onActiveGroup: (group: keyof TrainConfig) => void;
  onChange: (config: TrainConfig) => void;
}) {
  const group = schema.groups.find((item) => item.key === activeGroup) ?? schema.groups[0];

  function updateField(field: SchemaField, raw: string, checked = false) {
    const next = cloneConfig(config);
    next[group.key][field.key] = parseFieldValue(field, raw, checked);
    onChange(next);
  }

  return (
    <section className="panel config-editor">
      <div className="panel-heading">
        <h2>配置</h2>
        <div className="tabs" role="tablist">
          {schema.groups.map((item) => (
            <button
              key={item.key}
              className={item.key === activeGroup ? "tab active" : "tab"}
              type="button"
              onClick={() => onActiveGroup(item.key)}
            >
              {item.title}
            </button>
          ))}
        </div>
      </div>
      <div className="field-grid">
        {group.fields.map((field) => {
          const value = config[group.key][field.key];
          const id = `${group.key}-${field.key}`;
          const fieldError = errors[`${group.key}.${field.key}`];
          return (
            <label className={field.type === "boolean" ? "field boolean-field" : "field"} key={id} htmlFor={id}>
              <span className="field-label">{field.label}</span>
              {field.type === "boolean" ? (
                <input
                  id={id}
                  type="checkbox"
                  checked={Boolean(value)}
                  onChange={(event) => updateField(field, "", event.currentTarget.checked)}
                />
              ) : field.type === "list" ? (
                <textarea id={id} value={valueToText(value)} onChange={(event) => updateField(field, event.currentTarget.value)} />
              ) : (
                <input
                  id={id}
                  type={field.type === "integer" || field.type === "number" ? "number" : "text"}
                  step={field.type === "integer" ? "1" : "any"}
                  value={valueToText(value)}
                  onChange={(event) => updateField(field, event.currentTarget.value)}
                />
              )}
              <span className={fieldError ? "field-help error" : "field-help"}>{fieldError || field.help || "\u00a0"}</span>
            </label>
          );
        })}
      </div>
    </section>
  );
}

function RunList({
  runs,
  selectedRunId,
  onSelect,
}: {
  runs: RunRecord[];
  selectedRunId: string | null;
  onSelect: (runId: string) => void;
}) {
  return (
    <aside className="sidebar">
      <div className="sidebar-title">
        <h2>Runs</h2>
        <span>{runs.length}</span>
      </div>
      <div className="run-list">
        {runs.map((run) => (
          <button
            key={run.run_id}
            className={run.run_id === selectedRunId ? "run-row active" : "run-row"}
            type="button"
            onClick={() => onSelect(run.run_id)}
          >
            <span className="run-id">{run.run_id}</span>
            <StatusPill status={run.status} />
            <span className="run-path">{run.output_dir}</span>
          </button>
        ))}
        {runs.length === 0 && <div className="empty">暂无 run</div>}
      </div>
    </aside>
  );
}

function MetricChart({ events }: { events: RunEvent[] }) {
  const points = events
    .filter((event) => event.type === "metrics")
    .map((event) => ({
      step: Number(event.step ?? event.payload.step ?? 0),
      value: Number(event.payload.mean_loss ?? event.payload.mean_denoising_loss ?? event.payload.loss ?? 0),
    }))
    .filter((point) => Number.isFinite(point.step) && Number.isFinite(point.value));

  if (points.length < 2) {
    return <div className="chart-empty">等待指标</div>;
  }

  const width = 540;
  const height = 170;
  const minX = Math.min(...points.map((point) => point.step));
  const maxX = Math.max(...points.map((point) => point.step));
  const minY = Math.min(...points.map((point) => point.value));
  const maxY = Math.max(...points.map((point) => point.value));
  const spanX = Math.max(1, maxX - minX);
  const spanY = Math.max(1.0e-9, maxY - minY);
  const d = points
    .map((point, index) => {
      const x = 18 + ((point.step - minX) / spanX) * (width - 36);
      const y = height - 18 - ((point.value - minY) / spanY) * (height - 36);
      return `${index === 0 ? "M" : "L"} ${x.toFixed(2)} ${y.toFixed(2)}`;
    })
    .join(" ");

  return (
    <svg className="metric-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="loss curve">
      <path className="chart-grid" d={`M 18 18 H ${width - 18} M 18 ${height / 2} H ${width - 18} M 18 ${height - 18} H ${width - 18}`} />
      <path className="chart-line" d={d} />
      <text x="18" y="14">
        loss {points.at(-1)?.value.toFixed(4)}
      </text>
      <text x={width - 120} y={height - 5}>
        step {points.at(-1)?.step}
      </text>
    </svg>
  );
}

function RunDetail({
  run,
  events,
  onStop,
  stopping,
}: {
  run: RunRecord | null;
  events: RunEvent[];
  onStop: () => void;
  stopping: boolean;
}) {
  if (!run) {
    return (
      <section className="panel run-detail">
        <div className="empty">选择或启动一个 run</div>
      </section>
    );
  }

  const sample = run.artifacts.samples[0];
  const latestSampleSrc = sample ? `/api/runs/${encodeURIComponent(run.run_id)}/artifacts/samples/${encodeURIComponent(sample.name)}?t=${run.updated_at}` : null;

  return (
    <section className="panel run-detail">
      <div className="panel-heading run-heading">
        <div>
          <h2>{run.run_id}</h2>
          <div className="run-meta">
            <StatusPill status={run.status} />
            <span>{formatTime(run.created_at)}</span>
          </div>
        </div>
        <ToolbarButton title="停止训练" onClick={onStop} disabled={run.status !== "running"} busy={stopping}>
          <Square size={17} />
        </ToolbarButton>
      </div>

      <div className="summary-grid">
        <div>
          <span>Output</span>
          <strong>{run.output_dir}</strong>
        </div>
        <div>
          <span>PID</span>
          <strong>{run.pid ?? "-"}</strong>
        </div>
        <div>
          <span>Exit</span>
          <strong>{run.exit_code ?? "-"}</strong>
        </div>
      </div>

      <div className="run-sections">
        <section>
          <h3>
            <Gauge size={16} /> 指标
          </h3>
          <MetricChart events={events} />
        </section>

        <section>
          <h3>
            <ImageIcon size={16} /> Sample
          </h3>
          <div className="sample-frame">{latestSampleSrc ? <img alt="Latest sample" src={latestSampleSrc} /> : <span>暂无 sample</span>}</div>
        </section>

        <section>
          <h3>
            <FileText size={16} /> 产物
          </h3>
          <div className="artifact-list">
            {[...run.artifacts.samples.slice(0, 5), ...run.artifacts.checkpoints.slice(0, 5)].map((artifact) => (
              <a
                key={`${artifact.kind}-${artifact.name}`}
                href={`/api/runs/${encodeURIComponent(run.run_id)}/artifacts/${artifact.kind}/${encodeURIComponent(artifact.name)}`}
              >
                <span>{artifact.name}</span>
                <small>{formatBytes(artifact.size)}</small>
              </a>
            ))}
            {run.artifacts.samples.length + run.artifacts.checkpoints.length === 0 && <div className="empty compact">暂无产物</div>}
          </div>
        </section>

        <section>
          <h3>
            <FileText size={16} /> 日志
          </h3>
          <pre className="log-tail">{run.log_tail || "暂无日志"}</pre>
        </section>
      </div>
    </section>
  );
}

export function App() {
  const [schema, setSchema] = useState<ConfigSchema | null>(null);
  const [config, setConfig] = useState<TrainConfig | null>(null);
  const [activeGroup, setActiveGroup] = useState<keyof TrainConfig>("paths");
  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [saved, setSaved] = useState<Array<{ name: string; path: string }>>([]);
  const [configName, setConfigName] = useState("train_config");
  const [message, setMessage] = useState("");
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState({ loading: true, saving: false, starting: false, stopping: false });

  const selectedRun = useMemo(() => runs.find((run) => run.run_id === selectedRunId) ?? runs[0] ?? null, [runs, selectedRunId]);

  async function refreshRuns(runId = selectedRunId) {
    const nextRuns = await client.runs();
    setRuns(nextRuns);
    const nextSelected = runId ?? nextRuns[0]?.run_id ?? null;
    setSelectedRunId(nextSelected);
    if (nextSelected) {
      setEvents(await client.events(nextSelected));
    } else {
      setEvents([]);
    }
  }

  async function boot() {
    setBusy((state) => ({ ...state, loading: true }));
    try {
      const [nextSchema, nextConfig, nextRuns, nextSaved] = await Promise.all([
        client.schema(),
        client.defaultConfig(),
        client.runs(),
        client.savedConfigs(),
      ]);
      setSchema(nextSchema);
      setConfig(nextConfig);
      setRuns(nextRuns);
      setSaved(nextSaved);
      const runId = nextRuns[0]?.run_id ?? null;
      setSelectedRunId(runId);
      if (runId) setEvents(await client.events(runId));
    } catch (error) {
      setMessage(errorMessage(error));
    } finally {
      setBusy((state) => ({ ...state, loading: false }));
    }
  }

  useEffect(() => {
    void boot();
  }, []);

  useEffect(() => {
    if (!selectedRun || !["running", "stopping"].includes(selectedRun.status)) return;
    const timer = window.setInterval(() => {
      refreshRuns(selectedRun.run_id).catch((error) => setMessage(errorMessage(error)));
    }, 2500);
    return () => window.clearInterval(timer);
  }, [selectedRun?.run_id, selectedRun?.status]);

  async function saveCurrentConfig() {
    if (!config) return;
    setBusy((state) => ({ ...state, saving: true }));
    try {
      const result = await client.saveConfig(configName, config);
      setSaved(await client.savedConfigs());
      setMessage(`已保存 ${result.path}`);
      setFieldErrors({});
    } catch (error) {
      setFieldErrors(validationMap(error));
      setMessage(errorMessage(error));
    } finally {
      setBusy((state) => ({ ...state, saving: false }));
    }
  }

  async function loadSaved(name: string) {
    if (!name) return;
    try {
      setConfig(await client.loadSavedConfig(name));
      setConfigName(name);
      setFieldErrors({});
      setMessage(`已加载 ${name}`);
    } catch (error) {
      setMessage(errorMessage(error));
    }
  }

  async function reloadDefault() {
    try {
      setConfig(await client.defaultConfig());
      setFieldErrors({});
      setMessage("已加载默认配置");
    } catch (error) {
      setMessage(errorMessage(error));
    }
  }

  async function validateCurrentConfig() {
    if (!config) return;
    try {
      const result = await client.validateConfig(config);
      setConfig(result.config);
      setFieldErrors({});
      setMessage("配置有效");
    } catch (error) {
      setFieldErrors(validationMap(error));
      setMessage(errorMessage(error));
    }
  }

  async function startRun() {
    if (!config) return;
    setBusy((state) => ({ ...state, starting: true }));
    try {
      const result = await client.startRun(config);
      setFieldErrors({});
      await refreshRuns(result.run_id);
      setMessage(`已启动 ${result.run_id}`);
    } catch (error) {
      setFieldErrors(validationMap(error));
      setMessage(errorMessage(error));
    } finally {
      setBusy((state) => ({ ...state, starting: false }));
    }
  }

  async function stopRun() {
    if (!selectedRun) return;
    setBusy((state) => ({ ...state, stopping: true }));
    try {
      const result = await client.stopRun(selectedRun.run_id);
      await refreshRuns(result.run_id);
      setMessage("已请求停止");
    } catch (error) {
      setMessage(errorMessage(error));
    } finally {
      setBusy((state) => ({ ...state, stopping: false }));
    }
  }

  if (busy.loading || !schema || !config) {
    return (
      <main className="loading">
        <LoaderCircle className="spin" size={24} />
        <span>加载中</span>
      </main>
    );
  }

  return (
    <main className="app-shell">
      <RunList runs={runs} selectedRunId={selectedRun?.run_id ?? null} onSelect={(runId) => refreshRuns(runId).catch((error) => setMessage(errorMessage(error)))} />

      <section className="workspace">
        <header className="topbar">
          <div>
            <h1>DiffusionToybox</h1>
            <p>本地实验面板</p>
          </div>
          <div className="toolbar">
            <select value="" onChange={(event) => loadSaved(event.currentTarget.value)}>
              <option value="">{saved.length ? "加载配置" : "暂无配置"}</option>
              {saved.map((item) => (
                <option key={item.name} value={item.name}>
                  {item.name}
                </option>
              ))}
            </select>
            <input value={configName} onChange={(event) => setConfigName(event.currentTarget.value)} aria-label="配置名" />
            <ToolbarButton title="默认配置" onClick={reloadDefault}>
              <RefreshCw size={17} />
            </ToolbarButton>
            <ToolbarButton title="校验配置" onClick={validateCurrentConfig}>
              <CheckCircle2 size={17} />
            </ToolbarButton>
            <ToolbarButton title="保存配置" onClick={saveCurrentConfig} busy={busy.saving}>
              <Save size={17} />
            </ToolbarButton>
            <button className="primary-action" type="button" onClick={startRun} disabled={busy.starting}>
              {busy.starting ? <LoaderCircle className="spin" size={18} /> : <Play size={18} />}
              <span>启动</span>
            </button>
          </div>
        </header>

        {message && <div className="message">{message}</div>}

        <div className="main-grid">
          <ConfigEditor
            schema={schema}
            config={config}
            activeGroup={activeGroup}
            errors={fieldErrors}
            onActiveGroup={setActiveGroup}
            onChange={setConfig}
          />
          <RunDetail run={selectedRun} events={events} onStop={stopRun} stopping={busy.stopping} />
        </div>
      </section>
    </main>
  );
}
