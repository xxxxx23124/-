import type { Artifact, ConfigSchema, ConfigValue, MetricRecord, RunEvent, RunRecord, RunStatus, SampleRequest, SchemaField, TrainConfig } from "./types";

export class ApiError extends Error {
  status: number;
  detail: unknown;

  constructor(status: number, detail: unknown) {
    super(typeof detail === "string" ? detail : `HTTP ${status}`);
    this.status = status;
    this.detail = detail;
  }
}

export class ApiContractError extends Error {
  constructor(message: string) {
    super(message);
  }
}

const CONFIG_GROUPS = ["paths", "data", "optimizer", "edm", "model", "conditioning", "runtime", "outputs"] as const;
const FIELD_TYPES = ["string", "number", "integer", "boolean", "list"] as const;
const RUN_STATUSES = ["running", "stopping", "stopped", "finished", "failed", "interrupted", "orphaned"] as const;
const ARTIFACT_KINDS = ["samples", "checkpoints"] as const;

function fail(message: string): never {
  throw new ApiContractError(message);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function record(value: unknown, label: string): Record<string, unknown> {
  if (!isRecord(value)) fail(`${label} must be an object.`);
  return value;
}

function stringValue(value: unknown, label: string): string {
  if (typeof value !== "string") fail(`${label} must be a string.`);
  return value;
}

function numberValue(value: unknown, label: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) fail(`${label} must be a finite number.`);
  return value;
}

function nullableNumber(value: unknown, label: string): number | null {
  return value === null ? null : numberValue(value, label);
}

function nullableString(value: unknown, label: string): string | null {
  return value === null ? null : stringValue(value, label);
}

function decodeConfigValue(value: unknown, label = "config value"): ConfigValue {
  if (value === null || typeof value === "string" || typeof value === "number" || typeof value === "boolean") return value;
  if (Array.isArray(value)) return value.map((item, index) => decodeConfigValue(item, `${label}[${index}]`));
  if (isRecord(value)) {
    const out: Record<string, ConfigValue> = {};
    for (const [key, item] of Object.entries(value)) out[key] = decodeConfigValue(item, `${label}.${key}`);
    return out;
  }
  fail(`${label} has unsupported JSON value.`);
}

function decodeConfigRecord(value: unknown, label: string): Record<string, ConfigValue> {
  const input = record(value, label);
  const out: Record<string, ConfigValue> = {};
  for (const [key, item] of Object.entries(input)) out[key] = decodeConfigValue(item, `${label}.${key}`);
  return out;
}

function decodeTrainConfig(value: unknown): TrainConfig {
  const input = record(value, "TrainConfig");
  const out = {} as TrainConfig;
  for (const group of CONFIG_GROUPS) out[group] = decodeConfigRecord(input[group], `TrainConfig.${group}`);
  return out;
}

function decodeFieldType(value: unknown): SchemaField["type"] {
  if (typeof value === "string" && FIELD_TYPES.includes(value as SchemaField["type"])) return value as SchemaField["type"];
  fail(`Schema field type ${String(value)} is not supported.`);
}

function decodeConfigGroupKey(value: unknown): keyof TrainConfig {
  if (typeof value === "string" && CONFIG_GROUPS.includes(value as keyof TrainConfig)) return value as keyof TrainConfig;
  fail(`Config group ${String(value)} is not supported.`);
}

function decodeSchemaField(value: unknown): SchemaField {
  const input = record(value, "SchemaField");
  return {
    key: stringValue(input.key, "SchemaField.key"),
    label: stringValue(input.label, "SchemaField.label"),
    type: decodeFieldType(input.type),
    nullable: input.nullable === undefined ? undefined : Boolean(input.nullable),
    help: input.help === undefined ? undefined : stringValue(input.help, "SchemaField.help"),
    default: input.default === undefined ? undefined : decodeConfigValue(input.default, "SchemaField.default"),
  };
}

function decodeConfigSchema(value: unknown): ConfigSchema {
  const input = record(value, "ConfigSchema");
  if (!Array.isArray(input.groups)) fail("ConfigSchema.groups must be an array.");
  return {
    groups: input.groups.map((group, index) => {
      const groupRecord = record(group, `ConfigSchema.groups[${index}]`);
      if (!Array.isArray(groupRecord.fields)) fail(`ConfigSchema.groups[${index}].fields must be an array.`);
      return {
        key: decodeConfigGroupKey(groupRecord.key),
        title: stringValue(groupRecord.title, `ConfigSchema.groups[${index}].title`),
        fields: groupRecord.fields.map(decodeSchemaField),
      };
    }),
  };
}

function decodeSavedConfig(value: unknown): { name: string; path: string } {
  const input = record(value, "SavedConfig");
  return {
    name: stringValue(input.name, "SavedConfig.name"),
    path: stringValue(input.path, "SavedConfig.path"),
  };
}

function decodeRunStatus(value: unknown): RunStatus {
  if (typeof value === "string" && RUN_STATUSES.includes(value as RunStatus)) return value as RunStatus;
  fail(`Run status ${String(value)} is not supported.`);
}

function decodeArtifactKind(value: unknown): Artifact["kind"] {
  if (typeof value === "string" && ARTIFACT_KINDS.includes(value as Artifact["kind"])) return value as Artifact["kind"];
  fail(`Artifact kind ${String(value)} is not supported.`);
}

function decodeArtifact(value: unknown): Artifact {
  const input = record(value, "Artifact");
  return {
    name: stringValue(input.name, "Artifact.name"),
    path: stringValue(input.path, "Artifact.path"),
    size: numberValue(input.size, "Artifact.size"),
    modified_at: numberValue(input.modified_at, "Artifact.modified_at"),
    kind: decodeArtifactKind(input.kind),
  };
}

function decodeMetricRecord(value: unknown): MetricRecord {
  return decodeConfigRecord(value, "MetricRecord");
}

function decodeRunEvent(value: unknown): RunEvent {
  const input = record(value, "RunEvent");
  return {
    time: numberValue(input.time, "RunEvent.time"),
    type: stringValue(input.type, "RunEvent.type"),
    step: input.step === undefined || input.step === null ? undefined : numberValue(input.step, "RunEvent.step"),
    payload: decodeConfigRecord(input.payload, "RunEvent.payload"),
  };
}

function decodeRunRecord(value: unknown): RunRecord {
  const input = record(value, "RunRecord");
  const artifacts = record(input.artifacts, "RunRecord.artifacts");
  return {
    run_id: stringValue(input.run_id, "RunRecord.run_id"),
    status: decodeRunStatus(input.status),
    pid: nullableNumber(input.pid, "RunRecord.pid"),
    exit_code: nullableNumber(input.exit_code, "RunRecord.exit_code"),
    error: nullableString(input.error, "RunRecord.error"),
    created_at: numberValue(input.created_at, "RunRecord.created_at"),
    updated_at: numberValue(input.updated_at, "RunRecord.updated_at"),
    output_dir: stringValue(input.output_dir, "RunRecord.output_dir"),
    config_path: stringValue(input.config_path, "RunRecord.config_path"),
    log_path: stringValue(input.log_path, "RunRecord.log_path"),
    event_path: stringValue(input.event_path, "RunRecord.event_path"),
    config: decodeTrainConfig(input.config),
    latest_metrics: input.latest_metrics === null ? null : decodeMetricRecord(input.latest_metrics),
    latest_sample: nullableString(input.latest_sample, "RunRecord.latest_sample"),
    log_tail: stringValue(input.log_tail, "RunRecord.log_tail"),
    artifacts: {
      samples: decodeArray(artifacts.samples, decodeArtifact, "RunRecord.artifacts.samples"),
      checkpoints: decodeArray(artifacts.checkpoints, decodeArtifact, "RunRecord.artifacts.checkpoints"),
    },
  };
}

function decodeArray<T>(value: unknown, decodeItem: (item: unknown) => T, label: string): T[] {
  if (!Array.isArray(value)) fail(`${label} must be an array.`);
  return value.map(decodeItem);
}

function decodeValidationResponse(value: unknown): { config: TrainConfig } {
  const input = record(value, "ConfigValidationResponse");
  return { config: decodeTrainConfig(input.config) };
}

async function api<T>(path: string, decode: (value: unknown) => T, options: RequestInit = {}): Promise<T> {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!response.ok) {
    let detail: unknown = `${response.status} ${response.statusText}`;
    try {
      const payload = await response.json();
      detail = isRecord(payload) && "detail" in payload ? payload.detail : detail;
    } catch {
      // Keep the HTTP text when a response is not JSON.
    }
    throw new ApiError(response.status, detail);
  }
  let payload: unknown;
  try {
    payload = await response.json();
  } catch (error) {
    throw new ApiContractError(`Response from ${path} was not JSON: ${String(error)}`);
  }
  return decode(payload);
}

export const client = {
  schema: () => api("/api/configs/schema", decodeConfigSchema),
  defaultConfig: () => api("/api/configs/default", decodeTrainConfig),
  validateConfig: (config: TrainConfig) =>
    api("/api/configs/validate", decodeValidationResponse, {
      method: "POST",
      body: JSON.stringify({ config }),
    }),
  savedConfigs: () => api("/api/configs/saved", (value) => decodeArray(value, decodeSavedConfig, "SavedConfig[]")),
  loadSavedConfig: (name: string) => api(`/api/configs/saved/${encodeURIComponent(name)}`, decodeTrainConfig),
  saveConfig: (name: string, config: TrainConfig) =>
    api("/api/configs/saved", decodeSavedConfig, {
      method: "POST",
      body: JSON.stringify({ name, config }),
    }),
  runs: () => api("/api/runs", (value) => decodeArray(value, decodeRunRecord, "RunRecord[]")),
  run: (runId: string) => api(`/api/runs/${encodeURIComponent(runId)}`, decodeRunRecord),
  startRun: (config: TrainConfig) =>
    api("/api/runs", decodeRunRecord, {
      method: "POST",
      body: JSON.stringify({ config }),
    }),
  stopRun: (runId: string) =>
    api(`/api/runs/${encodeURIComponent(runId)}/stop`, decodeRunRecord, {
      method: "POST",
    }),
  sampleRun: (runId: string, request: SampleRequest) =>
    api(`/api/runs/${encodeURIComponent(runId)}/sample`, decodeRunRecord, {
      method: "POST",
      body: JSON.stringify(request),
    }),
  checkpointRun: (runId: string) =>
    api(`/api/runs/${encodeURIComponent(runId)}/checkpoint`, decodeRunRecord, {
      method: "POST",
    }),
  resumeRun: (runId: string) =>
    api(`/api/runs/${encodeURIComponent(runId)}/resume`, decodeRunRecord, {
      method: "POST",
    }),
  events: (runId: string, limit = 200) =>
    api(`/api/runs/${encodeURIComponent(runId)}/events?limit=${limit}`, (value) => decodeArray(value, decodeRunEvent, "RunEvent[]")),
  metrics: (runId: string, limit = 5000) =>
    api(`/api/runs/${encodeURIComponent(runId)}/metrics?limit=${limit}`, (value) => decodeArray(value, decodeMetricRecord, "MetricRecord[]")),
};
