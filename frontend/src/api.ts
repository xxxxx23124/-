import type { ConfigSchema, MetricRecord, RunEvent, RunRecord, TrainConfig } from "./types";

export class ApiError extends Error {
  status: number;
  detail: unknown;

  constructor(status: number, detail: unknown) {
    super(typeof detail === "string" ? detail : `HTTP ${status}`);
    this.status = status;
    this.detail = detail;
  }
}

async function api<T>(path: string, options: RequestInit = {}): Promise<T> {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!response.ok) {
    let detail: unknown = `${response.status} ${response.statusText}`;
    try {
      const payload = await response.json();
      detail = payload.detail ?? detail;
    } catch {
      // Keep the HTTP text when a response is not JSON.
    }
    throw new ApiError(response.status, detail);
  }
  return response.json() as Promise<T>;
}

export const client = {
  schema: () => api<ConfigSchema>("/api/configs/schema"),
  defaultConfig: () => api<TrainConfig>("/api/configs/default"),
  validateConfig: (config: TrainConfig) =>
    api<{ config: TrainConfig }>("/api/configs/validate", {
      method: "POST",
      body: JSON.stringify({ config }),
    }),
  savedConfigs: () => api<Array<{ name: string; path: string }>>("/api/configs/saved"),
  loadSavedConfig: (name: string) => api<TrainConfig>(`/api/configs/saved/${encodeURIComponent(name)}`),
  saveConfig: (name: string, config: TrainConfig) =>
    api<{ name: string; path: string }>("/api/configs/saved", {
      method: "POST",
      body: JSON.stringify({ name, config }),
    }),
  runs: () => api<RunRecord[]>("/api/runs"),
  run: (runId: string) => api<RunRecord>(`/api/runs/${encodeURIComponent(runId)}`),
  startRun: (config: TrainConfig) =>
    api<RunRecord>("/api/runs", {
      method: "POST",
      body: JSON.stringify({ config }),
    }),
  stopRun: (runId: string) =>
    api<RunRecord>(`/api/runs/${encodeURIComponent(runId)}/stop`, {
      method: "POST",
    }),
  sampleRun: (runId: string) =>
    api<RunRecord>(`/api/runs/${encodeURIComponent(runId)}/sample`, {
      method: "POST",
    }),
  checkpointRun: (runId: string) =>
    api<RunRecord>(`/api/runs/${encodeURIComponent(runId)}/checkpoint`, {
      method: "POST",
    }),
  resumeRun: (runId: string) =>
    api<RunRecord>(`/api/runs/${encodeURIComponent(runId)}/resume`, {
      method: "POST",
    }),
  events: (runId: string, limit = 200) =>
    api<RunEvent[]>(`/api/runs/${encodeURIComponent(runId)}/events?limit=${limit}`),
  metrics: (runId: string, limit = 5000) =>
    api<MetricRecord[]>(`/api/runs/${encodeURIComponent(runId)}/metrics?limit=${limit}`),
};
