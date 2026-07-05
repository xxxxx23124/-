import { useCallback, useEffect, useMemo, useState } from "react";
import { client } from "../api";
import type { ConfigSchema, RunEvent, RunRecord, TrainConfig } from "../types";
import { errorMessage, validationMap } from "../utils/errors";

type BusyState = {
  loading: boolean;
  saving: boolean;
  starting: boolean;
  stopping: boolean;
};

export function useExperimentPanel() {
  const [schema, setSchema] = useState<ConfigSchema | null>(null);
  const [config, setConfig] = useState<TrainConfig | null>(null);
  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [saved, setSaved] = useState<Array<{ name: string; path: string }>>([]);
  const [configName, setConfigName] = useState("train_config");
  const [message, setMessage] = useState("");
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState<BusyState>({ loading: true, saving: false, starting: false, stopping: false });

  const selectedRun = useMemo(() => runs.find((run) => run.run_id === selectedRunId) ?? runs[0] ?? null, [runs, selectedRunId]);

  const refreshRuns = useCallback(
    async (runId = selectedRunId) => {
      const nextRuns = await client.runs();
      setRuns(nextRuns);
      const nextSelected = runId ?? nextRuns[0]?.run_id ?? null;
      setSelectedRunId(nextSelected);
      setEvents(nextSelected ? await client.events(nextSelected) : []);
    },
    [selectedRunId],
  );

  const boot = useCallback(async () => {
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
      setEvents(runId ? await client.events(runId) : []);
    } catch (error) {
      setMessage(errorMessage(error));
    } finally {
      setBusy((state) => ({ ...state, loading: false }));
    }
  }, []);

  useEffect(() => {
    void boot();
  }, [boot]);

  useEffect(() => {
    if (!selectedRun || !["running", "stopping"].includes(selectedRun.status)) return;
    const timer = window.setInterval(() => {
      refreshRuns(selectedRun.run_id).catch((error) => setMessage(errorMessage(error)));
    }, 2500);
    return () => window.clearInterval(timer);
  }, [refreshRuns, selectedRun?.run_id, selectedRun?.status]);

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

  async function selectRun(runId: string) {
    try {
      await refreshRuns(runId);
    } catch (error) {
      setMessage(errorMessage(error));
    }
  }

  return {
    schema,
    config,
    setConfig,
    runs,
    selectedRun,
    events,
    saved,
    configName,
    setConfigName,
    message,
    fieldErrors,
    busy,
    refreshRuns,
    selectRun,
    saveCurrentConfig,
    loadSaved,
    reloadDefault,
    validateCurrentConfig,
    startRun,
    stopRun,
  };
}
