import { useState } from "react";
import { CheckCircle2, LoaderCircle, Play, RefreshCw, Save } from "lucide-react";
import { RunList } from "./components/RunList";
import { ToolbarButton } from "./components/ToolbarButton";
import { useExperimentPanel } from "./hooks/useExperimentPanel";
import type { TrainConfig } from "./types";
import { ConfigView } from "./views/ConfigView";
import { RunView } from "./views/RunView";

type AppView = "run" | "config" | "artifacts";

const VIEW_LABELS: Record<AppView, string> = {
  run: "运行",
  config: "配置",
  artifacts: "日志和产物",
};

export function App() {
  const panel = useExperimentPanel();
  const [activeView, setActiveView] = useState<AppView>("run");
  const [activeGroup, setActiveGroup] = useState<keyof TrainConfig>("paths");

  if (panel.busy.loading || !panel.schema || !panel.config) {
    return (
      <main className="loading">
        <LoaderCircle className="spin" size={24} />
        <span>加载中</span>
      </main>
    );
  }

  return (
    <main className="app-shell">
      <section className="workspace">
        <header className="topbar">
          <div>
            <h1>DiffusionToybox</h1>
            <p>本地实验面板</p>
          </div>
          <div className="toolbar">
            <select value="" onChange={(event) => panel.loadSaved(event.currentTarget.value)}>
              <option value="">{panel.saved.length ? "加载配置" : "暂无配置"}</option>
              {panel.saved.map((item) => (
                <option key={item.name} value={item.name}>
                  {item.name}
                </option>
              ))}
            </select>
            <input value={panel.configName} onChange={(event) => panel.setConfigName(event.currentTarget.value)} aria-label="配置名" />
            <ToolbarButton title="默认配置" onClick={panel.reloadDefault}>
              <RefreshCw size={17} />
            </ToolbarButton>
            <ToolbarButton title="校验配置" onClick={panel.validateCurrentConfig}>
              <CheckCircle2 size={17} />
            </ToolbarButton>
            <ToolbarButton title="保存配置" onClick={panel.saveCurrentConfig} busy={panel.busy.saving}>
              <Save size={17} />
            </ToolbarButton>
            <button className="primary-action" type="button" onClick={panel.startRun} disabled={panel.busy.starting}>
              {panel.busy.starting ? <LoaderCircle className="spin" size={18} /> : <Play size={18} />}
              <span>启动</span>
            </button>
          </div>
        </header>

        <RunList
          runs={panel.runs}
          selectedRunId={panel.selectedRun?.run_id ?? null}
          onSelect={(runId) => {
            setActiveView("run");
            void panel.selectRun(runId);
          }}
        />

        <nav className="view-tabs" aria-label="工作区视图">
          {(Object.keys(VIEW_LABELS) as AppView[]).map((view) => (
            <button key={view} className={view === activeView ? "view-tab active" : "view-tab"} type="button" onClick={() => setActiveView(view)}>
              {VIEW_LABELS[view]}
            </button>
          ))}
        </nav>

        {panel.message && <div className="message">{panel.message}</div>}

        {activeView === "run" && (
          <div className="monitor-grid">
            <RunView
              run={panel.selectedRun}
              events={panel.events}
              metrics={panel.metrics}
              onStop={panel.stopRun}
              onSample={panel.sampleRun}
              onCheckpoint={panel.checkpointRun}
              onResume={panel.resumeRun}
              busy={panel.busy}
            />
            <aside className="config-sidecar" aria-label="运行配置">
              <ConfigView
                schema={panel.schema}
                config={panel.config}
                activeGroup={activeGroup}
                errors={panel.fieldErrors}
                onActiveGroup={setActiveGroup}
                onChange={panel.setConfig}
              />
            </aside>
          </div>
        )}

        {activeView === "config" && (
          <ConfigView
            schema={panel.schema}
            config={panel.config}
            activeGroup={activeGroup}
            errors={panel.fieldErrors}
            onActiveGroup={setActiveGroup}
            onChange={panel.setConfig}
          />
        )}

        {activeView === "artifacts" && (
          <RunView
            run={panel.selectedRun}
            events={panel.events}
            metrics={panel.metrics}
            onStop={panel.stopRun}
            onSample={panel.sampleRun}
            onCheckpoint={panel.checkpointRun}
            onResume={panel.resumeRun}
            busy={panel.busy}
            mode="artifacts"
          />
        )}
      </section>
    </main>
  );
}
