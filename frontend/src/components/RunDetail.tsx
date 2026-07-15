import { useState } from "react";
import { Camera, FileText, Gauge, ImageIcon, RotateCcw, Save, Square } from "lucide-react";
import type { MetricRecord, RunEvent, RunRecord, SampleRequest } from "../types";
import { formatBytes, formatTime } from "../utils/format";
import { MetricChart } from "./MetricChart";
import { StatusPill } from "./StatusPill";
import { ToolbarButton } from "./ToolbarButton";

function RunArtifacts({ run }: { run: RunRecord }) {
  const artifacts = [...run.artifacts.samples.slice(0, 5), ...run.artifacts.checkpoints.slice(0, 5)];
  if (artifacts.length === 0) return <div className="empty compact">暂无产物</div>;
  return (
    <div className="artifact-list">
      {artifacts.map((artifact) => (
        <a
          key={`${artifact.kind}-${artifact.name}`}
          href={`/api/runs/${encodeURIComponent(run.run_id)}/artifacts/${artifact.kind}/${encodeURIComponent(artifact.name)}`}
        >
          <span>{artifact.name}</span>
          <small>{formatBytes(artifact.size)}</small>
        </a>
      ))}
    </div>
  );
}

function eventText(event: RunEvent): string {
  const step = event.step ?? event.payload.step;
  const prefix = typeof step === "number" ? `step ${step}: ` : "";
  if (event.type === "metrics") {
    const loss = Number(event.payload.mean_loss ?? event.payload.mean_denoising_loss ?? event.payload.loss);
    return `${prefix}loss ${Number.isFinite(loss) ? loss.toFixed(4) : "-"}`;
  }
  if (event.type === "control") {
    return `${prefix}已请求 ${event.payload.command === "checkpoint" ? "保存 checkpoint" : "采样"}`;
  }
  if (event.type === "sample") {
    return `${prefix}采样完成`;
  }
  if (event.type === "checkpoint") {
    return `${prefix}${event.payload.final ? "最终 checkpoint" : "checkpoint 已保存"}`;
  }
  if (event.type === "resume") {
    return `${prefix}恢复训练`;
  }
  if (event.type === "finished") {
    return `${prefix}训练完成`;
  }
  if (event.type === "interrupted") {
    return `${prefix}已中断并保存恢复点`;
  }
  if (event.type === "error" || event.type === "control_error") {
    return `${prefix}${String(event.payload.message ?? "发生错误")}`;
  }
  if (event.type === "setup") {
    const params = event.payload.model_parameters;
    if (params && typeof params === "object" && !Array.isArray(params)) {
      const total = Number(params.total);
      return `${prefix}模型 ${Number.isFinite(total) ? `${(total / 1_000_000).toFixed(1)}M` : "已准备"}`;
    }
    return `${prefix}训练环境已准备`;
  }
  return `${prefix}${event.type}`;
}

function ActivityTimeline({ events, logTail }: { events: RunEvent[]; logTail: string }) {
  const visible = events
    .filter((event) => ["metrics", "control", "sample", "checkpoint", "resume", "finished", "interrupted", "error", "control_error", "setup"].includes(event.type))
    .slice(-28)
    .reverse();

  return (
    <div className="activity-panel">
      <div className="activity-list">
        {visible.map((event, index) => (
          <div className={`activity-item activity-${event.type}`} key={`${event.time}-${event.type}-${index}`}>
            <span>{eventText(event)}</span>
            <time>{formatTime(event.time)}</time>
          </div>
        ))}
        {visible.length === 0 && <div className="empty compact">暂无活动</div>}
      </div>
      {logTail && <pre className="log-tail">{logTail}</pre>}
    </div>
  );
}

export function RunDetail({
  run,
  events,
  metrics,
  onStop,
  onSample,
  onCheckpoint,
  onResume,
  busy,
  mode = "summary",
}: {
  run: RunRecord | null;
  events: RunEvent[];
  metrics: MetricRecord[];
  onStop: () => void;
  onSample: (request: SampleRequest) => void;
  onCheckpoint: () => void;
  onResume: () => void;
  busy: {
    stopping: boolean;
    sampling: boolean;
    checkpointing: boolean;
    resuming: boolean;
  };
  mode?: "summary" | "artifacts";
}) {
  const [prompts, setPrompts] = useState<[string, string, string, string]>(["", "", "", ""]);
  const [prompt, setPrompt] = useState("");
  const [sampleMode, setSampleMode] = useState<"full_image" | "mosaic_2x2">("full_image");
  const [guidanceScale, setGuidanceScale] = useState(3);

  if (!run) {
    return (
      <section className="panel run-detail">
        <div className="empty">选择或启动一个 run</div>
      </section>
    );
  }

  const sample = run.artifacts.samples[0];
  const latestSampleSrc = sample ? `/api/runs/${encodeURIComponent(run.run_id)}/artifacts/samples/${encodeURIComponent(sample.name)}?t=${run.updated_at}` : null;
  const isRunning = run.status === "running";
  const isActive = run.status === "running" || run.status === "stopping";
  const canResume = ["stopped", "failed", "interrupted", "finished"].includes(run.status) && run.artifacts.checkpoints.length > 0;
  const canUseSampler = isRunning || (!isActive && run.artifacts.checkpoints.length > 0);
  const hasValidPrompt = sampleMode === "full_image"
    ? prompt.trim().length > 0
    : prompts.every((value) => value.trim().length > 0);
  const canSample = canUseSampler && hasValidPrompt && Number.isFinite(guidanceScale) && guidanceScale >= 0;

  function updatePrompt(index: number, value: string) {
    setPrompts((current) => current.map((prompt, promptIndex) => (promptIndex === index ? value : prompt)) as [string, string, string, string]);
  }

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
        <div className="run-actions">
          <ToolbarButton
            title={sampleMode === "full_image" ? "按单条标签生成完整图" : "按四格短语采样"}
            onClick={() => onSample(sampleMode === "full_image"
              ? { mode: "full_image", prompt, guidance_scale: guidanceScale }
              : { mode: "mosaic_2x2", prompts, guidance_scale: guidanceScale })}
            disabled={!canSample}
            busy={busy.sampling}
          >
            <Camera size={17} />
          </ToolbarButton>
          <ToolbarButton title="保存 checkpoint" onClick={onCheckpoint} disabled={!isRunning} busy={busy.checkpointing}>
            <Save size={17} />
          </ToolbarButton>
          <ToolbarButton title="恢复训练" onClick={onResume} disabled={!canResume} busy={busy.resuming}>
            <RotateCcw size={17} />
          </ToolbarButton>
          <ToolbarButton title="停止训练" onClick={onStop} disabled={!isRunning} busy={busy.stopping}>
            <Square size={17} />
          </ToolbarButton>
        </div>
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

      <div className={mode === "artifacts" ? "run-sections detail-grid" : "run-sections monitor-sections"}>
        {mode === "summary" && (
          <section className="metric-section">
            <h3>
              <Gauge size={16} /> 指标
            </h3>
            <MetricChart metrics={metrics} />
          </section>
        )}

        <section className="sample-section">
          <h3>
            <ImageIcon size={16} /> Sample
          </h3>
          <div className="sample-mode-toggle" role="group" aria-label="采样任务">
            <button type="button" className={sampleMode === "full_image" ? "active" : ""} onClick={() => setSampleMode("full_image")}>完整单图</button>
            <button type="button" className={sampleMode === "mosaic_2x2" ? "active" : ""} onClick={() => setSampleMode("mosaic_2x2")}>四格拼图</button>
          </div>
          {sampleMode === "full_image" ? (
            <label className="field sample-full-prompt">
              <span>整图标签</span>
              <textarea
                value={prompt}
                placeholder="style: asymmetric sprig; category: compound; palette: blue green"
                onChange={(event) => setPrompt(event.currentTarget.value)}
                disabled={!canUseSampler}
              />
            </label>
          ) : (
            <div className="sample-prompt-grid">
              {["左上", "右上", "左下", "右下"].map((label, index) => (
                <label key={label}>
                  <span>{label}</span>
                  <textarea
                    value={prompts[index]}
                    placeholder="style: asymmetric sprig; category: compound; palette: blue green"
                    onChange={(event) => updatePrompt(index, event.currentTarget.value)}
                    disabled={!canUseSampler}
                  />
                </label>
              ))}
            </div>
          )}
          <label className="guidance-field">
            <span>CFG Guidance</span>
            <input
              type="number"
              min="0"
              max="20"
              step="0.1"
              value={guidanceScale}
              onChange={(event) => setGuidanceScale(event.currentTarget.valueAsNumber)}
              disabled={!canUseSampler}
            />
          </label>
          <div className="sample-frame">{latestSampleSrc ? <img alt="Latest sample" src={latestSampleSrc} /> : <span>暂无 sample</span>}</div>
        </section>

        <section className="artifact-section">
          <h3>
            <FileText size={16} /> 产物
          </h3>
          <RunArtifacts run={run} />
        </section>

        <section className="log-section">
          <h3>
            <FileText size={16} /> 活动
          </h3>
          <ActivityTimeline events={events} logTail={run.log_tail} />
        </section>
      </div>
    </section>
  );
}
