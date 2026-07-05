import { FileText, Gauge, ImageIcon, Square } from "lucide-react";
import type { RunEvent, RunRecord } from "../types";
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

export function RunDetail({
  run,
  events,
  onStop,
  stopping,
  mode = "summary",
}: {
  run: RunRecord | null;
  events: RunEvent[];
  onStop: () => void;
  stopping: boolean;
  mode?: "summary" | "artifacts";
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

      <div className={mode === "artifacts" ? "run-sections detail-grid" : "run-sections monitor-sections"}>
        {mode === "summary" && (
          <section className="metric-section">
            <h3>
              <Gauge size={16} /> 指标
            </h3>
            <MetricChart events={events} />
          </section>
        )}

        <section className="sample-section">
          <h3>
            <ImageIcon size={16} /> Sample
          </h3>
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
            <FileText size={16} /> 日志
          </h3>
          <pre className="log-tail">{run.log_tail || "暂无日志"}</pre>
        </section>
      </div>
    </section>
  );
}
