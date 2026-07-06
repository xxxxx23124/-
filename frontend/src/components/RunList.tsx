import type { RunRecord } from "../types";
import { formatTime } from "../utils/format";
import { StatusPill } from "./StatusPill";

function latestStep(run: RunRecord): string {
  const value = Number(run.latest_metrics?.step ?? 0);
  return Number.isFinite(value) && value > 0 ? value.toLocaleString() : "-";
}

function latestLoss(run: RunRecord): string {
  const raw = run.latest_metrics?.mean_loss ?? run.latest_metrics?.mean_denoising_loss ?? run.latest_metrics?.loss;
  const value = Number(raw);
  return Number.isFinite(value) && value > 0 ? value.toFixed(4) : "-";
}

export function RunList({
  runs,
  selectedRunId,
  onSelect,
}: {
  runs: RunRecord[];
  selectedRunId: string | null;
  onSelect: (runId: string) => void;
}) {
  return (
    <section className="run-strip" aria-label="Runs">
      <div className="run-strip-title">
        <h2>Runs</h2>
        <span>{runs.length}</span>
      </div>
      <div className="run-list" role="list">
        {runs.map((run) => (
          <button
            key={run.run_id}
            className={run.run_id === selectedRunId ? "run-row active" : "run-row"}
            type="button"
            onClick={() => onSelect(run.run_id)}
          >
            <span className="run-row-top">
              <span className="run-id">{run.run_id}</span>
              <StatusPill status={run.status} />
            </span>
            <span className="run-row-stats">
              <span>step {latestStep(run)}</span>
              <span>loss {latestLoss(run)}</span>
              <span>{formatTime(run.updated_at)}</span>
            </span>
            <span className="run-path">{run.output_dir}</span>
          </button>
        ))}
        {runs.length === 0 && <div className="empty">暂无 run</div>}
      </div>
    </section>
  );
}
