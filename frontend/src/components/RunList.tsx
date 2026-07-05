import type { RunRecord } from "../types";
import { StatusPill } from "./StatusPill";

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
