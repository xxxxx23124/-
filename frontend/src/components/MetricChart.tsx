import type { RunEvent } from "../types";

export function MetricChart({ events }: { events: RunEvent[] }) {
  const points = events
    .filter((event) => event.type === "metrics")
    .map((event) => ({
      step: Number(event.step ?? event.payload.step ?? 0),
      value: Number(event.payload.mean_loss ?? event.payload.mean_denoising_loss ?? event.payload.loss ?? 0),
    }))
    .filter((point) => Number.isFinite(point.step) && Number.isFinite(point.value));

  if (points.length < 2) return <div className="chart-empty">等待指标</div>;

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
