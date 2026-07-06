import { useMemo, useState } from "react";
import type { MetricRecord } from "../types";

type Point = {
  step: number;
  value: number;
  smooth: number;
};

function lossValue(record: MetricRecord): number {
  return Number(record.mean_loss ?? record.mean_denoising_loss ?? record.loss ?? 0);
}

function pathFor(points: Point[], width: number, height: number, minX: number, spanX: number, minY: number, spanY: number, key: "value" | "smooth") {
  return points
    .map((point, index) => {
      const x = 46 + ((point.step - minX) / spanX) * (width - 70);
      const y = height - 30 - ((point[key] - minY) / spanY) * (height - 54);
      return `${index === 0 ? "M" : "L"} ${x.toFixed(2)} ${y.toFixed(2)}`;
    })
    .join(" ");
}

export function MetricChart({ metrics }: { metrics: MetricRecord[] }) {
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);
  const points = useMemo<Point[]>(() => {
    let smooth = 0;
    return metrics
      .map((record, index) => {
        const step = Number(record.step ?? 0);
        const value = lossValue(record);
        if (!Number.isFinite(step) || !Number.isFinite(value) || step <= 0 || value <= 0) return null;
        smooth = index === 0 ? value : smooth * 0.82 + value * 0.18;
        return { step, value, smooth };
      })
      .filter((point): point is Point => point !== null);
  }, [metrics]);

  if (points.length < 2) return <div className="chart-empty">等待指标</div>;

  const width = 680;
  const height = 240;
  const minX = Math.min(...points.map((point) => point.step));
  const maxX = Math.max(...points.map((point) => point.step));
  const rawMinY = Math.min(...points.map((point) => Math.min(point.value, point.smooth)));
  const rawMaxY = Math.max(...points.map((point) => Math.max(point.value, point.smooth)));
  const padY = Math.max((rawMaxY - rawMinY) * 0.08, rawMaxY * 0.02, 1.0e-5);
  const minY = Math.max(0, rawMinY - padY);
  const maxY = rawMaxY + padY;
  const spanX = Math.max(1, maxX - minX);
  const spanY = Math.max(1.0e-9, maxY - minY);
  const rawPath = pathFor(points, width, height, minX, spanX, minY, spanY, "value");
  const smoothPath = pathFor(points, width, height, minX, spanX, minY, spanY, "smooth");
  const latest = points.at(-1)!;
  const best = points.reduce((current, point) => (point.smooth < current.smooth ? point : current), points[0]);
  const firstWindow = points.slice(0, Math.min(8, points.length)).reduce((sum, point) => sum + point.smooth, 0) / Math.min(8, points.length);
  const trend = latest.smooth - firstWindow;
  const hover = hoverIndex === null ? null : points[hoverIndex];

  function yFor(value: number) {
    return height - 30 - ((value - minY) / spanY) * (height - 54);
  }

  function xFor(step: number) {
    return 46 + ((step - minX) / spanX) * (width - 70);
  }

  return (
    <div className="metric-card">
      <div className="metric-stats">
        <span>loss {latest.smooth.toFixed(4)}</span>
        <span>min {best.smooth.toFixed(4)}</span>
        <span>{trend <= 0 ? "下降" : "上升"} {Math.abs(trend).toFixed(4)}</span>
      </div>
      <svg
        className="metric-chart"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label="loss curve"
        onPointerLeave={() => setHoverIndex(null)}
        onPointerMove={(event) => {
          const rect = event.currentTarget.getBoundingClientRect();
          const ratio = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
          const targetStep = minX + ratio * spanX;
          let nearest = 0;
          let nearestDistance = Number.POSITIVE_INFINITY;
          points.forEach((point, index) => {
            const distance = Math.abs(point.step - targetStep);
            if (distance < nearestDistance) {
              nearest = index;
              nearestDistance = distance;
            }
          });
          setHoverIndex(nearest);
        }}
      >
        <path className="chart-grid" d={`M 46 24 H ${width - 24} M 46 ${height / 2} H ${width - 24} M 46 ${height - 30} H ${width - 24}`} />
        <path className="chart-axis" d={`M 46 24 V ${height - 30} H ${width - 24}`} />
        <text x="8" y="29">{maxY.toFixed(4)}</text>
        <text x="8" y={height - 32}>{minY.toFixed(4)}</text>
        <text x="46" y={height - 8}>step {minX}</text>
        <text x={width - 112} y={height - 8}>step {maxX}</text>
        <path className="chart-line raw" d={rawPath} />
        <path className="chart-line smooth" d={smoothPath} />
        {hover && (
          <g className="chart-hover">
            <line x1={xFor(hover.step)} x2={xFor(hover.step)} y1="24" y2={height - 30} />
            <circle cx={xFor(hover.step)} cy={yFor(hover.smooth)} r="4" />
            <rect x={Math.min(width - 162, xFor(hover.step) + 10)} y={Math.max(10, yFor(hover.smooth) - 34)} width="148" height="44" rx="6" />
            <text x={Math.min(width - 150, xFor(hover.step) + 18)} y={Math.max(28, yFor(hover.smooth) - 14)}>step {hover.step}</text>
            <text x={Math.min(width - 150, xFor(hover.step) + 18)} y={Math.max(46, yFor(hover.smooth) + 4)}>loss {hover.smooth.toFixed(4)}</text>
          </g>
        )}
      </svg>
    </div>
  );
}
