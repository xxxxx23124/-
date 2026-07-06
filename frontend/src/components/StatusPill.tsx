const STATUS_LABEL: Record<string, string> = {
  running: "运行中",
  stopping: "停止中",
  stopped: "已停止",
  finished: "已完成",
  failed: "失败",
  interrupted: "已中断",
  orphaned: "孤立",
};

export function StatusPill({ status }: { status: string }) {
  return <span className={`status status-${status}`}>{STATUS_LABEL[status] ?? status}</span>;
}
