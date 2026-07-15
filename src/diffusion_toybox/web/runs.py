from __future__ import annotations

import csv
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from src.diffusion_toybox.config import (
    TrainConfig,
    default_train_config,
    save_train_config,
)
from src.diffusion_toybox.config.loader import PROJECT_ROOT
from src.diffusion_toybox.web.contracts import (
    ACTIVE_RUN_STATUSES,
    ArtifactItem,
    ArtifactKind,
    ControlCommandRecord,
    ControlCommandType,
    RunRecordResponse,
    RunStatus,
    coerce_run_status,
)

RUNS_ROOT = PROJECT_ROOT / "runs"
RUN_DB_PATH = RUNS_ROOT / "experiments.sqlite3"


@dataclass
class RunRecord:
    run_id: str
    status: RunStatus
    created_at: float
    updated_at: float
    output_dir: Path
    config_path: Path
    log_path: Path
    event_path: Path
    config: dict[str, Any]
    pid: int | None = None
    exit_code: int | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        self.status = coerce_run_status(self.status)


@dataclass
class OfflineSampleProcess:
    run_id: str
    command_id: str
    process: subprocess.Popen[Any]
    event_path: Path
    log_path: Path
    output_dir: Path


def relative_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def resolve_project_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_tail(path: Path, max_bytes: int = 16_000) -> str:
    if not path.exists():
        return ""
    size = path.stat().st_size
    with path.open("rb") as f:
        if size > max_bytes:
            f.seek(size - max_bytes)
        return f.read().decode("utf-8", errors="replace")


def read_filtered_log_tail(path: Path, max_bytes: int = 16_000, limit: int = 80) -> str:
    text = read_tail(path, max_bytes=max_bytes)
    if not text:
        return ""
    lines: list[str] = []
    for raw_line in text.replace("\r", "\n").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "%|" in line or "it/s" in line or "optimizer steps" in line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            lines.append(line)
            continue
        if isinstance(value, dict) and value.get("type") not in {"error", "control_error"}:
            continue
        lines.append(line)
    return "\n".join(lines[-limit:])


def read_jsonl_tail(path: Path, limit: int = 200) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    events: list[dict[str, Any]] = []
    for line in lines[-limit:]:
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            value = {"time": time.time(), "type": "raw", "payload": {"line": line}}
        if isinstance(value, dict):
            events.append(value)
    return events


def latest_jsonl_record(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    last_line = ""
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                last_line = line
    if not last_line:
        return None
    try:
        return json.loads(last_line)
    except json.JSONDecodeError:
        return {"raw": last_line.strip()}


def latest_sample(output_dir: Path) -> Path | None:
    samples_dir = output_dir / "samples"
    if not samples_dir.exists():
        return None
    samples = sorted(samples_dir.glob("*.png"), key=lambda path: path.stat().st_mtime)
    return samples[-1] if samples else None


def latest_resume_checkpoint(output_dir: Path) -> Path | None:
    checkpoints_dir = output_dir / "checkpoints"
    latest = checkpoints_dir / "latest.pt"
    if latest.exists() and latest.is_file():
        return latest
    candidates: list[Path] = []
    for pattern in ("failed_step_*.pt", "interrupt_step_*.pt", "checkpoint_step_*.pt", "final_step_*.pt"):
        candidates.extend(checkpoints_dir.glob(pattern))
    candidates = [path for path in candidates if path.is_file()]
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def artifact_items(output_dir: Path, kind: ArtifactKind) -> list[ArtifactItem]:
    directory = output_dir / kind.value
    if not directory.exists():
        return []
    if kind == ArtifactKind.SAMPLES:
        paths = sorted(directory.glob("*.png"), key=lambda path: path.stat().st_mtime, reverse=True)
    else:
        paths = sorted(directory.glob("*.pt"), key=lambda path: path.stat().st_mtime, reverse=True)
    return [
        ArtifactItem(
            name=path.name,
            path=relative_path(path),
            size=path.stat().st_size,
            modified_at=path.stat().st_mtime,
            kind=kind,
        )
        for path in paths
    ]


class RunStore:
    def __init__(self, db_path: str | Path = RUN_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    pid INTEGER,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    output_dir TEXT NOT NULL,
                    config_path TEXT NOT NULL,
                    log_path TEXT NOT NULL,
                    event_path TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    exit_code INTEGER,
                    error TEXT
                )
                """
            )
            conn.execute("UPDATE runs SET status=? WHERE status=?", (RunStatus.ORPHANED.value, "unknown"))

    def upsert(self, record: RunRecord) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, status, pid, created_at, updated_at, output_dir,
                    config_path, log_path, event_path, config_json, exit_code, error
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status=excluded.status,
                    pid=excluded.pid,
                    updated_at=excluded.updated_at,
                    output_dir=excluded.output_dir,
                    config_path=excluded.config_path,
                    log_path=excluded.log_path,
                    event_path=excluded.event_path,
                    config_json=excluded.config_json,
                    exit_code=excluded.exit_code,
                    error=excluded.error
                """,
                (
                    record.run_id,
                    record.status.value,
                    record.pid,
                    record.created_at,
                    record.updated_at,
                    str(record.output_dir),
                    str(record.config_path),
                    str(record.log_path),
                    str(record.event_path),
                    json.dumps(record.config, ensure_ascii=True, sort_keys=True),
                    record.exit_code,
                    record.error,
                ),
            )

    def update_status(
        self,
        run_id: str,
        status: str | RunStatus,
        *,
        exit_code: int | None = None,
        error: str | None = None,
    ) -> None:
        run_status = coerce_run_status(status)
        with self.connection() as conn:
            conn.execute(
                "UPDATE runs SET status=?, exit_code=?, error=?, updated_at=? WHERE run_id=?",
                (run_status.value, exit_code, error, time.time(), run_id),
            )

    def get(self, run_id: str) -> RunRecord | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return None if row is None else self._row_to_record(row)

    def list(self) -> list[RunRecord]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
        return [self._row_to_record(row) for row in rows]

    def _row_to_record(self, row: sqlite3.Row) -> RunRecord:
        try:
            config = json.loads(row["config_json"])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Run row {row['run_id']!r} has invalid config_json.") from exc
        if not isinstance(config, dict):
            raise ValueError(f"Run row {row['run_id']!r} config_json must decode to an object.")
        return RunRecord(
            run_id=row["run_id"],
            status=coerce_run_status(row["status"]),
            pid=row["pid"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            output_dir=Path(row["output_dir"]),
            config_path=Path(row["config_path"]),
            log_path=Path(row["log_path"]),
            event_path=Path(row["event_path"]),
            config=config,
            exit_code=row["exit_code"],
            error=row["error"],
        )


def process_creationflags() -> int:
    if os.name == "nt":
        return subprocess.CREATE_NEW_PROCESS_GROUP
    return 0


def request_graceful_stop(process: subprocess.Popen[Any]) -> None:
    try:
        if os.name == "nt":
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            process.send_signal(signal.SIGINT)
    except (OSError, ValueError) as exc:
        process.terminate()
        raise RuntimeError(f"Graceful stop failed; terminate was requested instead: {exc}") from exc


def pid_exists(pid: int | None) -> bool:
    if pid is None:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True
    try:
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    rows = list(csv.reader(result.stdout.splitlines()))
    return any(row and row[1].strip('"') == str(pid) for row in rows if len(row) > 1)


def append_event(path: Path, event_type: str, payload: Mapping[str, Any] | None = None, *, step: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "time": time.time(),
        "type": event_type,
        "payload": dict(payload or {}),
    }
    if step is not None:
        record["step"] = step
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")


def append_control_command(
    path: Path,
    command_type: str | ControlCommandType,
    payload: Mapping[str, Any] | None = None,
) -> ControlCommandRecord:
    command_type = ControlCommandType(command_type)
    path.parent.mkdir(parents=True, exist_ok=True)
    command = ControlCommandRecord(
        id=uuid.uuid4().hex[:12],
        time=time.time(),
        type=command_type,
        payload=dict(payload or {}),
    )
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(command.model_dump(mode="json"), ensure_ascii=True, sort_keys=True) + "\n")
    return command


class RunManager:
    def __init__(self, store: RunStore | None = None):
        self.store = store or RunStore()
        self.processes: dict[str, subprocess.Popen[Any]] = {}
        self.sample_processes: dict[str, OfflineSampleProcess] = {}
        self.recover_active_runs()

    def recover_active_runs(self) -> None:
        for record in self.store.list():
            if record.status not in ACTIVE_RUN_STATUSES:
                continue
            if pid_exists(record.pid):
                self.store.update_status(
                    record.run_id,
                    RunStatus.ORPHANED,
                    exit_code=None,
                    error="Backend restarted while this run was active.",
                )
            elif record.status == RunStatus.STOPPING:
                self.store.update_status(
                    record.run_id,
                    RunStatus.STOPPED,
                    exit_code=None,
                    error=None,
                )
            else:
                self.store.update_status(
                    record.run_id,
                    RunStatus.INTERRUPTED,
                    exit_code=None,
                    error="Process was not running after backend restart.",
                )

    def _control_path(self, output_dir: Path) -> Path:
        return output_dir / "control.jsonl"

    def _reset_control_queue(self, output_dir: Path) -> None:
        control_path = self._control_path(output_dir)
        control_path.parent.mkdir(parents=True, exist_ok=True)
        control_path.write_text("", encoding="utf-8")

    def _spawn_training_process(self, config_path: Path, log_path: Path) -> subprocess.Popen[Any]:
        command = [sys.executable, "main.py", "train", str(config_path)]
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["DIFFUSION_TOYBOX_WEB_CONTROL"] = "1"
        with log_path.open("ab", buffering=0) as log_file:
            return subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
                creationflags=process_creationflags(),
            )

    def _refresh_sample_processes(self) -> None:
        for run_id, job in list(self.sample_processes.items()):
            return_code = job.process.poll()
            if return_code is None:
                continue
            payload: dict[str, Any] = {
                "command_id": job.command_id,
                "offline": True,
                "return_code": return_code,
                "log": relative_path(job.log_path),
            }
            event_type = "sample" if return_code == 0 else "sample_error"
            if return_code == 0:
                sample_path = latest_sample(job.output_dir)
                if sample_path is not None:
                    payload["path"] = relative_path(sample_path)
            else:
                payload["error"] = read_tail(job.log_path)
            append_event(job.event_path, event_type, payload)
            self.sample_processes.pop(run_id, None)

    def _spawn_offline_sample(
        self,
        record: RunRecord,
        payload: Mapping[str, Any],
    ) -> RunRecord:
        self._refresh_sample_processes()
        if record.run_id in self.sample_processes:
            raise ValueError("An offline sample is already running for this run.")
        checkpoint = latest_resume_checkpoint(record.output_dir)
        if checkpoint is None:
            raise ValueError("No checkpoint is available for sampling this run.")

        command_id = uuid.uuid4().hex[:12]
        samples_dir = record.output_dir / "samples"
        log_path = record.output_dir / "web" / f"sample_{command_id}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            "main.py",
            "sample",
            str(checkpoint),
            "--output-dir",
            str(samples_dir),
            "--mode",
            str(payload["mode"]),
            "--guidance-scale",
            str(payload.get("guidance_scale", 3.0)),
            "--command-id",
            command_id,
        ]
        prompt = payload.get("prompt")
        prompts = payload.get("prompts")
        if isinstance(prompt, str):
            command.extend(("--prompt", prompt))
        if isinstance(prompts, list) and len(prompts) == 4:
            command.append("--prompts")
            command.extend(str(value) for value in prompts)

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        with log_path.open("ab", buffering=0) as log_file:
            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
                creationflags=process_creationflags(),
            )
        self.sample_processes[record.run_id] = OfflineSampleProcess(
            run_id=record.run_id,
            command_id=command_id,
            process=process,
            event_path=record.event_path,
            log_path=log_path,
            output_dir=record.output_dir,
        )
        append_event(
            record.event_path,
            "control",
            {
                "command": ControlCommandType.SAMPLE.value,
                "command_id": command_id,
                "offline": True,
                "checkpoint": relative_path(checkpoint),
                **dict(payload),
            },
        )
        return record

    def launch(self, config_payload: Mapping[str, Any]) -> RunRecord:
        run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{int((time.time() % 1) * 1000):03d}"
        config_data = deepcopy(dict(config_payload))
        config_data.setdefault("paths", {})
        paths = config_data["paths"]
        if not isinstance(paths, dict):
            raise ValueError("Config group 'paths' must be an object.")

        requested_output = paths.get("output_dir")
        if not requested_output or requested_output == default_train_config().paths.output_dir:
            paths["output_dir"] = f"runs/{run_id}"

        config = TrainConfig.from_mapping(config_data)
        output_dir = resolve_project_path(config.paths.output_dir)
        launch_dir = output_dir / "web"
        launch_dir.mkdir(parents=True, exist_ok=True)
        config_path = launch_dir / "launch_config.yaml"
        log_path = launch_dir / "train.log"
        event_path = output_dir / "events.jsonl"
        save_train_config(config_path, config)

        self._reset_control_queue(output_dir)
        process = self._spawn_training_process(config_path, log_path)

        now = time.time()
        record = RunRecord(
            run_id=run_id,
            status=RunStatus.RUNNING,
            pid=process.pid,
            created_at=now,
            updated_at=now,
            output_dir=output_dir,
            config_path=config_path,
            log_path=log_path,
            event_path=event_path,
            config=config.as_plain_dict(),
        )
        self.processes[run_id] = process
        self.store.upsert(record)
        return self.refresh(record)

    def resume(self, run_id: str) -> RunRecord | None:
        record = self.get(run_id)
        if record is None:
            return None
        if record.status in ACTIVE_RUN_STATUSES:
            raise ValueError("Run is already active.")
        if record.status == RunStatus.ORPHANED:
            raise ValueError("Run is orphaned; resolve the existing process before resuming.")

        checkpoint = latest_resume_checkpoint(record.output_dir)
        if checkpoint is None:
            raise ValueError("No checkpoint is available to resume this run.")

        config_data = deepcopy(record.config)
        config_data.setdefault("paths", {})
        paths = config_data["paths"]
        if not isinstance(paths, dict):
            raise ValueError("Config group 'paths' must be an object.")
        paths["output_dir"] = relative_path(record.output_dir)
        paths["resume"] = relative_path(checkpoint)
        paths["init_from"] = None

        config = TrainConfig.from_mapping(config_data)
        launch_dir = record.output_dir / "web"
        launch_dir.mkdir(parents=True, exist_ok=True)
        config_path = launch_dir / "resume_config.yaml"
        save_train_config(config_path, config)

        self._reset_control_queue(record.output_dir)
        process = self._spawn_training_process(config_path, record.log_path)

        latest_metrics = latest_jsonl_record(record.output_dir / "metrics.jsonl")
        resume_step = None
        if isinstance(latest_metrics, dict) and isinstance(latest_metrics.get("step"), int):
            resume_step = latest_metrics["step"]
        append_event(record.event_path, "resume", {"checkpoint": str(checkpoint)}, step=resume_step)

        now = time.time()
        resumed = RunRecord(
            run_id=record.run_id,
            status=RunStatus.RUNNING,
            pid=process.pid,
            created_at=record.created_at,
            updated_at=now,
            output_dir=record.output_dir,
            config_path=config_path,
            log_path=record.log_path,
            event_path=record.event_path,
            config=config.as_plain_dict(),
            exit_code=None,
            error=None,
        )
        self.processes[run_id] = process
        self.store.upsert(resumed)
        return self.refresh(resumed)

    def refresh(self, record: RunRecord) -> RunRecord:
        process = self.processes.get(record.run_id)
        if process is None:
            return record
        return_code = process.poll()
        if return_code is None:
            return record
        if record.status in ACTIVE_RUN_STATUSES:
            if record.status == RunStatus.STOPPING:
                status = RunStatus.STOPPED
                error = None
            else:
                status = RunStatus.FINISHED if return_code == 0 else RunStatus.FAILED
                error = None if return_code == 0 else f"Process exited with code {return_code}."
            self.store.update_status(record.run_id, status, exit_code=return_code, error=error)
            self.processes.pop(record.run_id, None)
            updated = self.store.get(record.run_id)
            return updated or record
        return record

    def get(self, run_id: str) -> RunRecord | None:
        self._refresh_sample_processes()
        record = self.store.get(run_id)
        if record is None:
            return None
        return self.refresh(record)

    def list(self) -> list[RunRecord]:
        self._refresh_sample_processes()
        return [self.refresh(record) for record in self.store.list()]

    def request_sample(
        self,
        run_id: str,
        payload: Mapping[str, Any],
    ) -> RunRecord | None:
        record = self.get(run_id)
        if record is None:
            return None
        if record.status == RunStatus.RUNNING:
            return self.queue_control(run_id, ControlCommandType.SAMPLE, payload)
        if record.status in {RunStatus.STOPPING, RunStatus.ORPHANED}:
            raise ValueError(f"Run status {record.status.value!r} cannot start sampling.")
        return self._spawn_offline_sample(record, payload)

    def stop(self, run_id: str) -> RunRecord | None:
        record = self.store.get(run_id)
        if record is None:
            return None
        process = self.processes.get(run_id)
        if process is not None and process.poll() is None:
            self.store.update_status(run_id, RunStatus.STOPPING)
            try:
                request_graceful_stop(process)
            except RuntimeError as exc:
                self.store.update_status(run_id, RunStatus.STOPPING, error=str(exc))
        updated = self.store.get(run_id)
        return self.refresh(updated or record)

    def queue_control(
        self,
        run_id: str,
        command_type: str | ControlCommandType,
        payload: Mapping[str, Any] | None = None,
    ) -> RunRecord | None:
        command_type = ControlCommandType(command_type)
        record = self.get(run_id)
        if record is None:
            return None
        if record.status != RunStatus.RUNNING:
            raise ValueError("Run must be running to accept control commands.")
        command = append_control_command(self._control_path(record.output_dir), command_type, payload)
        latest_metrics = latest_jsonl_record(record.output_dir / "metrics.jsonl")
        step = latest_metrics.get("step") if isinstance(latest_metrics, dict) else None
        step = step if isinstance(step, int) else None
        append_event(
            record.event_path,
            "control",
            {"command": command_type.value, "command_id": command.id, **command.payload},
            step=step,
        )
        return self.get(run_id)

    def public_record(self, record: RunRecord) -> RunRecordResponse:
        metrics = latest_jsonl_record(record.output_dir / "metrics.jsonl")
        sample = latest_sample(record.output_dir)
        return RunRecordResponse(
            run_id=record.run_id,
            status=record.status,
            pid=record.pid,
            exit_code=record.exit_code,
            error=record.error,
            created_at=record.created_at,
            updated_at=record.updated_at,
            output_dir=relative_path(record.output_dir),
            config_path=relative_path(record.config_path),
            log_path=relative_path(record.log_path),
            event_path=relative_path(record.event_path),
            config=record.config,
            latest_metrics=metrics,
            latest_sample=None if sample is None else relative_path(sample),
            log_tail=read_filtered_log_tail(record.log_path),
            artifacts={
                ArtifactKind.SAMPLES: artifact_items(record.output_dir, ArtifactKind.SAMPLES),
                ArtifactKind.CHECKPOINTS: artifact_items(record.output_dir, ArtifactKind.CHECKPOINTS),
            },
        )

    def artifact_path(self, run_id: str, kind: str | ArtifactKind, name: str) -> Path | None:
        record = self.get(run_id)
        kind = ArtifactKind(kind)
        if record is None:
            return None
        path = (record.output_dir / kind.value / name).resolve()
        root = (record.output_dir / kind.value).resolve()
        if root not in path.parents and path != root:
            return None
        return path if path.exists() and path.is_file() else None
