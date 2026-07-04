from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.diffusion_toybox.config.loader import (
    PROJECT_ROOT,
    SAVED_CONFIG_DIR,
    list_saved_configs,
    load_train_config_dict,
    load_yaml,
    sanitize_config_name,
    save_named_config,
    write_yaml,
)
from src.diffusion_toybox.config.schema import get_config_schema


STATIC_DIR = Path(__file__).resolve().parent / "static"


@dataclass
class RunRecord:
    run_id: str
    config_path: Path
    output_dir: Path
    log_path: Path
    process: subprocess.Popen[Any]
    created_at: float
    stopped: bool = False


app = FastAPI(title="DiffusionToybox Control Panel")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
_RUNS: dict[str, RunRecord] = {}


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _resolve_project_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _latest_metrics(output_dir: Path) -> dict[str, Any] | None:
    metrics_path = output_dir / "metrics.jsonl"
    if not metrics_path.exists():
        return None
    last_line = ""
    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                last_line = line
    if not last_line:
        return None
    try:
        return json.loads(last_line)
    except json.JSONDecodeError:
        return {"raw": last_line.strip()}


def _tail_text(path: Path, max_bytes: int = 8000) -> str:
    if not path.exists():
        return ""
    size = path.stat().st_size
    with path.open("rb") as f:
        if size > max_bytes:
            f.seek(size - max_bytes)
        return f.read().decode("utf-8", errors="replace")


def _latest_sample(output_dir: Path) -> Path | None:
    samples_dir = output_dir / "samples"
    if not samples_dir.exists():
        return None
    samples = sorted(samples_dir.glob("*.png"), key=lambda path: path.stat().st_mtime)
    return samples[-1] if samples else None


def _popen_creationflags() -> int:
    if os.name == "nt":
        return subprocess.CREATE_NEW_PROCESS_GROUP
    return 0


def _request_graceful_stop(process: subprocess.Popen[Any]) -> None:
    try:
        if os.name == "nt":
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            process.send_signal(signal.SIGINT)
    except Exception:
        process.terminate()


def _run_status(record: RunRecord) -> dict[str, Any]:
    return_code = record.process.poll()
    if return_code is None:
        status = "running"
    elif record.stopped:
        status = "stopped"
    elif return_code == 0:
        status = "finished"
    else:
        status = "failed"

    sample = _latest_sample(record.output_dir)
    return {
        "run_id": record.run_id,
        "status": status,
        "return_code": return_code,
        "created_at": record.created_at,
        "config_path": _relative(record.config_path),
        "output_dir": _relative(record.output_dir),
        "log_path": _relative(record.log_path),
        "latest_metrics": _latest_metrics(record.output_dir),
        "latest_sample": None if sample is None else _relative(sample),
        "log_tail": _tail_text(record.log_path),
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config/schema")
def config_schema() -> dict[str, Any]:
    return get_config_schema()


@app.get("/api/config/default")
def default_config() -> dict[str, Any]:
    return load_train_config_dict()


@app.get("/api/config/saved")
def saved_configs() -> list[dict[str, Any]]:
    return list_saved_configs()


@app.get("/api/config/saved/{name}")
def load_saved_config(name: str) -> dict[str, Any]:
    filename = sanitize_config_name(name)
    candidates = [SAVED_CONFIG_DIR / filename, SAVED_CONFIG_DIR / f"{filename}.yaml", SAVED_CONFIG_DIR / f"{filename}.yml"]
    for path in candidates:
        if path.exists():
            return load_yaml(path)
    raise HTTPException(status_code=404, detail="Saved config not found.")


@app.post("/api/config/save")
async def save_config(request: Request) -> dict[str, str]:
    payload = await request.json()
    name = str(payload.get("name") or "train_config")
    config = payload.get("config")
    if not isinstance(config, Mapping):
        raise HTTPException(status_code=400, detail="Request must include a config object.")
    path = save_named_config(name, config)
    return {"path": _relative(path)}


@app.post("/api/runs")
async def launch_run(request: Request) -> dict[str, Any]:
    payload = await request.json()
    config = payload.get("config", payload)
    if not isinstance(config, Mapping):
        raise HTTPException(status_code=400, detail="Request body must be a config object.")

    run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{int((time.time() % 1) * 1000):03d}"
    config_copy = deepcopy(dict(config))
    paths = config_copy.setdefault("paths", {})
    if not isinstance(paths, dict):
        raise HTTPException(status_code=400, detail="Config group 'paths' must be an object.")
    output_dir = _resolve_project_path(paths.get("output_dir") or f"runs/web_{run_id}")
    if not paths.get("output_dir"):
        paths["output_dir"] = _relative(output_dir)

    launch_dir = output_dir / "web"
    launch_dir.mkdir(parents=True, exist_ok=True)
    config_path = write_yaml(launch_dir / "launch_config.yaml", config_copy)
    log_path = launch_dir / "train.log"

    command = [sys.executable, "main.py", str(config_path)]
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    with log_path.open("ab", buffering=0) as log_file:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=_popen_creationflags(),
        )

    record = RunRecord(
        run_id=run_id,
        config_path=config_path,
        output_dir=output_dir,
        log_path=log_path,
        process=process,
        created_at=time.time(),
    )
    _RUNS[run_id] = record
    return _run_status(record)


@app.get("/api/runs")
def list_runs() -> list[dict[str, Any]]:
    return [_run_status(record) for record in sorted(_RUNS.values(), key=lambda item: item.created_at, reverse=True)]


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    record = _RUNS.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return _run_status(record)


@app.post("/api/runs/{run_id}/stop")
def stop_run(run_id: str) -> dict[str, Any]:
    record = _RUNS.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    if record.process.poll() is None:
        record.stopped = True
        _request_graceful_stop(record.process)
    return _run_status(record)


@app.get("/api/runs/{run_id}/sample/latest")
def latest_sample(run_id: str) -> FileResponse:
    record = _RUNS.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    sample = _latest_sample(record.output_dir)
    if sample is None:
        raise HTTPException(status_code=404, detail="No sample image found yet.")
    return FileResponse(sample)


def run_dev_server(host: str = "0.0.0.0", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run("src.diffusion_toybox.web.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    run_dev_server()