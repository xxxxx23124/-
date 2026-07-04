from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from src.diffusion_toybox.config import TrainConfig, default_train_config
from src.diffusion_toybox.config.loader import (
    PROJECT_ROOT,
    SAVED_CONFIG_DIR,
    list_saved_configs,
    load_yaml,
    sanitize_config_name,
    save_named_config,
)
from src.diffusion_toybox.config.schema import get_config_schema
from src.diffusion_toybox.web.runs import RunManager, read_jsonl_tail


FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
LEGACY_STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="DiffusionToybox Experiment Panel")
run_manager = RunManager()

if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")
if LEGACY_STATIC_DIR.exists():
    app.mount("/legacy-static", StaticFiles(directory=LEGACY_STATIC_DIR), name="legacy-static")


def _validation_error(exc: ValidationError) -> HTTPException:
    return HTTPException(status_code=422, detail=exc.errors())


@app.get("/api/configs/schema")
def config_schema() -> dict[str, Any]:
    return get_config_schema()


@app.get("/api/configs/default")
def default_config() -> dict[str, Any]:
    return default_train_config().as_plain_dict()


@app.post("/api/configs/validate")
async def validate_config(request: Request) -> dict[str, Any]:
    payload = await request.json()
    config_payload = payload.get("config", payload) if isinstance(payload, Mapping) else payload
    try:
        config = TrainConfig.from_mapping(config_payload)
    except ValidationError as exc:
        raise _validation_error(exc) from exc
    return {"config": config.as_plain_dict()}


@app.get("/api/configs/saved")
def saved_configs() -> list[dict[str, Any]]:
    return list_saved_configs()


@app.get("/api/configs/saved/{name}")
def load_saved_config(name: str) -> dict[str, Any]:
    filename = sanitize_config_name(name)
    candidates = [SAVED_CONFIG_DIR / filename, SAVED_CONFIG_DIR / f"{filename}.yaml", SAVED_CONFIG_DIR / f"{filename}.yml"]
    for path in candidates:
        if path.exists():
            try:
                return TrainConfig.from_mapping(load_yaml(path)).as_plain_dict()
            except ValidationError as exc:
                raise _validation_error(exc) from exc
    raise HTTPException(status_code=404, detail="Saved config not found.")


@app.post("/api/configs/saved")
async def save_config(request: Request) -> dict[str, str]:
    payload = await request.json()
    name = str(payload.get("name") or "train_config")
    config_payload = payload.get("config")
    if not isinstance(config_payload, Mapping):
        raise HTTPException(status_code=400, detail="Request must include a config object.")
    try:
        config = TrainConfig.from_mapping(dict(config_payload))
    except ValidationError as exc:
        raise _validation_error(exc) from exc
    path = save_named_config(name, config.as_plain_dict())
    return {"name": path.stem, "path": str(path.relative_to(PROJECT_ROOT))}


@app.post("/api/runs")
async def launch_run(request: Request) -> dict[str, Any]:
    payload = await request.json()
    config_payload = payload.get("config", payload) if isinstance(payload, Mapping) else payload
    if not isinstance(config_payload, Mapping):
        raise HTTPException(status_code=400, detail="Request body must be a config object.")
    try:
        record = run_manager.launch(config_payload)
    except ValidationError as exc:
        raise _validation_error(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return run_manager.public_record(record)


@app.get("/api/runs")
def list_runs() -> list[dict[str, Any]]:
    return [run_manager.public_record(record) for record in run_manager.list()]


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    record = run_manager.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run_manager.public_record(record)


@app.post("/api/runs/{run_id}/stop")
def stop_run(run_id: str) -> dict[str, Any]:
    record = run_manager.stop(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run_manager.public_record(record)


@app.get("/api/runs/{run_id}/events")
def get_run_events(run_id: str, limit: int = 200) -> list[dict[str, Any]]:
    record = run_manager.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return read_jsonl_tail(record.event_path, limit=max(1, min(limit, 2_000)))


@app.get("/api/runs/{run_id}/artifacts/{kind}/{name}")
def get_artifact(run_id: str, kind: str, name: str) -> FileResponse:
    path = run_manager.artifact_path(run_id, kind, name)
    if path is None:
        raise HTTPException(status_code=404, detail="Artifact not found.")
    return FileResponse(path)


# Backward-compatible aliases for the previous browser page while the new UI migrates.
@app.get("/api/config/schema")
def legacy_config_schema() -> dict[str, Any]:
    return config_schema()


@app.get("/api/config/default")
def legacy_default_config() -> dict[str, Any]:
    return default_config()


@app.get("/api/config/saved")
def legacy_saved_configs() -> list[dict[str, Any]]:
    return saved_configs()


def _frontend_index() -> Path | None:
    if (FRONTEND_DIST / "index.html").exists():
        return FRONTEND_DIST / "index.html"
    if (LEGACY_STATIC_DIR / "index.html").exists():
        return LEGACY_STATIC_DIR / "index.html"
    return None


@app.get("/", response_model=None)
def index() -> Response:
    path = _frontend_index()
    if path is not None:
        return FileResponse(path)
    return HTMLResponse("<h1>DiffusionToybox</h1><p>Frontend build not found. Run the Vite build first.</p>")


@app.get("/{full_path:path}", response_model=None)
def spa_fallback(full_path: str) -> Response:
    if FRONTEND_DIST.exists():
        candidate = (FRONTEND_DIST / full_path).resolve()
        if FRONTEND_DIST.resolve() in candidate.parents and candidate.exists() and candidate.is_file():
            return FileResponse(candidate)
    return index()


def run_dev_server(host: str = "0.0.0.0", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run("src.diffusion_toybox.web.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    run_dev_server()
