from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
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
from src.diffusion_toybox.models.transunet.conditioning import BytePromptTokenizer
from src.diffusion_toybox.web.contracts import (
    ArtifactKind,
    ConfigRequest,
    ConfigValidationResponse,
    ControlCommandType,
    RunEventResponse,
    RunRecordResponse,
    SampleRequest,
    SaveConfigRequest,
    SavedConfigResponse,
)
from src.diffusion_toybox.web.runs import RunManager, read_jsonl_tail


def resolve_frontend_dist() -> Path:
    override = os.environ.get("DIFFUSION_TOYBOX_FRONTEND_DIST")
    return Path(override).expanduser().resolve() if override else (PROJECT_ROOT / "frontend" / "dist").resolve()


FRONTEND_DIST = resolve_frontend_dist()

router = APIRouter()


def _validation_error(exc: ValidationError) -> HTTPException:
    return HTTPException(status_code=422, detail=exc.errors())


def get_run_manager(request: Request) -> RunManager:
    manager = getattr(request.app.state, "run_manager", None)
    if manager is None:
        manager = RunManager()
        request.app.state.run_manager = manager
    return manager


@router.get("/api/configs/schema", response_model=dict[str, Any])
def config_schema() -> dict[str, Any]:
    return get_config_schema()


@router.get("/api/configs/default", response_model=dict[str, Any])
def default_config() -> dict[str, Any]:
    return default_train_config().as_plain_dict()


@router.post("/api/configs/validate", response_model=ConfigValidationResponse)
async def validate_config(payload: ConfigRequest) -> ConfigValidationResponse:
    try:
        config = TrainConfig.from_mapping(payload.config)
    except ValidationError as exc:
        raise _validation_error(exc) from exc
    return ConfigValidationResponse(config=config.as_plain_dict())


@router.get("/api/configs/saved", response_model=list[SavedConfigResponse])
def saved_configs() -> list[dict[str, Any]]:
    return list_saved_configs()


@router.get("/api/configs/saved/{name}", response_model=dict[str, Any])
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


@router.post("/api/configs/saved", response_model=SavedConfigResponse)
async def save_config(payload: SaveConfigRequest) -> SavedConfigResponse:
    try:
        config = TrainConfig.from_mapping(payload.config)
    except ValidationError as exc:
        raise _validation_error(exc) from exc
    path = save_named_config(payload.name, config.as_plain_dict())
    return SavedConfigResponse(name=path.stem, path=str(path.relative_to(PROJECT_ROOT)))


@router.post("/api/runs", response_model=RunRecordResponse)
async def launch_run(payload: ConfigRequest, run_manager: RunManager = Depends(get_run_manager)) -> RunRecordResponse:
    try:
        record = run_manager.launch(payload.config)
    except ValidationError as exc:
        raise _validation_error(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return run_manager.public_record(record)


@router.get("/api/runs", response_model=list[RunRecordResponse])
def list_runs(run_manager: RunManager = Depends(get_run_manager)) -> list[RunRecordResponse]:
    return [run_manager.public_record(record) for record in run_manager.list()]


@router.get("/api/runs/{run_id}", response_model=RunRecordResponse)
def get_run(run_id: str, run_manager: RunManager = Depends(get_run_manager)) -> RunRecordResponse:
    record = run_manager.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run_manager.public_record(record)


@router.post("/api/runs/{run_id}/stop", response_model=RunRecordResponse)
def stop_run(run_id: str, run_manager: RunManager = Depends(get_run_manager)) -> RunRecordResponse:
    record = run_manager.stop(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run_manager.public_record(record)


@router.post("/api/runs/{run_id}/sample", response_model=RunRecordResponse)
def sample_run(
    run_id: str,
    payload: SampleRequest,
    run_manager: RunManager = Depends(get_run_manager),
) -> RunRecordResponse:
    try:
        current = run_manager.get(run_id)
        if current is None:
            raise HTTPException(status_code=404, detail="Run not found.")
        conditioning = current.config.get("conditioning")
        if not isinstance(conditioning, dict) or not conditioning.get("enabled", False):
            raise HTTPException(status_code=400, detail="Run does not have text conditioning enabled.")
        max_length = int(conditioning.get("max_prompt_bytes", 96))
        tokenizer = BytePromptTokenizer(max_length)
        if payload.mode == "full_image":
            if payload.prompt is None:
                raise ValueError("full_image requires one prompt.")
            tokenizer.encode_full_prompt(payload.prompt)
        else:
            if payload.prompts is None:
                raise ValueError("mosaic_2x2 requires four prompts.")
            tokenizer.encode_prompts(payload.prompts)
        record = run_manager.request_sample(run_id, payload.model_dump(mode="json", exclude_none=True))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run_manager.public_record(record)


@router.post("/api/runs/{run_id}/checkpoint", response_model=RunRecordResponse)
def checkpoint_run(run_id: str, run_manager: RunManager = Depends(get_run_manager)) -> RunRecordResponse:
    try:
        record = run_manager.queue_control(run_id, ControlCommandType.CHECKPOINT)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run_manager.public_record(record)


@router.post("/api/runs/{run_id}/resume", response_model=RunRecordResponse)
def resume_run(run_id: str, run_manager: RunManager = Depends(get_run_manager)) -> RunRecordResponse:
    try:
        record = run_manager.resume(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValidationError as exc:
        raise _validation_error(exc) from exc
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run_manager.public_record(record)


@router.get("/api/runs/{run_id}/events", response_model=list[RunEventResponse])
def get_run_events(run_id: str, limit: int = 200, run_manager: RunManager = Depends(get_run_manager)) -> list[dict[str, Any]]:
    record = run_manager.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return read_jsonl_tail(record.event_path, limit=max(1, min(limit, 2_000)))


@router.get("/api/runs/{run_id}/metrics", response_model=list[dict[str, Any]])
def get_run_metrics(run_id: str, limit: int = 5_000, run_manager: RunManager = Depends(get_run_manager)) -> list[dict[str, Any]]:
    record = run_manager.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return read_jsonl_tail(record.output_dir / "metrics.jsonl", limit=max(1, min(limit, 20_000)))


@router.get("/api/runs/{run_id}/artifacts/{kind}/{name}", response_model=None)
def get_artifact(run_id: str, kind: ArtifactKind, name: str, run_manager: RunManager = Depends(get_run_manager)) -> FileResponse:
    path = run_manager.artifact_path(run_id, kind, name)
    if path is None:
        raise HTTPException(status_code=404, detail="Artifact not found.")
    return FileResponse(path)


def _frontend_index() -> Path | None:
    if (FRONTEND_DIST / "index.html").exists():
        return FRONTEND_DIST / "index.html"
    return None


@router.get("/", response_model=None)
def index() -> Response:
    path = _frontend_index()
    if path is not None:
        return FileResponse(path)
    return HTMLResponse("<h1>DiffusionToybox</h1><p>Frontend build not found. Run the Vite build first.</p>")


@router.get("/{full_path:path}", response_model=None)
def spa_fallback(full_path: str) -> Response:
    if full_path.startswith("api/") or full_path.startswith("legacy-static"):
        raise HTTPException(status_code=404, detail="Not found.")
    if FRONTEND_DIST.exists():
        candidate = (FRONTEND_DIST / full_path).resolve()
        if FRONTEND_DIST.resolve() in candidate.parents and candidate.exists() and candidate.is_file():
            return FileResponse(candidate)
    return index()


def create_app(run_manager: RunManager | None = None) -> FastAPI:
    app = FastAPI(title="DiffusionToybox Experiment Panel")
    app.state.run_manager = run_manager
    if (FRONTEND_DIST / "assets").exists():
        app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")
    app.include_router(router)
    return app


app = create_app()


def run_dev_server(host: str = "0.0.0.0", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run("src.diffusion_toybox.web.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    run_dev_server()
