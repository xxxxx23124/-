from __future__ import annotations

from enum import Enum
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunStatus(str, Enum):
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FINISHED = "finished"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    ORPHANED = "orphaned"


class ArtifactKind(str, Enum):
    SAMPLES = "samples"
    CHECKPOINTS = "checkpoints"


class ControlCommandType(str, Enum):
    SAMPLE = "sample"
    CHECKPOINT = "checkpoint"


ACTIVE_RUN_STATUSES = {RunStatus.RUNNING, RunStatus.STOPPING}
RESUMABLE_RUN_STATUSES = {RunStatus.STOPPED, RunStatus.FAILED, RunStatus.INTERRUPTED, RunStatus.FINISHED}


def coerce_run_status(value: str | RunStatus) -> RunStatus:
    if isinstance(value, RunStatus):
        return value
    if value == "unknown":
        return RunStatus.ORPHANED
    return RunStatus(value)


class ConfigRequest(ContractModel):
    config: dict[str, Any]


class SaveConfigRequest(ContractModel):
    name: str = "train_config"
    config: dict[str, Any]


class ConfigValidationResponse(ContractModel):
    config: dict[str, Any]


class SampleRequest(ContractModel):
    prompts: tuple[str, str, str, str]
    guidance_scale: float = Field(3.0, ge=0.0, le=20.0)

    @field_validator("prompts")
    @classmethod
    def _validate_prompts(cls, value: tuple[str, str, str, str]) -> tuple[str, str, str, str]:
        normalized = tuple(prompt.strip() for prompt in value)
        if any(not prompt for prompt in normalized):
            raise ValueError("All four prompts must be non-empty.")
        return cast(tuple[str, str, str, str], normalized)


class SavedConfigResponse(ContractModel):
    name: str
    path: str


class ArtifactItem(ContractModel):
    name: str
    path: str
    size: int = Field(ge=0)
    modified_at: float
    kind: ArtifactKind


class RunEventResponse(ContractModel):
    time: float
    type: str
    payload: dict[str, Any]
    step: int | None = None


class RunRecordResponse(ContractModel):
    run_id: str
    status: RunStatus
    pid: int | None
    exit_code: int | None
    error: str | None
    created_at: float
    updated_at: float
    output_dir: str
    config_path: str
    log_path: str
    event_path: str
    config: dict[str, Any]
    latest_metrics: dict[str, Any] | None
    latest_sample: str | None
    log_tail: str
    artifacts: dict[ArtifactKind, list[ArtifactItem]]


class ControlCommandRecord(ContractModel):
    id: str
    time: float
    type: ControlCommandType
    payload: dict[str, Any] = Field(default_factory=dict)
