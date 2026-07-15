from __future__ import annotations

from enum import Enum
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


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
    mode: Literal["full_image", "mosaic_2x2"] | None = None
    prompt: str | None = None
    prompts: tuple[str, str, str, str] | None = None
    guidance_scale: float = Field(3.0, ge=0.0, le=20.0)

    @model_validator(mode="before")
    @classmethod
    def _infer_legacy_mode(cls, value: Any) -> Any:
        if isinstance(value, dict) and value.get("mode") is None:
            value = dict(value)
            if value.get("prompts") is not None:
                value["mode"] = "mosaic_2x2"
            elif value.get("prompt") is not None:
                value["mode"] = "full_image"
        return value

    @field_validator("prompts")
    @classmethod
    def _validate_prompts(
        cls,
        value: tuple[str, str, str, str] | None,
    ) -> tuple[str, str, str, str] | None:
        if value is None:
            return None
        normalized = tuple(prompt.strip() for prompt in value)
        if any(not prompt for prompt in normalized):
            raise ValueError("All four prompts must be non-empty.")
        return cast(tuple[str, str, str, str], normalized)

    @field_validator("prompt")
    @classmethod
    def _validate_prompt(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError("Prompt must be non-empty.")
        return normalized

    @model_validator(mode="after")
    def _validate_mode_payload(self) -> SampleRequest:
        if self.mode == "full_image":
            if self.prompt is None or self.prompts is not None:
                raise ValueError("full_image requires prompt and does not accept prompts.")
        elif self.mode == "mosaic_2x2":
            if self.prompts is None or self.prompt is not None:
                raise ValueError("mosaic_2x2 requires prompts and does not accept prompt.")
        else:
            raise ValueError("Sample mode is required.")
        return self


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
