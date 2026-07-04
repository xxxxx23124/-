from __future__ import annotations

import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any


class TrainingEventSink:
    def emit(self, event_type: str, payload: Mapping[str, Any] | None = None, *, step: int | None = None) -> None:
        raise NotImplementedError


class JsonlEventSink(TrainingEventSink):
    def __init__(self, path: str | Path, *, echo: bool = True):
        self.path = Path(path)
        self.echo = echo
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event_type: str, payload: Mapping[str, Any] | None = None, *, step: int | None = None) -> None:
        record: dict[str, Any] = {
            "time": time.time(),
            "type": event_type,
            "payload": dict(payload or {}),
        }
        if step is not None:
            record["step"] = step
        line = json.dumps(record, ensure_ascii=True, sort_keys=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        if self.echo:
            print(line, flush=True)


class NullEventSink(TrainingEventSink):
    def emit(self, event_type: str, payload: Mapping[str, Any] | None = None, *, step: int | None = None) -> None:
        return


class RunningAverages:
    def __init__(self) -> None:
        self.totals: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    def update(self, logs: Mapping[str, Any]) -> None:
        skip = {"global_step", "micro_step", "accumulated_steps", "optimizer_stepped"}
        for key, value in logs.items():
            if key in skip or isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                self.totals[key] = self.totals.get(key, 0.0) + float(value)
                self.counts[key] = self.counts.get(key, 0) + 1

    def as_dict(self) -> dict[str, float]:
        return {
            f"mean_{key}": total / max(self.counts.get(key, 1), 1)
            for key, total in self.totals.items()
        }

    def reset(self) -> None:
        self.totals.clear()
        self.counts.clear()
