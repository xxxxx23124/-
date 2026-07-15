from __future__ import annotations

import gc
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.diffusion_toybox.config import default_train_config
from src.diffusion_toybox.web.app import app, resolve_frontend_dist
from src.diffusion_toybox.web.contracts import RunStatus, SampleRequest
from src.diffusion_toybox.web.runs import RunManager, RunRecord, RunStore


class WebTests(unittest.TestCase):
    def test_sample_request_requires_four_nonempty_prompts(self) -> None:
        request = SampleRequest(
            prompts=("fern", "leaf", "grass", "fan"),
            guidance_scale=3.0,
        )
        self.assertEqual(request.mode, "mosaic_2x2")
        assert request.prompts is not None
        self.assertEqual(len(request.prompts), 4)
        with self.assertRaises(ValidationError):
            SampleRequest.model_validate({"prompts": ["fern", "leaf", "grass"]})
        with self.assertRaises(ValidationError):
            SampleRequest.model_validate({"prompts": ["fern", "", "grass", "fan"]})

        full_request = SampleRequest.model_validate(
            {"mode": "full_image", "prompt": "style: fern; category: fern; palette: green"}
        )
        self.assertEqual(full_request.mode, "full_image")
        self.assertIsNone(full_request.prompts)
        with self.assertRaises(ValidationError):
            SampleRequest.model_validate({"mode": "full_image", "prompts": ["a", "b", "c", "d"]})

    def test_config_api_returns_default_config(self) -> None:
        client = TestClient(app)
        response = client.get("/api/configs/default")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["data"]["batch_size"], 32)
        self.assertEqual(payload["data"]["sample_mode"], "mixed")
        self.assertIs(payload["conditioning"]["enabled"], True)
        self.assertEqual(payload["model"]["spatial_num_experts"], 4)
        self.assertIs(payload["runtime"]["torch_compile"], False)
        self.assertIsNone(payload["runtime"]["compile_dynamic"])
        self.assertIs(payload["optimizer"]["adamw_foreach"], False)
        self.assertNotIn("use_router_auxiliary_loss", payload["edm"])

    def test_frontend_dist_environment_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            expected = Path(tmp) / "frontend-dist"
            with patch.dict(os.environ, {"DIFFUSION_TOYBOX_FRONTEND_DIST": str(expected)}):
                self.assertEqual(resolve_frontend_dist(), expected.resolve())

    def test_config_schema_uses_yaml_defaults(self) -> None:
        client = TestClient(app)
        response = client.get("/api/configs/schema")
        self.assertEqual(response.status_code, 200)
        schema = response.json()
        defaults = client.get("/api/configs/default").json()
        for group in schema["groups"]:
            for field in group["fields"]:
                expected = defaults[group["key"]][field["key"]]
                self.assertEqual(field["default"], expected, f"{group['key']}.{field['key']}")
                self.assertIs(type(field["default"]), type(expected), f"{group['key']}.{field['key']}")

        model_group = next(group for group in schema["groups"] if group["key"] == "model")
        expert_field = next(field for field in model_group["fields"] if field["key"] == "spatial_num_experts")
        self.assertEqual(expert_field["default"], 4)
        outputs_group = next(group for group in schema["groups"] if group["key"] == "outputs")
        checkpoint_field = next(field for field in outputs_group["fields"] if field["key"] == "checkpoint_every")
        self.assertEqual(checkpoint_field["default"], 1000)
        self.assertIs(checkpoint_field["nullable"], True)

        runtime_group = next(group for group in schema["groups"] if group["key"] == "runtime")
        runtime_fields = {field["key"]: field for field in runtime_group["fields"]}
        self.assertEqual(runtime_fields["torch_compile"]["type"], "boolean")
        self.assertIs(runtime_fields["torch_compile"]["nullable"], False)
        self.assertIs(runtime_fields["torch_compile"]["default"], False)
        self.assertEqual(runtime_fields["compile_dynamic"]["type"], "boolean")
        self.assertIs(runtime_fields["compile_dynamic"]["nullable"], True)
        self.assertIsNone(runtime_fields["compile_dynamic"]["default"])

        optimizer_group = next(group for group in schema["groups"] if group["key"] == "optimizer")
        adamw_foreach = next(field for field in optimizer_group["fields"] if field["key"] == "adamw_foreach")
        self.assertEqual(adamw_foreach["type"], "boolean")
        self.assertIs(adamw_foreach["nullable"], True)
        self.assertIs(adamw_foreach["default"], False)

    def test_legacy_config_api_is_removed(self) -> None:
        client = TestClient(app)
        response = client.get("/api/config/default")
        self.assertEqual(response.status_code, 404)

    def test_config_validation_reports_errors(self) -> None:
        client = TestClient(app)
        config = default_train_config().as_plain_dict()
        config["data"]["batch_size"] = 0
        response = client.post("/api/configs/validate", json={"config": config})
        self.assertEqual(response.status_code, 422)

    def test_run_store_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(Path(tmp) / "runs.sqlite3")
            record = RunRecord(
                run_id="run_1",
                status=RunStatus.RUNNING,
                pid=123,
                created_at=1.0,
                updated_at=1.0,
                output_dir=Path(tmp) / "run_1",
                config_path=Path(tmp) / "run_1" / "config.yaml",
                log_path=Path(tmp) / "run_1" / "train.log",
                event_path=Path(tmp) / "run_1" / "events.jsonl",
                config=default_train_config().as_plain_dict(),
            )
            store.upsert(record)
            store.update_status("run_1", RunStatus.FINISHED, exit_code=0)
            restored = store.get("run_1")
            self.assertIsNotNone(restored)
            assert restored is not None
            self.assertEqual(restored.status, RunStatus.FINISHED)
            self.assertEqual(store.list()[0].run_id, "run_1")
            del restored
            del store
            gc.collect()
            time.sleep(0.1)

    def test_launch_recognizes_canonical_yaml_output_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = RunStore(root / "runs.sqlite3")
            manager = RunManager(store)
            canonical_config = default_train_config()
            canonical_config.paths.output_dir = "yaml/default/output"
            fake_process = SimpleNamespace(pid=321, poll=lambda: None)

            with (
                patch("src.diffusion_toybox.web.runs.PROJECT_ROOT", root),
                patch("src.diffusion_toybox.web.runs.default_train_config", return_value=canonical_config),
                patch.object(manager, "_spawn_training_process", return_value=fake_process),
            ):
                record = manager.launch(canonical_config.as_plain_dict())

            self.assertEqual(record.output_dir.parent, root / "runs")
            self.assertNotEqual(record.output_dir, root / "yaml" / "default" / "output")

    def test_run_manager_queues_control_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(Path(tmp) / "runs.sqlite3")
            manager = RunManager(store)
            output_dir = Path(tmp) / "run_1"
            record = RunRecord(
                run_id="run_1",
                status=RunStatus.RUNNING,
                pid=123,
                created_at=1.0,
                updated_at=1.0,
                output_dir=output_dir,
                config_path=output_dir / "web" / "config.yaml",
                log_path=output_dir / "web" / "train.log",
                event_path=output_dir / "events.jsonl",
                config=default_train_config().as_plain_dict(),
            )
            store.upsert(record)

            updated = manager.request_sample(
                "run_1",
                {
                    "mode": "mosaic_2x2",
                    "prompts": ["fern", "leaf", "grass", "fan"],
                    "guidance_scale": 3.0,
                },
            )

            self.assertIsNotNone(updated)
            command_text = (output_dir / "control.jsonl").read_text(encoding="utf-8")
            self.assertIn('"type": "sample"', command_text)
            self.assertIn('"guidance_scale": 3.0', command_text)
            self.assertIn('"fern"', command_text)
            event_text = (output_dir / "events.jsonl").read_text(encoding="utf-8")
            self.assertIn('"type": "control"', event_text)
            del updated
            del manager
            del store
            gc.collect()
            time.sleep(0.1)

    def test_stopped_run_spawns_offline_checkpoint_sample(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(Path(tmp) / "runs.sqlite3")
            manager = RunManager(store)
            output_dir = Path(tmp) / "run_1"
            checkpoint = output_dir / "checkpoints" / "latest.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
            record = RunRecord(
                run_id="run_1",
                status=RunStatus.FINISHED,
                pid=None,
                created_at=1.0,
                updated_at=1.0,
                output_dir=output_dir,
                config_path=output_dir / "web" / "config.yaml",
                log_path=output_dir / "web" / "train.log",
                event_path=output_dir / "events.jsonl",
                config=default_train_config().as_plain_dict(),
            )
            store.upsert(record)
            fake_process = SimpleNamespace(pid=789, poll=lambda: None)

            with patch("src.diffusion_toybox.web.runs.subprocess.Popen", return_value=fake_process) as spawn:
                updated = manager.request_sample(
                    "run_1",
                    {
                        "mode": "full_image",
                        "prompt": "style: fern; category: fern; palette: green",
                        "guidance_scale": 3.0,
                    },
                )

            self.assertIsNotNone(updated)
            command = spawn.call_args.args[0]
            self.assertIn("sample", command)
            self.assertIn("full_image", command)
            self.assertIn("--prompt", command)
            self.assertIn("run_1", manager.sample_processes)
            event_text = record.event_path.read_text(encoding="utf-8")
            self.assertIn('"offline": true', event_text)
            del updated
            del manager
            del store
            gc.collect()
            time.sleep(0.1)

    def test_stopped_run_sampling_requires_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(Path(tmp) / "runs.sqlite3")
            manager = RunManager(store)
            output_dir = Path(tmp) / "run_1"
            store.upsert(
                RunRecord(
                    run_id="run_1",
                    status=RunStatus.FINISHED,
                    pid=None,
                    created_at=1.0,
                    updated_at=1.0,
                    output_dir=output_dir,
                    config_path=output_dir / "web" / "config.yaml",
                    log_path=output_dir / "web" / "train.log",
                    event_path=output_dir / "events.jsonl",
                    config=default_train_config().as_plain_dict(),
                )
            )
            with self.assertRaisesRegex(ValueError, "No checkpoint"):
                manager.request_sample(
                    "run_1",
                    {"mode": "full_image", "prompt": "fern", "guidance_scale": 3.0},
                )

    def test_run_manager_resumes_original_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(Path(tmp) / "runs.sqlite3")
            output_dir = Path(tmp) / "run_1"
            checkpoint = output_dir / "checkpoints" / "latest.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
            config = default_train_config().as_plain_dict()
            config["paths"]["output_dir"] = str(output_dir)
            record = RunRecord(
                run_id="run_1",
                status=RunStatus.STOPPED,
                pid=None,
                created_at=1.0,
                updated_at=2.0,
                output_dir=output_dir,
                config_path=output_dir / "web" / "launch_config.yaml",
                log_path=output_dir / "web" / "train.log",
                event_path=output_dir / "events.jsonl",
                config=config,
                exit_code=0,
            )
            record.log_path.parent.mkdir(parents=True)
            store.upsert(record)
            manager = RunManager(store)

            fake_process = SimpleNamespace(pid=456, poll=lambda: None)
            with patch.object(manager, "_spawn_training_process", return_value=fake_process):
                resumed = manager.resume("run_1")

            self.assertIsNotNone(resumed)
            assert resumed is not None
            self.assertEqual(resumed.run_id, "run_1")
            self.assertEqual(resumed.status, RunStatus.RUNNING)
            self.assertEqual(resumed.pid, 456)
            self.assertEqual(Path(resumed.config["paths"]["output_dir"]), output_dir)
            self.assertTrue(str(resumed.config["paths"]["resume"]).endswith("latest.pt"))
            del resumed
            del manager
            del store
            gc.collect()
            time.sleep(0.1)

    def test_run_manager_resume_requires_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(Path(tmp) / "runs.sqlite3")
            output_dir = Path(tmp) / "run_1"
            record = RunRecord(
                run_id="run_1",
                status=RunStatus.STOPPED,
                pid=None,
                created_at=1.0,
                updated_at=2.0,
                output_dir=output_dir,
                config_path=output_dir / "web" / "launch_config.yaml",
                log_path=output_dir / "web" / "train.log",
                event_path=output_dir / "events.jsonl",
                config=default_train_config().as_plain_dict(),
                exit_code=0,
            )
            store.upsert(record)
            manager = RunManager(store)
            with self.assertRaises(ValueError):
                manager.resume("run_1")
            del manager
            del store
            gc.collect()
            time.sleep(0.1)

    def test_run_store_migrates_unknown_status_to_orphaned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "runs.sqlite3"
            store = RunStore(db_path)
            config = default_train_config().as_plain_dict()
            with store.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO runs (
                        run_id, status, pid, created_at, updated_at, output_dir,
                        config_path, log_path, event_path, config_json, exit_code, error
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "run_1",
                        "unknown",
                        123,
                        1.0,
                        1.0,
                        str(Path(tmp) / "run_1"),
                        str(Path(tmp) / "run_1" / "config.yaml"),
                        str(Path(tmp) / "run_1" / "train.log"),
                        str(Path(tmp) / "run_1" / "events.jsonl"),
                        json.dumps(config),
                        None,
                        None,
                    ),
                )

            migrated_store = RunStore(db_path)
            restored = migrated_store.get("run_1")

            self.assertIsNotNone(restored)
            assert restored is not None
            self.assertEqual(restored.status, RunStatus.ORPHANED)
            del restored
            del migrated_store
            del store
            gc.collect()
            time.sleep(0.1)

    def test_run_manager_recovers_all_active_statuses(self) -> None:
        cases = (
            (RunStatus.RUNNING, True, RunStatus.ORPHANED),
            (RunStatus.STOPPING, True, RunStatus.ORPHANED),
            (RunStatus.RUNNING, False, RunStatus.INTERRUPTED),
            (RunStatus.STOPPING, False, RunStatus.STOPPED),
        )
        for initial, alive, expected in cases:
            with self.subTest(initial=initial, alive=alive), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                store = RunStore(root / "runs.sqlite3")
                output_dir = root / "run_1"
                store.upsert(
                    RunRecord(
                        run_id="run_1",
                        status=initial,
                        pid=123,
                        created_at=1.0,
                        updated_at=1.0,
                        output_dir=output_dir,
                        config_path=output_dir / "web" / "config.yaml",
                        log_path=output_dir / "web" / "train.log",
                        event_path=output_dir / "events.jsonl",
                        config=default_train_config().as_plain_dict(),
                    )
                )

                with patch("src.diffusion_toybox.web.runs.pid_exists", return_value=alive):
                    RunManager(store)
                restored = store.get("run_1")

                self.assertIsNotNone(restored)
                assert restored is not None
                self.assertEqual(restored.status, expected)

    def test_run_store_rejects_corrupt_config_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(Path(tmp) / "runs.sqlite3")
            with store.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO runs (
                        run_id, status, pid, created_at, updated_at, output_dir,
                        config_path, log_path, event_path, config_json, exit_code, error
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "run_1",
                        RunStatus.FINISHED.value,
                        None,
                        1.0,
                        1.0,
                        str(Path(tmp) / "run_1"),
                        str(Path(tmp) / "run_1" / "config.yaml"),
                        str(Path(tmp) / "run_1" / "train.log"),
                        str(Path(tmp) / "run_1" / "events.jsonl"),
                        "{not json",
                        0,
                        None,
                    ),
                )

            with self.assertRaisesRegex(ValueError, "invalid config_json"):
                store.get("run_1")
            del store
            gc.collect()
            time.sleep(0.1)

    def test_run_manager_stop_records_graceful_stop_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(Path(tmp) / "runs.sqlite3")
            manager = RunManager(store)
            output_dir = Path(tmp) / "run_1"
            record = RunRecord(
                run_id="run_1",
                status=RunStatus.RUNNING,
                pid=123,
                created_at=1.0,
                updated_at=1.0,
                output_dir=output_dir,
                config_path=output_dir / "web" / "config.yaml",
                log_path=output_dir / "web" / "train.log",
                event_path=output_dir / "events.jsonl",
                config=default_train_config().as_plain_dict(),
            )
            store.upsert(record)
            fake_process = SimpleNamespace(poll=lambda: None)
            manager.processes["run_1"] = cast(Any, fake_process)

            with patch("src.diffusion_toybox.web.runs.request_graceful_stop", side_effect=RuntimeError("boom")):
                updated = manager.stop("run_1")

            self.assertIsNotNone(updated)
            assert updated is not None
            self.assertEqual(updated.status, RunStatus.STOPPING)
            self.assertEqual(updated.error, "boom")
            del updated
            del manager
            del store
            gc.collect()
            time.sleep(0.1)


if __name__ == "__main__":
    unittest.main()
