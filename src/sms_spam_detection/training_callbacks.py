"""Record training configuration, metrics and performance without managing training."""

import json
import math
import platform
from datetime import UTC, datetime
from enum import Enum
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch
from transformers import TrainerCallback
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON")


def _log_values(logs: dict) -> dict:
    # Preserve non-finite observations without emitting invalid JSON numbers.
    return {
        name: str(value)
        if isinstance(value, float) and not math.isfinite(value)
        else value
        for name, value in logs.items()
    }


def _append_record(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, default=_json_default, allow_nan=False) + "\n")


def _record(session_id: str, state, event: str) -> dict:
    return {
        "event": event,
        "session_id": session_id,
        "time": datetime.now(UTC).isoformat(),
        "step": state.global_step,
        "total_steps": state.max_steps,
        "epoch": state.epoch,
    }


class RuntimeCallback(TrainerCallback):
    """Preserve initial experiment metadata and complete checkpoint model configs."""

    def __init__(self, metadata_path: Path, session_id: str, experiment_config: dict):
        self.metadata_path = metadata_path
        self.session_id = session_id
        self.experiment_config = experiment_config

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero or self.metadata_path.exists():
            return
        model = kwargs["model"]
        metadata = {
            **_record(self.session_id, state, "experiment_begin"),
            "experiment": self.experiment_config,
            "training_args": args.to_dict(),
            "model_config": model.config.to_dict(),
            "peft_config": {
                name: config.to_dict()
                for name, config in getattr(model, "peft_config", {}).items()
            },
            "versions": {
                package: version(package)
                for package in (
                    "torch",
                    "transformers",
                    "peft",
                    "accelerate",
                    "datasets",
                )
            },
            "hardware": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "device": str(args.device),
                "cuda_version": torch.version.cuda,
            },
        }
        if args.device.type == "cuda":
            metadata["hardware"]["gpu"] = torch.cuda.get_device_name(args.device)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with self.metadata_path.open("x", encoding="utf-8") as handle:
            json.dump(
                metadata, handle, indent=2, default=_json_default, allow_nan=False
            )
            handle.write("\n")

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            checkpoint = (
                Path(args.output_dir) / f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}"
            )
            kwargs["model"].config.save_pretrained(checkpoint)


class TrainingLogCallback(TrainerCallback):
    """Append progress, loss and optimization metrics to a JSONL log."""

    def __init__(self, log_path: Path, session_id: str):
        self.log_path = log_path
        self.session_id = session_id

    def on_train_begin(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            event = "resume_begin" if state.global_step else "train_begin"
            record = _record(self.session_id, state, event)
            record["training_args"] = args.to_dict()
            _append_record(self.log_path, record)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero:
            record = _record(self.session_id, state, "log")
            record["metrics"] = _log_values(logs if logs is not None else {})
            _append_record(self.log_path, record)

    def on_train_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            _append_record(self.log_path, _record(self.session_id, state, "train_end"))


class PerformanceCallback(TrainerCallback):
    """Sample wall-clock performance and CUDA allocator statistics at log events."""

    def __init__(self, log_path: Path, session_id: str):
        self.log_path = log_path
        self.session_id = session_id

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._started_at = self._last_log_at = perf_counter()
        self._last_log_step = state.global_step
        self._step_seconds = 0.0
        self._step_count = 0
        if args.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(args.device)
        self._write(args, state, "train_begin", self._started_at)

    def on_step_begin(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self._step_started_at = perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self._step_seconds += perf_counter() - self._step_started_at
            self._step_count += 1

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero:
            self._write(args, state, "log", perf_counter(), logs)

    def on_train_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self._write(args, state, "train_end", perf_counter())

    def _write(self, args, state, event: str, now: float, logs=None) -> None:
        elapsed = now - self._last_log_at
        updates = state.global_step - self._last_log_step
        record = {
            **_record(self.session_id, state, event),
            "elapsed_wall_seconds": now - self._started_at,
            "interval_wall_seconds": elapsed,
            "interval_updates": updates,
        }
        if updates:
            record["updates_per_second"] = updates / elapsed
        if self._step_count:
            record["mean_update_wall_seconds"] = self._step_seconds / self._step_count
        if args.device.type == "cuda":
            record.update(
                cuda_allocated_bytes=torch.cuda.memory_allocated(args.device),
                cuda_reserved_bytes=torch.cuda.memory_reserved(args.device),
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(args.device),
                cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(args.device),
            )
        if logs is not None:
            record["trainer_metrics"] = _log_values(
                {
                    name: value
                    for name, value in logs.items()
                    if name.endswith(
                        ("_runtime", "_samples_per_second", "_steps_per_second")
                    )
                }
            )
        _append_record(self.log_path, record)
        self._last_log_at = now
        self._last_log_step = state.global_step
        self._step_seconds = 0.0
        self._step_count = 0
