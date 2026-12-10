import json
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch
from peft import PeftModel
from transformers import TrainerCallback, TrainerState
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR


def _event_record(session_id: str, state: TrainerState, event: str) -> dict:
    return {
        "event": event,
        "session_id": session_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "global_step": state.global_step,
        "epoch": state.epoch,
    }


def _append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")


class ExperimentCallback(TrainerCallback):
    """Save initial experiment metadata and complete checkpoint model configs."""

    def __init__(self, metadata_path: Path, experiment_config: dict):
        self.metadata_path = metadata_path
        self.experiment_config = experiment_config

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero or self.metadata_path.exists():
            return

        model = kwargs["model"]
        peft_configs = {}

        if isinstance(model, PeftModel):
            for adapter_name, adapter_config in model.peft_config.items():
                config = adapter_config.to_dict()
                config["target_modules"] = sorted(adapter_config.target_modules)
                peft_configs[adapter_name] = config

        hardware = {
            "platform": platform.platform(),
            "device": str(args.device),
            "cuda_version": torch.version.cuda,
        }

        if args.device.type == "cuda":
            hardware["gpu_name"] = torch.cuda.get_device_name(args.device)

        metadata = {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "experiment": self.experiment_config,
            "model_config": model.config.to_dict(),
            "peft_config": peft_configs,
            "versions": {
                "python": platform.python_version(),
                "torch": version("torch"),
                "transformers": version("transformers"),
                "peft": version("peft"),
                "accelerate": version("accelerate"),
                "datasets": version("datasets"),
            },
            "hardware": hardware,
        }

        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)

        with self.metadata_path.open("x", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, allow_nan=False)
            handle.write("\n")

    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return

        checkpoint = (
            Path(args.output_dir) / f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}"
        )
        model = kwargs["model"]

        model.config.save_pretrained(checkpoint)


class TrainingLogCallback(TrainerCallback):
    """Append session events and unmodified Trainer metrics to a JSONL log."""

    def __init__(self, log_path: Path, session_id: str):
        self.log_path = log_path
        self.session_id = session_id

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return

        event = "resume_begin" if state.global_step else "train_begin"
        record = _event_record(self.session_id, state, event)
        record["max_steps"] = state.max_steps
        record["training_args"] = args.to_dict()

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        _append_jsonl(self.log_path, record)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero:
            return

        record = _event_record(self.session_id, state, "log")
        record["metrics"] = logs

        _append_jsonl(self.log_path, record)

    def on_train_end(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return

        record = _event_record(self.session_id, state, "train_end")

        _append_jsonl(self.log_path, record)


class PerformanceCallback(TrainerCallback):
    """Record wall time since train begin and session-scoped CUDA allocator memory."""

    def __init__(self, log_path: Path, session_id: str):
        self.log_path = log_path
        self.session_id = session_id

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return

        self._session_started_at = perf_counter()

        if args.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(args.device)

        event = "resume_begin" if state.global_step else "train_begin"

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_performance(args, state, event)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero:
            return

        self._log_performance(args, state, "log")

    def on_train_end(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return

        self._log_performance(args, state, "train_end")

    def _log_performance(self, args, state, event: str) -> None:
        record = _event_record(self.session_id, state, event)
        record["session_elapsed_seconds"] = perf_counter() - self._session_started_at

        if args.device.type == "cuda":
            record.update(
                cuda_allocated_bytes=torch.cuda.memory_allocated(args.device),
                cuda_reserved_bytes=torch.cuda.memory_reserved(args.device),
                session_peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(
                    args.device
                ),
                session_peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(
                    args.device
                ),
            )

        _append_jsonl(self.log_path, record)
