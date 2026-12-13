import argparse
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

from transformers import TrainerCallback, TrainingArguments, set_seed

from datasets import Dataset, DatasetDict
from sms_spam_detection.callback import (
    ExperimentCallback,
    TrainingLogCallback,
)
from sms_spam_detection.data_pipeline.splitting import split_dataset
from sms_spam_detection.data_pipeline.tokenization import build_tokenizer
from sms_spam_detection.error_log import log_errors, preserve_error
from sms_spam_detection.modeling import (
    ModelConfig,
    build_mmbert_sequence_classifier_for_head_only_training,
    build_mmbert_sequence_classifier_for_lora_training,
)
from sms_spam_detection.monitoring.config import MonitorConfig
from sms_spam_detection.monitoring.monitor import monitoring
from sms_spam_detection.monitoring.trainer import TrainingObserver
from sms_spam_detection.optimizing import OptimizerConfig
from sms_spam_detection.training import TrainingConfig, build_trainer

MODEL_BUILDERS = {
    "head-only": build_mmbert_sequence_classifier_for_head_only_training,
    "lora": build_mmbert_sequence_classifier_for_lora_training,
}


class _ExperimentPreset(TypedDict):
    training_mode: str
    dataset: Path
    model_config: ModelConfig
    optimizer_config: OptimizerConfig
    training_config: TrainingConfig


EXPERIMENT_PRESETS: dict[str, _ExperimentPreset] = {
    "lora": {
        "training_mode": "lora",
        "dataset": Path("datasets/dataset_01.csv"),
        "model_config": ModelConfig(model_path="models/mmbert-small"),
        "optimizer_config": OptimizerConfig(),
        "training_config": TrainingConfig(),
    },
    "head-only": {
        "training_mode": "head-only",
        "dataset": Path("datasets/dataset_01.csv"),
        "model_config": ModelConfig(model_path="models/mmbert-small"),
        "optimizer_config": OptimizerConfig(),
        "training_config": TrainingConfig(),
    },
}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # Omitted CLI options must not overwrite preset values.
    parser = argparse.ArgumentParser(argument_default=argparse.SUPPRESS)
    parser.add_argument(
        "--preset",
        choices=EXPERIMENT_PRESETS,
        default="lora",
        help="Experiment preset to use before applying CLI overrides.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        help="Cleaned UTF-8 CSV with text and label columns (0=normal, 1=spam).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        help="Local directory containing the model and tokenizer files.",
    )
    parser.add_argument(
        "--training-mode",
        choices=MODEL_BUILDERS,
        help="Train only the full classification head, or LoRA plus the full head.",
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Resume with the original run directory and training mode.",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--optim", help="TrainingArguments.optim identifier.")
    parser.add_argument("--logging-steps", type=int)
    parser.add_argument(
        "--monitor",
        action="store_true",
        default=False,
        help="Record step, model and hardware metrics in observations.sqlite.",
    )
    parser.add_argument(
        "--sample-seconds",
        type=float,
        default=0.5,
        help="Hardware sampling interval in seconds.",
    )
    parser.add_argument(
        "--model-steps",
        type=int,
        default=50,
        help="Sample parameter updates every N steps (0 disables model statistics).",
    )
    parser.add_argument(
        "--monitor-gpu",
        default=None,
        help="Override GPU selection with nvidia:UUID, nvidia:INDEX or amd:INDEX (physical indices).",
    )
    args = parser.parse_args(argv)
    if (
        args.run_dir / "metadata.json"
    ).exists() and args.resume_from_checkpoint is None:
        parser.error(
            "Run metadata already exists; choose a new --run-dir or resume explicitly"
        )
    return args


def _resolve_configs(
    args: argparse.Namespace,
) -> tuple[ModelConfig, OptimizerConfig, TrainingConfig]:
    """Apply CLI overrides to fresh preset configs and fill runtime defaults."""
    preset = deepcopy(EXPERIMENT_PRESETS[args.preset])
    model_config = preset["model_config"]
    optimizer_config = preset["optimizer_config"]
    training_config = preset["training_config"]

    args.dataset = getattr(args, "dataset", preset["dataset"])
    args.training_mode = getattr(args, "training_mode", preset["training_mode"])
    args.model = getattr(args, "model", Path(model_config.model_path))
    model_config.model_path = str(args.model.resolve())
    training_config.seed = getattr(args, "seed", training_config.seed)
    training_config.num_train_epochs = getattr(
        args, "epochs", training_config.num_train_epochs
    )
    training_config.per_device_train_batch_size = getattr(
        args, "batch_size", training_config.per_device_train_batch_size
    )
    training_config.per_device_eval_batch_size = getattr(
        args, "eval_batch_size", training_config.per_device_eval_batch_size
    )
    training_config.logging_steps = getattr(
        args, "logging_steps", training_config.logging_steps
    )
    optimizer_config.optim = getattr(args, "optim", optimizer_config.optim)
    optimizer_config.learning_rate = getattr(
        args, "learning_rate", optimizer_config.learning_rate
    )
    optimizer_config.weight_decay = getattr(
        args, "weight_decay", optimizer_config.weight_decay
    )
    return model_config, optimizer_config, training_config


def _build_training_arguments(
    run_dir: Path,
    optimizer_config: OptimizerConfig,
    training_config: TrainingConfig,
) -> TrainingArguments:
    return TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        num_train_epochs=training_config.num_train_epochs,
        per_device_train_batch_size=training_config.per_device_train_batch_size,
        per_device_eval_batch_size=training_config.per_device_eval_batch_size,
        optim=optimizer_config.optim,
        learning_rate=optimizer_config.learning_rate,
        weight_decay=optimizer_config.weight_decay,
        adam_beta1=optimizer_config.adam_beta1,
        adam_beta2=optimizer_config.adam_beta2,
        adam_epsilon=optimizer_config.adam_epsilon,
        seed=training_config.seed,
        eval_strategy=training_config.eval_strategy,
        load_best_model_at_end=training_config.load_best_model_at_end,
        metric_for_best_model=training_config.metric_for_best_model,
        greater_is_better=training_config.greater_is_better,
        save_strategy=training_config.save_strategy,
        save_total_limit=training_config.save_total_limit,
        save_only_model=training_config.save_only_model,
        logging_strategy=training_config.logging_strategy,
        logging_steps=training_config.logging_steps,
        logging_first_step=training_config.logging_first_step,
        logging_nan_inf_filter=training_config.logging_nan_inf_filter,
        report_to=training_config.report_to,
    )


def _build_callbacks(
    run_dir: Path,
    args: argparse.Namespace,
    model_config: ModelConfig,
    splits: DatasetDict,
    tokenizer,
    session_id: str,
) -> list[TrainerCallback]:
    experiment_config = {
        "preset": args.preset,
        "training_mode": args.training_mode,
        "model_config": asdict(model_config),
        "dataset_path": str(args.dataset.resolve()),
        "datasets": {
            name: {"rows": len(part), "fingerprint": part._fingerprint}
            for name, part in splits.items()
        },
        "preprocessing": {
            "add_special_tokens": True,
            "truncation": False,
            "padding": "longest",
            "padding_side": tokenizer.padding_side,
        },
    }
    return [
        ExperimentCallback(run_dir / "metadata.json", experiment_config),
        TrainingLogCallback(run_dir / "metrics.jsonl", session_id),
    ]


def _gpu_selector(args: TrainingArguments) -> str | None:
    if args.device.type != "cuda":
        return None
    import torch

    if torch.version.hip:
        return f"amd:{args.device.index or 0}"
    return f"nvidia:{torch.cuda.get_device_properties(args.device).uuid}"


def main() -> None:
    args = _parse_args()
    run_dir = args.run_dir.resolve()
    with log_errors(run_dir, "Training"):
        _train(args, run_dir)


def _train(args: argparse.Namespace, run_dir: Path) -> None:
    model_config, optimizer_config, training_config = _resolve_configs(args)

    set_seed(training_config.seed)
    dataset = Dataset.from_csv(str(args.dataset), encoding="utf-8")
    splits = split_dataset(dataset, seed=training_config.seed)

    tokenizer = build_tokenizer(model_config.model_path)
    model = MODEL_BUILDERS[args.training_mode](model_config)

    training_args = _build_training_arguments(
        run_dir, optimizer_config, training_config
    )
    session_id = uuid4().hex
    callbacks = _build_callbacks(
        run_dir, args, model_config, splits, tokenizer, session_id
    )
    if args.monitor:
        if training_args.world_size != 1 or training_args.n_gpu > 1:
            raise ValueError(
                "Monitoring currently requires one training process and at most one GPU"
            )
        config = MonitorConfig(
            sample_seconds=args.sample_seconds,
            model_steps=args.model_steps,
            gpu=args.monitor_gpu or _gpu_selector(training_args),
        )
        capture = monitoring(run_dir / "observations.sqlite", session_id, config)
    else:
        capture = nullcontext()

    with capture as publish:
        observer = TrainingObserver(publish, args.model_steps) if publish else None
        trainer = build_trainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=splits["train"],
            validation_dataset=splits["validation"],
            args=training_args,
            callbacks=callbacks,
            observer=observer,
        )
        try:
            trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        except BaseException as error:
            if observer:
                with preserve_error(error):
                    observer.event("train_error", trainer.state)
            raise


if __name__ == "__main__":
    main()
