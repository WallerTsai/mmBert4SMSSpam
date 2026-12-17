import argparse
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from torch.nn import Module
from transformers import AutoConfig, TrainerCallback, TrainingArguments, set_seed

from datasets import Dataset, DatasetDict
from smslab.callback import (
    ExperimentCallback,
    TrainingLogCallback,
)
from smslab.data_pipeline.splitting import split_dataset
from smslab.data_pipeline.tokenization import build_tokenizer
from smslab.error_log import log_errors, preserve_error
from smslab.modeling import albert, bert, mmbert
from smslab.modeling.config import MODEL_DTYPES, ModelConfig
from smslab.monitoring.config import MonitorConfig
from smslab.monitoring.monitor import monitoring
from smslab.monitoring.trainer import TrainingObserver
from smslab.optimizing import OptimizerConfig
from smslab.training import TrainingConfig, build_trainer


def _add_input_args(parser: argparse.ArgumentParser, *, require_model: bool) -> None:
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to a cleaned UTF-8 CSV with text and label columns.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=require_model,
        help="Path to the local model and tokenizer directory.",
    )
    parser.add_argument(
        "--model-dtype",
        choices=MODEL_DTYPES,
        default=ModelConfig.model_dtype,
        help="Model parameter dtype (default: %(default)s).",
    )


def _add_check_args(parser: argparse.ArgumentParser) -> None:
    _add_input_args(parser, require_model=False)
    parser.add_argument(
        "check",
        nargs="?",
        choices=["pipeline", "dataset", "token-lengths", "forward"],
        default="pipeline",
        help="Run all checks (pipeline), check CSV columns, scan token lengths, or test a model forward pass.",
    )
    parser.add_argument(
        "--seed", type=int, default=1024, help="Split and initialization seed."
    )


def _add_train_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Directory for logs and checkpoints.",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        default=False,
        help="Evaluate the best checkpoint on the test split after successful training.",
    )
    _add_input_args(parser, require_model=True)
    parser.add_argument(
        "--training-mode",
        required=True,
        choices=["head-only", "lora", "full"],
        help="Train the classification head, LoRA plus the head, or all parameters.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Resume with the original run directory and training mode.",
    )
    training = parser.add_argument_group("training overrides")
    training.add_argument(
        "--seed", type=int, help="Seed for splitting, initialization and training."
    )
    training.add_argument("--epochs", type=float, help="Number of training epochs.")
    training.add_argument(
        "--batch-size", type=int, help="Training examples per device."
    )
    training.add_argument(
        "--eval-batch-size", type=int, help="Evaluation examples per device."
    )
    training.add_argument("--learning-rate", type=float, help="Initial learning rate.")
    training.add_argument("--weight-decay", type=float, help="Optimizer weight decay.")
    training.add_argument("--optim", help="TrainingArguments.optim identifier.")
    training.add_argument(
        "--mixed-precision",
        choices=["no", "bf16", "fp16"],
        default="no",
        help="Automatic mixed precision (default: %(default)s).",
    )
    training.add_argument(
        "--logging-steps", type=int, help="Log metrics every N optimizer steps."
    )

    monitor = parser.add_argument_group("monitoring")
    monitor.add_argument(
        "--monitor",
        action="store_true",
        default=False,
        help="Record step, model and hardware metrics in observations.sqlite.",
    )
    monitor.add_argument(
        "--sample-seconds",
        type=float,
        default=0.5,
        help="Hardware sampling interval in seconds (default: %(default)s).",
    )
    monitor.add_argument(
        "--model-steps",
        type=int,
        default=50,
        help="Sample updates every N steps (default: %(default)s, 0 disables model statistics).",
    )
    monitor.add_argument(
        "--monitor-gpu",
        default=None,
        help="Override GPU selection with nvidia:UUID, nvidia:INDEX or amd:INDEX (physical indices).",
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    cli = argparse.ArgumentParser(description="Chinese SMS spam classification")
    commands = cli.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "check",
        help="Run the full pipeline or one check.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_check_args(check)

    # Omitted training overrides keep the defaults in the configuration classes.
    train = commands.add_parser(
        "train",
        help="Train a classifier.",
        argument_default=argparse.SUPPRESS,
        allow_abbrev=False,
    )
    _add_train_args(train)

    evaluation = commands.add_parser(
        "eval", help="Evaluate the best checkpoint on the test split."
    )
    evaluation.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Existing experiment directory. Results are written to evaluation.json.",
    )

    args = cli.parse_args(argv)
    if (
        args.command == "train"
        and args.resume_from_checkpoint is None
        and (args.run_dir / "metadata.json").exists()
    ):
        train.error(
            "Run metadata already exists; choose a new --run-dir or resume explicitly"
        )
    if args.command == "check" and args.check != "dataset" and args.model is None:
        check.error("--model is required except for check dataset")
    return args


def _resolve_configs(
    args: argparse.Namespace,
) -> tuple[ModelConfig, OptimizerConfig, TrainingConfig]:
    """Apply CLI overrides to fresh experiment configs."""
    model_config = ModelConfig(
        model_path=str(args.model.resolve()), model_dtype=args.model_dtype
    )
    optimizer_config = OptimizerConfig()
    training_config = TrainingConfig()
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
    mixed_precision: str,
) -> TrainingArguments:
    args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        bf16=mixed_precision == "bf16",
        fp16=mixed_precision == "fp16",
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
    # TrainingArguments otherwise inherits ACCELERATE_MIXED_PRECISION for "no".
    args.mixed_precision = mixed_precision
    return args


def _build_callbacks(
    run_dir: Path,
    args: argparse.Namespace,
    model_config: ModelConfig,
    splits: DatasetDict,
    tokenizer,
    session_id: str,
) -> list[TrainerCallback]:
    experiment_config = {
        "training_mode": args.training_mode,
        "mixed_precision": args.mixed_precision,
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
    if args.command == "eval":
        from smslab.evaluation import evaluate_and_save

        evaluate_and_save(args.run_dir.resolve())
        return
    if args.command == "check" and args.check == "dataset":
        from scripts.check_dataset import check_dataset

        check_dataset(args.dataset)
        print("PASS: CSV header contains text and label")
        return

    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    match config.model_type:
        case "modernbert":
            architecture = mmbert
        case "bert":
            architecture = bert
        case "albert":
            architecture = albert
        case _:
            raise ValueError(f"Unsupported model type: {config.model_type}")

    if args.command == "check":
        from scripts.main import run_check

        run_check(
            args, architecture.build_lora_classifier, config.max_position_embeddings
        )
        return

    match args.training_mode:
        case "head-only":
            model_builder = architecture.build_head_only_classifier
        case "lora":
            model_builder = architecture.build_lora_classifier
        case "full":
            model_builder = architecture.build_sequence_classifier

    run_dir = args.run_dir.resolve()
    with log_errors(run_dir, "Training"):
        _train(args, run_dir, model_builder)
    if args.eval:
        from smslab.evaluation import evaluate_and_save

        evaluate_and_save(run_dir)


def _train(
    args: argparse.Namespace,
    run_dir: Path,
    model_builder: Callable[[ModelConfig], Module],
) -> None:
    model_config, optimizer_config, training_config = _resolve_configs(args)

    set_seed(training_config.seed)
    dataset = Dataset.from_csv(str(args.dataset), encoding="utf-8")
    splits = split_dataset(dataset, seed=training_config.seed)

    tokenizer = build_tokenizer(model_config.model_path)
    model = model_builder(model_config)

    training_args = _build_training_arguments(
        run_dir, optimizer_config, training_config, args.mixed_precision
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
