import argparse
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from transformers import TrainingArguments, set_seed

from datasets import Dataset
from sms_spam_detection.data_pipeline.splitting import split_dataset
from sms_spam_detection.data_pipeline.tokenization import build_tokenizer
from sms_spam_detection.modeling import (
    ModelConfig,
    build_mmbert_sequence_classifier_for_head_only_training,
    build_mmbert_sequence_classifier_for_lora_training,
)
from sms_spam_detection.optimizing import OptimizerConfig
from sms_spam_detection.training import TrainingConfig, build_trainer
from sms_spam_detection.training_callbacks import (
    ExperimentCallback,
    PerformanceCallback,
    TrainingLogCallback,
)

MODEL_BUILDERS = {
    "head-only": build_mmbert_sequence_classifier_for_head_only_training,
    "lora": build_mmbert_sequence_classifier_for_lora_training,
}


def main() -> None:
    optimizer_config = OptimizerConfig()
    training_config = TrainingConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Cleaned UTF-8 CSV with text and label columns (0=normal, 1=spam).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Local directory containing the model and tokenizer files.",
    )
    parser.add_argument(
        "--training-mode",
        choices=MODEL_BUILDERS,
        required=True,
        help="Train only the full classification head, or LoRA plus the full head.",
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--resume-from-checkpoint",
        help="Resume with the original run directory and training mode.",
    )
    parser.add_argument("--seed", type=int, default=training_config.seed)
    parser.add_argument("--epochs", type=float, default=training_config.num_train_epochs)
    parser.add_argument(
        "--batch-size", type=int, default=training_config.per_device_train_batch_size
    )
    parser.add_argument(
        "--eval-batch-size", type=int, default=training_config.per_device_eval_batch_size
    )
    parser.add_argument(
        "--learning-rate", type=float, default=optimizer_config.learning_rate
    )
    parser.add_argument(
        "--weight-decay", type=float, default=optimizer_config.weight_decay
    )
    parser.add_argument(
        "--logging-steps", type=int, default=training_config.logging_steps
    )
    args = parser.parse_args()
    training_config.seed = args.seed
    training_config.num_train_epochs = args.epochs
    training_config.per_device_train_batch_size = args.batch_size
    training_config.per_device_eval_batch_size = args.eval_batch_size
    training_config.logging_steps = args.logging_steps
    optimizer_config.learning_rate = args.learning_rate
    optimizer_config.weight_decay = args.weight_decay

    run_dir = args.run_dir.resolve()
    metadata_path = run_dir / "metadata.json"
    if metadata_path.exists() and args.resume_from_checkpoint is None:
        parser.error(
            "Run metadata already exists; choose a new --run-dir or resume explicitly"
        )

    set_seed(training_config.seed)
    dataset = Dataset.from_csv(str(args.dataset), encoding="utf-8")
    splits = split_dataset(dataset, seed=training_config.seed)
    model_config = ModelConfig(model_path=str(args.model.resolve()))
    tokenizer = build_tokenizer(model_config.model_path)
    model = MODEL_BUILDERS[args.training_mode](model_config)

    training_args = TrainingArguments(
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
    experiment_config = {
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
    session_id = uuid4().hex
    trainer = build_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=splits["train"],
        validation_dataset=splits["validation"],
        args=training_args,
        callbacks=[
            ExperimentCallback(metadata_path, experiment_config),
            TrainingLogCallback(run_dir / "metrics.jsonl", session_id),
            PerformanceCallback(run_dir / "performance.jsonl", session_id),
        ],
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)


if __name__ == "__main__":
    main()
