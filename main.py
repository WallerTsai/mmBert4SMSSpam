"""Configure and start a local mmBERT LoRA training run."""

import argparse
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from transformers import TrainerCallback, TrainingArguments, set_seed

from datasets import Dataset
from sms_spam_detection.data_pipeline.splitting import split_dataset
from sms_spam_detection.data_pipeline.tokenization import build_tokenizer
from sms_spam_detection.modeling import (
    ModelConfig,
    build_mmbert_sequence_classifier_for_lora_training,
)
from sms_spam_detection.training import build_trainer
from sms_spam_detection.training_callbacks import (
    ExperimentCallback,
    PerformanceCallback,
    TrainingLogCallback,
)

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "datasets" / "dataset_01.csv"
    )
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "mmbert-small")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--logging-steps", type=int, default=500)
    options = parser.parse_args()

    # Keep all experiment paths and training policy in this entry point.
    run_dir = options.run_dir.resolve()
    metadata_path = run_dir / "metadata.json"
    metrics_path = run_dir / "metrics.jsonl"
    performance_path = run_dir / "performance.jsonl"
    checkpoint_dir = run_dir / "checkpoints"
    if metadata_path.exists() and options.resume_from_checkpoint is None:
        parser.error(
            "Run metadata already exists; choose a new --run-dir or resume explicitly"
        )

    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        num_train_epochs=options.epochs,
        per_device_train_batch_size=options.batch_size,
        per_device_eval_batch_size=options.eval_batch_size,
        learning_rate=options.learning_rate,
        weight_decay=options.weight_decay,
        seed=options.seed,
        logging_strategy="steps",
        logging_steps=options.logging_steps,
        logging_first_step=True,
        logging_nan_inf_filter=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=None,
        save_only_model=False,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
    )
    set_seed(options.seed)
    dataset = Dataset.from_csv(str(options.dataset), encoding="utf-8")
    splits = split_dataset(dataset, seed=options.seed)
    tokenizer = build_tokenizer(str(options.model))
    model_config = ModelConfig(model_path=str(options.model))
    model = build_mmbert_sequence_classifier_for_lora_training(model_config)
    experiment_config = {
        "model": asdict(model_config),
        "dataset_path": str(options.dataset.resolve()),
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
    callbacks: list[TrainerCallback] = [
        ExperimentCallback(metadata_path, experiment_config),
        TrainingLogCallback(metrics_path, session_id),
        PerformanceCallback(performance_path, session_id),
    ]
    trainer = build_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=splits["train"],
        validation_dataset=splits["validation"],
        args=training_args,
        callbacks=callbacks,
    )
    checkpoint = options.resume_from_checkpoint
    trainer.train(
        resume_from_checkpoint=str(checkpoint) if checkpoint is not None else None
    )


if __name__ == "__main__":
    main()
