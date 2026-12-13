from dataclasses import dataclass

from transformers import (
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from datasets import Dataset
from sms_spam_detection.data_pipeline.tokenization import tokenize_dataset
from sms_spam_detection.monitoring.trainer import ObservedTrainer, TrainingObserver


@dataclass
class TrainingConfig:
    # Training and reproducibility
    seed: int = 1024
    num_train_epochs: float = 3.0  # transformers.TrainingArguments default
    per_device_train_batch_size: int = 8  # transformers.TrainingArguments default
    per_device_eval_batch_size: int = 8  # transformers.TrainingArguments default

    # Validation and model selection
    eval_strategy: str = "epoch"
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False

    # Checkpoint persistence
    save_strategy: str = "epoch"
    save_total_limit: int | None = None  # transformers.TrainingArguments default
    save_only_model: bool = False  # transformers.TrainingArguments default

    # Logging
    logging_strategy: str = "steps"  # transformers.TrainingArguments default
    logging_steps: int = 500  # transformers.TrainingArguments default
    logging_first_step: bool = True
    logging_nan_inf_filter: bool = False
    report_to: str = "none"  # transformers.TrainingArguments default


def build_trainer(
    model,
    tokenizer,
    train_dataset: Dataset,
    validation_dataset: Dataset,
    args: TrainingArguments,
    *,
    callbacks: list[TrainerCallback] | None = None,
    observer: TrainingObserver | None = None,
) -> Trainer:
    """Build a Trainer from raw splits without starting training."""
    train_dataset = tokenize_dataset(train_dataset, tokenizer)
    eval_dataset = tokenize_dataset(validation_dataset, tokenizer)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")

    if observer is None:
        return Trainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=collator,
            processing_class=tokenizer,
            callbacks=callbacks,
        )
    else:
        return ObservedTrainer(
            observer=observer,
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=collator,
            processing_class=tokenizer,
            callbacks=callbacks,
        )
