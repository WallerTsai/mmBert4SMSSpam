from transformers import (
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from datasets import Dataset
from sms_spam_detection.data_pipeline.tokenization import tokenize_dataset


def build_trainer(
    model,
    tokenizer,
    train_dataset: Dataset,
    validation_dataset: Dataset,
    args: TrainingArguments,
    *,
    callbacks: list[TrainerCallback] | None = None,
) -> Trainer:
    """Build a Trainer from raw splits without starting training."""
    return Trainer(
        model=model,
        args=args,
        train_dataset=tokenize_dataset(train_dataset, tokenizer),
        eval_dataset=tokenize_dataset(validation_dataset, tokenizer),
        data_collator=DataCollatorWithPadding(
            tokenizer=tokenizer,
            return_tensors="pt",
        ),
        processing_class=tokenizer,
        callbacks=callbacks,
    )
