import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from sklearn import metrics
from transformers import (
    DataCollatorWithPadding,
    ModernBertConfig,
    ModernBertForSequenceClassification,
    Trainer,
    TrainerState,
    TrainingArguments,
)
from transformers.trainer_utils import PredictionOutput, get_last_checkpoint

from datasets import Dataset
from sms_spam_detection.data_pipeline.splitting import split_dataset
from sms_spam_detection.data_pipeline.tokenization import (
    build_tokenizer,
    tokenize_dataset,
)


def _best_checkpoint(run_dir: Path) -> Path:
    checkpoints = run_dir / "checkpoints"
    latest = get_last_checkpoint(str(checkpoints))
    if latest is None:
        raise FileNotFoundError(f"No checkpoints in {checkpoints}")
    state = TrainerState.load_from_json(str(Path(latest) / "trainer_state.json"))
    if state.best_global_step is None:
        raise ValueError("Trainer did not record a best checkpoint")
    return checkpoints / f"checkpoint-{state.best_global_step}"


def load_model(
    checkpoint: Path, *, model_path: str, attn_implementation: str
) -> ModernBertForSequenceClassification | PeftModel:
    """Restore a full classifier or the saved adapter and classification head."""
    config = ModernBertConfig.from_pretrained(checkpoint, local_files_only=True)
    if config.id2label != {0: "normal", 1: "spam"}:
        raise ValueError("Expected checkpoint labels 0=normal and 1=spam")

    adapter = (checkpoint / "adapter_config.json").is_file()
    source = model_path if adapter else checkpoint
    model = ModernBertForSequenceClassification.from_pretrained(
        source,
        config=config,
        attn_implementation=attn_implementation,
        local_files_only=True,
    )
    if adapter:
        return PeftModel.from_pretrained(model, checkpoint, local_files_only=True)
    return model


def compute_metrics(prediction: PredictionOutput) -> dict[str, int | float]:
    """Treat spam as positive and integrate the PR curve by the trapezoidal rule."""
    labels = prediction.label_ids
    logits = prediction.predictions
    predicted = logits.argmax(axis=1)
    tn, fp, fn, tp = (
        metrics.confusion_matrix(labels, predicted, labels=[0, 1]).ravel().tolist()
    )
    if not (tn + fp) or not (tp + fn):
        raise ValueError("Both normal and spam examples are required for test AUC")

    scores = torch.from_numpy(logits).softmax(dim=1, dtype=torch.float64)[:, 1].numpy()
    curve_precision, curve_recall, _ = metrics.precision_recall_curve(labels, scores)
    precision, recall, f1, _ = metrics.precision_recall_fscore_support(
        labels, predicted, labels=[0, 1], average=None, zero_division=0
    )
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": metrics.accuracy_score(labels, predicted),
        "precision": precision[1],
        "recall": recall[1],
        "f1": f1[1],
        "fpr": fp / (tn + fp),
        "fnr": fn / (tp + fn),
        "roc_auc": metrics.roc_auc_score(labels, scores),
        "pr_auc": metrics.auc(curve_recall, curve_precision),
        "mcc": metrics.matthews_corrcoef(labels, predicted),
        "macro_f1": f1.mean(),
    }


def evaluate(run_dir: Path) -> dict[str, int | float]:
    """Evaluate the checkpoint selected by validation loss on the original test split."""
    checkpoint = _best_checkpoint(run_dir)
    with (run_dir / "metadata.json").open(encoding="utf-8") as metadata:
        experiment = json.load(metadata)["experiment"]
    with (run_dir / "metrics.jsonl").open(encoding="utf-8") as log:
        training_args = json.loads(log.readline())["training_args"]

    dataset = Dataset.from_csv(experiment["dataset_path"], encoding="utf-8")
    test = split_dataset(dataset, seed=training_args["seed"])["test"]
    if test._fingerprint != experiment["datasets"]["test"]["fingerprint"]:
        raise ValueError("Test split does not match the recorded experiment")

    tokenizer = build_tokenizer(str(checkpoint))
    model_config = experiment["model_config"]
    model = load_model(
        checkpoint,
        model_path=model_config["model_path"],
        attn_implementation=model_config["attn_implementation"],
    )
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(run_dir),
            per_device_eval_batch_size=training_args["per_device_eval_batch_size"],
            report_to="none",
        ),
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    output = trainer.predict(tokenize_dataset(test, tokenizer))
    results = compute_metrics(output)
    results["loss"] = output.metrics["test_loss"]
    return {f"test_{name}": value for name, value in results.items()}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained SMS classifier on its test split."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    results = evaluate(args.run_dir)
    output = args.run_dir / "evaluation.json"
    output.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(output)


if __name__ == "__main__":
    main()
