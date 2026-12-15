from dataclasses import dataclass, field
from typing import Literal

from peft import LoraConfig, TaskType, get_peft_model
from transformers import ModernBertForSequenceClassification


@dataclass
class ModelConfig:
    # Backbone loading
    model_path: str
    attn_implementation: str = "sdpa"

    # Classification
    classifier_pooling: str = "mean"
    id2label: dict[int, str] = field(default_factory=lambda: {0: "normal", 1: "spam"})
    label2id: dict[str, int] = field(default_factory=lambda: {"normal": 0, "spam": 1})

    # LoRA adaptation
    lora_target_modules: list[str] = field(default_factory=lambda: ["attn.Wqkv"])
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    lora_bias: Literal["none", "all", "lora_only"] = "none"


def build_mmbert_sequence_classifier(config: ModelConfig):
    """Load the local pretrained sequence classifier without LoRA."""
    model = ModernBertForSequenceClassification.from_pretrained(
        config.model_path,
        local_files_only=True,
        attn_implementation=config.attn_implementation,
        num_labels=2,
        id2label=config.id2label,
        label2id=config.label2id,
        problem_type="single_label_classification",
        classifier_pooling=config.classifier_pooling,
    )
    model.config.architectures = [model.__class__.__name__]
    return model


def build_mmbert_sequence_classifier_for_head_only_training(config: ModelConfig):
    """Build a classifier with only head and classifier parameters trainable."""
    model = build_mmbert_sequence_classifier(config)
    model.requires_grad_(False)
    model.head.requires_grad_(True)
    model.classifier.requires_grad_(True)
    return model


def build_mmbert_sequence_classifier_for_lora_training(config: ModelConfig):
    """Build the sequence classifier with LoRA and a trainable full head."""
    model = build_mmbert_sequence_classifier(config)
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.lora_target_modules,
        bias=config.lora_bias,
        modules_to_save=["head", "classifier"],
    )

    model = get_peft_model(model, lora_config)
    return model
