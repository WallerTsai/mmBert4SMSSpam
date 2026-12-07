from dataclasses import dataclass, field

from peft import LoraConfig, TaskType, get_peft_model
from transformers import ModernBertForSequenceClassification


@dataclass
class ModelConfig:
    model_path: str
    attn_implementation: str = "sdpa"
    classifier_pooling: str = "mean"
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    id2label: dict[int, str] = field(default_factory=lambda: {0: "normal", 1: "spam"})
    label2id: dict[str, int] = field(default_factory=lambda: {"normal": 0, "spam": 1})


def build_mmbert(config: ModelConfig):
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
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=["attn.Wqkv"],
        bias="none",
        modules_to_save=["head", "classifier"],
    )

    model = get_peft_model(model, lora_config)
    return model
