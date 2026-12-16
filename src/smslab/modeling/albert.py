from peft import PeftModel, get_peft_model
from transformers import AlbertForSequenceClassification

from .config import ModelConfig


def build_sequence_classifier(config: ModelConfig) -> AlbertForSequenceClassification:
    model = AlbertForSequenceClassification.from_pretrained(
        config.model_path, **config.pretrained_kwargs()
    )
    model.config.architectures = [type(model).__name__]
    return model


def build_head_only_classifier(config: ModelConfig) -> AlbertForSequenceClassification:
    model = build_sequence_classifier(config)
    model.albert.requires_grad_(False)
    model.albert.pooler.requires_grad_(True)
    return model


def build_lora_classifier(config: ModelConfig) -> PeftModel:
    model = build_sequence_classifier(config)
    adapter = config.lora_config(
        target_modules=["query", "key", "value"],
        modules_to_save=["pooler", "classifier"],
    )
    return get_peft_model(model, adapter)
