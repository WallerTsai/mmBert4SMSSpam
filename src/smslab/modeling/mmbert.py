from peft import PeftModel, get_peft_model
from transformers import ModernBertForSequenceClassification

from .config import ModelConfig


def build_sequence_classifier(
    config: ModelConfig,
) -> ModernBertForSequenceClassification:
    model = ModernBertForSequenceClassification.from_pretrained(
        config.model_path, classifier_pooling="mean", **config.pretrained_kwargs()
    )
    model.config.architectures = [type(model).__name__]
    return model


def build_head_only_classifier(
    config: ModelConfig,
) -> ModernBertForSequenceClassification:
    model = build_sequence_classifier(config)
    model.base_model.requires_grad_(False)
    return model


def build_lora_classifier(config: ModelConfig) -> PeftModel:
    model = build_sequence_classifier(config)
    adapter = config.lora_config(
        target_modules=["attn.Wqkv"], modules_to_save=["head", "classifier"]
    )
    return get_peft_model(model, adapter)
