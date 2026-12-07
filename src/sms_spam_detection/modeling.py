from peft import LoraConfig, TaskType, get_peft_model
from transformers import ModernBertForSequenceClassification


def build_mmbert(model_path: str):
    model = ModernBertForSequenceClassification.from_pretrained(
        model_path,
        local_files_only=True,
        attn_implementation="sdpa",
        num_labels=2,
        problem_type="single_label_classification",
        classifier_pooling="mean",
    )
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["attn.Wqkv"],
        bias="none",
        modules_to_save=["head", "classifier"],
    )

    model = get_peft_model(model, lora_config)
    return model
