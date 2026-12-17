from dataclasses import dataclass, field
from typing import Literal

from peft import LoraConfig, TaskType

MODEL_DTYPES = {"fp32": "float32", "bf16": "bfloat16", "fp16": "float16"}


@dataclass
class ModelConfig:
    model_path: str
    model_dtype: str = "fp32"
    attn_implementation: str = "sdpa"
    id2label: dict[int, str] = field(default_factory=lambda: {0: "normal", 1: "spam"})
    label2id: dict[str, int] = field(default_factory=lambda: {"normal": 0, "spam": 1})
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    lora_bias: Literal["none", "all", "lora_only"] = "none"

    def pretrained_kwargs(self) -> dict:
        return {
            "local_files_only": True,
            "dtype": MODEL_DTYPES[self.model_dtype],
            "attn_implementation": self.attn_implementation,
            "num_labels": 2,
            "id2label": self.id2label,
            "label2id": self.label2id,
            "problem_type": "single_label_classification",
        }

    def lora_config(
        self, *, target_modules: list[str], modules_to_save: list[str]
    ) -> LoraConfig:
        return LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            bias=self.lora_bias,
            target_modules=target_modules,
            modules_to_save=modules_to_save,
        )
