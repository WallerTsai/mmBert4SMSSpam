from dataclasses import dataclass


@dataclass
class OptimizerConfig:
    # Use a TrainingArguments.optim identifier, not an optimizer class name.
    # Examples: adamw_torch_fused (fused AdamW), adamw_torch (AdamW), sgd.
    optim: str = "adamw_torch_fused"    # transformers.TrainingArguments default
    learning_rate: float = 5e-5         # transformers.TrainingArguments default
    weight_decay: float = 0.0	        # transformers.TrainingArguments default

    # Adam-specific settings; ignored by non-Adam optimizers such as SGD.
    adam_beta1: float = 0.9	            # transformers.TrainingArguments default
    adam_beta2: float = 0.999	        # transformers.TrainingArguments default
    adam_epsilon: float = 1e-8	        # transformers.TrainingArguments default
