"""Check classifier forward output without training or exposing dataset text."""

import torch


def check_model_forward(model, inputs) -> None:
    model.eval()
    with torch.inference_mode():
        outputs = model(**inputs)
    logits = outputs.logits
    assert logits.shape == (inputs["input_ids"].shape[0], 2), "Unexpected output shape"
    assert torch.isfinite(logits).all(), "Classifier output contains non-finite values"

    print("input_ids shape:", inputs["input_ids"].shape)
    print("logits shape:", logits.shape)
    print("PASS: forward output has the expected shape and finite values")
