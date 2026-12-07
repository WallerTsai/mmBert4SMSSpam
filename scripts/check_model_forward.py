"""Check classifier forward output without training or exposing dataset text."""

import argparse
from pathlib import Path

import torch

from scripts.load_dataset import get_longest_text
from sms_spam_detection.data_pipeline.tokenization import (
    build_tokenizer,
    tokenize_texts,
)
from sms_spam_detection.modeling import build_mmbert

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "datasets" / "dataset_01.csv"
    )
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "mmbert-small")
    args = parser.parse_args()

    texts = [
        get_longest_text(args.dataset),
        "这是一条合成测试短信。",
    ]
    tokenizer = build_tokenizer(str(args.model))
    model = build_mmbert(str(args.model))
    model.eval()

    inputs = tokenize_texts(
        tokenizer,
        texts,
        max_length=model.config.max_position_embeddings,
    )

    with torch.inference_mode():
        outputs = model(**inputs)

    logits = outputs.logits
    assert logits.shape == (len(texts), 2), "Unexpected classifier output shape"
    assert torch.isfinite(logits).all(), "Classifier output contains non-finite values"

    print("input_ids shape:", inputs["input_ids"].shape)
    print("logits shape:", logits.shape)
    print("PASS: forward output has the expected shape and finite values")


if __name__ == "__main__":
    main()
