"""Check tokenization of the character-longest SMS without exposing its text."""

import argparse
import json
from pathlib import Path

from transformers import ModernBertConfig

from scripts.load_dataset import get_longest_text
from sms_spam_detection.data_pipeline.tokenization import (
    build_tokenizer,
    tokenize_texts,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "datasets" / "dataset_01.csv"
    )
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "mmbert-small")
    args = parser.parse_args()
    text = get_longest_text(args.dataset)
    config = ModernBertConfig.from_pretrained(args.model, local_files_only=True)
    tokenizer = build_tokenizer(str(args.model))
    encoded = tokenize_texts(
        tokenizer,
        [text],
        max_length=config.max_position_embeddings,
    )
    token_length = encoded["attention_mask"][0].sum().item()
    result = {
        "longest_text_characters": len(text),
        "longest_text_tokens_including_special_tokens": token_length,
        "model_max_position_embeddings": config.max_position_embeddings,
        "within_model_limit": token_length <= config.max_position_embeddings,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
