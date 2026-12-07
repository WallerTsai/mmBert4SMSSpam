"""Check tokenization of the character-longest SMS without exposing its text."""

import json

from sms_spam_detection.data_pipeline.tokenization import (
    tokenize_texts,
)


def check_token_lengths(tokenizer, text: str, max_length: int) -> None:
    encoded = tokenize_texts(tokenizer, [text])
    token_length = len(encoded["input_ids"][0])
    result = {
        "longest_text_characters": len(text),
        "longest_text_tokens_including_special_tokens": token_length,
        "model_max_position_embeddings": max_length,
        "within_model_limit": token_length <= max_length,
    }
    print(json.dumps(result, indent=2))
    if not result["within_model_limit"]:
        raise SystemExit(1)
