import json

from datasets import Dataset


def check_token_lengths(tokenizer, dataset: Dataset, max_length: int) -> None:
    longest = 0
    over_limit = 0
    for batch in dataset.iter(batch_size=1024):
        lengths = tokenizer(
            batch["text"],
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_length=True,
            return_attention_mask=False,
        )["length"]
        longest = max(longest, max(lengths))
        over_limit += sum(length > max_length for length in lengths)

    result = {
        "rows": len(dataset),
        "max_tokens_including_special_tokens": longest,
        "model_max_position_embeddings": max_length,
        "over_limit": over_limit,
    }
    print(json.dumps(result, indent=2))
    if over_limit:
        raise SystemExit(1)
