from transformers import AutoTokenizer


def build_tokenizer(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        padding_side="right",
    )
    return tokenizer


def tokenize_texts(tokenizer, texts: list[str], max_length: int):
    if not texts:
        raise ValueError("Input batch must not be empty")

    for index, text in enumerate(texts):
        if not text.strip():
            raise ValueError(f"Text at batch index {index} is blank")

    encoded = tokenizer(
        texts,
        add_special_tokens=True,
        truncation=False,
        padding=False,
        return_attention_mask=True,
    )

    for index, token_ids in enumerate(encoded["input_ids"]):
        if len(token_ids) > max_length:
            raise ValueError(
                f"Text at batch index {index} has {len(token_ids)} tokens; "
                f"model limit is {max_length}"
            )

    return tokenizer.pad(
        encoded,
        padding=True,
        return_tensors="pt",
    )
