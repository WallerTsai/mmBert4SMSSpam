from transformers import AutoTokenizer

from datasets import Dataset


def build_tokenizer(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        padding_side="right",
    )
    return tokenizer


def tokenize_texts(tokenizer, texts: list[str]):
    encoded = tokenizer(
        texts,
        add_special_tokens=True,
        truncation=False,
        padding=False,
        return_attention_mask=True,
    )

    return tokenizer.pad(
        encoded,
        padding=True,
        return_tensors="pt",
    )


def tokenize_dataset(dataset: Dataset, tokenizer) -> Dataset:
    return dataset.map(
        tokenizer,
        input_columns="text",
        batched=True,
        fn_kwargs={
            "add_special_tokens": True,
            "truncation": False,
            "padding": False,
            "return_attention_mask": True,
        },
        remove_columns=[name for name in dataset.column_names if name != "label"],
    )
