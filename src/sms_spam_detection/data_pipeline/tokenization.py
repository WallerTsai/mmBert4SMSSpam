from transformers import AutoTokenizer


def build_tokenizer(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        padding_side="right",
    )
    return tokenizer
