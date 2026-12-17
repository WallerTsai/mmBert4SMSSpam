from argparse import Namespace
from collections.abc import Callable

import torch

from scripts.check_dataset import check_dataset
from scripts.check_model_forward import check_model_forward
from scripts.check_token_lengths import check_token_lengths
from scripts.load_dataset import get_longest_text, load_sms_dataset
from smslab.data_pipeline.splitting import split_dataset
from smslab.data_pipeline.tokenization import (
    build_tokenizer,
    tokenize_texts,
)
from smslab.modeling.config import ModelConfig


def run_check(
    args: Namespace,
    model_builder: Callable[[ModelConfig], torch.nn.Module],
    max_length: int,
) -> None:
    if args.check != "forward":
        check_dataset(args.dataset)
        print("PASS: CSV header contains text and label")

    tokenizer = build_tokenizer(str(args.model))
    if args.check == "forward":
        texts = [get_longest_text(args.dataset), "这是一条合成测试短信。"]
    else:
        dataset = load_sms_dataset(args.dataset)
        check_token_lengths(tokenizer, dataset, max_length)
        if args.check == "token-lengths":
            return

        splits = split_dataset(dataset, seed=args.seed)
        assert sum(len(part) for part in splits.values()) == len(dataset)
        for name, part in splits.items():
            print(f"{name}: {len(part)} rows")
        texts = splits["train"][:2]["text"]

    inputs = tokenize_texts(tokenizer, texts)

    torch.manual_seed(args.seed)
    model_config = ModelConfig(model_path=str(args.model), model_dtype=args.model_dtype)
    model = model_builder(model_config)
    check_model_forward(model, inputs)
