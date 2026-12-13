import argparse
from pathlib import Path

import torch
from transformers import ModernBertConfig

from scripts.check_dataset import check_dataset
from scripts.check_model_forward import check_model_forward
from scripts.check_token_lengths import check_token_lengths
from scripts.load_dataset import get_longest_text, load_sms_dataset
from sms_spam_detection.data_pipeline.splitting import split_dataset
from sms_spam_detection.data_pipeline.tokenization import (
    build_tokenizer,
    tokenize_texts,
)
from sms_spam_detection.modeling import (
    ModelConfig,
    build_mmbert_sequence_classifier_for_lora_training,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "datasets" / "dataset_01.csv"
    )
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "mmbert-small")
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument(
        "--check",
        nargs="?",
        choices=["dataset", "pipeline", "token-lengths", "forward"],
        const="pipeline",
        default="pipeline",
        help="Run all checks by default, or select an individual check.",
    )
    args = parser.parse_args()

    if args.check != "forward":
        check_dataset(args.dataset)
        print("PASS: CSV header contains text and label")
        if args.check == "dataset":
            return

    tokenizer = build_tokenizer(str(args.model))
    if args.check == "forward":
        texts = [get_longest_text(args.dataset), "这是一条合成测试短信。"]
    else:
        dataset = load_sms_dataset(args.dataset)
        config = ModernBertConfig.from_pretrained(args.model, local_files_only=True)
        check_token_lengths(tokenizer, dataset, config.max_position_embeddings)
        if args.check == "token-lengths":
            return

        splits = split_dataset(dataset, seed=args.seed)
        assert sum(len(part) for part in splits.values()) == len(dataset)
        for name, part in splits.items():
            print(f"{name}: {len(part)} rows")
        texts = splits["train"][:2]["text"]

    inputs = tokenize_texts(tokenizer, texts)

    torch.manual_seed(args.seed)
    model_config = ModelConfig(model_path=str(args.model))
    model = build_mmbert_sequence_classifier_for_lora_training(model_config)
    check_model_forward(model, inputs)


if __name__ == "__main__":
    main()
