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
        choices=["dataset", "pipeline", "token-lengths", "forward"],
        default="pipeline",
    )
    args = parser.parse_args()

    if args.check == "dataset":
        check_dataset(args.dataset)
        print("PASS: CSV header contains text and label")
        return

    if args.check == "pipeline":
        dataset = load_sms_dataset(args.dataset)
        splits = split_dataset(dataset, seed=args.seed)
        assert sum(len(part) for part in splits.values()) == len(dataset)
        for name, part in splits.items():
            print(f"{name}: {len(part)} rows")
        texts = splits["train"][:2]["text"]
    else:
        texts = [get_longest_text(args.dataset)]
        if args.check == "forward":
            texts.append("这是一条合成测试短信。")

    tokenizer = build_tokenizer(str(args.model))
    if args.check == "token-lengths":
        config = ModernBertConfig.from_pretrained(args.model, local_files_only=True)
        check_token_lengths(tokenizer, texts[0], config.max_position_embeddings)
        return

    inputs = tokenize_texts(tokenizer, texts)

    torch.manual_seed(args.seed)
    model_config = ModelConfig(model_path=str(args.model))
    model = build_mmbert_sequence_classifier_for_lora_training(model_config)
    check_model_forward(model, inputs)


if __name__ == "__main__":
    main()
