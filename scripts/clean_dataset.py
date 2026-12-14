import argparse
import csv
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
HAN_PREFIXES = ("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH")


def load_ccs(path: Path):
    with path.open(encoding="gb18030", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if reader.fieldnames != ["text", "label", "multi"]:
            raise ValueError("Expected CSV header: text,label,multi")
        for number, row in enumerate(reader, 1):
            if None in row or None in row.values():
                raise ValueError(f"Invalid field count in record {number}")
            yield row


def load_openshield(path: Path):
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            row = json.loads(line)
            if row["lang"] != "zh" or type(row["label"]) is not int:
                raise ValueError(f"Invalid language or label in record {number}")
            yield row


def clean_dataset(rows, *, ccs: bool):
    groups = defaultdict(list)
    review = []
    cleaned = []
    duplicates = 0
    for number, row in enumerate(rows, 1):
        text = row["text"].strip()
        label = str(row["label"]).strip()
        if label not in {"0", "1"}:
            raise ValueError(f"Invalid label in record {number}")
        reasons = []
        if not text:
            reasons.append("blank_text")
        elif not ccs and not any(
            unicodedata.name(c, "").startswith(HAN_PREFIXES) for c in text
        ):
            reasons.append("no_han")
        if ccs and not row["multi"].strip():
            reasons.append("blank_multi")
        if reasons:
            review.append((number, ";".join(reasons), row))
        else:
            groups[text].append((number, row))

    for text, group in groups.items():
        labels = {str(row["label"]).strip() for _, row in group}
        reasons = []
        if len(labels) > 1:
            reasons.append("conflicting_label")
        if ccs and len({row["multi"].strip() for _, row in group}) > 1:
            reasons.append("conflicting_multi")
        if reasons:
            review.extend((number, ";".join(reasons), row) for number, row in group)
            continue
        record = {"text": text, "label": labels.pop()}
        if ccs:
            record["multi"] = group[0][1]["multi"].strip()
        cleaned.append(record)
        duplicates += len(group) - 1
    return cleaned, review, duplicates


def save_dataset(path: Path, fields: list[str], rows) -> None:
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["ccs", "openshield"])
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()

    ccs = args.dataset == "ccs"
    name = "dataset_01" if ccs else "dataset_02"
    source = args.source or DATASETS / ("CCS data_3.csv" if ccs else "chinese.jsonl")
    output = args.output or DATASETS / f"{name}.csv"
    review = args.review or DATASETS / f"{name}_review.csv"
    if output.resolve() == review.resolve():
        raise ValueError("Output and review paths must be distinct")
    for path in (output, review):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")

    rows = load_ccs(source) if ccs else load_openshield(source)
    cleaned, rejected, duplicates = clean_dataset(rows, ccs=ccs)
    fields = ["text", "label", "multi"] if ccs else ["text", "label"]
    save_dataset(output, fields, cleaned)
    review_fields = fields if ccs else ["id", "lang", "text", "label"]
    save_dataset(
        review,
        ["source_record", "reason", *review_fields],
        (
            {**row, "source_record": number, "reason": reason}
            for number, reason, row in rejected
        ),
    )
    with source.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    print(
        json.dumps(
            {
                "source_sha256": digest,
                "input_rows": len(cleaned) + len(rejected) + duplicates,
                "cleaned_rows": len(cleaned),
                "review_rows": len(rejected),
                "duplicate_rows_removed": duplicates,
                "label_counts": Counter(row["label"] for row in cleaned),
                "review_reason_counts": Counter(reason for _, reason, _ in rejected),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
