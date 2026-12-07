"""Prepare the CCS CSV without changing its source or inferring label meanings."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

FIELDS = ["text", "label", "multi"]
ROOT = Path(__file__).resolve().parents[1]


def _clean_dataset(source: Path, output: Path, review: Path) -> dict:
    if len({path.resolve() for path in (source, output, review)}) != 3:
        raise ValueError("Source, output, and review paths must be distinct")
    for destination in (output, review):
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite {destination}")

    with source.open("rb") as handle:
        source_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()

    groups: dict[str, list[tuple[int, list[str]]]] = {}
    review_rows: list[list] = []
    input_rows = 0
    stripped_text_rows = 0
    with source.open(encoding="gb18030", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        if next(reader, None) != FIELDS:
            raise ValueError("Expected CSV header: text,label,multi")
        for record, row in enumerate(reader, start=1):
            input_rows += 1
            if len(row) != len(FIELDS):
                raise ValueError(f"Invalid field count in source record {record}")
            text, label, multi = (value.strip() for value in row)
            stripped_text_rows += text != row[0]
            if label not in {"0", "1"}:
                raise ValueError(f"Unsupported label in source record {record}")
            if not text or not multi:
                reasons = []
                if not text:
                    reasons.append("blank_text")
                if not multi:
                    reasons.append("blank_multi")
                review_rows.append([record, ";".join(reasons), *row])
                continue
            groups.setdefault(text, []).append((record, row))

    cleaned_rows = 0
    duplicate_rows_removed = 0
    label_conflict_groups = 0
    multi_conflict_groups = 0
    label_counts: Counter[str] = Counter()
    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        for text, group in groups.items():
            first = group[0][1]
            label, multi = first[1].strip(), first[2].strip()
            label_conflict = any(row[1].strip() != label for _, row in group)
            multi_conflict = any(row[2].strip() != multi for _, row in group)
            if label_conflict or multi_conflict:
                label_conflict_groups += label_conflict
                multi_conflict_groups += multi_conflict
                reasons = []
                if label_conflict:
                    reasons.append("conflicting_label")
                if multi_conflict:
                    reasons.append("conflicting_multi")
                review_rows.extend(
                    [record, ";".join(reasons), *row] for record, row in group
                )
                continue
            writer.writerow([text, label, multi])
            cleaned_rows += 1
            duplicate_rows_removed += len(group) - 1
            label_counts[label] += 1

    with review.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_record", "reason", *FIELDS])
        writer.writerows(review_rows)

    assert input_rows == cleaned_rows + duplicate_rows_removed + len(review_rows)
    return {
        "source": str(source),
        "source_sha256": source_sha256,
        "output": str(output),
        "review": str(review),
        "output_encoding": "utf-8",
        "input_rows": input_rows,
        "stripped_text_rows": stripped_text_rows,
        "cleaned_rows": cleaned_rows,
        "duplicate_rows_removed": duplicate_rows_removed,
        "review_rows": len(review_rows),
        "label_conflict_groups": label_conflict_groups,
        "multi_conflict_groups": multi_conflict_groups,
        "review_reason_counts": dict(Counter(row[1] for row in review_rows)),
        "label_counts": dict(sorted(label_counts.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "datasets/CCS data_3.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/dataset_01.csv")
    parser.add_argument(
        "--review", type=Path, default=ROOT / "datasets/dataset_01_review.csv"
    )
    args = parser.parse_args()
    print(json.dumps(_clean_dataset(args.source, args.output, args.review), indent=2))


if __name__ == "__main__":
    main()
