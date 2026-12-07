"""Read a CSV dataset and return its longest text by character count."""

import csv
from pathlib import Path


def get_longest_text(dataset: Path, *, encoding: str = "utf-8") -> str:
    longest_text = ""
    with dataset.open(encoding=encoding, newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if reader.fieldnames is None or "text" not in reader.fieldnames:
            raise ValueError("Dataset must have a text column")
        for row in reader:
            text = row["text"]
            if text is None or not text.strip():
                raise ValueError("Dataset contains missing or blank text")
            if len(text) > len(longest_text):
                longest_text = text

    if not longest_text:
        raise ValueError("Dataset contains no records")
    return longest_text
