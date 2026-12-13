import csv
from pathlib import Path


def check_dataset(path: Path) -> None:
    """Check that the CSV header includes text and label."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle, strict=True), [])
    missing = {"text", "label"}.difference(header)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
