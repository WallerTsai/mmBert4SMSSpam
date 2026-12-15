from datasets import ClassLabel, Dataset, DatasetDict


def split_dataset(dataset: Dataset, seed: int = 1024) -> DatasetDict:
    dataset = dataset.cast_column(
        "label",
        ClassLabel(names=["normal", "spam"]),
    )

    train_holdout = dataset.train_test_split(
        test_size=0.2,
        stratify_by_column="label",
        seed=seed,
    )

    validation_test = train_holdout["test"].train_test_split(
        test_size=0.5,
        stratify_by_column="label",
        seed=seed,
    )

    return DatasetDict(
        {
            "train": train_holdout["train"],
            "validation": validation_test["train"],
            "test": validation_test["test"],
        }
    )
