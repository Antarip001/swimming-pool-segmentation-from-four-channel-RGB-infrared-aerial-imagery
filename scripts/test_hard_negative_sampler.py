from pathlib import Path
from collections import Counter

import pandas as pd

from src.datasets.pool_dataset import (
    PoolSegmentationDataset,
    get_validation_transform,
)
from src.training.hard_negative_sampler import (
    create_hard_negative_sampler,
)


PROJECT_ROOT = Path.home() / "data_challenge"

FOLD_CSV = (
    PROJECT_ROOT
    / "data"
    / "splits"
    / "folds.csv"
)

LABELED_DIRECTORY = (
    PROJECT_ROOT
    / "incoming"
    / "basis"
    / "Data-Challenge - Basis"
    / "data"
    / "labeled"
)

IMAGE_DIRECTORY = LABELED_DIRECTORY / "imgs"
MASK_DIRECTORY = LABELED_DIRECTORY / "msks"

CONFIRMED_HARD_NEGATIVE_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "logs"
    / "fold0_manually_confirmed_hard_negatives.csv"
)

VALIDATION_FOLD = 0


def main() -> None:
    print("=" * 70)
    print("TESTING HARD-NEGATIVE SAMPLER")
    print("=" * 70)

    dataset = PoolSegmentationDataset(
        csv_path=FOLD_CSV,
        image_directory=IMAGE_DIRECTORY,
        mask_directory=MASK_DIRECTORY,
        fold=VALIDATION_FOLD,
        mode="train",
        transform=get_validation_transform(),
    )

    sampler, summary = (
        create_hard_negative_sampler(
            dataset=dataset,
            confirmed_hard_negative_csv=(
                CONFIRMED_HARD_NEGATIVE_CSV
            ),
            positive_fraction=0.50,
            hard_negative_fraction=0.05,
            random_seed=42,
        )
    )

    print("\nSampler summary:")

    for key, value in summary.items():
        print(f"{key}: {value}")

    confirmed_dataframe = pd.read_csv(
        CONFIRMED_HARD_NEGATIVE_CSV
    )

    confirmed_filenames = set(
        confirmed_dataframe["filename"]
        .astype(str)
        .tolist()
    )

    sampled_indices = list(iter(sampler))

    sampled_groups = []

    sampled_hard_negative_filenames = []

    for index in sampled_indices:
        row = dataset.dataframe.iloc[int(index)]

        filename = str(row["filename"])
        target = bool(row["target"])

        if target:
            sampled_groups.append("positive")

        elif filename in confirmed_filenames:
            sampled_groups.append(
                "hard_negative"
            )

            sampled_hard_negative_filenames.append(
                filename
            )

        else:
            sampled_groups.append(
                "ordinary_negative"
            )

    counts = Counter(sampled_groups)

    total_samples = len(sampled_indices)

    print("\nSampled epoch distribution:")

    for group in [
        "positive",
        "hard_negative",
        "ordinary_negative",
    ]:
        count = counts[group]

        percentage = (
            100.0 * count / total_samples
        )

        print(
            f"{group}: {count} "
            f"({percentage:.2f}%)"
        )

    unique_hard_negatives = len(
        set(sampled_hard_negative_filenames)
    )

    print(
        "\nUnique confirmed hard negatives sampled:",
        unique_hard_negatives,
    )

    print(
        "Total confirmed hard negatives available:",
        len(confirmed_filenames),
    )

    print(
        "\nHard-negative sampler test completed."
    )


if __name__ == "__main__":
    main()