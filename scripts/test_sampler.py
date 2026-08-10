from pathlib import Path

from torch.utils.data import DataLoader

from src.datasets.pool_dataset import (
    PoolSegmentationDataset,
    get_training_transform,
)
from src.training.sampler import create_balanced_sampler


PROJECT_ROOT = Path.home() / "data_challenge"

FOLD_CSV = PROJECT_ROOT / "data" / "splits" / "folds.csv"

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

VALIDATION_FOLD = 0
BATCH_SIZE = 8
NUMBER_OF_BATCHES_TO_TEST = 100


def main():
    print("=" * 70)
    print("TESTING BALANCED SAMPLER")
    print("=" * 70)

    train_dataset = PoolSegmentationDataset(
        csv_path=FOLD_CSV,
        image_directory=IMAGE_DIRECTORY,
        mask_directory=MASK_DIRECTORY,
        fold=VALIDATION_FOLD,
        mode="train",
        transform=get_training_transform(),
    )

    sampler = create_balanced_sampler(train_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )

    positive_samples = 0
    negative_samples = 0
    processed_batches = 0

    for batch in train_loader:
        targets = batch["target"]

        positive_samples += int((targets == 1).sum().item())
        negative_samples += int((targets == 0).sum().item())

        processed_batches += 1

        if processed_batches >= NUMBER_OF_BATCHES_TO_TEST:
            break

    total_samples = positive_samples + negative_samples

    positive_percentage = (
        positive_samples / total_samples * 100
    )

    print("\nSampler test results:")
    print("Processed batches:", processed_batches)
    print("Processed samples:", total_samples)
    print("Positive samples:", positive_samples)
    print("Negative samples:", negative_samples)
    print(
        "Positive percentage:",
        round(positive_percentage, 2),
    )

    if 40.0 <= positive_percentage <= 60.0:
        print("\nBalanced sampler test completed successfully.")
    else:
        raise RuntimeError(
            "Sampler is not producing a sufficiently "
            "balanced distribution."
        )


if __name__ == "__main__":
    main()
