from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.datasets.pool_dataset import (
    PoolSegmentationDataset,
    get_training_transform,
    get_validation_transform,
)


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
BATCH_SIZE = 4


def inspect_batch(name: str, batch: dict) -> None:
    images = batch["image"]
    masks = batch["mask"]
    targets = batch["target"]
    filenames = batch["filename"]

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    print("Image batch shape:", tuple(images.shape))
    print("Mask batch shape:", tuple(masks.shape))
    print("Target batch shape:", tuple(targets.shape))

    print("Image dtype:", images.dtype)
    print("Mask dtype:", masks.dtype)

    print("Image minimum:", images.min().item())
    print("Image maximum:", images.max().item())

    print("Mask unique values:", torch.unique(masks).tolist())
    print("Positive pixels in batch:", int(masks.sum().item()))

    print("Targets:", targets.tolist())
    print("Filenames:")

    for filename in filenames:
        print("  ", filename)


def main():
    print("=" * 70)
    print("TESTING PYTORCH DATASET")
    print("=" * 70)

    train_dataset = PoolSegmentationDataset(
        csv_path=FOLD_CSV,
        image_directory=IMAGE_DIRECTORY,
        mask_directory=MASK_DIRECTORY,
        fold=VALIDATION_FOLD,
        mode="train",
        transform=get_training_transform(),
    )

    validation_dataset = PoolSegmentationDataset(
        csv_path=FOLD_CSV,
        image_directory=IMAGE_DIRECTORY,
        mask_directory=MASK_DIRECTORY,
        fold=VALIDATION_FOLD,
        mode="validation",
        transform=get_validation_transform(),
    )

    print("\nTraining samples:", len(train_dataset))
    print("Validation samples:", len(validation_dataset))
    print(
        "Total samples:",
        len(train_dataset) + len(validation_dataset),
    )

    train_positive_count = int(
        train_dataset.dataframe["target"].sum()
    )

    validation_positive_count = int(
        validation_dataset.dataframe["target"].sum()
    )

    print("\nTraining positive images:", train_positive_count)
    print(
        "Validation positive images:",
        validation_positive_count,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )

    train_batch = next(iter(train_loader))
    validation_batch = next(iter(validation_loader))

    inspect_batch(
        name="TRAINING BATCH",
        batch=train_batch,
    )

    inspect_batch(
        name="VALIDATION BATCH",
        batch=validation_batch,
    )

    print("\nDataset loader test completed successfully.")


if __name__ == "__main__":
    main()
