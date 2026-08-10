from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.datasets.pool_dataset import (
    get_validation_transform,
)
from src.datasets.unlabeled_dataset import (
    UnlabeledPoolDataset,
)


PROJECT_ROOT = Path.home() / "data_challenge"

UNLABELED_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "unlabeled"
)

UNLABELED_CSV = (
    UNLABELED_DIRECTORY
    / "unlabeled_image_info_studis.csv"
)

IMAGE_DIRECTORY = (
    UNLABELED_DIRECTORY
    / "imgs"
)

BATCH_SIZE = 8
NUM_WORKERS = 8


def main() -> None:
    print("=" * 70)
    print("TESTING UNLABELLED DATASET")
    print("=" * 70)

    dataset = UnlabeledPoolDataset(
        csv_path=UNLABELED_CSV,
        image_directory=IMAGE_DIRECTORY,
        transform=get_validation_transform(),
    )

    print("\nTotal unlabelled images:", len(dataset))

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=NUM_WORKERS > 0,
        drop_last=False,
    )

    batch = next(iter(loader))

    images = batch["image"]
    filenames = batch["filename"]
    row_indices = batch["row_index"]

    print("\nImage batch shape:", tuple(images.shape))
    print("Image data type:", images.dtype)
    print("Image minimum:", images.min().item())
    print("Image maximum:", images.max().item())
    print("Row indices:", row_indices.tolist())

    print("\nFilenames:")

    for filename in filenames:
        print(" ", filename)

    expected_shape = (
        BATCH_SIZE,
        4,
        512,
        512,
    )

    if tuple(images.shape) != expected_shape:
        raise RuntimeError(
            "Unexpected image batch shape. "
            f"Expected {expected_shape}, "
            f"received {tuple(images.shape)}."
        )

    if images.dtype != torch.float32:
        raise RuntimeError(
            "Expected torch.float32 images, "
            f"received {images.dtype}."
        )

    print(
        "\nUnlabelled dataset test completed "
        "successfully."
    )


if __name__ == "__main__":
    main()