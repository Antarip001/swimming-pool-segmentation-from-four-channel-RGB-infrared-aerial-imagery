from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.datasets.pool_dataset import (
    PoolSegmentationDataset,
    get_training_transform,
)
from src.models.unet import create_unet
from src.training.losses import BCEDiceLoss
from src.training.sampler import create_balanced_sampler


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

VALIDATION_FOLD = 0
BATCH_SIZE = 2


def main() -> None:
    print("=" * 70)
    print("TESTING FOUR-CHANNEL U-NET")
    print("=" * 70)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. PyTorch cannot access the GPU."
        )

    device = torch.device("cuda")

    torch.backends.cudnn.benchmark = True
    torch.cuda.reset_peak_memory_stats()

    dataset = PoolSegmentationDataset(
        csv_path=FOLD_CSV,
        image_directory=IMAGE_DIRECTORY,
        mask_directory=MASK_DIRECTORY,
        fold=VALIDATION_FOLD,
        mode="train",
        transform=get_training_transform(),
    )

    sampler = create_balanced_sampler(dataset)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
    )

    print("\nCreating model...")

    model = create_unet()
    model = model.to(device)
    model.train()

    criterion = BCEDiceLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-4,
    )

    batch = next(iter(loader))

    images = batch["image"].to(
        device,
        non_blocking=True,
    )

    masks = batch["mask"].to(
        device,
        non_blocking=True,
    )

    print("\nGPU:", torch.cuda.get_device_name(0))
    print("Input shape:", tuple(images.shape))
    print("Mask shape:", tuple(masks.shape))
    print("Batch targets:", batch["target"].tolist())

    optimizer.zero_grad(set_to_none=True)

    logits = model(images)

    print("Output shape:", tuple(logits.shape))

    if logits.shape != masks.shape:
        raise RuntimeError(
            f"Output shape {logits.shape} does not match "
            f"mask shape {masks.shape}."
        )

    loss = criterion(logits, masks)

    print("Loss:", float(loss.item()))

    loss.backward()
    optimizer.step()

    probabilities = torch.sigmoid(
        logits.detach()
    )

    print(
        "Minimum probability:",
        float(probabilities.min().item()),
    )

    print(
        "Maximum probability:",
        float(probabilities.max().item()),
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    maximum_memory = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    print(
        "Trainable parameters:",
        f"{trainable_parameters:,}",
    )

    print(
        "Maximum GPU memory allocated:",
        f"{maximum_memory:.2f} GB",
    )

    print("\nForward pass: successful")
    print("Loss calculation: successful")
    print("Backward pass: successful")
    print("Optimizer step: successful")

    print("\nU-Net smoke test completed successfully.")


if __name__ == "__main__":
    main()