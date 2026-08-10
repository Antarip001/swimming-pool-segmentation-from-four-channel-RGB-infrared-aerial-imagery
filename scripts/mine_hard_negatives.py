from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.pool_dataset import (
    PoolSegmentationDataset,
    get_validation_transform,
)
from src.models.unet import create_unet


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

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "checkpoints"
    / "unet_resnet34_fold0_30epochs_best.pth"
)

OUTPUT_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "logs"
    / "fold0_hard_negatives.csv"
)

SELECTED_OUTPUT_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "logs"
    / "fold0_selected_hard_negatives.csv"
)

VALIDATION_FOLD = 0

BATCH_SIZE = 8
NUM_WORKERS = 8

PREDICTION_THRESHOLD = 0.35
MINIMUM_COMPONENT_SIZE = 125

# Number of difficult negative images to keep for retraining.
TOP_HARD_NEGATIVES = 300


def analyse_components(
    mask: np.ndarray,
    minimum_size: int,
) -> tuple[np.ndarray, int, int]:
    """
    Remove small components and return:

    cleaned mask,
    number of retained components,
    size of the largest retained component.
    """
    mask = mask.astype(np.uint8)

    number_of_labels, labels, statistics, _ = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8,
        )
    )

    cleaned_mask = np.zeros_like(mask)

    retained_component_count = 0
    largest_component_size = 0

    for label_number in range(1, number_of_labels):
        component_size = int(
            statistics[
                label_number,
                cv2.CC_STAT_AREA,
            ]
        )

        if component_size >= minimum_size:
            cleaned_mask[
                labels == label_number
            ] = 1

            retained_component_count += 1

            largest_component_size = max(
                largest_component_size,
                component_size,
            )

    return (
        cleaned_mask,
        retained_component_count,
        largest_component_size,
    )


@torch.inference_mode()
def main() -> None:
    print("=" * 70)
    print("MINING HARD NEGATIVES")
    print("=" * 70)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available."
        )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    training_dataset = PoolSegmentationDataset(
        csv_path=FOLD_CSV,
        image_directory=IMAGE_DIRECTORY,
        mask_directory=MASK_DIRECTORY,
        fold=VALIDATION_FOLD,
        mode="train",
        transform=get_validation_transform(),
    )

    # Keep only real negative training images.
    training_dataset.dataframe = (
        training_dataset.dataframe[
            training_dataset.dataframe["target"] == False
        ]
        .reset_index(drop=True)
    )

    training_loader = DataLoader(
        training_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=NUM_WORKERS > 0,
        drop_last=False,
    )

    device = torch.device("cuda")

    model = create_unet().to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("\nCheckpoint epoch:", checkpoint["epoch"])
    print(
        "Negative training images:",
        len(training_dataset),
    )
    print("Threshold:", PREDICTION_THRESHOLD)
    print(
        "Minimum component size:",
        MINIMUM_COMPONENT_SIZE,
    )
    print("GPU:", torch.cuda.get_device_name(0))

    records = []

    for batch in tqdm(
        training_loader,
        desc="Scanning training negatives",
    ):
        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        ):
            logits = model(images)

        probabilities = (
            torch.sigmoid(logits)
            .squeeze(1)
            .cpu()
            .numpy()
        )

        filenames = batch["filename"]

        for probability, filename in zip(
            probabilities,
            filenames,
        ):
            raw_prediction = (
                probability
                >= PREDICTION_THRESHOLD
            )

            (
                cleaned_prediction,
                retained_component_count,
                largest_component_size,
            ) = analyse_components(
                raw_prediction,
                MINIMUM_COMPONENT_SIZE,
            )

            records.append(
                {
                    "filename": filename,
                    "maximum_probability": float(
                        probability.max()
                    ),
                    "mean_probability": float(
                        probability.mean()
                    ),
                    "raw_predicted_pixels": int(
                        raw_prediction.sum()
                    ),
                    "cleaned_predicted_pixels": int(
                        cleaned_prediction.sum()
                    ),
                    "retained_component_count": (
                        retained_component_count
                    ),
                    "largest_component_size": (
                        largest_component_size
                    ),
                    "predicted_pool_after_cleanup": bool(
                        cleaned_prediction.any()
                    ),
                }
            )

    dataframe = pd.DataFrame(records)

    dataframe = dataframe.sort_values(
        by=[
            "cleaned_predicted_pixels",
            "largest_component_size",
            "maximum_probability",
        ],
        ascending=False,
    ).reset_index(drop=True)

    dataframe["hard_negative_rank"] = (
        np.arange(len(dataframe)) + 1
    )

    dataframe["selected_hard_negative"] = False

    number_to_select = min(
        TOP_HARD_NEGATIVES,
        len(dataframe),
    )

    dataframe.loc[
        : number_to_select - 1,
        "selected_hard_negative",
    ] = True

    selected_hard_negatives = dataframe[
        dataframe["selected_hard_negative"]
    ].copy()

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    selected_hard_negatives.to_csv(
        SELECTED_OUTPUT_CSV,
        index=False,
    )

    false_pool_predictions = int(
        dataframe[
            "predicted_pool_after_cleanup"
        ].sum()
    )

    print("\n" + "=" * 70)
    print("HARD-NEGATIVE MINING FINISHED")
    print("=" * 70)

    print(
        "Negative training images scanned:",
        len(dataframe),
    )

    print(
        "Images predicted as pools after cleanup:",
        false_pool_predictions,
    )

    print(
        "Hard negatives selected:",
        len(selected_hard_negatives),
    )

    print("\nTop 20 hard negatives:")

    print(
        selected_hard_negatives[
            [
                "hard_negative_rank",
                "filename",
                "maximum_probability",
                "cleaned_predicted_pixels",
                "retained_component_count",
                "largest_component_size",
            ]
        ]
        .head(20)
        .to_string(index=False)
    )

    print("\nAll negative results:")
    print(OUTPUT_CSV)

    print("\nSelected hard negatives:")
    print(SELECTED_OUTPUT_CSV)


if __name__ == "__main__":
    main()