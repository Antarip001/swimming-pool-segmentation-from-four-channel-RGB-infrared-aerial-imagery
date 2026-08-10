from pathlib import Path

import matplotlib

# Use a non-GUI backend because figures are only saved to files.
matplotlib.use("Agg")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile as tiff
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

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "error_analysis"
)

FALSE_POSITIVE_DIRECTORY = (
    OUTPUT_DIRECTORY
    / "false_positives"
)

FALSE_NEGATIVE_DIRECTORY = (
    OUTPUT_DIRECTORY
    / "false_negatives"
)

SUMMARY_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "logs"
    / "error_analysis.csv"
)

VALIDATION_FOLD = 0

BATCH_SIZE = 8
NUM_WORKERS = 0

PREDICTION_THRESHOLD = 0.35
MINIMUM_COMPONENT_SIZE = 125


def remove_small_components(
    mask: np.ndarray,
    minimum_size: int,
) -> np.ndarray:
    """
    Remove predicted connected components smaller than
    the selected minimum component size.
    """
    mask = mask.astype(np.uint8)

    number_of_labels, labels, statistics, _ = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8,
        )
    )

    cleaned_mask = np.zeros_like(mask)

    for label_number in range(1, number_of_labels):
        component_size = statistics[
            label_number,
            cv2.CC_STAT_AREA,
        ]

        if component_size >= minimum_size:
            cleaned_mask[
                labels == label_number
            ] = 1

    return cleaned_mask


def prepare_rgb_image(
    image: np.ndarray,
) -> np.ndarray:
    """
    Prepare the first three RGB channels for visualization.
    """
    rgb = image[..., :3].astype(np.float32)

    if np.issubdtype(image.dtype, np.integer):
        maximum_value = np.iinfo(image.dtype).max
        rgb = rgb / maximum_value
    elif rgb.max() > 1.0:
        rgb = rgb / rgb.max()

    return np.clip(rgb, 0.0, 1.0)


def prepare_infrared_image(
    image: np.ndarray,
) -> np.ndarray:
    """
    Prepare the infrared channel for visualization.
    """
    infrared = image[..., 3].astype(np.float32)

    infrared_minimum = infrared.min()
    infrared_maximum = infrared.max()

    if infrared_maximum > infrared_minimum:
        infrared = (
            infrared - infrared_minimum
        ) / (
            infrared_maximum - infrared_minimum
        )

    return infrared


def calculate_image_iou(
    predicted_mask: np.ndarray,
    gold_mask: np.ndarray,
) -> float:
    intersection = np.logical_and(
        predicted_mask,
        gold_mask,
    ).sum()

    union = np.logical_or(
        predicted_mask,
        gold_mask,
    ).sum()

    if union == 0:
        return 0.0

    return float(intersection / union)


def save_error_figure(
    filename: str,
    probability: np.ndarray,
    predicted_mask: np.ndarray,
    gold_mask: np.ndarray,
    category: str,
    output_directory: Path,
) -> None:
    image_path = IMAGE_DIRECTORY / filename

    raw_image = tiff.imread(image_path)

    rgb_image = prepare_rgb_image(raw_image)
    infrared_image = prepare_infrared_image(raw_image)

    figure, axes = plt.subplots(
        1,
        5,
        figsize=(20, 4),
    )

    axes[0].imshow(rgb_image)
    axes[0].set_title("RGB image")

    axes[1].imshow(
        infrared_image,
        cmap="gray",
    )
    axes[1].set_title("Infrared")

    axes[2].imshow(
        gold_mask,
        cmap="gray",
        vmin=0,
        vmax=1,
    )
    axes[2].set_title("Gold mask")

    probability_plot = axes[3].imshow(
        probability,
        cmap="viridis",
        vmin=0,
        vmax=1,
    )
    axes[3].set_title("Pool probability")

    figure.colorbar(
        probability_plot,
        ax=axes[3],
        fraction=0.046,
        pad=0.04,
    )

    axes[4].imshow(
        predicted_mask,
        cmap="gray",
        vmin=0,
        vmax=1,
    )
    axes[4].set_title(
        "Final prediction\n"
        f"threshold={PREDICTION_THRESHOLD}, "
        f"min size={MINIMUM_COMPONENT_SIZE}"
    )

    for axis in axes:
        axis.axis("off")

    figure.suptitle(
        f"{category}: {filename}",
        fontsize=12,
    )

    figure.tight_layout()

    output_path = (
        output_directory
        / f"{Path(filename).stem}.png"
    )

    figure.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figure)


@torch.inference_mode()
def main() -> None:
    print("=" * 70)
    print("MODEL ERROR ANALYSIS")
    print("=" * 70)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available."
        )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    FALSE_POSITIVE_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    FALSE_NEGATIVE_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    validation_dataset = PoolSegmentationDataset(
        csv_path=FOLD_CSV,
        image_directory=IMAGE_DIRECTORY,
        mask_directory=MASK_DIRECTORY,
        fold=VALIDATION_FOLD,
        mode="validation",
        transform=get_validation_transform(),
    )

    validation_loader = DataLoader(
       validation_dataset,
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
    print("Validation images:", len(validation_dataset))
    print("Threshold:", PREDICTION_THRESHOLD)
    print(
        "Minimum component size:",
        MINIMUM_COMPONENT_SIZE,
    )
    print("GPU:", torch.cuda.get_device_name(0))

    records = []

    false_positive_count = 0
    false_negative_count = 0

    for batch in tqdm(
        validation_loader,
        desc="Analysing errors",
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

        gold_masks = (
            batch["mask"]
            .squeeze(1)
            .numpy()
            > 0.5
        )

        filenames = batch["filename"]

        for probability, gold_mask, filename in zip(
            probabilities,
            gold_masks,
            filenames,
        ):
            raw_prediction = (
                probability
                >= PREDICTION_THRESHOLD
            )

            cleaned_prediction = (
                remove_small_components(
                    raw_prediction,
                    MINIMUM_COMPONENT_SIZE,
                )
            )

            predicted_presence = bool(
                cleaned_prediction.any()
            )

            gold_presence = bool(
                gold_mask.any()
            )

            category = "correct"

            if predicted_presence and not gold_presence:
                category = "false_positive"
                false_positive_count += 1

                save_error_figure(
                    filename=filename,
                    probability=probability,
                    predicted_mask=cleaned_prediction,
                    gold_mask=gold_mask,
                    category="False positive",
                    output_directory=(
                        FALSE_POSITIVE_DIRECTORY
                    ),
                )

            elif not predicted_presence and gold_presence:
                category = "false_negative"
                false_negative_count += 1

                save_error_figure(
                    filename=filename,
                    probability=probability,
                    predicted_mask=cleaned_prediction,
                    gold_mask=gold_mask,
                    category="False negative",
                    output_directory=(
                        FALSE_NEGATIVE_DIRECTORY
                    ),
                )

            image_iou = calculate_image_iou(
                cleaned_prediction,
                gold_mask,
            )

            records.append(
                {
                    "filename": filename,
                    "category": category,
                    "gold_presence": gold_presence,
                    "predicted_presence": (
                        predicted_presence
                    ),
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
                    "gold_pixels": int(
                        gold_mask.sum()
                    ),
                    "image_iou": image_iou,
                }
            )

    dataframe = pd.DataFrame(records)

    dataframe.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    print("\n" + "=" * 70)
    print("ERROR ANALYSIS COMPLETED")
    print("=" * 70)

    print(
        "False positives:",
        false_positive_count,
    )

    print(
        "False negatives:",
        false_negative_count,
    )

    print("\nFalse-positive figures:")
    print(FALSE_POSITIVE_DIRECTORY)

    print("\nFalse-negative figures:")
    print(FALSE_NEGATIVE_DIRECTORY)

    print("\nSummary CSV:")
    print(SUMMARY_PATH)


if __name__ == "__main__":
    main()