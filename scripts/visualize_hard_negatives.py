from pathlib import Path

import matplotlib

# Save figures without opening a graphical window.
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

HARD_NEGATIVE_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "logs"
    / "fold0_hard_negatives.csv"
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
    / "hard_negative_review"
)

REVIEW_CSV_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "logs"
    / "hard_negative_review.csv"
)

VALIDATION_FOLD = 0

BATCH_SIZE = 4
NUM_WORKERS = 0

PREDICTION_THRESHOLD = 0.35
MINIMUM_COMPONENT_SIZE = 125


def convert_to_bool(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
        "y",
    }


def remove_small_components(
    mask: np.ndarray,
    minimum_size: int,
) -> np.ndarray:
    mask = mask.astype(np.uint8)

    number_of_labels, labels, statistics, _ = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8,
        )
    )

    cleaned_mask = np.zeros_like(mask)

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

    return cleaned_mask


def prepare_rgb_image(
    image: np.ndarray,
) -> np.ndarray:
    rgb = image[..., :3].astype(np.float32)

    if np.issubdtype(image.dtype, np.integer):
        rgb /= np.iinfo(image.dtype).max
    elif rgb.max() > 1.0:
        rgb /= rgb.max()

    return np.clip(rgb, 0.0, 1.0)


def prepare_infrared_image(
    image: np.ndarray,
) -> np.ndarray:
    infrared = image[..., 3].astype(np.float32)

    minimum = infrared.min()
    maximum = infrared.max()

    if maximum > minimum:
        infrared = (
            infrared - minimum
        ) / (
            maximum - minimum
        )

    return infrared


def save_review_figure(
    filename: str,
    probability: np.ndarray,
    cleaned_prediction: np.ndarray,
    rank: int,
) -> None:
    raw_image = tiff.imread(
        IMAGE_DIRECTORY / filename
    )

    rgb_image = prepare_rgb_image(raw_image)

    infrared_image = prepare_infrared_image(
        raw_image
    )

    figure, axes = plt.subplots(
        1,
        4,
        figsize=(16, 4),
    )

    axes[0].imshow(rgb_image)
    axes[0].set_title("RGB image")

    axes[1].imshow(
        infrared_image,
        cmap="gray",
    )
    axes[1].set_title("Infrared")

    probability_plot = axes[2].imshow(
        probability,
        cmap="viridis",
        vmin=0,
        vmax=1,
    )

    axes[2].set_title(
        f"Pool probability\n"
        f"maximum={probability.max():.4f}"
    )

    figure.colorbar(
        probability_plot,
        ax=axes[2],
        fraction=0.046,
        pad=0.04,
    )

    axes[3].imshow(
        cleaned_prediction,
        cmap="gray",
        vmin=0,
        vmax=1,
    )

    axes[3].set_title(
        "Prediction after cleanup\n"
        f"pixels={int(cleaned_prediction.sum())}"
    )

    for axis in axes:
        axis.axis("off")

    figure.suptitle(
        f"Hard negative rank {rank}: {filename}",
        fontsize=12,
    )

    figure.tight_layout()

    output_path = (
        OUTPUT_DIRECTORY
        / f"{rank:03d}_{Path(filename).stem}.png"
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
    print("VISUALISING HARD NEGATIVES")
    print("=" * 70)

    if not HARD_NEGATIVE_CSV.exists():
        raise FileNotFoundError(
            f"Hard-negative CSV not found: "
            f"{HARD_NEGATIVE_CSV}"
        )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: "
            f"{CHECKPOINT_PATH}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available."
        )

    hard_negative_dataframe = pd.read_csv(
        HARD_NEGATIVE_CSV
    )

    hard_negative_dataframe[
        "predicted_pool_after_cleanup"
    ] = hard_negative_dataframe[
        "predicted_pool_after_cleanup"
    ].apply(convert_to_bool)

    confirmed_candidates = (
        hard_negative_dataframe[
            hard_negative_dataframe[
                "predicted_pool_after_cleanup"
            ]
        ]
        .sort_values(
            "hard_negative_rank"
        )
        .reset_index(drop=True)
    )

    print(
        "\nHard-negative candidates:",
        len(confirmed_candidates),
    )

    training_dataset = PoolSegmentationDataset(
        csv_path=FOLD_CSV,
        image_directory=IMAGE_DIRECTORY,
        mask_directory=MASK_DIRECTORY,
        fold=VALIDATION_FOLD,
        mode="train",
        transform=get_validation_transform(),
    )

    selected_filenames = set(
        confirmed_candidates["filename"]
    )

    training_dataset.dataframe = (
        training_dataset.dataframe[
            training_dataset.dataframe[
                "filename"
            ].isin(selected_filenames)
        ]
        .copy()
    )

    rank_mapping = dict(
        zip(
            confirmed_candidates["filename"],
            confirmed_candidates[
                "hard_negative_rank"
            ],
        )
    )

    training_dataset.dataframe[
        "review_rank"
    ] = training_dataset.dataframe[
        "filename"
    ].map(rank_mapping)

    training_dataset.dataframe = (
        training_dataset.dataframe
        .sort_values("review_rank")
        .reset_index(drop=True)
    )

    if len(training_dataset) != len(
        confirmed_candidates
    ):
        raise RuntimeError(
            "Not all hard-negative filenames were found "
            "in the training dataset."
        )

    data_loader = DataLoader(
        training_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=False,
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

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    review_records = []

    for batch in tqdm(
        data_loader,
        desc="Creating review figures",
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

            cleaned_prediction = (
                remove_small_components(
                    raw_prediction,
                    MINIMUM_COMPONENT_SIZE,
                )
            )

            rank = int(
                rank_mapping[filename]
            )

            save_review_figure(
                filename=filename,
                probability=probability,
                cleaned_prediction=(
                    cleaned_prediction
                ),
                rank=rank,
            )

            review_records.append(
                {
                    "hard_negative_rank": rank,
                    "filename": filename,
                    "maximum_probability": float(
                        probability.max()
                    ),
                    "predicted_pixels": int(
                        cleaned_prediction.sum()
                    ),
                    "manual_category": "",
                    "confirmed_negative": "",
                    "notes": "",
                }
            )

    review_dataframe = pd.DataFrame(
        review_records
    ).sort_values(
        "hard_negative_rank"
    )

    review_dataframe.to_csv(
        REVIEW_CSV_PATH,
        index=False,
    )

    print("\n" + "=" * 70)
    print("HARD-NEGATIVE REVIEW CREATED")
    print("=" * 70)

    print("Figures created:", len(review_dataframe))
    print("Figures:", OUTPUT_DIRECTORY)
    print("Review CSV:", REVIEW_CSV_PATH)


if __name__ == "__main__":
    main()