from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile as tiff
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.pool_dataset import (
    get_validation_transform,
)
from src.datasets.unlabeled_dataset import (
    UnlabeledPoolDataset,
)
from src.models.unet import create_unet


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

SEED42_CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "checkpoints"
    / "unet_resnet34_fold0_30epochs_best.pth"
)

SEED123_CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "checkpoints"
    / "unet_resnet34_fold0_seed123_30epochs_best.pth"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "predictions"
    / "unlabeled_ensemble"
)

OUTPUT_CSV = (
    OUTPUT_DIRECTORY
    / "unlabeled_ensemble_predictions.csv"
)

PREDICTION_THRESHOLD = 0.50
MINIMUM_COMPONENT_SIZE = 125

BATCH_SIZE = 8
NUM_WORKERS = 8


def remove_small_components(
    binary_mask: np.ndarray,
    minimum_size: int,
) -> np.ndarray:
    """
    Remove connected components containing fewer than
    minimum_size pixels.

    Input and output values are zero and one.
    """
    binary_mask = binary_mask.astype(
        np.uint8,
        copy=False,
    )

    number_of_labels, labels, statistics, _ = (
        cv2.connectedComponentsWithStats(
            binary_mask,
            connectivity=8,
        )
    )

    cleaned_mask = np.zeros_like(
        binary_mask,
        dtype=np.uint8,
    )

    for label_index in range(
        1,
        number_of_labels,
    ):
        component_size = statistics[
            label_index,
            cv2.CC_STAT_AREA,
        ]

        if component_size >= minimum_size:
            cleaned_mask[
                labels == label_index
            ] = 1

    return cleaned_mask


def load_model(
    checkpoint_path: Path,
    device: torch.device,
    model_label: str,
) -> torch.nn.Module:
    """
    Load one trained U-Net checkpoint.
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = create_unet().to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "The checkpoint does not contain "
            "'model_state_dict'."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(f"\n{model_label}:")
    print(checkpoint_path)

    print(
        "Checkpoint epoch:",
        checkpoint.get(
            "epoch",
            "not available",
        ),
    )

    checkpoint_metrics = checkpoint.get(
        "validation_metrics",
        {},
    )

    print(
        "Checkpoint IoU:",
        checkpoint_metrics.get(
            "iou",
            "not available",
        ),
    )

    return model


@torch.inference_mode()
def main() -> None:
    print("=" * 70)
    print("FULL UNLABELLED ENSEMBLE PREDICTION")
    print("=" * 70)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. The GPU cannot be used."
        )

    if not UNLABELED_CSV.exists():
        raise FileNotFoundError(
            f"Unlabelled CSV not found: {UNLABELED_CSV}"
        )

    if not IMAGE_DIRECTORY.exists():
        raise FileNotFoundError(
            "Unlabelled image directory not found: "
            f"{IMAGE_DIRECTORY}"
        )

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device("cuda")

    print("\nGPU:", torch.cuda.get_device_name(0))
    print("Threshold:", PREDICTION_THRESHOLD)

    print(
        "Minimum component size:",
        MINIMUM_COMPONENT_SIZE,
    )

    complete_dataset = UnlabeledPoolDataset(
        csv_path=UNLABELED_CSV,
        image_directory=IMAGE_DIRECTORY,
        transform=get_validation_transform(),
    )

    prediction_dataset = complete_dataset

    print(
        "Total unlabelled images:",
        len(prediction_dataset),
    )

    loader = DataLoader(
        prediction_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=NUM_WORKERS > 0,
        drop_last=False,
    )

    seed42_model = load_model(
        checkpoint_path=SEED42_CHECKPOINT_PATH,
        device=device,
        model_label="Seed 42 model",
    )

    seed123_model = load_model(
        checkpoint_path=SEED123_CHECKPOINT_PATH,
        device=device,
        model_label="Seed 123 model",
    )

    prediction_records = []

    processed_images = 0
    positive_images = 0
    total_predicted_pixels = 0

    progress_bar = tqdm(
        loader,
        desc="Full ensemble prediction",
    )

    for batch in progress_bar:
        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        filenames = batch["filename"]
        row_indices = batch["row_index"]

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        ):
            seed42_logits = seed42_model(images)
            seed123_logits = seed123_model(images)

        seed42_probabilities = torch.sigmoid(
            seed42_logits
        )

        seed123_probabilities = torch.sigmoid(
            seed123_logits
        )

        probabilities = (
            seed42_probabilities
            + seed123_probabilities
        ) / 2.0

        probabilities_numpy = (
            probabilities
            .squeeze(1)
            .float()
            .cpu()
            .numpy()
        )

        for batch_index, filename in enumerate(
            filenames
        ):
            probability_map = probabilities_numpy[
                batch_index
            ]

            raw_binary_mask = (
                probability_map
                >= PREDICTION_THRESHOLD
            ).astype(np.uint8)

            cleaned_binary_mask = (
                remove_small_components(
                    binary_mask=raw_binary_mask,
                    minimum_size=(
                        MINIMUM_COMPONENT_SIZE
                    ),
                )
            )

            # Convert the binary 0/1 mask into the
            # organiser's required uint8 0/255 format.
            output_mask = (
                cleaned_binary_mask * 255
            ).astype(np.uint8)

            mask_filename = f"MSK_{filename}"

            output_path = (
                OUTPUT_DIRECTORY
                / mask_filename
            )

            tiff.imwrite(
                output_path,
                output_mask,
            )

            predicted_pixels = int(
                cleaned_binary_mask.sum()
            )

            contains_pool = (
                predicted_pixels > 0
            )

            if contains_pool:
                positive_images += 1

            total_predicted_pixels += (
                predicted_pixels
            )

            processed_images += 1

            prediction_records.append(
                {
                    "row_index": int(
                        row_indices[
                            batch_index
                        ].item()
                    ),
                    "filename": filename,
                    "mask_path": mask_filename,
                    "contains_pool": contains_pool,
                    "maximum_probability": float(
                        probability_map.max()
                    ),
                    "raw_predicted_pixels": int(
                        raw_binary_mask.sum()
                    ),
                    "cleaned_predicted_pixels": (
                        predicted_pixels
                    ),
                    "threshold": (
                        PREDICTION_THRESHOLD
                    ),
                    "minimum_component_size": (
                        MINIMUM_COMPONENT_SIZE
                    ),
                }
            )

        progress_bar.set_postfix(
            processed=processed_images,
            positive=positive_images,
        )

    result_dataframe = pd.DataFrame(
        prediction_records
    )

    result_dataframe = (
        result_dataframe
        .sort_values("row_index")
        .reset_index(drop=True)
    )

    result_dataframe.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    print("\n" + "=" * 70)
    print("FULL PREDICTION FINISHED")
    print("=" * 70)

    print("Processed images:", processed_images)

    print(
        "Images predicted as pools:",
        positive_images,
    )

    print(
        "Images predicted as empty:",
        processed_images - positive_images,
    )

    print(
        "Total predicted pool pixels:",
        total_predicted_pixels,
    )

    print(
        "Saved TIFF masks:",
        len(
            list(
                OUTPUT_DIRECTORY.glob(
                    "MSK_*.tif"
                )
            )
        ),
    )

    print("\nPrediction directory:")
    print(OUTPUT_DIRECTORY)

    print("\nPrediction CSV:")
    print(OUTPUT_CSV)


if __name__ == "__main__":
    main()