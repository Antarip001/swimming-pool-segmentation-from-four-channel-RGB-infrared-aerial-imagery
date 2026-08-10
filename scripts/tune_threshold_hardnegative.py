from pathlib import Path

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

# Use the cleaned split created for the hard-negative experiment.
# The Fold-0 validation images remain unchanged.
FOLD_CSV = (
    PROJECT_ROOT
    / "data"
    / "splits"
    / "folds_hardnegative_clean.csv"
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

# Use the best checkpoint from hard-negative training.
CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "checkpoints"
    / "unet_resnet34_fold0_hardnegative_best.pth"
)

# Save the threshold-search results separately from
# the original baseline experiment.
OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "logs"
    / "unet_resnet34_fold0_hardnegative_threshold_search.csv"
)

VALIDATION_FOLD = 0

BATCH_SIZE = 8
NUM_WORKERS = 8

THRESHOLDS = [
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
]


def create_metric_storage() -> dict:
    """
    Create metric counters for every tested threshold.
    """
    storage = {}

    for threshold in THRESHOLDS:
        storage[threshold] = {
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
            "intersection": 0,
            "union": 0,
        }

    return storage


@torch.inference_mode()
def evaluate_thresholds(
    model,
    loader,
    device,
) -> list[dict]:
    """
    Evaluate all thresholds on the same validation predictions.
    """
    model.eval()

    metric_storage = create_metric_storage()

    progress_bar = tqdm(
        loader,
        desc="Hard-negative threshold search",
    )

    for batch in progress_bar:
        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        masks = batch["mask"].to(
            device,
            non_blocking=True,
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        ):
            logits = model(images)

        probabilities = torch.sigmoid(logits)

        gold_masks = masks > 0.5

        gold_presence = (
            gold_masks
            .flatten(start_dim=1)
            .any(dim=1)
        )

        for threshold in THRESHOLDS:
            predicted_masks = (
                probabilities >= threshold
            )

            predicted_presence = (
                predicted_masks
                .flatten(start_dim=1)
                .any(dim=1)
            )

            metrics = metric_storage[threshold]

            metrics["tp"] += int(
                (
                    predicted_presence
                    & gold_presence
                ).sum().item()
            )

            metrics["fp"] += int(
                (
                    predicted_presence
                    & ~gold_presence
                ).sum().item()
            )

            metrics["tn"] += int(
                (
                    ~predicted_presence
                    & ~gold_presence
                ).sum().item()
            )

            metrics["fn"] += int(
                (
                    ~predicted_presence
                    & gold_presence
                ).sum().item()
            )

            # Match the organiser's shape evaluation:
            # IoU is calculated only on images where the
            # gold mask contains a swimming pool.
            positive_indices = gold_presence

            if positive_indices.any():
                positive_predictions = (
                    predicted_masks[
                        positive_indices
                    ]
                )

                positive_gold = (
                    gold_masks[
                        positive_indices
                    ]
                )

                intersection = (
                    positive_predictions
                    & positive_gold
                ).sum().item()

                union = (
                    positive_predictions
                    | positive_gold
                ).sum().item()

                metrics["intersection"] += int(
                    intersection
                )

                metrics["union"] += int(
                    union
                )

    results = []

    for threshold in THRESHOLDS:
        metrics = metric_storage[threshold]

        tp = metrics["tp"]
        fp = metrics["fp"]
        tn = metrics["tn"]
        fn = metrics["fn"]

        precision = (
            tp / (tp + fp)
            if (tp + fp) > 0
            else 0.0
        )

        recall = (
            tp / (tp + fn)
            if (tp + fn) > 0
            else 0.0
        )

        f1 = (
            2.0
            * precision
            * recall
            / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        total_images = (
            tp + fp + tn + fn
        )

        accuracy = (
            (tp + tn) / total_images
            if total_images > 0
            else 0.0
        )

        iou = (
            metrics["intersection"]
            / metrics["union"]
            if metrics["union"] > 0
            else 0.0
        )

        results.append(
            {
                "threshold": threshold,
                "iou": iou,
                "f1": f1,
                "precision": precision,
                "recall": recall,
                "accuracy": accuracy,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "intersection_pixels": (
                    metrics["intersection"]
                ),
                "union_pixels": (
                    metrics["union"]
                ),
            }
        )

    return results


def main() -> None:
    print("=" * 70)
    print("TUNING HARD-NEGATIVE MODEL THRESHOLD")
    print("=" * 70)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available."
        )

    if not FOLD_CSV.exists():
        raise FileNotFoundError(
            f"Clean fold CSV not found: {FOLD_CSV}"
        )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    if not IMAGE_DIRECTORY.exists():
        raise FileNotFoundError(
            f"Image directory not found: "
            f"{IMAGE_DIRECTORY}"
        )

    if not MASK_DIRECTORY.exists():
        raise FileNotFoundError(
            f"Mask directory not found: "
            f"{MASK_DIRECTORY}"
        )

    device = torch.device("cuda")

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

    print(
        "\nValidation images:",
        len(validation_dataset),
    )

    print(
        "Validation positive images:",
        int(
            validation_dataset
            .dataframe["target"]
            .sum()
        ),
    )

    print("\nFold CSV:")
    print(FOLD_CSV)

    print("\nCheckpoint:")
    print(CHECKPOINT_PATH)

    print(
        "\nGPU:",
        torch.cuda.get_device_name(0),
    )

    model = create_unet().to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print(
        "Checkpoint epoch:",
        checkpoint["epoch"],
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

    print(
        "Training strategy:",
        checkpoint.get(
            "training_strategy",
            "not available",
        ),
    )

    results = evaluate_thresholds(
        model=model,
        loader=validation_loader,
        device=device,
    )

    dataframe = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\nThreshold results:")

    print(
        dataframe[
            [
                "threshold",
                "iou",
                "f1",
                "precision",
                "recall",
                "tp",
                "fp",
                "tn",
                "fn",
            ]
        ].to_string(index=False)
    )

    best_iou_row = dataframe.loc[
        dataframe["iou"].idxmax()
    ]

    best_f1_row = dataframe.loc[
        dataframe["f1"].idxmax()
    ]

    print("\n" + "=" * 70)
    print("BEST HARD-NEGATIVE THRESHOLD BY IoU")
    print("=" * 70)

    print(
        best_iou_row[
            [
                "threshold",
                "iou",
                "f1",
                "precision",
                "recall",
                "accuracy",
                "tp",
                "fp",
                "tn",
                "fn",
            ]
        ].to_string()
    )

    print("\n" + "=" * 70)
    print("BEST HARD-NEGATIVE THRESHOLD BY F1")
    print("=" * 70)

    print(
        best_f1_row[
            [
                "threshold",
                "iou",
                "f1",
                "precision",
                "recall",
                "accuracy",
                "tp",
                "fp",
                "tn",
                "fn",
            ]
        ].to_string()
    )

    print("\nResults saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()