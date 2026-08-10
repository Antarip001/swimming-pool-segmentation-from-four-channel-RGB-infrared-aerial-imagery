from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage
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
    / "experiments"
    / "seed_ensemble"
)

SEARCH_OUTPUT_PATH = (
    OUTPUT_DIRECTORY
    / "seed42_seed123_ensemble_search.csv"
)

BEST_OUTPUT_PATH = (
    OUTPUT_DIRECTORY
    / "seed42_seed123_ensemble_best.csv"
)

VALIDATION_FOLD = 0
BATCH_SIZE = 8
NUM_WORKERS = 8

CURRENT_THRESHOLD = 0.35
CURRENT_MINIMUM_COMPONENT_SIZE = 125

METHODS = [
    "seed42",
    "seed123",
    "ensemble_50_50",
]

THRESHOLDS = [
    0.200,
    0.225,
    0.250,
    0.275,
    0.300,
    0.325,
    0.350,
    0.375,
    0.400,
    0.425,
    0.450,
    0.475,
    0.500,
    0.525,
    0.550,
    0.575,
    0.600,
]

MINIMUM_COMPONENT_SIZES = [
    0,
    25,
    50,
    75,
    100,
    125,
    150,
    175,
    200,
    250,
    300,
]


def create_empty_metrics() -> dict:
    return {
        "tp": 0,
        "fp": 0,
        "tn": 0,
        "fn": 0,
        "intersection": 0,
        "union": 0,
    }


def create_metric_storage() -> dict:
    storage = {}

    for method in METHODS:
        storage[method] = {}

        for threshold in THRESHOLDS:
            storage[method][threshold] = {}

            for minimum_size in MINIMUM_COMPONENT_SIZES:
                storage[method][threshold][
                    minimum_size
                ] = create_empty_metrics()

    return storage


def update_classification_counts(
    metrics: dict,
    predicted_presence: bool,
    gold_presence: bool,
) -> None:
    if predicted_presence and gold_presence:
        metrics["tp"] += 1

    elif predicted_presence and not gold_presence:
        metrics["fp"] += 1

    elif not predicted_presence and not gold_presence:
        metrics["tn"] += 1

    else:
        metrics["fn"] += 1


def evaluate_single_prediction(
    predicted_mask: np.ndarray,
    gold_mask: np.ndarray,
    metrics_by_size: dict,
) -> None:
    connectivity = np.ones(
        (3, 3),
        dtype=np.uint8,
    )

    labelled_mask, component_count = ndimage.label(
        predicted_mask,
        structure=connectivity,
    )

    gold_presence = bool(gold_mask.any())
    gold_area = int(gold_mask.sum())

    if component_count == 0:
        for minimum_size in MINIMUM_COMPONENT_SIZES:
            metrics = metrics_by_size[
                minimum_size
            ]

            update_classification_counts(
                metrics=metrics,
                predicted_presence=False,
                gold_presence=gold_presence,
            )

            if gold_presence:
                metrics["union"] += gold_area

        return

    component_sizes = np.bincount(
        labelled_mask.ravel(),
        minlength=component_count + 1,
    )

    overlap_counts = np.bincount(
        labelled_mask[gold_mask].ravel(),
        minlength=component_count + 1,
    )

    foreground_sizes = component_sizes[1:]
    foreground_overlaps = overlap_counts[1:]

    for minimum_size in MINIMUM_COMPONENT_SIZES:
        metrics = metrics_by_size[
            minimum_size
        ]

        kept_components = (
            foreground_sizes >= minimum_size
        )

        predicted_presence = bool(
            kept_components.any()
        )

        predicted_area = int(
            foreground_sizes[
                kept_components
            ].sum()
        )

        intersection = int(
            foreground_overlaps[
                kept_components
            ].sum()
        )

        update_classification_counts(
            metrics=metrics,
            predicted_presence=predicted_presence,
            gold_presence=gold_presence,
        )

        if gold_presence:
            union = (
                gold_area
                + predicted_area
                - intersection
            )

            metrics["intersection"] += intersection
            metrics["union"] += union


def calculate_result(
    method: str,
    threshold: float,
    minimum_component_size: int,
    metrics: dict,
) -> dict:
    tp = metrics["tp"]
    fp = metrics["fp"]
    tn = metrics["tn"]
    fn = metrics["fn"]

    total = tp + fp + tn + fn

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

    accuracy = (
        (tp + tn) / total
        if total > 0
        else 0.0
    )

    iou = (
        metrics["intersection"]
        / metrics["union"]
        if metrics["union"] > 0
        else 0.0
    )

    return {
        "method": method,
        "threshold": threshold,
        "minimum_component_size": (
            minimum_component_size
        ),
        "iou": iou,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "intersection": metrics[
            "intersection"
        ],
        "union": metrics["union"],
        "is_current_setting": (
            abs(
                threshold
                - CURRENT_THRESHOLD
            ) < 1e-9
            and minimum_component_size
            == CURRENT_MINIMUM_COMPONENT_SIZE
        ),
    }


def load_model(
    checkpoint_path: Path,
    device: torch.device,
):
    model = create_unet().to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("\nLoaded checkpoint:")
    print(checkpoint_path)

    print(
        "Best epoch:",
        checkpoint.get("epoch", "unknown"),
    )

    print(
        "Saved validation IoU:",
        checkpoint.get(
            "validation_metrics",
            {},
        ).get(
            "iou",
            "not available",
        ),
    )

    return model


@torch.inference_mode()
def evaluate_models(
    seed42_model,
    seed123_model,
    loader,
    device,
) -> list[dict]:
    storage = create_metric_storage()

    progress_bar = tqdm(
        loader,
        desc="Evaluating seed models and ensemble",
    )

    autocast_enabled = (
        device.type == "cuda"
    )

    for batch in progress_bar:
        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        gold_masks = (
            batch["mask"] > 0.5
        ).cpu().numpy().astype(bool)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=autocast_enabled,
        ):
            seed42_logits = seed42_model(
                images
            )

            seed123_logits = seed123_model(
                images
            )

        seed42_probabilities = (
            torch.sigmoid(seed42_logits)
            .float()
            .cpu()
            .numpy()
        )

        seed123_probabilities = (
            torch.sigmoid(seed123_logits)
            .float()
            .cpu()
            .numpy()
        )

        ensemble_probabilities = (
            seed42_probabilities
            + seed123_probabilities
        ) / 2.0

        probability_sets = {
            "seed42": seed42_probabilities,
            "seed123": seed123_probabilities,
            "ensemble_50_50": (
                ensemble_probabilities
            ),
        }

        batch_size = (
            seed42_probabilities.shape[0]
        )

        for image_index in range(batch_size):
            gold_mask = gold_masks[
                image_index,
                0,
            ]

            for method, probabilities in (
                probability_sets.items()
            ):
                probability_map = probabilities[
                    image_index,
                    0,
                ]

                for threshold in THRESHOLDS:
                    predicted_mask = (
                        probability_map
                        >= threshold
                    )

                    evaluate_single_prediction(
                        predicted_mask=(
                            predicted_mask
                        ),
                        gold_mask=gold_mask,
                        metrics_by_size=(
                            storage[
                                method
                            ][threshold]
                        ),
                    )

    results = []

    for method in METHODS:
        for threshold in THRESHOLDS:
            for minimum_size in (
                MINIMUM_COMPONENT_SIZES
            ):
                results.append(
                    calculate_result(
                        method=method,
                        threshold=threshold,
                        minimum_component_size=(
                            minimum_size
                        ),
                        metrics=(
                            storage[
                                method
                            ][threshold][
                                minimum_size
                            ]
                        ),
                    )
                )

    return results


def validate_paths() -> None:
    required_paths = [
        FOLD_CSV,
        IMAGE_DIRECTORY,
        MASK_DIRECTORY,
        SEED42_CHECKPOINT_PATH,
        SEED123_CHECKPOINT_PATH,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Required path not found:\n{path}"
            )


def main() -> None:
    print("=" * 70)
    print("SEED-42, SEED-123 AND ENSEMBLE EVALUATION")
    print("=" * 70)

    validate_paths()

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    validation_dataset = (
        PoolSegmentationDataset(
            csv_path=FOLD_CSV,
            image_directory=IMAGE_DIRECTORY,
            mask_directory=MASK_DIRECTORY,
            fold=VALIDATION_FOLD,
            mode="validation",
            transform=(
                get_validation_transform()
            ),
        )
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
        persistent_workers=(
            NUM_WORKERS > 0
        ),
        drop_last=False,
    )

    print(
        "\nValidation images:",
        len(validation_dataset),
    )

    print("Validation fold:", VALIDATION_FOLD)
    print("Device:", device)

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    seed42_model = load_model(
        checkpoint_path=(
            SEED42_CHECKPOINT_PATH
        ),
        device=device,
    )

    seed123_model = load_model(
        checkpoint_path=(
            SEED123_CHECKPOINT_PATH
        ),
        device=device,
    )

    results = evaluate_models(
        seed42_model=seed42_model,
        seed123_model=seed123_model,
        loader=validation_loader,
        device=device,
    )

    dataframe = pd.DataFrame(results)

    dataframe = dataframe.sort_values(
        by=[
            "iou",
            "f1",
            "precision",
        ],
        ascending=[
            False,
            False,
            False,
        ],
    ).reset_index(drop=True)

    dataframe.to_csv(
        SEARCH_OUTPUT_PATH,
        index=False,
    )

    best_rows = []

    for method in METHODS:
        method_dataframe = dataframe[
            dataframe["method"] == method
        ]

        best_iou_row = method_dataframe.loc[
            method_dataframe["iou"].idxmax()
        ]

        best_rows.append(best_iou_row)

    best_dataframe = pd.DataFrame(
        best_rows
    )

    best_dataframe = best_dataframe.sort_values(
        by=[
            "iou",
            "f1",
        ],
        ascending=[
            False,
            False,
        ],
    ).reset_index(drop=True)

    best_dataframe.to_csv(
        BEST_OUTPUT_PATH,
        index=False,
    )

    print("\n" + "=" * 70)
    print("BEST CONFIGURATION FOR EACH METHOD")
    print("=" * 70)

    print(
        best_dataframe[
            [
                "method",
                "threshold",
                "minimum_component_size",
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

    print("\n" + "=" * 70)
    print("CURRENT SETTINGS FOR EACH METHOD")
    print("=" * 70)

    current_dataframe = dataframe[
        dataframe["is_current_setting"]
    ].copy()

    print(
        current_dataframe[
            [
                "method",
                "threshold",
                "minimum_component_size",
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

    seed42_best = best_dataframe[
        best_dataframe["method"]
        == "seed42"
    ].iloc[0]

    ensemble_best = best_dataframe[
        best_dataframe["method"]
        == "ensemble_50_50"
    ].iloc[0]

    iou_change = (
        float(ensemble_best["iou"])
        - float(seed42_best["iou"])
    )

    f1_change = (
        float(ensemble_best["f1"])
        - float(seed42_best["f1"])
    )

    print("\n" + "=" * 70)
    print("FINAL DECISION")
    print("=" * 70)

    print(
        f"Ensemble IoU change: {iou_change:+.6f}"
    )

    print(
        f"Ensemble F1 change:  {f1_change:+.6f}"
    )

    if (
        iou_change > 0
        and f1_change >= -0.02
    ):
        print(
            "\nThe ensemble improved IoU without "
            "a large F1 reduction."
        )

        print(
            "The ensemble is a candidate for the "
            "final unlabelled prediction."
        )
    else:
        print(
            "\nThe ensemble did not provide a clear "
            "overall improvement."
        )

        print(
            "Keep the original seed-42 baseline."
        )

    print("\nComplete search results:")
    print(SEARCH_OUTPUT_PATH)

    print("\nBest method results:")
    print(BEST_OUTPUT_PATH)

    print(
        "\nNo prediction or submission files "
        "were modified."
    )


if __name__ == "__main__":
    main()