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

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "checkpoints"
    / "unet_resnet34_fold0_30epochs_best.pth"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "experiments"
    / "tta_validation"
)

THRESHOLD_SEARCH_OUTPUT = (
    OUTPUT_DIRECTORY
    / "baseline_vs_tta_threshold_search.csv"
)

FINAL_SETTINGS_OUTPUT = (
    OUTPUT_DIRECTORY
    / "baseline_vs_tta_final_settings.csv"
)

VALIDATION_FOLD = 0
BATCH_SIZE = 8
NUM_WORKERS = 8

SELECTED_THRESHOLD = 0.35
MINIMUM_COMPONENT_SIZE = 125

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

METHODS = [
    "baseline",
    "tta_3way",
]


def create_empty_metrics() -> dict:
    """
    Create storage for image-level classification
    metrics and organiser-style segmentation IoU.
    """
    return {
        "tp": 0,
        "fp": 0,
        "tn": 0,
        "fn": 0,
        "intersection": 0,
        "union": 0,
    }


def create_threshold_storage() -> dict:
    """
    Create metric storage for every method and
    threshold.
    """
    storage = {}

    for method in METHODS:
        storage[method] = {}

        for threshold in THRESHOLDS:
            storage[method][threshold] = (
                create_empty_metrics()
            )

    return storage


def remove_small_components(
    predicted_masks: torch.Tensor,
    minimum_component_size: int,
) -> torch.Tensor:
    """
    Remove connected components smaller than the
    selected minimum size.

    Input and output shape:
        batch x 1 x height x width
    """
    predicted_numpy = (
        predicted_masks
        .detach()
        .cpu()
        .numpy()
        .astype(np.uint8)
    )

    cleaned_numpy = np.zeros(
        predicted_numpy.shape,
        dtype=bool,
    )

    connectivity = np.ones(
        (3, 3),
        dtype=np.uint8,
    )

    for batch_index in range(
        predicted_numpy.shape[0]
    ):
        mask = predicted_numpy[
            batch_index,
            0,
        ]

        labelled_mask, component_count = (
            ndimage.label(
                mask,
                structure=connectivity,
            )
        )

        if component_count == 0:
            continue

        component_sizes = np.bincount(
            labelled_mask.ravel()
        )

        valid_component_labels = np.where(
            component_sizes
            >= minimum_component_size
        )[0]

        valid_component_labels = (
            valid_component_labels[
                valid_component_labels != 0
            ]
        )

        if len(valid_component_labels) == 0:
            continue

        cleaned_numpy[
            batch_index,
            0,
        ] = np.isin(
            labelled_mask,
            valid_component_labels,
        )

    return torch.from_numpy(cleaned_numpy)


def update_metrics(
    metrics: dict,
    predicted_masks: torch.Tensor,
    gold_masks: torch.Tensor,
) -> None:
    """
    Update image-level metrics and organiser-style
    segmentation IoU.
    """
    predicted_masks = (
        predicted_masks
        .detach()
        .cpu()
        .bool()
    )

    gold_masks = (
        gold_masks
        .detach()
        .cpu()
        .bool()
    )

    predicted_presence = (
        predicted_masks
        .flatten(start_dim=1)
        .any(dim=1)
    )

    gold_presence = (
        gold_masks
        .flatten(start_dim=1)
        .any(dim=1)
    )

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

    # Match the existing organiser-style IoU:
    # segmentation shape is evaluated only for
    # images containing a gold pool.
    positive_indices = gold_presence

    if positive_indices.any():
        positive_predictions = (
            predicted_masks[positive_indices]
        )

        positive_gold = (
            gold_masks[positive_indices]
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


def calculate_result(
    method: str,
    threshold: float,
    minimum_component_size: int,
    metrics: dict,
) -> dict:
    """
    Convert accumulated counts into final metrics.
    """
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
    }


@torch.inference_mode()
def predict_probabilities(
    model,
    images: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Create baseline and three-way TTA probability
    maps.

    TTA predictions:
        1. Original
        2. Horizontal flip
        3. Vertical flip
    """
    images = images.to(
        device,
        non_blocking=True,
    )

    autocast_enabled = (
        device.type == "cuda"
    )

    with torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=autocast_enabled,
    ):
        original_logits = model(images)

        horizontally_flipped_images = (
            torch.flip(
                images,
                dims=[3],
            )
        )

        horizontal_logits = model(
            horizontally_flipped_images
        )

        vertically_flipped_images = (
            torch.flip(
                images,
                dims=[2],
            )
        )

        vertical_logits = model(
            vertically_flipped_images
        )

    original_probability = torch.sigmoid(
        original_logits
    )

    horizontal_probability = torch.sigmoid(
        horizontal_logits
    )

    horizontal_probability = torch.flip(
        horizontal_probability,
        dims=[3],
    )

    vertical_probability = torch.sigmoid(
        vertical_logits
    )

    vertical_probability = torch.flip(
        vertical_probability,
        dims=[2],
    )

    tta_probability = (
        original_probability
        + horizontal_probability
        + vertical_probability
    ) / 3.0

    return (
        original_probability.float().cpu(),
        tta_probability.float().cpu(),
    )


@torch.inference_mode()
def evaluate_model(
    model,
    loader,
    device,
) -> tuple[list[dict], list[dict]]:
    """
    Evaluate baseline and TTA predictions.

    Returns:
        1. Full threshold-search results
        2. Final selected-setting results
    """
    model.eval()

    threshold_storage = (
        create_threshold_storage()
    )

    final_setting_storage = {
        "baseline": create_empty_metrics(),
        "tta_3way": create_empty_metrics(),
    }

    progress_bar = tqdm(
        loader,
        desc="Evaluating baseline and TTA",
    )

    for batch in progress_bar:
        images = batch["image"]

        gold_masks = (
            batch["mask"] > 0.5
        ).cpu()

        (
            baseline_probabilities,
            tta_probabilities,
        ) = predict_probabilities(
            model=model,
            images=images,
            device=device,
        )

        method_probabilities = {
            "baseline": baseline_probabilities,
            "tta_3way": tta_probabilities,
        }

        # Threshold search without component removal.
        # This matches the original tune_threshold.py.
        for method, probabilities in (
            method_probabilities.items()
        ):
            for threshold in THRESHOLDS:
                predicted_masks = (
                    probabilities >= threshold
                )

                update_metrics(
                    metrics=(
                        threshold_storage[
                            method
                        ][threshold]
                    ),
                    predicted_masks=(
                        predicted_masks
                    ),
                    gold_masks=gold_masks,
                )

        # Final production settings:
        # threshold 0.35 and minimum size 125.
        for method, probabilities in (
            method_probabilities.items()
        ):
            predicted_masks = (
                probabilities
                >= SELECTED_THRESHOLD
            )

            cleaned_masks = (
                remove_small_components(
                    predicted_masks=(
                        predicted_masks
                    ),
                    minimum_component_size=(
                        MINIMUM_COMPONENT_SIZE
                    ),
                )
            )

            update_metrics(
                metrics=(
                    final_setting_storage[
                        method
                    ]
                ),
                predicted_masks=cleaned_masks,
                gold_masks=gold_masks,
            )

    threshold_results = []

    for method in METHODS:
        for threshold in THRESHOLDS:
            threshold_results.append(
                calculate_result(
                    method=method,
                    threshold=threshold,
                    minimum_component_size=0,
                    metrics=(
                        threshold_storage[
                            method
                        ][threshold]
                    ),
                )
            )

    final_setting_results = []

    for method in METHODS:
        final_setting_results.append(
            calculate_result(
                method=method,
                threshold=(
                    SELECTED_THRESHOLD
                ),
                minimum_component_size=(
                    MINIMUM_COMPONENT_SIZE
                ),
                metrics=(
                    final_setting_storage[
                        method
                    ]
                ),
            )
        )

    return (
        threshold_results,
        final_setting_results,
    )


def validate_files() -> None:
    """
    Check all required project files and folders.
    """
    required_paths = [
        FOLD_CSV,
        IMAGE_DIRECTORY,
        MASK_DIRECTORY,
        CHECKPOINT_PATH,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Required path not found:\n{path}"
            )


def main() -> None:
    print("=" * 70)
    print("BASELINE VERSUS THREE-WAY TTA")
    print("=" * 70)

    validate_files()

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
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Device:", device)

    if device.type == "cuda":
        print(
            "GPU:",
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
        checkpoint.get("epoch", "unknown"),
    )

    validation_metrics = checkpoint.get(
        "validation_metrics",
        {},
    )

    print(
        "Checkpoint validation IoU:",
        validation_metrics.get(
            "iou",
            "not available",
        ),
    )

    (
        threshold_results,
        final_setting_results,
    ) = evaluate_model(
        model=model,
        loader=validation_loader,
        device=device,
    )

    threshold_dataframe = pd.DataFrame(
        threshold_results
    )

    final_settings_dataframe = pd.DataFrame(
        final_setting_results
    )

    threshold_dataframe.to_csv(
        THRESHOLD_SEARCH_OUTPUT,
        index=False,
    )

    final_settings_dataframe.to_csv(
        FINAL_SETTINGS_OUTPUT,
        index=False,
    )

    print("\n" + "=" * 70)
    print("BEST THRESHOLD FOR EACH METHOD")
    print("=" * 70)

    best_rows = []

    for method in METHODS:
        method_dataframe = (
            threshold_dataframe[
                threshold_dataframe[
                    "method"
                ] == method
            ]
        )

        best_row = method_dataframe.loc[
            method_dataframe["iou"].idxmax()
        ]

        best_rows.append(best_row)

    best_dataframe = pd.DataFrame(
        best_rows
    )

    print(
        best_dataframe[
            [
                "method",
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

    print("\n" + "=" * 70)
    print("FINAL PRODUCTION SETTINGS")
    print("=" * 70)

    print(
        final_settings_dataframe[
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

    baseline_row = (
        final_settings_dataframe[
            final_settings_dataframe[
                "method"
            ] == "baseline"
        ].iloc[0]
    )

    tta_row = (
        final_settings_dataframe[
            final_settings_dataframe[
                "method"
            ] == "tta_3way"
        ].iloc[0]
    )

    iou_change = (
        float(tta_row["iou"])
        - float(baseline_row["iou"])
    )

    f1_change = (
        float(tta_row["f1"])
        - float(baseline_row["f1"])
    )

    print("\n" + "=" * 70)
    print("DECISION")
    print("=" * 70)

    print(
        f"TTA IoU change: {iou_change:+.6f}"
    )

    print(
        f"TTA F1 change:  {f1_change:+.6f}"
    )

    if iou_change > 0:
        print(
            "\nTTA improved validation IoU."
        )

        print(
            "TTA is a candidate for final "
            "unlabelled prediction."
        )
    elif iou_change == 0:
        print(
            "\nTTA produced the same validation IoU."
        )

        print(
            "Keep the baseline unless another "
            "official metric improves."
        )
    else:
        print(
            "\nTTA reduced validation IoU."
        )

        print(
            "Keep the current baseline submission."
        )

    print("\nThreshold-search CSV:")
    print(THRESHOLD_SEARCH_OUTPUT)

    print("\nFinal-settings CSV:")
    print(FINAL_SETTINGS_OUTPUT)

    print(
        "\nThe existing prediction and submission "
        "folders were not modified."
    )


if __name__ == "__main__":
    main()