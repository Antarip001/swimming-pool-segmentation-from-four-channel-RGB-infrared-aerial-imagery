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
    / "unet_resnet34_fold1_30epochs_best.pth"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "experiments"
    / "postprocessing_search_fold1"
)

RESULTS_OUTPUT_PATH = (
    OUTPUT_DIRECTORY
    / "baseline_postprocessing_search.csv"
)

PARETO_OUTPUT_PATH = (
    OUTPUT_DIRECTORY
    / "baseline_postprocessing_pareto.csv"
)

VALIDATION_FOLD = 1
BATCH_SIZE = 8
NUM_WORKERS = 8

CURRENT_THRESHOLD = 0.35
CURRENT_MINIMUM_COMPONENT_SIZE = 125

# Fine search around the currently useful thresholds.
THRESHOLDS = [
    0.250,
    0.275,
    0.300,
    0.325,
    0.350,
    0.375,
    0.400,
    0.425,
    0.450,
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


def create_metric_storage() -> dict:
    """
    Create metric storage for every threshold and
    minimum-component-size combination.
    """
    storage = {}

    for threshold in THRESHOLDS:
        storage[threshold] = {}

        for minimum_size in MINIMUM_COMPONENT_SIZES:
            storage[threshold][minimum_size] = (
                create_empty_metrics()
            )

    return storage


def update_classification_counts(
    metrics: dict,
    predicted_presence: bool,
    gold_presence: bool,
) -> None:
    """
    Update image-level TP, FP, TN and FN values.
    """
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
    """
    Label predicted connected components once and
    evaluate every minimum-size value efficiently.

    The function avoids rebuilding a full cleaned mask
    for every component-size setting.
    """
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
            metrics = metrics_by_size[minimum_size]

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

    # Count how many gold pixels overlap each
    # predicted connected component.
    overlap_counts = np.bincount(
        labelled_mask[gold_mask].ravel(),
        minlength=component_count + 1,
    )

    # Ignore label 0 because it represents background.
    foreground_sizes = component_sizes[1:]
    foreground_overlaps = overlap_counts[1:]

    for minimum_size in MINIMUM_COMPONENT_SIZES:
        metrics = metrics_by_size[minimum_size]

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

        # Match the organiser-style IoU used in the
        # existing threshold evaluator: segmentation
        # IoU is calculated only on gold-positive images.
        if gold_presence:
            union = (
                gold_area
                + predicted_area
                - intersection
            )

            metrics["intersection"] += intersection
            metrics["union"] += union


def calculate_result(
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
        "intersection": metrics["intersection"],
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


@torch.inference_mode()
def evaluate_postprocessing(
    model,
    loader,
    device,
) -> list[dict]:
    """
    Run baseline inference once and evaluate all
    threshold/component-size combinations.
    """
    model.eval()

    metric_storage = create_metric_storage()

    progress_bar = tqdm(
        loader,
        desc="Post-processing search",
    )

    for batch in progress_bar:
        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        gold_masks = (
            batch["mask"] > 0.5
        ).cpu().numpy()

        autocast_enabled = (
            device.type == "cuda"
        )

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=autocast_enabled,
        ):
            logits = model(images)

        probabilities = (
            torch.sigmoid(logits)
            .float()
            .cpu()
            .numpy()
        )

        batch_size = probabilities.shape[0]

        for image_index in range(batch_size):
            probability_map = probabilities[
                image_index,
                0,
            ]

            gold_mask = gold_masks[
                image_index,
                0,
            ].astype(bool)

            for threshold in THRESHOLDS:
                predicted_mask = (
                    probability_map >= threshold
                )

                evaluate_single_prediction(
                    predicted_mask=predicted_mask,
                    gold_mask=gold_mask,
                    metrics_by_size=(
                        metric_storage[threshold]
                    ),
                )

    results = []

    for threshold in THRESHOLDS:
        for minimum_size in (
            MINIMUM_COMPONENT_SIZES
        ):
            results.append(
                calculate_result(
                    threshold=threshold,
                    minimum_component_size=(
                        minimum_size
                    ),
                    metrics=(
                        metric_storage[
                            threshold
                        ][minimum_size]
                    ),
                )
            )

    return results


def identify_pareto_results(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Mark configurations for which no other
    configuration has both equal-or-better IoU and
    equal-or-better F1, with at least one being better.
    """
    dataframe = dataframe.copy()

    pareto_values = []

    for row_index, row in dataframe.iterrows():
        dominated = False

        for other_index, other_row in (
            dataframe.iterrows()
        ):
            if row_index == other_index:
                continue

            equal_or_better_iou = (
                other_row["iou"] >= row["iou"]
            )

            equal_or_better_f1 = (
                other_row["f1"] >= row["f1"]
            )

            strictly_better = (
                other_row["iou"] > row["iou"]
                or other_row["f1"] > row["f1"]
            )

            if (
                equal_or_better_iou
                and equal_or_better_f1
                and strictly_better
            ):
                dominated = True
                break

        pareto_values.append(not dominated)

    dataframe["pareto_optimal"] = pareto_values

    return dataframe


def validate_required_paths() -> None:
    """
    Confirm that the checkpoint, CSV and labelled
    image directories exist.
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


def print_result_row(
    title: str,
    row: pd.Series,
) -> None:
    """
    Print one configuration clearly.
    """
    print("\n" + title)

    print(
        row[
            [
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
        ].to_string()
    )


def main() -> None:
    print("=" * 70)
    print("BASELINE POST-PROCESSING SEARCH")
    print("=" * 70)

    validate_required_paths()

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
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

    print(
        "Configurations:",
        len(THRESHOLDS)
        * len(MINIMUM_COMPONENT_SIZES),
    )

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

    print(
        "Checkpoint validation IoU:",
        checkpoint.get(
            "validation_metrics",
            {},
        ).get(
            "iou",
            "not available",
        ),
    )

    results = evaluate_postprocessing(
        model=model,
        loader=validation_loader,
        device=device,
    )

    dataframe = pd.DataFrame(results)

    dataframe = identify_pareto_results(
        dataframe
    )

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
        RESULTS_OUTPUT_PATH,
        index=False,
    )

    pareto_dataframe = dataframe[
        dataframe["pareto_optimal"]
    ].copy()

    pareto_dataframe.to_csv(
        PARETO_OUTPUT_PATH,
        index=False,
    )

    best_iou_row = dataframe.loc[
        dataframe["iou"].idxmax()
    ]

    best_f1_row = dataframe.loc[
        dataframe["f1"].idxmax()
    ]

    current_rows = dataframe[
        dataframe["is_current_setting"]
    ]

    print("\n" + "=" * 70)
    print("TOP 15 CONFIGURATIONS BY IoU")
    print("=" * 70)

    print(
        dataframe[
            [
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
                "pareto_optimal",
            ]
        ]
        .head(15)
        .to_string(index=False)
    )

    print_result_row(
        title="BEST IoU CONFIGURATION",
        row=best_iou_row,
    )

    print_result_row(
        title="BEST F1 CONFIGURATION",
        row=best_f1_row,
    )

    if len(current_rows) == 1:
        print_result_row(
            title="CURRENT PRODUCTION CONFIGURATION",
            row=current_rows.iloc[0],
        )
    else:
        print(
            "\nWarning: Current production setting "
            "was not found exactly once."
        )

    print("\n" + "=" * 70)
    print("PARETO-OPTIMAL CONFIGURATIONS")
    print("=" * 70)

    print(
        pareto_dataframe[
            [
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

    print("\nAll search results:")
    print(RESULTS_OUTPUT_PATH)

    print("\nPareto-optimal results:")
    print(PARETO_OUTPUT_PATH)

    print(
        "\nThe existing predictions and submission "
        "were not modified."
    )


if __name__ == "__main__":
    main()