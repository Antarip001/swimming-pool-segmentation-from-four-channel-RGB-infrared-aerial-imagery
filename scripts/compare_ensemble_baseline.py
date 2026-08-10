from pathlib import Path

import numpy as np
import pandas as pd
import tifffile as tiff
from tqdm import tqdm


PROJECT_ROOT = Path.home() / "data_challenge"

BASELINE_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "predictions"
    / "unlabeled_full"
)

ENSEMBLE_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "predictions"
    / "unlabeled_ensemble"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "experiments"
    / "ensemble_vs_baseline"
)

COMPARISON_CSV = (
    OUTPUT_DIRECTORY
    / "ensemble_vs_baseline_comparison.csv"
)

PRESENCE_CHANGED_CSV = (
    OUTPUT_DIRECTORY
    / "presence_changed_predictions.csv"
)

SHAPE_CHANGED_CSV = (
    OUTPUT_DIRECTORY
    / "positive_shape_changed_predictions.csv"
)

EXPECTED_MASK_COUNT = 30599
EXPECTED_MASK_SHAPE = (512, 512)


def validate_directories() -> None:
    for directory in [
        BASELINE_DIRECTORY,
        ENSEMBLE_DIRECTORY,
    ]:
        if not directory.exists():
            raise FileNotFoundError(
                f"Prediction directory not found:\n"
                f"{directory}"
            )


def classify_change(
    baseline_positive: bool,
    ensemble_positive: bool,
    masks_equal: bool,
) -> str:
    if masks_equal:
        if baseline_positive:
            return "unchanged_positive"

        return "unchanged_empty"

    if baseline_positive and not ensemble_positive:
        return "baseline_positive_ensemble_empty"

    if not baseline_positive and ensemble_positive:
        return "baseline_empty_ensemble_positive"

    if baseline_positive and ensemble_positive:
        return "both_positive_shape_changed"

    return "both_empty_but_different"


def main() -> None:
    print("=" * 70)
    print("COMPARING BASELINE AND ENSEMBLE PREDICTIONS")
    print("=" * 70)

    validate_directories()

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    baseline_paths = sorted(
        BASELINE_DIRECTORY.glob("*.tif")
    )

    ensemble_paths = sorted(
        ENSEMBLE_DIRECTORY.glob("*.tif")
    )

    if len(baseline_paths) != EXPECTED_MASK_COUNT:
        raise RuntimeError(
            "Incorrect baseline mask count.\n"
            f"Expected: {EXPECTED_MASK_COUNT}\n"
            f"Found: {len(baseline_paths)}"
        )

    if len(ensemble_paths) != EXPECTED_MASK_COUNT:
        raise RuntimeError(
            "Incorrect ensemble mask count.\n"
            f"Expected: {EXPECTED_MASK_COUNT}\n"
            f"Found: {len(ensemble_paths)}"
        )

    baseline_names = {
        path.name for path in baseline_paths
    }

    ensemble_names = {
        path.name for path in ensemble_paths
    }

    missing_from_ensemble = (
        baseline_names - ensemble_names
    )

    unexpected_in_ensemble = (
        ensemble_names - baseline_names
    )

    if missing_from_ensemble:
        raise RuntimeError(
            "Masks missing from ensemble:\n"
            + "\n".join(
                sorted(missing_from_ensemble)[:20]
            )
        )

    if unexpected_in_ensemble:
        raise RuntimeError(
            "Unexpected ensemble masks:\n"
            + "\n".join(
                sorted(unexpected_in_ensemble)[:20]
            )
        )

    records = []

    for baseline_path in tqdm(
        baseline_paths,
        desc="Comparing masks",
    ):
        ensemble_path = (
            ENSEMBLE_DIRECTORY
            / baseline_path.name
        )

        baseline_mask = tiff.imread(
            baseline_path
        )

        ensemble_mask = tiff.imread(
            ensemble_path
        )

        if baseline_mask.shape != EXPECTED_MASK_SHAPE:
            raise ValueError(
                f"Invalid baseline mask shape: "
                f"{baseline_path.name}: "
                f"{baseline_mask.shape}"
            )

        if ensemble_mask.shape != EXPECTED_MASK_SHAPE:
            raise ValueError(
                f"Invalid ensemble mask shape: "
                f"{ensemble_path.name}: "
                f"{ensemble_mask.shape}"
            )

        baseline_binary = baseline_mask > 0
        ensemble_binary = ensemble_mask > 0

        baseline_pixels = int(
            baseline_binary.sum()
        )

        ensemble_pixels = int(
            ensemble_binary.sum()
        )

        baseline_positive = (
            baseline_pixels > 0
        )

        ensemble_positive = (
            ensemble_pixels > 0
        )

        masks_equal = bool(
            np.array_equal(
                baseline_binary,
                ensemble_binary,
            )
        )

        intersection = int(
            (
                baseline_binary
                & ensemble_binary
            ).sum()
        )

        union = int(
            (
                baseline_binary
                | ensemble_binary
            ).sum()
        )

        mask_iou = (
            intersection / union
            if union > 0
            else 1.0
        )

        changed_pixels = int(
            (
                baseline_binary
                ^ ensemble_binary
            ).sum()
        )

        status = classify_change(
            baseline_positive=baseline_positive,
            ensemble_positive=ensemble_positive,
            masks_equal=masks_equal,
        )

        image_filename = baseline_path.name

        if image_filename.startswith("MSK_"):
            image_filename = image_filename[4:]

        records.append(
            {
                "filename": image_filename,
                "mask_filename": baseline_path.name,
                "status": status,
                "baseline_contains_pool": (
                    baseline_positive
                ),
                "ensemble_contains_pool": (
                    ensemble_positive
                ),
                "baseline_pixels": baseline_pixels,
                "ensemble_pixels": ensemble_pixels,
                "pixel_difference": (
                    ensemble_pixels
                    - baseline_pixels
                ),
                "changed_pixels": changed_pixels,
                "mask_iou": mask_iou,
                "masks_exactly_equal": masks_equal,
            }
        )

    dataframe = pd.DataFrame(records)

    status_order = {
        "baseline_empty_ensemble_positive": 0,
        "baseline_positive_ensemble_empty": 1,
        "both_positive_shape_changed": 2,
        "both_empty_but_different": 3,
        "unchanged_positive": 4,
        "unchanged_empty": 5,
    }

    dataframe["_status_order"] = (
        dataframe["status"].map(status_order)
    )

    dataframe = dataframe.sort_values(
        by=[
            "_status_order",
            "changed_pixels",
        ],
        ascending=[
            True,
            False,
        ],
    ).drop(
        columns=["_status_order"]
    )

    dataframe.to_csv(
        COMPARISON_CSV,
        index=False,
    )

    presence_changed_dataframe = dataframe[
        dataframe["status"].isin(
            [
                "baseline_empty_ensemble_positive",
                "baseline_positive_ensemble_empty",
            ]
        )
    ].copy()

    presence_changed_dataframe.to_csv(
        PRESENCE_CHANGED_CSV,
        index=False,
    )

    shape_changed_dataframe = dataframe[
        dataframe["status"]
        == "both_positive_shape_changed"
    ].copy()

    shape_changed_dataframe.to_csv(
        SHAPE_CHANGED_CSV,
        index=False,
    )

    status_counts = (
        dataframe["status"]
        .value_counts()
    )

    baseline_positive_count = int(
        dataframe[
            "baseline_contains_pool"
        ].sum()
    )

    ensemble_positive_count = int(
        dataframe[
            "ensemble_contains_pool"
        ].sum()
    )

    print("\n" + "=" * 70)
    print("COMPARISON COMPLETED")
    print("=" * 70)

    print(
        "Total compared masks:",
        len(dataframe),
    )

    print(
        "Baseline positive masks:",
        baseline_positive_count,
    )

    print(
        "Ensemble positive masks:",
        ensemble_positive_count,
    )

    print("\nChange categories:")

    for status, count in status_counts.items():
        print(f"  {status}: {count}")

    print(
        "\nImages with changed pool presence:",
        len(presence_changed_dataframe),
    )

    print(
        "Positive masks with changed shape:",
        len(shape_changed_dataframe),
    )

    print("\nComplete comparison CSV:")
    print(COMPARISON_CSV)

    print("\nPresence-changed CSV:")
    print(PRESENCE_CHANGED_CSV)

    print("\nShape-changed CSV:")
    print(SHAPE_CHANGED_CSV)


if __name__ == "__main__":
    main()