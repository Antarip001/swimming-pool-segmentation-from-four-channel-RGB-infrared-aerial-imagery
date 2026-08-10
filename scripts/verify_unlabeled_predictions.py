from pathlib import Path

import numpy as np
import pandas as pd
import tifffile as tiff
from tqdm import tqdm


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

PREDICTION_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "predictions"
    / "unlabeled_full"
)

PREDICTION_CSV = (
    PREDICTION_DIRECTORY
    / "unlabeled_predictions.csv"
)

EXPECTED_IMAGE_COUNT = 30599
EXPECTED_MASK_SHAPE = (512, 512)
ALLOWED_MASK_VALUES = {0, 255}


def convert_to_bool(value) -> bool:
    """
    Convert CSV values such as True, False, 1 and 0
    into Python boolean values.
    """
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
        "y",
    }


def main() -> None:
    print("=" * 70)
    print("VERIFYING FULL UNLABELLED PREDICTIONS")
    print("=" * 70)

    if not UNLABELED_CSV.exists():
        raise FileNotFoundError(
            f"Original unlabelled CSV not found: {UNLABELED_CSV}"
        )

    if not IMAGE_DIRECTORY.exists():
        raise FileNotFoundError(
            f"Image directory not found: {IMAGE_DIRECTORY}"
        )

    if not PREDICTION_CSV.exists():
        raise FileNotFoundError(
            f"Prediction CSV not found: {PREDICTION_CSV}"
        )

    if not PREDICTION_DIRECTORY.exists():
        raise FileNotFoundError(
            "Prediction directory not found: "
            f"{PREDICTION_DIRECTORY}"
        )

    original_dataframe = pd.read_csv(
        UNLABELED_CSV
    )

    prediction_dataframe = pd.read_csv(
        PREDICTION_CSV
    )

    image_paths = sorted(
        IMAGE_DIRECTORY.glob("*.tif")
    )

    mask_paths = sorted(
        PREDICTION_DIRECTORY.glob("MSK_*.tif")
    )

    print("\nOriginal CSV rows:", len(original_dataframe))
    print("Prediction CSV rows:", len(prediction_dataframe))
    print("Source TIFF images:", len(image_paths))
    print("Predicted TIFF masks:", len(mask_paths))

    if len(original_dataframe) != EXPECTED_IMAGE_COUNT:
        raise RuntimeError(
            "Unexpected number of rows in the original CSV: "
            f"{len(original_dataframe)}"
        )

    if len(prediction_dataframe) != EXPECTED_IMAGE_COUNT:
        raise RuntimeError(
            "Unexpected number of prediction rows: "
            f"{len(prediction_dataframe)}"
        )

    if len(image_paths) != EXPECTED_IMAGE_COUNT:
        raise RuntimeError(
            "Unexpected number of source images: "
            f"{len(image_paths)}"
        )

    if len(mask_paths) != EXPECTED_IMAGE_COUNT:
        raise RuntimeError(
            "Unexpected number of predicted masks: "
            f"{len(mask_paths)}"
        )

    required_prediction_columns = {
        "row_index",
        "filename",
        "mask_path",
        "contains_pool",
        "maximum_probability",
        "raw_predicted_pixels",
        "cleaned_predicted_pixels",
        "threshold",
        "minimum_component_size",
    }

    missing_columns = (
        required_prediction_columns.difference(
            prediction_dataframe.columns
        )
    )

    if missing_columns:
        raise ValueError(
            "Prediction CSV is missing columns: "
            f"{sorted(missing_columns)}"
        )

    if prediction_dataframe["filename"].duplicated().any():
        duplicates = prediction_dataframe.loc[
            prediction_dataframe["filename"].duplicated(),
            "filename",
        ].tolist()

        raise RuntimeError(
            "Duplicate prediction filenames found:\n"
            + "\n".join(duplicates[:20])
        )

    if prediction_dataframe["mask_path"].duplicated().any():
        duplicates = prediction_dataframe.loc[
            prediction_dataframe["mask_path"].duplicated(),
            "mask_path",
        ].tolist()

        raise RuntimeError(
            "Duplicate mask filenames found:\n"
            + "\n".join(duplicates[:20])
        )

    original_filenames = set(
        original_dataframe["filename"]
        .astype(str)
        .str.strip()
        .tolist()
    )

    prediction_filenames = set(
        prediction_dataframe["filename"]
        .astype(str)
        .str.strip()
        .tolist()
    )

    missing_predictions = (
        original_filenames
        - prediction_filenames
    )

    unexpected_predictions = (
        prediction_filenames
        - original_filenames
    )

    print("\nMissing prediction rows:", len(missing_predictions))
    print(
        "Unexpected prediction rows:",
        len(unexpected_predictions),
    )

    if missing_predictions:
        raise RuntimeError(
            "Some source images have no prediction row:\n"
            + "\n".join(
                sorted(missing_predictions)[:20]
            )
        )

    if unexpected_predictions:
        raise RuntimeError(
            "Some prediction rows do not belong to the "
            "unlabelled dataset:\n"
            + "\n".join(
                sorted(unexpected_predictions)[:20]
            )
        )

    invalid_masks = []
    missing_mask_files = []
    csv_mask_mismatches = []

    positive_mask_count = 0
    empty_mask_count = 0
    total_positive_pixels = 0

    print("\nChecking every saved mask...")

    for row in tqdm(
        prediction_dataframe.itertuples(index=False),
        total=len(prediction_dataframe),
        desc="Mask verification",
    ):
        mask_path = (
            PREDICTION_DIRECTORY
            / str(row.mask_path)
        )

        if not mask_path.exists():
            missing_mask_files.append(
                str(row.mask_path)
            )
            continue

        mask = tiff.imread(mask_path)

        unique_values = set(
            np.unique(mask).tolist()
        )

        valid_shape = (
            mask.shape == EXPECTED_MASK_SHAPE
        )

        valid_dtype = (
            mask.dtype == np.uint8
        )

        valid_values = (
            unique_values.issubset(
                ALLOWED_MASK_VALUES
            )
        )

        if not (
            valid_shape
            and valid_dtype
            and valid_values
        ):
            invalid_masks.append(
                {
                    "mask_path": str(row.mask_path),
                    "shape": mask.shape,
                    "dtype": str(mask.dtype),
                    "unique_values": sorted(
                        unique_values
                    ),
                }
            )

            continue

        positive_pixels = int(
            (mask > 0).sum()
        )

        mask_contains_pool = (
            positive_pixels > 0
        )

        csv_contains_pool = convert_to_bool(
            row.contains_pool
        )

        csv_positive_pixels = int(
            row.cleaned_predicted_pixels
        )

        if (
            mask_contains_pool
            != csv_contains_pool
            or positive_pixels
            != csv_positive_pixels
        ):
            csv_mask_mismatches.append(
                {
                    "filename": str(row.filename),
                    "mask_path": str(row.mask_path),
                    "mask_contains_pool": (
                        mask_contains_pool
                    ),
                    "csv_contains_pool": (
                        csv_contains_pool
                    ),
                    "mask_positive_pixels": (
                        positive_pixels
                    ),
                    "csv_positive_pixels": (
                        csv_positive_pixels
                    ),
                }
            )

        if mask_contains_pool:
            positive_mask_count += 1
        else:
            empty_mask_count += 1

        total_positive_pixels += positive_pixels

    print("\nMissing mask files:", len(missing_mask_files))
    print("Invalid mask files:", len(invalid_masks))
    print(
        "CSV-mask inconsistencies:",
        len(csv_mask_mismatches),
    )

    if missing_mask_files:
        print("\nFirst missing masks:")

        for filename in missing_mask_files[:20]:
            print(filename)

        raise RuntimeError(
            "Some predicted mask files are missing."
        )

    if invalid_masks:
        print("\nFirst invalid masks:")

        for item in invalid_masks[:20]:
            print(item)

        raise RuntimeError(
            "Some predicted masks have an invalid format."
        )

    if csv_mask_mismatches:
        print("\nFirst CSV-mask mismatches:")

        for item in csv_mask_mismatches[:20]:
            print(item)

        raise RuntimeError(
            "The prediction CSV does not agree with "
            "some saved masks."
        )

    print("\n" + "=" * 70)
    print("FULL PREDICTION VERIFICATION PASSED")
    print("=" * 70)

    print("Verified images:", EXPECTED_IMAGE_COUNT)
    print("Masks containing pools:", positive_mask_count)
    print("Empty masks:", empty_mask_count)
    print("Total predicted pool pixels:", total_positive_pixels)

    print("\nMask format:")
    print("Shape:", EXPECTED_MASK_SHAPE)
    print("Data type: uint8")
    print("Allowed values: 0 and 255")

    print(
        "\nAll images, CSV rows and masks are "
        "complete and consistent."
    )


if __name__ == "__main__":
    main()