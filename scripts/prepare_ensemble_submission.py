from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import tifffile as tiff
from tqdm import tqdm


PROJECT_ROOT = Path.home() / "data_challenge"

UNLABELED_CSV = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "unlabeled"
    / "unlabeled_image_info_studis.csv"
)

REVIEWED_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "predictions"
    / "unlabeled_ensemble_reviewed_final"
)

REVIEWED_CSV = (
    REVIEWED_DIRECTORY
    / "unlabeled_ensemble_reviewed_predictions.csv"
)

SUBMISSION_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "submission_ensemble"
)

SUBMISSION_MASK_DIRECTORY = (
    SUBMISSION_DIRECTORY
    / "masks"
)

SUBMISSION_CSV = (
    SUBMISSION_DIRECTORY
    / "submission.csv"
)

FULL_METADATA_CSV = (
    SUBMISSION_DIRECTORY
    / "unlabeled_image_info_predictions.csv"
)

EXPECTED_IMAGE_COUNT = 30599
EXPECTED_MASK_SHAPE = (512, 512)


def convert_to_bool(value) -> bool:
    """
    Convert values such as True, False, 1 and 0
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


def prepare_output_directory() -> None:
    """
    Create a clean output directory.

    Only the outputs/submission directory is removed.
    Original predictions are not modified.
    """
    if SUBMISSION_DIRECTORY.exists():
        shutil.rmtree(SUBMISSION_DIRECTORY)

    SUBMISSION_MASK_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )


def validate_input_files() -> None:
    """
    Check that the required CSV files and reviewed
    prediction directory exist.
    """
    if not UNLABELED_CSV.exists():
        raise FileNotFoundError(
            "Original unlabelled CSV not found: "
            f"{UNLABELED_CSV}"
        )

    if not REVIEWED_CSV.exists():
        raise FileNotFoundError(
            "Reviewed prediction CSV not found: "
            f"{REVIEWED_CSV}"
        )

    if not REVIEWED_DIRECTORY.exists():
        raise FileNotFoundError(
            "Reviewed mask directory not found: "
            f"{REVIEWED_DIRECTORY}"
        )


def validate_dataframe(
    original_dataframe: pd.DataFrame,
    reviewed_dataframe: pd.DataFrame,
) -> None:
    """
    Check row counts, required columns and filenames.
    """
    required_original_columns = {
        "filename",
    }

    required_reviewed_columns = {
        "filename",
        "mask_path",
        "contains_pool",
    }

    missing_original_columns = (
        required_original_columns.difference(
            original_dataframe.columns
        )
    )

    missing_reviewed_columns = (
        required_reviewed_columns.difference(
            reviewed_dataframe.columns
        )
    )

    if missing_original_columns:
        raise ValueError(
            "Original CSV is missing columns: "
            f"{sorted(missing_original_columns)}"
        )

    if missing_reviewed_columns:
        raise ValueError(
            "Reviewed CSV is missing columns: "
            f"{sorted(missing_reviewed_columns)}"
        )

    if len(original_dataframe) != EXPECTED_IMAGE_COUNT:
        raise ValueError(
            "Unexpected number of rows in original CSV. "
            f"Expected {EXPECTED_IMAGE_COUNT}, "
            f"found {len(original_dataframe)}."
        )

    if len(reviewed_dataframe) != EXPECTED_IMAGE_COUNT:
        raise ValueError(
            "Unexpected number of rows in reviewed CSV. "
            f"Expected {EXPECTED_IMAGE_COUNT}, "
            f"found {len(reviewed_dataframe)}."
        )

    if original_dataframe["filename"].duplicated().any():
        duplicated_filenames = (
            original_dataframe.loc[
                original_dataframe[
                    "filename"
                ].duplicated(),
                "filename",
            ]
            .astype(str)
            .tolist()
        )

        raise ValueError(
            "Duplicate filenames in original CSV:\n"
            + "\n".join(duplicated_filenames[:20])
        )

    if reviewed_dataframe["filename"].duplicated().any():
        duplicated_filenames = (
            reviewed_dataframe.loc[
                reviewed_dataframe[
                    "filename"
                ].duplicated(),
                "filename",
            ]
            .astype(str)
            .tolist()
        )

        raise ValueError(
            "Duplicate filenames in reviewed CSV:\n"
            + "\n".join(duplicated_filenames[:20])
        )

    original_filenames = set(
        original_dataframe["filename"]
        .astype(str)
        .tolist()
    )

    reviewed_filenames = set(
        reviewed_dataframe["filename"]
        .astype(str)
        .tolist()
    )

    missing_predictions = (
        original_filenames - reviewed_filenames
    )

    unexpected_predictions = (
        reviewed_filenames - original_filenames
    )

    if missing_predictions:
        raise ValueError(
            "Images without reviewed predictions:\n"
            + "\n".join(
                sorted(missing_predictions)[:20]
            )
        )

    if unexpected_predictions:
        raise ValueError(
            "Reviewed predictions not present in the "
            "original CSV:\n"
            + "\n".join(
                sorted(unexpected_predictions)[:20]
            )
        )


def copy_and_validate_masks(
    reviewed_dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Validate and copy every reviewed mask into the
    clean submission directory.
    """
    submission_records = []

    positive_mask_count = 0
    empty_mask_count = 0
    total_positive_pixels = 0

    progress_bar = tqdm(
        reviewed_dataframe.itertuples(index=False),
        total=len(reviewed_dataframe),
        desc="Preparing submission masks",
    )

    for row in progress_bar:
        filename = str(row.filename)

        source_mask_name = Path(
            str(row.mask_path)
        ).name

        expected_mask_name = f"MSK_{filename}"

        if source_mask_name != expected_mask_name:
            raise ValueError(
                "Incorrect mask filename for image "
                f"{filename}.\n"
                f"Expected: {expected_mask_name}\n"
                f"Found: {source_mask_name}"
            )

        source_mask_path = (
            REVIEWED_DIRECTORY
            / source_mask_name
        )

        if not source_mask_path.exists():
            raise FileNotFoundError(
                f"Reviewed mask not found: "
                f"{source_mask_path}"
            )

        mask = tiff.imread(source_mask_path)

        if mask.shape != EXPECTED_MASK_SHAPE:
            raise ValueError(
                f"Invalid shape for {source_mask_name}: "
                f"{mask.shape}"
            )

        if mask.dtype != np.uint8:
            raise ValueError(
                f"Invalid datatype for "
                f"{source_mask_name}: {mask.dtype}"
            )

        unique_values = set(
            np.unique(mask).tolist()
        )

        if not unique_values.issubset({0, 255}):
            raise ValueError(
                f"Invalid pixel values in "
                f"{source_mask_name}: "
                f"{sorted(unique_values)}"
            )

        positive_pixels = int(
            (mask > 0).sum()
        )

        contains_pool_from_mask = (
            positive_pixels > 0
        )

        contains_pool_from_csv = convert_to_bool(
            row.contains_pool
        )

        if (
            contains_pool_from_mask
            != contains_pool_from_csv
        ):
            raise ValueError(
                "CSV and mask disagree for "
                f"{filename}.\n"
                f"CSV contains_pool: "
                f"{contains_pool_from_csv}\n"
                f"Mask positive pixels: "
                f"{positive_pixels}"
            )

        destination_mask_path = (
            SUBMISSION_MASK_DIRECTORY
            / source_mask_name
        )

        shutil.copy2(
            source_mask_path,
            destination_mask_path,
        )

        if contains_pool_from_mask:
            positive_mask_count += 1
        else:
            empty_mask_count += 1

        total_positive_pixels += positive_pixels

        submission_records.append(
            {
                "filename": filename,
                "mask_path": (
                    f"masks/{source_mask_name}"
                ),
                "contains_pool": (
                    contains_pool_from_mask
                ),
                "predicted_pool_pixels": (
                    positive_pixels
                ),
            }
        )

    print("\nCopied masks:", len(submission_records))
    print("Masks containing pools:", positive_mask_count)
    print("Empty masks:", empty_mask_count)

    print(
        "Total predicted pool pixels:",
        total_positive_pixels,
    )

    return pd.DataFrame(submission_records)


def create_full_metadata_csv(
    original_dataframe: pd.DataFrame,
    submission_dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create a complete metadata CSV while preserving
    all original unlabelled-data columns.
    """
    prediction_columns = (
        submission_dataframe[
            [
                "filename",
                "mask_path",
                "contains_pool",
            ]
        ]
    )

    columns_to_remove = [
        column
        for column in [
            "mask_path",
            "contains_pool",
        ]
        if column in original_dataframe.columns
    ]

    clean_original_dataframe = (
        original_dataframe.drop(
            columns=columns_to_remove
        )
    )

    full_metadata_dataframe = (
        clean_original_dataframe.merge(
            prediction_columns,
            on="filename",
            how="left",
            validate="one_to_one",
        )
    )

    if full_metadata_dataframe["mask_path"].isna().any():
        raise RuntimeError(
            "Some metadata rows do not have a mask path."
        )

    if (
        full_metadata_dataframe[
            "contains_pool"
        ].isna().any()
    ):
        raise RuntimeError(
            "Some metadata rows do not have a "
            "contains_pool value."
        )

    return full_metadata_dataframe


def main() -> None:
    print("=" * 70)
    print("PREPARING REVIEWED SUBMISSION")
    print("=" * 70)

    validate_input_files()

    original_dataframe = pd.read_csv(
        UNLABELED_CSV
    )

    reviewed_dataframe = pd.read_csv(
        REVIEWED_CSV
    )

    print("\nOriginal CSV rows:", len(original_dataframe))
    print("Reviewed CSV rows:", len(reviewed_dataframe))

    validate_dataframe(
        original_dataframe=original_dataframe,
        reviewed_dataframe=reviewed_dataframe,
    )

    prepare_output_directory()

    submission_dataframe = copy_and_validate_masks(
        reviewed_dataframe=reviewed_dataframe,
    )

    submission_dataframe.to_csv(
        SUBMISSION_CSV,
        index=False,
    )

    full_metadata_dataframe = (
        create_full_metadata_csv(
            original_dataframe=original_dataframe,
            submission_dataframe=(
                submission_dataframe
            ),
        )
    )

    full_metadata_dataframe.to_csv(
        FULL_METADATA_CSV,
        index=False,
    )

    copied_mask_count = len(
        list(
            SUBMISSION_MASK_DIRECTORY.glob(
                "*.tif"
            )
        )
    )

    if copied_mask_count != EXPECTED_IMAGE_COUNT:
        raise RuntimeError(
            "Incorrect number of copied masks. "
            f"Expected {EXPECTED_IMAGE_COUNT}, "
            f"found {copied_mask_count}."
        )

    print("\n" + "=" * 70)
    print("SUBMISSION PREPARATION COMPLETED")
    print("=" * 70)

    print("Submission rows:", len(submission_dataframe))
    print("Copied mask files:", copied_mask_count)

    print("\nSubmission directory:")
    print(SUBMISSION_DIRECTORY)

    print("\nSubmission mask directory:")
    print(SUBMISSION_MASK_DIRECTORY)

    print("\nCompact submission CSV:")
    print(SUBMISSION_CSV)

    print("\nFull metadata CSV:")
    print(FULL_METADATA_CSV)

    print(
        "\nThe submission has been prepared, "
        "but it has not been compressed yet."
    )


if __name__ == "__main__":
    main()