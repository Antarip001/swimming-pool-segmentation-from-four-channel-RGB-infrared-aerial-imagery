from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import tifffile as tiff
from tqdm import tqdm


PROJECT_ROOT = Path.home() / "data_challenge"

ORIGINAL_PREDICTION_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "predictions"
    / "unlabeled_ensemble"
)

ORIGINAL_PREDICTION_CSV = (
    ORIGINAL_PREDICTION_DIRECTORY
    / "unlabeled_ensemble_predictions.csv"
)

COMPLETED_REVIEW_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "unlabeled_prediction_review"
    / "unlabeled_prediction_review_completed.csv"
)

FINAL_PREDICTION_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "predictions"
    / "unlabeled_ensemble_reviewed_final"
)

FINAL_PREDICTION_CSV = (
    FINAL_PREDICTION_DIRECTORY
    / "unlabeled_ensemble_reviewed_predictions.csv"
)

EXPECTED_IMAGE_COUNT = 30599
EXPECTED_MASK_SHAPE = (512, 512)

FALSE_POSITIVE_LABELS = {
    "false_positive",
    "false positive",
    "false-positive",
    "not_pool",
    "not pool",
    "negative",
    "incorrect",
}


def normalise_text(value) -> str:
    """
    Convert a value into lowercase text with
    consistent spacing.
    """
    return str(value).strip().lower()


def find_column(
    dataframe: pd.DataFrame,
    possible_names: list[str],
) -> str:
    """
    Find the first available column from a list
    of possible column names.
    """
    for column_name in possible_names:
        if column_name in dataframe.columns:
            return column_name

    raise ValueError(
        "None of the required columns were found.\n"
        f"Expected one of: {possible_names}\n"
        f"Available columns: {dataframe.columns.tolist()}"
    )


def get_mask_filename(
    row: pd.Series,
    mask_column: str | None,
    filename_column: str,
) -> str:
    """
    Return the mask filename for a reviewed image.
    """
    if mask_column is not None:
        mask_value = row[mask_column]

        if pd.notna(mask_value):
            mask_filename = Path(
                str(mask_value)
            ).name

            if mask_filename:
                return mask_filename

    image_filename = Path(
        str(row[filename_column])
    ).name

    return f"MSK_{image_filename}"


def validate_input_files() -> None:
    """
    Check that all required input files and
    directories are available.
    """
    if not ORIGINAL_PREDICTION_DIRECTORY.exists():
        raise FileNotFoundError(
            "Original prediction directory not found:\n"
            f"{ORIGINAL_PREDICTION_DIRECTORY}"
        )

    if not ORIGINAL_PREDICTION_CSV.exists():
        raise FileNotFoundError(
            "Original prediction CSV not found:\n"
            f"{ORIGINAL_PREDICTION_CSV}"
        )

    if not COMPLETED_REVIEW_CSV.exists():
        raise FileNotFoundError(
            "Completed review CSV not found:\n"
            f"{COMPLETED_REVIEW_CSV}"
        )


def prepare_final_directory() -> None:
    """
    Create an empty final prediction directory.

    Only the generated reviewed-final directory
    is removed. Original predictions are untouched.
    """
    if FINAL_PREDICTION_DIRECTORY.exists():
        shutil.rmtree(
            FINAL_PREDICTION_DIRECTORY
        )

    FINAL_PREDICTION_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )


def copy_original_masks() -> list[Path]:
    """
    Copy every original TIFF mask into the final
    prediction directory.
    """
    original_mask_paths = sorted(
        ORIGINAL_PREDICTION_DIRECTORY.glob(
            "*.tif"
        )
    )

    if len(original_mask_paths) != EXPECTED_IMAGE_COUNT:
        raise RuntimeError(
            "Unexpected number of original masks.\n"
            f"Expected: {EXPECTED_IMAGE_COUNT}\n"
            f"Found: {len(original_mask_paths)}"
        )

    print(
        "\nCopying original prediction masks..."
    )

    for source_path in tqdm(
        original_mask_paths,
        desc="Copying masks",
    ):
        destination_path = (
            FINAL_PREDICTION_DIRECTORY
            / source_path.name
        )

        shutil.copy2(
            source_path,
            destination_path,
        )

    return original_mask_paths


def main() -> None:
    print("=" * 70)
    print("APPLYING MANUAL UNLABELLED REVIEW")
    print("=" * 70)

    validate_input_files()

    original_dataframe = pd.read_csv(
        ORIGINAL_PREDICTION_CSV
    )

    review_dataframe = pd.read_csv(
        COMPLETED_REVIEW_CSV
    )

    print(
        "\nOriginal prediction rows:",
        len(original_dataframe),
    )

    print(
        "Completed review rows:",
        len(review_dataframe),
    )

    if len(original_dataframe) != EXPECTED_IMAGE_COUNT:
        raise RuntimeError(
            "Unexpected number of rows in the original "
            "prediction CSV.\n"
            f"Expected: {EXPECTED_IMAGE_COUNT}\n"
            f"Found: {len(original_dataframe)}"
        )

    filename_column = find_column(
        review_dataframe,
        [
            "filename",
            "image_filename",
            "image",
        ],
    )

    review_column = find_column(
        review_dataframe,
        [
            "manual_category",
            "review_category",
            "review_label",
            "category",
            "decision",
            "label",
        ],
    )

    mask_column = None

    for possible_mask_column in [
        "mask_path",
        "mask_filename",
        "predicted_mask",
    ]:
        if possible_mask_column in review_dataframe.columns:
            mask_column = possible_mask_column
            break

    review_dataframe[
        "_normalised_review"
    ] = review_dataframe[
        review_column
    ].apply(normalise_text)

    false_positive_dataframe = (
        review_dataframe[
            review_dataframe[
                "_normalised_review"
            ].isin(FALSE_POSITIVE_LABELS)
        ].copy()
    )

    print("\nReview column:", review_column)

    print(
        "False-positive rows found:",
        len(false_positive_dataframe),
    )

    if len(false_positive_dataframe) == 0:
        print(
            "\nReview values found:"
        )

        print(
            review_dataframe[
                review_column
            ].value_counts(
                dropna=False
            )
        )

        raise RuntimeError(
            "No false-positive rows were detected. "
            "Check the review labels in the completed CSV."
        )

    prepare_final_directory()
    copy_original_masks()

    final_dataframe = (
        original_dataframe.copy()
    )

    if "manual_review_category" not in final_dataframe.columns:
        final_dataframe[
            "manual_review_category"
        ] = ""

    if "manually_corrected" not in final_dataframe.columns:
        final_dataframe[
            "manually_corrected"
        ] = False

    corrected_masks = 0
    missing_review_masks = []

    print(
        "\nReplacing reviewed false positives "
        "with empty masks..."
    )

    for _, review_row in tqdm(
        false_positive_dataframe.iterrows(),
        total=len(false_positive_dataframe),
        desc="Applying corrections",
    ):
        image_filename = Path(
            str(review_row[filename_column])
        ).name

        mask_filename = get_mask_filename(
            row=review_row,
            mask_column=mask_column,
            filename_column=filename_column,
        )

        final_mask_path = (
            FINAL_PREDICTION_DIRECTORY
            / mask_filename
        )

        if not final_mask_path.exists():
            missing_review_masks.append(
                mask_filename
            )
            continue

        empty_mask = np.zeros(
            EXPECTED_MASK_SHAPE,
            dtype=np.uint8,
        )

        tiff.imwrite(
            final_mask_path,
            empty_mask,
        )

        original_row_mask = (
            final_dataframe["filename"]
            .astype(str)
            == image_filename
        )

        if not original_row_mask.any():
            raise RuntimeError(
                "Reviewed filename was not found in "
                "the original prediction CSV:\n"
                f"{image_filename}"
            )

        if "contains_pool" in final_dataframe.columns:
            final_dataframe.loc[
                original_row_mask,
                "contains_pool",
            ] = False

        if (
            "cleaned_predicted_pixels"
            in final_dataframe.columns
        ):
            final_dataframe.loc[
                original_row_mask,
                "cleaned_predicted_pixels",
            ] = 0

        final_dataframe.loc[
            original_row_mask,
            "manual_review_category",
        ] = "false_positive"

        final_dataframe.loc[
            original_row_mask,
            "manually_corrected",
        ] = True

        corrected_masks += 1

    if missing_review_masks:
        raise FileNotFoundError(
            "Some reviewed masks were not found:\n"
            + "\n".join(
                sorted(missing_review_masks)
            )
        )

    final_dataframe.to_csv(
        FINAL_PREDICTION_CSV,
        index=False,
    )

    final_mask_paths = list(
        FINAL_PREDICTION_DIRECTORY.glob(
            "*.tif"
        )
    )

    positive_mask_count = 0
    empty_mask_count = 0
    invalid_mask_count = 0

    print(
        "\nChecking final masks..."
    )

    for mask_path in tqdm(
        final_mask_paths,
        desc="Validating final masks",
    ):
        mask = tiff.imread(mask_path)

        if (
            mask.shape != EXPECTED_MASK_SHAPE
            or mask.dtype != np.uint8
            or not set(
                np.unique(mask).tolist()
            ).issubset({0, 255})
        ):
            invalid_mask_count += 1
            continue

        if np.any(mask > 0):
            positive_mask_count += 1
        else:
            empty_mask_count += 1

    if invalid_mask_count > 0:
        raise RuntimeError(
            "Invalid final masks found: "
            f"{invalid_mask_count}"
        )

    if len(final_mask_paths) != EXPECTED_IMAGE_COUNT:
        raise RuntimeError(
            "Final mask count is incorrect.\n"
            f"Expected: {EXPECTED_IMAGE_COUNT}\n"
            f"Found: {len(final_mask_paths)}"
        )

    print("\n" + "=" * 70)
    print("MANUAL REVIEW CORRECTIONS APPLIED")
    print("=" * 70)

    print(
        "Total final masks:",
        len(final_mask_paths),
    )

    print(
        "Corrected false-positive masks:",
        corrected_masks,
    )

    print(
        "Masks containing pools:",
        positive_mask_count,
    )

    print(
        "Empty masks:",
        empty_mask_count,
    )

    print(
        "Invalid masks:",
        invalid_mask_count,
    )

    print("\nOriginal predictions remain here:")
    print(ORIGINAL_PREDICTION_DIRECTORY)

    print("\nReviewed final masks:")
    print(FINAL_PREDICTION_DIRECTORY)

    print("\nReviewed final CSV:")
    print(FINAL_PREDICTION_CSV)


if __name__ == "__main__":
    main()