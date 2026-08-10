from pathlib import Path
import re

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


PROJECT_ROOT = Path.home() / "data_challenge"

INPUT_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "logs"
    / "audited_image_info.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "splits"
OUTPUT_CSV = OUTPUT_DIR / "folds.csv"

NUMBER_OF_FOLDS = 5
RANDOM_SEED = 42


def convert_to_bool(value):
    """Convert CSV boolean values safely."""
    if isinstance(value, bool):
        return value

    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
        "y",
    }


def extract_geographic_group(filename):
    """
    Extract the parent geographic tile from a filename.

    Example:
    dop20rgbi_32_392_5940_2_ni_2020-06-21_9_7.tif

    Geographic group:
    32_392_5940

    All patches and years from the same geographic tile
    will stay in the same fold.
    """
    filename = Path(str(filename)).name

    pattern = r"^dop20rgbi_(\d+)_(\d+)_(\d+)_"
    match = re.match(pattern, filename)

    if match is None:
        raise ValueError(
            f"Could not extract geographic group from filename: {filename}"
        )

    zone = match.group(1)
    x_coordinate = match.group(2)
    y_coordinate = match.group(3)

    return f"{zone}_{x_coordinate}_{y_coordinate}"


def main():
    print("=" * 70)
    print("CREATING GEOGRAPHIC CROSS-VALIDATION FOLDS")
    print("=" * 70)

    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Audited CSV was not found: {INPUT_CSV}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)

    required_columns = {
        "filename",
        "actual_mask_contains_pool",
    }

    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    # Use what is actually present in the masks as the training target.
    # This corrects the four CSV/mask mismatches.
    df["target"] = df["actual_mask_contains_pool"].apply(
        convert_to_bool
    )

    # Keep all patches and years from one location together.
    df["geographic_group"] = df["filename"].apply(
        extract_geographic_group
    )

    print(f"\nTotal rows: {len(df)}")
    print(f"Positive masks: {int(df['target'].sum())}")
    print(f"Negative masks: {int((~df['target']).sum())}")
    print(
        "Unique geographic groups:",
        df["geographic_group"].nunique(),
    )

    df["fold"] = -1

    splitter = StratifiedGroupKFold(
        n_splits=NUMBER_OF_FOLDS,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    split_iterator = splitter.split(
        X=df,
        y=df["target"].astype(int),
        groups=df["geographic_group"],
    )

    for fold_number, (_, validation_positions) in enumerate(
        split_iterator
    ):
        validation_indices = df.index[validation_positions]

        df.loc[validation_indices, "fold"] = fold_number

    if (df["fold"] < 0).any():
        raise RuntimeError(
            "Some rows were not assigned to a fold."
        )

    # Verify that geographic groups never appear in both
    # training and validation for any fold.
    for fold_number in range(NUMBER_OF_FOLDS):
        training_groups = set(
            df.loc[
                df["fold"] != fold_number,
                "geographic_group",
            ]
        )

        validation_groups = set(
            df.loc[
                df["fold"] == fold_number,
                "geographic_group",
            ]
        )

        overlap = training_groups.intersection(validation_groups)

        if overlap:
            raise RuntimeError(
                f"Geographic leakage detected in fold "
                f"{fold_number}: {sorted(overlap)[:10]}"
            )

    summary = (
        df.groupby("fold")
        .agg(
            total_images=("filename", "size"),
            positive_images=("target", "sum"),
            geographic_groups=(
                "geographic_group",
                "nunique",
            ),
        )
        .reset_index()
    )

    summary["negative_images"] = (
        summary["total_images"]
        - summary["positive_images"]
    )

    summary["positive_percentage"] = (
        summary["positive_images"]
        / summary["total_images"]
        * 100
    )

    summary["positive_images"] = (
        summary["positive_images"].astype(int)
    )

    print("\nFold distribution:")
    print(summary.to_string(index=False))

    print("\nChecking geographic leakage:")

    for fold_number in range(NUMBER_OF_FOLDS):
        print(f"Fold {fold_number}: no geographic overlap")

    output_columns = [
        "filename",
        "mask_path",
        "contains_pool",
        "actual_mask_contains_pool",
        "target",
        "positive_mask_pixels",
        "mask_components",
        "geographic_group",
        "fold",
    ]

    extra_columns = [
        column
        for column in df.columns
        if column not in output_columns
    ]

    df = df[output_columns + extra_columns]

    df.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    summary_path = OUTPUT_DIR / "fold_summary.csv"

    summary.to_csv(
        summary_path,
        index=False,
    )

    print(f"\nFold CSV saved to: {OUTPUT_CSV}")
    print(f"Fold summary saved to: {summary_path}")
    print("\nFold creation completed successfully.")


if __name__ == "__main__":
    main()
