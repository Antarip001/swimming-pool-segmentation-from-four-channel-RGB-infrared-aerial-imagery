from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path.home() / "data_challenge"

ORIGINAL_FOLD_CSV = (
    PROJECT_ROOT
    / "data"
    / "splits"
    / "folds.csv"
)

REVIEW_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "logs"
    / "hard_negative_review_completed.csv"
)

OUTPUT_FOLD_CSV = (
    PROJECT_ROOT
    / "data"
    / "splits"
    / "folds_hardnegative_clean.csv"
)

VALIDATION_FOLD = 0


def main() -> None:
    print("=" * 70)
    print("CREATING CLEAN HARD-NEGATIVE TRAINING SPLIT")
    print("=" * 70)

    if not ORIGINAL_FOLD_CSV.exists():
        raise FileNotFoundError(
            f"Original fold CSV not found: "
            f"{ORIGINAL_FOLD_CSV}"
        )

    if not REVIEW_CSV.exists():
        raise FileNotFoundError(
            f"Completed review CSV not found: "
            f"{REVIEW_CSV}"
        )

    folds = pd.read_csv(ORIGINAL_FOLD_CSV)
    review = pd.read_csv(REVIEW_CSV)

    required_fold_columns = {
        "filename",
        "fold",
        "target",
    }

    missing_fold_columns = (
        required_fold_columns.difference(
            folds.columns
        )
    )

    if missing_fold_columns:
        raise ValueError(
            "Fold CSV is missing columns: "
            f"{sorted(missing_fold_columns)}"
        )

    required_review_columns = {
        "filename",
        "manual_category",
        "confirmed_negative",
    }

    missing_review_columns = (
        required_review_columns.difference(
            review.columns
        )
    )

    if missing_review_columns:
        raise ValueError(
            "Review CSV is missing columns: "
            f"{sorted(missing_review_columns)}"
        )

    review["is_confirmed_negative"] = (
        review["confirmed_negative"]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("true")
    )

    confirmed_negative_filenames = set(
        review.loc[
            review["is_confirmed_negative"],
            "filename",
        ]
        .astype(str)
        .tolist()
    )

    suspicious_filenames = set(
        review.loc[
            ~review["is_confirmed_negative"],
            "filename",
        ]
        .astype(str)
        .tolist()
    )

    reviewed_filenames = set(
        review["filename"]
        .astype(str)
        .tolist()
    )

    fold_filenames = set(
        folds["filename"]
        .astype(str)
        .tolist()
    )

    missing_reviewed_files = (
        reviewed_filenames
        - fold_filenames
    )

    if missing_reviewed_files:
        raise RuntimeError(
            "Some reviewed filenames were not found "
            "inside folds.csv:\n"
            + "\n".join(
                sorted(missing_reviewed_files)
            )
        )

    suspicious_rows = folds[
        folds["filename"]
        .astype(str)
        .isin(suspicious_filenames)
    ]

    validation_overlap = suspicious_rows[
        suspicious_rows["fold"]
        == VALIDATION_FOLD
    ]

    if len(validation_overlap) > 0:
        raise RuntimeError(
            "A suspicious reviewed image was found "
            "inside the validation fold. The validation "
            "set must not be modified."
        )

    original_training = folds[
        folds["fold"] != VALIDATION_FOLD
    ]

    original_validation = folds[
        folds["fold"] == VALIDATION_FOLD
    ]

    cleaned_folds = folds[
        ~folds["filename"]
        .astype(str)
        .isin(suspicious_filenames)
    ].copy()

    cleaned_training = cleaned_folds[
        cleaned_folds["fold"] != VALIDATION_FOLD
    ]

    cleaned_validation = cleaned_folds[
        cleaned_folds["fold"] == VALIDATION_FOLD
    ]

    remaining_confirmed_negatives = set(
        cleaned_training.loc[
            cleaned_training["filename"]
            .astype(str)
            .isin(confirmed_negative_filenames),
            "filename",
        ]
        .astype(str)
        .tolist()
    )

    if (
        remaining_confirmed_negatives
        != confirmed_negative_filenames
    ):
        raise RuntimeError(
            "Not all confirmed hard negatives remain "
            "inside the cleaned training data."
        )

    OUTPUT_FOLD_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    cleaned_folds.to_csv(
        OUTPUT_FOLD_CSV,
        index=False,
    )

    print("\nReviewed candidates:", len(review))
    print(
        "Confirmed safe negatives:",
        len(confirmed_negative_filenames),
    )
    print(
        "Suspicious images removed:",
        len(suspicious_filenames),
    )

    print("\nOriginal training images:")
    print(len(original_training))

    print("Cleaned training images:")
    print(len(cleaned_training))

    print("Original validation images:")
    print(len(original_validation))

    print("Cleaned validation images:")
    print(len(cleaned_validation))

    training_targets = (
        cleaned_training["target"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes", "y"})
    )

    print(
        "\nCleaned training positive images:",
        int(training_targets.sum()),
    )

    print(
        "Cleaned training negative images:",
        int((~training_targets).sum()),
    )

    print("\nRemoved categories:")

    print(
        review.loc[
            ~review["is_confirmed_negative"],
            "manual_category",
        ]
        .fillna("uncertain")
        .value_counts()
        .to_string()
    )

    print("\nClean fold CSV saved to:")
    print(OUTPUT_FOLD_CSV)


if __name__ == "__main__":
    main()