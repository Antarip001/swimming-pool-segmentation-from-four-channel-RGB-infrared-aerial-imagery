from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile as tiff
from tqdm import tqdm


PROJECT_ROOT = Path.home() / "data_challenge"

IMAGE_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "unlabeled"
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

FIGURE_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "unlabeled_prediction_review"
)

# Create 50 review figures.
NUMBER_OF_IMAGES = 50
RANDOM_SEED = 42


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


def scale_rgb_for_display(
    rgb_image: np.ndarray,
) -> np.ndarray:
    """
    Scale an RGB image into the range zero to one
    for Matplotlib display.
    """
    rgb_image = rgb_image.astype(np.float32)

    minimum = float(rgb_image.min())
    maximum = float(rgb_image.max())

    if maximum > minimum:
        rgb_image = (
            rgb_image - minimum
        ) / (
            maximum - minimum
        )

    return np.clip(
        rgb_image,
        0.0,
        1.0,
    )


def create_review_figure(
    image_path: Path,
    mask_path: Path,
    output_path: Path,
    maximum_probability: float,
    predicted_pixels: int,
) -> None:
    """
    Create one figure containing RGB, infrared,
    prediction mask and RGB-mask overlay.
    """
    image = tiff.imread(image_path)
    mask = tiff.imread(mask_path)

    rgb_image = scale_rgb_for_display(
        image[..., :3]
    )

    infrared = image[..., 3]

    binary_mask = mask > 0

    overlay = rgb_image.copy()

    # Mark predicted pool pixels in red.
    overlay[binary_mask, 0] = 1.0
    overlay[binary_mask, 1] *= 0.25
    overlay[binary_mask, 2] *= 0.25

    figure, axes = plt.subplots(
        1,
        4,
        figsize=(18, 5),
    )

    axes[0].imshow(rgb_image)
    axes[0].set_title("RGB image")
    axes[0].axis("off")

    axes[1].imshow(
        infrared,
        cmap="gray",
    )
    axes[1].set_title("Infrared")
    axes[1].axis("off")

    axes[2].imshow(
        binary_mask,
        cmap="gray",
        vmin=0,
        vmax=1,
    )
    axes[2].set_title(
        f"Predicted mask\n"
        f"pixels={predicted_pixels}"
    )
    axes[2].axis("off")

    axes[3].imshow(overlay)
    axes[3].set_title(
        f"Prediction overlay\n"
        f"maximum probability="
        f"{maximum_probability:.4f}"
    )
    axes[3].axis("off")

    figure.suptitle(
        image_path.name,
        fontsize=12,
    )

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figure)


def main() -> None:
    print("=" * 70)
    print("REVIEWING UNLABELLED POSITIVE PREDICTIONS")
    print("=" * 70)

    if not PREDICTION_CSV.exists():
        raise FileNotFoundError(
            f"Prediction CSV not found: "
            f"{PREDICTION_CSV}"
        )

    FIGURE_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe = pd.read_csv(
        PREDICTION_CSV
    )

    dataframe["contains_pool"] = (
        dataframe["contains_pool"]
        .apply(convert_to_bool)
    )

    positive_dataframe = dataframe[
        dataframe["contains_pool"]
    ].copy()

    if len(positive_dataframe) == 0:
        raise RuntimeError(
            "No positive predictions were found."
        )

    print(
        "\nTotal positive predictions:",
        len(positive_dataframe),
    )

    # Select a mixture of:
    # 1. largest predicted masks,
    # 2. smallest retained masks,
    # 3. random positive predictions.
    number_per_group = (
        NUMBER_OF_IMAGES // 3
    )

    largest_predictions = (
        positive_dataframe
        .nlargest(
            number_per_group,
            "cleaned_predicted_pixels",
        )
    )

    smallest_predictions = (
        positive_dataframe
        .nsmallest(
            number_per_group,
            "cleaned_predicted_pixels",
        )
    )

    remaining_number = (
        NUMBER_OF_IMAGES
        - len(largest_predictions)
        - len(smallest_predictions)
    )

    excluded_indices = set(
        largest_predictions.index
    ) | set(
        smallest_predictions.index
    )

    remaining_dataframe = (
        positive_dataframe.loc[
            ~positive_dataframe.index.isin(
                excluded_indices
            )
        ]
    )

    random_predictions = (
        remaining_dataframe.sample(
            n=min(
                remaining_number,
                len(remaining_dataframe),
            ),
            random_state=RANDOM_SEED,
        )
    )

    selected_dataframe = pd.concat(
        [
            largest_predictions,
            smallest_predictions,
            random_predictions,
        ],
        ignore_index=True,
    )

    selected_dataframe = (
        selected_dataframe
        .drop_duplicates(
            subset="filename"
        )
        .reset_index(drop=True)
    )

    review_records = []

    for review_index, row in tqdm(
        selected_dataframe.iterrows(),
        total=len(selected_dataframe),
        desc="Creating review figures",
    ):
        image_path = (
            IMAGE_DIRECTORY
            / str(row["filename"])
        )

        mask_path = (
            PREDICTION_DIRECTORY
            / str(row["mask_path"])
        )

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        if not mask_path.exists():
            raise FileNotFoundError(
                f"Mask not found: {mask_path}"
            )

        figure_filename = (
            f"review_{review_index + 1:03d}_"
            f"{Path(row['filename']).stem}.png"
        )

        figure_path = (
            FIGURE_DIRECTORY
            / figure_filename
        )

        create_review_figure(
            image_path=image_path,
            mask_path=mask_path,
            output_path=figure_path,
            maximum_probability=float(
                row["maximum_probability"]
            ),
            predicted_pixels=int(
                row["cleaned_predicted_pixels"]
            ),
        )

        review_records.append(
            {
                "review_number": review_index + 1,
                "filename": row["filename"],
                "mask_path": row["mask_path"],
                "figure_path": figure_filename,
                "maximum_probability": (
                    row["maximum_probability"]
                ),
                "predicted_pixels": (
                    row["cleaned_predicted_pixels"]
                ),
                "manual_category": "",
                "manual_comment": "",
            }
        )

    review_csv = (
        FIGURE_DIRECTORY
        / "unlabeled_prediction_review.csv"
    )

    pd.DataFrame(
        review_records
    ).to_csv(
        review_csv,
        index=False,
    )

    print("\nReview figures created:", len(review_records))

    print("\nFigure directory:")
    print(FIGURE_DIRECTORY)

    print("\nReview CSV:")
    print(review_csv)


if __name__ == "__main__":
    main()