from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile as tiff
from tqdm import tqdm


PROJECT_ROOT = Path.home() / "data_challenge"

INPUT_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "experiments"
    / "ensemble_vs_baseline"
    / "presence_changed_predictions.csv"
)

IMAGE_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "unlabeled"
    / "imgs"
)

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
    / "figures"
    / "ensemble_presence_review"
)

REVIEW_CSV = (
    OUTPUT_DIRECTORY
    / "ensemble_presence_review.csv"
)

EXPECTED_IMAGE_SHAPE = (512, 512)


def normalize_channel(
    channel: np.ndarray,
) -> np.ndarray:
    """
    Convert an image channel into a displayable
    floating-point range between zero and one.
    """
    channel = channel.astype(np.float32)

    lower_value = np.percentile(
        channel,
        2,
    )

    upper_value = np.percentile(
        channel,
        98,
    )

    if upper_value <= lower_value:
        minimum_value = float(channel.min())
        maximum_value = float(channel.max())

        if maximum_value <= minimum_value:
            return np.zeros_like(
                channel,
                dtype=np.float32,
            )

        return (
            channel - minimum_value
        ) / (
            maximum_value - minimum_value
        )

    normalized = (
        channel - lower_value
    ) / (
        upper_value - lower_value
    )

    return np.clip(
        normalized,
        0.0,
        1.0,
    )


def create_rgb_image(
    image: np.ndarray,
) -> np.ndarray:
    """
    Convert the first three image channels into a
    normalized RGB image.
    """
    rgb = np.zeros(
        image.shape[:2] + (3,),
        dtype=np.float32,
    )

    for channel_index in range(3):
        rgb[..., channel_index] = (
            normalize_channel(
                image[..., channel_index]
            )
        )

    return rgb


def create_overlay(
    rgb: np.ndarray,
    binary_mask: np.ndarray,
) -> np.ndarray:
    """
    Place a visible mask overlay on an RGB image.
    """
    overlay = rgb.copy()

    mask = binary_mask.astype(bool)

    overlay[mask, 0] = 1.0
    overlay[mask, 1] *= 0.35
    overlay[mask, 2] *= 0.35

    return overlay


def validate_paths() -> None:
    """
    Confirm that all required files and directories
    exist before creating figures.
    """
    required_paths = [
        INPUT_CSV,
        IMAGE_DIRECTORY,
        BASELINE_DIRECTORY,
        ENSEMBLE_DIRECTORY,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Required path not found:\n{path}"
            )


def main() -> None:
    print("=" * 70)
    print("CREATING ENSEMBLE PRESENCE-CHANGE REVIEW")
    print("=" * 70)

    validate_paths()

    dataframe = pd.read_csv(
        INPUT_CSV
    )

    print(
        "\nPresence-changed images:",
        len(dataframe),
    )

    if len(dataframe) != 140:
        print(
            "Warning: Expected approximately 140 "
            f"rows, found {len(dataframe)}."
        )

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    review_records = []

    progress_bar = tqdm(
        dataframe.itertuples(index=False),
        total=len(dataframe),
        desc="Creating review figures",
    )

    for review_number, row in enumerate(
        progress_bar,
        start=1,
    ):
        filename = str(row.filename)
        mask_filename = str(row.mask_filename)

        image_path = (
            IMAGE_DIRECTORY
            / filename
        )

        baseline_mask_path = (
            BASELINE_DIRECTORY
            / mask_filename
        )

        ensemble_mask_path = (
            ENSEMBLE_DIRECTORY
            / mask_filename
        )

        for required_path in [
            image_path,
            baseline_mask_path,
            ensemble_mask_path,
        ]:
            if not required_path.exists():
                raise FileNotFoundError(
                    f"File not found:\n{required_path}"
                )

        image = tiff.imread(
            image_path
        )

        baseline_mask = tiff.imread(
            baseline_mask_path
        )

        ensemble_mask = tiff.imread(
            ensemble_mask_path
        )

        if image.ndim != 3 or image.shape[2] != 4:
            raise ValueError(
                f"Expected four-channel image, found "
                f"{image.shape} for {filename}"
            )

        if baseline_mask.shape != EXPECTED_IMAGE_SHAPE:
            raise ValueError(
                f"Invalid baseline mask shape for "
                f"{filename}: {baseline_mask.shape}"
            )

        if ensemble_mask.shape != EXPECTED_IMAGE_SHAPE:
            raise ValueError(
                f"Invalid ensemble mask shape for "
                f"{filename}: {ensemble_mask.shape}"
            )

        baseline_binary = (
            baseline_mask > 0
        )

        ensemble_binary = (
            ensemble_mask > 0
        )

        rgb = create_rgb_image(
            image
        )

        infrared = normalize_channel(
            image[..., 3]
        )

        baseline_overlay = create_overlay(
            rgb=rgb,
            binary_mask=baseline_binary,
        )

        ensemble_overlay = create_overlay(
            rgb=rgb,
            binary_mask=ensemble_binary,
        )

        difference_mask = (
            baseline_binary.astype(np.int8)
            - ensemble_binary.astype(np.int8)
        )

        figure, axes = plt.subplots(
            1,
            5,
            figsize=(20, 5),
        )

        axes[0].imshow(rgb)
        axes[0].set_title("RGB image")

        axes[1].imshow(
            infrared,
            cmap="gray",
        )
        axes[1].set_title("Infrared")

        axes[2].imshow(
            baseline_overlay
        )
        axes[2].set_title(
            "Baseline overlay\n"
            f"{int(row.baseline_pixels):,} pixels"
        )

        axes[3].imshow(
            ensemble_overlay
        )
        axes[3].set_title(
            "Ensemble overlay\n"
            f"{int(row.ensemble_pixels):,} pixels"
        )

        axes[4].imshow(
            difference_mask,
            cmap="bwr",
            vmin=-1,
            vmax=1,
        )
        axes[4].set_title(
            "Difference\n"
            "Red: baseline only\n"
            "Blue: ensemble only"
        )

        for axis in axes:
            axis.axis("off")

        figure.suptitle(
            f"Review {review_number:03d}: "
            f"{row.status}\n{filename}",
            fontsize=12,
        )

        figure.tight_layout(
            rect=[0, 0, 1, 0.90]
        )

        safe_name = Path(
            filename
        ).stem

        figure_filename = (
            f"review_{review_number:03d}_"
            f"{safe_name}.png"
        )

        figure_path = (
            OUTPUT_DIRECTORY
            / figure_filename
        )

        figure.savefig(
            figure_path,
            dpi=150,
            bbox_inches="tight",
        )

        plt.close(figure)

        review_records.append(
            {
                "review_number": review_number,
                "filename": filename,
                "mask_filename": mask_filename,
                "status": row.status,
                "baseline_pixels": int(
                    row.baseline_pixels
                ),
                "ensemble_pixels": int(
                    row.ensemble_pixels
                ),
                "changed_pixels": int(
                    row.changed_pixels
                ),
                "mask_iou": float(
                    row.mask_iou
                ),
                "figure_filename": (
                    figure_filename
                ),
                "manual_preference": "",
                "manual_comment": "",
            }
        )

    review_dataframe = pd.DataFrame(
        review_records
    )

    review_dataframe.to_csv(
        REVIEW_CSV,
        index=False,
    )

    print("\n" + "=" * 70)
    print("REVIEW FIGURES CREATED")
    print("=" * 70)

    print(
        "Review figures:",
        len(review_dataframe),
    )

    print("\nReview directory:")
    print(OUTPUT_DIRECTORY)

    print("\nReview CSV:")
    print(REVIEW_CSV)

    print(
        "\nAllowed manual_preference values:"
    )

    print("  ensemble_better")
    print("  baseline_better")
    print("  both_wrong")
    print("  both_acceptable")
    print("  uncertain")


if __name__ == "__main__":
    main()