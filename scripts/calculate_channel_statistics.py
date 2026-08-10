from pathlib import Path

import numpy as np
import pandas as pd
import tifffile as tiff
from tqdm import tqdm


PROJECT_ROOT = Path.home() / "data_challenge"

FOLD_CSV = PROJECT_ROOT / "data" / "splits" / "folds.csv"

IMAGE_DIRECTORY = (
    PROJECT_ROOT
    / "incoming"
    / "basis"
    / "Data-Challenge - Basis"
    / "data"
    / "labeled"
    / "imgs"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "logs"
    / "channel_statistics.txt"
)

VALIDATION_FOLD = 0


def scale_image(image: np.ndarray) -> np.ndarray:
    """
    Convert integer TIFF images to float64 values between 0 and 1.
    """
    if np.issubdtype(image.dtype, np.integer):
        maximum_value = np.iinfo(image.dtype).max
        return image.astype(np.float64) / maximum_value

    image = image.astype(np.float64)

    if image.max() > 1.0:
        image = image / image.max()

    return image


def main():
    print("=" * 70)
    print("CALCULATING RGBI CHANNEL STATISTICS")
    print("=" * 70)

    if not FOLD_CSV.exists():
        raise FileNotFoundError(f"Fold CSV not found: {FOLD_CSV}")

    if not IMAGE_DIRECTORY.exists():
        raise FileNotFoundError(
            f"Image directory not found: {IMAGE_DIRECTORY}"
        )

    dataframe = pd.read_csv(FOLD_CSV)

    # Calculate statistics only from the training part of fold 0.
    training_dataframe = dataframe[
        dataframe["fold"] != VALIDATION_FOLD
    ].reset_index(drop=True)

    print(f"\nTraining images: {len(training_dataframe)}")
    print(f"Validation fold excluded: {VALIDATION_FOLD}")

    channel_sum = np.zeros(4, dtype=np.float64)
    channel_squared_sum = np.zeros(4, dtype=np.float64)
    total_pixels = 0

    for filename in tqdm(training_dataframe["filename"]):
        image_path = IMAGE_DIRECTORY / str(filename)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image was not found: {image_path}"
            )

        image = tiff.imread(image_path)

        if image.ndim != 3 or image.shape[2] != 4:
            raise ValueError(
                f"Expected RGBI image with four channels, "
                f"but received {image.shape} for {filename}"
            )

        image = scale_image(image)

        flattened = image.reshape(-1, 4)

        channel_sum += flattened.sum(axis=0)
        channel_squared_sum += np.square(flattened).sum(axis=0)

        total_pixels += flattened.shape[0]

    means = channel_sum / total_pixels

    variances = (
        channel_squared_sum / total_pixels
        - np.square(means)
    )

    variances = np.maximum(variances, 0.0)
    standard_deviations = np.sqrt(variances)

    channel_names = ["Red", "Green", "Blue", "Infrared"]

    print("\nChannel statistics:")

    lines = []

    for channel_name, mean, standard_deviation in zip(
        channel_names,
        means,
        standard_deviations,
    ):
        line = (
            f"{channel_name}: "
            f"mean={mean:.10f}, "
            f"std={standard_deviation:.10f}"
        )

        print(line)
        lines.append(line)

    print("\nPython values:")

    mean_tuple = tuple(float(value) for value in means)
    std_tuple = tuple(
        float(value) for value in standard_deviations
    )

    print("MEAN =", mean_tuple)
    print("STD =", std_tuple)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        output_file.write(
            f"Validation fold excluded: {VALIDATION_FOLD}\n"
        )
        output_file.write(
            f"Training images: {len(training_dataframe)}\n\n"
        )

        for line in lines:
            output_file.write(line + "\n")

        output_file.write("\n")
        output_file.write(f"MEAN = {mean_tuple}\n")
        output_file.write(f"STD = {std_tuple}\n")

    print(f"\nStatistics saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
















































