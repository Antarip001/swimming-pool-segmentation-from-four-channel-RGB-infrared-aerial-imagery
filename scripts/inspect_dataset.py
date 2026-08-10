from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import tifffile as tiff
from tqdm import tqdm


PROJECT_ROOT = Path.home() / "data_challenge"

LABELED_DIR = (
    PROJECT_ROOT
    / "incoming"
    / "basis"
    / "Data-Challenge - Basis"
    / "data"
    / "labeled"
)

IMAGE_DIR = LABELED_DIR / "imgs"
MASK_DIR = LABELED_DIR / "msks"
CSV_PATH = LABELED_DIR / "image_info.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "logs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def convert_to_bool(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
        "y",
    }


def resolve_file(base_directory, value):
    path = Path(str(value))

    if path.is_absolute():
        return path

    return base_directory / path


def main():
    print("=" * 70)
    print("DATASET AUDIT")
    print("=" * 70)

    print(f"\nCSV path:   {CSV_PATH}")
    print(f"Image path: {IMAGE_DIR}")
    print(f"Mask path:  {MASK_DIR}")

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")

    if not MASK_DIR.exists():
        raise FileNotFoundError(f"Mask directory not found: {MASK_DIR}")

    df = pd.read_csv(CSV_PATH)

    print(f"\nNumber of CSV rows: {len(df)}")
    print(f"Number of unique image filenames: {df['filename'].nunique()}")
    print(f"Number of unique mask paths: {df['mask_path'].nunique()}")

    df["csv_contains_pool"] = df["contains_pool"].apply(convert_to_bool)

    print("\nCSV label distribution:")
    print(df["csv_contains_pool"].value_counts(dropna=False))

    duplicate_images = df[df["filename"].duplicated(keep=False)]

    print(f"\nDuplicate image rows: {len(duplicate_images)}")

    if len(duplicate_images) > 0:
        duplicate_path = OUTPUT_DIR / "duplicate_images.csv"
        duplicate_images.to_csv(duplicate_path, index=False)
        print(f"Duplicate rows saved to: {duplicate_path}")

    missing_images = []
    missing_masks = []

    image_shapes = Counter()
    image_dtypes = Counter()

    print("\nChecking image files...")

    for _, row in tqdm(df.iterrows(), total=len(df)):
        image_path = resolve_file(IMAGE_DIR, row["filename"])

        if not image_path.exists():
            missing_images.append(
                {
                    "filename": row["filename"],
                    "expected_path": str(image_path),
                }
            )
            continue

        try:
            with tiff.TiffFile(image_path) as tif:
                image_shape = tuple(tif.series[0].shape)
                image_dtype = str(tif.series[0].dtype)

            image_shapes[image_shape] += 1
            image_dtypes[image_dtype] += 1

        except Exception as error:
            missing_images.append(
                {
                    "filename": row["filename"],
                    "expected_path": str(image_path),
                    "error": str(error),
                }
            )

    print("\nImage shapes:")
    for shape, count in image_shapes.items():
        print(f"{shape}: {count}")

    print("\nImage data types:")
    for dtype, count in image_dtypes.items():
        print(f"{dtype}: {count}")

    mask_information = {}

    print("\nChecking unique mask files...")

    for mask_name in tqdm(df["mask_path"].dropna().unique()):
        mask_path = resolve_file(MASK_DIR, mask_name)

        if not mask_path.exists():
            missing_masks.append(
                {
                    "mask_path": mask_name,
                    "expected_path": str(mask_path),
                }
            )
            continue

        try:
            mask = tiff.imread(mask_path)

            positive_mask = mask > 0
            positive_pixels = int(np.count_nonzero(positive_mask))

            number_of_components = 0

            if positive_pixels > 0:
                component_mask = positive_mask.astype(np.uint8)

                number_of_labels, _ = cv2.connectedComponents(
                    component_mask,
                    connectivity=8,
                )

                number_of_components = number_of_labels - 1

            mask_information[str(mask_name)] = {
                "shape": tuple(mask.shape),
                "dtype": str(mask.dtype),
                "unique_values": np.unique(mask).tolist(),
                "positive_pixels": positive_pixels,
                "actual_contains_pool": positive_pixels > 0,
                "components": number_of_components,
            }

        except Exception as error:
            missing_masks.append(
                {
                    "mask_path": mask_name,
                    "expected_path": str(mask_path),
                    "error": str(error),
                }
            )

    actual_labels = []
    positive_pixel_counts = []
    component_counts = []

    for _, row in df.iterrows():
        mask_name = str(row["mask_path"])

        info = mask_information.get(mask_name)

        if info is None:
            actual_labels.append(False)
            positive_pixel_counts.append(0)
            component_counts.append(0)
        else:
            actual_labels.append(info["actual_contains_pool"])
            positive_pixel_counts.append(info["positive_pixels"])
            component_counts.append(info["components"])

    df["actual_mask_contains_pool"] = actual_labels
    df["positive_mask_pixels"] = positive_pixel_counts
    df["mask_components"] = component_counts

    mismatches = df[
        df["csv_contains_pool"] != df["actual_mask_contains_pool"]
    ].copy()

    print("\n" + "=" * 70)
    print("AUDIT RESULTS")
    print("=" * 70)

    print(f"\nMissing images: {len(missing_images)}")
    print(f"Missing masks: {len(missing_masks)}")

    print("\nActual mask distribution:")
    print(df["actual_mask_contains_pool"].value_counts(dropna=False))

    print(
        "\nCSV/mask label mismatches:",
        len(mismatches),
    )

    if len(mismatches) > 0:
        mismatch_path = OUTPUT_DIR / "label_mismatches.csv"

        mismatch_columns = [
            "filename",
            "mask_path",
            "contains_pool",
            "csv_contains_pool",
            "actual_mask_contains_pool",
            "positive_mask_pixels",
            "mask_components",
        ]

        mismatches[mismatch_columns].to_csv(
            mismatch_path,
            index=False,
        )

        print(f"Mismatch details saved to: {mismatch_path}")

        print("\nMismatch rows:")
        print(mismatches[mismatch_columns].to_string(index=False))

    positive_masks = df[df["actual_mask_contains_pool"]].copy()

    if len(positive_masks) > 0:
        print("\nPositive-mask pixel statistics:")
        print(
            positive_masks["positive_mask_pixels"].describe()
        )

        print("\nConnected-component statistics:")
        print(
            positive_masks["mask_components"].describe()
        )

    if missing_images:
        missing_images_path = OUTPUT_DIR / "missing_images.csv"
        pd.DataFrame(missing_images).to_csv(
            missing_images_path,
            index=False,
        )
        print(f"\nMissing-image details saved to: {missing_images_path}")

    if missing_masks:
        missing_masks_path = OUTPUT_DIR / "missing_masks.csv"
        pd.DataFrame(missing_masks).to_csv(
            missing_masks_path,
            index=False,
        )
        print(f"Missing-mask details saved to: {missing_masks_path}")

    audited_csv_path = OUTPUT_DIR / "audited_image_info.csv"

    df.to_csv(
        audited_csv_path,
        index=False,
    )

    print(f"\nAudited CSV saved to: {audited_csv_path}")

    print("\nDataset audit completed.")


if __name__ == "__main__":
    main()
