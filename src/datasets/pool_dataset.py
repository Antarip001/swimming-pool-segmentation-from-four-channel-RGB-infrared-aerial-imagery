from pathlib import Path
from typing import Optional

import albumentations as A
import numpy as np
import pandas as pd
import tifffile as tiff
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset


CHANNEL_MEAN = (
    0.3679258204214848,
    0.4128155951386397,
    0.38331029520829574,
    0.4751527866711752,
)

CHANNEL_STD = (
    0.17922727172388417,
    0.14654575064742686,
    0.13389793393919003,
    0.20872813609474603,
)


def convert_to_bool(value) -> bool:
    """
    Safely convert CSV values such as True, False, 1 and 0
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


def scale_image_to_float32(image: np.ndarray) -> np.ndarray:
    """
    Convert an image to float32 with values between 0 and 1.
    """
    if np.issubdtype(image.dtype, np.integer):
        maximum_value = np.iinfo(image.dtype).max
        image = image.astype(np.float32) / maximum_value
    else:
        image = image.astype(np.float32)

        if image.max() > 1.0:
            image = image / image.max()

    return image


def get_training_transform() -> A.Compose:
    """
    Training augmentations for top-down RGBI aerial imagery.

    The image and mask receive the same geometric transformations.
    The image is then normalized using the training-set channel
    mean and standard deviation.
    """
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Normalize(
                mean=CHANNEL_MEAN,
                std=CHANNEL_STD,
                max_pixel_value=1.0,
            ),
            ToTensorV2(),
        ]
    )


def get_validation_transform() -> A.Compose:
    """
    Validation normalization without random augmentation.
    """
    return A.Compose(
        [
            A.Normalize(
                mean=CHANNEL_MEAN,
                std=CHANNEL_STD,
                max_pixel_value=1.0,
            ),
            ToTensorV2(),
        ]
    )


class PoolSegmentationDataset(Dataset):
    """
    PyTorch dataset for the OOWV swimming-pool segmentation data.

    Each item contains:

    image:
        Four-channel RGBI tensor with shape
        [4, height, width].

    mask:
        Binary segmentation mask with shape
        [1, height, width].

    target:
        Image-level label. One means that the mask contains
        at least one pool pixel.

    filename:
        Original image filename.
    """

    def __init__(
        self,
        csv_path: Path | str,
        image_directory: Path | str,
        mask_directory: Path | str,
        fold: int,
        mode: str,
        transform: Optional[A.Compose] = None,
    ):
        self.csv_path = Path(csv_path)
        self.image_directory = Path(image_directory)
        self.mask_directory = Path(mask_directory)
        self.fold = fold
        self.mode = mode.lower()
        self.transform = transform

        if self.mode not in {"train", "validation"}:
            raise ValueError(
                "mode must be either 'train' or 'validation'."
            )

        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"Fold CSV not found: {self.csv_path}"
            )

        if not self.image_directory.exists():
            raise FileNotFoundError(
                f"Image directory not found: "
                f"{self.image_directory}"
            )

        if not self.mask_directory.exists():
            raise FileNotFoundError(
                f"Mask directory not found: "
                f"{self.mask_directory}"
            )

        dataframe = pd.read_csv(self.csv_path)

        required_columns = {
            "filename",
            "mask_path",
            "fold",
            "target",
        }

        missing_columns = required_columns.difference(
            dataframe.columns
        )

        if missing_columns:
            raise ValueError(
                f"Missing required CSV columns: "
                f"{sorted(missing_columns)}"
            )

        dataframe["target"] = dataframe["target"].apply(
            convert_to_bool
        )

        if self.mode == "train":
            dataframe = dataframe[
                dataframe["fold"] != self.fold
            ]
        else:
            dataframe = dataframe[
                dataframe["fold"] == self.fold
            ]

        self.dataframe = dataframe.reset_index(drop=True)

        if len(self.dataframe) == 0:
            raise RuntimeError(
                f"No samples were found for mode={self.mode}, "
                f"fold={self.fold}."
            )

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index: int) -> dict:
        row = self.dataframe.iloc[index]

        filename = str(row["filename"])
        mask_filename = str(row["mask_path"])

        image_path = self.image_directory / filename
        mask_path = self.mask_directory / mask_filename

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image file not found: {image_path}"
            )

        if not mask_path.exists():
            raise FileNotFoundError(
                f"Mask file not found: {mask_path}"
            )

        image = tiff.imread(image_path)
        mask = tiff.imread(mask_path)

        if image.ndim != 3:
            raise ValueError(
                f"Expected a three-dimensional image, "
                f"but received shape {image.shape} for "
                f"{filename}."
            )

        if image.shape[2] != 4:
            raise ValueError(
                f"Expected four RGBI channels, "
                f"but received shape {image.shape} for "
                f"{filename}."
            )

        if mask.ndim == 3:
            mask = mask[..., 0]

        if mask.ndim != 2:
            raise ValueError(
                f"Expected a two-dimensional mask, "
                f"but received shape {mask.shape} for "
                f"{mask_filename}."
            )

        if image.shape[:2] != mask.shape:
            raise ValueError(
                f"Image and mask dimensions do not match: "
                f"image={image.shape[:2]}, "
                f"mask={mask.shape}, "
                f"filename={filename}."
            )

        image = scale_image_to_float32(image)

        # Convert all non-zero mask pixels to one.
        mask = (mask > 0).astype(np.float32)

        if self.transform is not None:
            transformed = self.transform(
                image=image,
                mask=mask,
            )

            image = transformed["image"]
            mask = transformed["mask"]
        else:
            image = torch.from_numpy(
                np.transpose(image, (2, 0, 1))
            )

            mask = torch.from_numpy(mask)

        image = image.float()
        mask = mask.float()

        if mask.ndim == 2:
            mask = mask.unsqueeze(0)

        target = torch.tensor(
            float(row["target"]),
            dtype=torch.float32,
        )

        return {
            "image": image,
            "mask": mask,
            "target": target,
            "filename": filename,
        }