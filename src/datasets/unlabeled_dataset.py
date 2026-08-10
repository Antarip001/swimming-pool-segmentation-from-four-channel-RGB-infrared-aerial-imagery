from pathlib import Path
from typing import Optional

import albumentations as A
import numpy as np
import pandas as pd
import tifffile as tiff
import torch
from torch.utils.data import Dataset

from src.datasets.pool_dataset import (
    scale_image_to_float32,
)


class UnlabeledPoolDataset(Dataset):
    """
    Dataset loader for the unlabelled four-channel RGBI images.

    Each item contains:

    image:
        Normalized tensor with shape [4, 512, 512].

    filename:
        Original TIFF filename.

    row_index:
        Original row number from the unlabelled CSV.
    """

    def __init__(
        self,
        csv_path: Path | str,
        image_directory: Path | str,
        transform: Optional[A.Compose] = None,
    ):
        self.csv_path = Path(csv_path)
        self.image_directory = Path(image_directory)
        self.transform = transform

        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"Unlabelled CSV not found: {self.csv_path}"
            )

        if not self.image_directory.exists():
            raise FileNotFoundError(
                "Unlabelled image directory not found: "
                f"{self.image_directory}"
            )

        dataframe = pd.read_csv(self.csv_path)

        if "filename" not in dataframe.columns:
            raise ValueError(
                "The unlabelled CSV must contain a "
                "'filename' column."
            )

        dataframe["filename"] = (
            dataframe["filename"]
            .astype(str)
            .str.strip()
        )

        if dataframe["filename"].duplicated().any():
            duplicated = dataframe.loc[
                dataframe["filename"].duplicated(),
                "filename",
            ].tolist()

            raise ValueError(
                "Duplicate filenames were found in the "
                "unlabelled CSV:\n"
                + "\n".join(duplicated[:20])
            )

        self.dataframe = dataframe.reset_index(
            drop=True
        )

        if len(self.dataframe) == 0:
            raise RuntimeError(
                "The unlabelled CSV contains no images."
            )

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index: int) -> dict:
        row = self.dataframe.iloc[index]

        filename = str(row["filename"])

        image_path = (
            self.image_directory
            / filename
        )

        if not image_path.exists():
            raise FileNotFoundError(
                f"Unlabelled image not found: {image_path}"
            )

        image = tiff.imread(image_path)

        if image.ndim != 3:
            raise ValueError(
                "Expected a three-dimensional RGBI image, "
                f"but received shape {image.shape} for "
                f"{filename}."
            )

        if image.shape[2] != 4:
            raise ValueError(
                "Expected four RGBI channels, "
                f"but received shape {image.shape} for "
                f"{filename}."
            )

        image = scale_image_to_float32(image)

        if self.transform is not None:
            transformed = self.transform(
                image=image,
            )

            image = transformed["image"]

        else:
            image = torch.from_numpy(
                np.transpose(
                    image,
                    (2, 0, 1),
                )
            )

        image = image.float()

        return {
            "image": image,
            "filename": filename,
            "row_index": index,
        }