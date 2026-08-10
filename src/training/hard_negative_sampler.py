from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import WeightedRandomSampler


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


def create_hard_negative_sampler(
    dataset,
    confirmed_hard_negative_csv: Path | str,
    positive_fraction: float = 0.50,
    hard_negative_fraction: float = 0.05,
    samples_per_epoch: int | None = None,
    random_seed: int = 42,
):
    """
    Create a sampler with three groups:

    50 percent positive images,
    5 percent confirmed hard negatives,
    45 percent ordinary negative images.
    """

    confirmed_hard_negative_csv = Path(
        confirmed_hard_negative_csv
    )

    if not confirmed_hard_negative_csv.exists():
        raise FileNotFoundError(
            "Confirmed hard-negative CSV not found: "
            f"{confirmed_hard_negative_csv}"
        )

    if positive_fraction <= 0:
        raise ValueError(
            "positive_fraction must be greater than zero."
        )

    if hard_negative_fraction <= 0:
        raise ValueError(
            "hard_negative_fraction must be greater than zero."
        )

    ordinary_negative_fraction = (
        1.0
        - positive_fraction
        - hard_negative_fraction
    )

    if ordinary_negative_fraction <= 0:
        raise ValueError(
            "The sampling fractions must add up to less than "
            "or equal to one."
        )

    dataframe = dataset.dataframe.reset_index(
        drop=True
    ).copy()

    required_dataset_columns = {
        "filename",
        "target",
    }

    missing_dataset_columns = (
        required_dataset_columns.difference(
            dataframe.columns
        )
    )

    if missing_dataset_columns:
        raise ValueError(
            "Dataset is missing columns: "
            f"{sorted(missing_dataset_columns)}"
        )

    dataframe["target"] = dataframe["target"].apply(
        convert_to_bool
    )

    hard_negative_dataframe = pd.read_csv(
        confirmed_hard_negative_csv
    )

    if "filename" not in hard_negative_dataframe.columns:
        raise ValueError(
            "The hard-negative CSV must contain a "
            "'filename' column."
        )

    if (
        "confirmed_negative"
        in hard_negative_dataframe.columns
    ):
        confirmed_mask = hard_negative_dataframe[
            "confirmed_negative"
        ].apply(convert_to_bool)

        hard_negative_dataframe = (
            hard_negative_dataframe[
                confirmed_mask
            ]
        )

    confirmed_filenames = set(
        hard_negative_dataframe["filename"]
        .astype(str)
        .tolist()
    )

    dataset_filenames = set(
        dataframe["filename"]
        .astype(str)
        .tolist()
    )

    missing_filenames = (
        confirmed_filenames
        - dataset_filenames
    )

    if missing_filenames:
        raise ValueError(
            "Some confirmed hard negatives are not in "
            "the training dataset:\n"
            + "\n".join(
                sorted(missing_filenames)
            )
        )

    positive_mask = dataframe["target"]

    hard_negative_mask = (
        ~positive_mask
        & dataframe["filename"]
        .astype(str)
        .isin(confirmed_filenames)
    )

    ordinary_negative_mask = (
        ~positive_mask
        & ~hard_negative_mask
    )

    positive_count = int(positive_mask.sum())

    hard_negative_count = int(
        hard_negative_mask.sum()
    )

    ordinary_negative_count = int(
        ordinary_negative_mask.sum()
    )

    if positive_count == 0:
        raise RuntimeError(
            "No positive images were found."
        )

    if hard_negative_count == 0:
        raise RuntimeError(
            "No confirmed hard negatives were found "
            "inside the training dataset."
        )

    if ordinary_negative_count == 0:
        raise RuntimeError(
            "No ordinary negative images were found."
        )

    weights = torch.zeros(
        len(dataframe),
        dtype=torch.double,
    )

    positive_indices = torch.from_numpy(
        positive_mask.to_numpy(
            dtype=np.bool_,
            copy=True,
        )
    )

    hard_negative_indices = torch.from_numpy(
        hard_negative_mask.to_numpy(
            dtype=np.bool_,
            copy=True,
        )
    )

    ordinary_negative_indices = torch.from_numpy(
        ordinary_negative_mask.to_numpy(
            dtype=np.bool_,
            copy=True,
        )
    )

    weights[
        positive_indices
    ] = (
        positive_fraction
        / positive_count
    )

    weights[
        hard_negative_indices
    ] = (
        hard_negative_fraction
        / hard_negative_count
    )

    weights[
        ordinary_negative_indices
    ] = (
        ordinary_negative_fraction
        / ordinary_negative_count
    )

    if samples_per_epoch is None:
        samples_per_epoch = len(dataframe)

    generator = torch.Generator()
    generator.manual_seed(random_seed)

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=samples_per_epoch,
        replacement=True,
        generator=generator,
    )

    summary = {
        "training_images": len(dataframe),
        "positive_images": positive_count,
        "hard_negative_images": (
            hard_negative_count
        ),
        "ordinary_negative_images": (
            ordinary_negative_count
        ),
        "samples_per_epoch": samples_per_epoch,
        "positive_fraction": positive_fraction,
        "hard_negative_fraction": (
            hard_negative_fraction
        ),
        "ordinary_negative_fraction": (
            ordinary_negative_fraction
        ),
    }

    return sampler, summary