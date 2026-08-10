import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler


def create_balanced_sampler(dataset):
    """
    Create a sampler that gives positive and negative images
    approximately equal probability during training.

    Validation data must not use this sampler.
    """

    targets = (
        dataset.dataframe["target"]
        .astype(int)
        .to_numpy()
    )

    positive_count = int(np.sum(targets == 1))
    negative_count = int(np.sum(targets == 0))

    if positive_count == 0:
        raise ValueError(
            "The training dataset contains no positive samples."
        )

    if negative_count == 0:
        raise ValueError(
            "The training dataset contains no negative samples."
        )

    positive_weight = 1.0 / positive_count
    negative_weight = 1.0 / negative_count

    sample_weights = np.where(
        targets == 1,
        positive_weight,
        negative_weight,
    )

    sample_weights = torch.as_tensor(
        sample_weights,
        dtype=torch.double,
    )

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(dataset),
        replacement=True,
    )

    print("Balanced sampler created.")
    print("Original positive images:", positive_count)
    print("Original negative images:", negative_count)
    print("Samples per training epoch:", len(dataset))

    return sampler
