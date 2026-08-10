import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    """
    Combination of binary cross-entropy and Dice loss.
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1.0,
    ):
        super().__init__()

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        if logits.shape != targets.shape:
            raise ValueError(
                f"Logit and target shapes differ: "
                f"logits={logits.shape}, "
                f"targets={targets.shape}"
            )

        bce_loss = F.binary_cross_entropy_with_logits(
            logits,
            targets,
        )

        probabilities = torch.sigmoid(logits)

        dimensions = (1, 2, 3)

        intersection = torch.sum(
            probabilities * targets,
            dim=dimensions,
        )

        probability_sum = torch.sum(
            probabilities,
            dim=dimensions,
        )

        target_sum = torch.sum(
            targets,
            dim=dimensions,
        )

        dice_score = (
            2.0 * intersection + self.smooth
        ) / (
            probability_sum
            + target_sum
            + self.smooth
        )

        dice_loss = 1.0 - dice_score.mean()

        total_loss = (
            self.bce_weight * bce_loss
            + self.dice_weight * dice_loss
        )

        return total_loss