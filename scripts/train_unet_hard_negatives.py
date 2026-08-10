from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.pool_dataset import (
    PoolSegmentationDataset,
    get_training_transform,
    get_validation_transform,
)
from src.models.unet import create_unet
from src.training.hard_negative_sampler import (
    create_hard_negative_sampler,
)
from src.training.losses import BCEDiceLoss


PROJECT_ROOT = Path.home() / "data_challenge"

# Cleaned split:
# 31 suspicious negative images were removed.
# The validation fold remains unchanged.
FOLD_CSV = (
    PROJECT_ROOT
    / "data"
    / "splits"
    / "folds_hardnegative_clean.csv"
)

# Contains only the 14 manually confirmed safe hard negatives.
CONFIRMED_HARD_NEGATIVE_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "logs"
    / "fold0_manually_confirmed_hard_negatives.csv"
)

LABELED_DIRECTORY = (
    PROJECT_ROOT
    / "incoming"
    / "basis"
    / "Data-Challenge - Basis"
    / "data"
    / "labeled"
)

IMAGE_DIRECTORY = LABELED_DIRECTORY / "imgs"
MASK_DIRECTORY = LABELED_DIRECTORY / "msks"

CHECKPOINT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "checkpoints"
)

LOG_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "logs"
)

# Best model found during hard-negative training.
BEST_CHECKPOINT_PATH = (
    CHECKPOINT_DIRECTORY
    / "unet_resnet34_fold0_hardnegative_best.pth"
)

# Model state after the final completed epoch.
FINAL_CHECKPOINT_PATH = (
    CHECKPOINT_DIRECTORY
    / "unet_resnet34_fold0_hardnegative_final.pth"
)

# Training metrics for every epoch.
HISTORY_PATH = (
    LOG_DIRECTORY
    / "unet_resnet34_fold0_hardnegative_history.csv"
)

VALIDATION_FOLD = 0

# Training will run all 30 epochs because early stopping is disabled.
EPOCHS = 30

BATCH_SIZE = 8
NUM_WORKERS = 8

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

# Keep this at 0.5 during training for a fair comparison
# with the original baseline model.
# Threshold tuning will be repeated after training.
PREDICTION_THRESHOLD = 0.5

RANDOM_SEED = 42

USE_MIXED_PRECISION = True

# Hard-negative sampler distribution.
POSITIVE_FRACTION = 0.50
HARD_NEGATIVE_FRACTION = 0.05

# Early stopping is disabled so all 30 epochs are completed.
ENABLE_EARLY_STOPPING = False
EARLY_STOPPING_PATIENCE = 8


def set_seed(seed: int) -> None:
    """
    Set random seeds for reproducible training.
    """
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def create_dataloaders():
    """
    Create the cleaned training and unchanged validation
    datasets.

    The training loader uses:

    50 percent positive images,
    5 percent manually confirmed hard negatives,
    45 percent ordinary negative images.
    """
    train_dataset = PoolSegmentationDataset(
        csv_path=FOLD_CSV,
        image_directory=IMAGE_DIRECTORY,
        mask_directory=MASK_DIRECTORY,
        fold=VALIDATION_FOLD,
        mode="train",
        transform=get_training_transform(),
    )

    validation_dataset = PoolSegmentationDataset(
        csv_path=FOLD_CSV,
        image_directory=IMAGE_DIRECTORY,
        mask_directory=MASK_DIRECTORY,
        fold=VALIDATION_FOLD,
        mode="validation",
        transform=get_validation_transform(),
    )

    train_sampler, sampler_summary = (
        create_hard_negative_sampler(
            dataset=train_dataset,
            confirmed_hard_negative_csv=(
                CONFIRMED_HARD_NEGATIVE_CSV
            ),
            positive_fraction=POSITIVE_FRACTION,
            hard_negative_fraction=(
                HARD_NEGATIVE_FRACTION
            ),
            samples_per_epoch=len(train_dataset),
            random_seed=RANDOM_SEED,
        )
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=train_sampler,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=NUM_WORKERS > 0,
        drop_last=True,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=NUM_WORKERS > 0,
        drop_last=False,
    )

    return (
        train_dataset,
        validation_dataset,
        train_loader,
        validation_loader,
        sampler_summary,
    )


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
):
    """
    Train the model for one complete epoch.
    """
    model.train()

    total_loss = 0.0
    total_samples = 0

    progress_bar = tqdm(
        loader,
        desc="Training",
        leave=False,
    )

    for batch in progress_bar:
        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        masks = batch["mask"].to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=USE_MIXED_PRECISION,
        ):
            logits = model(images)
            loss = criterion(logits, masks)

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )

        scaler.step(optimizer)
        scaler.update()

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        progress_bar.set_postfix(
            loss=f"{loss.item():.5f}"
        )

    if total_samples == 0:
        raise RuntimeError(
            "No training samples were processed."
        )

    return total_loss / total_samples


@torch.inference_mode()
def validate(
    model,
    loader,
    criterion,
    device,
):
    """
    Evaluate the model on the unchanged Fold-0
    validation dataset.
    """
    model.eval()

    total_loss = 0.0
    total_samples = 0

    total_intersection = 0
    total_union = 0

    true_positives = 0
    false_positives = 0
    true_negatives = 0
    false_negatives = 0

    progress_bar = tqdm(
        loader,
        desc="Validation",
        leave=False,
    )

    for batch in progress_bar:
        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        masks = batch["mask"].to(
            device,
            non_blocking=True,
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=USE_MIXED_PRECISION,
        ):
            logits = model(images)
            loss = criterion(logits, masks)

        probabilities = torch.sigmoid(logits)

        predicted_masks = (
            probabilities >= PREDICTION_THRESHOLD
        )

        gold_masks = masks > 0.5

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        predicted_presence = (
            predicted_masks
            .flatten(start_dim=1)
            .any(dim=1)
        )

        gold_presence = (
            gold_masks
            .flatten(start_dim=1)
            .any(dim=1)
        )

        true_positives += int(
            (
                predicted_presence
                & gold_presence
            ).sum().item()
        )

        false_positives += int(
            (
                predicted_presence
                & ~gold_presence
            ).sum().item()
        )

        true_negatives += int(
            (
                ~predicted_presence
                & ~gold_presence
            ).sum().item()
        )

        false_negatives += int(
            (
                ~predicted_presence
                & gold_presence
            ).sum().item()
        )

        # Match the organiser evaluation:
        # IoU is calculated only for images where the
        # gold mask contains a swimming pool.
        positive_indices = gold_presence

        if positive_indices.any():
            positive_predictions = predicted_masks[
                positive_indices
            ]

            positive_gold = gold_masks[
                positive_indices
            ]

            intersection = (
                positive_predictions
                & positive_gold
            ).sum().item()

            union = (
                positive_predictions
                | positive_gold
            ).sum().item()

            total_intersection += int(intersection)
            total_union += int(union)

    if total_samples == 0:
        raise RuntimeError(
            "No validation samples were processed."
        )

    validation_loss = total_loss / total_samples

    if total_union > 0:
        global_iou = (
            total_intersection / total_union
        )
    else:
        global_iou = 0.0

    precision_denominator = (
        true_positives + false_positives
    )

    recall_denominator = (
        true_positives + false_negatives
    )

    precision = (
        true_positives / precision_denominator
        if precision_denominator > 0
        else 0.0
    )

    recall = (
        true_positives / recall_denominator
        if recall_denominator > 0
        else 0.0
    )

    f1_denominator = precision + recall

    f1_score = (
        2.0 * precision * recall / f1_denominator
        if f1_denominator > 0
        else 0.0
    )

    accuracy = (
        true_positives + true_negatives
    ) / total_samples

    metrics = {
        "validation_loss": validation_loss,
        "iou": global_iou,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1_score,
        "tp": true_positives,
        "fp": false_positives,
        "tn": true_negatives,
        "fn": false_negatives,
        "intersection_pixels": total_intersection,
        "union_pixels": total_union,
    }

    return metrics


def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    metrics,
    sampler_summary,
):
    """
    Save a hard-negative training checkpoint.
    """
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": (
            optimizer.state_dict()
        ),
        "validation_metrics": metrics,
        "model_name": "unet",
        "encoder_name": "resnet34",
        "input_channels": 4,
        "output_classes": 1,
        "threshold": PREDICTION_THRESHOLD,
        "validation_fold": VALIDATION_FOLD,
        "training_strategy": (
            "manually_confirmed_hard_negative_sampling"
        ),
        "positive_fraction": POSITIVE_FRACTION,
        "hard_negative_fraction": (
            HARD_NEGATIVE_FRACTION
        ),
        "ordinary_negative_fraction": (
            1.0
            - POSITIVE_FRACTION
            - HARD_NEGATIVE_FRACTION
        ),
        "clean_fold_csv": str(FOLD_CSV),
        "confirmed_hard_negative_csv": str(
            CONFIRMED_HARD_NEGATIVE_CSV
        ),
        "sampler_summary": sampler_summary,
    }

    torch.save(
        checkpoint,
        path,
    )


def main() -> None:
    print("=" * 70)
    print("TRAINING U-NET WITH CONFIRMED HARD NEGATIVES")
    print("=" * 70)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. The GPU cannot be used."
        )

    if not FOLD_CSV.exists():
        raise FileNotFoundError(
            f"Clean fold CSV not found: {FOLD_CSV}"
        )

    if not CONFIRMED_HARD_NEGATIVE_CSV.exists():
        raise FileNotFoundError(
            "Confirmed hard-negative CSV not found: "
            f"{CONFIRMED_HARD_NEGATIVE_CSV}"
        )

    set_seed(RANDOM_SEED)

    CHECKPOINT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    LOG_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device("cuda")

    torch.backends.cudnn.benchmark = True
    torch.cuda.reset_peak_memory_stats()

    print("\nGPU:", torch.cuda.get_device_name(0))
    print("Validation fold:", VALIDATION_FOLD)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)
    print("Prediction threshold:", PREDICTION_THRESHOLD)
    print("Early stopping enabled:", ENABLE_EARLY_STOPPING)

    print("\nClean fold CSV:")
    print(FOLD_CSV)

    print("\nConfirmed hard-negative CSV:")
    print(CONFIRMED_HARD_NEGATIVE_CSV)

    (
        train_dataset,
        validation_dataset,
        train_loader,
        validation_loader,
        sampler_summary,
    ) = create_dataloaders()

    print("\nTraining images:", len(train_dataset))

    print(
        "Validation images:",
        len(validation_dataset),
    )

    print(
        "Training positive images:",
        int(
            train_dataset
            .dataframe["target"]
            .sum()
        ),
    )

    print(
        "Validation positive images:",
        int(
            validation_dataset
            .dataframe["target"]
            .sum()
        ),
    )

    print("\nHard-negative sampler summary:")

    for key, value in sampler_summary.items():
        print(f"{key}: {value}")

    model = create_unet().to(device)

    criterion = BCEDiceLoss(
        bce_weight=0.5,
        dice_weight=0.5,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
        )
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_MIXED_PRECISION,
    )

    best_iou = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    history = []
    last_validation_metrics = None
    completed_epochs = 0

    training_start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        completed_epochs = epoch
        epoch_start_time = time.time()

        print("\n" + "=" * 70)
        print(f"EPOCH {epoch}/{EPOCHS}")
        print("=" * 70)

        training_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
        )

        validation_metrics = validate(
            model=model,
            loader=validation_loader,
            criterion=criterion,
            device=device,
        )

        last_validation_metrics = validation_metrics

        validation_iou = validation_metrics["iou"]

        scheduler.step(validation_iou)

        current_learning_rate = (
            optimizer.param_groups[0]["lr"]
        )

        epoch_minutes = (
            time.time() - epoch_start_time
        ) / 60.0

        result = {
            "epoch": epoch,
            "train_loss": training_loss,
            **validation_metrics,
            "learning_rate": current_learning_rate,
            "epoch_minutes": epoch_minutes,
        }

        history.append(result)

        pd.DataFrame(history).to_csv(
            HISTORY_PATH,
            index=False,
        )

        print(f"Training loss:   {training_loss:.6f}")

        print(
            "Validation loss:",
            f"{validation_metrics['validation_loss']:.6f}",
        )

        print(
            "Validation IoU: ",
            f"{validation_iou:.6f}",
        )

        print(
            "Validation F1:  ",
            f"{validation_metrics['f1']:.6f}",
        )

        print(
            "Precision:      ",
            f"{validation_metrics['precision']:.6f}",
        )

        print(
            "Recall:         ",
            f"{validation_metrics['recall']:.6f}",
        )

        print(
            "Confusion matrix:",
            f"TP={validation_metrics['tp']},",
            f"FP={validation_metrics['fp']},",
            f"TN={validation_metrics['tn']},",
            f"FN={validation_metrics['fn']}",
        )

        print(
            "Learning rate:  ",
            f"{current_learning_rate:.8f}",
        )

        print(
            "Epoch time:     ",
            f"{epoch_minutes:.2f} minutes",
        )

        if validation_iou > best_iou:
            best_iou = validation_iou
            best_epoch = epoch
            epochs_without_improvement = 0

            save_checkpoint(
                path=BEST_CHECKPOINT_PATH,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                metrics=validation_metrics,
                sampler_summary=sampler_summary,
            )

            print(
                "New best checkpoint saved:",
                BEST_CHECKPOINT_PATH,
            )

        else:
            epochs_without_improvement += 1

            print(
                "Epochs without IoU improvement:",
                epochs_without_improvement,
            )

        if (
            ENABLE_EARLY_STOPPING
            and epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):
            print("\nEarly stopping activated.")
            break

    if last_validation_metrics is None:
        raise RuntimeError(
            "Training ended before validation metrics "
            "were produced."
        )

    # Save the model exactly as it is after the final
    # completed epoch.
    save_checkpoint(
        path=FINAL_CHECKPOINT_PATH,
        model=model,
        optimizer=optimizer,
        epoch=completed_epochs,
        metrics=last_validation_metrics,
        sampler_summary=sampler_summary,
    )

    total_training_minutes = (
        time.time() - training_start_time
    ) / 60.0

    maximum_memory = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    print("\n" + "=" * 70)
    print("HARD-NEGATIVE TRAINING FINISHED")
    print("=" * 70)

    print("Completed epochs:", completed_epochs)
    print("Best validation IoU:", best_iou)
    print("Best epoch:", best_epoch)

    print(
        "Total training time:",
        f"{total_training_minutes:.2f} minutes",
    )

    print(
        "Maximum GPU memory:",
        f"{maximum_memory:.2f} GB",
    )

    print(
        "Best checkpoint:",
        BEST_CHECKPOINT_PATH,
    )

    print(
        "Final epoch checkpoint:",
        FINAL_CHECKPOINT_PATH,
    )

    print(
        "Training history:",
        HISTORY_PATH,
    )


if __name__ == "__main__":
    main()