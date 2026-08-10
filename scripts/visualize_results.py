from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path.home() / "data_challenge"

FIGURE_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "final_visualizations"
)

CLEAN_FOLD_CSV = (
    PROJECT_ROOT
    / "data"
    / "splits"
    / "folds_hardnegative_clean.csv"
)

TRAINING_HISTORY_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "logs"
    / "unet_resnet34_fold0_hardnegative_history.csv"
)

THRESHOLD_SEARCH_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "logs"
    / (
        "unet_resnet34_fold0_"
        "hardnegative_threshold_search.csv"
    )
)

FINAL_PREDICTION_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "predictions"
    / "unlabeled_reviewed_final"
    / "unlabeled_reviewed_predictions.csv"
)

VALIDATION_FOLD = 0


def convert_to_bool(value) -> bool:
    """
    Convert values such as True, False, 1, 0,
    yes and no into Python boolean values.
    """
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
        "y",
    }


def check_file(path: Path) -> None:
    """
    Stop with a clear message when an input file
    cannot be found.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )


def save_figure(
    path: Path,
) -> None:
    """
    Save and close the current Matplotlib figure.
    """
    plt.tight_layout()

    plt.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print("Saved:", path)


def visualize_class_distribution() -> None:
    """
    Show positive and negative images in the cleaned
    labelled training dataset.
    """
    check_file(CLEAN_FOLD_CSV)

    dataframe = pd.read_csv(CLEAN_FOLD_CSV)

    required_columns = {
        "target",
    }

    missing_columns = required_columns.difference(
        dataframe.columns
    )

    if missing_columns:
        raise ValueError(
            "Clean fold CSV is missing columns: "
            f"{sorted(missing_columns)}"
        )

    dataframe["target"] = dataframe["target"].apply(
        convert_to_bool
    )

    if "fold" in dataframe.columns:
        training_dataframe = dataframe[
            dataframe["fold"] != VALIDATION_FOLD
        ].copy()
    else:
        print(
            "Warning: No fold column was found. "
            "Using all CSV rows."
        )

        training_dataframe = dataframe.copy()

    positive_count = int(
        training_dataframe["target"].sum()
    )

    negative_count = int(
        (~training_dataframe["target"]).sum()
    )

    categories = [
        "Positive images",
        "Negative images",
    ]

    counts = [
        positive_count,
        negative_count,
    ]

    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        categories,
        counts,
    )

    plt.title(
        "Cleaned labelled training-data distribution"
    )

    plt.ylabel("Number of images")

    plt.grid(
        axis="y",
        alpha=0.3,
    )

    for bar, count in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,}",
            ha="center",
            va="bottom",
        )

    save_figure(
        FIGURE_DIRECTORY
        / "01_labelled_training_distribution.png"
    )


def visualize_training_losses() -> None:
    """
    Show training and validation loss for every epoch.
    """
    check_file(TRAINING_HISTORY_CSV)

    dataframe = pd.read_csv(
        TRAINING_HISTORY_CSV
    )

    required_columns = {
        "epoch",
        "train_loss",
        "validation_loss",
    }

    missing_columns = required_columns.difference(
        dataframe.columns
    )

    if missing_columns:
        raise ValueError(
            "Training history is missing columns: "
            f"{sorted(missing_columns)}"
        )

    plt.figure(figsize=(9, 5))

    plt.plot(
        dataframe["epoch"],
        dataframe["train_loss"],
        marker="o",
        label="Training loss",
    )

    plt.plot(
        dataframe["epoch"],
        dataframe["validation_loss"],
        marker="o",
        label="Validation loss",
    )

    plt.title(
        "Training and validation loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.grid(alpha=0.3)
    plt.legend()

    save_figure(
        FIGURE_DIRECTORY
        / "02_training_validation_loss.png"
    )


def visualize_validation_metrics() -> None:
    """
    Show IoU, F1, precision and recall over the
    training epochs.
    """
    check_file(TRAINING_HISTORY_CSV)

    dataframe = pd.read_csv(
        TRAINING_HISTORY_CSV
    )

    required_columns = {
        "epoch",
        "iou",
        "f1",
        "precision",
        "recall",
    }

    missing_columns = required_columns.difference(
        dataframe.columns
    )

    if missing_columns:
        raise ValueError(
            "Training history is missing columns: "
            f"{sorted(missing_columns)}"
        )

    plt.figure(figsize=(10, 6))

    plt.plot(
        dataframe["epoch"],
        dataframe["iou"],
        marker="o",
        label="IoU",
    )

    plt.plot(
        dataframe["epoch"],
        dataframe["f1"],
        marker="o",
        label="F1",
    )

    plt.plot(
        dataframe["epoch"],
        dataframe["precision"],
        label="Precision",
    )

    plt.plot(
        dataframe["epoch"],
        dataframe["recall"],
        label="Recall",
    )

    best_iou_index = dataframe["iou"].idxmax()

    best_epoch = int(
        dataframe.loc[
            best_iou_index,
            "epoch",
        ]
    )

    best_iou = float(
        dataframe.loc[
            best_iou_index,
            "iou",
        ]
    )

    plt.scatter(
        [best_epoch],
        [best_iou],
        s=100,
        label=(
            f"Best IoU: {best_iou:.4f} "
            f"at epoch {best_epoch}"
        ),
    )

    plt.title(
        "Validation metrics during training"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Metric value")

    plt.ylim(0.0, 1.05)

    plt.grid(alpha=0.3)
    plt.legend()

    save_figure(
        FIGURE_DIRECTORY
        / "03_validation_metrics.png"
    )


def visualize_learning_rate() -> None:
    """
    Show how ReduceLROnPlateau changed the learning rate.
    """
    check_file(TRAINING_HISTORY_CSV)

    dataframe = pd.read_csv(
        TRAINING_HISTORY_CSV
    )

    if "learning_rate" not in dataframe.columns:
        print(
            "Skipping learning-rate graph because "
            "'learning_rate' was not found."
        )
        return

    plt.figure(figsize=(9, 5))

    plt.plot(
        dataframe["epoch"],
        dataframe["learning_rate"],
        marker="o",
    )

    plt.title(
        "Learning-rate schedule"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Learning rate")

    plt.yscale("log")
    plt.grid(alpha=0.3)

    save_figure(
        FIGURE_DIRECTORY
        / "04_learning_rate.png"
    )


def visualize_threshold_search() -> None:
    """
    Compare IoU and F1 for different prediction
    thresholds.
    """
    check_file(THRESHOLD_SEARCH_CSV)

    dataframe = pd.read_csv(
        THRESHOLD_SEARCH_CSV
    )

    required_columns = {
        "threshold",
        "iou",
        "f1",
    }

    missing_columns = required_columns.difference(
        dataframe.columns
    )

    if missing_columns:
        raise ValueError(
            "Threshold search is missing columns: "
            f"{sorted(missing_columns)}"
        )

    best_iou_index = dataframe["iou"].idxmax()
    best_f1_index = dataframe["f1"].idxmax()

    best_iou_threshold = float(
        dataframe.loc[
            best_iou_index,
            "threshold",
        ]
    )

    best_f1_threshold = float(
        dataframe.loc[
            best_f1_index,
            "threshold",
        ]
    )

    plt.figure(figsize=(9, 5))

    plt.plot(
        dataframe["threshold"],
        dataframe["iou"],
        marker="o",
        label="IoU",
    )

    plt.plot(
        dataframe["threshold"],
        dataframe["f1"],
        marker="o",
        label="F1",
    )

    plt.axvline(
        0.35,
        linestyle="--",
        label="Selected threshold: 0.35",
    )

    plt.scatter(
        [best_iou_threshold],
        [
            dataframe.loc[
                best_iou_index,
                "iou",
            ]
        ],
        s=90,
        label=(
            "Best IoU threshold: "
            f"{best_iou_threshold:.2f}"
        ),
    )

    plt.scatter(
        [best_f1_threshold],
        [
            dataframe.loc[
                best_f1_index,
                "f1",
            ]
        ],
        s=90,
        label=(
            "Best F1 threshold: "
            f"{best_f1_threshold:.2f}"
        ),
    )

    plt.title(
        "Prediction-threshold comparison"
    )

    plt.xlabel("Prediction threshold")
    plt.ylabel("Metric value")

    plt.ylim(0.0, 1.05)

    plt.grid(alpha=0.3)
    plt.legend()

    save_figure(
        FIGURE_DIRECTORY
        / "05_threshold_search.png"
    )


def visualize_unlabelled_summary() -> None:
    """
    Show how many final unlabelled masks contain
    predicted pools and how many are empty.
    """
    check_file(FINAL_PREDICTION_CSV)

    dataframe = pd.read_csv(
        FINAL_PREDICTION_CSV
    )

    if "contains_pool" not in dataframe.columns:
        raise ValueError(
            "Final prediction CSV does not contain "
            "the 'contains_pool' column."
        )

    contains_pool = dataframe[
        "contains_pool"
    ].apply(convert_to_bool)

    positive_count = int(
        contains_pool.sum()
    )

    empty_count = int(
        (~contains_pool).sum()
    )

    categories = [
        "Masks containing pools",
        "Empty masks",
    ]

    counts = [
        positive_count,
        empty_count,
    ]

    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        categories,
        counts,
    )

    plt.title(
        "Final unlabelled prediction summary"
    )

    plt.ylabel("Number of images")

    plt.grid(
        axis="y",
        alpha=0.3,
    )

    for bar, count in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,}",
            ha="center",
            va="bottom",
        )

    save_figure(
        FIGURE_DIRECTORY
        / "06_unlabelled_prediction_summary.png"
    )


def visualize_sampler_distribution() -> None:
    """
    Show the planned hard-negative sampling
    distribution.
    """
    categories = [
        "Positive",
        "Hard negative",
        "Ordinary negative",
    ]

    percentages = [
        50,
        5,
        45,
    ]

    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        categories,
        percentages,
    )

    plt.title(
        "Hard-negative training sampler"
    )

    plt.ylabel("Samples per epoch (%)")
    plt.ylim(0, 60)

    plt.grid(
        axis="y",
        alpha=0.3,
    )

    for bar, percentage in zip(
        bars,
        percentages,
    ):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{percentage}%",
            ha="center",
            va="bottom",
        )

    save_figure(
        FIGURE_DIRECTORY
        / "07_sampler_distribution.png"
    )


def visualize_workflow() -> None:
    """
    Create a workflow diagram from labelled data
    through training to final submission.
    """
    steps = [
        (
            "Labelled data",
            "RGB + infrared images\n"
            "and ground-truth masks",
        ),
        (
            "Data preparation",
            "Inspection, channel normalization,\n"
            "training and validation split",
        ),
        (
            "Baseline training",
            "Four-channel U-Net\n"
            "with ResNet34 encoder",
        ),
        (
            "Error analysis",
            "Find false positives and\n"
            "mine hard negatives",
        ),
        (
            "Hard-negative training",
            "50% positive, 5% hard negative,\n"
            "45% ordinary negative",
        ),
        (
            "Parameter selection",
            "Threshold = 0.35\n"
            "minimum component size = 125",
        ),
        (
            "Unlabelled prediction",
            "Predict masks for\n"
            "30,599 unlabelled images",
        ),
        (
            "Quality control",
            "Verify masks and manually\n"
            "correct reviewed false positives",
        ),
        (
            "Final output",
            "30,599 masks and\n"
            "submission CSV",
        ),
    ]

    figure, axis = plt.subplots(
        figsize=(10, 15)
    )

    axis.set_xlim(0, 10)
    axis.set_ylim(0, len(steps) * 2)
    axis.axis("off")

    y_positions = np.linspace(
        len(steps) * 2 - 1,
        1,
        len(steps),
    )

    for index, (
        heading,
        description,
    ) in enumerate(steps):
        y_position = y_positions[index]

        text = (
            f"{index + 1}. {heading}\n"
            f"{description}"
        )

        axis.text(
            5,
            y_position,
            text,
            ha="center",
            va="center",
            fontsize=11,
            bbox={
                "boxstyle": "round,pad=0.7",
                "facecolor": "white",
                "edgecolor": "black",
            },
        )

        if index < len(steps) - 1:
            next_y_position = y_positions[
                index + 1
            ]

            axis.annotate(
                "",
                xy=(
                    5,
                    next_y_position + 0.65,
                ),
                xytext=(
                    5,
                    y_position - 0.65,
                ),
                arrowprops={
                    "arrowstyle": "->",
                    "linewidth": 1.5,
                },
            )

    axis.set_title(
        "Workflow from labelled data to final predictions",
        fontsize=15,
        pad=20,
    )

    save_figure(
        FIGURE_DIRECTORY
        / "08_complete_project_workflow.png"
    )


def create_summary_file() -> None:
    """
    Save important numbers in a simple text file.
    """
    summary_lines = [
        "POOL SEGMENTATION PROJECT SUMMARY",
        "=" * 50,
        "",
        "Model: Four-channel U-Net",
        "Encoder: ResNet34",
        "Input channels: RGB + infrared",
        "Selected threshold: 0.35",
        "Minimum component size: 125 pixels",
        "Unlabelled images: 30,599",
        "Final masks containing pools: 1,478",
        "Final empty masks: 29,121",
        "Manually corrected false positives: 12",
    ]

    output_path = (
        FIGURE_DIRECTORY
        / "visualization_summary.txt"
    )

    output_path.write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    print("Saved:", output_path)


def main() -> None:
    print("=" * 70)
    print("CREATING PROJECT VISUALIZATIONS")
    print("=" * 70)

    FIGURE_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    visualize_class_distribution()
    visualize_training_losses()
    visualize_validation_metrics()
    visualize_learning_rate()
    visualize_threshold_search()
    visualize_unlabelled_summary()
    visualize_sampler_distribution()
    visualize_workflow()
    create_summary_file()

    print("\n" + "=" * 70)
    print("VISUALIZATION COMPLETED")
    print("=" * 70)

    print("\nAll visualizations are saved in:")
    print(FIGURE_DIRECTORY)


if __name__ == "__main__":
    main()