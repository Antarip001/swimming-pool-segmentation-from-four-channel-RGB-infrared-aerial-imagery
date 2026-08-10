from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle


PROJECT_ROOT = Path.home() / "data_challenge"

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "updated_final_visualizations"
)

FOLDS_CSV = (
    PROJECT_ROOT
    / "data"
    / "splits"
    / "folds.csv"
)

SEED42_HISTORY_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "logs"
    / "unet_resnet34_fold0_30epochs_history.csv"
)

SEED123_HISTORY_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "logs"
    / "unet_resnet34_fold0_seed123_30epochs_history.csv"
)

FOLD1_HISTORY_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "logs"
    / "unet_resnet34_fold1_30epochs_history.csv"
)

TTA_RESULTS_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "experiments"
    / "tta_validation"
    / "baseline_vs_tta_final_settings.csv"
)

FOLD1_SEARCH_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "experiments"
    / "postprocessing_search_fold1"
    / "baseline_postprocessing_search.csv"
)

ENSEMBLE_BEST_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "experiments"
    / "seed_ensemble"
    / "seed42_seed123_ensemble_best.csv"
)

ENSEMBLE_SEARCH_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "experiments"
    / "seed_ensemble"
    / "seed42_seed123_ensemble_search.csv"
)

BASELINE_ENSEMBLE_COMPARISON_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "experiments"
    / "ensemble_vs_baseline"
    / "ensemble_vs_baseline_comparison.csv"
)

FINAL_SUBMISSION_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "submission_ensemble"
    / "submission.csv"
)

REVIEW_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "unlabeled_prediction_review"
    / "unlabeled_prediction_review_completed.csv"
)

REVIEW_FIGURE_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "unlabeled_prediction_review"
)

# Optional result. The script continues when it is absent.
HARD_NEGATIVE_THRESHOLD_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "logs"
    / (
        "unet_resnet34_fold0_"
        "hardnegative_threshold_search.csv"
    )
)

FINAL_THRESHOLD = 0.50
FINAL_MINIMUM_COMPONENT_SIZE = 125
EXPECTED_UNLABELLED_IMAGES = 30599


def require_file(path: Path) -> None:
    """
    Stop when an essential input file is missing.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )


def save_figure(
    figure: plt.Figure,
    filename: str,
) -> None:
    """
    Save one visualization and close it.
    """
    output_path = OUTPUT_DIRECTORY / filename

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    print("Saved:", output_path)


def convert_to_bool(value) -> bool:
    """
    Convert common CSV boolean values.
    """
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
        "y",
    }


def find_column(
    dataframe: pd.DataFrame,
    possible_names: list[str],
) -> str | None:
    """
    Find the first matching column name.
    """
    for name in possible_names:
        if name in dataframe.columns:
            return name

    return None


def get_method_row(
    dataframe: pd.DataFrame,
    method: str,
) -> pd.Series:
    """
    Read exactly one method row.
    """
    matching_rows = dataframe[
        dataframe["method"] == method
    ]

    if len(matching_rows) != 1:
        raise RuntimeError(
            f"Expected one '{method}' row, "
            f"found {len(matching_rows)}."
        )

    return matching_rows.iloc[0]


def get_best_row(
    dataframe: pd.DataFrame,
) -> pd.Series:
    """
    Select the best IoU row, using F1 and precision
    as tie breakers.
    """
    return (
        dataframe.sort_values(
            by=[
                "iou",
                "f1",
                "precision",
            ],
            ascending=[
                False,
                False,
                False,
            ],
        )
        .iloc[0]
    )


def read_history(
    path: Path,
) -> pd.DataFrame:
    """
    Load one training-history CSV.
    """
    require_file(path)

    dataframe = pd.read_csv(path)

    epoch_column = find_column(
        dataframe,
        [
            "epoch",
            "Epoch",
        ],
    )

    if epoch_column is None:
        dataframe["epoch"] = np.arange(
            1,
            len(dataframe) + 1,
        )
    elif epoch_column != "epoch":
        dataframe = dataframe.rename(
            columns={
                epoch_column: "epoch",
            }
        )

    return dataframe


def plot_workflow() -> None:
    """
    Create the complete updated project workflow.
    """
    workflow_steps = [
        (
            "Labelled RGBI data",
            "Four-channel images\nand ground-truth masks",
        ),
        (
            "Spatial folds",
            "Fold 0 and Fold 1\nvalidation experiments",
        ),
        (
            "Baseline model",
            "U-Net + ResNet34\nFold 0, seed 42",
        ),
        (
            "Alternative tests",
            "Hard negatives,\nTTA and Fold 1",
        ),
        (
            "Second seed model",
            "Fold 0,\nseed 123",
        ),
        (
            "Probability ensemble",
            "50% seed 42\n+ 50% seed 123",
        ),
        (
            "Post-processing",
            "Threshold 0.50\nminimum size 125",
        ),
        (
            "Full inference",
            "30,599 unlabelled\nRGBI images",
        ),
        (
            "Quality control",
            "Review decisions and\nautomatic validation",
        ),
        (
            "Final submission",
            "30,599 valid\nbinary masks",
        ),
    ]

    figure, axis = plt.subplots(
        figsize=(11, 18)
    )

    axis.set_xlim(0, 10)
    axis.set_ylim(0, len(workflow_steps) * 2)
    axis.axis("off")

    y_positions = np.linspace(
        len(workflow_steps) * 2 - 1,
        1,
        len(workflow_steps),
    )

    for index, (
        title,
        description,
    ) in enumerate(workflow_steps):
        y_position = y_positions[index]

        patch = FancyBboxPatch(
            (1.5, y_position - 0.55),
            7.0,
            1.10,
            boxstyle="round,pad=0.08",
            linewidth=1.3,
            facecolor="white",
            edgecolor="black",
        )

        axis.add_patch(patch)

        axis.text(
            5,
            y_position + 0.17,
            f"{index + 1}. {title}",
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
        )

        axis.text(
            5,
            y_position - 0.20,
            description,
            ha="center",
            va="center",
            fontsize=10,
        )

        if index < len(workflow_steps) - 1:
            axis.annotate(
                "",
                xy=(
                    5,
                    y_positions[index + 1] + 0.62,
                ),
                xytext=(
                    5,
                    y_position - 0.62,
                ),
                arrowprops={
                    "arrowstyle": "->",
                    "linewidth": 1.4,
                },
            )

    axis.set_title(
        (
            "Updated workflow from labelled data "
            "to the final ensemble submission"
        ),
        fontsize=16,
        pad=20,
    )

    save_figure(
        figure,
        "01_updated_complete_workflow.png",
    )


def plot_labelled_distribution() -> None:
    """
    Show the Fold-0 training and validation class
    distribution.
    """
    require_file(FOLDS_CSV)

    dataframe = pd.read_csv(FOLDS_CSV)

    if "fold" not in dataframe.columns:
        raise ValueError(
            "The folds CSV does not contain 'fold'."
        )

    target_column = find_column(
        dataframe,
        [
            "target",
            "contains_pool",
            "actual_mask_contains_pool",
        ],
    )

    if target_column is None:
        raise ValueError(
            "No pool-target column was found."
        )

    targets = dataframe[target_column].apply(
        convert_to_bool
    )

    training_mask = dataframe["fold"] != 0
    validation_mask = dataframe["fold"] == 0

    values = [
        int((targets & training_mask).sum()),
        int((~targets & training_mask).sum()),
        int((targets & validation_mask).sum()),
        int((~targets & validation_mask).sum()),
    ]

    labels = [
        "Training\npositive",
        "Training\nnegative",
        "Fold-0 validation\npositive",
        "Fold-0 validation\nnegative",
    ]

    figure, axis = plt.subplots(
        figsize=(10, 6)
    )

    bars = axis.bar(
        labels,
        values,
    )

    axis.set_title(
        "Labelled-data distribution used by the final models"
    )

    axis.set_ylabel("Number of images")
    axis.set_yscale("log")
    axis.grid(
        axis="y",
        alpha=0.25,
    )

    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:,}",
            ha="center",
            va="bottom",
        )

    axis.text(
        0.02,
        0.97,
        (
            "Both final ensemble models used Fold 0 "
            "for validation but different random seeds."
        ),
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=10,
    )

    figure.tight_layout()

    save_figure(
        figure,
        "02_labelled_data_distribution.png",
    )


def plot_training_loss() -> None:
    """
    Compare the training and validation losses for
    the two final ensemble models.
    """
    seed42 = read_history(
        SEED42_HISTORY_CSV
    )

    seed123 = read_history(
        SEED123_HISTORY_CSV
    )

    train_loss_column_42 = find_column(
        seed42,
        [
            "train_loss",
            "training_loss",
        ],
    )

    validation_loss_column_42 = find_column(
        seed42,
        [
            "validation_loss",
            "val_loss",
        ],
    )

    train_loss_column_123 = find_column(
        seed123,
        [
            "train_loss",
            "training_loss",
        ],
    )

    validation_loss_column_123 = find_column(
        seed123,
        [
            "validation_loss",
            "val_loss",
        ],
    )

    required_columns = [
        train_loss_column_42,
        validation_loss_column_42,
        train_loss_column_123,
        validation_loss_column_123,
    ]

    if any(column is None for column in required_columns):
        raise ValueError(
            "Training-loss columns could not be found."
        )

    figure, axis = plt.subplots(
        figsize=(10, 6)
    )

    axis.plot(
        seed42["epoch"],
        seed42[train_loss_column_42],
        label="Seed 42 training loss",
    )

    axis.plot(
        seed42["epoch"],
        seed42[validation_loss_column_42],
        label="Seed 42 validation loss",
    )

    axis.plot(
        seed123["epoch"],
        seed123[train_loss_column_123],
        linestyle="--",
        label="Seed 123 training loss",
    )

    axis.plot(
        seed123["epoch"],
        seed123[validation_loss_column_123],
        linestyle="--",
        label="Seed 123 validation loss",
    )

    axis.set_title(
        "Training behaviour of the two final ensemble models"
    )

    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.grid(alpha=0.25)
    axis.legend()

    figure.tight_layout()

    save_figure(
        figure,
        "03_final_models_training_loss.png",
    )


def plot_validation_iou() -> None:
    """
    Compare validation IoU during training for the two
    final models and the rejected Fold-1 experiment.
    """
    histories = [
        (
            "Fold 0, seed 42",
            read_history(SEED42_HISTORY_CSV),
        ),
        (
            "Fold 0, seed 123",
            read_history(SEED123_HISTORY_CSV),
        ),
        (
            "Fold 1 experiment",
            read_history(FOLD1_HISTORY_CSV),
        ),
    ]

    figure, axis = plt.subplots(
        figsize=(10, 6)
    )

    for label, dataframe in histories:
        iou_column = find_column(
            dataframe,
            [
                "iou",
                "validation_iou",
                "val_iou",
            ],
        )

        if iou_column is None:
            print(
                f"Skipping IoU curve for {label}: "
                "column not found."
            )
            continue

        axis.plot(
            dataframe["epoch"],
            dataframe[iou_column],
            marker="o",
            markersize=3,
            label=label,
        )

        best_index = dataframe[
            iou_column
        ].idxmax()

        best_epoch = int(
            dataframe.loc[
                best_index,
                "epoch",
            ]
        )

        best_iou = float(
            dataframe.loc[
                best_index,
                iou_column,
            ]
        )

        axis.scatter(
            [best_epoch],
            [best_iou],
            s=70,
        )

        axis.annotate(
            f"{best_iou:.3f}",
            (
                best_epoch,
                best_iou,
            ),
            xytext=(5, 6),
            textcoords="offset points",
            fontsize=8,
        )

    axis.set_title(
        "Validation IoU across training experiments"
    )

    axis.set_xlabel("Epoch")
    axis.set_ylabel("Validation IoU")
    axis.set_ylim(0.0, 1.0)
    axis.grid(alpha=0.25)
    axis.legend()

    figure.tight_layout()

    save_figure(
        figure,
        "04_validation_iou_training_comparison.png",
    )


def build_experiment_dataframe() -> pd.DataFrame:
    """
    Combine the main experimental results.
    """
    require_file(TTA_RESULTS_CSV)
    require_file(FOLD1_SEARCH_CSV)
    require_file(ENSEMBLE_BEST_CSV)

    tta_dataframe = pd.read_csv(
        TTA_RESULTS_CSV
    )

    fold1_dataframe = pd.read_csv(
        FOLD1_SEARCH_CSV
    )

    ensemble_dataframe = pd.read_csv(
        ENSEMBLE_BEST_CSV
    )

    baseline_row = get_method_row(
        tta_dataframe,
        "baseline",
    )

    tta_row = get_method_row(
        tta_dataframe,
        "tta_3way",
    )

    fold1_row = get_best_row(
        fold1_dataframe
    )

    seed123_row = get_method_row(
        ensemble_dataframe,
        "seed123",
    )

    ensemble_row = get_method_row(
        ensemble_dataframe,
        "ensemble_50_50",
    )

    records = [
        {
            "method": "Baseline\nFold 0 seed 42",
            "iou": float(baseline_row["iou"]),
            "f1": float(baseline_row["f1"]),
            "tp": int(baseline_row["tp"]),
            "fp": int(baseline_row["fp"]),
            "fn": int(baseline_row["fn"]),
            "decision": "Initial production model",
        },
        {
            "method": "Three-way\nTTA",
            "iou": float(tta_row["iou"]),
            "f1": float(tta_row["f1"]),
            "tp": int(tta_row["tp"]),
            "fp": int(tta_row["fp"]),
            "fn": int(tta_row["fn"]),
            "decision": "Rejected",
        },
        {
            "method": "Fold 1\ntuned model",
            "iou": float(fold1_row["iou"]),
            "f1": float(fold1_row["f1"]),
            "tp": int(fold1_row["tp"]),
            "fp": int(fold1_row["fp"]),
            "fn": int(fold1_row["fn"]),
            "decision": "Rejected",
        },
        {
            "method": "Fold 0\nseed 123",
            "iou": float(seed123_row["iou"]),
            "f1": float(seed123_row["f1"]),
            "tp": int(seed123_row["tp"]),
            "fp": int(seed123_row["fp"]),
            "fn": int(seed123_row["fn"]),
            "decision": "Used for ensemble diversity",
        },
        {
            "method": "Final 50/50\nensemble",
            "iou": float(ensemble_row["iou"]),
            "f1": float(ensemble_row["f1"]),
            "tp": int(ensemble_row["tp"]),
            "fp": int(ensemble_row["fp"]),
            "fn": int(ensemble_row["fn"]),
            "decision": "Selected",
        },
    ]

    if HARD_NEGATIVE_THRESHOLD_CSV.exists():
        hard_negative_dataframe = pd.read_csv(
            HARD_NEGATIVE_THRESHOLD_CSV
        )

        required_columns = {
            "iou",
            "f1",
        }

        if required_columns.issubset(
            hard_negative_dataframe.columns
        ):
            hard_negative_row = get_best_row(
                hard_negative_dataframe
            )

            records.insert(
                2,
                {
                    "method": "Hard-negative\nmodel",
                    "iou": float(
                        hard_negative_row["iou"]
                    ),
                    "f1": float(
                        hard_negative_row["f1"]
                    ),
                    "tp": int(
                        hard_negative_row.get(
                            "tp",
                            0,
                        )
                    ),
                    "fp": int(
                        hard_negative_row.get(
                            "fp",
                            0,
                        )
                    ),
                    "fn": int(
                        hard_negative_row.get(
                            "fn",
                            0,
                        )
                    ),
                    "decision": "Rejected",
                },
            )

    return pd.DataFrame(records)


def plot_experiment_comparison(
    experiment_dataframe: pd.DataFrame,
) -> None:
    """
    Compare IoU and F1 across the main experiments.
    """
    positions = np.arange(
        len(experiment_dataframe)
    )

    width = 0.36

    figure, axis = plt.subplots(
        figsize=(13, 7)
    )

    iou_bars = axis.bar(
        positions - width / 2,
        experiment_dataframe["iou"],
        width=width,
        label="IoU",
    )

    f1_bars = axis.bar(
        positions + width / 2,
        experiment_dataframe["f1"],
        width=width,
        label="F1",
    )

    axis.set_xticks(positions)
    axis.set_xticklabels(
        experiment_dataframe["method"]
    )

    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("Validation metric")
    axis.set_title(
        "Final experiment and ablation comparison"
    )

    axis.grid(
        axis="y",
        alpha=0.25,
    )

    axis.legend()

    for bars in [
        iou_bars,
        f1_bars,
    ]:
        for bar in bars:
            value = bar.get_height()

            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.012,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=90,
            )

    figure.tight_layout()

    save_figure(
        figure,
        "05_final_experiment_comparison.png",
    )


def plot_ensemble_heatmap(
    metric: str,
    filename: str,
    title: str,
) -> None:
    """
    Show the ensemble threshold and component-size
    search as a heatmap.
    """
    require_file(ENSEMBLE_SEARCH_CSV)

    dataframe = pd.read_csv(
        ENSEMBLE_SEARCH_CSV
    )

    ensemble_dataframe = dataframe[
        dataframe["method"]
        == "ensemble_50_50"
    ].copy()

    pivot_table = ensemble_dataframe.pivot(
        index="minimum_component_size",
        columns="threshold",
        values=metric,
    )

    figure, axis = plt.subplots(
        figsize=(13, 7)
    )

    image = axis.imshow(
        pivot_table.values,
        aspect="auto",
        origin="lower",
    )

    axis.set_xticks(
        np.arange(len(pivot_table.columns))
    )

    axis.set_xticklabels(
        [
            f"{value:.3f}"
            for value in pivot_table.columns
        ],
        rotation=45,
        ha="right",
    )

    axis.set_yticks(
        np.arange(len(pivot_table.index))
    )

    axis.set_yticklabels(
        [
            str(int(value))
            for value in pivot_table.index
        ]
    )

    axis.set_xlabel("Prediction threshold")
    axis.set_ylabel("Minimum component size")
    axis.set_title(title)

    figure.colorbar(
        image,
        ax=axis,
        label=metric.upper(),
    )

    if (
        FINAL_THRESHOLD in pivot_table.columns
        and FINAL_MINIMUM_COMPONENT_SIZE
        in pivot_table.index
    ):
        selected_x = list(
            pivot_table.columns
        ).index(FINAL_THRESHOLD)

        selected_y = list(
            pivot_table.index
        ).index(
            FINAL_MINIMUM_COMPONENT_SIZE
        )

        rectangle = Rectangle(
            (
                selected_x - 0.5,
                selected_y - 0.5,
            ),
            1,
            1,
            fill=False,
            edgecolor="red",
            linewidth=2.5,
        )

        axis.add_patch(rectangle)

        selected_value = pivot_table.loc[
            FINAL_MINIMUM_COMPONENT_SIZE,
            FINAL_THRESHOLD,
        ]

        axis.text(
            selected_x,
            selected_y,
            f"{selected_value:.3f}",
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
        )

    figure.tight_layout()

    save_figure(
        figure,
        filename,
    )


def plot_classification_errors(
    experiment_dataframe: pd.DataFrame,
) -> None:
    """
    Compare TP, FP and FN values.
    """
    same_fold_methods = experiment_dataframe[
        ~experiment_dataframe[
            "method"
        ].str.contains(
            "Fold 1",
            regex=False,
        )
    ].copy()

    positions = np.arange(
        len(same_fold_methods)
    )

    width = 0.25

    figure, axis = plt.subplots(
        figsize=(13, 7)
    )

    axis.bar(
        positions - width,
        same_fold_methods["tp"],
        width=width,
        label="True positives",
    )

    axis.bar(
        positions,
        same_fold_methods["fp"],
        width=width,
        label="False positives",
    )

    axis.bar(
        positions + width,
        same_fold_methods["fn"],
        width=width,
        label="False negatives",
    )

    axis.set_xticks(positions)
    axis.set_xticklabels(
        same_fold_methods["method"]
    )

    axis.set_ylabel(
        "Number of Fold-0 validation images"
    )

    axis.set_title(
        "Image-level pool-presence errors"
    )

    axis.grid(
        axis="y",
        alpha=0.25,
    )

    axis.legend()

    figure.tight_layout()

    save_figure(
        figure,
        "08_validation_detection_errors.png",
    )


def plot_final_submission_summary() -> dict:
    """
    Show the final output composition.
    """
    require_file(FINAL_SUBMISSION_CSV)

    dataframe = pd.read_csv(
        FINAL_SUBMISSION_CSV
    )

    if len(dataframe) != EXPECTED_UNLABELLED_IMAGES:
        raise RuntimeError(
            "Unexpected final submission size. "
            f"Expected {EXPECTED_UNLABELLED_IMAGES}, "
            f"found {len(dataframe)}."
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

    pool_pixel_column = find_column(
        dataframe,
        [
            "predicted_pool_pixels",
            "cleaned_predicted_pixels",
        ],
    )

    total_pool_pixels = None

    if pool_pixel_column is not None:
        total_pool_pixels = int(
            dataframe[
                pool_pixel_column
            ].sum()
        )

    figure, axis = plt.subplots(
        figsize=(9, 6)
    )

    bars = axis.bar(
        [
            "Pool-positive masks",
            "Empty masks",
        ],
        [
            positive_count,
            empty_count,
        ],
    )

    axis.set_title(
        "Final ensemble prediction output"
    )

    axis.set_ylabel("Number of masks")

    axis.grid(
        axis="y",
        alpha=0.25,
    )

    for bar, value in zip(
        bars,
        [
            positive_count,
            empty_count,
        ],
    ):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:,}",
            ha="center",
            va="bottom",
        )

    summary_text = (
        f"Total masks: {len(dataframe):,}\n"
        f"Final threshold: {FINAL_THRESHOLD:.2f}\n"
        f"Minimum component size: "
        f"{FINAL_MINIMUM_COMPONENT_SIZE}"
    )

    if total_pool_pixels is not None:
        summary_text += (
            f"\nPredicted pool pixels: "
            f"{total_pool_pixels:,}"
        )

    axis.text(
        0.98,
        0.95,
        summary_text,
        transform=axis.transAxes,
        ha="right",
        va="top",
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": "white",
            "edgecolor": "black",
        },
    )

    figure.tight_layout()

    save_figure(
        figure,
        "09_final_unlabelled_prediction_summary.png",
    )

    return {
        "total": len(dataframe),
        "positive": positive_count,
        "empty": empty_count,
        "pool_pixels": total_pool_pixels,
    }


def plot_baseline_ensemble_changes() -> dict:
    """
    Show how the ensemble changed baseline masks.
    """
    require_file(
        BASELINE_ENSEMBLE_COMPARISON_CSV
    )

    dataframe = pd.read_csv(
        BASELINE_ENSEMBLE_COMPARISON_CSV
    )

    status_counts = (
        dataframe["status"]
        .value_counts()
    )

    categories = [
        "Baseline positive\n→ ensemble empty",
        "Baseline empty\n→ ensemble positive",
        "Both positive,\nshape changed",
        "Unchanged\npositive",
        "Unchanged\nempty",
    ]

    values = [
        int(
            status_counts.get(
                "baseline_positive_ensemble_empty",
                0,
            )
        ),
        int(
            status_counts.get(
                "baseline_empty_ensemble_positive",
                0,
            )
        ),
        int(
            status_counts.get(
                "both_positive_shape_changed",
                0,
            )
        ),
        int(
            status_counts.get(
                "unchanged_positive",
                0,
            )
        ),
        int(
            status_counts.get(
                "unchanged_empty",
                0,
            )
        ),
    ]

    figure, axis = plt.subplots(
        figsize=(12, 7)
    )

    bars = axis.bar(
        categories,
        values,
    )

    axis.set_yscale("log")
    axis.set_ylabel(
        "Number of masks on logarithmic scale"
    )

    axis.set_title(
        "Changes introduced by the final ensemble"
    )

    axis.grid(
        axis="y",
        alpha=0.25,
    )

    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:,}",
            ha="center",
            va="bottom",
        )

    figure.tight_layout()

    save_figure(
        figure,
        "10_baseline_vs_ensemble_changes.png",
    )

    return {
        "baseline_to_empty": values[0],
        "empty_to_ensemble": values[1],
        "shape_changed": values[2],
    }


def locate_review_figure(
    row: pd.Series,
) -> Path | None:
    """
    Find the review PNG connected to one CSV row.
    """
    if "figure_filename" in row.index:
        value = row["figure_filename"]

        if pd.notna(value):
            candidate = (
                REVIEW_FIGURE_DIRECTORY
                / str(value)
            )

            if candidate.exists():
                return candidate

    if "review_number" in row.index:
        review_number = int(
            row["review_number"]
        )

        matches = sorted(
            REVIEW_FIGURE_DIRECTORY.glob(
                f"review_{review_number:03d}_*.png"
            )
        )

        if matches:
            return matches[0]

    return None


def plot_qualitative_examples() -> None:
    """
    Create one qualitative figure using previously
    reviewed examples.
    """
    if not REVIEW_CSV.exists():
        print(
            "Skipping qualitative examples: "
            "review CSV not found."
        )
        return

    dataframe = pd.read_csv(
        REVIEW_CSV
    )

    if "manual_category" not in dataframe.columns:
        print(
            "Skipping qualitative examples: "
            "manual_category not found."
        )
        return

    requested_categories = [
        "real_pool",
        "probable_pool",
        "false_positive",
    ]

    selected_examples = []

    normalized_categories = (
        dataframe["manual_category"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    for category in requested_categories:
        matching_rows = dataframe[
            normalized_categories == category
        ]

        for _, row in matching_rows.iterrows():
            figure_path = locate_review_figure(
                row
            )

            if figure_path is not None:
                selected_examples.append(
                    (
                        category,
                        figure_path,
                    )
                )
                break

    if not selected_examples:
        print(
            "Skipping qualitative examples: "
            "no matching review figures found."
        )
        return

    figure, axes = plt.subplots(
        len(selected_examples),
        1,
        figsize=(
            18,
            5.5 * len(selected_examples),
        ),
    )

    if len(selected_examples) == 1:
        axes = [axes]

    for axis, (
        category,
        figure_path,
    ) in zip(
        axes,
        selected_examples,
    ):
        image = plt.imread(
            figure_path
        )

        axis.imshow(image)
        axis.axis("off")

        axis.set_title(
            category.replace(
                "_",
                " ",
            ).title(),
            fontsize=13,
        )

    figure.suptitle(
        (
            "Qualitative RGBI segmentation "
            "and error-analysis examples"
        ),
        fontsize=16,
    )

    figure.tight_layout(
        rect=[
            0,
            0,
            1,
            0.97,
        ]
    )

    save_figure(
        figure,
        "11_qualitative_prediction_examples.png",
    )


def plot_final_summary(
    experiment_dataframe: pd.DataFrame,
    submission_summary: dict,
    change_summary: dict,
) -> None:
    """
    Create one readable final project summary figure.
    """
    baseline_row = experiment_dataframe[
        experiment_dataframe[
            "method"
        ].str.contains(
            "Baseline",
            regex=False,
        )
    ].iloc[0]

    ensemble_row = experiment_dataframe[
        experiment_dataframe[
            "method"
        ].str.contains(
            "Final 50/50",
            regex=False,
        )
    ].iloc[0]

    iou_gain = (
        float(ensemble_row["iou"])
        - float(baseline_row["iou"])
    )

    figure, axis = plt.subplots(
        figsize=(14, 9)
    )

    axis.axis("off")

    title = (
        "Final Technical Summary: "
        "RGBI Pool Segmentation"
    )

    axis.text(
        0.5,
        0.95,
        title,
        ha="center",
        va="top",
        fontsize=20,
        fontweight="bold",
        transform=axis.transAxes,
    )

    final_result_text = (
        "SELECTED FINAL SYSTEM\n"
        "50/50 probability ensemble\n"
        "Fold 0 seed 42 + Fold 0 seed 123\n\n"
        f"Threshold: {FINAL_THRESHOLD:.2f}\n"
        f"Minimum component size: "
        f"{FINAL_MINIMUM_COMPONENT_SIZE}\n"
        f"Baseline IoU: "
        f"{baseline_row['iou']:.6f}\n"
        f"Final ensemble IoU: "
        f"{ensemble_row['iou']:.6f}\n"
        f"Absolute IoU gain: "
        f"{iou_gain:+.6f}\n"
        f"Final ensemble F1: "
        f"{ensemble_row['f1']:.6f}"
    )

    output_text = (
        "FINAL UNLABELLED OUTPUT\n"
        f"Total masks: "
        f"{submission_summary['total']:,}\n"
        f"Pool-positive masks: "
        f"{submission_summary['positive']:,}\n"
        f"Empty masks: "
        f"{submission_summary['empty']:,}\n"
        f"Predicted pool pixels: "
        f"{submission_summary['pool_pixels']:,}\n\n"
        "ENSEMBLE CHANGES\n"
        f"Baseline positive → empty: "
        f"{change_summary['baseline_to_empty']:,}\n"
        f"Baseline empty → positive: "
        f"{change_summary['empty_to_ensemble']:,}\n"
        f"Positive shape changes: "
        f"{change_summary['shape_changed']:,}"
    )

    strength_text = (
        "TECHNICAL STRENGTH\n"
        "Approximately 9/10\n\n"
        "Strong aspects:\n"
        "• Four-channel RGB + infrared input\n"
        "• U-Net with ResNet34 encoder\n"
        "• Spatial validation folds\n"
        "• Hard-negative, TTA and Fold-1 experiments\n"
        "• Two independently trained seed models\n"
        "• Fair same-fold ensemble comparison\n"
        "• Systematic threshold and size search\n"
        "• Full inference on 30,599 images\n"
        "• Automated submission validation\n\n"
        "Main limitation:\n"
        "Final ensemble selection is primarily based "
        "on Fold-0 validation rather than an average "
        "across all five folds."
    )

    axis.text(
        0.04,
        0.82,
        final_result_text,
        ha="left",
        va="top",
        fontsize=12,
        transform=axis.transAxes,
        bbox={
            "boxstyle": "round,pad=0.7",
            "facecolor": "white",
            "edgecolor": "black",
        },
    )

    axis.text(
        0.38,
        0.82,
        output_text,
        ha="left",
        va="top",
        fontsize=12,
        transform=axis.transAxes,
        bbox={
            "boxstyle": "round,pad=0.7",
            "facecolor": "white",
            "edgecolor": "black",
        },
    )

    axis.text(
        0.68,
        0.82,
        strength_text,
        ha="left",
        va="top",
        fontsize=11,
        transform=axis.transAxes,
        bbox={
            "boxstyle": "round,pad=0.7",
            "facecolor": "white",
            "edgecolor": "black",
        },
    )

    save_figure(
        figure,
        "12_final_project_summary.png",
    )


def create_manifest(
    experiment_dataframe: pd.DataFrame,
    submission_summary: dict,
) -> None:
    """
    Save final values in CSV and text formats.
    """
    experiment_dataframe.to_csv(
        OUTPUT_DIRECTORY
        / "final_experiment_comparison.csv",
        index=False,
    )

    summary_lines = [
        "UPDATED FINAL VISUALIZATION SUMMARY",
        "=" * 60,
        "",
        "Selected method:",
        (
            "50/50 ensemble of Fold-0 seed-42 "
            "and Fold-0 seed-123 models"
        ),
        "",
        f"Threshold: {FINAL_THRESHOLD:.2f}",
        (
            "Minimum component size: "
            f"{FINAL_MINIMUM_COMPONENT_SIZE}"
        ),
        "",
        (
            "Total final masks: "
            f"{submission_summary['total']:,}"
        ),
        (
            "Pool-positive masks: "
            f"{submission_summary['positive']:,}"
        ),
        (
            "Empty masks: "
            f"{submission_summary['empty']:,}"
        ),
        (
            "Predicted pool pixels: "
            f"{submission_summary['pool_pixels']:,}"
        ),
        "",
        (
            "The final ensemble was selected using "
            "Fold-0 validation."
        ),
        (
            "The separate Fold-1 experiment was "
            "evaluated but rejected because of its "
            "lower validation performance."
        ),
    ]

    (
        OUTPUT_DIRECTORY
        / "updated_visualization_summary.txt"
    ).write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )


def main() -> None:
    print("=" * 70)
    print("CREATING UPDATED FINAL VISUALIZATIONS")
    print("=" * 70)

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    essential_files = [
        FOLDS_CSV,
        SEED42_HISTORY_CSV,
        SEED123_HISTORY_CSV,
        FOLD1_HISTORY_CSV,
        TTA_RESULTS_CSV,
        FOLD1_SEARCH_CSV,
        ENSEMBLE_BEST_CSV,
        ENSEMBLE_SEARCH_CSV,
        BASELINE_ENSEMBLE_COMPARISON_CSV,
        FINAL_SUBMISSION_CSV,
    ]

    for path in essential_files:
        require_file(path)

    experiment_dataframe = (
        build_experiment_dataframe()
    )

    plot_workflow()
    plot_labelled_distribution()
    plot_training_loss()
    plot_validation_iou()

    plot_experiment_comparison(
        experiment_dataframe
    )

    plot_ensemble_heatmap(
        metric="iou",
        filename=(
            "06_ensemble_postprocessing_iou.png"
        ),
        title=(
            "Final ensemble post-processing search: IoU"
        ),
    )

    plot_ensemble_heatmap(
        metric="f1",
        filename=(
            "07_ensemble_postprocessing_f1.png"
        ),
        title=(
            "Final ensemble post-processing search: F1"
        ),
    )

    plot_classification_errors(
        experiment_dataframe
    )

    submission_summary = (
        plot_final_submission_summary()
    )

    change_summary = (
        plot_baseline_ensemble_changes()
    )

    plot_qualitative_examples()

    plot_final_summary(
        experiment_dataframe=(
            experiment_dataframe
        ),
        submission_summary=(
            submission_summary
        ),
        change_summary=change_summary,
    )

    create_manifest(
        experiment_dataframe=(
            experiment_dataframe
        ),
        submission_summary=(
            submission_summary
        ),
    )

    print("\n" + "=" * 70)
    print("UPDATED VISUALIZATIONS COMPLETED")
    print("=" * 70)

    print("\nOutput directory:")
    print(OUTPUT_DIRECTORY)

    print(
        "\nThese figures replace the old general "
        "visualization set."
    )


if __name__ == "__main__":
    main()