from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch


PROJECT_ROOT = Path.home() / "data_challenge"

TTA_RESULTS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "experiments"
    / "tta_validation"
    / "baseline_vs_tta_final_settings.csv"
)

FOLD0_POSTPROCESSING_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "experiments"
    / "postprocessing_search"
    / "baseline_postprocessing_search.csv"
)

FOLD1_POSTPROCESSING_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "experiments"
    / "postprocessing_search_fold1"
    / "baseline_postprocessing_search.csv"
)

ENSEMBLE_BEST_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "experiments"
    / "seed_ensemble"
    / "seed42_seed123_ensemble_best.csv"
)

BASELINE_ENSEMBLE_COMPARISON_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "experiments"
    / "ensemble_vs_baseline"
    / "ensemble_vs_baseline_comparison.csv"
)

RAW_ENSEMBLE_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "predictions"
    / "unlabeled_ensemble"
    / "unlabeled_ensemble_predictions.csv"
)

FINAL_SUBMISSION_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "submission_ensemble"
    / "submission.csv"
)

COMPLETED_REVIEW_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "unlabeled_prediction_review"
    / "unlabeled_prediction_review_completed.csv"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "final_project_dashboard"
)

DASHBOARD_PATH = (
    OUTPUT_DIRECTORY
    / "final_pool_segmentation_dashboard.png"
)

EXPERIMENT_SUMMARY_PATH = (
    OUTPUT_DIRECTORY
    / "final_experiment_summary.csv"
)

TEXT_SUMMARY_PATH = (
    OUTPUT_DIRECTORY
    / "final_project_summary.txt"
)

EXPECTED_IMAGE_COUNT = 30599
PROJECT_STRENGTH_SCORE = 9.0


def require_file(path: Path) -> None:
    """
    Stop with a clear message when an expected result
    file cannot be found.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Required result file not found:\n{path}"
        )


def convert_to_bool(value) -> bool:
    """
    Convert common CSV boolean representations into
    Python boolean values.
    """
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
        "y",
    }


def select_method_row(
    dataframe: pd.DataFrame,
    method: str,
) -> pd.Series:
    """
    Return one method row from an evaluation CSV.
    """
    rows = dataframe[
        dataframe["method"] == method
    ]

    if len(rows) != 1:
        raise RuntimeError(
            f"Expected exactly one row for method "
            f"'{method}', but found {len(rows)}."
        )

    return rows.iloc[0]


def select_best_iou_row(
    dataframe: pd.DataFrame,
) -> pd.Series:
    """
    Select the best-IoU configuration, using F1 and
    precision as tie breakers.
    """
    sorted_dataframe = dataframe.sort_values(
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

    return sorted_dataframe.iloc[0]


def read_project_results():
    """
    Load all result files and produce one experiment
    comparison dataframe.
    """
    required_files = [
        TTA_RESULTS_PATH,
        FOLD0_POSTPROCESSING_PATH,
        FOLD1_POSTPROCESSING_PATH,
        ENSEMBLE_BEST_PATH,
        BASELINE_ENSEMBLE_COMPARISON_PATH,
        RAW_ENSEMBLE_CSV,
        FINAL_SUBMISSION_CSV,
        COMPLETED_REVIEW_CSV,
    ]

    for path in required_files:
        require_file(path)

    tta_dataframe = pd.read_csv(
        TTA_RESULTS_PATH
    )

    fold0_dataframe = pd.read_csv(
        FOLD0_POSTPROCESSING_PATH
    )

    fold1_dataframe = pd.read_csv(
        FOLD1_POSTPROCESSING_PATH
    )

    ensemble_dataframe = pd.read_csv(
        ENSEMBLE_BEST_PATH
    )

    comparison_dataframe = pd.read_csv(
        BASELINE_ENSEMBLE_COMPARISON_PATH
    )

    raw_ensemble_dataframe = pd.read_csv(
        RAW_ENSEMBLE_CSV
    )

    final_submission_dataframe = pd.read_csv(
        FINAL_SUBMISSION_CSV
    )

    review_dataframe = pd.read_csv(
        COMPLETED_REVIEW_CSV
    )

    baseline_row = select_method_row(
        tta_dataframe,
        "baseline",
    )

    tta_row = select_method_row(
        tta_dataframe,
        "tta_3way",
    )

    fold0_best_row = select_best_iou_row(
        fold0_dataframe
    )

    fold1_best_row = select_best_iou_row(
        fold1_dataframe
    )

    seed123_row = select_method_row(
        ensemble_dataframe,
        "seed123",
    )

    ensemble_row = select_method_row(
        ensemble_dataframe,
        "ensemble_50_50",
    )

    experiment_records = [
        {
            "method": "Baseline selected",
            "setting": "Threshold 0.35, size 125",
            "iou": float(baseline_row["iou"]),
            "f1": float(baseline_row["f1"]),
            "precision": float(
                baseline_row["precision"]
            ),
            "recall": float(
                baseline_row["recall"]
            ),
            "tp": int(baseline_row["tp"]),
            "fp": int(baseline_row["fp"]),
            "tn": int(baseline_row["tn"]),
            "fn": int(baseline_row["fn"]),
            "decision": "Initial production model",
        },
        {
            "method": "TTA 3-way",
            "setting": "Threshold 0.35, size 125",
            "iou": float(tta_row["iou"]),
            "f1": float(tta_row["f1"]),
            "precision": float(
                tta_row["precision"]
            ),
            "recall": float(
                tta_row["recall"]
            ),
            "tp": int(tta_row["tp"]),
            "fp": int(tta_row["fp"]),
            "tn": int(tta_row["tn"]),
            "fn": int(tta_row["fn"]),
            "decision": "Rejected: lower IoU",
        },
        {
            "method": "Fold 0 max IoU",
            "setting": (
                f"Threshold "
                f"{float(fold0_best_row['threshold']):.3f}, "
                f"size "
                f"{int(fold0_best_row['minimum_component_size'])}"
            ),
            "iou": float(fold0_best_row["iou"]),
            "f1": float(fold0_best_row["f1"]),
            "precision": float(
                fold0_best_row["precision"]
            ),
            "recall": float(
                fold0_best_row["recall"]
            ),
            "tp": int(fold0_best_row["tp"]),
            "fp": int(fold0_best_row["fp"]),
            "tn": int(fold0_best_row["tn"]),
            "fn": int(fold0_best_row["fn"]),
            "decision": (
                "Rejected: too many false positives"
            ),
        },
        {
            "method": "Fold 1 tuned",
            "setting": (
                f"Threshold "
                f"{float(fold1_best_row['threshold']):.3f}, "
                f"size "
                f"{int(fold1_best_row['minimum_component_size'])}"
            ),
            "iou": float(fold1_best_row["iou"]),
            "f1": float(fold1_best_row["f1"]),
            "precision": float(
                fold1_best_row["precision"]
            ),
            "recall": float(
                fold1_best_row["recall"]
            ),
            "tp": int(fold1_best_row["tp"]),
            "fp": int(fold1_best_row["fp"]),
            "tn": int(fold1_best_row["tn"]),
            "fn": int(fold1_best_row["fn"]),
            "decision": "Rejected: weak validation",
        },
        {
            "method": "Seed 123",
            "setting": (
                f"Threshold "
                f"{float(seed123_row['threshold']):.3f}, "
                f"size "
                f"{int(seed123_row['minimum_component_size'])}"
            ),
            "iou": float(seed123_row["iou"]),
            "f1": float(seed123_row["f1"]),
            "precision": float(
                seed123_row["precision"]
            ),
            "recall": float(
                seed123_row["recall"]
            ),
            "tp": int(seed123_row["tp"]),
            "fp": int(seed123_row["fp"]),
            "tn": int(seed123_row["tn"]),
            "fn": int(seed123_row["fn"]),
            "decision": "Used in ensemble",
        },
        {
            "method": "Final ensemble",
            "setting": (
                f"Threshold "
                f"{float(ensemble_row['threshold']):.3f}, "
                f"size "
                f"{int(ensemble_row['minimum_component_size'])}"
            ),
            "iou": float(ensemble_row["iou"]),
            "f1": float(ensemble_row["f1"]),
            "precision": float(
                ensemble_row["precision"]
            ),
            "recall": float(
                ensemble_row["recall"]
            ),
            "tp": int(ensemble_row["tp"]),
            "fp": int(ensemble_row["fp"]),
            "tn": int(ensemble_row["tn"]),
            "fn": int(ensemble_row["fn"]),
            "decision": "Selected final model",
        },
    ]

    experiment_dataframe = pd.DataFrame(
        experiment_records
    )

    if len(final_submission_dataframe) != (
        EXPECTED_IMAGE_COUNT
    ):
        raise RuntimeError(
            "Unexpected final submission row count. "
            f"Expected {EXPECTED_IMAGE_COUNT}, "
            f"found {len(final_submission_dataframe)}."
        )

    final_presence = final_submission_dataframe[
        "contains_pool"
    ].apply(convert_to_bool)

    final_positive_count = int(
        final_presence.sum()
    )

    final_empty_count = int(
        (~final_presence).sum()
    )

    final_pool_pixels = int(
        final_submission_dataframe[
            "predicted_pool_pixels"
        ].sum()
    )

    raw_presence = raw_ensemble_dataframe[
        "contains_pool"
    ].apply(convert_to_bool)

    raw_positive_count = int(
        raw_presence.sum()
    )

    false_positive_review_count = int(
        (
            review_dataframe[
                "manual_category"
            ]
            .astype(str)
            .str.strip()
            .str.lower()
            == "false_positive"
        ).sum()
    )

    status_counts = (
        comparison_dataframe[
            "status"
        ].value_counts()
    )

    presence_changes = int(
        status_counts.get(
            "baseline_empty_ensemble_positive",
            0,
        )
        + status_counts.get(
            "baseline_positive_ensemble_empty",
            0,
        )
    )

    shape_changes = int(
        status_counts.get(
            "both_positive_shape_changed",
            0,
        )
    )

    project_summary = {
        "final_positive_count": (
            final_positive_count
        ),
        "final_empty_count": final_empty_count,
        "final_pool_pixels": final_pool_pixels,
        "raw_positive_count": raw_positive_count,
        "reviewed_false_positives": (
            false_positive_review_count
        ),
        "presence_changes": presence_changes,
        "shape_changes": shape_changes,
    }

    return (
        experiment_dataframe,
        project_summary,
    )


def draw_metric_comparison(
    axis,
    experiment_dataframe: pd.DataFrame,
) -> None:
    """
    Draw IoU and F1 results for all experiments.
    """
    methods = experiment_dataframe[
        "method"
    ].tolist()

    iou_values = experiment_dataframe[
        "iou"
    ].to_numpy()

    f1_values = experiment_dataframe[
        "f1"
    ].to_numpy()

    positions = np.arange(len(methods))
    bar_height = 0.36

    axis.barh(
        positions - bar_height / 2,
        iou_values,
        height=bar_height,
        label="IoU",
    )

    axis.barh(
        positions + bar_height / 2,
        f1_values,
        height=bar_height,
        label="F1",
    )

    axis.set_yticks(positions)
    axis.set_yticklabels(methods)
    axis.invert_yaxis()

    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel("Metric value")
    axis.set_title(
        "Validated model and inference experiments"
    )

    axis.grid(
        axis="x",
        alpha=0.25,
    )

    axis.legend(
        loc="lower right"
    )

    for index, value in enumerate(iou_values):
        axis.text(
            value + 0.01,
            index - bar_height / 2,
            f"{value:.3f}",
            va="center",
            fontsize=8,
        )

    for index, value in enumerate(f1_values):
        axis.text(
            value + 0.01,
            index + bar_height / 2,
            f"{value:.3f}",
            va="center",
            fontsize=8,
        )


def draw_error_comparison(
    axis,
    experiment_dataframe: pd.DataFrame,
) -> None:
    """
    Compare TP, FP and FN for the most important
    production candidates.
    """
    selected_methods = [
        "Baseline selected",
        "TTA 3-way",
        "Final ensemble",
    ]

    selected_dataframe = (
        experiment_dataframe[
            experiment_dataframe[
                "method"
            ].isin(selected_methods)
        ]
        .set_index("method")
        .loc[selected_methods]
        .reset_index()
    )

    positions = np.arange(
        len(selected_dataframe)
    )

    width = 0.24

    axis.bar(
        positions - width,
        selected_dataframe["tp"],
        width=width,
        label="TP",
    )

    axis.bar(
        positions,
        selected_dataframe["fp"],
        width=width,
        label="FP",
    )

    axis.bar(
        positions + width,
        selected_dataframe["fn"],
        width=width,
        label="FN",
    )

    axis.set_xticks(positions)

    axis.set_xticklabels(
        [
            "Baseline",
            "TTA",
            "Ensemble",
        ]
    )

    axis.set_ylabel("Number of validation images")

    axis.set_title(
        "Pool-presence classification comparison"
    )

    axis.grid(
        axis="y",
        alpha=0.25,
    )

    axis.legend()


def draw_final_output_summary(
    axis,
    project_summary: dict,
) -> None:
    """
    Show the composition of the final 30,599 masks.
    """
    values = [
        project_summary[
            "final_positive_count"
        ],
        project_summary[
            "final_empty_count"
        ],
    ]

    labels = [
        "Predicted pool",
        "Empty mask",
    ]

    axis.pie(
        values,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
    )

    axis.set_title(
        "Final unlabelled prediction output"
    )

    total = sum(values)

    axis.text(
        0,
        -1.35,
        (
            f"{total:,} total masks\n"
            f"{values[0]:,} pool-positive masks\n"
            f"{values[1]:,} empty masks\n"
            f"{project_summary['final_pool_pixels']:,} "
            f"predicted pool pixels"
        ),
        ha="center",
        va="top",
        fontsize=10,
    )


def draw_experiment_table(
    axis,
    experiment_dataframe: pd.DataFrame,
) -> None:
    """
    Draw a compact table containing the important
    experiment decisions.
    """
    axis.axis("off")

    table_dataframe = (
        experiment_dataframe[
            [
                "method",
                "setting",
                "iou",
                "f1",
                "fp",
                "fn",
                "decision",
            ]
        ].copy()
    )

    table_dataframe["iou"] = (
        table_dataframe["iou"]
        .map(lambda value: f"{value:.4f}")
    )

    table_dataframe["f1"] = (
        table_dataframe["f1"]
        .map(lambda value: f"{value:.4f}")
    )

    table = axis.table(
        cellText=table_dataframe.values,
        colLabels=[
            "Method",
            "Setting",
            "IoU",
            "F1",
            "FP",
            "FN",
            "Decision",
        ],
        loc="center",
        cellLoc="center",
        colWidths=[
            0.15,
            0.22,
            0.08,
            0.08,
            0.05,
            0.05,
            0.23,
        ],
    )

    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1.0, 1.45)

    axis.set_title(
        "Experiment and ablation summary",
        pad=12,
    )


def draw_workflow_and_strength(
    axis,
    experiment_dataframe: pd.DataFrame,
    project_summary: dict,
) -> None:
    """
    Draw the final technical workflow and project
    strength assessment.
    """
    axis.set_xlim(0, 16)
    axis.set_ylim(0, 5)
    axis.axis("off")

    workflow_steps = [
        (
            "Labelled RGBI data",
            "Images + masks",
        ),
        (
            "Two Fold-0 models",
            "Seed 42 + seed 123",
        ),
        (
            "Probability ensemble",
            "50% + 50%",
        ),
        (
            "Post-processing",
            "Threshold 0.50\nsize 125",
        ),
        (
            "30,599 images",
            "Full unlabelled inference",
        ),
        (
            "Quality control",
            "Earlier review decisions",
        ),
        (
            "Final submission",
            "30,599 valid masks",
        ),
    ]

    box_width = 1.75
    box_height = 1.15
    start_x = 0.15
    gap = 0.30
    box_y = 2.7

    for index, (title, description) in enumerate(
        workflow_steps
    ):
        box_x = start_x + index * (
            box_width + gap
        )

        patch = FancyBboxPatch(
            (box_x, box_y),
            box_width,
            box_height,
            boxstyle="round,pad=0.08",
            linewidth=1.2,
            facecolor="white",
            edgecolor="black",
        )

        axis.add_patch(patch)

        axis.text(
            box_x + box_width / 2,
            box_y + 0.75,
            title,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

        axis.text(
            box_x + box_width / 2,
            box_y + 0.34,
            description,
            ha="center",
            va="center",
            fontsize=8,
        )

        if index < len(workflow_steps) - 1:
            axis.annotate(
                "",
                xy=(
                    box_x + box_width + gap - 0.05,
                    box_y + box_height / 2,
                ),
                xytext=(
                    box_x + box_width + 0.05,
                    box_y + box_height / 2,
                ),
                arrowprops={
                    "arrowstyle": "->",
                    "linewidth": 1.2,
                },
            )

    baseline_row = experiment_dataframe[
        experiment_dataframe["method"]
        == "Baseline selected"
    ].iloc[0]

    ensemble_row = experiment_dataframe[
        experiment_dataframe["method"]
        == "Final ensemble"
    ].iloc[0]

    iou_gain = (
        float(ensemble_row["iou"])
        - float(baseline_row["iou"])
    )

    f1_change = (
        float(ensemble_row["f1"])
        - float(baseline_row["f1"])
    )

    strength_text = (
        f"Technical project strength: "
        f"{PROJECT_STRENGTH_SCORE:.1f}/10\n\n"
        f"Final ensemble IoU: "
        f"{ensemble_row['iou']:.4f}\n"
        f"Baseline IoU: "
        f"{baseline_row['iou']:.4f}\n"
        f"Absolute IoU gain: "
        f"{iou_gain:+.4f}\n"
        f"F1 change: "
        f"{f1_change:+.4f}\n\n"
        f"Baseline-to-ensemble presence changes: "
        f"{project_summary['presence_changes']:,}\n"
        f"Positive shape changes: "
        f"{project_summary['shape_changes']:,}\n"
        f"Raw ensemble positives: "
        f"{project_summary['raw_positive_count']:,}\n"
        f"Final positives after review decisions: "
        f"{project_summary['final_positive_count']:,}\n"
        f"Previously confirmed false positives: "
        f"{project_summary['reviewed_false_positives']:,}"
    )

    axis.text(
        0.25,
        1.95,
        strength_text,
        ha="left",
        va="top",
        fontsize=10,
        bbox={
            "boxstyle": "round,pad=0.6",
            "facecolor": "white",
            "edgecolor": "black",
        },
    )

    strengths = (
        "Why the project is strong:\n"
        "• Four-channel RGB + infrared segmentation\n"
        "• Spatial fold-based validation\n"
        "• Baseline, TTA, hard-negative and fold experiments\n"
        "• Two independently trained seed models\n"
        "• Fair same-fold ensemble evaluation\n"
        "• Systematic threshold and component-size search\n"
        "• Full inference on 30,599 images\n"
        "• Automated mask, CSV and submission validation"
    )

    limitations = (
        "Why it is not automatically 10/10:\n"
        "• Final comparison is mainly based on Fold 0\n"
        "• No hidden challenge-test score is available yet\n"
        "• Ensemble improves IoU but slightly reduces F1\n"
        "• A complete multi-fold ensemble was not used"
    )

    axis.text(
        6.0,
        1.95,
        strengths,
        ha="left",
        va="top",
        fontsize=10,
    )

    axis.text(
        12.0,
        1.95,
        limitations,
        ha="left",
        va="top",
        fontsize=10,
    )


def save_text_summary(
    experiment_dataframe: pd.DataFrame,
    project_summary: dict,
) -> None:
    """
    Create a reusable text summary for the report,
    documentation and presentation.
    """
    baseline_row = experiment_dataframe[
        experiment_dataframe["method"]
        == "Baseline selected"
    ].iloc[0]

    ensemble_row = experiment_dataframe[
        experiment_dataframe["method"]
        == "Final ensemble"
    ].iloc[0]

    iou_gain = (
        ensemble_row["iou"]
        - baseline_row["iou"]
    )

    summary_lines = [
        "FINAL POOL SEGMENTATION PROJECT SUMMARY",
        "=" * 60,
        "",
        "Selected model:",
        "50/50 probability ensemble of two Fold-0 U-Net models",
        "",
        "Model architecture:",
        "Four-channel U-Net with ResNet34 encoder",
        "",
        "Input:",
        "RGB + infrared aerial images",
        "",
        "Final inference settings:",
        "Prediction threshold: 0.50",
        "Minimum connected-component size: 125 pixels",
        "",
        "Validation results:",
        (
            f"Baseline IoU: "
            f"{baseline_row['iou']:.6f}"
        ),
        (
            f"Final ensemble IoU: "
            f"{ensemble_row['iou']:.6f}"
        ),
        (
            f"Absolute IoU improvement: "
            f"{iou_gain:+.6f}"
        ),
        (
            f"Final ensemble F1: "
            f"{ensemble_row['f1']:.6f}"
        ),
        (
            f"Final ensemble precision: "
            f"{ensemble_row['precision']:.6f}"
        ),
        (
            f"Final ensemble recall: "
            f"{ensemble_row['recall']:.6f}"
        ),
        "",
        "Final unlabelled prediction:",
        (
            f"Total masks: "
            f"{EXPECTED_IMAGE_COUNT:,}"
        ),
        (
            f"Pool-positive masks: "
            f"{project_summary['final_positive_count']:,}"
        ),
        (
            f"Empty masks: "
            f"{project_summary['final_empty_count']:,}"
        ),
        (
            f"Predicted pool pixels: "
            f"{project_summary['final_pool_pixels']:,}"
        ),
        "",
        "Project assessment:",
        (
            f"Technical strength: "
            f"{PROJECT_STRENGTH_SCORE:.1f}/10"
        ),
        "",
        "The project is technically strong because it includes",
        "systematic experimentation, a validated two-seed ensemble,",
        "four-channel segmentation, post-processing optimization,",
        "large-scale inference and automated submission validation.",
        "",
        "The main limitation is that the final model comparison",
        "is based primarily on one validation fold and the hidden",
        "challenge-test score is not yet known.",
    ]

    TEXT_SUMMARY_PATH.write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )


def main() -> None:
    print("=" * 70)
    print("CREATING FINAL PROJECT DASHBOARD")
    print("=" * 70)

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        experiment_dataframe,
        project_summary,
    ) = read_project_results()

    experiment_dataframe.to_csv(
        EXPERIMENT_SUMMARY_PATH,
        index=False,
    )

    figure = plt.figure(
        figsize=(20, 16)
    )

    grid = figure.add_gridspec(
        3,
        2,
        height_ratios=[
            1.15,
            1.0,
            1.25,
        ],
        hspace=0.35,
        wspace=0.25,
    )

    metric_axis = figure.add_subplot(
        grid[0, 0]
    )

    error_axis = figure.add_subplot(
        grid[0, 1]
    )

    final_output_axis = figure.add_subplot(
        grid[1, 0]
    )

    table_axis = figure.add_subplot(
        grid[1, 1]
    )

    workflow_axis = figure.add_subplot(
        grid[2, :]
    )

    draw_metric_comparison(
        axis=metric_axis,
        experiment_dataframe=(
            experiment_dataframe
        ),
    )

    draw_error_comparison(
        axis=error_axis,
        experiment_dataframe=(
            experiment_dataframe
        ),
    )

    draw_final_output_summary(
        axis=final_output_axis,
        project_summary=project_summary,
    )

    draw_experiment_table(
        axis=table_axis,
        experiment_dataframe=(
            experiment_dataframe
        ),
    )

    draw_workflow_and_strength(
        axis=workflow_axis,
        experiment_dataframe=(
            experiment_dataframe
        ),
        project_summary=project_summary,
    )

    figure.suptitle(
        (
            "Final Pool Segmentation Project Dashboard\n"
            "From labelled RGBI training data to the "
            "validated ensemble submission"
        ),
        fontsize=18,
        y=0.99,
    )

    figure.savefig(
        DASHBOARD_PATH,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    save_text_summary(
        experiment_dataframe=(
            experiment_dataframe
        ),
        project_summary=project_summary,
    )

    print("\n" + "=" * 70)
    print("FINAL DASHBOARD CREATED")
    print("=" * 70)

    print("\nDashboard:")
    print(DASHBOARD_PATH)

    print("\nExperiment summary CSV:")
    print(EXPERIMENT_SUMMARY_PATH)

    print("\nProject summary text:")
    print(TEXT_SUMMARY_PATH)

    print("\nFinal model:")
    print(
        "50/50 seed-42 and seed-123 ensemble"
    )

    print("Threshold: 0.50")
    print("Minimum component size: 125")

    print(
        "\nTechnical project strength:",
        f"{PROJECT_STRENGTH_SCORE:.1f}/10",
    )


if __name__ == "__main__":
    main()