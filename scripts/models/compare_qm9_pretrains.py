"""Compare the legacy and current Optuna pretraining runs.

The legacy run is an isolated demo trained on the current dataset. The current
run is the official workflow output. Both must report the same current dataset
hash, split sizes, seed, and selection policy before a comparison is emitted.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEGACY_METRICS = (
    PROJECT_ROOT
    / "models"
    / "demo"
    / "legacy_optuna_pretrain"
    / "metrics.json"
)
DEFAULT_CURRENT_METRICS = (
    PROJECT_ROOT / "models" / "params" / "qm9_pretrain_metrics.json"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "models" / "comparisons" / "qm9_pretrain_old_vs_new"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare isolated legacy and official current QM9 pretrains."
    )
    parser.add_argument(
        "--legacy-metrics", type=Path, default=DEFAULT_LEGACY_METRICS
    )
    parser.add_argument(
        "--current-metrics", type=Path, default=DEFAULT_CURRENT_METRICS
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def display_value(value) -> str:
    if isinstance(value, list):
        return " / ".join(str(item) for item in value)
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def dataframe_to_markdown(frame: pd.DataFrame) -> str:
    """Render a small DataFrame without pandas' optional tabulate dependency."""
    rendered = frame.copy()
    for column in rendered.columns:
        if pd.api.types.is_float_dtype(rendered[column]):
            rendered[column] = rendered[column].map(lambda value: f"{value:.6f}")
        else:
            rendered[column] = rendered[column].map(str)

    def escape(value: str) -> str:
        return value.replace("|", r"\|").replace("\n", " ")

    headers = [escape(str(column)) for column in rendered.columns]
    rows = [
        [escape(str(value)) for value in row]
        for row in rendered.itertuples(index=False, name=None)
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def validate_comparability(legacy: dict, current: dict) -> None:
    mismatches = []
    for key in ("current_dataset_sha256", "current_dataset_samples"):
        old_value = legacy["run"].get(key)
        new_value = current["run"].get(key)
        if old_value != new_value:
            mismatches.append(f"{key}: legacy={old_value}, current={new_value}")

    for key in ("seed", "batch_size", "selection_policy"):
        old_value = legacy["training"].get(key)
        new_value = current["training"].get(key)
        if old_value != new_value:
            mismatches.append(f"{key}: legacy={old_value}, current={new_value}")

    if legacy["run"].get("role") != "legacy_demo":
        mismatches.append("legacy input is not labeled legacy_demo")
    if current["run"].get("role") != "official":
        mismatches.append("current input is not labeled official")
    if mismatches:
        raise ValueError("Runs are not directly comparable: " + "; ".join(mismatches))


def build_hyperparameter_rows(legacy: dict, current: dict) -> list[dict]:
    old = legacy["hyperparameters"]
    new = current["hyperparameters"]
    rows = []
    for key in (
        "gat_dims",
        "mlp_dims",
        "num_heads",
        "dropout",
        "lr",
        "weight_decay",
    ):
        rows.append(
            {
                "parameter": key,
                "legacy_30902_search": display_value(old[key]),
                "current_200_trial_search": display_value(new[key]),
            }
        )
    rows.append(
        {
            "parameter": "model_parameters",
            "legacy_30902_search": legacy["model_parameters"],
            "current_200_trial_search": current["model_parameters"],
        }
    )
    return rows


def build_metric_rows(legacy: dict, current: dict) -> list[dict]:
    rows = []
    for run_label, payload in (
        ("legacy_30902_search", legacy),
        ("current_200_trial_search", current),
    ):
        for snapshot in ("last_epoch", "restored_best_checkpoint"):
            for split_name in ("train", "val", "test"):
                rows.append(
                    {
                        "run": run_label,
                        "snapshot": snapshot,
                        "epoch": (
                            payload["training"]["last_epoch"]
                            if snapshot == "last_epoch"
                            else payload["training"]["best_epoch"]
                        ),
                        "split": split_name,
                        **payload["snapshots"][snapshot][split_name],
                    }
                )
    return rows


def plot_training_curves(
    legacy: dict, current: dict, output_dir: Path
) -> Path:
    old_history = pd.read_csv(legacy["artifacts"]["history_csv"])
    new_history = pd.read_csv(current["artifacts"]["history_csv"])
    series = (
        ("Legacy 30,902-search params", legacy, old_history, "#4472C4"),
        ("Current 200-trial params", current, new_history, "#C55A11"),
    )

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    panels = (
        ("train_online_mae", "Train online MAE", False),
        ("val_mae", "Validation MAE", False),
        ("val_r2", "Validation R²", False),
        ("learning_rate", "Learning rate", True),
    )
    for axis, (column, label, log_scale) in zip(axes.flat, panels):
        for run_label, payload, history, color in series:
            axis.plot(
                history["epoch"],
                history[column],
                label=run_label,
                color=color,
                linewidth=1.5,
            )
            if column == "val_mae":
                best_epoch = int(payload["training"]["best_epoch"])
                best_row = history.loc[history["epoch"] == best_epoch].iloc[0]
                axis.scatter(
                    [best_epoch],
                    [best_row[column]],
                    color=color,
                    marker="o",
                    s=45,
                    zorder=3,
                )
        axis.set_xlabel("Epoch")
        axis.set_ylabel(label)
        axis.grid(alpha=0.2)
        if log_scale:
            axis.set_yscale("log")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("QM9 pretraining process: legacy vs current hyperparameters")
    fig.tight_layout()
    path = output_dir / "training_curves_comparison.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_best_metrics(legacy: dict, current: dict, output_dir: Path) -> Path:
    labels = ["Train", "Val", "Test"]
    old = legacy["snapshots"]["restored_best_checkpoint"]
    new = current["snapshots"]["restored_best_checkpoint"]
    x = np.arange(len(labels))
    width = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for axis, metric, title in zip(
        axes, ("mae", "rmse", "r2"), ("MAE ↓", "RMSE ↓", "R² ↑")
    ):
        old_values = [old[name.lower()][metric] for name in labels]
        new_values = [new[name.lower()][metric] for name in labels]
        axis.bar(
            x - width / 2,
            old_values,
            width,
            label="Legacy 30,902-search params",
            color="#4472C4",
        )
        axis.bar(
            x + width / 2,
            new_values,
            width,
            label="Current 200-trial params",
            color="#C55A11",
        )
        axis.set_xticks(x, labels)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Restored best-checkpoint metrics")
    fig.tight_layout()
    path = output_dir / "best_checkpoint_metrics_comparison.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_test_predictions(legacy: dict, current: dict, output_dir: Path) -> Path:
    frames = []
    for label, payload in (
        ("Legacy 30,902-search params", legacy),
        ("Current 200-trial params", current),
    ):
        frame = pd.read_csv(payload["artifacts"]["predictions_csv"])
        frame = frame.loc[frame["split"] == "test"].copy()
        frames.append((label, frame))

    all_values = np.concatenate(
        [
            frame[["target", "prediction"]].to_numpy().ravel()
            for _, frame in frames
        ]
    )
    lower = float(np.nanmin(all_values))
    upper = float(np.nanmax(all_values))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharex=True, sharey=True)
    for axis, (label, frame) in zip(axes, frames):
        axis.scatter(
            frame["target"],
            frame["prediction"],
            s=8,
            alpha=0.35,
            edgecolors="none",
        )
        axis.plot([lower, upper], [lower, upper], "--", color="gray", linewidth=1)
        axis.set_title(label)
        axis.set_xlabel("Target gap (eV)")
        axis.set_ylabel("Predicted gap (eV)")
        axis.grid(alpha=0.15)
    fig.suptitle("Test predictions from restored best checkpoints")
    fig.tight_layout()
    path = output_dir / "test_predictions_comparison.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def write_report(
    legacy: dict,
    current: dict,
    hyperparameters: pd.DataFrame,
    metrics: pd.DataFrame,
    output_dir: Path,
) -> Path:
    best = metrics.loc[metrics["snapshot"] == "restored_best_checkpoint"]
    old_test = best.loc[
        (best["run"] == "legacy_30902_search") & (best["split"] == "test")
    ].iloc[0]
    new_test = best.loc[
        (best["run"] == "current_200_trial_search") & (best["split"] == "test")
    ].iloc[0]
    mae_delta = float(new_test["mae"] - old_test["mae"])
    mae_change_pct = mae_delta / float(old_test["mae"]) * 100.0

    best_table = best.pivot(
        index=["run", "epoch"], columns="split", values=["r2", "mae", "rmse"]
    ).reset_index()
    best_table.columns = [
        "_".join(str(part) for part in column if part)
        if isinstance(column, tuple)
        else column
        for column in best_table.columns
    ]

    lines = [
        "# QM9 old-vs-new Optuna hyperparameter pretraining comparison",
        "",
        "## Comparison contract",
        "",
        f"- Legacy parameter source originally searched on "
        f"{legacy['run']['source_config_dataset_samples']:,} samples.",
        f"- Current parameter source is the completed 200-trial study started "
        f"on 2026-07-17.",
        f"- Both models were retrained on the same current "
        f"{current['run']['current_dataset_samples']:,}-sample dataset, seed "
        f"{current['training']['seed']}, batch size "
        f"{current['training']['batch_size']}, and identical split indices.",
        "- The saved models are restored to the epoch with minimum validation "
        "MAE; last-epoch metrics are retained separately and are not labeled "
        "as the saved checkpoint.",
        "",
        "## Hyperparameters",
        "",
        dataframe_to_markdown(hyperparameters),
        "",
        "## Restored best-checkpoint results",
        "",
        dataframe_to_markdown(best_table),
        "",
        "## Test-set comparison",
        "",
        f"- Legacy test MAE: {old_test['mae']:.6f} eV",
        f"- Current test MAE: {new_test['mae']:.6f} eV",
        f"- Current minus legacy: {mae_delta:+.6f} eV "
        f"({mae_change_pct:+.2f}%).",
        "",
        "## Excluded historical snapshot",
        "",
        "The interrupted 27,076-sample Optuna snapshot archived on 2026-07-17 "
        "was not used because it had only 115 trials and no completed final "
        "evaluation.",
        "",
    ]
    path = output_dir / "comparison.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    legacy_path = args.legacy_metrics.resolve()
    current_path = args.current_metrics.resolve()
    output_dir = args.output_dir.resolve()
    if not legacy_path.exists():
        raise SystemExit(f"Legacy metrics not found: {legacy_path}")
    if not current_path.exists():
        raise SystemExit(f"Current metrics not found: {current_path}")

    legacy = load_json(legacy_path)
    current = load_json(current_path)
    validate_comparability(legacy, current)
    output_dir.mkdir(exist_ok=True, parents=True)

    hyperparameters = pd.DataFrame(build_hyperparameter_rows(legacy, current))
    metrics = pd.DataFrame(build_metric_rows(legacy, current))
    hyperparameters.to_csv(output_dir / "hyperparameters.csv", index=False)
    metrics.to_csv(output_dir / "metrics.csv", index=False)

    generated = [
        plot_training_curves(legacy, current, output_dir),
        plot_best_metrics(legacy, current, output_dir),
        plot_test_predictions(legacy, current, output_dir),
        write_report(legacy, current, hyperparameters, metrics, output_dir),
    ]

    print("=" * 72)
    print("QM9 PRETRAIN COMPARISON COMPLETE")
    print("=" * 72)
    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
