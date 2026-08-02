"""Plot the five QAC fine-tuning training-loss histories in one figure."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from qac_gap.paths import OUTPUTS_DIR


DEFAULT_SEEDS = (42, 123, 456, 789, 2024)
DEFAULT_INPUT_DIR = OUTPUTS_DIR / "qac_finetune"
DEFAULT_OUTPUT_PATH = OUTPUTS_DIR / "figures" / "qac_finetune_five_seed_loss.png"
SEED_COLORS = {
    42: "#0072B2",
    123: "#E69F00",
    456: "#009E73",
    789: "#D55E00",
    2024: "#CC79A7",
}
REQUIRED_COLUMNS = {"epoch", "online_train_mae"}


def load_finetune_histories(
    input_dir: Path, seeds: Iterable[int] = DEFAULT_SEEDS
) -> dict[int, pd.DataFrame]:
    """Load and validate one training-history CSV per seed."""
    histories: dict[int, pd.DataFrame] = {}
    for seed in seeds:
        path = input_dir / f"training_history_seed_{seed}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing fine-tuning history for seed {seed}: {path}")
        frame = pd.read_csv(path)
        missing = REQUIRED_COLUMNS - set(frame.columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
        frame = frame.copy()
        frame["epoch"] = pd.to_numeric(frame["epoch"], errors="raise").astype(int)
        frame["online_train_mae"] = pd.to_numeric(
            frame["online_train_mae"], errors="raise"
        )
        if frame.empty:
            raise ValueError(f"{path.name} contains no training epochs")
        if frame["epoch"].duplicated().any() or not frame["epoch"].is_monotonic_increasing:
            raise ValueError(f"{path.name} epochs must be unique and increasing")
        if frame["online_train_mae"].isna().any():
            raise ValueError(f"{path.name} contains missing training losses")
        histories[int(seed)] = frame
    return histories


def plot_finetune_loss_curves(
    histories: dict[int, pd.DataFrame],
    output_path: Path,
    title: str = "QAC Fine-tuning: Training Loss by Seed",
    figsize: tuple[float, float] = (8.5, 8),
    dpi: int = 600,
) -> Path:
    """Draw the five per-epoch online training-MAE curves."""
    if not histories:
        raise ValueError("At least one fine-tuning history is required")

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    fallback_colors = plt.get_cmap("tab10").colors

    for index, (seed, frame) in enumerate(histories.items()):
        ax.plot(
            frame["epoch"],
            frame["online_train_mae"],
            linewidth=1,
            alpha=0.85,
            color=SEED_COLORS.get(seed, fallback_colors[index % len(fallback_colors)]),
            label=f"Seed {seed}",
        )

    ax.set_xlabel("Epoch", fontsize=20)
    ax.set_ylabel("Training Loss (MAE)", fontsize=20)
    ax.set_title(title, fontsize=24, pad=10)
    ax.legend(frameon=False, fontsize=14, loc="upper right")
    ax.grid(False)
    ax.tick_params(
        axis="both", which="both", length=3, width=1, colors="black", labelsize=18
    )
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1)
        spine.set_color("black")

    fig.tight_layout()
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, transparent=False)
    base_path = output_path.with_suffix("")
    fig.savefig(base_path.with_suffix(".svg"), bbox_inches="tight", transparent=False)
    fig.savefig(base_path.with_suffix(".pdf"), bbox_inches="tight", transparent=False)
    fig.savefig(
        base_path.with_suffix(".tiff"), dpi=dpi, bbox_inches="tight", transparent=False
    )
    plt.close(fig)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot all five QAC fine-tuning training-loss curves."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--title", default="QAC Fine-tuning: Training Loss by Seed"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    histories = load_finetune_histories(args.input_dir.resolve(), args.seeds)
    output = plot_finetune_loss_curves(histories, args.output, title=args.title)
    print(f"Five-seed fine-tuning loss figure saved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
