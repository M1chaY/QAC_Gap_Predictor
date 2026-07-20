"""使用多个随机种子重复训练统一 QAC 脚本的默认迁移策略。"""

import argparse
import csv
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.models.gnn_finetune_onqac import finetune_on_qac


DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
PARAMS_DIR = MODEL_DIR / "params"

DEFAULT_SEEDS = [42, 123, 456, 789, 2024]


def resolve_baseline_history_path(seed: int) -> Path:
    """兼容重复实验统一命名后的基线历史路径。"""
    repeat = 2 if seed == 42 else 1
    candidates = [
        PARAMS_DIR / f"qac_finetune_history_seed_{seed}_repeat_{repeat}.npz",
        PARAMS_DIR / f"qac_finetune_history_seed_{seed}.npz",
        # 兼容合并前已经生成的历史文件名。
        PARAMS_DIR / f"qac_finetune_history_enhanced_seed_{seed}_repeat_{repeat}.npz",
        PARAMS_DIR / f"qac_finetune_history_enhanced_seed_{seed}.npz",
    ]
    return next((path for path in candidates if path.exists()), candidates[1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the default QAC transfer-learning preset with multiple seeds."
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
        help="Random seeds (default: 42 123 456 789 2024).",
    )
    parser.add_argument("--num-epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument(
        "--summary-suffix",
        default="",
        help="Optional suffix for summary filenames, for example seeds_21_420.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse completed seed-specific checkpoints instead of retraining them.",
    )
    parser.add_argument(
        "--merge-existing",
        action="store_true",
        help="Merge this run with the existing canonical multi-seed CSV report.",
    )
    parser.add_argument(
        "--sort-by",
        choices=("seed", "cv_avg_mae", "test_mae", "test_rmse", "test_r2"),
        default="seed",
        help="Metric used to sort the saved report (default: seed).",
    )
    return parser.parse_args()


def read_run_result(seed: int) -> dict:
    model_path = MODEL_DIR / f"qac_finetuned_seed_{seed}.pt"
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    return {
        "seed": seed,
        "best_epoch": int(checkpoint["best_epoch"]),
        "cv_avg_mae": float(checkpoint["cv_avg_mae"]),
        "test_mae": float(checkpoint["test_mae"]),
        "test_rmse": float(checkpoint["test_rmse"]),
        "test_r2": float(checkpoint["test_r2"]),
        "model_path": str(model_path.relative_to(PROJECT_ROOT)),
        "history_path": str(
            resolve_baseline_history_path(seed).relative_to(PROJECT_ROOT)
        ),
    }


def read_existing_results(csv_path: Path) -> list[dict]:
    """读取已有汇总，并恢复数值字段类型。"""
    if not csv_path.exists():
        return []

    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            rows.append(
                {
                    "seed": int(row["seed"]),
                    "best_epoch": int(row["best_epoch"]),
                    "cv_avg_mae": float(row["cv_avg_mae"]),
                    "test_mae": float(row["test_mae"]),
                    "test_rmse": float(row["test_rmse"]),
                    "test_r2": float(row["test_r2"]),
                    "model_path": row["model_path"],
                    "history_path": row["history_path"],
                }
            )
    return rows


def metric_summary(results: list[dict]) -> dict:
    summary = {"num_runs": len(results), "seeds": [row["seed"] for row in results]}
    for metric in ("best_epoch", "cv_avg_mae", "test_mae", "test_rmse", "test_r2"):
        values = np.asarray([row[metric] for row in results], dtype=float)
        summary[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }
    return summary


def save_summary(results: list[dict], summary_suffix: str = "") -> tuple[Path, Path]:
    PARAMS_DIR.mkdir(exist_ok=True, parents=True)
    suffix = f"_{summary_suffix}" if summary_suffix else ""
    csv_path = PARAMS_DIR / f"qac_finetune_multiseed_results{suffix}.csv"
    json_path = PARAMS_DIR / f"qac_finetune_multiseed_summary{suffix}.json"

    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    payload = {"runs": results, "summary": metric_summary(results)}
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)

    return csv_path, json_path


def main() -> int:
    args = parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        print("Error: seeds must be unique.", file=sys.stderr)
        return 2
    if args.summary_suffix and not args.summary_suffix.replace("_", "").isalnum():
        print("Error: summary suffix may contain only letters, digits, and underscores.", file=sys.stderr)
        return 2

    pretrained_path = MODEL_DIR / "qm9_pretrained.pt"
    dataset_path = DATA_DIR / "qac_prepared.joblib"
    if not pretrained_path.exists() or not dataset_path.exists():
        print("Error: pretrained model or QAC dataset is missing.", file=sys.stderr)
        return 2

    results = []
    failed_seeds = []
    print(f"Running {len(args.seeds)} transfer-learning experiments: {args.seeds}")

    for run_index, seed in enumerate(args.seeds, start=1):
        print("\n" + "#" * 72)
        print(f"Run {run_index}/{len(args.seeds)} - seed={seed}")
        print("#" * 72)
        model_path = MODEL_DIR / f"qac_finetuned_seed_{seed}.pt"
        history_path = resolve_baseline_history_path(seed)
        if args.skip_existing and model_path.exists() and history_path.exists():
            print(f"Reusing completed checkpoint: {model_path}")
            results.append(read_run_result(seed))
            continue

        success = finetune_on_qac(
            pretrained_path=pretrained_path,
            dataset_path=dataset_path,
            num_samples=100,
            n_folds=5,
            num_epochs=args.num_epochs,
            patience=args.patience,
            batch_size=8,
            lr=0.001531,
            freeze_strategy="C",
            legacy_split=True,
            coord_noise_std=0.01,
            node_mask_ratio=0.1,
            seed=seed,
            output_suffix=f"seed_{seed}",
            preset_name="last_gat_plus_head_augmented",
        )
        if success:
            results.append(read_run_result(seed))
        else:
            failed_seeds.append(seed)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not results:
        print("All runs failed.", file=sys.stderr)
        return 1

    if args.merge_existing:
        canonical_csv = PARAMS_DIR / "qac_finetune_multiseed_results.csv"
        merged_by_seed = {
            row["seed"]: row for row in read_existing_results(canonical_csv)
        }
        merged_by_seed.update({row["seed"]: row for row in results})
        results = list(merged_by_seed.values())

    reverse_sort = args.sort_by == "test_r2"
    results.sort(key=lambda row: row[args.sort_by], reverse=reverse_sort)

    csv_path, json_path = save_summary(results, args.summary_suffix)
    summary = metric_summary(results)
    print("\n" + "=" * 72)
    print("Multi-seed summary")
    print("=" * 72)
    for metric in ("cv_avg_mae", "test_mae", "test_rmse", "test_r2"):
        values = summary[metric]
        print(f"{metric}: {values['mean']:.6f} +/- {values['std']:.6f}")
    print(f"Results: {csv_path}")
    print(f"Summary: {json_path}")

    if failed_seeds:
        print(f"Failed seeds: {failed_seeds}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
