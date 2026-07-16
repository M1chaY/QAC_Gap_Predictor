"""对选定随机种子执行重复迁移学习实验，并按种子汇总稳定性。"""

import csv
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.models.gnn_finetune_onqac_enhanced import finetune_on_qac


DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
PARAMS_DIR = MODEL_DIR / "params"
RESULTS_PATH = PARAMS_DIR / "qac_finetune_repeated_seed_results.csv"
SUMMARY_PATH = PARAMS_DIR / "qac_finetune_repeated_seed_summary.json"

SELECTED_SEEDS = [21, 42, 666, 1337, 456]


def read_checkpoint_result(
    seed: int,
    run_label: str,
    model_path: Path,
    history_path: Path,
) -> dict:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    return {
        "seed": seed,
        "run": run_label,
        "best_epoch": int(checkpoint["best_epoch"]),
        "cv_avg_mae": float(checkpoint["cv_avg_mae"]),
        "test_mae": float(checkpoint["test_mae"]),
        "test_rmse": float(checkpoint["test_rmse"]),
        "test_r2": float(checkpoint["test_r2"]),
        "model_path": str(model_path.relative_to(PROJECT_ROOT)),
        "history_path": str(history_path.relative_to(PROJECT_ROOT)),
    }


def summarize_by_seed(results: list[dict]) -> list[dict]:
    summaries = []
    for seed in SELECTED_SEEDS:
        seed_rows = [row for row in results if row["seed"] == seed]
        item = {"seed": seed, "num_runs": len(seed_rows)}
        for metric in ("cv_avg_mae", "test_mae", "test_rmse", "test_r2"):
            values = np.asarray([row[metric] for row in seed_rows], dtype=float)
            item[metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
        summaries.append(item)
    summaries.sort(key=lambda row: row["test_rmse"]["mean"])
    return summaries


def save_reports(results: list[dict]) -> None:
    PARAMS_DIR.mkdir(exist_ok=True, parents=True)
    results.sort(key=lambda row: (row["seed"], row["run"]))
    with RESULTS_PATH.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    payload = {
        "selected_seeds": SELECTED_SEEDS,
        "total_runs": len(results),
        "runs": results,
        "summary_by_seed_sorted_by_mean_test_rmse": summarize_by_seed(results),
    }
    with SUMMARY_PATH.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def existing_runs() -> list[dict]:
    results = []
    for seed in SELECTED_SEEDS:
        model_path = MODEL_DIR / f"qac_finetuned_enhanced_seed_{seed}.pt"
        repeat = 2 if seed == 42 else 1
        history_path = (
            PARAMS_DIR
            / f"qac_finetune_history_enhanced_seed_{seed}_repeat_{repeat}.npz"
        )
        results.append(
            read_checkpoint_result(
                seed, f"repeat_{repeat}", model_path, history_path
            )
        )

    results.append(
        read_checkpoint_result(
            42,
            "repeat_1",
            MODEL_DIR / "qac_finetuned_enhanced.pt",
            PARAMS_DIR / "qac_finetune_history_enhanced_seed_42_repeat_1.npz",
        )
    )
    return results


def planned_repetitions() -> list[tuple[int, int]]:
    plan = []
    for seed in SELECTED_SEEDS:
        start_repeat = 3 if seed == 42 else 2
        for repeat in range(start_repeat, 6):
            plan.append((seed, repeat))
    return plan


def main() -> int:
    pretrained_path = MODEL_DIR / "qm9_pretrained.pt"
    dataset_path = DATA_DIR / "qac_prepared.joblib"
    results = existing_runs()
    plan = planned_repetitions()

    print(f"Selected seeds: {SELECTED_SEEDS}")
    print(f"Existing runs: {len(results)}, new training runs: {len(plan)}")
    save_reports(results)

    failed = []
    for index, (seed, repeat) in enumerate(plan, start=1):
        suffix = f"seed_{seed}_repeat_{repeat}"
        model_path = MODEL_DIR / f"qac_finetuned_enhanced_{suffix}.pt"
        history_path = PARAMS_DIR / f"qac_finetune_history_enhanced_{suffix}.npz"
        print("\n" + "#" * 72)
        print(f"New run {index}/{len(plan)}: seed={seed}, repeat={repeat}")
        print("#" * 72)

        if model_path.exists() and history_path.exists():
            print(f"Reusing completed checkpoint: {model_path}")
            success = True
        else:
            success = finetune_on_qac(
                pretrained_path=pretrained_path,
                dataset_path=dataset_path,
                num_samples=100,
                n_folds=5,
                num_epochs=1000,
                patience=50,
                batch_size=8,
                lr=0.001531,
                freeze_strategy="C",
                legacy_split=True,
                coord_noise_std=0.01,
                node_mask_ratio=0.1,
                seed=seed,
                output_suffix=suffix,
            )

        if success:
            results.append(
                read_checkpoint_result(
                    seed, f"repeat_{repeat}", model_path, history_path
                )
            )
            save_reports(results)
        else:
            failed.append({"seed": seed, "repeat": repeat})

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = summarize_by_seed(results)
    print("\n" + "=" * 72)
    print("Repeated-seed summary (sorted by mean test RMSE)")
    print("=" * 72)
    for row in summary:
        metric = row["test_rmse"]
        print(
            f"seed={row['seed']}: runs={row['num_runs']}, "
            f"RMSE={metric['mean']:.6f} +/- {metric['std']:.6f}"
        )
    print(f"Results: {RESULTS_PATH}")
    print(f"Summary: {SUMMARY_PATH}")

    if failed:
        print(f"Failed runs: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
