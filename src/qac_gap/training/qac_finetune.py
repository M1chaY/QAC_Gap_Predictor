"""QAC fine-tuning with a pretrained encoder and a new prediction head.

The fixed 24-molecule Test set is intentionally unavailable until five
training-only checkpoints pass the complete protocol gate.  A durable external
record prevents an accidental second evaluation of the already-observed Test.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader


from qac_gap.model.checkpoints import (
    create_model_from_checkpoint,
    load_finetuned_model,
    load_pretrained_checkpoint,
)
from qac_gap.inference.qac_predict import (
    load_prediction_candidates,
    smiles_to_graph,
)
from qac_gap.training.qac_finetune_protocol import (
    TARGET_SMILES,
    XLOGP_MAX,
    add_deterministic_ranks,
    aggregate_candidate_predictions,
    attach_pubchem_xlogp,
    candidate_name_for_smiles,
    file_sha256,
    metric_summary,
    predict_prepared_graphs,
    prepare_candidate_graphs,
    resolve_fixed_test_indices,
)
from qac_gap.dataset.joblib_loader import PreparedGraphDataset
from qac_gap.dataset.splitter import set_seed
from qac_gap.io.serialization import write_json
from qac_gap.model.training import evaluate
from qac_gap.molecule.features import FEATURE_COLUMNS
from qac_gap.paths import CONFIG_DIR, PROJECT_ROOT


PROTOCOL_CONFIG_PATH = CONFIG_DIR / "qac_finetune.json"
PROTOCOL_CONFIG = json.loads(PROTOCOL_CONFIG_PATH.read_text(encoding="utf-8"))


def _protocol_path(section: str, key: str) -> Path:
    return PROJECT_ROOT / PROTOCOL_CONFIG[section][key]


DATASET_PATH = _protocol_path("inputs", "dataset")
PRETRAINED_PATH = _protocol_path("inputs", "pretrained")
MANIFEST_PATH = _protocol_path("inputs", "manifest")
CANDIDATE_CSV = _protocol_path("inputs", "candidate_csv")
GOLD_XLSX = _protocol_path("inputs", "gold_xlsx")
PROPERTIES_CSV = _protocol_path("inputs", "properties_csv")
OUTPUT_DIR = _protocol_path("outputs", "training")
CHECKPOINT_DIR = _protocol_path("outputs", "checkpoints")
PREDICTION_DIR = _protocol_path("outputs", "predictions")

PROTOCOL = PROTOCOL_CONFIG["protocol"]
TEST_STATUS = PROTOCOL_CONFIG["test_status"]
TEST_RECORD_NAME = "test_evaluation_record.json"
TRAINING_SEEDS = list(PROTOCOL_CONFIG["training_seeds"])
OPTIMIZER_STEPS = int(PROTOCOL_CONFIG["optimizer_steps"])
BATCH_SIZE = int(PROTOCOL_CONFIG["batch_size"])
LEARNING_RATE = float(PROTOCOL_CONFIG["learning_rate"])
WEIGHT_DECAY = float(PROTOCOL_CONFIG["weight_decay"])
LOSS_NAME = PROTOCOL_CONFIG["loss_name"]
EXPECTED_INPUT_HASHES = dict(PROTOCOL_CONFIG["expected_input_hashes"])
INITIALIZATION = dict(PROTOCOL_CONFIG["initialization"])
BN_STRATEGY = PROTOCOL_CONFIG["bn_strategy"]


def training_schedule(total_steps: int, batches_per_epoch: int) -> list[int]:
    """Return exact full-epoch and final-partial-epoch optimizer step counts."""
    if total_steps <= 0 or batches_per_epoch <= 0:
        raise ValueError("total_steps and batches_per_epoch must be positive")
    complete, remainder = divmod(total_steps, batches_per_epoch)
    return [batches_per_epoch] * complete + ([remainder] if remainder else [])


def set_all_batchnorm_eval(model: torch.nn.Module) -> None:
    """Freeze every BatchNorm running statistic while preserving affine gradients."""
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def initialize_qac_prediction_head(model: torch.nn.Module) -> None:
    """Initialize a new QAC prediction head while preserving the encoder."""
    for module in [*model.mlp_layers, *model.mlp_bns, model.output_layer]:
        module.reset_parameters()


def make_all_parameters_trainable(model: torch.nn.Module) -> dict[str, int | str]:
    """Enable full-model fine-tuning and report the parameter counts."""
    for parameter in model.parameters():
        parameter.requires_grad = True
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {
        "strategy": "all_trainable",
        "total_parameters": total,
        "trainable_parameters": trainable,
        "frozen_parameters": total - trainable,
    }


def calibrate_output_bias(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> float:
    """Apply the development-target mean residual to the output intercept."""
    values = evaluate(model, loader, device)
    shift = float(np.mean(values[4] - values[3]))
    with torch.no_grad():
        model.output_layer.bias.add_(shift)
    return shift


def train_fixed_optimizer_steps(
    model: torch.nn.Module,
    graphs: list,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    batch_size: int,
    total_steps: int,
) -> list[dict]:
    """Train exactly ``total_steps`` times and record the final partial epoch."""
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=True)
    schedule = training_schedule(total_steps, len(loader))
    history: list[dict] = []
    completed_steps = 0
    for epoch, epoch_steps in enumerate(schedule, start=1):
        model.train()
        set_all_batchnorm_eval(model)
        weighted_loss = 0.0
        seen_graphs = 0
        for batch_number, data in enumerate(loader, start=1):
            if batch_number > epoch_steps:
                break
            data = data.to(device)
            optimizer.zero_grad()
            predictions = model(data).reshape(-1)
            targets = data.y.reshape(-1)
            loss = F.l1_loss(predictions, targets)
            loss.backward()
            optimizer.step()
            weighted_loss += float(loss.item()) * int(data.num_graphs)
            seen_graphs += int(data.num_graphs)
            completed_steps += 1
        if seen_graphs == 0:
            raise RuntimeError("An epoch completed without an optimizer step")
        history.append(
            {
                "epoch": epoch,
                "optimizer_steps_this_epoch": epoch_steps,
                "optimizer_steps_total": completed_steps,
                "online_train_mae": weighted_loss / seen_graphs,
            }
        )
    if completed_steps != total_steps:
        raise RuntimeError(f"Expected {total_steps} optimizer steps, got {completed_steps}")
    return history


def metrics_dict(values: tuple) -> dict[str, float]:
    return {"r2": float(values[0]), "mae": float(values[1]), "rmse": float(values[2])}


def input_hashes(args: argparse.Namespace) -> dict[str, str]:
    return {
        "dataset_sha256": file_sha256(args.dataset),
        "pretrained_sha256": file_sha256(args.pretrained),
        "fixed_test_manifest_sha256": file_sha256(args.manifest),
        "candidate_csv_sha256": file_sha256(args.candidate_csv),
        "gold_xlsx_sha256": file_sha256(args.gold_xlsx),
        "properties_csv_sha256": file_sha256(args.properties_csv),
    }


def load_and_validate_inputs(
    args: argparse.Namespace,
) -> tuple[dict[str, str], PreparedGraphDataset, np.ndarray, np.ndarray, pd.DataFrame]:
    """Verify every immutable fine-tuning input before model construction."""
    actual_hashes = input_hashes(args)
    mismatches = [
        f"{name}: expected {EXPECTED_INPUT_HASHES[name]}, got {actual}"
        for name, actual in actual_hashes.items()
        if actual != EXPECTED_INPUT_HASHES[name]
    ]
    if mismatches:
        raise RuntimeError("Fine-tuning input hash mismatch:\n" + "\n".join(mismatches))

    dataset = PreparedGraphDataset(args.dataset)
    test_indices, manifest = resolve_fixed_test_indices(dataset, args.manifest)
    test_set = set(test_indices.tolist())
    development_indices = np.asarray(
        [index for index in range(len(dataset)) if index not in test_set], dtype=int
    )
    if len(development_indices) != 100 or len(test_indices) != 24:
        raise RuntimeError("Fine-tuning requires exactly 100 development and 24 locked Test samples")
    if set(development_indices) & test_set:
        raise RuntimeError("Development and locked Test indices overlap")
    return actual_hashes, dataset, development_indices, test_indices, manifest


def checkpoint_path_for(checkpoint_dir: Path, seed: int) -> Path:
    return checkpoint_dir / f"qac_finetuned_seed_{seed}.pt"


def history_path_for(output_dir: Path, seed: int) -> Path:
    return output_dir / f"training_history_seed_{seed}.csv"


def checkpoint_validation_errors(
    checkpoint: dict,
    seed: int,
    development_indices: np.ndarray,
    test_indices: np.ndarray,
    hashes: dict[str, str],
    pretrained_checkpoint: dict,
) -> list[str]:
    """Return every protocol error that must keep the Test gate closed."""
    info = checkpoint.get("finetune_info", {})
    expected = {
        "protocol": PROTOCOL,
        "seed": seed,
        "development_indices": development_indices.tolist(),
        "test_indices": test_indices.tolist(),
        "input_hashes": hashes,
        "initialization": INITIALIZATION,
        "bn_strategy": BN_STRATEGY,
        "trainable_scope": "full_model",
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "loss": LOSS_NAME,
        "batch_size": BATCH_SIZE,
        "optimizer_steps": OPTIMIZER_STEPS,
        "epochs_including_partial": 77,
        "last_epoch_steps": 12,
        "test_status": TEST_STATUS,
    }
    errors = []
    for key, value in expected.items():
        if info.get(key) != value:
            errors.append(f"{key}: expected {value!r}, got {info.get(key)!r}")
    for key in ("model_state_dict", "model_config", "dataset_info"):
        if key not in checkpoint:
            errors.append(f"{key} missing")
    if checkpoint.get("model_config") != pretrained_checkpoint.get("model_config"):
        errors.append("model_config does not match the hash-verified QM9 checkpoint")
    if checkpoint.get("dataset_info") != pretrained_checkpoint.get("dataset_info"):
        errors.append("dataset_info does not match the hash-verified QM9 checkpoint")
    for key in ("initial_bias_shift", "final_bias_shift", "development_metrics_after_training"):
        if key not in info:
            errors.append(f"{key} missing")
    return errors


def history_validation_errors(history_path: Path) -> list[str]:
    if not history_path.exists():
        return [f"training history missing: {history_path}"]
    history = pd.read_csv(history_path)
    required = {"epoch", "optimizer_steps_this_epoch", "optimizer_steps_total", "online_train_mae"}
    missing = required - set(history.columns)
    if missing:
        return [f"training history missing columns: {sorted(missing)}"]
    if len(history) != 77:
        return [f"training history epoch count: expected 77, got {len(history)}"]
    try:
        epochs = history["epoch"].to_numpy(dtype=int)
        steps = history["optimizer_steps_this_epoch"].to_numpy(dtype=int)
        totals = history["optimizer_steps_total"].to_numpy(dtype=int)
    except (TypeError, ValueError):
        return ["training history has non-integer epoch or optimizer-step values"]
    if not np.array_equal(epochs, np.arange(1, 78)):
        return ["training history epochs are not exactly 1 through 77"]
    if steps.sum() != OPTIMIZER_STEPS or totals[-1] != OPTIMIZER_STEPS:
        return ["training history does not total exactly 1000 optimizer steps"]
    if not np.array_equal(totals, np.cumsum(steps)):
        return ["training history cumulative optimizer steps are inconsistent"]
    if not (np.array_equal(steps[:76], np.full(76, 13)) and steps[-1] == 12):
        return ["training history does not record 76x13 plus final 12 steps"]
    return []


def validate_test_gate(
    checkpoint_paths: list[Path],
    history_paths: list[Path],
    seeds: list[int],
    development_indices: np.ndarray,
    test_indices: np.ndarray,
    hashes: dict[str, str],
    pretrained_checkpoint: dict,
) -> list[dict]:
    """Strictly load five matching training-only checkpoints before Test access."""
    if seeds != TRAINING_SEEDS:
        raise RuntimeError(f"Fine-tuning seeds must be exactly {TRAINING_SEEDS}")
    if len(checkpoint_paths) != 5 or len(set(checkpoint_paths)) != 5:
        raise RuntimeError("Test gate requires five distinct checkpoint paths")
    if len(history_paths) != 5:
        raise RuntimeError("Test gate requires five training histories")

    checkpoints: list[dict] = []
    failures = []
    for path, history_path, seed in zip(checkpoint_paths, history_paths, seeds):
        if not path.exists():
            failures.append(f"seed {seed}: checkpoint missing: {path}")
            continue
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        errors = checkpoint_validation_errors(
            checkpoint, seed, development_indices, test_indices, hashes, pretrained_checkpoint
        )
        errors.extend(history_validation_errors(history_path))
        if not errors:
            try:
                model = create_model_from_checkpoint(checkpoint, torch.device("cpu"))
                del model
            except (KeyError, RuntimeError, TypeError) as error:
                errors.append(f"strict checkpoint load failed: {error}")
        if errors:
            failures.append(f"seed {seed}: " + "; ".join(errors))
        checkpoints.append(checkpoint)
    if failures:
        raise RuntimeError("Test gate remains locked:\n" + "\n".join(failures))
    return checkpoints


def train_one_seed(
    seed: int,
    hashes: dict[str, str],
    dataset: PreparedGraphDataset,
    development_indices: np.ndarray,
    test_indices: np.ndarray,
    pretrained_checkpoint: dict,
    device: torch.device,
    output_dir: Path,
    checkpoint_dir: Path,
) -> Path:
    """Train one protocol-compliant model without constructing a Test loader."""
    checkpoint_path = checkpoint_path_for(checkpoint_dir, seed)
    if checkpoint_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing fine-tuning checkpoint: {checkpoint_path}"
        )
    history_path = history_path_for(output_dir, seed)
    if history_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing training history: {history_path}")

    set_seed(seed)
    development_graphs = [dataset[int(index)] for index in development_indices]
    development_eval_loader = DataLoader(development_graphs, batch_size=32, shuffle=False)
    model = create_model_from_checkpoint(pretrained_checkpoint, device)
    initialize_qac_prediction_head(model)
    initial_bias_shift = calibrate_output_bias(model, development_eval_loader, device)
    trainable = make_all_parameters_trainable(model)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    history = train_fixed_optimizer_steps(
        model, development_graphs, optimizer, device, BATCH_SIZE, OPTIMIZER_STEPS
    )
    final_bias_shift = calibrate_output_bias(model, development_eval_loader, device)
    development_metrics = metrics_dict(evaluate(model, development_eval_loader, device))
    finetune_info = {
        "protocol": PROTOCOL,
        "seed": seed,
        "development_indices": development_indices.tolist(),
        "test_indices": test_indices.tolist(),
        "input_hashes": hashes,
        "initialization": INITIALIZATION,
        "bn_strategy": BN_STRATEGY,
        "trainable_scope": "full_model",
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "loss": LOSS_NAME,
        "batch_size": BATCH_SIZE,
        "optimizer_steps": OPTIMIZER_STEPS,
        "epochs_including_partial": len(history),
        "last_epoch_steps": int(history[-1]["optimizer_steps_this_epoch"]),
        "initial_bias_shift": initial_bias_shift,
        "final_bias_shift": final_bias_shift,
        "trainable_parameters": trainable,
        "development_metrics_after_training": development_metrics,
        "test_status": TEST_STATUS,
    }
    pd.DataFrame(history).to_csv(history_path, index=False)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": pretrained_checkpoint["model_config"],
            "dataset_info": pretrained_checkpoint["dataset_info"],
            "finetune_info": finetune_info,
        },
        checkpoint_path,
    )
    print(
        f"seed={seed}: steps={OPTIMIZER_STEPS}, epochs={len(history)}, "
        f"development MAE={development_metrics['mae']:.6f}, saved={checkpoint_path.name}"
    )
    return checkpoint_path


def test_record_path(output_dir: Path) -> Path:
    return output_dir / TEST_RECORD_NAME


def ensure_test_has_not_been_evaluated(output_dir: Path) -> None:
    path = test_record_path(output_dir)
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        raise RuntimeError(
            "Locked Test evaluation is already recorded as "
            f"{record.get('status', 'UNKNOWN')}; refusing a second evaluation: {path}"
        )


def ensure_final_outputs_are_absent(output_dir: Path, prediction_dir: Path) -> None:
    """Fail before Test access if stale final outputs could cause a partial rerun."""
    protected = [
        test_record_path(output_dir),
        output_dir / "locked_test_metrics_by_seed.csv",
        output_dir / "finetune_summary.json",
        output_dir / "finetune_report.md",
        *[output_dir / f"locked_test_predictions_seed_{seed}.csv" for seed in TRAINING_SEEDS],
        prediction_dir / "qac_candidate_prediction_summary.csv",
        prediction_dir / "qac_top5_selection_frequency.csv",
        prediction_dir / "qac_target_rank_stability.csv",
        *[prediction_dir / f"qac_candidates_seed_{seed}.csv" for seed in TRAINING_SEEDS],
    ]
    existing = [str(path) for path in protected if path.exists()]
    if existing:
        raise RuntimeError(
            "Fine-tuning final output already exists; refusing Test access or overwrite:\n"
            + "\n".join(existing)
        )


def evaluate_locked_test_once(
    checkpoint_paths: list[Path],
    seeds: list[int],
    dataset: PreparedGraphDataset,
    test_indices: np.ndarray,
    manifest: pd.DataFrame,
    device: torch.device,
    output_dir: Path,
    gate_record: dict,
) -> list[dict]:
    """Record intent first, then evaluate each locked-Test model exactly once."""
    ensure_test_has_not_been_evaluated(output_dir)
    record_path = test_record_path(output_dir)
    record = {
        "status": "TEST_EVALUATION_STARTED",
        "protocol": PROTOCOL,
        "seeds": seeds,
        "test_gate_record": str((output_dir / "test_gate_record.json").relative_to(PROJECT_ROOT)),
        "checkpoint_sha256": gate_record["checkpoint_sha256"],
    }
    write_json(record_path, record)

    test_graphs = [dataset[int(index)] for index in test_indices]
    test_loader = DataLoader(test_graphs, batch_size=24, shuffle=False)
    results: list[dict] = []
    try:
        for checkpoint_path, seed in zip(checkpoint_paths, seeds):
            model, _ = load_finetuned_model(checkpoint_path, device)
            values = evaluate(model, test_loader, device)
            predictions, targets = values[3], values[4]
            table = manifest.copy()
            table["dataset_index"] = test_indices
            table["target_gap"] = targets
            table["predicted_gap"] = predictions
            table["residual_target_minus_prediction"] = targets - predictions
            if len(table) != 24 or table["SMILES"].tolist() != manifest["SMILES"].tolist():
                raise RuntimeError("Locked Test prediction order does not match the fixed manifest")
            table.to_csv(output_dir / f"locked_test_predictions_seed_{seed}.csv", index=False)
            results.append(
                {
                    "seed": seed,
                    "test_r2": float(values[0]),
                    "test_mae": float(values[1]),
                    "test_rmse": float(values[2]),
                    "model_path": str(checkpoint_path.relative_to(PROJECT_ROOT)),
                }
            )
            del model
    except Exception:
        record["status"] = "TEST_EVALUATION_INTERRUPTED_DO_NOT_RERUN_AUTOMATICALLY"
        write_json(record_path, record)
        raise

    pd.DataFrame(results).to_csv(output_dir / "locked_test_metrics_by_seed.csv", index=False)
    record["status"] = "TEST_EVALUATION_COMPLETED_ONCE"
    record["metrics_path"] = str(
        (output_dir / "locked_test_metrics_by_seed.csv").relative_to(PROJECT_ROOT)
    )
    write_json(record_path, record)
    return results


def assert_candidate_table(table: pd.DataFrame, seed: int) -> None:
    if len(table) != 378:
        raise RuntimeError(f"seed {seed}: expected 378 candidate rows, got {len(table)}")
    if table["predicted_gap"].isna().any():
        raise RuntimeError(f"seed {seed}: candidate predictions contain missing values")
    if int(table["is_top5"].sum()) != 5:
        raise RuntimeError(f"seed {seed}: expected exactly five top-5 candidates")
    ranked = table["candidate_rank"].notna()
    if not table.loc[ranked, "xlogp_eligible"].all():
        raise RuntimeError(f"seed {seed}: an ineligible candidate received a rank")


def predict_candidates(
    checkpoint_paths: list[Path], args: argparse.Namespace, device: torch.device
) -> tuple[pd.DataFrame, int]:
    """Predict all 378 candidates using one shared deterministic graph set."""
    set_seed(42)
    candidates = load_prediction_candidates(args.candidate_csv, args.gold_xlsx)
    candidates = attach_pubchem_xlogp(candidates, args.properties_csv)
    if len(candidates) != 378:
        raise RuntimeError(f"Expected 378 candidates, got {len(candidates)}")
    if int(candidates["xlogp_eligible"].sum()) != 185:
        raise RuntimeError("Expected exactly 185 XLogP <= 5 candidates for the locked inputs")
    candidates["candidate_name"] = candidates["SMILES"].map(candidate_name_for_smiles)
    graphs, conformer_status, prediction_status = prepare_candidate_graphs(
        candidates, smiles_to_graph, FEATURE_COLUMNS
    )
    failures = sum(status != "SUCCESS" for status in prediction_status)
    if failures:
        raise RuntimeError(f"Cannot deliver complete candidate predictions: {failures} conformer failures")

    args.prediction_dir.mkdir(parents=True, exist_ok=True)
    per_seed = []
    for checkpoint_path, seed in zip(checkpoint_paths, TRAINING_SEEDS):
        output_path = args.prediction_dir / f"qac_candidates_seed_{seed}.csv"
        if output_path.exists():
            raise FileExistsError(f"Refusing to overwrite candidate prediction: {output_path}")
        model, _ = load_finetuned_model(checkpoint_path, device)
        table = candidates.copy()
        table["training_seed"] = seed
        table["predicted_gap"] = predict_prepared_graphs(model, graphs, device)
        table["conformer_status"] = conformer_status
        table["prediction_status"] = prediction_status
        table = add_deterministic_ranks(table)
        assert_candidate_table(table, seed)
        table.to_csv(output_path, index=False)
        per_seed.append(table)
        del model

    summary = aggregate_candidate_predictions(per_seed)
    if len(summary) != 378 or not summary["prediction_count"].eq(5).all():
        raise RuntimeError("Candidate aggregation is incomplete")
    targets = summary[summary["candidate_name"].isin(TARGET_SMILES)]
    if len(targets) != 3 or targets["candidate_name"].nunique() != 3:
        raise RuntimeError("N6111/N8111/N9111 must each match exactly one candidate")

    summary.to_csv(args.prediction_dir / "qac_candidate_prediction_summary.csv", index=False)
    summary.to_csv(args.prediction_dir / "qac_top5_selection_frequency.csv", index=False)
    order = {name: position for position, name in enumerate(TARGET_SMILES)}
    targets = targets.assign(_target_order=targets["candidate_name"].map(order))
    targets.sort_values("_target_order").drop(columns="_target_order").to_csv(
        args.prediction_dir / "qac_target_rank_stability.csv", index=False
    )
    return summary, failures


def write_report(
    path: Path,
    results: list[dict],
    summary: dict,
    candidates: pd.DataFrame,
    hashes: dict[str, str],
) -> None:
    lines = [
        "# QAC 微调：预训练编码器与新预测头五种子报告",
        "",
        f"- 协议：`{PROTOCOL}`",
        f"- 训练种子：{TRAINING_SEEDS}",
        "- 训练：100个开发样本、每种子精确1000 optimizer steps、无数据增强、全量微调。",
        "- BN：所有 BatchNorm 的仿射参数可训练，但整个训练期 running statistics 固定且未重校准。",
        "- Test限制：固定24分子 Test 仅在五个训练 checkpoint 全部门禁通过后统一评估。",
        "- 标准差：五种子 sample SD（ddof=1）。",
        "",
        "## 固定24分子 Test 指标",
        "",
        "| 指标 | mean ± SD | min | max | 目标 | 是否达到 |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    goals = {"test_r2": ("R2", 0.8, ">"), "test_mae": ("MAE (eV)", 0.25, "<"), "test_rmse": ("RMSE (eV)", 0.3, "<")}
    for key, (label, threshold, operator) in goals.items():
        item = summary[key]
        passed = item["mean"] > threshold if operator == ">" else item["mean"] < threshold
        lines.append(
            f"| {label} | {item['mean']:.6f} ± {item['sd']:.6f} | {item['min']:.6f} | "
            f"{item['max']:.6f} | {operator} {threshold:g} | {'是' if passed else '否'} |"
        )
    lines.extend(["", "### 各种子结果", "", "| seed | R2 | MAE (eV) | RMSE (eV) |", "| ---: | ---: | ---: | ---: |"])
    for row in results:
        lines.append(f"| {row['seed']} | {row['test_r2']:.6f} | {row['test_mae']:.6f} | {row['test_rmse']:.6f} |")
    targets = candidates[candidates["candidate_name"].isin(TARGET_SMILES)].copy()
    target_order = {name: position for position, name in enumerate(TARGET_SMILES)}
    targets["_target_order"] = targets["candidate_name"].map(target_order)
    lines.extend(
        [
            "",
            "## N6111、N8111、N9111 排名稳定性",
            "",
            "| 候选 | XLogP | Gap mean ± SD (eV) | rank mean ± SD | rank范围 | top-5频率 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in targets.sort_values("_target_order").iterrows():
        lines.append(
            f"| {row['candidate_name']} | {row['xlogp']:.2f} | "
            f"{row['predicted_gap_mean']:.6f} ± {row['predicted_gap_sd']:.6f} | "
            f"{row['rank_mean']:.2f} ± {row['rank_sd']:.2f} | "
            f"{int(row['rank_min'])}-{int(row['rank_max'])} | {row['top5_frequency']:.0%} |"
        )
    lines.extend(
        [
            "",
            "## 候选预测与稳定性",
            "",
            f"- 预测候选：{len(candidates)}；XLogP <= {XLOGP_MAX:g} 排名池：{int(candidates['xlogp_eligible'].sum())}。",
            "- 每个种子均保存378行预测，并仅在有效池内按 predicted_gap 升序、SMILES 破同分排名。",
            "- `qac_candidate_prediction_summary.csv` 保存 Gap 与排名的 mean ± sample SD；其余三个候选 CSV 分别保存完整每种子预测、top-5频率和三个指定候选稳定性。",
            "",
            "## 输入指纹",
            "",
        ]
    )
    lines.extend(f"- `{name}`: `{value}`" for name, value in hashes.items())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=TRAINING_SEEDS)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--pretrained", type=Path, default=PRETRAINED_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--candidate-csv", type=Path, default=CANDIDATE_CSV)
    parser.add_argument("--gold-xlsx", type=Path, default=GOLD_XLSX)
    parser.add_argument("--properties-csv", type=Path, default=PROPERTIES_CSV)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--prediction-dir", type=Path, default=PREDICTION_DIR)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="verify the six immutable inputs and 100/24 identity split, then exit before training",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.seeds != TRAINING_SEEDS:
        raise RuntimeError(f"Fine-tuning requires exactly these ordered seeds: {TRAINING_SEEDS}")
    if args.preflight:
        hashes, _, development_indices, test_indices, _ = load_and_validate_inputs(args)
        print(
            "Fine-tuning preflight passed: "
            f"six input hashes verified; development={len(development_indices)}; "
            f"locked Test={len(test_indices)}; hashes={hashes}"
        )
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ensure_test_has_not_been_evaluated(args.output_dir)
    ensure_final_outputs_are_absent(args.output_dir, args.prediction_dir)
    hashes, dataset, development_indices, test_indices, manifest = load_and_validate_inputs(args)
    print(f"Device input verified; development={len(development_indices)}; locked Test={len(test_indices)}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pretrained = load_pretrained_checkpoint(args.pretrained, device)

    checkpoint_paths: list[Path] = []
    history_paths: list[Path] = []
    for position, seed in enumerate(TRAINING_SEEDS, start=1):
        checkpoint_path = checkpoint_path_for(args.checkpoint_dir, seed)
        history_path = history_path_for(args.output_dir, seed)
        if checkpoint_path.exists() or history_path.exists():
            if not args.skip_existing:
                raise FileExistsError(
                    "Fine-tuning output exists. Use --skip-existing only to reuse a checkpoint "
                    "that passes the complete training-only gate."
                )
            if not checkpoint_path.exists() or not history_path.exists():
                raise RuntimeError(
                    f"seed {seed}: checkpoint and training history must either both exist or both be absent"
                )
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            errors = checkpoint_validation_errors(
                checkpoint, seed, development_indices, test_indices, hashes, pretrained
            ) + history_validation_errors(history_path)
            if errors:
                raise RuntimeError(f"seed {seed}: existing fine-tuning output is invalid: {'; '.join(errors)}")
            print(f"[{position}/5] Reusing verified training-only seed={seed}")
            checkpoint_paths.append(checkpoint_path)
            history_paths.append(history_path)
            continue
        print(f"[{position}/5] Training seed={seed}; locked Test remains unavailable")
        checkpoint_paths.append(
            train_one_seed(
                seed,
                hashes,
                dataset,
                development_indices,
                test_indices,
                pretrained,
                device,
                args.output_dir,
                args.checkpoint_dir,
            )
        )
        history_paths.append(history_path)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    validate_test_gate(
        checkpoint_paths,
        history_paths,
        TRAINING_SEEDS,
        development_indices,
        test_indices,
        hashes,
        pretrained,
    )
    gate_record = {
        "status": "OPEN_AFTER_FIVE_STRICT_TRAINING_ONLY_CHECKPOINTS_VALIDATED",
        "protocol": PROTOCOL,
        "seeds": TRAINING_SEEDS,
        "input_hashes": hashes,
        "development_indices": development_indices.tolist(),
        "test_indices": test_indices.tolist(),
        "checkpoint_sha256": {
            str(seed): file_sha256(path) for seed, path in zip(TRAINING_SEEDS, checkpoint_paths)
        },
        "history_sha256": {
            str(seed): file_sha256(path) for seed, path in zip(TRAINING_SEEDS, history_paths)
        },
    }
    write_json(args.output_dir / "test_gate_record.json", gate_record)
    print("All five checkpoints passed the Test gate. Beginning the one allowed Test evaluation.")
    results = evaluate_locked_test_once(
        checkpoint_paths, TRAINING_SEEDS, dataset, test_indices, manifest, device, args.output_dir, gate_record
    )
    test_summary = metric_summary(results)
    candidates, failures = predict_candidates(checkpoint_paths, args, device)
    output = {
        "protocol": PROTOCOL,
        "input_hashes": hashes,
        "test_gate": gate_record,
        "test_metrics": test_summary,
        "candidate_count": len(candidates),
        "xlogp_eligible_count": int(candidates["xlogp_eligible"].sum()),
        "candidate_conformer_failures": failures,
        "test_interpretation": "locked_protocol_evaluation",
    }
    write_json(args.output_dir / "finetune_summary.json", output)
    write_report(args.output_dir / "finetune_report.md", results, test_summary, candidates, hashes)
    print(f"Report: {args.output_dir / 'finetune_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
