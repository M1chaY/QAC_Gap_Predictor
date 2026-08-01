"""对PubChem验证后的QAC候选全集进行gap预测。

DFT Excel只提供SMILES对应的有限金值；候选范围来自CID清洗结果，模型全局
描述符统一由当前RDKit重新计算，避免把历史Excel描述符带入新模型。
"""

import argparse
import sys
import warnings
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch

from src import GapPredictionGNN, set_seed
from src.dataset.feature_pipeline import compute_global_features
from src.molecule.builder import build_3d_mol_for_prediction_with_status
from src.molecule.features import FEATURE_COLUMNS
from src.molecule.graph_converter import mol_to_graph
from src.molecule.identity import canonicalize_smiles_column


warnings.filterwarnings("ignore", message=".*torch-scatter.*")
DATA_DIR = PROJECT_ROOT / "data"
QAC_DIR = DATA_DIR / "qac"
MODEL_DIR = PROJECT_ROOT / "models"
RANDOM_SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate-csv",
        type=Path,
        default=QAC_DIR / "dataset_qac_c20_with_cid_cleaned.csv",
        help="CID验证并清洗后的QAC候选全集。",
    )
    parser.add_argument(
        "--gold-xlsx",
        type=Path,
        default=QAC_DIR / "qac_gap.xlsx",
        help="只读DFT金值文件；仅SMILES和gap列会被读取。",
    )
    parser.add_argument("--model", type=Path, default=MODEL_DIR / "qac_finetuned.pt")
    parser.add_argument("--output", type=Path, default=MODEL_DIR / "qac_c20_gap.csv")
    return parser.parse_args()


def load_finetuned_model(model_path: Path, device: torch.device):
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model_config = checkpoint["model_config"]
    dataset_info = checkpoint["dataset_info"]
    model = GapPredictionGNN(
        num_node_features=dataset_info["num_node_features"],
        gat_dims=model_config["gat_dims"],
        mlp_dims=model_config["mlp_dims"],
        num_edge_features=dataset_info.get("num_edge_features", 1),
        num_global_features=dataset_info["num_global_features"],
        num_heads=model_config["num_heads"],
        dropout=model_config["dropout"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def load_prediction_candidates(candidate_csv: Path, gold_xlsx: Path) -> pd.DataFrame:
    """读取验证候选，重算描述符，并仅从Excel合并有限DFT gap。"""
    if not candidate_csv.exists():
        raise FileNotFoundError(f"Validated candidate table not found: {candidate_csv}")
    if not gold_xlsx.exists():
        raise FileNotFoundError(f"DFT gold file not found: {gold_xlsx}")

    candidates = pd.read_csv(candidate_csv)
    if "SMILES" not in candidates:
        raise ValueError("Candidate table must contain SMILES.")
    candidates = canonicalize_smiles_column(
        candidates,
        "SMILES",
        label="Validated QAC candidate table",
        reject_chirality=False,
    )
    if "cid" in candidates:
        cid = pd.to_numeric(candidates["cid"], errors="coerce")
        if cid.isna().any() or (cid <= 0).any():
            raise ValueError("Candidate table contains non-positive/unresolved CID values.")

    # 不信任候选表或Excel中可能存在的历史描述符，统一按当前RDKit重算。
    candidates = compute_global_features(
        candidates.copy(), "SMILES", force_recompute=True
    )

    gold_source = pd.read_excel(gold_xlsx, usecols=lambda col: col in {"SMILES", "gap"})
    if set(gold_source.columns) != {"SMILES", "gap"}:
        raise ValueError("DFT gold file must contain SMILES and gap columns.")
    gold_source = canonicalize_smiles_column(
        gold_source,
        "SMILES",
        label="DFT gold table",
        reject_chirality=False,
    )
    gold_source["gap"] = pd.to_numeric(gold_source["gap"], errors="coerce")
    gold = gold_source[np.isfinite(gold_source["gap"])][["SMILES", "gap"]]

    missing_candidates = gold.loc[~gold["SMILES"].isin(candidates["SMILES"]), "SMILES"]
    if not missing_candidates.empty:
        raise ValueError(
            "DFT gold contains SMILES absent from the validated candidate table: "
            f"{missing_candidates.head(10).tolist()}"
        )
    if "gap" in candidates:
        candidates = candidates.drop(columns="gap")
    return candidates.merge(gold, on="SMILES", how="left", validate="one_to_one")


def smiles_to_graph(smiles: str, global_features: list) -> tuple[object, str]:
    mol, conformer_status = build_3d_mol_for_prediction_with_status(smiles)
    if mol is None:
        return None, conformer_status
    return (
        mol_to_graph(mol, gap=0.0, precomputed_features=global_features),
        conformer_status,
    )


def predict_gaps(
    model,
    df: pd.DataFrame,
    device: torch.device,
) -> tuple[list, list, list]:
    """返回预测值、构象状态和预测状态，行数与输入严格一致。"""
    predictions = []
    conformer_statuses = []
    prediction_statuses = []
    for position, (_, row) in enumerate(df.iterrows(), start=1):
        features = [float(row[column]) for column in FEATURE_COLUMNS]
        graph, conformer_status = smiles_to_graph(row["SMILES"], features)
        conformer_statuses.append(conformer_status)
        if graph is None:
            predictions.append(None)
            prediction_statuses.append("CONFORMER_FAILED")
            continue
        graph = graph.to(device)
        with torch.no_grad():
            predictions.append(float(model(graph).item()))
        prediction_statuses.append("SUCCESS")
        if position % 20 == 0:
            print(f"  Processed {position}/{len(df)}")
    return predictions, conformer_statuses, prediction_statuses


def main() -> int:
    args = parse_args()
    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        df = load_prediction_candidates(args.candidate_csv, args.gold_xlsx)
        model, _ = load_finetuned_model(args.model, device)
        predictions, conformer_status, prediction_status = predict_gaps(
            model, df, device
        )
        df["predicted_gap"] = predictions
        df["conformer_status"] = conformer_status
        df["prediction_status"] = prediction_status

        valid = df["predicted_gap"].notna() & df["gap"].notna()
        if valid.any():
            errors = (df.loc[valid, "gap"] - df.loc[valid, "predicted_gap"]).abs()
            print(f"Gold overlap: {int(valid.sum())}; MAE={errors.mean():.4f} eV")
        failures = int((df["prediction_status"] != "SUCCESS").sum())
        print(f"Candidates: {len(df)}; prediction failures: {failures}")

        args.output.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False)
        print(f"Results saved: {args.output}")
        return 0 if failures == 0 else 1
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
