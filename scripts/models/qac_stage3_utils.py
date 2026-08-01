"""Stage-3-only helpers for fixed-Test identity and candidate ranking.

These functions contain no model-selection or historical Stage-1/2 training
workflow.  They enforce the fixed 24-molecule manifest and deterministic,
XLogP-filtered ranking used by the formal Stage-3 run.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "models" / "params" / "qac_fixed_test_24.csv"
DEFAULT_PROPERTIES_CSV = (
    PROJECT_ROOT / "data" / "qac" / "dataset_qac_c20_with_cid_with_props.csv"
)
TARGET_SMILES = {
    "N6111": "CCCCCC[N+](C)(C)C",
    "N8111": "CCCCCCCC[N+](C)(C)C",
    "N9111": "CCCCCCCCC[N+](C)(C)C",
}
XLOGP_MAX = 5.0


def canonical_smiles(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError(f"Invalid SMILES in Stage-3 table: {smiles}")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


TARGET_CANONICAL_TO_NAME = {
    canonical_smiles(smiles): name for name, smiles in TARGET_SMILES.items()
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_fixed_test_indices(
    dataset,
    manifest_path: Path,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Resolve the immutable Test manifest by molecule identity, never by a new split."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Fixed Stage-3 Test manifest not found: {manifest_path}")
    manifest = pd.read_csv(manifest_path)
    required = {"test_order", "SMILES", "gap"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Fixed Test manifest missing columns: {sorted(missing)}")
    if len(manifest) != 24:
        raise ValueError(f"Fixed Test manifest must contain 24 rows, got {len(manifest)}")
    try:
        test_order = manifest["test_order"].to_numpy(dtype=int)
    except (TypeError, ValueError) as error:
        raise ValueError("Fixed Test manifest has non-integer test_order") from error
    if not np.array_equal(np.sort(test_order), np.arange(1, 25)):
        raise ValueError("Fixed Test manifest test_order must be each integer from 1 through 24")
    manifest = manifest.sort_values("test_order").reset_index(drop=True)
    manifest["canonical_smiles"] = manifest["SMILES"].map(canonical_smiles)
    if manifest["canonical_smiles"].duplicated().any():
        raise ValueError("Fixed Test manifest contains duplicate molecular identities")

    metadata = dataset.metadata.reset_index(drop=True).copy()
    metadata["canonical_smiles"] = metadata["SMILES"].map(canonical_smiles)
    if metadata["canonical_smiles"].duplicated().any():
        raise ValueError("QAC training dataset contains duplicate molecular identities")
    index_by_smiles = {
        smiles: int(index) for index, smiles in metadata["canonical_smiles"].items()
    }
    missing_smiles = sorted(set(manifest["canonical_smiles"]) - set(index_by_smiles))
    if missing_smiles:
        raise ValueError(
            "Fixed Test molecules are absent from the current dataset: "
            f"{missing_smiles[:5]}"
        )
    indices = np.asarray(
        [index_by_smiles[smiles] for smiles in manifest["canonical_smiles"]], dtype=int
    )
    current_gaps = metadata.loc[indices, "gap"].to_numpy(dtype=float)
    recorded_gaps = manifest["gap"].to_numpy(dtype=float)
    if not np.allclose(current_gaps, recorded_gaps, rtol=0.0, atol=1e-8):
        raise ValueError("Fixed Test labels differ from the current dataset")
    return indices, manifest.drop(columns="canonical_smiles")


def metric_summary(results: list[dict]) -> dict:
    summary = {"num_runs": len(results), "seeds": [row["seed"] for row in results]}
    for metric in ("test_r2", "test_mae", "test_rmse"):
        values = np.asarray([row[metric] for row in results], dtype=float)
        summary[metric] = {
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }
    return summary


def attach_pubchem_xlogp(candidates: pd.DataFrame, properties_csv: Path) -> pd.DataFrame:
    if not properties_csv.exists():
        raise FileNotFoundError(f"PubChem property table not found: {properties_csv}")
    properties = pd.read_csv(properties_csv)
    required = {"SMILES", "xlogp", "property_status"}
    missing = required - set(properties.columns)
    if missing:
        raise ValueError(f"PubChem property table missing columns: {sorted(missing)}")
    if len(properties) != len(candidates):
        raise ValueError(
            "PubChem property row count differs from candidate table: "
            f"{len(properties)} != {len(candidates)}"
        )
    if not properties["property_status"].eq("COMPLETE").all():
        raise ValueError("PubChem property table contains incomplete rows")
    properties = properties[["SMILES", "xlogp"]].copy()
    properties["canonical_smiles"] = properties["SMILES"].map(canonical_smiles)
    if properties["canonical_smiles"].duplicated().any():
        raise ValueError("PubChem property table contains duplicate molecular identities")
    properties["xlogp"] = pd.to_numeric(properties["xlogp"], errors="coerce")
    if properties["xlogp"].isna().any():
        raise ValueError("PubChem property table contains missing/non-numeric XLogP")

    output = candidates.copy()
    output["canonical_smiles"] = output["SMILES"].map(canonical_smiles)
    if output["canonical_smiles"].duplicated().any():
        raise ValueError("Candidate table contains duplicate molecular identities")
    xlogp_by_smiles = properties.set_index("canonical_smiles")["xlogp"]
    output["xlogp"] = output["canonical_smiles"].map(xlogp_by_smiles)
    if output["xlogp"].isna().any():
        raise ValueError("Some candidates have no matching PubChem XLogP")
    output["xlogp_eligible"] = output["xlogp"].le(XLOGP_MAX)
    return output.drop(columns="canonical_smiles")


def prepare_candidate_graphs(
    candidates: pd.DataFrame,
    smiles_to_graph,
    feature_columns: list[str],
) -> tuple[list, list[str], list[str]]:
    """Build one deterministic graph per candidate for all five Stage-3 models."""
    graphs = []
    conformer_statuses = []
    prediction_statuses = []
    for _, row in candidates.iterrows():
        features = [float(row[column]) for column in feature_columns]
        graph, conformer_status = smiles_to_graph(row["SMILES"], features)
        graphs.append(graph)
        conformer_statuses.append(conformer_status)
        prediction_statuses.append("SUCCESS" if graph is not None else "CONFORMER_FAILED")
    return graphs, conformer_statuses, prediction_statuses


def predict_prepared_graphs(model, graphs: list, device: torch.device) -> list[float]:
    model.eval()
    predictions = []
    with torch.no_grad():
        for graph in graphs:
            if graph is None:
                predictions.append(np.nan)
            else:
                predictions.append(float(model(graph.to(device)).item()))
    return predictions


def add_deterministic_ranks(candidates: pd.DataFrame) -> pd.DataFrame:
    output = candidates.copy()
    if "xlogp" not in output:
        raise ValueError("Candidate ranking requires PubChem XLogP")
    output["xlogp"] = pd.to_numeric(output["xlogp"], errors="coerce")
    output["xlogp_eligible"] = output["xlogp"].le(XLOGP_MAX)
    output["candidate_rank"] = pd.Series(pd.NA, index=output.index, dtype="Int64")
    valid = output[
        output["predicted_gap"].notna() & output["xlogp_eligible"]
    ].sort_values(["predicted_gap", "SMILES"], kind="mergesort")
    output.loc[valid.index, "candidate_rank"] = np.arange(1, len(valid) + 1)
    output["is_top5"] = output["candidate_rank"].le(5).fillna(False)
    return output


def aggregate_candidate_predictions(per_seed: list[pd.DataFrame]) -> pd.DataFrame:
    long_table = pd.concat(per_seed, ignore_index=True)
    identity_columns = [
        column
        for column in (
            "Index", "Num_c", "SMILES", "cid", "candidate_name", "xlogp", "xlogp_eligible", "gap"
        )
        if column in long_table.columns
    ]
    summary = (
        long_table.groupby(identity_columns, dropna=False, sort=False)
        .agg(
            prediction_count=("predicted_gap", "count"),
            predicted_gap_mean=("predicted_gap", "mean"),
            predicted_gap_sd=("predicted_gap", "std"),
            rank_mean=("candidate_rank", "mean"),
            rank_sd=("candidate_rank", "std"),
            rank_min=("candidate_rank", "min"),
            rank_max=("candidate_rank", "max"),
            top5_count=("is_top5", "sum"),
        )
        .reset_index()
    )
    summary["predicted_gap_sd"] = summary["predicted_gap_sd"].fillna(0.0)
    summary["rank_sd"] = summary["rank_sd"].fillna(0.0)
    summary["top5_frequency"] = summary["top5_count"] / len(per_seed)
    return summary.sort_values(
        ["top5_count", "rank_mean", "predicted_gap_mean"],
        ascending=[False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)


def candidate_name_for_smiles(smiles: str) -> str:
    return TARGET_CANONICAL_TO_NAME.get(canonical_smiles(smiles), "")
