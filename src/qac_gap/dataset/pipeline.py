"""Shared SMILES-to-graph conversion pipeline for QM9 and QAC."""

from collections import Counter
from numbers import Integral
from typing import Any, Dict, List, Tuple

import pandas as pd
from torch_geometric.data import Data
from tqdm import tqdm

from qac_gap.molecule.builder import build_3d_mol_with_details
from qac_gap.molecule.features import FEATURE_COLUMNS
from qac_gap.molecule.graph_converter import mol_to_graph
from qac_gap.molecule.identity import canonicalize_smiles_column


def _serializable_index(index: Any) -> Any:
    return int(index) if isinstance(index, Integral) else str(index)


def convert_smiles_to_graphs_with_report(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    target_col: str = "gap",
) -> Tuple[List[Data], pd.DataFrame, Dict[str, Any]]:
    """Convert SMILES to graphs and retain an auditable failure report."""
    print("Converting SMILES to graph features...")
    canonical_df = canonicalize_smiles_column(
        df,
        smiles_col,
        label="Graph input table",
        reject_chirality=False,
    )

    graph_list: List[Data] = []
    valid_indices: List[Any] = []
    conformer_statuses: List[str] = []
    status_counts: Counter = Counter()
    failures: List[Dict[str, Any]] = []

    for idx, row in tqdm(
        canonical_df.iterrows(),
        total=len(canonical_df),
        desc="Generating graphs",
    ):
        smiles = row[smiles_col]
        result = build_3d_mol_with_details(smiles)

        if result.molecule is None:
            status_counts[result.status] += 1
            failures.append(
                {
                    "index": _serializable_index(idx),
                    "SMILES": smiles,
                    "status": result.status,
                    "attempts": result.attempts,
                    "attempt_statuses": list(result.attempt_statuses),
                }
            )
            continue

        precomputed_features = [float(row[col]) for col in FEATURE_COLUMNS]
        try:
            graph_data = mol_to_graph(
                result.molecule,
                float(row[target_col]),
                precomputed_features,
            )
        except (ValueError, RuntimeError) as exc:
            failure_status = f"GRAPH_CONVERSION_FAILED|{type(exc).__name__}:{exc}"
            status_counts[failure_status] += 1
            failures.append(
                {
                    "index": _serializable_index(idx),
                    "SMILES": smiles,
                    "status": failure_status,
                    "attempts": result.attempts,
                    "attempt_statuses": list(result.attempt_statuses),
                }
            )
            continue

        if graph_data is None:
            failure_status = "GRAPH_CONVERSION_FAILED|empty_graph"
            status_counts[failure_status] += 1
            failures.append(
                {
                    "index": _serializable_index(idx),
                    "SMILES": smiles,
                    "status": failure_status,
                    "attempts": result.attempts,
                    "attempt_statuses": list(result.attempt_statuses),
                }
            )
            continue

        graph_list.append(graph_data)
        valid_indices.append(idx)
        conformer_statuses.append(result.status)
        status_counts[result.status] += 1

    valid_df = canonical_df.loc[valid_indices].copy()
    valid_df["conformer_status"] = conformer_statuses
    report: Dict[str, Any] = {
        "requested_samples": len(canonical_df),
        "generated_graphs": len(graph_list),
        "failed_graphs": len(failures),
        "status_counts": dict(sorted(status_counts.items())),
        "failures": failures,
    }

    if failures:
        print(f"{len(failures)} molecules failed to convert")
    print(f"Successfully generated {len(graph_list)} graph objects")
    return graph_list, valid_df, report


def convert_smiles_to_graphs(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    target_col: str = "gap",
) -> Tuple[List[Data], pd.DataFrame]:
    """Compatibility wrapper returning only graphs and aligned metadata."""
    graph_list, valid_df, _ = convert_smiles_to_graphs_with_report(
        df,
        smiles_col=smiles_col,
        target_col=target_col,
    )
    return graph_list, valid_df
