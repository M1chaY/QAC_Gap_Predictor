"""Compare the archived and curated QM9 training artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_ARCHIVE = (
    PROJECT_ROOT / "history" / "2026-07-16_before_qm9_data_refactor"
)


def duplicate_summary(metadata: pd.DataFrame) -> dict:
    counts = metadata["SMILES"].value_counts()
    duplicate_counts = counts[counts > 1]
    return {
        "unique_smiles": int(len(counts)),
        "duplicate_smiles_groups": int(len(duplicate_counts)),
        "rows_in_duplicate_groups": int(duplicate_counts.sum()),
        "duplicate_extra_rows": int((duplicate_counts - 1).sum()),
    }


def gap_summary(metadata: pd.DataFrame) -> dict:
    gap = metadata["gap"].astype(float)
    return {
        "min": float(gap.min()),
        "p05": float(gap.quantile(0.05)),
        "median": float(gap.median()),
        "mean": float(gap.mean()),
        "std": float(gap.std(ddof=1)),
        "p95": float(gap.quantile(0.95)),
        "max": float(gap.max()),
    }


def split_leakage(metadata: pd.DataFrame, seed: int = 42) -> dict:
    sample_count = len(metadata)
    permutation = np.random.RandomState(seed).permutation(sample_count)
    train_size = int(sample_count * 0.7)
    val_size = int(sample_count * 0.15)
    labels = np.empty(sample_count, dtype=object)
    labels[permutation[:train_size]] = "train"
    labels[permutation[train_size:train_size + val_size]] = "validation"
    labels[permutation[train_size + val_size:]] = "test"

    split_frame = pd.DataFrame({
        "SMILES": metadata["SMILES"].astype(str).to_numpy(),
        "split": labels,
    })
    split_sets = {
        split: set(split_frame.loc[split_frame["split"] == split, "SMILES"])
        for split in ("train", "validation", "test")
    }
    grouped_splits = split_frame.groupby("SMILES")["split"].agg(set)
    leaking_smiles = set(grouped_splits[grouped_splits.map(len) > 1].index)
    return {
        "seed": seed,
        "train_samples": train_size,
        "validation_samples": val_size,
        "test_samples": sample_count - train_size - val_size,
        "smiles_spanning_multiple_splits": len(leaking_smiles),
        "rows_with_cross_split_duplicate_smiles": int(
            split_frame["SMILES"].isin(leaking_smiles).sum()
        ),
        "train_validation_smiles_overlap": len(
            split_sets["train"] & split_sets["validation"]
        ),
        "train_test_smiles_overlap": len(
            split_sets["train"] & split_sets["test"]
        ),
        "validation_test_smiles_overlap": len(
            split_sets["validation"] & split_sets["test"]
        ),
    }


def graph_integrity(dataset: dict) -> dict:
    graphs = dataset["graphs"]
    metadata = dataset["metadata"].reset_index(drop=True)
    node_dims = sorted({int(graph.x.shape[1]) for graph in graphs})
    edge_dims = sorted({int(graph.edge_attr.shape[1]) for graph in graphs})
    global_dims = sorted({int(graph.u.shape[1]) for graph in graphs})
    graph_targets = torch.tensor(
        [float(graph.y.reshape(-1)[0]) for graph in graphs],
        dtype=torch.float64,
    )
    metadata_targets = torch.tensor(
        metadata["gap"].astype(float).to_numpy(),
        dtype=torch.float64,
    )
    molecular_charges = [
        int(round(float(graph.x[:, 7].sum().item()))) for graph in graphs
    ]
    nonfinite_graphs = sum(
        not (
            torch.isfinite(graph.x).all()
            and torch.isfinite(graph.edge_attr).all()
            and torch.isfinite(graph.u).all()
            and torch.isfinite(graph.y).all()
        )
        for graph in graphs
    )
    return {
        "declared_num_samples": int(dataset["num_samples"]),
        "graph_count": len(graphs),
        "metadata_rows": len(metadata),
        "lengths_consistent": (
            int(dataset["num_samples"]) == len(graphs) == len(metadata)
        ),
        "node_feature_dimensions": node_dims,
        "edge_feature_dimensions": edge_dims,
        "global_feature_dimensions": global_dims,
        "graph_metadata_targets_match": bool(
            torch.allclose(graph_targets, metadata_targets, atol=1e-6, rtol=0)
        ),
        "nonfinite_graphs": int(nonfinite_graphs),
        "nonzero_molecular_charge_graphs": int(
            sum(charge != 0 for charge in molecular_charges)
        ),
        "molecular_charge_counts": {
            str(charge): int(count)
            for charge, count in sorted(Counter(molecular_charges).items())
        },
    }


def dataset_summary(csv_path: Path, joblib_path: Path) -> tuple[dict, pd.DataFrame]:
    csv_frame = pd.read_csv(csv_path)
    dataset = joblib.load(joblib_path)
    metadata = dataset["metadata"].reset_index(drop=True)
    summary = {
        "csv_rows": len(csv_frame),
        "csv_columns": list(csv_frame.columns),
        "joblib": graph_integrity(dataset),
        "duplicates": duplicate_summary(metadata),
        "gap_eV": gap_summary(metadata),
        "random_split_leakage": split_leakage(metadata),
    }
    return summary, metadata


def fmt(value, decimals=6):
    if isinstance(value, float):
        return f"{value:.{decimals}f}"
    return str(value)


def render_markdown(report: dict) -> str:
    old = report["old"]
    new = report["new"]
    old_graph = old["joblib"]
    new_graph = new["joblib"]
    old_dup = old["duplicates"]
    new_dup = new["duplicates"]
    old_split = old["random_split_leakage"]
    new_split = new["random_split_leakage"]

    lines = [
        "# QM9 training-data comparison",
        "",
        "The comparison uses the actual metadata stored beside the graph list in each joblib file.",
        "",
        "| Metric | Archived dataset | Curated dataset | Change |",
        "|---|---:|---:|---:|",
        f"| Curated CSV rows | {old['csv_rows']} | {new['csv_rows']} | {new['csv_rows'] - old['csv_rows']:+d} |",
        f"| Model-ready graphs | {old_graph['graph_count']} | {new_graph['graph_count']} | {new_graph['graph_count'] - old_graph['graph_count']:+d} |",
        f"| Unique SMILES | {old_dup['unique_smiles']} | {new_dup['unique_smiles']} | {new_dup['unique_smiles'] - old_dup['unique_smiles']:+d} |",
        f"| Duplicate SMILES groups | {old_dup['duplicate_smiles_groups']} | {new_dup['duplicate_smiles_groups']} | {new_dup['duplicate_smiles_groups'] - old_dup['duplicate_smiles_groups']:+d} |",
        f"| Duplicate extra rows | {old_dup['duplicate_extra_rows']} | {new_dup['duplicate_extra_rows']} | {new_dup['duplicate_extra_rows'] - old_dup['duplicate_extra_rows']:+d} |",
        f"| Non-neutral graphs | {old_graph['nonzero_molecular_charge_graphs']} | {new_graph['nonzero_molecular_charge_graphs']} | {new_graph['nonzero_molecular_charge_graphs'] - old_graph['nonzero_molecular_charge_graphs']:+d} |",
        f"| SMILES spanning random splits (seed 42) | {old_split['smiles_spanning_multiple_splits']} | {new_split['smiles_spanning_multiple_splits']} | {new_split['smiles_spanning_multiple_splits'] - old_split['smiles_spanning_multiple_splits']:+d} |",
        "",
        "## Gap distribution in model-ready graphs",
        "",
        "| Statistic (eV) | Archived dataset | Curated dataset | Difference |",
        "|---|---:|---:|---:|",
    ]
    for key in ("min", "p05", "median", "mean", "std", "p95", "max"):
        old_value = old["gap_eV"][key]
        new_value = new["gap_eV"][key]
        lines.append(
            f"| {key} | {fmt(old_value)} | {fmt(new_value)} | {fmt(new_value - old_value)} |"
        )

    curation = report.get("curation_report", {})
    rejection_counts = curation.get("rejection_counts", {})
    lines.extend([
        "",
        "## Chemical-integrity exclusions within the historical scope",
        "",
        f"- Formula changed during source-to-canonical round trip: {rejection_counts.get('formula_changed', 0)}",
        f"- Formula-preserving but non-neutral canonical structure: {rejection_counts.get('charge_changed', 0)}",
        f"- Complete duplicate canonical-SMILES groups: {curation.get('duplicate_canonical_smiles_groups', 0)} groups / {rejection_counts.get('duplicate_canonical_smiles_group', 0)} rows",
        f"- Curated records that still failed the unchanged 3D graph builder: {curation.get('graph_generation', {}).get('failed_graphs', 0)}",
        f"- Total archived graphs with nonzero net formal charge: {old_graph['nonzero_molecular_charge_graphs']} (this includes formula-changing records rejected at the earlier check)",
        "",
        "## Compatibility and integrity checks",
        "",
        f"- New set is an exact SMILES/gap subset of the archived model-ready set: {report['overlap']['new_rows_not_in_old_multiset'] == 0}",
        f"- Archived rows removed from model-ready training data: {report['overlap']['old_rows_not_in_new_multiset']}",
        f"- Node / edge / global feature dimensions: {new_graph['node_feature_dimensions']} / {new_graph['edge_feature_dimensions']} / {new_graph['global_feature_dimensions']}",
        f"- Graph-to-metadata targets match: {new_graph['graph_metadata_targets_match']}",
        f"- Non-finite new graphs: {new_graph['nonfinite_graphs']}",
        f"- New joblib lengths agree: {new_graph['lengths_consistent']}",
        "",
    ])
    return "\n".join(lines)


def multiset_difference(left: pd.DataFrame, right: pd.DataFrame) -> int:
    def keys(frame):
        return Counter(
            zip(
                frame["SMILES"].astype(str),
                frame["gap"].astype(float).round(8),
            )
        )

    left_keys = keys(left)
    right_keys = keys(right)
    return int(sum((left_keys - right_keys).values()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-csv", type=Path, default=DEFAULT_ARCHIVE / "data" / "qm9.csv")
    parser.add_argument("--old-joblib", type=Path, default=DEFAULT_ARCHIVE / "data" / "qm9_prepared.joblib")
    parser.add_argument("--new-csv", type=Path, default=PROJECT_ROOT / "data" / "qm9.csv")
    parser.add_argument("--new-joblib", type=Path, default=PROJECT_ROOT / "data" / "qm9_prepared.joblib")
    parser.add_argument("--curation-report", type=Path, default=PROJECT_ROOT / "data" / "qm9_curation_report.json")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_ARCHIVE / "qm9_training_data_comparison.json")
    parser.add_argument("--output-md", type=Path, default=DEFAULT_ARCHIVE / "qm9_training_data_comparison.md")
    args = parser.parse_args()

    old_summary, old_metadata = dataset_summary(args.old_csv, args.old_joblib)
    new_summary, new_metadata = dataset_summary(args.new_csv, args.new_joblib)
    with open(args.curation_report, encoding="utf-8") as handle:
        curation_report = json.load(handle)

    report = {
        "old": old_summary,
        "new": new_summary,
        "overlap": {
            "old_rows_not_in_new_multiset": multiset_difference(old_metadata, new_metadata),
            "new_rows_not_in_old_multiset": multiset_difference(new_metadata, old_metadata),
        },
        "curation_report": curation_report,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
    args.output_md.write_text(render_markdown(report), encoding="utf-8")
    print(args.output_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
