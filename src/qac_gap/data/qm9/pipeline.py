"""QM9 data preparation pipelines."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from qac_gap.data.qm9.curation import curate_qm9_dataset
from qac_gap.data.qm9.loader import check_qm9_data, load_qm9_dataset
from qac_gap.dataset.pipeline import convert_smiles_to_graphs_with_report
from qac_gap.io.integrity import save_checksum
from qac_gap.io.saver import save_graph_dataset
from qac_gap.molecule.builder import conformer_provenance
from qac_gap.molecule.features import descriptor_provenance
from qac_gap.molecule.graph_converter import graph_provenance
from qac_gap.molecule.runtime import rdkit_provenance


def extract_qm9(qm9_dir: Path) -> pd.DataFrame:
    """Create the curated QM9 table while preserving source provenance."""
    software_versions = {
        **rdkit_provenance(),
        **descriptor_provenance(),
        **conformer_provenance(),
        **graph_provenance(),
    }
    check_qm9_data(qm9_dir / "raw", qm9_dir / "processed")
    dataset = load_qm9_dataset(qm9_dir)
    curated, rejected, report = curate_qm9_dataset(dataset)
    report["software_versions"] = software_versions

    final_output = qm9_dir / "qm9_final.csv"
    rejected_output = qm9_dir / "qm9_rejected.csv"
    final_output.parent.mkdir(parents=True, exist_ok=True)
    curated.to_csv(final_output, index=False)
    rejected.to_csv(rejected_output, index=False)
    save_checksum(str(final_output), {"type": "qm9_curated", **report})
    return curated


def prepare_qm9_training_data(
    qm9_dir: Path,
    output_csv: Path,
    output_joblib: Path,
    report_path: Path,
    rejected_path: Path,
) -> dict:
    """Download/load QM9, curate records, and generate the model-ready joblib."""
    software_versions = {
        **rdkit_provenance(),
        **descriptor_provenance(),
        **conformer_provenance(),
        **graph_provenance(),
    }
    dataset = load_qm9_dataset(qm9_dir)
    curated, rejected, report = curate_qm9_dataset(dataset)
    report["software_versions"] = software_versions

    graph_list, graph_metadata, graph_report = convert_smiles_to_graphs_with_report(
        curated,
        smiles_col="SMILES",
        target_col="gap",
    )
    graph_metadata = graph_metadata.reset_index(drop=True)

    if graph_report["failures"]:
        failure_rows = []
        for failure in graph_report["failures"]:
            source_index = failure["index"]
            row = curated.loc[source_index].to_dict()
            row["rejection_reason"] = "graph_generation_failed"
            row["conformer_status"] = failure["status"]
            failure_rows.append(row)
        rejected = pd.concat(
            [rejected, pd.DataFrame(failure_rows)],
            ignore_index=True,
            sort=False,
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    graph_metadata.to_csv(output_csv, index=False)
    rejected.to_csv(rejected_path, index=False)

    report["graph_generation"] = graph_report
    report["final_training_samples"] = int(len(graph_metadata))
    report["outputs"] = {
        "curated_csv": str(output_csv),
        "rejected_csv": str(rejected_path),
        "prepared_joblib": str(output_joblib),
    }

    save_graph_dataset(
        graph_list,
        graph_metadata,
        output_joblib,
        smiles_col="SMILES",
        target_col="gap",
        provenance=software_versions,
    )
    save_checksum(str(output_csv), {"type": "qm9_curated", **report})
    save_checksum(
        str(output_joblib),
        {"type": "qm9_prepared_graphs", **report},
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    return report
