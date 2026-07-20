"""Recalculate stored molecular descriptors with the active RDKit version.

This demo intentionally uses only the Python standard library and RDKit so it
can be run in isolated environments containing different RDKit versions.

Examples:
    python demo_rdkit_descriptor_version.py --input data/qm9.csv
    python demo_rdkit_descriptor_version.py --input data/qac.csv --show 3
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, GraphDescriptors, rdMolDescriptors


FEATURE_COLUMNS = ("mol_weight", "num_rotatable_bonds", "bertz_ct")


def calculate_descriptors(smiles: str) -> dict[str, float] | None:
    """Use the project's historical descriptor calls without modification."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    molecule = Chem.AddHs(molecule)
    molecule_without_hydrogens = Chem.RemoveHs(molecule)
    return {
        "mol_weight": float(Descriptors.MolWt(molecule)),
        "num_rotatable_bonds": float(
            rdMolDescriptors.CalcNumRotatableBonds(molecule)
        ),
        "bertz_ct": float(GraphDescriptors.BertzCT(molecule_without_hydrogens)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--smiles-column", default="SMILES")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-9,
        help="Absolute difference above which a value is reported as changed.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Read at most this many rows; zero means the complete file.",
    )
    parser.add_argument(
        "--show",
        type=int,
        default=5,
        help="Show this many changed-row examples.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.tolerance < 0 or args.limit < 0 or args.show < 0:
        raise ValueError("tolerance, limit, and show must be non-negative.")

    statistics = {
        column: {
            "changed": 0,
            "sum_difference": 0.0,
            "max_absolute_difference": 0.0,
        }
        for column in FEATURE_COLUMNS
    }
    examples: list[dict] = []
    rows = 0
    failures = 0

    with args.input.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {args.smiles_column, *FEATURE_COLUMNS}
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise ValueError(f"Input is missing required columns: {missing}")

        for row in reader:
            if args.limit and rows >= args.limit:
                break
            rows += 1
            calculated = calculate_descriptors(row[args.smiles_column])
            if calculated is None:
                failures += 1
                continue

            row_changes = {}
            for column in FEATURE_COLUMNS:
                stored = float(row[column])
                difference = calculated[column] - stored
                if not math.isfinite(stored):
                    raise ValueError(f"Non-finite stored value in row {rows}: {column}")
                entry = statistics[column]
                entry["sum_difference"] += difference
                entry["max_absolute_difference"] = max(
                    entry["max_absolute_difference"],
                    abs(difference),
                )
                if abs(difference) > args.tolerance:
                    entry["changed"] += 1
                    row_changes[column] = {
                        "stored": stored,
                        "recalculated": calculated[column],
                        "difference": difference,
                    }
            if row_changes and len(examples) < args.show:
                examples.append({
                    "row": rows,
                    "SMILES": row[args.smiles_column],
                    "changes": row_changes,
                })

    print(f"RDKit version: {rdBase.rdkitVersion}")
    print(f"Input: {args.input.resolve()}")
    print(f"Rows checked: {rows}; parse failures: {failures}")
    valid_rows = rows - failures
    for column in FEATURE_COLUMNS:
        entry = statistics[column]
        mean_difference = (
            entry["sum_difference"] / valid_rows if valid_rows else float("nan")
        )
        print(
            f"{column}: changed={entry['changed']}/{valid_rows}; "
            f"mean(recalculated-stored)={mean_difference:.12g}; "
            f"max_abs={entry['max_absolute_difference']:.12g}"
        )
    if examples:
        print("Changed examples:")
        for example in examples:
            print(example)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
