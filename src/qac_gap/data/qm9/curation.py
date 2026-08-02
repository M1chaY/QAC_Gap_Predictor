"""QM9 curation with explicit chemical-identity checks.

The downstream model still receives the project's historical canonical-SMILES
representation. Records are rejected when that round trip changes the source
formula or total charge. Ambiguous duplicate canonical SMILES are removed as
complete groups so that no target is selected arbitrarily.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Tuple

import pandas as pd
from rdkit import Chem

from qac_gap.data.qm9.preprocessor import compute_molecular_descriptors
from qac_gap.molecule.features import FEATURE_COLUMNS
from qac_gap.molecule.identity import (
    ALLOWED_CHNO_ATOMIC_NUMBERS,
    SmilesIdentityError,
    normalize_smiles_identity,
    smiles_identity_policy,
)


CURATED_COLUMNS = [
    "qm9_idx",
    "qm9_name",
    "source_smiles",
    "source_formula",
    "gap",
    "SMILES",
    "canonical_formula",
    "canonical_charge",
    *FEATURE_COLUMNS,
]


def formula_from_atomic_numbers(atomic_numbers: Iterable[int]) -> str:
    """Return a Hill-system formula from explicit atomic numbers."""
    counts = Counter(int(number) for number in atomic_numbers)
    periodic_table = Chem.GetPeriodicTable()

    if 6 in counts:
        ordered_numbers = [6]
        if 1 in counts:
            ordered_numbers.append(1)
        ordered_numbers.extend(
            sorted(number for number in counts if number not in {1, 6})
        )
    else:
        ordered_numbers = sorted(
            counts,
            key=lambda number: periodic_table.GetElementSymbol(number),
        )

    parts = []
    for number in ordered_numbers:
        symbol = periodic_table.GetElementSymbol(number)
        count = counts[number]
        parts.append(symbol if count == 1 else f"{symbol}{count}")
    return "".join(parts)


def canonicalize_legacy_smiles(source_smiles: str) -> Tuple[Chem.Mol, str]:
    """Compatibility wrapper around the shared canonical identity function."""
    identity = normalize_smiles_identity(
        source_smiles,
        allowed_atomic_numbers=ALLOWED_CHNO_ATOMIC_NUMBERS,
        reject_chirality=False,
    )
    return identity.molecule, identity.canonical_smiles


def curate_qm9_dataset(
    dataset,
    *,
    allowed_atomic_numbers: Iterable[int] = ALLOWED_CHNO_ATOMIC_NUMBERS,
    reject_chirality: bool = True,
    exclude_duplicate_groups: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return curated rows, rejected rows, and an auditable report."""
    accepted_records = []
    rejected_records = []
    stage_counts = {
        "source_samples": len(dataset),
        "after_element_filter": 0,
        "after_smiles_parse": 0,
        "after_chirality_filter": 0,
        "after_formula_check": 0,
        "after_charge_check": 0,
    }
    allowed_atomic_numbers = frozenset(
        int(number) for number in allowed_atomic_numbers
    )

    def reject(base_record: dict, reason: str, **extra) -> None:
        rejected_records.append({
            **base_record,
            **extra,
            "rejection_reason": reason,
        })

    for data in dataset:
        atomic_numbers = [int(number) for number in data.z.tolist()]
        source_idx = int(data.idx.item()) if hasattr(data, "idx") else None
        source_name = str(data.name) if hasattr(data, "name") else f"qm9_{source_idx}"
        source_smiles = str(data.smiles) if hasattr(data, "smiles") else ""
        gap = float(data.y.reshape(-1)[4])
        source_formula = formula_from_atomic_numbers(atomic_numbers)
        base_record = {
            "qm9_idx": source_idx,
            "qm9_name": source_name,
            "source_smiles": source_smiles,
            "source_formula": source_formula,
            "gap": gap,
        }

        disallowed_atomic_numbers = sorted(
            set(atomic_numbers) - allowed_atomic_numbers
        )
        if disallowed_atomic_numbers:
            reject(
                base_record,
                "contains_disallowed_elements",
                disallowed_atomic_numbers=",".join(
                    str(number) for number in disallowed_atomic_numbers
                ),
            )
            continue
        stage_counts["after_element_filter"] += 1

        if not source_smiles:
            reject(base_record, "missing_source_smiles")
            continue

        try:
            identity = normalize_smiles_identity(
                source_smiles,
                allowed_atomic_numbers=allowed_atomic_numbers,
                reject_chirality=reject_chirality,
            )
        except SmilesIdentityError as error:
            if error.reason == "chiral_stereochemistry":
                stage_counts["after_smiles_parse"] += 1
            reject(base_record, error.reason)
            continue
        stage_counts["after_smiles_parse"] += 1

        stage_counts["after_chirality_filter"] += 1

        canonical_molecule = identity.molecule
        canonical_smiles = identity.canonical_smiles
        canonical_with_hydrogens = Chem.AddHs(canonical_molecule)
        canonical_formula = formula_from_atomic_numbers(
            atom.GetAtomicNum() for atom in canonical_with_hydrogens.GetAtoms()
        )
        canonical_charge = identity.formal_charge
        chemistry_fields = {
            "SMILES": canonical_smiles,
            "canonical_formula": canonical_formula,
            "canonical_charge": canonical_charge,
        }

        if canonical_formula != source_formula:
            reject(base_record, "formula_changed", **chemistry_fields)
            continue
        stage_counts["after_formula_check"] += 1

        if canonical_charge != 0:
            reject(base_record, "charge_changed", **chemistry_fields)
            continue
        stage_counts["after_charge_check"] += 1

        descriptors = compute_molecular_descriptors(canonical_smiles)
        if descriptors is None:
            reject(base_record, "descriptor_failed", **chemistry_fields)
            continue

        accepted_records.append({
            **base_record,
            **chemistry_fields,
            **descriptors,
        })

    accepted = pd.DataFrame(accepted_records, columns=CURATED_COLUMNS)
    rejected = pd.DataFrame(rejected_records)

    duplicate_groups = 0
    duplicate_rows = 0
    if exclude_duplicate_groups and not accepted.empty:
        duplicate_mask = accepted.duplicated("SMILES", keep=False)
        duplicate_rows_df = accepted.loc[duplicate_mask].copy()
        if not duplicate_rows_df.empty:
            duplicate_groups = int(duplicate_rows_df["SMILES"].nunique())
            duplicate_rows = int(len(duplicate_rows_df))
            duplicate_rows_df["rejection_reason"] = (
                "duplicate_canonical_smiles_group"
            )
            rejected = pd.concat(
                [rejected, duplicate_rows_df],
                ignore_index=True,
                sort=False,
            )
            accepted = accepted.loc[~duplicate_mask].copy()

    accepted = accepted.sort_values("qm9_idx").reset_index(drop=True)
    if rejected.empty:
        rejected = pd.DataFrame(
            columns=[*CURATED_COLUMNS, "rejection_reason"]
        )
    else:
        rejected = rejected.sort_values(
            ["qm9_idx", "rejection_reason"]
        ).reset_index(drop=True)

    report = {
        "policy": {
            "allowed_atomic_numbers": sorted(allowed_atomic_numbers),
            "smiles_identity_policy": smiles_identity_policy(
                reject_chirality=reject_chirality
            ),
            "reject_atom_and_axial_chirality": reject_chirality,
            "retain_EZ_double_bond_stereochemistry": True,
            "require_formula_preservation": True,
            "require_neutral_canonical_structure": True,
            "exclude_complete_duplicate_groups": exclude_duplicate_groups,
        },
        "stage_counts": stage_counts,
        "duplicate_canonical_smiles_groups": duplicate_groups,
        "duplicate_canonical_smiles_rows": duplicate_rows,
        "final_curated_samples": int(len(accepted)),
        "rejected_samples": int(len(rejected)),
        "rejection_counts": {
            str(reason): int(count)
            for reason, count in rejected["rejection_reason"].value_counts().items()
        } if not rejected.empty else {},
    }
    return accepted, rejected, report
