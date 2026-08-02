"""Shared RDKit SMILES identity and stereochemistry handling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd
from rdkit import Chem

from qac_gap.molecule.runtime import require_pinned_rdkit


ALLOWED_CHNO_ATOMIC_NUMBERS = frozenset({1, 6, 7, 8})
NON_CHIRAL_STEREO_TYPES = frozenset({
    Chem.StereoType.Bond_Double,
    Chem.StereoType.Unspecified,
})


class SmilesIdentityError(ValueError):
    """A structured SMILES validation error with an auditable reason."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class MoleculeIdentity:
    """Canonical identity and chemistry fields derived from one molecule."""

    molecule: Chem.Mol
    canonical_smiles: str
    formal_charge: int
    atomic_numbers: tuple[int, ...]
    chiral_stereo_types: tuple[str, ...]
    has_double_bond_stereo: bool


def _stereo_summary(molecule: Chem.Mol) -> tuple[tuple[str, ...], bool]:
    Chem.AssignStereochemistry(molecule, cleanIt=False, force=True)
    stereo_info = Chem.FindPotentialStereo(
        molecule,
        cleanIt=False,
        flagPossible=True,
    )
    chiral_types = {
        info.type.name
        for info in stereo_info
        if info.type not in NON_CHIRAL_STEREO_TYPES
    }
    # Some symmetric bridged systems retain explicit @/@@ atom tags even
    # though RDKit does not classify the tagged atom as a potential chiral
    # center. The project policy excludes stereochemical atom annotations
    # themselves, so these tags must not bypass the chirality filter.
    if any(
        atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
        for atom in molecule.GetAtoms()
    ):
        chiral_types.add("Atom_ChiralTag")
    has_double_bond_stereo = any(
        info.type == Chem.StereoType.Bond_Double for info in stereo_info
    )
    return tuple(sorted(chiral_types)), has_double_bond_stereo


def normalize_molecule_identity(
    molecule: Chem.Mol,
    *,
    allowed_atomic_numbers: Iterable[int] = ALLOWED_CHNO_ATOMIC_NUMBERS,
    reject_chirality: bool = False,
) -> MoleculeIdentity:
    """Canonicalize a molecule while preserving E/Z but detecting chirality.

    Ordinary double-bond stereochemistry is retained because E/Z isomerism is
    not, by itself, optical chirality. Atom-centered, axial, atropisomeric, and
    cumulene chirality are reported separately and can be rejected by policy.
    """
    require_pinned_rdkit()
    if molecule is None:
        raise SmilesIdentityError("invalid_smiles", "RDKit molecule is missing")

    normalized = Chem.Mol(molecule)
    try:
        Chem.SanitizeMol(normalized)
    except (ValueError, RuntimeError) as error:
        raise SmilesIdentityError(
            "sanitize_failed",
            f"RDKit sanitization failed: {error}",
        ) from error

    allowed = frozenset(int(number) for number in allowed_atomic_numbers)
    observed = frozenset(atom.GetAtomicNum() for atom in normalized.GetAtoms())
    disallowed = sorted(observed - allowed)
    if disallowed:
        symbols = [
            Chem.GetPeriodicTable().GetElementSymbol(number)
            for number in disallowed
        ]
        raise SmilesIdentityError(
            "disallowed_elements",
            f"SMILES contains elements outside the allowed set: {symbols}",
        )

    normalized = Chem.RemoveHs(normalized)
    chiral_types, has_double_bond_stereo = _stereo_summary(normalized)
    if reject_chirality and chiral_types:
        raise SmilesIdentityError(
            "chiral_stereochemistry",
            "Molecule contains atom-centered or axial chirality: "
            f"{list(chiral_types)}",
        )

    source_connectivity = Chem.MolToSmiles(
        normalized,
        canonical=True,
        isomericSmiles=False,
        kekuleSmiles=False,
    )
    canonical_smiles = Chem.MolToSmiles(
        normalized,
        canonical=True,
        isomericSmiles=True,
        kekuleSmiles=False,
    )

    # Some highly symmetric stereochemical SMILES need one extra RDKit
    # canonicalization pass after atom reordering. Iterate to a stable spelling
    # instead of mistaking an equivalent slash/@ representation for a
    # molecular identity change.
    roundtrip = None
    for _ in range(3):
        roundtrip = Chem.MolFromSmiles(canonical_smiles)
        if roundtrip is None:
            raise SmilesIdentityError(
                "roundtrip_failed",
                "Canonical SMILES could not be parsed back into a molecule",
            )
        next_smiles = Chem.MolToSmiles(
            Chem.RemoveHs(roundtrip),
            canonical=True,
            isomericSmiles=True,
            kekuleSmiles=False,
        )
        if next_smiles == canonical_smiles:
            break
        canonical_smiles = next_smiles
    else:
        raise SmilesIdentityError(
            "roundtrip_failed",
            "Canonical SMILES did not stabilize after three RDKit round trips",
        )

    roundtrip_connectivity = Chem.MolToSmiles(
        Chem.RemoveHs(roundtrip),
        canonical=True,
        isomericSmiles=False,
        kekuleSmiles=False,
    )
    if roundtrip_connectivity != source_connectivity:
        raise SmilesIdentityError(
            "roundtrip_identity_changed",
            "Molecular connectivity changed after canonical SMILES round trip",
        )

    return MoleculeIdentity(
        molecule=roundtrip,
        canonical_smiles=canonical_smiles,
        formal_charge=int(Chem.GetFormalCharge(roundtrip)),
        atomic_numbers=tuple(sorted(observed)),
        chiral_stereo_types=chiral_types,
        has_double_bond_stereo=has_double_bond_stereo,
    )


def normalize_smiles_identity(
    smiles: str,
    *,
    allowed_atomic_numbers: Iterable[int] = ALLOWED_CHNO_ATOMIC_NUMBERS,
    reject_chirality: bool = False,
) -> MoleculeIdentity:
    """Parse and canonicalize one SMILES using the shared identity policy."""
    require_pinned_rdkit()
    if not isinstance(smiles, str) or not smiles.strip():
        raise SmilesIdentityError("invalid_smiles", "SMILES is empty")
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise SmilesIdentityError(
            "invalid_smiles",
            f"RDKit could not parse SMILES: {smiles!r}",
        )
    return normalize_molecule_identity(
        molecule,
        allowed_atomic_numbers=allowed_atomic_numbers,
        reject_chirality=reject_chirality,
    )


def canonicalize_smiles_column(
    dataframe: pd.DataFrame,
    smiles_col: str = "SMILES",
    *,
    label: str = "table",
    allowed_atomic_numbers: Iterable[int] = ALLOWED_CHNO_ATOMIC_NUMBERS,
    reject_chirality: bool = False,
) -> pd.DataFrame:
    """Canonicalize a SMILES key column and reject canonical duplicates."""
    if smiles_col not in dataframe.columns:
        raise ValueError(f"{label} is missing SMILES column: {smiles_col}")

    normalized = dataframe.copy()
    canonical_smiles = []
    for row_index, smiles in normalized[smiles_col].items():
        try:
            identity = normalize_smiles_identity(
                smiles,
                allowed_atomic_numbers=allowed_atomic_numbers,
                reject_chirality=reject_chirality,
            )
        except SmilesIdentityError as error:
            raise ValueError(
                f"{label} has invalid SMILES at row {row_index}: "
                f"{error.reason}: {error}"
            ) from error
        canonical_smiles.append(identity.canonical_smiles)

    normalized[smiles_col] = canonical_smiles
    duplicate_mask = normalized[smiles_col].duplicated(keep=False)
    if duplicate_mask.any():
        duplicate_keys = (
            normalized.loc[duplicate_mask, smiles_col].drop_duplicates().tolist()
        )
        raise ValueError(
            f"{label} contains duplicate canonical molecular identities: "
            f"{duplicate_keys[:10]}"
        )
    return normalized


def smiles_identity_policy(*, reject_chirality: bool) -> str:
    """Return a stable policy label for artifact provenance."""
    chirality = "reject_atom_axial_chirality" if reject_chirality else "retain_chirality"
    return (
        "rdkit_canonical_isomeric_smiles;"
        "allowed_elements=H,C,N,O;"
        "retain_EZ_double_bond_stereo;"
        f"{chirality}"
    )
