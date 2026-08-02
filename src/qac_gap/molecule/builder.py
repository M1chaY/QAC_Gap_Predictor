"""Deterministic hydrogen-complete 3D conformer generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers

from qac_gap.molecule.identity import (
    SmilesIdentityError,
    normalize_smiles_identity,
)
from qac_gap.molecule.runtime import require_pinned_rdkit


PRIMARY_SEED = 0xF00D
FALLBACK_SEEDS = (1, 4, 6, 8)
MAX_OPTIMIZATION_ITERATIONS = 200
PREDICTION_MAX_OPTIMIZATION_ITERATIONS = 2000
CONFORMER_SCHEMA_VERSION = "etkdgv3_mmff94_uff_uncentered_v2"


@dataclass(frozen=True)
class ConformerBuildResult:
    """Auditable result of deterministic conformer construction."""

    molecule: Optional[Chem.Mol]
    status: str
    embed_method: str
    optimization_method: str
    converged: bool
    attempts: int
    attempt_statuses: tuple[str, ...] = ()


def conformer_provenance() -> dict[str, str | int]:
    """Return the exact conformer-generation policy for new artifacts."""
    return {
        "conformer_schema_version": CONFORMER_SCHEMA_VERSION,
        "hydrogen_policy": "explicit_hydrogens_before_embedding",
        "embedding_method": "RDKit ETKDGv3 with fixed deterministic seeds",
        "embedding_seeds": f"{PRIMARY_SEED},{','.join(map(str, FALLBACK_SEEDS))};random_coords=1",
        "optimization_policy": "MMFF94 then UFF fallback; convergence required",
        "optimization_max_iterations": MAX_OPTIMIZATION_ITERATIONS,
        "coordinate_centering": "none_legacy_absolute_xyz",
    }


def _embed(molecule: Chem.Mol, seed: int, use_random_coords: bool = False) -> int:
    parameters = rdDistGeom.ETKDGv3()
    parameters.randomSeed = int(seed)
    parameters.useRandomCoords = bool(use_random_coords)
    parameters.enforceChirality = True
    parameters.useSmallRingTorsions = True
    parameters.useMacrocycleTorsions = True
    parameters.clearConfs = True
    try:
        return rdDistGeom.EmbedMolecule(molecule, parameters)
    except (RuntimeError, ValueError):
        # Recent RDKit releases may raise an invariant/optimizer exception for
        # individual strained structures instead of returning the documented
        # non-zero failure code. Treat it as a failed attempt so the remaining
        # deterministic fallbacks and the dataset failure report still run.
        return -1


def _optimize_geometry(
    molecule: Chem.Mol,
    max_iterations: int = MAX_OPTIMIZATION_ITERATIONS,
) -> tuple[bool, str]:
    """Optimize one conformer and return convergence plus the method used."""
    try:
        if rdForceFieldHelpers.MMFFHasAllMoleculeParams(molecule):
            result = rdForceFieldHelpers.MMFFOptimizeMolecule(
                molecule,
                mmffVariant="MMFF94",
                maxIters=max_iterations,
            )
            if result == 0:
                return True, "MMFF94_CONVERGED"
            mmff_status = (
                "MMFF94_NOT_CONVERGED" if result == 1 else "MMFF94_SETUP_FAILED"
            )
        else:
            mmff_status = "MMFF94_PARAMETERS_UNAVAILABLE"
    except (ValueError, RuntimeError):
        mmff_status = "MMFF94_ERROR"

    try:
        if rdForceFieldHelpers.UFFHasAllMoleculeParams(molecule):
            result = rdForceFieldHelpers.UFFOptimizeMolecule(
                molecule,
                maxIters=max_iterations,
            )
            if result == 0:
                return True, f"{mmff_status}|UFF_CONVERGED"
            return False, f"{mmff_status}|UFF_NOT_CONVERGED"
        return False, f"{mmff_status}|UFF_PARAMETERS_UNAVAILABLE"
    except (ValueError, RuntimeError):
        return False, f"{mmff_status}|UFF_ERROR"


def _coordinates_are_valid(molecule: Chem.Mol) -> bool:
    if molecule.GetNumConformers() != 1:
        return False
    positions = np.asarray(molecule.GetConformer().GetPositions(), dtype=float)
    if positions.shape != (molecule.GetNumAtoms(), 3):
        return False
    if not np.isfinite(positions).all():
        return False
    if len(positions) > 1:
        differences = positions[:, None, :] - positions[None, :, :]
        distances = np.linalg.norm(differences, axis=2)
        distances += np.eye(len(positions))
        if float(distances.min()) < 0.1:
            return False
    return True


def build_3d_mol_with_details(smiles: str) -> ConformerBuildResult:
    """Generate a reproducible optimized 3D conformer."""
    require_pinned_rdkit()
    try:
        identity = normalize_smiles_identity(smiles, reject_chirality=False)
    except SmilesIdentityError as error:
        return ConformerBuildResult(
            molecule=None,
            status=f"INVALID_SMILES|{error.reason}",
            embed_method="NONE",
            optimization_method="NONE",
            converged=False,
            attempts=0,
        )

    hydrogen_complete = Chem.AddHs(identity.molecule)
    attempts = [(PRIMARY_SEED, False, "ETKDG_PRIMARY")]
    attempts.extend(
        (seed, False, f"ETKDG_SEED_{seed}") for seed in FALLBACK_SEEDS
    )
    attempts.append((1, True, "ETKDG_RANDOM_COORDS"))

    final_status = "EMBED_FAILED"
    attempt_statuses = []
    for attempt_number, (seed, use_random_coords, embed_method) in enumerate(
        attempts,
        start=1,
    ):
        molecule = Chem.Mol(hydrogen_complete)
        if _embed(molecule, seed, use_random_coords) != 0:
            final_status = f"{embed_method}|EMBED_FAILED"
            attempt_statuses.append(final_status)
            continue

        converged, optimization_method = _optimize_geometry(molecule)
        if not converged:
            final_status = f"{embed_method}|{optimization_method}"
            attempt_statuses.append(final_status)
            continue
        if not _coordinates_are_valid(molecule):
            final_status = f"{embed_method}|{optimization_method}|INVALID_COORDINATES"
            attempt_statuses.append(final_status)
            continue

        status = f"{embed_method}|{optimization_method}"
        attempt_statuses.append(status)
        return ConformerBuildResult(
            molecule=molecule,
            status=status,
            embed_method=embed_method,
            optimization_method=optimization_method,
            converged=True,
            attempts=attempt_number,
            attempt_statuses=tuple(attempt_statuses),
        )

    return ConformerBuildResult(
        molecule=None,
        status=final_status,
        embed_method="NONE",
        optimization_method="NONE",
        converged=False,
        attempts=len(attempts),
        attempt_statuses=tuple(attempt_statuses),
    )


def build_3d_mol_with_status(smiles: str) -> tuple[Optional[Chem.Mol], str]:
    """Compatibility interface returning the molecule and full status."""
    result = build_3d_mol_with_details(smiles)
    return result.molecule, result.status


def build_3d_mol_for_prediction_with_status(
    smiles: str,
) -> tuple[Optional[Chem.Mol], str]:
    """构建预测用构象；严格流程失败时延长优化，并保留可审计状态。"""
    strict_result = build_3d_mol_with_details(smiles)
    if strict_result.molecule is not None:
        return strict_result.molecule, strict_result.status

    try:
        identity = normalize_smiles_identity(smiles, reject_chirality=False)
    except SmilesIdentityError as error:
        return None, f"INVALID_SMILES|{error.reason}"

    hydrogen_complete = Chem.AddHs(identity.molecule)
    attempts = [(PRIMARY_SEED, False, "ETKDG_PRIMARY")]
    attempts.extend(
        (seed, False, f"ETKDG_SEED_{seed}")
        for seed in (*FALLBACK_SEEDS, 11, 17, 23, 29)
    )
    attempts.append((1, True, "ETKDG_RANDOM_COORDS"))
    valid_nonconverged = None
    valid_nonconverged_status = None
    final_status = strict_result.status

    for seed, use_random_coords, embed_method in attempts:
        molecule = Chem.Mol(hydrogen_complete)
        if _embed(molecule, seed, use_random_coords) != 0:
            final_status = f"{embed_method}|EXTENDED_EMBED_FAILED"
            continue
        converged, optimization_method = _optimize_geometry(
            molecule,
            max_iterations=PREDICTION_MAX_OPTIMIZATION_ITERATIONS,
        )
        if not _coordinates_are_valid(molecule):
            final_status = (
                f"{embed_method}|EXTENDED_{optimization_method}|INVALID_COORDINATES"
            )
            continue
        if converged:
            return (
                molecule,
                f"{embed_method}|EXTENDED_{PREDICTION_MAX_OPTIMIZATION_ITERATIONS}_"
                f"{optimization_method}",
            )
        if valid_nonconverged is None:
            valid_nonconverged = Chem.Mol(molecule)
            valid_nonconverged_status = (
                f"{embed_method}|EXTENDED_{PREDICTION_MAX_OPTIMIZATION_ITERATIONS}_"
                f"{optimization_method}|ACCEPTED_VALID_NONCONVERGED_FOR_PREDICTION"
            )
        final_status = f"{embed_method}|EXTENDED_{optimization_method}"

    if valid_nonconverged is not None:
        return valid_nonconverged, valid_nonconverged_status
    return None, final_status


def build_3d_mol(smiles: str) -> Optional[Chem.Mol]:
    """Compatibility interface returning only a converged 3D molecule."""
    return build_3d_mol_with_details(smiles).molecule
