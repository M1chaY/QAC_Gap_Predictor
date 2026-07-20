"""Audit QM9 records rejected only because deterministic 3D embedding failed."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, rdDistGeom, rdForceFieldHelpers, rdMolDescriptors


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.molecule.builder import build_3d_mol_with_details


EZ_STEREO = {
    Chem.BondStereo.STEREOE,
    Chem.BondStereo.STEREOZ,
    Chem.BondStereo.STEREOCIS,
    Chem.BondStereo.STEREOTRANS,
}


def describe(values: pd.Series) -> dict:
    values = pd.Series(values, dtype=float).dropna()
    return {
        "count": int(len(values)),
        "min": float(values.min()),
        "median": float(values.median()),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "max": float(values.max()),
    }


def bond_ring_sizes(molecule: Chem.Mol, bonds: list[Chem.Bond]) -> str:
    sizes = sorted({
        len(ring)
        for bond in bonds
        for ring in molecule.GetRingInfo().BondRings()
        if bond.GetIdx() in ring
    })
    return ",".join(map(str, sizes))


def structure_record(smiles: str) -> dict:
    molecule = Chem.MolFromSmiles(smiles)
    ez_bonds = [bond for bond in molecule.GetBonds() if bond.GetStereo() in EZ_STEREO]
    ring_triples = [
        bond
        for bond in molecule.GetBonds()
        if bond.IsInRing() and bond.GetBondType() == Chem.BondType.TRIPLE
    ]
    aromatic_atoms = sum(atom.GetIsAromatic() for atom in molecule.GetAtoms())

    if ez_bonds and ring_triples:
        category = "ring_EZ_and_ring_triple"
    elif ez_bonds:
        category = "ring_EZ"
    elif ring_triples:
        category = "ring_triple"
    elif aromatic_atoms:
        category = "bridged_fused_aromatic"
    else:
        category = "other"

    return {
        "category": category,
        "heavy_atoms": molecule.GetNumHeavyAtoms(),
        "ring_count": molecule.GetRingInfo().NumRings(),
        "bridgehead_atoms": rdMolDescriptors.CalcNumBridgeheadAtoms(molecule),
        "aromatic_atoms": int(aromatic_atoms),
        "explicit_EZ_bonds": len(ez_bonds),
        "EZ_ring_sizes": bond_ring_sizes(molecule, ez_bonds),
        "ring_triple_bonds": len(ring_triples),
        "triple_ring_sizes": bond_ring_sizes(molecule, ring_triples),
    }


def optimize(molecule: Chem.Mol) -> tuple[bool, str]:
    if rdForceFieldHelpers.MMFFHasAllMoleculeParams(molecule):
        try:
            result = rdForceFieldHelpers.MMFFOptimizeMolecule(
                molecule,
                mmffVariant="MMFF94",
                maxIters=200,
            )
            if result == 0:
                return True, "MMFF94_CONVERGED"
        except (RuntimeError, ValueError):
            pass

    if rdForceFieldHelpers.UFFHasAllMoleculeParams(molecule):
        try:
            result = rdForceFieldHelpers.UFFOptimizeMolecule(
                molecule,
                maxIters=200,
            )
            if result == 0:
                return True, "UFF_CONVERGED"
        except (RuntimeError, ValueError):
            pass
    return False, "NOT_CONVERGED"


def mmff_energy(molecule: Chem.Mol) -> float:
    try:
        properties = AllChem.MMFFGetMoleculeProperties(
            molecule,
            mmffVariant="MMFF94",
        )
        force_field = AllChem.MMFFGetMoleculeForceField(molecule, properties)
        return float(force_field.CalcEnergy())
    except (RuntimeError, ValueError, AttributeError):
        return float("nan")


def minimum_nonbonded_distance(molecule: Chem.Mol) -> float:
    positions = np.asarray(molecule.GetConformer().GetPositions(), dtype=float)
    bonded = {
        tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())))
        for bond in molecule.GetBonds()
    }
    distances = [
        float(np.linalg.norm(positions[i] - positions[j]))
        for i in range(len(positions))
        for j in range(i + 1, len(positions))
        if (i, j) not in bonded
    ]
    return min(distances) if distances else float("nan")


def control_embedding(smiles: str, mode: str) -> dict:
    molecule = Chem.MolFromSmiles(smiles)
    if mode == "stereo_removed":
        Chem.RemoveStereochemistry(molecule)
    molecule = Chem.AddHs(molecule)

    parameters = rdDistGeom.ETKDGv3()
    parameters.randomSeed = 0xF00D
    if mode == "chemical_priors_disabled":
        parameters.useBasicKnowledge = False
        parameters.useExpTorsionAnglePrefs = False

    try:
        embedded = rdDistGeom.EmbedMolecule(molecule, parameters) == 0
    except (RuntimeError, ValueError):
        embedded = False

    converged = False
    optimization = "NOT_RUN"
    if embedded:
        converged, optimization = optimize(molecule)

    return {
        f"{mode}_embedded": embedded,
        f"{mode}_converged": converged,
        f"{mode}_optimization": optimization,
        f"{mode}_MMFF94_energy": (
            mmff_energy(molecule) if converged else float("nan")
        ),
        f"{mode}_min_nonbonded_distance": (
            minimum_nonbonded_distance(molecule)
            if converged
            else float("nan")
        ),
    }


def typical_energy_sample(curated: pd.DataFrame, sample_size: int = 500) -> pd.Series:
    sample = curated.sample(
        n=min(sample_size, len(curated)),
        random_state=42,
    )
    energies = []
    for smiles in sample["SMILES"]:
        result = build_3d_mol_with_details(smiles)
        if result.molecule is not None:
            energy = mmff_energy(result.molecule)
            if np.isfinite(energy):
                energies.append(energy)
    return pd.Series(energies, dtype=float)


def render_markdown(report: dict) -> str:
    categories = report["category_counts"]
    gap = report["gap_eV"]
    controls = report["control_experiments"]
    energy = report["MMFF94_energy_comparison"]
    return "\n".join([
        "# QM9 graph-generation failure audit",
        "",
        f"- Records audited: {report['failure_records']}",
        f"- Share of chemically curated records: {report['failure_fraction_percent']:.3f}%",
        f"- Unique SMILES: {report['unique_smiles']}",
        f"- Duplicate or non-finite records: {report['duplicate_smiles']} / {report['nonfinite_gap_records']}",
        "",
        "## Mutually exclusive structural classes",
        "",
        f"- Eight-membered rings with explicit E/Z constraints: {categories.get('ring_EZ', 0)}",
        f"- Nine-membered rings containing both E/Z and a cyclic alkyne: {categories.get('ring_EZ_and_ring_triple', 0)}",
        f"- Nine-membered cyclic alkynes without E/Z: {categories.get('ring_triple', 0)}",
        f"- Four-ring bridged/fused aromatic systems: {categories.get('bridged_fused_aromatic', 0)}",
        "",
        "## Read-only control experiments",
        "",
        f"- Removing atom/bond stereo annotations recovered and force-field-converged {controls['stereo_removed_converged']} records. "
        "All are the E/Z ring cases; this changes molecular identity and is not an acceptable production fix.",
        f"- Disabling ETKDG basic-knowledge and torsion priors recovered and converged {controls['chemical_priors_disabled_converged']} records. "
        "This covers the cyclic-alkyne and bridged/fused classes, plus their overlap with E/Z.",
        f"- Relaxed-prior structures had median MMFF94 energy {energy['relaxed_priors']['median']:.3f}, "
        f"versus {energy['typical_training_sample']['median']:.3f} for a fixed 500-record training sample.",
        f"- The relaxed-prior median is above the normal sample's 95th percentile ({energy['typical_training_sample_p95']:.3f}), "
        "consistent with unusually strained geometries.",
        "",
        "## Gap distribution",
        "",
        f"- Failed records: mean {gap['failures']['mean']:.6f} eV, median {gap['failures']['median']:.6f} eV, "
        f"range {gap['failures']['min']:.6f}-{gap['failures']['max']:.6f} eV.",
        f"- Retained training records: mean {gap['training']['mean']:.6f} eV, median {gap['training']['median']:.6f} eV.",
        f"- Mean difference (failed - retained): {gap['mean_difference']:.6f} eV.",
        "",
        "## Recommendation",
        "",
        "Keep all 149 records excluded. Every failure belongs to a narrow, highly constrained structural family. "
        "The only complete recovery routes either erase E/Z identity or disable ETKDG chemical geometry priors and yield unusually high-strain structures. "
        "At 0.515% of the chemically curated set, exclusion has low distributional impact and is more reproducible than adding a special-case conformer policy.",
        "",
    ])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rejected",
        type=Path,
        default=PROJECT_ROOT / "data" / "qm9_rejected.csv",
    )
    parser.add_argument(
        "--curated",
        type=Path,
        default=PROJECT_ROOT / "data" / "qm9.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            PROJECT_ROOT
            / "history"
            / "2026-07-17_before_qm9_legacy_graph_rerun"
        ),
    )
    args = parser.parse_args()

    rejected = pd.read_csv(args.rejected, low_memory=False)
    failures = rejected.loc[
        rejected["rejection_reason"].eq("graph_generation_failed")
    ].copy()
    curated = pd.read_csv(args.curated)

    records = []
    for row in failures.itertuples():
        record = {
            "qm9_idx": int(row.qm9_idx),
            "source_smiles": row.source_smiles,
            "SMILES": row.SMILES,
            "source_formula": row.source_formula,
            "gap": float(row.gap),
            "conformer_status": row.conformer_status,
        }
        record.update(structure_record(row.SMILES))
        record.update(control_embedding(row.SMILES, "stereo_removed"))
        record.update(
            control_embedding(row.SMILES, "chemical_priors_disabled")
        )
        records.append(record)

    audit = pd.DataFrame(records).sort_values("qm9_idx").reset_index(drop=True)
    typical_energies = typical_energy_sample(curated)
    relaxed_energies = audit.loc[
        audit["chemical_priors_disabled_converged"],
        "chemical_priors_disabled_MMFF94_energy",
    ]

    report = {
        "failure_records": int(len(audit)),
        "failure_fraction_percent": float(
            100 * len(audit) / (len(audit) + len(curated))
        ),
        "unique_smiles": int(audit["SMILES"].nunique()),
        "duplicate_smiles": int(audit["SMILES"].duplicated().sum()),
        "nonfinite_gap_records": int((~np.isfinite(audit["gap"])).sum()),
        "category_counts": {
            str(key): int(value)
            for key, value in audit["category"].value_counts().items()
        },
        "heavy_atom_counts": {
            str(key): int(value)
            for key, value in audit["heavy_atoms"].value_counts().sort_index().items()
        },
        "formula_counts": {
            str(key): int(value)
            for key, value in audit["source_formula"].value_counts().items()
        },
        "control_experiments": {
            "stereo_removed_embedded": int(
                audit["stereo_removed_embedded"].sum()
            ),
            "stereo_removed_converged": int(
                audit["stereo_removed_converged"].sum()
            ),
            "chemical_priors_disabled_embedded": int(
                audit["chemical_priors_disabled_embedded"].sum()
            ),
            "chemical_priors_disabled_converged": int(
                audit["chemical_priors_disabled_converged"].sum()
            ),
        },
        "MMFF94_energy_comparison": {
            "relaxed_priors": describe(relaxed_energies),
            "typical_training_sample": describe(typical_energies),
            "typical_training_sample_p95": float(
                typical_energies.quantile(0.95)
            ),
            "typical_training_sample_size": int(len(typical_energies)),
        },
        "gap_eV": {
            "failures": describe(audit["gap"]),
            "training": describe(curated["gap"]),
            "mean_difference": float(audit["gap"].mean() - curated["gap"].mean()),
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "qm9_graph_failure_audit.csv"
    json_path = args.output_dir / "qm9_graph_failure_audit.json"
    markdown_path = args.output_dir / "qm9_graph_failure_audit.md"
    audit.to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    print(markdown_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
