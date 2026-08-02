"""Convert optimized RDKit molecules into the original PyG graph schema."""

from typing import List, Optional, Tuple

import torch
from rdkit import Chem
from torch_geometric.data import Data

from qac_gap.molecule.features import compute_global_descriptors


NODE_FEATURE_NAMES = (
    "atom_C",
    "atom_H",
    "atom_O",
    "atom_N",
    "coordinate_x",
    "coordinate_y",
    "coordinate_z",
    "formal_charge",
    "hybridization_rdkit_code",
)
EDGE_FEATURE_NAMES = ("bond_order",)
GRAPH_SCHEMA_VERSION = "legacy_xyz_bond_order_v1"


def graph_provenance() -> dict:
    """Return a serializable description of the original graph contract."""
    return {
        "graph_schema_version": GRAPH_SCHEMA_VERSION,
        "node_feature_schema": ",".join(NODE_FEATURE_NAMES),
        "edge_feature_schema": ",".join(EDGE_FEATURE_NAMES),
        "coordinate_storage": "absolute_xyz_in_node_features",
        "geometric_invariance": "legacy_non_invariant_xyz_representation",
    }


def _extract_atom_features(
    atom: Chem.Atom,
    conformer: Chem.Conformer,
) -> List[float]:
    atom_num = atom.GetAtomicNum()
    if atom_num not in {1, 6, 7, 8}:
        raise ValueError(
            f"Unsupported element {atom.GetSymbol()} in CHNO graph feature schema"
        )

    atom_type = [
        float(atom_num == 6),
        float(atom_num == 1),
        float(atom_num == 8),
        float(atom_num == 7),
    ]
    position = conformer.GetAtomPosition(atom.GetIdx())
    coordinates = [float(position.x), float(position.y), float(position.z)]
    return atom_type + coordinates + [
        float(atom.GetFormalCharge()),
        float(atom.GetHybridization().real),
    ]


def _extract_bond_features(
    mol: Chem.Mol,
) -> Tuple[List[List[int]], List[List[float]]]:
    edge_indices: List[List[int]] = []
    edge_attrs: List[List[float]] = []

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        features = [float(bond.GetBondTypeAsDouble())]
        edge_indices.extend(([i, j], [j, i]))
        edge_attrs.extend((features, features))

    return edge_indices, edge_attrs


def mol_to_graph(
    mol: Chem.Mol,
    gap: float,
    precomputed_features: Optional[List[float]] = None,
) -> Optional[Data]:
    """Convert a molecule using the model-compatible original feature layout."""
    if mol is None:
        return None
    if mol.GetNumConformers() != 1:
        raise ValueError(
            f"Expected exactly one conformer, got {mol.GetNumConformers()}"
        )

    descriptors = (
        precomputed_features
        if precomputed_features is not None
        else compute_global_descriptors(mol)
    )
    conformer = mol.GetConformer()
    atom_features = [
        _extract_atom_features(atom, conformer) for atom in mol.GetAtoms()
    ]
    x = torch.tensor(atom_features, dtype=torch.float)

    edge_indices, edge_attrs = _extract_bond_features(mol)
    if edge_indices:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, len(EDGE_FEATURE_NAMES)), dtype=torch.float)

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        u=torch.tensor([descriptors], dtype=torch.float),
        y=torch.tensor([gap], dtype=torch.float),
    )
