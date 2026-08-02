"""
分子特征计算器

计算分子的全局描述符特征。
"""

from math import isfinite
from typing import List, Optional

from rdkit import Chem
from rdkit.Chem import Descriptors, GraphDescriptors, rdMolDescriptors

from qac_gap.molecule.identity import (
    SmilesIdentityError,
    normalize_smiles_identity,
)
from qac_gap.molecule.runtime import require_pinned_rdkit


# 全局特征列名
# Single source of truth for descriptors used by QM9 and QAC.
FEATURE_COLUMNS = ["mol_weight", "num_rotatable_bonds", "bertz_ct"]
DESCRIPTOR_BACKEND = "RDKit"
DESCRIPTOR_SCHEMA_VERSION = "rdkit_global_descriptors_v2"


def descriptor_provenance() -> dict[str, str]:
    """Return the exact descriptor definitions stored in new artifacts."""
    return {
        "descriptor_schema_version": DESCRIPTOR_SCHEMA_VERSION,
        "mol_weight_definition": (
            "RDKit Descriptors.MolWt on hydrogen-suppressed molecule"
        ),
        "rotatable_bonds_definition": (
            "RDKit CalcNumRotatableBonds Strict on hydrogen-suppressed molecule"
        ),
        "bertz_ct_definition": (
            "RDKit GraphDescriptors.BertzCT on hydrogen-suppressed molecule"
        ),
    }


def compute_global_descriptors(mol: Chem.Mol) -> List[float]:
    """
    计算分子的全局描述符。
    
    Args:
        mol: RDKit分子对象；可含显式氢或仅含隐式氢
        
    Returns:
        list: [mol_weight, num_rotatable_bonds, bertz_ct]
    """
    require_pinned_rdkit()
    if mol is None:
        raise ValueError("Cannot compute descriptors for a missing molecule")

    # All three definitions use the same hydrogen-suppressed representation.
    # MolWt still includes implicit hydrogens, while rotatable bonds and
    # BertzCT cannot accidentally depend on whether explicit H atoms were
    # present in the input molecule.
    mol_no_h = Chem.RemoveHs(Chem.Mol(mol))
    descriptor_values = [
        float(Descriptors.MolWt(mol_no_h)),
        float(
            rdMolDescriptors.CalcNumRotatableBonds(
                mol_no_h,
                rdMolDescriptors.NumRotatableBondsOptions.Strict,
            )
        ),
        float(GraphDescriptors.BertzCT(mol_no_h)),
    ]
    if not all(isfinite(value) for value in descriptor_values):
        raise ValueError("RDKit returned a non-finite molecular descriptor")
    return descriptor_values


def compute_features_from_smiles(smiles: str) -> Optional[dict]:
    """
    从SMILES计算全局特征。
    
    Args:
        smiles: 分子SMILES字符串
        
    Returns:
        dict: 特征字典，失败返回None
    """
    try:
        identity = normalize_smiles_identity(
            smiles,
            reject_chirality=False,
        )
        descriptor_values = compute_global_descriptors(identity.molecule)
        return dict(zip(FEATURE_COLUMNS, descriptor_values))
    except (SmilesIdentityError, ValueError, RuntimeError):
        return None
