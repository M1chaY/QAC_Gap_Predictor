"""
分子结构验证器

验证季铵离子分子结构的有效性。
"""

from rdkit import Chem
from rdkit.Chem import rdmolops

from qac_gap.molecule.identity import (
    SmilesIdentityError,
    normalize_molecule_identity,
    normalize_smiles_identity,
)


def validate_qac_molecule(smiles: str) -> tuple:
    """
    验证季铵离子分子结构的有效性。
    
    检查条件：
    1. 分子可被RDKit解析
    2. 分子总电荷为+1
    3. 存在四价正氮原子
    
    Args:
        smiles: 分子的SMILES字符串
        
    Returns:
        tuple: (is_valid, mol) - 有效性标志和RDKit分子对象
    """
    try:
        identity = normalize_smiles_identity(smiles, reject_chirality=False)
        mol = identity.molecule
        if not mol:
            return False, None

        if rdmolops.GetFormalCharge(mol) != 1:
            return False, None

        for atom in mol.GetAtoms():
            if (atom.GetSymbol() == 'N' and
                    atom.GetFormalCharge() == 1 and
                    atom.GetDegree() == 4):
                return True, mol

        return False, None

    except (SmilesIdentityError, ValueError, RuntimeError):
        return False, None


def get_canonical_smiles(mol: Chem.Mol) -> tuple:
    """
    获取分子的标准化SMILES和碳原子数。
    
    Args:
        mol: RDKit分子对象
        
    Returns:
        tuple: (canonical_smiles, carbon_count)
    """
    identity = normalize_molecule_identity(mol, reject_chirality=False)
    carbon_count = sum(
        1 for atom in identity.molecule.GetAtoms() if atom.GetSymbol() == "C"
    )
    return identity.canonical_smiles, carbon_count
