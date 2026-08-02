"""
QAC 分子结构生成脚本

从 SMILES 列表生成 3D 分子结构文件 (.mol)。
"""

from qac_gap.molecule.structure_generator import generate_mol_files
from qac_gap.paths import QAC_DIR


def main():
    """主函数 - 从 SMILES CSV 生成 MOL 文件"""
    # 三维结构只依赖已验证SMILES，不应依赖可选的属性或CAS查询阶段。
    smiles_list_path = QAC_DIR / "dataset_qac_c20_with_cid_cleaned.csv"
    output_path = QAC_DIR / "mol_files"

    print(f"Generating .mol files from {smiles_list_path} to {output_path}...")
    generate_mol_files(str(smiles_list_path), str(output_path))
    print("Generation complete.")

if __name__ == "__main__":
    main()
    # 释放资源
    import gc
    gc.collect()
