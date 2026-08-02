import unittest

import torch
from torch_geometric.data import Data

from qac_gap.data.qm9.curation import curate_qm9_dataset, formula_from_atomic_numbers


def make_record(idx, smiles, atomic_numbers, gap=5.0):
    target = torch.zeros((1, 19), dtype=torch.float)
    target[0, 4] = gap
    return Data(
        idx=torch.tensor([idx]),
        name=f"gdb_{idx + 1}",
        smiles=smiles,
        z=torch.tensor(atomic_numbers, dtype=torch.long),
        y=target,
    )


class Qm9CurationTests(unittest.TestCase):
    def test_formula_from_atomic_numbers_uses_hill_order(self):
        self.assertEqual(
            formula_from_atomic_numbers([1, 6, 1, 7, 1, 1]),
            "CH4N",
        )

    def test_formula_change_and_charge_are_rejected(self):
        valid = make_record(0, "[H]C([H])([H])[H]", [6, 1, 1, 1, 1])
        formula_changed = make_record(1, "[H]CC#CC[H]", [6, 6, 6, 6, 1, 1])
        charged = make_record(2, "[H][N+]([H])([H])[H]", [7, 1, 1, 1, 1])

        kept, rejected, report = curate_qm9_dataset(
            [valid, formula_changed, charged],
            exclude_duplicate_groups=False,
        )

        self.assertEqual(kept["qm9_idx"].tolist(), [0])
        self.assertEqual(
            set(rejected["rejection_reason"]),
            {"formula_changed", "charge_changed"},
        )
        self.assertEqual(report["final_curated_samples"], 1)

    def test_complete_duplicate_groups_are_removed(self):
        first = make_record(
            0,
            "[H]C([H])([H])[H]",
            [6, 1, 1, 1, 1],
            gap=5.0,
        )
        second = make_record(
            1,
            "[H]C([H])([H])[H]",
            [6, 1, 1, 1, 1],
            gap=5.1,
        )

        kept, rejected, report = curate_qm9_dataset([first, second])

        self.assertTrue(kept.empty)
        self.assertEqual(len(rejected), 2)
        self.assertEqual(
            set(rejected["rejection_reason"]),
            {"duplicate_canonical_smiles_group"},
        )
        self.assertEqual(report["duplicate_canonical_smiles_groups"], 1)

    def test_all_records_can_be_rejected(self):
        fluoromethane = make_record(
            0,
            "[H]C([H])([H])F",
            [6, 1, 1, 1, 9],
        )

        kept, rejected, report = curate_qm9_dataset([fluoromethane])

        self.assertTrue(kept.empty)
        self.assertEqual(
            rejected["rejection_reason"].tolist(),
            ["contains_disallowed_elements"],
        )
        self.assertEqual(report["final_curated_samples"], 0)

    def test_ez_double_bond_and_triple_bond_are_retained(self):
        trans_2_butene = make_record(
            0,
            "C/C=C/C",
            [6, 6, 6, 6] + [1] * 8,
        )
        hydrogen_cyanide = make_record(
            1,
            "C#N",
            [6, 7, 1],
        )

        kept, rejected, report = curate_qm9_dataset(
            [trans_2_butene, hydrogen_cyanide],
            exclude_duplicate_groups=False,
        )

        self.assertEqual(len(kept), 2)
        self.assertTrue(rejected.empty)
        self.assertTrue(any("/" in smiles or "\\" in smiles for smiles in kept["SMILES"]))
        self.assertTrue(any("#" in smiles for smiles in kept["SMILES"]))
        self.assertTrue(
            report["policy"]["retain_EZ_double_bond_stereochemistry"]
        )

    def test_atom_chirality_is_rejected(self):
        chiral_lactic_acid = make_record(
            0,
            "C[C@H](O)C(=O)O",
            [6, 6, 6] + [8, 8, 8] + [1] * 6,
        )

        kept, rejected, _ = curate_qm9_dataset([chiral_lactic_acid])

        self.assertTrue(kept.empty)
        self.assertEqual(
            rejected["rejection_reason"].tolist(),
            ["chiral_stereochemistry"],
        )


if __name__ == "__main__":
    unittest.main()
