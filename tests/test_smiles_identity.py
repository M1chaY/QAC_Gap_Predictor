import unittest

import pandas as pd

from qac_gap.molecule.identity import (
    SmilesIdentityError,
    canonicalize_smiles_column,
    normalize_smiles_identity,
)


class SmilesIdentityTests(unittest.TestCase):
    def test_double_and_triple_bonds_are_retained(self):
        alkene = normalize_smiles_identity(
            "C/C=C/C",
            reject_chirality=True,
        )
        nitrile = normalize_smiles_identity(
            "C#N",
            reject_chirality=True,
        )

        self.assertIn("=", alkene.canonical_smiles)
        self.assertTrue(alkene.has_double_bond_stereo)
        self.assertIn("#", nitrile.canonical_smiles)

    def test_assigned_and_potential_atom_chirality_are_rejected(self):
        for smiles in ("C[C@H](O)C(=O)O", "CC(O)C(=O)O"):
            with self.subTest(smiles=smiles):
                with self.assertRaisesRegex(
                    SmilesIdentityError,
                    "chirality",
                ):
                    normalize_smiles_identity(
                        smiles,
                        reject_chirality=True,
                    )

    def test_explicit_atom_stereo_tag_is_rejected_even_if_symmetric(self):
        # RDKit reports no potential chiral center for this symmetric bridged
        # graph, but its explicit @/@@ annotations are still out of scope.
        with self.assertRaisesRegex(SmilesIdentityError, "chirality"):
            normalize_smiles_identity(
                "C1C[C@]12C[C@@]1(CC1)O2",
                reject_chirality=True,
            )

    def test_aromatic_kekule_forms_share_one_identity(self):
        aromatic = normalize_smiles_identity("c1ccccc1")
        kekule = normalize_smiles_identity("C1=CC=CC=C1")
        self.assertEqual(aromatic.canonical_smiles, kekule.canonical_smiles)

    def test_only_chno_elements_are_allowed(self):
        with self.assertRaisesRegex(SmilesIdentityError, "allowed set"):
            normalize_smiles_identity("CF")

    def test_dataframe_canonicalization_detects_identity_duplicates(self):
        dataframe = pd.DataFrame(
            {"SMILES": ["c1ccccc1", "C1=CC=CC=C1"]}
        )
        with self.assertRaisesRegex(ValueError, "duplicate canonical"):
            canonicalize_smiles_column(dataframe)


if __name__ == "__main__":
    unittest.main()
