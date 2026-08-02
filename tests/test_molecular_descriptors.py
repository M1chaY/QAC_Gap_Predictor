import unittest

from rdkit import Chem

from qac_gap.molecule.features import (
    DESCRIPTOR_SCHEMA_VERSION,
    compute_features_from_smiles,
    compute_global_descriptors,
    descriptor_provenance,
)


class MolecularDescriptorTests(unittest.TestCase):
    def test_explicit_hydrogens_do_not_change_descriptors(self):
        implicit = Chem.MolFromSmiles("CCO")
        explicit = Chem.AddHs(implicit)

        implicit_values = compute_global_descriptors(implicit)
        explicit_values = compute_global_descriptors(explicit)

        for implicit_value, explicit_value in zip(
            implicit_values,
            explicit_values,
        ):
            self.assertAlmostEqual(implicit_value, explicit_value, places=12)

    def test_strict_rotatable_bond_counts_are_chemically_conventional(self):
        examples = {
            "CCCC": 1.0,
            "CCOC": 1.0,
            "CCO": 0.0,
            "C[N+](C)(C)C": 0.0,
        }
        for smiles, expected in examples.items():
            with self.subTest(smiles=smiles):
                features = compute_features_from_smiles(smiles)
                self.assertIsNotNone(features)
                self.assertEqual(features["num_rotatable_bonds"], expected)

    def test_equivalent_aromatic_smiles_have_identical_descriptors(self):
        aromatic = compute_features_from_smiles("c1ccccc1")
        kekule = compute_features_from_smiles("C1=CC=CC=C1")
        self.assertEqual(aromatic, kekule)

    def test_descriptor_schema_is_recorded(self):
        provenance = descriptor_provenance()
        self.assertEqual(
            provenance["descriptor_schema_version"],
            DESCRIPTOR_SCHEMA_VERSION,
        )
        self.assertIn("Strict", provenance["rotatable_bonds_definition"])


if __name__ == "__main__":
    unittest.main()
