import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from qac_gap.dataset.pipeline import convert_smiles_to_graphs_with_report
from qac_gap.molecule.builder import (
    build_3d_mol_for_prediction_with_status,
    build_3d_mol_with_details,
)
from qac_gap.molecule.features import compute_features_from_smiles
from qac_gap.molecule.graph_converter import (
    EDGE_FEATURE_NAMES,
    NODE_FEATURE_NAMES,
    graph_provenance,
    mol_to_graph,
)


class GraphGeometryTests(unittest.TestCase):
    def test_graph_keeps_original_model_feature_dimensions(self):
        result = build_3d_mol_with_details("CCO")
        self.assertIsNotNone(result.molecule)
        graph = mol_to_graph(result.molecule, 1.0)

        self.assertEqual(graph.x.shape[1], 9)
        self.assertEqual(graph.x.shape[1], len(NODE_FEATURE_NAMES))
        self.assertEqual(graph.edge_attr.shape[1], 1)
        self.assertEqual(graph.edge_attr.shape[1], len(EDGE_FEATURE_NAMES))

    def test_double_and_triple_bond_orders_are_preserved(self):
        result = build_3d_mol_with_details("C=CC#N")
        self.assertIsNotNone(result.molecule)
        graph = mol_to_graph(result.molecule, 1.0)
        bond_orders = graph.edge_attr[:, 0]
        self.assertEqual(int((bond_orders == 2.0).sum()), 2)
        self.assertEqual(int((bond_orders == 3.0).sum()), 2)

    def test_conformer_generation_is_deterministic(self):
        first = build_3d_mol_with_details("CCO")
        second = build_3d_mol_with_details("CCO")
        self.assertEqual(first.status, second.status)
        self.assertEqual(first.attempts, second.attempts)
        self.assertTrue(
            np.allclose(
                first.molecule.GetConformer().GetPositions(),
                second.molecule.GetConformer().GetPositions(),
                atol=1e-8,
            )
        )

    def test_rdkit_embedding_exception_is_reported_not_raised(self):
        with patch(
            "qac_gap.molecule.builder.rdDistGeom.EmbedMolecule",
            side_effect=RuntimeError("RDKit invariant violation"),
        ):
            result = build_3d_mol_with_details("CCO")
        self.assertIsNone(result.molecule)
        self.assertEqual(result.attempts, 6)
        self.assertEqual(len(result.attempt_statuses), 6)
        self.assertTrue(
            all(status.endswith("EMBED_FAILED") for status in result.attempt_statuses)
        )

    def test_shared_pipeline_reports_status_and_aligns_metadata(self):
        features = compute_features_from_smiles("CCO")
        row = {"SMILES": "CCO", "gap": 5.0}
        row.update(features)

        graphs, metadata, report = convert_smiles_to_graphs_with_report(
            pd.DataFrame([row])
        )
        self.assertEqual(len(graphs), 1)
        self.assertEqual(len(metadata), 1)
        self.assertIn("CONVERGED", metadata.iloc[0]["conformer_status"])
        self.assertEqual(report["requested_samples"], 1)
        self.assertEqual(report["generated_graphs"], 1)
        self.assertEqual(report["failed_graphs"], 0)

    def test_graph_provenance_documents_legacy_coordinate_policy(self):
        provenance = graph_provenance()
        self.assertEqual(
            provenance["coordinate_storage"],
            "absolute_xyz_in_node_features",
        )
        self.assertEqual(provenance["edge_feature_schema"], "bond_order")

    def test_prediction_fallback_converges_long_chain_candidate(self):
        smiles = "CCCCCCCCCCCCCCCCC[N+](C)(C)C"
        strict = build_3d_mol_with_details(smiles)
        self.assertIsNone(strict.molecule)

        molecule, status = build_3d_mol_for_prediction_with_status(smiles)
        self.assertIsNotNone(molecule)
        self.assertIn("EXTENDED_2000_MMFF94_CONVERGED", status)


if __name__ == "__main__":
    unittest.main()
