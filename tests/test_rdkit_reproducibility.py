import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd
import torch
from rdkit import rdBase
from torch_geometric.data import Data

from qac_gap.io.saver import save_graph_dataset
from qac_gap.molecule.builder import conformer_provenance
from qac_gap.molecule.features import descriptor_provenance
from qac_gap.molecule.graph_converter import graph_provenance
from qac_gap.molecule.runtime import (
    REQUIRED_RDKIT_VERSION,
    rdkit_provenance,
    require_pinned_rdkit,
)


class RdkitReproducibilityTests(unittest.TestCase):
    def test_active_rdkit_matches_the_project_pin(self):
        self.assertEqual(require_pinned_rdkit(), str(rdBase.rdkitVersion))
        self.assertEqual(
            tuple(int(part) for part in REQUIRED_RDKIT_VERSION.split(".")),
            tuple(int(part) for part in str(rdBase.rdkitVersion).split(".")),
        )

    def test_graph_dataset_records_rdkit_provenance(self):
        graph = Data(
            x=torch.ones((1, 1)),
            edge_index=torch.empty((2, 0), dtype=torch.long),
            edge_attr=torch.empty((0, 1)),
            u=torch.ones((1, 3)),
            y=torch.tensor([1.0]),
        )
        metadata = pd.DataFrame({"SMILES": ["C"], "gap": [1.0]})

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "dataset.joblib"
            save_graph_dataset([graph], metadata, output_path)
            saved = joblib.load(output_path)

        self.assertEqual(
            saved["provenance"],
            {
                **rdkit_provenance(),
                **descriptor_provenance(),
                **conformer_provenance(),
                **graph_provenance(),
            },
        )


if __name__ == "__main__":
    unittest.main()
