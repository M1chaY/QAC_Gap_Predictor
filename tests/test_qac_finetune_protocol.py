import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from qac_gap.training.qac_finetune_protocol import (
    DEFAULT_MANIFEST,
    TARGET_SMILES,
    add_deterministic_ranks,
    aggregate_candidate_predictions,
    candidate_name_for_smiles,
    metric_summary,
    resolve_fixed_test_indices,
)
from qac_gap.dataset.joblib_loader import PreparedGraphDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class QacFinetuneProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = PreparedGraphDataset(PROJECT_ROOT / "data" / "qac_prepared.joblib")

    def test_fixed_manifest_resolves_to_a_disjoint_100_24_partition(self):
        resolved, manifest = resolve_fixed_test_indices(self.dataset, DEFAULT_MANIFEST)
        development = set(range(len(self.dataset))) - set(resolved.tolist())
        self.assertEqual(len(manifest), 24)
        self.assertEqual(len(resolved), 24)
        self.assertEqual(len(development), 100)
        self.assertEqual(manifest["test_order"].tolist(), list(range(1, 25)))

    def test_metric_summary_uses_sample_standard_deviation(self):
        rows = [
            {"seed": seed, "test_r2": value, "test_mae": value, "test_rmse": value}
            for seed, value in enumerate([1.0, 2.0, 3.0, 4.0, 5.0])
        ]
        summary = metric_summary(rows)
        self.assertAlmostEqual(summary["test_mae"]["sd"], np.std([1, 2, 3, 4, 5], ddof=1))

    def test_candidate_aggregation_reports_sample_gap_sd_and_top5_frequency(self):
        tables = []
        for seed in range(5):
            tables.append(
                pd.DataFrame(
                    {
                        "Index": [1, 2],
                        "SMILES": ["C[N+](C)(C)C", "CC[N+](C)(C)C"],
                        "candidate_name": ["", ""],
                        "xlogp": [1.0, 2.0],
                        "xlogp_eligible": [True, True],
                        "predicted_gap": [1.0 + seed, 10.0],
                        "candidate_rank": pd.Series([1, 6], dtype="Int64"),
                        "is_top5": [True, False],
                    }
                )
            )
        summary = aggregate_candidate_predictions(tables)
        first = summary.loc[summary["Index"] == 1].iloc[0]
        self.assertAlmostEqual(first["predicted_gap_sd"], np.std([1, 2, 3, 4, 5], ddof=1))
        self.assertEqual(first["top5_frequency"], 1.0)

    def test_ranking_excludes_xlogp_above_five_and_keeps_the_boundary(self):
        table = pd.DataFrame(
            {
                "SMILES": ["C[N+](C)(C)C", "CC[N+](C)(C)C", "CCC[N+](C)(C)C"],
                "predicted_gap": [1.0, 2.0, 3.0],
                "xlogp": [5.1, 5.0, 1.0],
            }
        )
        ranked = add_deterministic_ranks(table)
        self.assertTrue(pd.isna(ranked.loc[0, "candidate_rank"]))
        self.assertEqual(ranked.loc[1, "candidate_rank"], 1)
        self.assertEqual(ranked.loc[2, "candidate_rank"], 2)

    def test_named_candidates_match_canonical_smiles(self):
        for name, smiles in TARGET_SMILES.items():
            self.assertEqual(candidate_name_for_smiles(smiles), name)


if __name__ == "__main__":
    unittest.main()
