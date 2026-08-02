import unittest

import pandas as pd

from qac_gap.inference.qac_halide_screen import (
    ALL_RESULT_COLUMNS,
    SEEDS,
    has_any_cas,
    is_complete,
    next_required_smiles,
)


def cas_row(smiles: str, found: bool = True) -> dict:
    row = {"SMILES": smiles, **{column: "" for column in ALL_RESULT_COLUMNS}}
    row["Chloride_CAS_status"] = "FOUND" if found else "NOT_FOUND"
    row["Bromide_CAS_status"] = "NOT_FOUND"
    if found:
        row["Chloride_CAS"] = "123-45-6"
    return row


class QacHalideScreenTests(unittest.TestCase):
    def test_complete_row_requires_both_chloride_and_bromide_statuses(self):
        row = pd.Series(cas_row("A"))
        self.assertTrue(is_complete(row))
        row["Bromide_CAS_status"] = ""
        self.assertFalse(is_complete(row))

    def test_rank_scan_stops_after_five_cas_hits_per_seed(self):
        smiles = [f"candidate-{index}" for index in range(7)]
        predictions = {
            seed: pd.DataFrame({"SMILES": smiles, "candidate_rank": range(1, 8)})
            for seed in SEEDS
        }
        cas_frame = pd.DataFrame(
            [cas_row(value, found=index < 5) for index, value in enumerate(smiles)]
        ).set_index("SMILES", drop=False)

        pending, resolved = next_required_smiles(predictions, cas_frame)

        self.assertEqual(pending, [])
        self.assertTrue(resolved)
        self.assertTrue(has_any_cas(cas_frame.loc["candidate-0"]))


if __name__ == "__main__":
    unittest.main()
