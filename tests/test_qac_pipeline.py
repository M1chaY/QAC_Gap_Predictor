import tempfile
import unittest
from pathlib import Path

import pandas as pd

from qac_gap.inference.qac_predict import load_prediction_candidates
from qac_gap.data.qac.cas_query import extract_valid_cas_numbers, is_valid_cas_number
from qac_gap.data.qac.cleaner import clean_qac_dataset
from qac_gap.data.qac.preprocessor import preprocess_qac_dataset
from qac_gap.data.qac.pubchem_query import (
    STATUS_FOUND,
    STATUS_NOT_FOUND,
    STATUS_QUERY_ERROR,
    query_pubchem_cid,
)
from qac_gap.data.qac.step1_cid import step1_validate_cid
from qac_gap.data.qac.step2_properties import step2_add_properties
from qac_gap.data.qm9.preprocessor import compute_molecular_descriptors
from qac_gap.molecule.builder import build_3d_mol_with_status
from qac_gap.molecule.features import compute_features_from_smiles


class _Response:
    def __init__(self, status_code, payload, headers=None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}

    def json(self):
        return self._payload


class _Session:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def get(self, url, timeout):
        self.calls += 1
        return self.responses.pop(0)


def _cid_result(status, cid=None):
    return {
        "cid": cid,
        "pubchem_status": status,
        "pubchem_error": "temporary" if status == STATUS_QUERY_ERROR else "",
        "pubchem_http_status": 503 if status == STATUS_QUERY_ERROR else 200,
        "pubchem_attempts": 1,
        "pubchem_checked_at": "2026-07-17T00:00:00+00:00",
    }


class QacPipelineTests(unittest.TestCase):
    def test_qm9_and_qac_use_the_same_rdkit_global_features(self):
        smiles = "CC(C)C[N+](C)(C)C"
        qm9_features = compute_molecular_descriptors(smiles)
        qac_features = compute_features_from_smiles(smiles)
        self.assertIsNotNone(qm9_features)
        self.assertEqual(qm9_features, qac_features)

    def test_cid_zero_is_not_found(self):
        session = _Session([_Response(200, {"IdentifierList": {"CID": [0]}})])
        result = query_pubchem_cid(
            "C[N+](C)(C)C", session=session, sleep_fn=lambda _: None
        )
        self.assertEqual(result["pubchem_status"], STATUS_NOT_FOUND)
        self.assertIsNone(result["cid"])

    def test_retryable_http_error_is_retried(self):
        session = _Session(
            [
                _Response(429, {}, {"Retry-After": "0"}),
                _Response(200, {"IdentifierList": {"CID": [6380]}}),
            ]
        )
        result = query_pubchem_cid(
            "C[N+](C)(C)C",
            session=session,
            sleep_fn=lambda _: None,
            max_retries=2,
        )
        self.assertEqual(result["pubchem_status"], STATUS_FOUND)
        self.assertEqual(result["cid"], 6380)
        self.assertEqual(session.calls, 2)

    def test_step1_resume_and_cleaner_preserve_query_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "candidates.csv"
            output_path = root / "candidates_with_cid.csv"
            pd.DataFrame(
                {"SMILES": ["C[N+](C)(C)C", "CC[N+](C)(C)C", "CCC[N+](C)(C)C"]}
            ).to_csv(input_path, index=False)

            first = {
                "C[N+](C)(C)C": _cid_result(STATUS_FOUND, 6380),
                "CC[N+](C)(C)C": _cid_result(STATUS_NOT_FOUND),
                "CCC[N+](C)(C)C": _cid_result(STATUS_QUERY_ERROR),
            }
            step1_validate_cid(
                str(input_path),
                str(output_path),
                verbose=False,
                request_delay=0,
                checkpoint_every=1,
                require_complete=False,
                query_fn=lambda smiles: first[smiles],
            )
            with self.assertRaisesRegex(RuntimeError, "unresolved"):
                clean_qac_dataset(str(output_path))

            calls = []

            def retry(smiles):
                calls.append(smiles)
                return _cid_result(STATUS_FOUND, 999)

            step1_validate_cid(
                str(input_path),
                str(output_path),
                verbose=False,
                request_delay=0,
                checkpoint_every=1,
                query_fn=retry,
            )
            self.assertEqual(calls, ["CCC[N+](C)(C)C"])
            cleaned_path = clean_qac_dataset(str(output_path))
            cleaned = pd.read_csv(cleaned_path)
            self.assertEqual(len(cleaned), 2)
            self.assertEqual(set(cleaned["cid"]), {6380, 999})

    def test_parallel_cid_validation_preserves_input_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "candidates.csv"
            output_path = root / "candidates_with_cid.csv"
            smiles = [
                "C[N+](C)(C)C",
                "CC[N+](C)(C)C",
                "CCC[N+](C)(C)C",
                "CCCC[N+](C)(C)C",
            ]
            pd.DataFrame({"SMILES": smiles}).to_csv(input_path, index=False)
            cid_by_smiles = {
                value: _cid_result(STATUS_FOUND, position + 1)
                for position, value in enumerate(smiles)
            }

            step1_validate_cid(
                str(input_path),
                str(output_path),
                verbose=False,
                request_delay=0,
                checkpoint_every=2,
                max_workers=2,
                query_fn=lambda value: cid_by_smiles[value],
            )

            result = pd.read_csv(output_path)
            self.assertEqual(result["SMILES"].tolist(), smiles)
            self.assertEqual(result["cid"].astype(int).tolist(), [1, 2, 3, 4])

    def test_property_step_queries_existing_cid(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "cleaned.csv"
            output_path = root / "props.csv"
            pd.DataFrame(
                {"SMILES": ["C[N+](C)(C)C"], "cid": [6380]}
            ).to_csv(input_path, index=False)
            called = []

            def properties(cid):
                called.append(cid)
                return {
                    "iupac_name": "tetramethylazanium",
                    "molecular_weight": 74.14,
                    "molecular_formula": "C4H12N+",
                    "complexity": 19.0,
                    "rotatable_bond_count": 0,
                    "heavy_atom_count": 5,
                    "xlogp": 0.3,
                    "property_status": "COMPLETE",
                }

            step2_add_properties(
                str(input_path),
                str(output_path),
                verbose=False,
                request_delay=0,
                checkpoint_every=1,
                query_fn=properties,
            )
            self.assertEqual(called, [6380])
            self.assertEqual(pd.read_csv(output_path).iloc[0]["property_status"], "COMPLETE")

    def test_property_resume_accepts_string_values_after_numeric_dtype_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "cleaned.csv"
            output_path = root / "props.csv"
            pd.DataFrame(
                {"SMILES": ["C[N+](C)(C)C"], "cid": [6380]}
            ).to_csv(input_path, index=False)

            step2_add_properties(
                str(input_path),
                str(output_path),
                verbose=False,
                request_delay=0,
                checkpoint_every=1,
                require_complete=False,
                query_fn=lambda cid: {"property_status": "QUERY_ERROR"},
            )
            step2_add_properties(
                str(input_path),
                str(output_path),
                verbose=False,
                request_delay=0,
                checkpoint_every=1,
                query_fn=lambda cid: {
                    "molecular_weight": "74.14",
                    "xlogp": 0.3,
                    "property_status": "COMPLETE",
                },
            )
            result = pd.read_csv(output_path)
            self.assertEqual(result.iloc[0]["property_status"], "COMPLETE")
            self.assertAlmostEqual(float(result.iloc[0]["molecular_weight"]), 74.14)

    def test_cas_checksum_filters_ec_numbers(self):
        self.assertTrue(is_valid_cas_number("75-57-0"))
        self.assertFalse(is_valid_cas_number("200-880-8"))
        valid, discarded = extract_valid_cas_numbers(
            ["75-57-0", "200-880-8", "75-57-0"]
        )
        self.assertEqual(valid, ["75-57-0"])
        self.assertEqual(discarded, ["200-880-8"])

    def test_gold_preprocessor_outputs_only_smiles_and_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            validated_path = root / "validated.csv"
            gold_path = root / "gold.xlsx"
            output_path = root / "qac.csv"
            pd.DataFrame(
                {
                    "SMILES": ["C[N+](C)(C)C", "CC[N+](C)(C)C"],
                    "cid": [6380, 33993],
                }
            ).to_csv(validated_path, index=False)
            pd.DataFrame(
                {
                    "SMILES": ["C[N+](C)(C)C", "CC[N+](C)(C)C"],
                    "gap": [10.096, None],
                    "mol_weight": [999, 999],
                }
            ).to_excel(gold_path, index=False)
            result = preprocess_qac_dataset(
                validated_path, gold_path, output_path, skip_existing=False
            )
            self.assertEqual(result.columns.tolist(), ["SMILES", "gap"])
            self.assertEqual(len(result), 1)

    def test_gold_preprocessor_matches_equivalent_canonical_smiles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            validated_path = root / "validated.csv"
            gold_path = root / "gold.xlsx"
            output_path = root / "qac.csv"
            pd.DataFrame(
                {
                    "SMILES": ["C[N+](C)(C)C"],
                    "cid": [6380],
                }
            ).to_csv(validated_path, index=False)
            pd.DataFrame(
                {
                    "SMILES": ["[N+](C)(C)(C)C"],
                    "gap": [10.096],
                }
            ).to_excel(gold_path, index=False)

            result = preprocess_qac_dataset(
                validated_path,
                gold_path,
                output_path,
                skip_existing=False,
            )

            self.assertEqual(result["SMILES"].tolist(), ["C[N+](C)(C)C"])

    def test_qac_gold_does_not_drop_unspecified_potential_chirality(self):
        smiles = "CCC(C)C[N+](C)(C)C"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            validated_path = root / "validated.csv"
            gold_path = root / "gold.xlsx"
            output_path = root / "qac.csv"
            pd.DataFrame({"SMILES": [smiles], "cid": [1]}).to_csv(
                validated_path,
                index=False,
            )
            pd.DataFrame({"SMILES": [smiles], "gap": [8.0]}).to_excel(
                gold_path,
                index=False,
            )

            result = preprocess_qac_dataset(
                validated_path,
                gold_path,
                output_path,
                skip_existing=False,
            )

            self.assertEqual(len(result), 1)

    def test_prediction_candidates_use_validated_set_and_recompute_features(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates_path = root / "validated.csv"
            gold_path = root / "gold.xlsx"
            pd.DataFrame(
                {
                    "SMILES": ["C[N+](C)(C)C", "CC[N+](C)(C)C"],
                    "cid": [6380, 33993],
                    "mol_weight": [999, 999],
                    "num_rotatable_bonds": [999, 999],
                    "bertz_ct": [999, 999],
                }
            ).to_csv(candidates_path, index=False)
            pd.DataFrame(
                {
                    "SMILES": ["C[N+](C)(C)C"],
                    "gap": [10.096],
                    "bertz_ct": [1],
                }
            ).to_excel(gold_path, index=False)
            result = load_prediction_candidates(candidates_path, gold_path)
            self.assertEqual(len(result), 2)
            self.assertLess(result["mol_weight"].max(), 100)
            self.assertEqual(result["gap"].notna().sum(), 1)

    def test_branched_qac_uses_deterministic_embedding_fallback(self):
        smiles = "CC(C)(C)C[N+](CC(C)(C)C)(CC(C)(C)C)CC(C)(C)C"
        mol, status = build_3d_mol_with_status(smiles)
        self.assertIsNotNone(mol)
        self.assertTrue(status.startswith("ETKDG_"))
        self.assertIn("CONVERGED", status)


if __name__ == "__main__":
    unittest.main()
