from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from scripts import build_mistral_public_reproduction_bundle as exporter


def prelabel_rows():
    rows = []
    for index, sample_id in enumerate(("private-b", "private-a")):
        for retriever in exporter.RETRIEVERS:
            position = len(rows)
            rows.append({
                "position": position,
                "dataset": "hotpotqa",
                "retriever": retriever,
                "sample_id": sample_id,
                "role": "fit" if index == 0 else "cal",
                "pair_eligible": True,
                "eligible": True,
                "forced_keep_reason": None,
                "hgb_score": 0.2,
                "gbv_F0": 0.4,
                "gbv_F1": 0.6,
                "gbv_margin": 0.2,
                "feature_vectors": {
                    "HGB_GBV_R": [0.2, 0.2],
                    "HGB_ONLY_R": [0.2],
                    "GBV_ONLY_R": [0.2],
                },
                "source_bindings": {
                    "hgb_signal_row_sha256": "a" * 64,
                    "gbv_row_sha256": "b" * 64,
                },
            })
    return rows


def outcomes(rows):
    return [{
        "dataset": row["dataset"],
        "retriever": row["retriever"],
        "sample_id": row["sample_id"],
        "a0_em": 0,
        "a1_em": 1,
        "a0_f1": 0.0,
        "a1_f1": 1.0,
    } for row in rows]


class MistralPublicBundleExporterTests(unittest.TestCase):
    def test_anonymous_ids_preserve_private_lexicographic_order(self):
        mapping = exporter.anonymized_groups(
            prelabel_rows(), expected_groups=2, expected_per_dataset=2,
            datasets=("hotpotqa",),
        )
        self.assertEqual(mapping[("hotpotqa", "private-a")], "hotpotqa-q0000")
        self.assertEqual(mapping[("hotpotqa", "private-b")], "hotpotqa-q0001")

    def test_development_join_emits_explicit_fold_without_private_id(self):
        rows = prelabel_rows()
        fit_keys = {
            (row["dataset"], row["retriever"], row["sample_id"])
            for row in rows if row["role"] == "fit"
        }
        public, private = exporter.development_public_rows(
            rows, outcomes(rows), {key: 2 for key in fit_keys},
            expected_rows=6, expected_groups=2, expected_per_dataset=2,
            expected_fit=3, expected_cal=3,
            datasets=("hotpotqa",),
        )
        self.assertEqual(public[0]["cv_fold"], 2)
        self.assertIsNone(public[3]["cv_fold"])
        self.assertNotIn("sample_id", public[0])
        self.assertEqual(private, {"private-a", "private-b"})

    def test_formal_join_preserves_actions_and_numeric_outcomes(self):
        rows = prelabel_rows()
        for row in rows:
            row["role"] = "test"
        actions = [{
            "dataset": row["dataset"], "retriever": row["retriever"],
            "sample_id": row["sample_id"], "eligible": True,
            "forced_keep_reason": None,
            "scores": {name: 0.5 for name in (
                "HGB_GBV_R", "HGB_ONLY_R", "GBV_ONLY_R",
                "HGB_GBV_R_FIXED_C1", "HGB_ONLY_R_FIXED_C1",
                "GBV_ONLY_R_FIXED_C1",
            )},
            "actions": {"Keep": "KEEP", **{name: "KEEP" for name in (
                "HGB_GBV_R", "HGB_ONLY_R", "GBV_ONLY_R",
                "HGB_GBV_R_FIXED_C1", "HGB_ONLY_R_FIXED_C1",
                "GBV_ONLY_R_FIXED_C1",
            )}},
        } for row in rows]
        public, _ = exporter.formal_public_rows(
            rows, actions, outcomes(rows),
            expected_rows=6, expected_groups=2, expected_per_dataset=2,
            datasets=("hotpotqa",),
        )
        self.assertEqual(public[0]["scores"]["HGB_GBV_R"], 0.5)
        self.assertEqual(public[0]["a1_em"], 1)

    def test_private_identity_hashes_are_replaced_recursively(self):
        value = {"fit_keys_sha256": "private", "nested": [
            {"validation_keys_sha256": "private-2", "score": 1.0}
        ]}
        actual = exporter.sanitized_identity_hashes(value)
        self.assertEqual(actual["fit_keys_sha256"], "<PRIVATE_IDENTITY_BINDING>")
        self.assertEqual(
            actual["nested"][0]["validation_keys_sha256"],
            "<PRIVATE_IDENTITY_BINDING>",
        )
        self.assertEqual(actual["nested"][0]["score"], 1.0)

    def test_failure_ledger_redacts_paths_and_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            failure = root / "failure.json"
            failure.write_text(json.dumps({
                "status": "FAIL_STAGE", "stage": "x",
                "error_type": "RuntimeError", "diagnostic": "private/path/id",
                "traceback": "secret details",
            }), encoding="utf-8")
            index = root / "index.json"
            index.write_text(json.dumps({
                "status": "PASS_COMPLETE_MISTRAL_FAILURE_INDEX",
                "files": [{
                    "path": str(failure),
                    "size_bytes": failure.stat().st_size,
                    "sha256": exporter.sha256(failure),
                }],
            }), encoding="utf-8")
            ledger = exporter.sanitized_failure_ledger(index)
            text = json.dumps(ledger)
            self.assertNotIn(str(failure), text)
            self.assertNotIn("private/path/id", text)
            self.assertTrue(ledger["failures"][0]["diagnostic_redacted"])

    def test_failure_ledger_accepts_opaque_non_json_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stderr = root / "controller.stderr.log"
            stderr.write_text("private path and runtime traceback\n", encoding="utf-8")
            index = root / "index.json"
            index.write_text(json.dumps({
                "status": "PASS_COMPLETE_MISTRAL_FAILURE_INDEX",
                "files": [{
                    "path": str(stderr),
                    "size_bytes": stderr.stat().st_size,
                    "sha256": exporter.sha256(stderr),
                }],
            }), encoding="utf-8")
            ledger = exporter.sanitized_failure_ledger(index)
            text = json.dumps(ledger)
            self.assertEqual(ledger["failure_count"], 1)
            self.assertEqual(ledger["failures"][0]["source_format"], "log")
            self.assertIsNone(ledger["failures"][0]["status"])
            self.assertNotIn(str(stderr), text)
            self.assertNotIn("private path", text)

    def test_missing_gate_fails_before_any_bundle_output(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.json"
            with self.assertRaises(exporter.ExportError):
                exporter.validate_gates(missing, missing, missing, missing)

    def test_benchmark_like_identifier_scan_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "release.json"
            path.write_text(
                json.dumps({"question_group_id": "0123456789abcdef01234567"}),
                encoding="utf-8",
            )
            with self.assertRaises(exporter.ExportError):
                exporter.assert_text_release_safe([path])

    def test_forced_keep_reason_rejects_paths_or_free_text(self):
        self.assertEqual(exporter.public_reason_code(None), "NONE")
        self.assertEqual(
            exporter.public_reason_code("nli_unscorable:empty_evidence"),
            "nli_unscorable:empty_evidence",
        )
        with self.assertRaises(exporter.ExportError):
            exporter.public_reason_code("private/path with text")


if __name__ == "__main__":
    unittest.main()
