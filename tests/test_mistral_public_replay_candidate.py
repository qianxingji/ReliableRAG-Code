from __future__ import annotations
import unittest

from scripts import replay_mistral_public_actions as action_replay
from scripts import replay_mistral_public_analysis as analysis_replay
from scripts import replay_mistral_public_tuning as tuning_replay


def development_rows():
    rows = []
    groups = [
        ("hotpotqa", "hotpotqa-q0000", "fit", 0),
        ("hotpotqa", "hotpotqa-q0001", "fit", 1),
        ("hotpotqa", "hotpotqa-q0002", "fit", 2),
        ("hotpotqa", "hotpotqa-q0003", "cal", None),
    ]
    for dataset, group, role, fold in groups:
        for retriever in tuning_replay.RETRIEVERS:
            position = len(rows)
            rows.append({
                "position": position, "dataset": dataset, "retriever": retriever,
                "question_group_id": group, "role": role, "cv_fold": fold,
                "pair_eligible": True, "eligible": True,
                "forced_keep_reason_code": "NONE", "hgb_score": 0.1,
                "gbv_F0": 0.4, "gbv_F1": 0.6, "gbv_margin": 0.2,
                "HGB_GBV_R_features": [0.1, 0.2],
                "HGB_ONLY_R_features": [0.1], "GBV_ONLY_R_features": [0.2],
                "a0_em": 0, "a1_em": int(position % 2 == 0),
                "a0_f1": 0.0, "a1_f1": 0.5,
            })
    return rows


def test_rows():
    rows = []
    for dataset in action_replay.DATASETS:
        for retriever in action_replay.RETRIEVERS:
            position = len(rows)
            rows.append({
                "position": position, "dataset": dataset, "retriever": retriever,
                "question_group_id": dataset + "-q0000", "pair_eligible": True,
                "eligible": True, "forced_keep_reason_code": "NONE",
                "hgb_score": 0.2, "gbv_F0": 0.4, "gbv_F1": 0.6,
                "gbv_margin": 0.2, "HGB_GBV_R_features": [0.2, 0.2],
                "HGB_ONLY_R_features": [0.2], "GBV_ONLY_R_features": [0.2],
                "scores": {name: 0.5 for name in action_replay.SCORED_POLICIES},
                "actions": {name: "KEEP" for name in action_replay.POLICIES},
                "a0_em": 0, "a1_em": 1, "a0_f1": 0.0, "a1_f1": 1.0,
            })
    return rows


class MistralPublicReplayCandidateTests(unittest.TestCase):
    def test_explicit_private_derived_folds_are_complete(self):
        features, outcomes, parts, fold_by_key = tuning_replay.assemble(
            development_rows(), expected_rows=12, expected_fit=9,
            expected_cal=3, expected_groups=4,
        )
        folds = tuning_replay.explicit_folds(
            parts["fit"], fold_by_key,
            expected_validation=3, expected_training=6,
        )
        self.assertEqual([len(fold["validation"]) for fold in folds], [3, 3, 3])
        self.assertEqual(set(features), set(tuning_replay.METHODS))
        self.assertEqual(set(outcomes), parts["fit"] | parts["cal"])

    def test_public_features_reconstruct_prelabel(self):
        prelabels = action_replay.to_prelabel(
            test_rows(), expected_rows=9, expected_questions=3,
        )
        self.assertEqual(prelabels[0]["feature_vectors"]["HGB_GBV_R"], [0.2, 0.2])
        self.assertEqual(len(prelabels[0]["source_bindings"]["gbv_row_sha256"]), 64)

    def test_public_test_rows_reconstruct_analysis_panel_inputs(self):
        actions, outcomes = analysis_replay.split_public_rows(
            test_rows(), expected_rows=9, expected_groups=3,
        )
        self.assertEqual(len(actions), len(outcomes))
        self.assertEqual(actions[0]["sample_id"], "2wikimultihopqa-q0000")

    def test_test_feature_tampering_fails_closed(self):
        rows = test_rows()
        rows[0]["GBV_ONLY_R_features"] = [99.0]
        with self.assertRaises(action_replay.ReplayError):
            action_replay.to_prelabel(rows, expected_rows=9, expected_questions=3)

    def test_only_private_identity_hashes_are_exempt(self):
        value = {"coef": [1.0], "fit_keys_sha256": "private",
                 "nested": {"validation_keys_sha256": "private-2", "loss": 0.5}}
        normalized = tuning_replay.normalize_private_identity_hashes(value)
        self.assertEqual(normalized["fit_keys_sha256"], "<PRIVATE_IDENTITY_BINDING>")
        self.assertEqual(normalized["nested"]["validation_keys_sha256"],
                         "<PRIVATE_IDENTITY_BINDING>")
        self.assertEqual(normalized["coef"], [1.0])
        self.assertEqual(normalized["nested"]["loss"], 0.5)


if __name__ == "__main__":
    unittest.main()
