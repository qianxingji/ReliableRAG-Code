"""Anonymous role digests are derived from data, not fabricated placeholders."""
import copy
from pathlib import Path
import unittest

from scripts import replay_mistral_public_actions as replay


class PublicRoleBindingsTests(unittest.TestCase):
    def test_anonymous_roles_bind_actual_eligible_keys_and_preserve_numeric_parameters(self):
        self.assertTrue(hasattr(replay, 'anonymous_model_role_bindings'))
        rows = [dict(dataset='hotpotqa', retriever='bm25', question_group_id='q0',
                     role='fit', eligible=True, a0_em=0, a1_em=1),
                dict(dataset='hotpotqa', retriever='bm25', question_group_id='q1',
                     role='cal', eligible=True, a0_em=1, a1_em=0),
                dict(dataset='hotpotqa', retriever='bm25', question_group_id='q2',
                     role='fit', eligible=False, a0_em=0, a1_em=0)]
        model = {'fit_keys_sha256': '<PRIVATE_IDENTITY_BINDING>',
                 'cal_keys_sha256': '<PRIVATE_IDENTITY_BINDING>',
                 'fit_rows': 1, 'cal_rows': 1, 'fit_class_counts': [0, 1],
                 'cal_class_counts': [1, 0], 'coef': [0.2], 'intercept': -1.0}
        results = {k: {'final_model': copy.deepcopy(model), 'fixed_reference_model': copy.deepcopy(model)}
                   for k in replay.METHODS}
        original = copy.deepcopy(results)
        bound = replay.anonymous_model_role_bindings(results, rows)
        from src.arbitration.reader_development_tuning import key_hash
        expected = key_hash({('hotpotqa', 'bm25', 'q0')})
        for method in replay.METHODS:
            self.assertEqual(bound[method]['final_model']['fit_keys_sha256'], expected)
            self.assertEqual(bound[method]['final_model']['coef'], [0.2])
            self.assertEqual(bound[method]['final_model']['intercept'], -1.0)
        self.assertEqual(results, original)
        altered = copy.deepcopy(results)
        altered['HGB_ONLY_R']['final_model']['fit_rows'] = 2
        with self.assertRaisesRegex(RuntimeError, 'PUBLIC_ELIGIBLE_ROLE_COUNTS'):
            replay.anonymous_model_role_bindings(altered, rows)
