"""Operational standard-route export gates, using invented receipts only."""
import copy
import importlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


class StandardPublicAdmissionTests(unittest.TestCase):
    def port(self):
        self.assertIsNotNone(importlib.util.find_spec('scripts.mistral_standard_public_admission'))
        return importlib.import_module('scripts.mistral_standard_public_admission')

    def test_terminal_requires_exact_work_and_freeze_binding(self):
        p = self.port()
        work = {'run_id': 'invented', 'freeze_sha256': 'freeze', 'actions': {'analysis:validator': {}}}
        terminal = {'status': 'PASS_PROCESS_EXIT_ONLY', 'exit_code': 0, 'timed_out': False,
                    'run_id': 'invented', 'action_id': 'analysis:validator',
                    'work_sha256': 'work', 'freeze_sha256': 'freeze'}
        p.check_terminal(work, terminal, 'work', 'analysis:validator')
        for key, value in [('exit_code', 2), ('run_id', 'old'), ('work_sha256', 'other'),
                           ('action_id', 'analysis:producer'), ('timed_out', True)]:
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                p.check_terminal(work, dict(terminal, **{key: value}), 'work', 'analysis:validator')

    def test_claims_derived_from_ranges_cannot_be_rescued_by_points(self):
        p = self.port()
        rows = []
        for comparator in ('HGB_ONLY_R', 'GBV_ONLY_R'):
            rows.append({'left': 'HGB_GBV_R', 'right': comparator,
                'endpoints': {'em_difference_pp': {'adjusted_percentile_range_pp': [-.1, .2]},
                              'damage_rate_difference_pp': {'adjusted_percentile_range_pp': [-.2, -.01]}},
                'joint_em_improvement_and_damage_reduction': False})
        category, allowed = p.classify(rows)
        self.assertEqual(category, 'NO_POSITIVE_SECOND_READER_REPLICATION')
        self.assertFalse(allowed)
        altered = copy.deepcopy(rows)
        altered[0]['joint_em_improvement_and_damage_reduction'] = True
        with self.assertRaisesRegex(RuntimeError, 'JOINT_FLAG'):
            p.classify(altered)

    def test_stage_registry_requires_all_eleven_producer_validator_pairs(self):
        p = self.port()
        registry = {'status': 'PASS_CLIENT_STANDARD_MISTRAL_SOURCE_BOUND_STAGE_REGISTRY',
                    'stages': {k: {} for k in p.STAGES}}
        p.check_registry_shape(registry)
        del registry['stages']['gbv']
        with self.assertRaisesRegex(RuntimeError, 'EXACT_ELEVEN_STAGES'):
            p.check_registry_shape(registry)

    def test_missing_scientific_failure_cannot_be_downgraded_to_cache_gap(self):
        p = self.port()
        with tempfile.TemporaryDirectory() as directory:
            index = Path(directory) / 'index.json'
            index.write_text(json.dumps({'status': 'PASS_COMPLETE_MISTRAL_FAILURE_INDEX',
                'files': [], 'missing_snapshot_records': [{'path': str(Path(directory) / 'STAGE_FAILURE.json'),
                    'size_bytes': 10, 'sha256': '0' * 64}]}), encoding='utf-8')
            with self.assertRaisesRegex(RuntimeError, 'ONLY_GENERATED_CACHE_GAP'):
                p.sanitized_failure_ledger(index)

    def test_standard_output_failures_are_included_without_mistral_in_relative_name(self):
        p = self.port()
        self.assertTrue(hasattr(p, 'failure_in_scope'))
        self.assertTrue(p.failure_in_scope('mistral_standard_output_17', False))
        self.assertFalse(p.failure_in_scope('outside_declared_roots', False))

    def test_missing_scientific_python_cache_is_not_inventory_support_gap(self):
        p = self.port()
        with tempfile.TemporaryDirectory() as directory:
            index = Path(directory) / 'index.json'
            index.write_text(json.dumps({'status': 'PASS_COMPLETE_MISTRAL_FAILURE_INDEX',
                'files': [], 'missing_snapshot_records': [{'path': str(Path(directory) / '__pycache__' / 'scientific_model.cpython-310.pyc'),
                    'size_bytes': 10, 'sha256': '0' * 64}]}), encoding='utf-8')
            with self.assertRaisesRegex(RuntimeError, 'ONLY_GENERATED_CACHE_GAP'):
                p.sanitized_failure_ledger(index)
