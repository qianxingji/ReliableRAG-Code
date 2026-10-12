"""JSON arrays match serialized tuples while numeric differences remain errors."""
import unittest
from scripts.replay_mistral_public_analysis import exact_json, ReplayError


class PublicJsonComparisonTests(unittest.TestCase):
    def test_tuple_cell_is_same_json_array_without_numeric_tolerance(self):
        exact_json({'cell': ('hotpotqa', 'bm25'), 'value': 0.25},
                   {'cell': ['hotpotqa', 'bm25'], 'value': 0.25}, 'invented')
        with self.assertRaises(ReplayError):
            exact_json({'cell': ('hotpotqa', 'bm25'), 'value': 0.25},
                       {'cell': ['hotpotqa', 'bm25'], 'value': 0.25000000000000006}, 'invented')

    def test_boolean_is_not_a_numeric_zero(self):
        with self.assertRaises(ReplayError):
            exact_json({'event_count': False}, {'event_count': 0}, 'invented')
