import unittest
import numpy as np
import pandas as pd
from src.solution.package_submission import merge_chunk


class PackageTest(unittest.TestCase):
    def test_missing_prediction_fails_instead_of_zero_fill(self):
        key = pd.DataFrame({'submission_id': ['1'], 'task': ['queue'],
                            'window_id': ['w'], 'timestamp': ['2031-03-01T00:00:00Z'], 'link_id': ['x']})
        index = pd.MultiIndex.from_tuples([('other', pd.Timestamp('2031-03-01', tz='UTC'), 'x')],
                                         names=['window_id', 'timestamp', 'link_id'])
        with self.assertRaises(ValueError):
            merge_chunk(key, {'queue': pd.DataFrame({'queue_pred': [1]}, index=index)})

    def test_valid_queue_is_binary_and_keeps_key_order(self):
        key = pd.DataFrame({'submission_id': ['2', '1'], 'task': ['queue']*2,
                            'window_id': ['w']*2, 'timestamp': ['2031-03-01T00:00:00Z']*2,
                            'link_id': ['y', 'x']})
        index = pd.MultiIndex.from_tuples([('w', pd.Timestamp('2031-03-01', tz='UTC'), x) for x in ['x', 'y']],
                                         names=['window_id', 'timestamp', 'link_id'])
        table = pd.DataFrame({'queue_pred': [0, 1]}, index=index)
        out, counts = merge_chunk(key, {'queue': table})
        self.assertEqual(out.submission_id.tolist(), ['2', '1'])
        self.assertEqual(out.queue_pred.tolist(), [1, 0])
        self.assertEqual(counts, {'queue': 2})
        table.iloc[0, 0] = 2
        with self.assertRaises(ValueError):
            merge_chunk(key, {'queue': table})
