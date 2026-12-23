import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
from src.solution.verify_submission import verify


class VerifyTest(unittest.TestCase):
    def test_serialized_file_and_reordered_keys(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            sample = root / 'sample.csv'
            submission = root / 'submission.csv'
            frame = pd.DataFrame({'submission_id': [1, 2], 'task': ['queue', 'queue'],
                                  'speed_kmh': [0, 0], 'flow_vph': [0, 0],
                                  'queue_pred': [0, 1], 'path_flow': [0, 0]})
            frame.to_csv(sample, index=False)
            frame.to_csv(submission, index=False)
            self.assertEqual(verify(submission, sample)['rows'], 2)
            frame.iloc[::-1].to_csv(submission, index=False)
            with self.assertRaises(ValueError):
                verify(submission, sample)
