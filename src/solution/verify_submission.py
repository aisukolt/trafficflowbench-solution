"""Read the serialized submission back against the released sample template."""
import argparse
import hashlib
import json
from contextlib import ExitStack
from itertools import zip_longest
from pathlib import Path
import numpy as np
import pandas as pd


def verify(submission, sample):
    columns = ['submission_id', 'task', 'speed_kmh', 'flow_vph', 'queue_pred', 'path_flow']
    rows = 0
    counts = {}
    with ExitStack() as stack:
        actual = stack.enter_context(pd.read_csv(submission, chunksize=200000,
                                    dtype={'submission_id': str, 'task': str}))
        expected = stack.enter_context(pd.read_csv(sample, chunksize=200000,
                                      usecols=['submission_id', 'task'], dtype=str))
        for frame, key in zip_longest(actual, expected):
            if frame is None or key is None or list(frame.columns) != columns:
                raise ValueError('CSV dimensions or schema mismatch')
            if not frame[columns[:2]].equals(key):
                raise ValueError('Key or row order mismatch')
            values = frame[columns[2:]].to_numpy(float)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError('Invalid numeric cells')
            if not np.isin(frame.loc[frame.task.eq('queue'), 'queue_pred'], [0, 1]).all():
                raise ValueError('Queue values must be binary')
            for task, count in frame.task.value_counts().items():
                counts[task] = counts.get(task, 0) + int(count)
            rows += len(frame)
    digest = hashlib.sha256()
    with submission.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return {'rows': rows, 'task_rows': counts, 'sha256': digest.hexdigest(), 'readback_passed': True}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--submission', type=Path, required=True)
    ap.add_argument('--sample', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    args = ap.parse_args()
    report = verify(args.submission, args.sample)
    args.report.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
