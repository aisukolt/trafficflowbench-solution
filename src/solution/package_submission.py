"""Strict merger: never silently replace missing predictions with zero."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from merge_submissions import KEYS, VALUES, OUT_COLUMNS, load


def merge_chunk(chunk, tables):
    chunk = chunk.copy()
    if not set(chunk.task) <= set(tables):
        raise ValueError('Unknown task in key')
    chunk['timestamp'] = pd.to_datetime(chunk.timestamp, utc=True, errors='coerce')
    out = pd.DataFrame({'submission_id': chunk.submission_id, 'task': chunk.task})
    for name in OUT_COLUMNS[2:]:
        out[name] = 0.0
    matched = {}
    for task, table in tables.items():
        selected = out.task.eq(task)
        matched[task] = int(selected.sum())
        if not selected.any():
            continue
        wanted = pd.MultiIndex.from_frame(chunk.loc[selected, KEYS[task]])
        found = table.reindex(wanted)
        values = found[VALUES[task]].to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError(f'{task}: missing or non-finite predictions')
        if (values < 0).any() or (task == 'queue' and not np.isin(values, [0, 1]).all()):
            raise ValueError(f'{task}: invalid prediction domain')
        out.loc[selected, VALUES[task]] = values
    return out[OUT_COLUMNS], matched


def package(state, queue, odme, release, output):
    if output.exists() or output.with_suffix('.partial.csv').exists():
        raise FileExistsError(output)
    tables = {task: load(path, task) for task, path in [('state', state), ('queue', queue), ('odme', odme)]}
    totals = dict.fromkeys(tables, 0)
    partial = output.with_suffix('.partial.csv')
    first, rows = True, 0
    sample_iter = pd.read_csv(release / 'sample_submission.csv', dtype=str, chunksize=200000)
    for chunk in pd.read_csv(release / 'submission_key.csv', dtype=str, chunksize=200000):
        out, counts = merge_chunk(chunk, tables)
        expected = next(sample_iter, None)
        if expected is None or not out[['submission_id', 'task']].reset_index(drop=True).equals(
                expected[['submission_id', 'task']].reset_index(drop=True)):
            raise ValueError('Sample submission order mismatch')
        out.to_csv(partial, mode='w' if first else 'a', header=first, index=False)
        first = False
        rows += len(out)
        for task, count in counts.items():
            totals[task] += count
    if next(sample_iter, None) is not None:
        raise ValueError('Incomplete output')
    if any(totals[task] != len(table) for task, table in tables.items()):
        raise ValueError('Extra or missing task keys')
    partial.rename(output)
    digest = hashlib.sha256()
    with output.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    report = dict(rows=rows, task_rows=totals, sha256=digest.hexdigest(),
                  order='sample_submission.csv exact', finite=True, nonnegative=True,
                  queue_binary=True, complete=True)
    output.with_suffix('.verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ('state', 'queue', 'odme', 'release-root', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    package(args.state, args.queue, args.odme, args.release_root, args.output)


if __name__ == '__main__':
    main()
