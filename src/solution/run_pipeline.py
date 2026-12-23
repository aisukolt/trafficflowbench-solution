"""Reproducible CPU baseline release pipeline; no Kaggle upload side effect."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solution.task1_interpolation import HERE, fit_profile, build_panel
from solution.package_submission import package
from solution.verify_submission import verify


def provenance(root, stage):
    paths = sorted((HERE / 'src').rglob('*.py')) + [HERE / 'config/solution_plan.json']
    report = {'python': sys.version, 'stage': stage,
              'dependencies': {x: importlib.metadata.version(x) for x in ['numpy', 'pandas', 'scipy', 'pyarrow']},
              'source_sha256': {str(p.relative_to(HERE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    report['git_head'] = subprocess.check_output(['git', '-C', str(HERE), 'rev-parse', 'HEAD'], text=True).strip()
    report['git_status'] = subprocess.check_output(['git', '-C', str(HERE), 'status', '--short'], text=True)
    with (root / f'{stage}.provenance.json').open('x') as handle:
        json.dump(report, handle, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--release-root', type=Path, required=True)
    ap.add_argument('--artifact-root', type=Path, required=True)
    ap.add_argument('--stage', choices=['state', 'queue', 'odme', 'package', 'all'], default='all')
    args = ap.parse_args()
    root = args.artifact_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    stages = ['state', 'queue', 'odme', 'package'] if args.stage == 'all' else [args.stage]
    for stage in stages:
        provenance(root, stage)
        if stage == 'state':
            output = root / 'state.csv'
            partial = root / 'state.partial.csv'
            if output.exists() or partial.exists():
                raise FileExistsError(output)
            panels = json.loads((HERE / 'config/corridors.json').read_text())['panels']
            for entry in panels:
                panel = entry['corridor_id']
                print(f'Fit full train: {panel}', flush=True)
                profile = fit_profile(args.release_root / 'corridors' / panel)
                for split in ('validation', 'private'):
                    n = build_panel(args.release_root, panel, split, partial, 'spatiotemporal', profile)
                    print(f'{panel}/{split}: {n:,} targets', flush=True)
            partial.rename(output)
        elif stage == 'queue':
            output = root / 'queue.csv'
            if output.exists():
                raise FileExistsError(output)
            pieces = []
            for split in ('validation', 'private'):
                split_path = root / f'queue_{split}.csv'
                if split_path.exists():
                    raise FileExistsError(split_path)
                subprocess.run([sys.executable, str(HERE / 'src/task2/build_task2_persistence_submission.py'),
                    '--release-root', str(args.release_root), '--split', split, '--output', str(split_path)], check=True)
                pieces.append(pd.read_csv(split_path))
            pd.concat(pieces, ignore_index=True).to_csv(output, index=False)
        elif stage == 'odme':
            subprocess.run([sys.executable, str(HERE / 'src/solution/task4_ridge.py'),
                '--release-root', str(args.release_root), '--output', str(root / 'odme_dual.csv')], check=True)
        elif stage == 'package':
            package(root / 'state.csv', root / 'queue.csv', root / 'odme_dual.csv',
                    args.release_root, root / 'submission.csv')
            report = verify(root / 'submission.csv', args.release_root / 'sample_submission.csv')
            (root / 'submission.readback.json').write_text(json.dumps(report, indent=2))
        print(f'Completed: {stage}', flush=True)


if __name__ == '__main__':
    main()
