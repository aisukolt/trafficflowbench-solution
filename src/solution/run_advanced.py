"""Local research-to-submission workflow. Never uploads to Kaggle."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solution.run_pipeline import provenance
from solution.package_submission import package
from solution.verify_submission import verify

STAGES = ['state', 'queue', 'physics', 'odme', 'tcn', 'screen', 'evaluate', 'build', 'package']


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--release-root', type=Path, required=True)
    ap.add_argument('--artifact-root', type=Path, required=True)
    ap.add_argument('--stage', choices=STAGES+['all'], default='all')
    args = ap.parse_args()
    root = args.artifact_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    release = args.release_root.resolve()
    scripts = Path(__file__).resolve().parent

    def run(script, *options):
        subprocess.run([sys.executable, str(scripts/script), *map(str, options)], check=True)

    for stage in STAGES if args.stage == 'all' else [args.stage]:
        provenance(root, 'advanced-'+stage)
        versions = {}
        for name in ['lightgbm', 'scikit-learn', 'threadpoolctl', 'torch']:
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        with (root/('advanced-'+stage+'.dependencies.json')).open('x') as handle:
            json.dump(versions, handle, indent=2)
        if stage == 'state':
            for step in ['prepare', 'train']:
                run('state_learning.py', '--release-root', release, '--output', root/'state', '--stage', step)
        elif stage == 'queue':
            for step in ['prepare', 'train', 'build']:
                run('queue_learning.py', '--release-root', release, '--output', root/'queue-v4',
                    '--stage', step, '--submission', root/'queue-v4/queue_final.csv')
        elif stage in ['physics', 'odme']:
            run(stage+'_ablation.py', '--release-root', release, '--output', root/stage)
        elif stage == 'tcn':
            run('queue_tcn.py', '--queue-root', root/'queue-v4', '--output', root/'tcn')
        elif stage in ['screen', 'evaluate', 'build']:
            run('state_ensemble.py', '--release-root', release, '--model-root', root/'state',
                '--output', root/'ensemble', '--stage', stage)
        else:
            packed = package(root/'ensemble/state.csv', root/'queue-v4/queue_final.csv',
                             root/'odme/odme.csv', release, root/'submission.csv')
            readback = verify(root/'submission.csv', release/'sample_submission.csv')
            if packed['sha256'] != readback['sha256']:
                raise ValueError('Serialized submission checksum changed')
            (root/'submission.readback.json').write_text(json.dumps(readback, indent=2))
            active = ['ensemble/state.csv', 'queue-v4/queue_final.csv', 'odme/odme.csv',
                      'state/final_models.pkl', 'queue-v4/final_models.pkl',
                      'state/selection.json', 'queue-v4/selection.json',
                      'ensemble/selection.json', 'odme/selection.json',
                      'ensemble/evaluate_summary.csv', 'queue-v4/summary.csv',
                      'tcn/selection.json', 'odme/summary.csv']
            hashes = {}
            for name in active:
                digest = hashlib.sha256()
                with (root/name).open('rb') as handle:
                    for block in iter(lambda: handle.read(1024*1024), b''):
                        digest.update(block)
                hashes[name] = digest.hexdigest()
            (root/'active_artifacts.json').write_text(json.dumps(
                {'sha256': hashes, 'submission_sha256': readback['sha256'],
                 'seed': 2026, 'uploaded': False}, indent=2))
        print('Completed advanced stage: '+stage, flush=True)


if __name__ == '__main__':
    main()
