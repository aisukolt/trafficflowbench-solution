"""Streaming train-month holdout: read truth only after predicting masked input."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solution.task1_interpolation import HERE, KEYS, CHANNELS, fit_profile, predict_frame, partition_date
from task1.baseline_task1_historical_mean import masked_files, station_lanes, lane_vector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--release-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--panel', action='append')
    ap.add_argument('--fit-before', default='2031-01-01')
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    contract = json.loads((HERE / 'config/corridors.json').read_text())
    rows, manifests = [], []
    for panel_info in contract['panels']:
        panel = panel_info['corridor_id']
        if args.panel and panel not in args.panel:
            continue
        panel_dir = args.release_root / 'corridors' / panel
        print(f'Fitting {panel} before {args.fit_before}', flush=True)
        profile = fit_profile(panel_dir, args.fit_before)
        assert profile['fit_last'] < args.fit_before
        manifests.append({'panel': panel, **{k: profile[k] for k in ('fit_before', 'fit_days', 'fit_last')}})
        templates = []
        for chunk in pd.read_csv(args.release_root / 'task1' / panel / 'train/sample_submission_state.csv',
                                 usecols=KEYS, dtype=str, chunksize=200000):
            templates.append(chunk[chunk.timestamp.str[:10].ge(args.fit_before)])
        template = pd.concat(templates, ignore_index=True)
        if template.duplicated(KEYS).any():
            raise ValueError('Duplicate template')
        wanted_by_date = {date: pd.MultiIndex.from_frame(group[KEYS])
                          for date, group in template.groupby(template.timestamp.str[:10])}
        truth_paths = {p.name: p for p in (panel_dir / 'train/mainline_states').glob('**/*.parquet')}
        lanes = station_lanes(panel_dir)
        stats = {}
        for path in masked_files(panel_dir, 'train'):
            date = partition_date(path)
            if date < args.fit_before:
                continue
            frame = pd.read_parquet(path)
            target = pd.MultiIndex.from_frame(frame[KEYS].astype(str)).isin(wanted_by_date[date])
            if target.sum() != len(wanted_by_date[date]):
                raise ValueError('Incomplete target coverage')
            predictions = predict_frame(frame, profile)
            truth = pd.read_parquet(truth_paths[path.name]).set_index(KEYS[:3])
            truth = truth.reindex(pd.MultiIndex.from_frame(frame[KEYS[:3]]))
            truth_values = truth[CHANNELS].to_numpy(float)
            if not np.isfinite(truth_values[target]).all():
                raise ValueError('Invalid target truth')
            lane = lane_vector(frame.station_id, frame.link_id, lanes)
            regime = str(frame.mask_regime.iloc[0])
            for method, pred in predictions.items():
                error = pred[target] - truth_values[target]
                error[:, 1] /= lane[target]
                key = (date[:7], regime, method)
                s = stats.setdefault(key, np.zeros(3))
                s[:2] += (error * error).sum(axis=0)
                s[2] += target.sum()
        for (month, regime, method), (speed_sq, flow_sq, n) in stats.items():
            if n <= 0:
                raise ValueError('Empty score domain')
            speed_rmse, flow_rmse = np.sqrt([speed_sq / n, flow_sq / n])
            rows.append(dict(panel=panel, family=panel_info['family_id'], month=month,
                regime=regime, method=method, targets=int(n), speed_rmse=speed_rmse,
                flow_per_lane_rmse=flow_rmse,
                S_state=0.54 * max(0, 1-speed_rmse/25) + 0.46 * max(0, 1-flow_rmse/600)))
        detail = pd.DataFrame(rows)
        detail.to_csv(args.output / 'metrics.csv', index=False)
        print(detail[detail.panel.eq(panel)].groupby(['month', 'method']).S_state.mean().to_string(), flush=True)
    if not rows:
        raise ValueError('No holdout results')
    panel_scores = detail.groupby(['month', 'method', 'family', 'panel']).S_state.mean()
    family_scores = panel_scores.groupby(['month', 'method', 'family']).mean()
    summary = family_scores.groupby(['month', 'method']).mean()
    summary.to_csv(args.output / 'summary.csv')
    (args.output / 'fit_manifest.json').write_text(json.dumps(manifests, indent=2))
    print(summary.to_string(), flush=True)


if __name__ == '__main__':
    main()
