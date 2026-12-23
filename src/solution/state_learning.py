"""Leakage-controlled global residual learner and corridor-transfer evaluation."""
import argparse
import json
import pickle
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solution.task1_interpolation import (HERE, KEYS, CHANNELS, COLUMNS, fit_profile,
    predict_frame, masked_files, partition_date)


def features(frame, profile, network):
    predictions = predict_frame(frame, profile)
    li = frame.link_id.map(profile['index']).to_numpy(int)
    ts = pd.to_datetime(frame.timestamp, utc=True)
    tod = (ts.dt.hour * 12 + ts.dt.minute // 5).to_numpy(int)
    lanes = profile['lanes'][li]
    meta = network.reindex(frame.link_id)
    columns = []
    for method in ['historical', 'temporal', 'spatiotemporal']:
        values = predictions[method].copy()
        values[:, 1] /= lanes
        columns.extend(values.T)
    for channel in CHANNELS:
        raw = frame[channel].to_numpy(float).copy()
        if channel == 'flow_vph':
            raw /= lanes
        raw[frame.pct_observed.to_numpy() < 75] = np.nan
        grid = np.full((len(profile['index']), 288), np.nan)
        grid[li, tod] = raw
        g = pd.DataFrame(grid)
        time_pos = np.broadcast_to(np.arange(288), grid.shape).astype(float).copy()
        time_pos[~np.isfinite(grid)] = np.nan
        positions = pd.DataFrame(time_pos)
        for direction in ['before', 'after']:
            prior = g.shift(1 if direction == 'before' else -1, axis=1)
            pos = positions.shift(1 if direction == 'before' else -1, axis=1)
            value = prior.ffill(axis=1) if direction == 'before' else prior.bfill(axis=1)
            pos = pos.ffill(axis=1) if direction == 'before' else pos.bfill(axis=1)
            columns.extend([value.to_numpy()[li, tod], np.abs(tod-pos.to_numpy()[li, tod])])
        for offset in [-2, -1, 1, 2]:
            adjacent = li + offset
            valid = (adjacent >= 0) & (adjacent < len(profile['index']))
            columns.append(np.where(valid, grid[np.clip(adjacent, 0, len(profile['index'])-1), tod], np.nan))
    columns.extend([np.sin(tod * 2*np.pi/288), np.cos(tod * 2*np.pi/288),
                    ts.dt.weekday.to_numpy(), li / max(len(profile['index'])-1, 1),
                    lanes, meta.free_speed_kmh.to_numpy(), meta.capacity_vph.to_numpy()/lanes,
                    meta.length_km.to_numpy(), frame.mask_regime.str[1].astype(int).to_numpy()])
    return np.column_stack(columns).astype('float32'), predictions['spatiotemporal']


def fit_models(x, y):
    models = []
    for channel in range(2):
        model = LGBMRegressor(n_estimators=180, num_leaves=31, learning_rate=.05,
                              min_child_samples=100, reg_lambda=5, n_jobs=6,
                              random_state=2026, verbosity=-1, deterministic=True)
        model.fit(x, y[:, channel])
        models.append(model)
    return models


def predict(models, x, baseline):
    return np.maximum(0, baseline + np.column_stack([model.booster_.predict(x,num_threads=6) for model in models]))


def metric_rows(y, predictions, metadata, label):
    rows = []
    for (panel, month, regime), group in metadata.groupby(['panel', 'month', 'regime']):
        idx = group.index.to_numpy()
        rmse = np.sqrt(((predictions[idx]-y[idx])**2).mean(axis=0))
        rows.append(dict(model=label, panel=panel, month=month, regime=regime, n=len(idx),
            speed_rmse=rmse[0], flow_lane_rmse=rmse[1],
            S_state=.54*max(0, 1-rmse[0]/25)+.46*max(0, 1-rmse[1]/600)))
    return rows


def prepare(release, root):
    rng = np.random.default_rng(2026)
    panels = json.loads((HERE/'config/corridors.json').read_text())['panels']
    for entry in panels:
        panel = entry['corridor_id']
        output = root / (panel+'.npz')
        if output.exists():
            continue
        pdir = release/'corridors'/panel
        profile = fit_profile(pdir, '2030-10-01')
        network = pd.read_csv(pdir/'network/links.csv').set_index('link_id')
        template_parts = []
        for chunk in pd.read_csv(release/'task1'/panel/'train/sample_submission_state.csv',
                                  usecols=KEYS, dtype=str, chunksize=200000):
            template_parts.append(chunk[chunk.timestamp.str[:10].ge('2030-10-01')])
        template = pd.concat(template_parts)
        wanted = {date:pd.MultiIndex.from_frame(group[KEYS]) for date,group in template.groupby(template.timestamp.str[:10])}
        truths = {p.name:p for p in (pdir/'train/mainline_states').rglob('*.parquet')}
        xx, yy, bb, mm = [], [], [], []
        for path in masked_files(pdir, 'train'):
            date = partition_date(path)
            if date < '2030-10-01':
                continue
            frame = pd.read_parquet(path)
            target = np.flatnonzero(pd.MultiIndex.from_frame(frame[KEYS].astype(str)).isin(wanted[date]))
            selected = np.sort(rng.choice(target, min(1000, len(target)), replace=False))
            x, base = features(frame, profile, network)
            truth = pd.read_parquet(truths[path.name]).set_index(KEYS[:3]).reindex(pd.MultiIndex.from_frame(frame[KEYS[:3]]))
            y = truth[CHANNELS].to_numpy(float)[selected]
            lanes = frame.link_id.map(dict(zip(profile['index'], profile['lanes']))).to_numpy(float)[selected]
            y[:, 1] /= lanes
            b = base[selected].copy(); b[:, 1] /= lanes
            if not np.isfinite(y).all():
                raise ValueError('Invalid training truth')
            # Incident-like day is an evaluation slice only, never a model input.
            congested = float((truth.speed_kmh.to_numpy() < .6*network.reindex(frame.link_id).free_speed_kmh.to_numpy()).mean())
            xx.append(x[selected]); yy.append(y); bb.append(b)
            mm.extend([(panel, entry['family_id'], date, date[:7], str(frame.mask_regime.iloc[0]), congested)]*len(selected))
        np.savez_compressed(output, x=np.concatenate(xx), y=np.concatenate(yy), base=np.concatenate(bb))
        pd.DataFrame(mm, columns=['panel','family','date','month','regime','congested']).to_parquet(root/(panel+'.metadata.parquet'), index=False)
        print(f'Prepared {panel}: {sum(map(len, yy)):,} sampled targets', flush=True)


def train(root):
    xx, yy, bb, metadata = [], [], [], []
    for path in sorted(root.glob('*.npz')):
        data = np.load(path)
        xx.append(data['x']); yy.append(data['y']); bb.append(data['base'])
        metadata.append(pd.read_parquet(path.with_suffix('.metadata.parquet')))
    x,y,base = map(np.concatenate, (xx,yy,bb))
    meta = pd.concat(metadata, ignore_index=True)
    fit = meta.month.lt('2030-12').to_numpy()
    tune = meta.month.eq('2030-12').to_numpy()
    test = meta.month.ge('2031-01').to_numpy()
    models = fit_models(x[fit], (y-base)[fit])
    p = predict(models, x, base)
    rows = []
    # December alone selects blend; January and February remain untouched tests.
    weights = [0., .5, 1.]
    scores = []
    for w in weights:
        score = metric_rows(y[tune], ((1-w)*base+w*p)[tune], meta[tune].reset_index(drop=True), str(w))
        scores.append(float(pd.DataFrame(score).S_state.mean()))
    weight = weights[int(np.argmax(scores))]
    for name, pred in [('baseline',base), ('gbdt',p), ('selected',(1-weight)*base+weight*p)]:
        rows.extend(metric_rows(y[test], pred[test], meta[test].reset_index(drop=True), name))
    for month in ['2031-01','2031-02']:
        prior = meta.month.lt(month).to_numpy()
        heldout = meta.month.eq(month).to_numpy()
        rolling = fit_models(x[prior], (y-base)[prior])
        forecast = predict(rolling, x[heldout], base[heldout])
        rows.extend(metric_rows(y[heldout], (1-weight)*base[heldout]+weight*forecast,
                                meta[heldout].reset_index(drop=True), 'rolling_refit'))
        print(f'Rolling refit evaluated: {month}', flush=True)
    # Exclude all supervised samples of one family. Local historical calibration
    # remains available: this measures residual-learner transfer, not cold start.
    for family in sorted(meta.family.unique()):
        train_idx = fit & meta.family.ne(family).to_numpy()
        test_idx = test & meta.family.eq(family).to_numpy()
        held = fit_models(x[train_idx], (y-base)[train_idx])
        pred = predict(held, x[test_idx], base[test_idx])
        rows.extend(metric_rows(y[test_idx], pred, meta[test_idx].reset_index(drop=True), 'leave_family_out'))
        print(f'Family transfer evaluated: {family}', flush=True)
    incident = test & meta.congested.ge(meta.groupby('panel').congested.transform(lambda s:s.quantile(.75))).to_numpy()
    for name, pred in [('incident_baseline',base), ('incident_selected',(1-weight)*base+weight*p)]:
        rows.extend(metric_rows(y[incident], pred[incident], meta[incident].reset_index(drop=True), name))
    pd.DataFrame(rows).to_csv(root/'metrics.csv', index=False)
    with (root/'models.pkl').open('wb') as f:
        pickle.dump({'models':models, 'weight':weight, 'fit_before':'2030-10-01'}, f)
    final_models=fit_models(x,y-base)
    with (root/'final_models.pkl').open('wb') as f:
        pickle.dump({'models':final_models,'weight':weight,'fit_before':'2030-10-01'},f)
    report = {'blend_weight':weight, 'december_scores':dict(zip(map(str,weights),scores)),
              'fit_rows':int(fit.sum()), 'tune_rows':int(tune.sum()), 'test_rows':int(test.sum()),
              'sample_per_day':1000, 'seed':2026,
              'test_summary':pd.DataFrame(rows).groupby(['model','month']).S_state.mean().to_dict()}
    report['test_summary'] = {str(k):v for k,v in report['test_summary'].items()}
    (root/'selection.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--release-root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--stage',choices=['prepare','train'],required=True)
    a=ap.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    prepare(a.release_root,a.output) if a.stage=='prepare' else train(a.output)
