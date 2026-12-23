"""Calibrate an ensemble, evaluate every held-out target, then build state output."""
import argparse
import json
import pickle
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solution.task1_interpolation import KEYS,CHANNELS,COLUMNS,fit_profile,masked_files,partition_date
from solution.state_learning import features,predict
from solution.physics_ablation import low_rank,conservation_system,conservation_project,fd_error
from task3.score_task3 import network_parameters

VARIANTS=['gbdt','gbdt_rank','gbdt_conservation','gbdt_rank_conservation']


def learned(frame,profile,network,target,bundle):
    x,base=features(frame,profile,network)
    idx=np.flatnonzero(target)
    lanes=frame.link_id.map(dict(zip(profile['index'],profile['lanes']))).to_numpy(float)
    original=base[idx].copy(); original[:,1]/=lanes[idx]
    correction=predict(bundle['models'],x[idx],original)
    selected=(1-bundle['weight'])*original+bundle['weight']*correction
    selected[:,1]*=lanes[idx]
    result=base.copy(); result[idx]=selected; result[:,0]=np.clip(result[:,0],0,160)
    return result,base


def apply_variant(frame,pred,target,profile,pdir,ramp_path,variant):
    if 'rank' in variant: pred=low_rank(frame,pred,profile)
    if 'conservation' in variant:
        b,rhs,scale,field=conservation_system(frame,pred,target,pdir,ramp_path)
        lanes=frame.link_id.map(dict(zip(profile['index'],profile['lanes']))).to_numpy(float)
        pred=conservation_project(b,rhs,scale,field,target,lanes)
    return pred


def targets_by_day(release,panel,split,cutoff=None,screen=False):
    pieces=[]
    for chunk in pd.read_csv(release/'task1'/panel/split/'sample_submission_state.csv',usecols=KEYS,dtype=str,chunksize=200000):
        date=chunk.timestamp.str[:10]
        selected=np.ones(len(chunk),bool) if cutoff is None else date.ge(cutoff).to_numpy()
        if screen: selected &= date.str[-2:].isin(['01','08','15','22']).to_numpy()
        pieces.append(chunk.loc[selected,KEYS])
    frame=pd.concat(pieces)
    return {date:pd.MultiIndex.from_frame(group[KEYS]) for date,group in frame.groupby(frame.timestamp.str[:10])}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--release-root',type=Path,required=True)
    ap.add_argument('--model-root',type=Path,required=True); ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--stage',choices=['screen','evaluate','build'],required=True)
    a=ap.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    with (a.model_root/('final_models.pkl' if a.stage=='build' else 'models.pkl')).open('rb') as f: bundle=pickle.load(f)
    variant='gbdt' if a.stage=='screen' else json.loads((a.output/'selection.json').read_text())['variant']
    output=a.output/'state.csv'; partial=a.output/'state.partial.csv'
    if a.stage=='build' and (output.exists() or partial.exists()): raise FileExistsError(output)
    rows=[]
    for pdir in sorted((a.release_root/'corridors').iterdir()):
        if not pdir.is_dir(): continue
        panel=pdir.name; profile=fit_profile(pdir,bundle['fit_before'])
        network=pd.read_csv(pdir/'network/links.csv').set_index('link_id')
        params=network_parameters(pdir).set_index('link_id')
        splits=['validation','private'] if a.stage=='build' else ['train']
        for split in splits:
            wanted=targets_by_day(a.release_root,panel,split,
                None if a.stage=='build' else ('2030-12-01' if a.stage=='screen' else '2031-01-01'),a.stage=='screen')
            truth_paths={p.name:p for p in (pdir/'train/mainline_states').rglob('*.parquet')}
            ramps={p.name:p for p in (pdir/split/'ramp_states').rglob('*.parquet')}
            n=0
            for path in masked_files(pdir,split):
                date=partition_date(path)
                if date not in wanted: continue
                frame=pd.read_parquet(path)
                target=pd.MultiIndex.from_frame(frame[KEYS].astype(str)).isin(wanted[date])
                if target.sum()!=len(wanted[date]): raise ValueError('Incomplete daily targets')
                pred,base=learned(frame,profile,network,target,bundle)
                ramp=ramps.get(path.name.replace('mainline','ramp'))
                if a.stage=='build':
                    selected=apply_variant(frame,pred,target,profile,pdir,ramp,variant)
                    if not np.isfinite(selected[target]).all() or (selected[target]<0).any(): raise ValueError('Invalid state')
                    out=frame.loc[target,KEYS].copy(); out.insert(0,'panel',panel); out[CHANNELS]=selected[target]
                    out[COLUMNS].to_csv(partial,mode='a',header=not partial.exists(),index=False); n+=len(out)
                    continue
                candidates={v:apply_variant(frame,pred.copy(),target,profile,pdir,ramp,v)
                            for v in (VARIANTS if a.stage=='screen' else [variant])}
                candidates['baseline']=base
                truth=pd.read_parquet(truth_paths[path.name]).set_index(KEYS[:3]).reindex(pd.MultiIndex.from_frame(frame[KEYS[:3]]))[CHANNELS].to_numpy(float)
                meta=params.reindex(frame.link_id); lanes=meta.lanes.to_numpy(float)
                for name,values in candidates.items():
                    error=values[target]-truth[target]; error[:,1]/=lanes[target]
                    row=dict(panel=panel,date=date,month=date[:7],regime=str(frame.mask_regime.iloc[0]),method=name,
                        targets=int(target.sum()),speed_sq=float((error[:,0]**2).sum()),flow_sq=float((error[:,1]**2).sum()))
                    if a.stage=='screen':
                        b,rhs,scale,field=conservation_system(frame,values,target,pdir,ramp)
                        row.update(fd_error=fd_error(values[target],meta.iloc[np.flatnonzero(target)]),
                            conservation_proxy=float(np.mean(abs(b@field[:,1]-rhs)/scale)) if len(rhs) else np.nan)
                    rows.append(row)
            if a.stage=='build' and n!=sum(map(len,wanted.values())): raise ValueError('Incomplete panel')
        if rows: pd.DataFrame(rows).to_csv(a.output/(a.stage+'_daily.csv'),index=False)
        print(f'{a.stage} completed {panel}',flush=True)
    if a.stage=='build': partial.rename(output); return
    detail=pd.DataFrame(rows)
    grouped=detail.groupby(['panel','month','regime','method'])[['targets','speed_sq','flow_sq']].sum()
    grouped['S_state']=.54*(1-np.sqrt(grouped.speed_sq/grouped.targets)/25).clip(lower=0)+.46*(1-np.sqrt(grouped.flow_sq/grouped.targets)/600).clip(lower=0)
    grouped.to_csv(a.output/(a.stage+'_metrics.csv'))
    summary=grouped.groupby(['panel','month','method']).S_state.mean().groupby(['month','method']).mean()
    summary.to_csv(a.output/(a.stage+'_summary.csv'))
    if a.stage=='screen':
        calibration=summary.loc['2030-12']; proxies=detail[detail.month.eq('2030-12')].groupby('method')[['fd_error','conservation_proxy']].mean()
        acceptable=[v for v in VARIANTS if calibration[v]>=calibration['gbdt']-.005 and
            proxies.loc[v,'fd_error']<=proxies.loc['gbdt','fd_error']*1.001 and
            proxies.loc[v,'conservation_proxy']<=proxies.loc['gbdt','conservation_proxy']*1.001]
        best=max(acceptable,key=lambda v:calibration[v]) if acceptable else 'gbdt'
        report={'variant':best,'calibration_month':'2030-12','calibration_score':float(calibration[best]),
                'score_gate_max_drop':.005,'physics_proxy_not_official':True}
        (a.output/'selection.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report),flush=True)
    print(summary.to_string(),flush=True)


if __name__=='__main__': main()
