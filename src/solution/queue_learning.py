"""Condition-specific GBDT queue forecasts with chronological pseudo-label tests."""
import argparse
import json
import pickle
from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from lightgbm import LGBMClassifier

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solution.task1_interpolation import partition_date


def window_features(speed, flow, network, origin_slot):
    # Arrays include only released observations at or before the origin.
    vf=network.free_speed_kmh.to_numpy(float)
    cap=network.capacity_vph.to_numpy(float)
    ratio=speed/vf[:,None]
    normalized_flow=flow/cap[:,None]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        summary=[np.nanmean(ratio,axis=1),np.nanmin(ratio,axis=1),np.nanstd(ratio,axis=1),
                 np.nanmean(ratio[:,-3:],axis=1)-np.nanmean(ratio[:,:3],axis=1),
                 np.isnan(ratio).mean(axis=1)]
    last=ratio[:,-1]
    neighbors=[]
    for offset in [-2,-1,1,2]:
        shifted=np.full(len(last),np.nan)
        if offset>0: shifted[:-offset]=last[offset:]
        else: shifted[-offset:]=last[:offset]
        neighbors.append(shifted)
    x=np.column_stack([ratio,normalized_flow,*summary,*neighbors,
                       np.arange(len(speed))/max(1,len(speed)-1),vf,cap,
                       np.full(len(speed),np.sin(origin_slot*2*np.pi/288)),
                       np.full(len(speed),np.cos(origin_slot*2*np.pi/288))])
    return np.column_stack([np.repeat(x,6,axis=0),np.tile(np.arange(1,7),len(speed))]).astype('float32')


def scores(windows, prediction):
    rows=[]
    for window,pred in zip(windows,prediction):
        for threshold in [.55,.60,.65]:
            valid=np.isfinite(window['future'])
            truth=window['future']<=threshold
            union=(np.logical_or(pred,truth)&valid).sum()
            value=float((np.logical_and(pred,truth)&valid).sum()/union) if union else 1.
            rows.append(dict(panel=window['panel'],month=window['date'][:7],condition=window['condition'],
                             threshold=threshold,IoU=value))
    return pd.DataFrame(rows)


def persistence(window):
    present=np.isfinite(window['speed'][:,-1]) & (window['speed'][:,-1]/window['vf']<=.6)
    return constrain(np.repeat(present[:,None],6,axis=1),window.get('condition'))


def constrain(prediction, condition):
    prediction=prediction.copy()
    if condition=='onset':
        # Organizer disclosure: onset windows are empty at T+5 through T+25.
        prediction[:,:5]=False
    return prediction


def causal_history(history, mainline, origin, ids):
    """Keep published history, filling missing cells only from released data <= T."""
    times=pd.date_range(origin-pd.Timedelta(minutes=60),origin,freq='5min')
    history=history.copy()
    history['timestamp']=pd.to_datetime(history.timestamp,utc=True)
    if history.timestamp.gt(origin).any():
        raise ValueError('History contains data after forecast origin')
    mainline=mainline.copy()
    mainline['timestamp']=pd.to_datetime(mainline.timestamp,utc=True)
    mainline=mainline[mainline.timestamp.between(times[0],origin)]
    result=[]
    for value in ['speed_kmh','flow_vph']:
        matrices=[]
        for source in [history,mainline]:
            source=source.copy()
            source.loc[~source.pct_observed.ge(75),value]=np.nan
            matrices.append(source.pivot(index='link_id',columns='timestamp',values=value)
                            .reindex(index=ids,columns=times))
        result.append(matrices[0].combine_first(matrices[1]).to_numpy(float))
    return result


def select_origins(latent, observed, vf):
    """Earliest valid daily origins; onset's first queue is at horizon six."""
    queued=np.isfinite(observed)&(observed/vf[:,None]<=.6)
    choices=[]
    for condition in ['onset','ongoing']:
        for origin in range(12,latent.shape[1]-6):
            if queued[:,origin-12:origin].any() != (condition=='ongoing'): continue
            future=latent[:,origin+1:origin+7]
            if np.isfinite(future).mean()<.7 or not (future<=.6).any(): continue
            if condition=='onset' and (future[:,:5]<=.6).any(): continue
            choices.append((origin,condition))
            break
    return choices


def fitting_mask(window):
    valid=np.isfinite(window['future'])
    if window['condition']=='onset': valid[:,:5]=False
    return valid


def macro_iou(report):
    """Equal panel/condition weight, then average pseudo-label thresholds."""
    return float(report.groupby(['panel','condition','threshold']).IoU.mean()
                 .groupby(['panel','threshold']).mean().groupby('threshold').mean().mean())


def summarize(report, outer):
    return (report.groupby(outer+['panel','condition']).IoU.mean()
            .groupby(outer+['panel']).mean().groupby(outer).mean())


def decode(probability, threshold, mode, condition=None):
    if mode=='smooth':
        probability=uniform_filter1d(probability,size=3,axis=0,mode='nearest')
    return constrain(probability>=threshold,condition)


def prepare(release, root):
    for panel_dir in sorted((release/'task2').iterdir()):
        if not panel_dir.is_dir(): continue
        panel=panel_dir.name
        output=root/(panel+'.pkl')
        if output.exists(): continue
        pdir=release/'corridors'/panel
        topology=pd.read_csv(pdir/'network/lwr_mainline_topology.csv').sort_values('order_index')
        ids=topology.mainline_link_id.tolist()
        network=pd.read_csv(pdir/'network/links.csv').set_index('link_id').reindex(ids)
        vf=network.free_speed_kmh.to_numpy(float)
        records=[]
        masked={partition_date(p):p for p in (pdir/'train/mainline_states_masked').rglob('*.parquet')}
        paths=sorted((pdir/'train/mainline_states').rglob('*.parquet'))[::2]
        for path in paths:
            frame=pd.read_parquet(path)
            date=partition_date(path)
            speed=frame.pivot(index='link_id',columns='timestamp',values='speed_kmh').reindex(ids).to_numpy(float)
            quality=frame.pivot(index='link_id',columns='timestamp',values='pct_observed').reindex(ids).to_numpy(float)
            # Surrogate denoising applies only to labels; history never uses it.
            latent=pd.DataFrame(speed/vf[:,None]).T.rolling(3,center=True,min_periods=2).median().T.to_numpy()
            observed=speed.copy(); observed[~(quality>=75)]=np.nan
            choices=select_origins(latent,observed,vf)
            released=pd.read_parquet(masked[date])
            for origin,condition in choices:
                timestamp=pd.Timestamp(date,tz='UTC')+pd.Timedelta(minutes=5*origin)
                stamp=pd.to_datetime(frame.timestamp,utc=True)
                past=frame[stamp.ge(timestamp-pd.Timedelta(minutes=60))&stamp.lt(timestamp)]
                history,hist_flow=causal_history(past,released,timestamp,ids)
                future=latent[:,origin+1:origin+7]
                records.append(dict(panel=panel,date=date,condition=condition,origin=origin,
                    speed=history,flow=hist_flow,vf=vf,capacity=network.capacity_vph.to_numpy(float),
                    x=window_features(history,hist_flow,network,origin),future=future))
        with output.open('wb') as f: pickle.dump(records,f)
        print(f'Queue pseudo windows {panel}: {len(records)}',flush=True)


def train(root, baseline_root=None):
    windows=[]
    for path in sorted(root.glob('D*.pkl')):
        with path.open('rb') as f: windows.extend(pickle.load(f))
    fit=[w for w in windows if w['date']<'2030-12-01']
    tune=[w for w in windows if '2030-12-01'<=w['date']<'2031-01-01']
    test=[w for w in windows if w['date']>='2031-01-01']
    models,selection={},{}
    for condition in ['onset','ongoing']:
        subset=[w for w in fit if w['condition']==condition]
        if not subset: raise ValueError('No fitting windows for '+condition)
        x=np.concatenate([w['x'][fitting_mask(w).ravel()] for w in subset])
        y=np.concatenate([(w['future']<=.6)[fitting_mask(w)] for w in subset])
        if len(np.unique(y))!=2: raise ValueError('Insufficient classes')
        model=LGBMClassifier(n_estimators=150,num_leaves=23,learning_rate=.05,
            min_child_samples=80,reg_lambda=5,n_jobs=6,random_state=2026,verbosity=-1,deterministic=True)
        model.fit(x,y); models[condition]=model
        calibration=[w for w in tune if w['condition']==condition]
        if not calibration: raise ValueError('No calibration windows')
        probabilities=[model.booster_.predict(w['x'],num_threads=6).reshape(w['future'].shape) for w in calibration]
        baseline=macro_iou(scores(calibration,[persistence(w) for w in calibration]))
        options=[]
        for mode in ['raw','smooth']:
            for threshold in [.15,.3,.45,.6]:
                prediction=[decode(p,threshold,mode,condition) for p in probabilities]
                score=macro_iou(scores(calibration,prediction))
                options.append((score,threshold,mode))
        best=max(options)
        selection[condition]=dict(use_model=best[0]>baseline,threshold=best[1],mode=best[2],
            calibration_IoU=best[0],baseline_IoU=baseline,fit_windows=len(subset),calibration_windows=len(calibration))
    all_rows=[]
    selected=[]
    for w in test:
        s=selection[w['condition']]
        prob=models[w['condition']].booster_.predict(w['x'],num_threads=6).reshape(w['future'].shape)
        selected.append(decode(prob,s['threshold'],s['mode'],w['condition']) if s['use_model'] else persistence(w))
    for name,pred in [('persistence',[persistence(w) for w in test]),('gbdt_selected',selected)]:
        report=scores(test,pred); report['model']=name; all_rows.append(report)
    if baseline_root is not None:
        # Held-out models only: final_models.pkl already saw January/February.
        with (baseline_root/'models.pkl').open('rb') as f: old_models=pickle.load(f)
        old_selection=json.loads((baseline_root/'selection.json').read_text())
        old_predictions=[]
        for w in test:
            network=pd.DataFrame({'free_speed_kmh':w['vf'],'capacity_vph':w['capacity']})
            x=window_features(w['speed'][:,:12],w['flow'][:,:12],network,w['origin'])
            s=old_selection[w['condition']]
            prob=old_models[w['condition']].booster_.predict(x,num_threads=6).reshape(w['future'].shape)
            old_predictions.append(decode(prob,s['threshold'],s['mode']) if s['use_model']
                                   else persistence({'speed':w['speed'][:,:12],'vf':w['vf']}))
        for name,pred in [('v3_same_windows',old_predictions),('v3_onset_constraint',
                          [constrain(p,w['condition']) for p,w in zip(old_predictions,test)])]:
            report=scores(test,pred); report['model']=name; all_rows.append(report)
    detail=pd.concat(all_rows,ignore_index=True)
    detail.to_csv(root/'metrics.csv',index=False)
    summary=summarize(detail,['model','month','threshold'])
    summary.to_csv(root/'summary.csv')
    selection['counts']=dict(fit=len(fit),calibration=len(tune),test=len(test))
    selection['aggregation']='equal panel and available condition; window mean within each group'
    selection['protocol']={
        'history':'13 slots T-60 through T inclusive; released masked observations fill history',
        'onset':'earliest daily origin; fit horizon six only; first five predictions zero'}
    (root/'selection.json').write_text(json.dumps(selection,indent=2))
    with (root/'models.pkl').open('wb') as f: pickle.dump(models,f)
    final_models={}
    for condition in ['onset','ongoing']:
        subset=[w for w in windows if w['condition']==condition]
        x=np.concatenate([w['x'][fitting_mask(w).ravel()] for w in subset])
        y=np.concatenate([(w['future']<=.6)[fitting_mask(w)] for w in subset])
        model=LGBMClassifier(**models[condition].get_params())
        model.fit(x,y); final_models[condition]=model
    with (root/'final_models.pkl').open('wb') as f: pickle.dump(final_models,f)
    print(json.dumps(selection,indent=2),flush=True); print(summary.to_string(),flush=True)


def build(release, root, output):
    with (root/'final_models.pkl').open('rb') as f: models=pickle.load(f)
    selection=json.loads((root/'selection.json').read_text())
    if output.exists(): raise FileExistsError(output)
    pieces=[]
    for pdir in sorted((release/'task2').iterdir()):
        if not pdir.is_dir(): continue
        panel=pdir.name
        topology=pd.read_csv(release/'corridors'/panel/'network/lwr_mainline_topology.csv').sort_values('order_index')
        ids=topology.mainline_link_id.tolist()
        network=pd.read_csv(release/'corridors'/panel/'network/links.csv').set_index('link_id').reindex(ids)
        for split in ['validation','private']:
            folder=pdir/split
            windows=pd.read_csv(folder/'window_index.csv')
            history=pd.read_parquet(folder/'window_history.parquet')
            template=pd.read_csv(folder/'sample_submission_queue.csv')
            mainline={partition_date(p):p for p in
                      (release/'corridors'/panel/split/'mainline_states_masked').rglob('*.parquet')}
            for row in windows.itertuples():
                frame=history[history.window_id.eq(row.window_id)]
                origin=pd.Timestamp(row.forecast_origin)
                released=pd.read_parquet(mainline[origin.strftime('%Y-%m-%d')])
                speed,flow=causal_history(frame,released,origin,ids)
                condition=row.condition.removeprefix('queue_')
                x=window_features(speed,flow,network,origin.hour*12+origin.minute//5)
                s=selection[condition]
                prob=models[condition].booster_.predict(x,num_threads=6).reshape(len(ids),6)
                pred=decode(prob,s['threshold'],s['mode'],condition) if s['use_model'] else persistence(
                    {'speed':speed,'vf':network.free_speed_kmh.to_numpy(),'condition':condition})
                out=template[template.window_id.eq(row.window_id)].copy()
                li=out.link_id.map({v:i for i,v in enumerate(ids)}).to_numpy(int)
                horizon=((pd.to_datetime(out.timestamp,utc=True)-origin).dt.total_seconds()/300).to_numpy(int)-1
                if not ((horizon>=0)&(horizon<6)).all(): raise ValueError('Bad horizon')
                out['queue_pred']=pred[li,horizon].astype(int); pieces.append(out)
    result=pd.concat(pieces,ignore_index=True)
    if result.duplicated(['window_id','timestamp','link_id']).any(): raise ValueError('Duplicate queue output')
    result.to_csv(output,index=False)
    print(f'Queue output: {len(result):,}',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--release-root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True); ap.add_argument('--stage',choices=['prepare','train','build'],required=True)
    ap.add_argument('--submission',type=Path)
    ap.add_argument('--baseline-root',type=Path)
    a=ap.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=='prepare': prepare(a.release_root,a.output)
    elif a.stage=='train': train(a.output,a.baseline_root)
    else: build(a.release_root,a.output,a.submission)
