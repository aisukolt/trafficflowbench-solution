"""Target-only physical corrections and low-rank screening; all metrics are proxies."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import lsmr
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solution.task1_interpolation import KEYS,CHANNELS,fit_profile,predict_frame,masked_files,partition_date
from task3.score_task3 import network_parameters


def fd_error(pred,params):
    v,q=pred.T
    k=q/np.maximum(v,1)
    kj=params.k_jam.to_numpy(); cap=params.capacity_vph.to_numpy(); vf=params.free_speed_kmh.to_numpy()
    crit=cap/vf; wave=cap/np.maximum(kj-crit,1e-6)
    fd=np.where(k<=crit,vf*k,wave*np.maximum(kj-k,0))
    return float(abs(q-fd).sum()/max(abs(q).sum(),1e-9))


def fd_project(pred,params,amount=.2):
    result=pred.copy()
    vf=params.free_speed_kmh.to_numpy(); cap=params.capacity_vph.to_numpy(); kj=params.k_jam.to_numpy()
    wave=cap/np.maximum(kj-cap/vf,1e-6)
    speed=np.minimum(pred[:,0],vf)
    allowed=np.minimum(cap,wave*kj/(1+wave/np.maximum(speed,1)))
    result[:,0]=(1-amount)*pred[:,0]+amount*speed
    result[:,1]=(1-amount)*pred[:,1]+amount*np.minimum(pred[:,1],allowed)
    return result


def conservation_system(frame,pred,target,pdir,ramp_path):
    field=frame[CHANNELS].to_numpy(float).copy(); field[target]=pred[target]
    times=pd.to_datetime(frame.timestamp,utc=True)
    slots=(times.dt.hour*12+times.dt.minute//5).to_numpy(int)
    position={(str(link),int(t)):i for i,(link,t) in enumerate(zip(frame.link_id,slots))}
    topology=pd.read_csv(pdir/'network/lwr_mainline_topology.csv').set_index('mainline_link_id')
    known=set(topology.index)
    ramps={}
    if ramp_path is not None:
        r=pd.read_parquet(ramp_path)
        rt=pd.to_datetime(r.timestamp,utc=True); rslot=(rt.dt.hour*12+rt.dt.minute//5).to_numpy(int)
        for row,slot in zip(r.itertuples(),rslot):
            if row.pct_observed>=75 and row.is_score_eligible and np.isfinite(row.flow_vph):
                ramps[(str(row.ramp_link_id),int(slot))]=float(row.flow_vph)
    rr,cc,vv,rhs,scales=[],[],[],[],[]
    cells={link:np.array([position.get((link,t),-1) for t in range(288)]) for link in known}
    for link,row in topology.iterrows():
        incoming=[x for x in str(row.incoming_link_ids).split(';') if x in known]
        outgoing=[x for x in str(row.outgoing_link_ids).split(';') if x in known]
        if not incoming or not outgoing: continue
        on=[] if pd.isna(row.on_ramp_link_ids) else str(row.on_ramp_link_ids).split(';')
        off=[] if pd.isna(row.off_ramp_link_ids) else str(row.off_ramp_link_ids).split(';')
        indices=np.column_stack([cells[link][:-1],cells[link][1:]]+[cells[x][:-1] for x in incoming+outgoing])
        valid=(indices>=0).all(axis=1)&np.isfinite(field[np.maximum(indices,0)]).all(axis=(1,2))
        net=np.zeros(287)
        for ramp,sign in [(r,1) for r in on]+[(r,-1) for r in off]:
            values=np.array([ramps.get((ramp,t),np.nan) for t in range(287)])
            valid &= np.isfinite(values); net+=sign*np.nan_to_num(values)
        idx=indices[valid]
        if not len(idx): continue
        coefficients=np.column_stack([-row.length_km/np.maximum(field[idx[:,0],0],1),
            row.length_km/np.maximum(field[idx[:,1],0],1)]+
            [np.full(len(idx),-1/12)]*len(incoming)+[np.full(len(idx),1/12)]*len(outgoing))
        offset=len(rhs)
        rr.extend(np.repeat(np.arange(offset,offset+len(idx)),idx.shape[1]).tolist())
        cc.extend(idx.ravel().tolist()); vv.extend(coefficients.ravel().tolist())
        rhs.extend((net[valid]/12).tolist()); scales.extend([max(float(row.capacity_vph)/12,1)]*len(idx))
    b=sparse.csr_matrix((vv,(rr,cc)),shape=(len(rhs),len(frame)))
    return b,np.array(rhs),np.array(scales),field


def conservation_project(b,rhs,scale,field,target,lanes,strength=.1):
    result=field.copy()
    if not len(rhs): return result
    idx=np.flatnonzero(target); units=600*lanes[idx]
    operator=b[:,idx].multiply(units).multiply((1/scale)[:,None]).tocsr()
    residual=(rhs-b@field[:,1])/scale
    # Only columns touched by valid transitions may contain otherwise-missing values.
    system=sparse.vstack([sparse.eye(len(idx)),np.sqrt(strength)*operator],format='csr')
    solution=lsmr(system,np.r_[np.zeros(len(idx)),np.sqrt(strength)*residual],atol=1e-6,btol=1e-6,maxiter=100)[0]
    change=np.clip(solution*units,-.05*np.maximum(field[idx,1],1),.05*np.maximum(field[idx,1],1))
    result[idx,1]=np.maximum(0,field[idx,1]+change)
    return result


def low_rank(frame,pred,profile):
    out=pred.copy(); li=frame.link_id.map(profile['index']).to_numpy(int)
    ts=pd.to_datetime(frame.timestamp,utc=True); t=(ts.dt.hour*12+ts.dt.minute//5).to_numpy(int)
    for channel in range(2):
        grid=np.zeros((len(profile['index']),288)); values=pred[:,channel].copy()
        known=frame[CHANNELS[channel]].notna().to_numpy() & frame.pct_observed.ge(75).to_numpy()
        values[known]=frame[CHANNELS[channel]].to_numpy()[known]
        if channel==1: values/=profile['lanes'][li]
        grid[li,t]=values
        with threadpool_limits(limits=2):
            u,s,v=np.linalg.svd(grid,full_matrices=False)
        approx=(u[:,:8]*s[:8])@v[:8]
        reconstructed=approx[li,t]
        if channel==1: reconstructed*=profile['lanes'][li]
        out[:,channel]=.8*pred[:,channel]+.2*reconstructed
    return np.maximum(out,0)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--release-root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True); a=ap.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for pdir in sorted((a.release_root/'corridors').iterdir()):
        if not pdir.is_dir(): continue
        panel=pdir.name; profile=fit_profile(pdir,'2030-10-01')
        params=network_parameters(pdir).set_index('link_id')
        truth_files={p.name:p for p in (pdir/'train/mainline_states').rglob('*.parquet')}
        ramps={p.name:p for p in (pdir/'train/ramp_states').rglob('*.parquet')}
        template=[]
        for chunk in pd.read_csv(a.release_root/'task1'/panel/'train/sample_submission_state.csv',usecols=KEYS,dtype=str,chunksize=200000):
            date=chunk.timestamp.str[:10]
            template.append(chunk[date.ge('2030-12-01') & date.str[-2:].isin(['01','08','15','22'])])
        template=pd.concat(template)
        wanted={date:pd.MultiIndex.from_frame(group[KEYS]) for date,group in template.groupby(template.timestamp.str[:10])}
        for path in masked_files(pdir,'train'):
            date=partition_date(path)
            if date not in wanted: continue
            frame=pd.read_parquet(path); base=predict_frame(frame,profile)['spatiotemporal']
            target=pd.MultiIndex.from_frame(frame[KEYS].astype(str)).isin(wanted[date])
            meta=params.reindex(frame.link_id); lanes=meta.lanes.to_numpy(float)
            b,rhs,scale,field=conservation_system(frame,base,target,pdir,ramps.get(path.name.replace('mainline','ramp')))
            candidates={'baseline':base,'fd':fd_project(base,meta),
                        'conservation':conservation_project(b,rhs,scale,field,target,lanes),'low_rank':low_rank(frame,base,profile)}
            truth=pd.read_parquet(truth_files[path.name]).set_index(KEYS[:3]).reindex(pd.MultiIndex.from_frame(frame[KEYS[:3]]))[CHANNELS].to_numpy(float)
            for method,pred in candidates.items():
                error=pred[target]-truth[target]; error[:,1]/=lanes[target]
                rmse=np.sqrt(np.mean(error**2,axis=0))
                complete=field.copy(); complete[target]=pred[target]
                residual=b@complete[:,1]-rhs
                rows.append(dict(panel=panel,date=date,month=date[:7],method=method,targets=int(target.sum()),
                    speed_sq=float((error[:,0]**2).sum()),flow_sq=float((error[:,1]**2).sum()),
                    fd_error=fd_error(pred[target],meta.iloc[np.flatnonzero(target)]),
                    conservation_proxy=float(np.mean(abs(residual)/scale)) if len(rhs) else np.nan,
                    valid_transitions=len(rhs),low_flow_share=float((pred[target,1]<50).mean()),
                    S_state=.54*max(0,1-rmse[0]/25)+.46*max(0,1-rmse[1]/600)))
        pd.DataFrame(rows).to_csv(a.output/'metrics.csv',index=False)
        print('Physics and rank-8 screening '+panel,flush=True)
    detail=pd.DataFrame(rows); summary=detail.groupby(['month','method'])[['S_state','fd_error','conservation_proxy']].mean()
    summary.to_csv(a.output/'summary.csv')
    calibration=summary.loc['2030-12']; base=calibration.loc['baseline']
    eligible=[]
    for method in ['fd','conservation']:
        candidate=calibration.loc[method]
        if (candidate.S_state>=base.S_state-.005 and candidate.fd_error<=base.fd_error and
            candidate.conservation_proxy<base.conservation_proxy): eligible.append(method)
    chosen=min(eligible,key=lambda m:calibration.loc[m,'conservation_proxy']) if eligible else 'baseline'
    report={'physics_method':chosen,'calibration_month':'2030-12','dates_per_month':['01','08','15','22'],
            'note':'Physics measures use inferred boundary flows and are not official S_physics',
            'low_rank_promoted':bool(calibration.loc['low_rank','S_state']>base.S_state)}
    (a.output/'selection.json').write_text(json.dumps(report,indent=2))
    print(summary.to_string(),flush=True); print(json.dumps(report),flush=True)


if __name__=='__main__': main()
