"""Compare ODME regularizers using train-count fit and perturbation stability."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from task4.build_task4_odme_artifacts import load_operator
from solution.task4_ridge import solve_ridge

METHODS=['ridge_0.005','ridge_0.05','ridge_0.5','ridge_5','weighted','kl','marginal','blend']


def problem(release,panel,split):
    path_ids,link_ids,operator,paths=load_operator(release/'corridors'/panel/'network')
    folder=release/'task4'/panel/split
    counts=pd.read_csv(folder/'synthetic_link_counts.csv').set_index('link_id')['count']
    prior=pd.read_csv(folder/'synthetic_weak_prior.csv').set_index('path_id').reindex(path_ids)
    measured=np.array([link in counts.index for link in link_ids])
    c=counts.reindex(np.array(link_ids)[measured]).to_numpy(float)
    return sparse.csr_matrix(operator[measured]),c,prior.path_flow.to_numpy(float),prior


def kl_solve(a,c,b):
    base=np.maximum(b,1e-6)
    lam=.05*max(float(np.median(base)),1.)
    def flows(y): return base*np.exp(np.clip(-(a.T@y)/lam,-50,50))
    def fun(y):
        f=flows(y)
        return .5*(y@y)+c@y+lam*f.sum(),y+c-a@f
    def hess(y): return np.eye(len(c))+(a.multiply(flows(y)/lam)@a.T).toarray()
    result=minimize(fun,np.zeros(len(c)),jac=True,hess=hess,method='trust-exact',
                    options={'gtol':1e-6,'maxiter':300})
    f=flows(result.x)
    gradient=a.T@(a@f-c)+lam*np.log(f/base)
    relative=np.max(abs(gradient))/max(1.,np.max(abs(a.T@c)))
    if not np.isfinite(f).all() or relative>1e-6: raise RuntimeError('KL did not converge')
    return f


def solve(a,c,b,prior,method):
    if method.startswith('ridge_'): return solve_ridge(a,c,b,float(method.split('_')[1]))[0]
    if method=='weighted':
        w=np.sqrt(np.clip(np.median(c)/np.maximum(c,1),.25,4))
        return solve_ridge(a.multiply(w[:,None]),c*w,b)[0]
    if method=='kl': return kl_solve(a,c,b)
    if method=='marginal':
        groups=[]
        for field in ['origin_zone','destination_zone']:
            for zone in sorted(prior[field].unique()): groups.append(prior[field].eq(zone).to_numpy(float))
        g=sparse.csr_matrix(np.array(groups))
        return solve_ridge(sparse.vstack([a,.1*g]),np.r_[c,.1*(g@b)],b)[0]
    if method=='blend': return .5*(solve_ridge(a,c,b)[0]+kl_solve(a,c,b))
    raise ValueError(method)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--release-root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True); a=ap.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    panels=sorted(p.name for p in (a.release_root/'task4').iterdir() if p.is_dir())
    rows=[]; rng=np.random.default_rng(2026)
    for panel in panels:
        operator,c,b,prior=problem(a.release_root,panel,'train')
        noises=[rng.normal(0,.01,len(c)) for _ in range(3)]
        for method in METHODS:
            try:
                f=solve(operator,c,b,prior,method)
                stability=[]
                for noise in noises:
                    noisy=solve(operator,np.maximum(0,c*(1+noise)),b,prior,method)
                    stability.append(float(abs(noisy-f).sum()/max(f.sum(),1)))
                rows.append(dict(panel=panel,method=method,status='ok',
                    link_error=float(abs(operator@f-c).sum()/c.sum()),
                    prior_deviation=float(abs(f-b).sum()/b.sum()),stability=float(np.mean(stability))))
            except RuntimeError as error:
                rows.append(dict(panel=panel,method=method,status=str(error)))
        pd.DataFrame(rows).to_csv(a.output/'train_ablation.csv',index=False)
        print('ODME ablation '+panel,flush=True)
    detail=pd.DataFrame(rows)
    summary=detail[detail.status.eq('ok')].groupby('method')[['link_error','prior_deviation','stability']].mean()
    baseline=summary.loc['ridge_0.05']
    accepted=[]
    for method,row in summary.iterrows():
        complete=int(((detail.method==method)&(detail.status=='ok')).sum())==len(panels)
        if complete and row.link_error<=baseline.link_error+1e-5 and row.stability<.8*baseline.stability:
            accepted.append(method)
    chosen=min(accepted,key=lambda x:summary.loc[x,'stability']) if accepted else 'ridge_0.05'
    summary.to_csv(a.output/'summary.csv')
    selection={'method':chosen,'gate':'all panels converged; link error <= baseline+1e-5; stability improves >=20%',
               'perturbations':3,'relative_count_noise_std':.01,'selection_split':'train','seed':2026}
    (a.output/'selection.json').write_text(json.dumps(selection,indent=2))
    frames=[]
    for panel in panels:
        for split in ['validation','private']:
            operator,c,b,prior=problem(a.release_root,panel,split)
            f=solve(operator,c,b,prior,chosen)
            frame=prior.reset_index(); frame['path_flow']=f; frames.append(frame)
    pd.concat(frames,ignore_index=True).to_csv(a.output/'odme.csv',index=False)
    print(summary.to_string(),flush=True); print(json.dumps(selection),flush=True)


if __name__=='__main__': main()
