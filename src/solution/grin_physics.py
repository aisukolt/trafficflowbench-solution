"""Audit frozen GRIN pilot predictions: FD component and conservation proxies.

No fitting or postprocessing: keep pilot blend weights frozen. Reconstruct the
scoring field from train truth at non-target cells, as the official scorer does.
This evaluator-only truth is never given to any prediction method.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solution.physics_ablation import conservation_system
from solution.task1_interpolation import KEYS, CHANNELS, partition_date
from task3.score_task3 import network_parameters


def fd_terms(prediction, params):
    v,q = np.asarray(prediction,float).T
    lanes = params.lanes.to_numpy(float).clip(1)
    vf = params.free_speed_kmh.to_numpy(float)
    cap = params.capacity_vph.to_numpy(float)/lanes
    crit = params.critical_density.to_numpy(float)/lanes
    jam = params.k_jam.to_numpy(float)/lanes
    q = q/lanes
    density = q/np.maximum(v,1)
    fd = np.where(density <= crit, vf*density,
                  cap/np.maximum(jam-crit,1e-9)*np.maximum(jam-density,0))
    if not np.isfinite(fd).all():
        raise ValueError("Invalid FD inputs")
    return float(np.abs(q-fd).sum()),float(np.abs(q).sum())


def summarize(rows):
    detail = pd.DataFrame(rows)
    result = []
    for keys,g in detail.groupby(["panel","split","method","regime"]):
        low_share = g.low_flow.sum()/g.targets.sum()
        result.append(dict(zip(["panel","split","method","regime"],keys)) | {
            "S_FD":max(0.,1-g.fd_numerator.sum()/max(g.fd_denominator.sum(),1e-9)) if low_share <= .2 else 0.,
            "S_state":.54*max(0.,1-np.sqrt(g.speed_sq.sum()/g.targets.sum())/25)
                      +.46*max(0.,1-np.sqrt(g.flow_sq.sum()/g.targets.sum())/600),
            "density_relative_error":g.density_error.sum()/max(g.density_truth.sum(),1e-9),
            "conservation_proxy":g.conservation_error.sum()/g.transitions.sum() if g.transitions.sum() else None,
            "valid_transitions":int(g.transitions.sum()),"low_flow_share":float(low_share),
            "targets":int(g.targets.sum())})
    return pd.DataFrame(result)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release-root",type=Path,required=True)
    ap.add_argument("--pilot-root",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args(); args.output.mkdir(parents=True,exist_ok=False)
    pilot=json.loads((args.pilot_root/"run_report.json").read_text())
    rows=[]
    for panel_result in pilot["panels"]:
        name=panel_result["panel"]; folder=args.pilot_root/name
        keys=pd.read_csv(folder/"target_keys.csv",dtype={"station_id":str,"link_id":str})
        pdir=args.release_root/"corridors"/name
        params=network_parameters(pdir).set_index("link_id")
        detector_lanes=pd.read_csv(pdir/"network/fd_parameters.csv",dtype={"link_id":str}).drop_duplicates("link_id").set_index("link_id").lanes
        paths={partition_date(p):p for p in (pdir/"train/mainline_states").rglob("*.parquet")}
        ramps={partition_date(p):p for p in (pdir/"train/ramp_states").rglob("*.parquet")}
        for split in ("selection","test"):
            subset=keys.loc[(keys.timestamp.str[:10] < "2031-02-15") == (split == "selection")].reset_index(drop=True)
            with np.load(folder/f"{split}_predictions.npz",allow_pickle=False) as data:
                truth=data["truth"].astype(float)
                cat=data["catboost"].astype(float); grin=data["grin"].astype(float)
                if len(subset)!=len(truth) or not np.array_equal(data["regimes"],subset.mask_regime):
                    raise ValueError("Prediction/key alignment failed")
                weight=panel_result["grin_weight"]
                predictions={"catboost":cat,"grin":grin,"blend":(1-weight)*cat+weight*grin}
            for date,day in subset.groupby(subset.timestamp.str[:10]):
                frame=pd.read_parquet(paths[date])
                for key in KEYS[:3]: frame[key]=frame[key].astype(str)
                frame=frame.loc[frame.is_score_eligible.astype(bool)].copy().reset_index(drop=True)
                target_index=pd.MultiIndex.from_frame(day[KEYS[:3]])
                index=pd.MultiIndex.from_frame(frame[KEYS[:3]])
                locations=index.get_indexer(target_index)
                if (locations<0).any() or not index.is_unique:
                    raise ValueError("Invalid target locations")
                target=np.zeros(len(frame),bool); target[locations]=True
                meta=params.reindex(frame.link_id)
                # Pilot stores per-detector-lane flow; FD lanes can be link-averaged.
                lanes=detector_lanes.reindex(frame.link_id).to_numpy(float)[locations]
                original=frame[CHANNELS].to_numpy(float)
                np.testing.assert_allclose(original[locations]/np.c_[np.ones(len(lanes)),lanes],truth[day.index],rtol=1e-5,atol=1e-3)
                regimes=day.mask_regime.unique()
                if len(regimes)!=1: raise ValueError("Expected one regime per day")
                for method,prediction in predictions.items():
                    field=original.copy()
                    field[locations]=prediction[day.index]*np.c_[np.ones(len(lanes)),lanes]
                    finite=np.isfinite(field).all(axis=1)
                    num,den=fd_terms(field[finite],meta.iloc[np.flatnonzero(finite)])
                    b,rhs,scale,_=conservation_system(frame,field,target,pdir,ramps.get(date))
                    residual=np.abs(b@field[:,1]-rhs)/scale if len(rhs) else np.array([])
                    errors=prediction[day.index]-truth[day.index]
                    density=field[locations,1]/np.maximum(field[locations,0],1)
                    true_density=original[locations,1]/np.maximum(original[locations,0],1)
                    rows.append({"panel":name,"split":split,"date":date,"regime":str(regimes[0]),"method":method,
                                 "fd_numerator":num,"fd_denominator":den,"targets":len(day),
                                 "speed_sq":float(np.square(errors[:,0]).sum()),"flow_sq":float(np.square(errors[:,1]).sum()),
                                 "low_flow":int((field[locations,1]<50).sum()),
                                 "density_error":float(np.abs(density-true_density).sum()),"density_truth":float(np.abs(true_density).sum()),
                                 "conservation_error":float(residual.sum()),"transitions":len(rhs)})
        print("Physics audit complete: "+name,flush=True)
    pd.DataFrame(rows).to_csv(args.output/"daily_metrics.csv",index=False)
    summary=summarize(rows); summary.to_csv(args.output/"panel_regimes.csv",index=False)
    macro=summary.groupby(["split","method"])[["S_state","S_FD","density_relative_error","conservation_proxy"]].mean()
    macro.to_csv(args.output/"summary.csv")
    test=macro.loc["test"].replace({np.nan:None}).to_dict(orient="index")
    report={"status":"complete","submitted":False,"panels":len(pilot["panels"]),"test":test,
            "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "official_S_physics":None,"production_changed":False,
            "limitations":["Two pilot panels, not the full competition.",
                            "FD uses the official formula on reconstructed train scoring fields.",
                            "Conservation uses observed topology, not hidden organizer boundary flows.",
                            "Density error is diagnostic, not an official score component.",
                            "February previously influenced published CatBoost selection."]}
    (args.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__": main()
