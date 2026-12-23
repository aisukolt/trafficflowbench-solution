"""Package frozen queue-v6 ongoing predictions with unchanged V20 components."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solution.run_public_v20 import configure, verify_assets
from solution.package_submission import package
from solution.verify_submission import verify

KEYS=["window_id","timestamp","link_id"]


def replace_ongoing(baseline, replacement):
    old=baseline.set_index(KEYS,verify_integrity=True)
    new=replacement.set_index(KEYS,verify_integrity=True)
    if not new.index.isin(old.index).all() or not np.isin(new.queue_pred,[0,1]).all():
        raise ValueError("Unknown keys or invalid queue predictions")
    result=old.copy()
    changed=int((old.loc[new.index,"queue_pred"]!=new.queue_pred).sum())
    result.loc[new.index,"queue_pred"]=new.queue_pred
    pd.testing.assert_frame_equal(result.loc[~result.index.isin(new.index)],old.loc[~old.index.isin(new.index)])
    return result.reset_index(),changed


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("release-root","asset-root","baseline-root","candidate-root","output"):
        ap.add_argument("--"+name,type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    report=json.loads((args.candidate_root/"report.json").read_text())
    selected=report["conditions"]["queue_ongoing"]["chosen"]
    if report["status"]!="complete" or selected["weight"]!=1. or selected["threshold"]!=.5:
        raise ValueError("Unexpected frozen candidate configuration")
    if report["conditions"]["queue_onset"]["chosen"]["weight"]!=0.:
        raise ValueError("This revision must preserve onset")
    verify_assets(args.asset_root)
    configure(args.release_root,args.asset_root,args.output,4)
    from queue_features import Panel,panel_names,HISTORY,HORIZON
    model_path=args.candidate_root/"queue_ongoing.txt"
    model=lgb.Booster(model_file=str(model_path))
    if model.num_feature()!=83: raise ValueError("Unexpected model feature count")
    pieces=[]; window_count=0
    for split in ("validation","private"):
        for pi,name in enumerate(panel_names()):
            panel=Panel(name,pi); folder=args.release_root/"task2"/name/split
            windows=pd.read_csv(folder/"window_index.csv")
            history=pd.read_parquet(folder/"window_history.parquet")
            template=pd.read_csv(folder/"sample_submission_queue.csv",dtype={"link_id":str})
            predictions=[]
            for window in windows.loc[windows.condition.eq("queue_ongoing")].itertuples(index=False):
                origin=pd.Timestamp(window.forecast_origin)
                times=pd.date_range(end=origin-pd.Timedelta(minutes=5),periods=HISTORY,freq="5min",tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
                observed=history.loc[history.window_id.eq(window.window_id)].copy()
                observed.link_id=observed.link_id.astype(str)
                if observed.empty or pd.to_datetime(observed.timestamp,utc=True).max()>=origin:
                    raise ValueError("Invalid causal window history")
                arrays=[observed.pivot(index="timestamp",columns="link_id",values=column).reindex(index=times,columns=panel.links).to_numpy(np.float32)
                        for column in ("speed_kmh","flow_vph","is_score_eligible")]
                speed,flow,eligible=arrays
                eligible=np.nan_to_num(eligible,nan=0).astype(bool)
                features=panel.features(speed,flow,eligible,origin,window.condition)
                prob=model.predict(features,num_threads=4)
                if not np.isfinite(prob).all(): raise ValueError("Nonfinite probability")
                prediction=(prob>=selected["threshold"]).astype(np.uint8)
                stamps=[(origin+pd.Timedelta(minutes=5*i)).strftime("%Y-%m-%dT%H:%M:%SZ") for i in range(1,HORIZON+1)]
                predictions.append(pd.DataFrame({"window_id":window.window_id,"timestamp":np.repeat(stamps,len(panel.links)),
                                                 "link_id":np.tile(panel.links,HORIZON),"queue_pred":prediction}))
                window_count+=1
            predicted=pd.concat(predictions,ignore_index=True)
            wanted=template.loc[template.window_id.isin(windows.loc[windows.condition.eq("queue_ongoing"),"window_id"]),KEYS]
            result=wanted.merge(predicted,on=KEYS,how="left",validate="one_to_one")
            if result.queue_pred.isna().any() or len(result)!=len(predicted): raise ValueError("Incomplete ongoing predictions")
            pieces.append(result)
            print("Ongoing completed: "+name+"/"+split,flush=True)
    previous=args.baseline_root/"predictions"
    old_queue=pd.read_csv(previous/"queue.csv",dtype={"link_id":str})
    queue,changed=replace_ongoing(old_queue,pd.concat(pieces,ignore_index=True))
    queue.to_csv(args.output/"queue.csv",index=False)
    packed=package(previous/"state.csv",args.output/"queue.csv",previous/"odme.csv",args.release_root,args.output/"submission.csv")
    checked=verify(args.output/"submission.csv",args.release_root/"sample_submission.csv")
    if checked["sha256"]!=packed["sha256"]: raise ValueError("Serialization mismatch")
    audit={**checked,"ongoing_windows":window_count,"changed_queue_cells":changed,"onset_unchanged":True,
           "unchanged_components":["state","onset","odme"],"threshold":selected["threshold"],
           "model_sha256":hashlib.sha256(model_path.read_bytes()).hexdigest(),
           "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"uploaded":False,
           "description":"V20 state+onset+ODME unchanged; queue ongoing LGBM83 Jun-Jan, Feb1-14 selection, threshold 0.50."}
    (args.output/"run_report.json").write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2),flush=True)


if __name__=="__main__": main()
