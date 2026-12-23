"""Package a verified Task 2 revision with unchanged Task 1/4 predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solution.package_submission import package
from solution.run_pipeline import provenance
from solution.verify_submission import verify


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ['release-root','previous-root','artifact-root']:
        ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    root=a.artifact_root.resolve(); previous=a.previous_root.resolve()
    queue=root/'queue-v4'; output=root/'submission.csv'
    if output.exists(): raise FileExistsError(output)
    provenance(root,'queue-refresh-package')
    windows=pd.concat([pd.read_csv(p) for p in (a.release_root/'task2').glob('*/*/window_index.csv')
                       if p.parent.name in ['validation','private']],ignore_index=True)
    predictions=pd.read_csv(queue/'queue_final.csv')
    audit=predictions.merge(windows[['window_id','condition','forecast_origin']],
                            on='window_id',validate='many_to_one',how='left')
    if audit.condition.isna().any(): raise ValueError('Unknown queue window')
    audit['step']=((pd.to_datetime(audit.timestamp,utc=True)-
                    pd.to_datetime(audit.forecast_origin,utc=True)).dt.total_seconds()/300)
    if not audit.step.isin(range(1,7)).all(): raise ValueError('Invalid forecast horizon')
    forbidden=audit.condition.eq('queue_onset')&audit.step.lt(6)
    if audit.loc[forbidden,'queue_pred'].ne(0).any():
        raise ValueError('Onset predicts queue before T+30')
    audit.groupby(['condition','step']).queue_pred.agg(['size','sum']).to_csv(root/'queue_horizons.csv')
    state=previous/'ensemble/state.csv'; odme=previous/'odme/odme.csv'
    packed=package(state,queue/'queue_final.csv',odme,a.release_root,output)
    readback=verify(output,a.release_root/'sample_submission.csv')
    if packed['sha256']!=readback['sha256']: raise ValueError('Checksum mismatch')
    (root/'submission.readback.json').write_text(json.dumps(readback,indent=2))
    paths=[state,odme,queue/'queue_final.csv',queue/'final_models.pkl',queue/'models.pkl',
           queue/'selection.json',queue/'summary.csv']
    hashes={}
    for path in paths:
        with path.open('rb') as handle: hashes[str(path)]=hashlib.file_digest(handle,'sha256').hexdigest()
    manifest={'sha256':hashes,'submission_sha256':readback['sha256'],
              'unchanged_tasks':['state','odme'],'onset_early_positive_count':0,
              'seed':2026,'uploaded':False}
    (root/'active_artifacts.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2),flush=True)


if __name__=='__main__': main()
