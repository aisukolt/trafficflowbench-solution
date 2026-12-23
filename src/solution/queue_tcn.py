"""Small temporal CNN screening after the GBDT pseudo-benchmark is established."""
import argparse
import json
import pickle
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solution.queue_learning import scores,decode,macro_iou,summarize,fitting_mask


class QueueTCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal=nn.Sequential(nn.Conv1d(4,24,3),nn.ReLU(),
            nn.Conv1d(24,24,3,dilation=2),nn.ReLU(),nn.AdaptiveAvgPool1d(1))
        self.head=nn.Sequential(nn.Linear(29,32),nn.ReLU(),nn.Linear(32,6))

    def forward(self,sequence,context):
        return self.head(torch.cat([self.temporal(sequence).squeeze(-1),context],dim=1))


def tensors(window):
    x=window['x'][::6]
    history_slots=window['speed'].shape[1]
    raw=np.stack([x[:,:history_slots],x[:,history_slots:2*history_slots]],axis=1)
    valid=np.isfinite(raw)
    sequence=np.concatenate([np.nan_to_num(raw,nan=0.),valid.astype(float)],axis=1).astype('float32')
    context=x[:,-6:-1].copy(); context[:,1]/=120; context[:,2]/=10000
    return torch.from_numpy(sequence),torch.from_numpy(np.nan_to_num(context,nan=0.))


def probabilities(model,windows,device):
    result=[]; model.eval()
    with torch.no_grad():
        for window in windows:
            sequence,context=tensors(window)
            result.append(model(sequence.to(device),context.to(device)).sigmoid().cpu().numpy())
    return result


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--queue-root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True); a=ap.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(2026); np.random.seed(2026); torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True,warn_only=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    windows=[]
    for path in sorted(a.queue_root.glob('D*.pkl')):
        with path.open('rb') as f: windows.extend(pickle.load(f))
    fit=[w for w in windows if w['date']<'2030-12-01']
    tune=[w for w in windows if '2030-12-01'<=w['date']<'2031-01-01']
    test=[w for w in windows if w['date']>='2031-01-01']
    reference=json.loads((a.queue_root/'selection.json').read_text())
    detail=[]; decisions={}
    for condition in ['onset','ongoing']:
        subset=[w for w in fit if w['condition']==condition]
        seq,context=zip(*(tensors(w) for w in subset))
        labels=torch.from_numpy(np.concatenate([(w['future']<=.6).astype('float32') for w in subset]))
        valid=torch.from_numpy(np.concatenate([fitting_mask(w) for w in subset]))
        dataset=TensorDataset(torch.cat(seq),torch.cat(context),labels,valid)
        loader=DataLoader(dataset,batch_size=512,shuffle=True,generator=torch.Generator().manual_seed(2026))
        model=QueueTCN().to(device); optimizer=torch.optim.Adam(model.parameters(),lr=.002)
        for epoch in range(6):
            model.train(); losses=[]
            for sequence,ctx,y,mask in loader:
                sequence,ctx,y,mask=[v.to(device) for v in [sequence,ctx,y,mask]]
                optimizer.zero_grad()
                loss=nn.functional.binary_cross_entropy_with_logits(model(sequence,ctx),y,reduction='none')
                loss=(loss*mask).sum()/mask.sum().clamp(min=1)
                loss.backward(); optimizer.step(); losses.append(float(loss.detach().cpu()))
            print(f'TCN {condition} epoch {epoch+1}: loss={np.mean(losses):.4f}',flush=True)
        calibration=[w for w in tune if w['condition']==condition]
        prob=probabilities(model,calibration,device)
        candidates=[]
        for threshold in [.1,.2,.35,.5,.65]:
            for mode in ['raw','smooth']:
                value=macro_iou(scores(calibration,[decode(p,threshold,mode,condition) for p in prob]))
                candidates.append((value,threshold,mode))
        best=max(candidates)
        decisions[condition]=dict(calibration_IoU=best[0],threshold=best[1],mode=best[2],
            gbm_calibration_IoU=reference[condition]['calibration_IoU'],
            eligible=best[0]>reference[condition]['calibration_IoU']+.02)
        selected_test=[w for w in test if w['condition']==condition]
        predictions=[decode(p,best[1],best[2],condition) for p in probabilities(model,selected_test,device)]
        detail.append(scores(selected_test,predictions))
        torch.save(model.cpu().state_dict(),a.output/(condition+'.pt'))
    import pandas as pd
    results=pd.concat(detail,ignore_index=True); results.to_csv(a.output/'metrics.csv',index=False)
    summary=summarize(results,['month','threshold'])
    summary.to_csv(a.output/'summary.csv')
    decisions['device']=str(device); decisions['epochs']=6; decisions['seed']=2026
    (a.output/'selection.json').write_text(json.dumps(decisions,indent=2))
    print(json.dumps(decisions,indent=2),flush=True); print(summary.to_string(),flush=True)


if __name__=='__main__': main()
