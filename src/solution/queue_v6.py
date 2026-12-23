"""Local queue retraining screen against the frozen public V20 checkpoints.

Only observed speed-threshold surrogate labels are available. This is not an
official S_queue evaluator. No Kaggle access or submission is implemented.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solution.run_public_v20 import configure, verify_assets, onset_mask

CONDITIONS = ("queue_onset", "queue_ongoing")
SEED = 20261012


def history_slice(times, speed, flow, eligible, origin):
    if origin < 12 or len(times) != len(speed):
        raise ValueError("Invalid causal history")
    stamps = pd.to_datetime(times[origin-12:origin], utc=True)
    boundary = pd.Timestamp(times[origin])
    if not (stamps < boundary).all() or not (np.diff(stamps.asi8) == 300_000_000_000).all():
        raise ValueError("History must contain 12 contiguous pre-origin observations")
    return speed[origin-12:origin], flow[origin-12:origin], eligible[origin-12:origin]


def queue_binary(probability, condition, threshold):
    probability = np.asarray(probability)
    if probability.ndim != 2 or probability.shape[0] != 6 or not np.isfinite(probability).all():
        raise ValueError("Expected finite six-horizon probabilities")
    if condition == "queue_onset":
        output = np.zeros_like(probability, bool)
        output[-1] = onset_mask(probability[-1], threshold)
        return output
    if condition != "queue_ongoing":
        raise ValueError(condition)
    return probability >= threshold


def window_iou(truth, predicted, eligible):
    truth, predicted = truth & eligible, predicted & eligible
    union = (truth | predicted).sum()
    return float((truth & predicted).sum()/union) if union else 1.


def aggregate(rows):
    frame = pd.DataFrame(rows)
    by_panel = frame.groupby("panel").iou.mean()
    return float(by_panel.mean()), {str(k): float(v) for k,v in by_panel.items()}


def baseline_models(assets):
    onset_lgb = lgb.Booster(model_file=str(assets/"onset_lgb.txt"))
    ongoing = lgb.Booster(model_file=str(assets/"ongoing_lgb.txt"))
    onset_cat = CatBoostClassifier()
    onset_cat.load_model(str(assets/"onset.cbm"))
    return onset_lgb, onset_cat, ongoing


def collect(release, output, baseline):
    from queue_features import Panel, panel_names, candidate_origins, choose_origins
    from queue_ongoing import Panel as OldPanel
    x_parts = {c: [] for c in CONDITIONS}
    y_parts = {c: [] for c in CONDITIONS}
    weight_parts = {c: [] for c in CONDITIONS}
    panel_parts = {c: [] for c in CONDITIONS}
    windows = []
    counts = []
    for pi, name in enumerate(panel_names()):
        panel, old = Panel(name, pi), OldPanel(name, pi)
        for file in sorted((release/"corridors"/name/"train"/"mainline_states").rglob("*.parquet")):
            times, speed, flow, eligible = panel.train_day(file)
            date = times[0][:10]
            if date >= "2031-03-01":
                raise ValueError("Unexpected training month")
            candidates = candidate_origins(panel, times, speed, eligible)
            # Keep the first onset of each contiguous candidate run: event at T+30.
            onset_set = set(candidates["queue_onset"])
            choices = [("queue_onset", t) for t in candidates["queue_onset"] if t-1 not in onset_set]
            choices += [(c,t) for c,t in choose_origins(candidates, name, date) if c == "queue_ongoing"]
            for condition, t in choices:
                v,q,e = history_slice(times, speed, flow, eligible, t)
                origin = pd.Timestamp(times[t])
                truth = (speed[t+1:t+7] <= panel.cut) & np.isfinite(speed[t+1:t+7])
                valid = eligible[t+1:t+7] & np.isfinite(speed[t+1:t+7])
                if condition == "queue_onset" and (truth[:-1] & valid[:-1]).any():
                    continue  # Proxy onset must match the released T+30 contract.
                if valid.mean() < .6 or not (truth & valid).any():
                    continue
                X = panel.features(v,q,e,origin,condition)
                if X.shape != (6*len(panel.links), 83):
                    raise ValueError("Unexpected queue feature layout")
                selected = valid.ravel().copy()
                if condition == "queue_onset":
                    selected[:-len(panel.links)] = False
                if date < "2031-02-01":
                    x_parts[condition].append(X[selected])
                    y_parts[condition].append(truth.ravel()[selected].astype(np.uint8))
                    weight_parts[condition].append(np.full(selected.sum(), 1/selected.sum(), np.float32))
                    panel_parts[condition].append(np.full(selected.sum(), pi, np.uint8))
                else:
                    if condition == "queue_onset":
                        p = .5*(baseline[0].predict(X[-len(panel.links):], num_threads=4)
                                + baseline[1].predict_proba(X[-len(panel.links):], thread_count=4)[:,1])
                        probability = np.zeros_like(truth, float)
                        probability[-1] = p
                    else:
                        oldX = old.features(v,q,e,origin,condition)
                        probability = baseline[2].predict(oldX, num_threads=4).reshape(truth.shape)
                    windows.append({"panel": name, "date": date, "origin": times[t],
                                    "condition": condition, "X": X, "truth": truth, "eligible": valid,
                                    "baseline": probability,
                                    "split": "selection" if date < "2031-02-15" else "test"})
                counts.append({"panel": name, "date": date, "condition": condition,
                               "origin": times[t], "rows": int(selected.sum()),
                               "split": "train" if date < "2031-02-01" else
                               ("selection" if date < "2031-02-15" else "test")})
        print(f"Prepared {name}; train rows="+str({c:sum(map(len,y_parts[c])) for c in CONDITIONS}), flush=True)
        pd.DataFrame(counts).to_csv(output/"window_manifest.csv", index=False)
    bundles = {}
    for condition in CONDITIONS:
        X = np.concatenate(x_parts.pop(condition))
        y = np.concatenate(y_parts.pop(condition))
        weights = np.concatenate(weight_parts.pop(condition))
        codes = np.concatenate(panel_parts.pop(condition))
        # Equal total panel weight and equal window weight within each panel.
        for code in np.unique(codes):
            weights[codes == code] /= weights[codes == code].sum()
        weights *= len(weights)/weights.sum()
        bundles[condition] = (X,y,weights)
    return bundles, windows, pd.DataFrame(counts)


def evaluate(windows, weight, threshold, candidate=True):
    rows = []
    for w in windows:
        p = (1-weight)*w["baseline"] + weight*w["candidate"] if candidate else w["baseline"]
        pred = queue_binary(p,w["condition"],threshold)
        rows.append({"panel":w["panel"],"condition":w["condition"],"date":w["date"],
                     "origin":w["origin"],"iou":window_iou(w["truth"],pred,w["eligible"])})
    value, panels = aggregate(rows)
    return value, panels, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release-root",type=Path,required=True)
    ap.add_argument("--asset-root",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    verify_assets(args.asset_root)
    configure(args.release_root, args.asset_root, args.output, 4)
    start = time.perf_counter()
    report = {"status":"running","submitted":False,"metric":"surrogate_queue_IoU",
              "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "limitations":["Observed threshold labels differ from hidden queue truth.",
                              "Published baseline was previously selected on February.",
                              "Macro scores average available panels; missing groups are reported, never silently filled."],
              "conditions":{}}
    path = args.output/"report.json"
    path.write_text(json.dumps(report,indent=2))
    bundles, windows, manifest = collect(args.release_root,args.output,baseline_models(args.asset_root))
    all_rows = []
    for condition in CONDITIONS:
        X,y,weights = bundles.pop(condition)
        selection = [w for w in windows if w["condition"] == condition and w["split"] == "selection"]
        test = [w for w in windows if w["condition"] == condition and w["split"] == "test"]
        chunks, labels, val_weights = [], [], []
        for w in selection:
            valid = w["eligible"].ravel().copy()
            if condition == "queue_onset": valid[:-w["truth"].shape[1]] = False
            chunks.append(w["X"][valid]); labels.append(w["truth"].ravel()[valid])
            val_weights.append(np.full(valid.sum(),1/valid.sum()))
        train_data = lgb.Dataset(X,label=y,weight=weights)
        val_data = lgb.Dataset(np.concatenate(chunks),label=np.concatenate(labels),weight=np.concatenate(val_weights))
        params = {"objective":"binary","metric":"binary_logloss","learning_rate":.04,
                  "num_leaves":31,"min_data_in_leaf":150,"lambda_l2":10.,
                  "feature_fraction":.9,"bagging_fraction":.9,"bagging_freq":1,
                  "num_threads":4,"verbosity":-1,"seed":SEED,"deterministic":True,"force_col_wise":True}
        model = lgb.train(params,train_data,num_boost_round=1000,valid_sets=[val_data],
                          callbacks=[lgb.early_stopping(80),lgb.log_evaluation(100)])
        model.save_model(str(args.output/f"{condition}.txt"))
        train_rows, positive_rate = len(y), float(y.mean())
        del X,y,weights,train_data,val_data,chunks,labels,val_weights
        gc.collect()
        for w in selection+test:
            w["candidate"] = model.predict(w["X"],num_threads=4).reshape(w["truth"].shape)
        base_threshold = .55 if condition == "queue_onset" else .4000000000000001
        trials = []
        # The unchanged baseline is first, preserving it on score ties.
        options = [(0.,base_threshold)]
        options += [(w,t) for w in (.25,.5,1.) for t in (.35,.4,.45,.5,.55,.6)]
        for weight, threshold in options:
            value,_,_ = evaluate(selection,weight,threshold)
            trials.append({"weight":weight,"threshold":threshold,"selection_iou":value})
        chosen = max(trials,key=lambda r:r["selection_iou"])
        (args.output/f"{condition}_selection.json").write_text(json.dumps({"chosen":chosen,"trials":trials},indent=2))
        result = {"train_rows":train_rows,"positive_rate":positive_rate,"best_iteration":model.best_iteration,
                  "selection_windows":len(selection),"test_windows":len(test),"chosen":chosen}
        for split, subset in (("selection",selection),("test",test)):
            before, base_panels, before_rows = evaluate(subset,0.,base_threshold)
            after, candidate_panels, after_rows = evaluate(subset,chosen["weight"],chosen["threshold"])
            result[split] = {"baseline":before,"candidate":after,"baseline_panels":base_panels,
                             "candidate_panels":candidate_panels,"covered_panels":len(base_panels)}
            for method, rows in (("baseline",before_rows),("candidate",after_rows)):
                all_rows.extend({**r,"split":split,"method":method} for r in rows)
        result["screen_passed"] = result["test"]["candidate"] > result["test"]["baseline"]
        report["conditions"][condition] = result
        path.write_text(json.dumps(report,indent=2))
        print(json.dumps({condition:result}),flush=True)
    pd.DataFrame(all_rows).to_csv(args.output/"holdout_windows.csv",index=False)
    coverage = manifest.groupby(["split","panel","condition"]).size()
    coverage.to_csv(args.output/"coverage.csv")
    report["status"] = "complete"
    report["seconds"] = time.perf_counter()-start
    report["full_submission_generated"] = False
    report["test_macro_available_groups"] = {m:float(np.mean([c["test"][m] for c in report["conditions"].values()]))
                                             for m in ("baseline","candidate")}
    path.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k != "conditions"},indent=2),flush=True)


if __name__ == "__main__":
    main()
