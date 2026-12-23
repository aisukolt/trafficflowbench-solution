"""Nested link-count holdout screen; never estimates hidden OD/path truth."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solution.odme_ablation import problem, solve

BASELINE = "ridge_0.05"
METHODS = [BASELINE, "ridge_0.005", "ridge_0.5", "ridge_5", "weighted", "kl"]


def grouped_folds(operator, seed=20261011):
    """Identical incidence equations must never straddle training and holdout."""
    operator = sparse.csr_matrix(operator, copy=True)
    operator.sum_duplicates(); operator.eliminate_zeros(); operator.sort_indices()
    keys = []
    for i in range(operator.shape[0]):
        row = operator.getrow(i)
        keys.append((tuple(row.indices), tuple(row.data)))
    groups = sorted(set(keys))
    if len(groups) < 5:
        raise ValueError("At least five distinct link equations required")
    order = np.random.default_rng(seed).permutation(len(groups))
    assignment = {groups[g]: int(j % 5) for j, g in enumerate(order)}
    return np.array([assignment[k] for k in keys])


def relative_error(pred, truth):
    if not np.isfinite(pred).all() or np.any(pred < 0) or np.abs(truth).sum() <= 0:
        raise ValueError("Invalid count prediction/normalizer")
    return float(np.abs(pred-truth).sum()/np.abs(truth).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    panels = sorted(p.name for p in (args.release_root/"task4").iterdir() if p.is_dir())
    rows, coverage, problems = [], [], {}
    with threadpool_limits(limits=2):
        for panel in panels:
            a, c, b, prior = problem(args.release_root, panel, "train")
            folds = grouped_folds(a)
            problems[panel] = a, c, b, prior, folds
            for fold in range(5):
                coverage.append({"panel":panel,"fold":fold,"rows":int((folds == fold).sum()),
                                 "role":"test" if fold == 4 else "selection"})
            for method in METHODS:
                for fold in range(4):
                    train, valid = (folds != fold) & (folds != 4), folds == fold
                    try:
                        f = solve(a[train], c[train], b, prior, method)
                        rows.append({"panel":panel,"method":method,"fold":fold,"status":"ok",
                                     "error":relative_error(a[valid]@f, c[valid])})
                    except RuntimeError as error:
                        rows.append({"panel":panel,"method":method,"fold":fold,"status":str(error)})
            pd.DataFrame(rows).to_csv(args.output/"selection_folds.csv", index=False)
            print("Selection complete: "+panel, flush=True)
        detail = pd.DataFrame(rows)
        complete = [m for m in METHODS if ((detail.method == m) & (detail.status == "ok")).sum() == 4*len(panels)]
        if BASELINE not in complete:
            raise RuntimeError("Baseline did not converge on every selection fold")
        selection = detail[detail.method.isin(complete)].groupby("method").error.mean().to_dict()
        chosen = min(complete, key=lambda m: selection[m])
        frozen = {"method":chosen,"selection_error":selection,
                  "split":"Group fold 4 never used by selection fits; folds 0-3 inner CV.",
                  "gate":"Test count error improves >=5%, stability no worse than 20%, full-fit count error <= baseline+1e-5."}
        (args.output/"selection.json").write_text(json.dumps(frozen, indent=2))
        pd.DataFrame(coverage).to_csv(args.output/"coverage.csv", index=False)
        tests = []
        for panel, (a,c,b,prior,folds) in problems.items():
            noises = np.random.default_rng(20261011).normal(0,.01,(3,len(c)))
            for method in dict.fromkeys([BASELINE, chosen]):
                f = solve(a[folds != 4],c[folds != 4],b,prior,method)
                full = solve(a,c,b,prior,method)
                stability = [float(np.abs(solve(a,np.maximum(0,c*(1+n)),b,prior,method)-full).sum()/max(full.sum(),1))
                             for n in noises]
                tests.append({"panel":panel,"method":method,
                              "heldout_count_error":relative_error(a[folds == 4]@f,c[folds == 4]),
                              "full_fit_count_error":relative_error(a@full,c),
                              "stability":float(np.mean(stability)),
                              "prior_deviation":float(np.abs(full-b).sum()/max(b.sum(),1))})
            print("Test complete: "+panel, flush=True)
    test = pd.DataFrame(tests)
    test.to_csv(args.output/"test_panels.csv",index=False)
    means = test.groupby("method").mean(numeric_only=True).to_dict(orient="index")
    base, candidate = means[BASELINE], means[chosen]
    passed = (chosen != BASELINE and candidate["heldout_count_error"] <= .95*base["heldout_count_error"]
              and candidate["stability"] <= 1.2*base["stability"]
              and candidate["full_fit_count_error"] <= base["full_fit_count_error"]+1e-5)
    report = {"status":"complete","submitted":False,"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "panels":len(panels),"selected":chosen,"test":means,"screen_passed":passed,
              "production_method":BASELINE,"seconds":time.perf_counter()-started,
              "limitations":["Only released training counts and weak priors used.",
                              "Held-out link-count error is not S_ODME: OD/path truth is unavailable.",
                              "No production predictions changed or submission generated."]}
    (args.output/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    main()
