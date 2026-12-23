# Task 2–4 follow-up: local screening

Run finished on 11 October 2026; results independently verified on 12 October.
Artifact root: `D:/TrafficFlowBench/artifacts/competition-solution/task234-v1`.
No Kaggle submission was made. The current submitted baseline remains Public LB
**0.86518**, with its original submission file unchanged.

## Task 2: queue retraining

Two LightGBM classifiers were trained using the published 83-feature spatial and
temporal feature builder. This expands the ongoing classifier from the published
36-feature baseline. Training uses June 2030–January 2031, with equal total panel
weight and equal window weight within each panel. Only the 12 observations
strictly before the forecast origin are model inputs. The origin and future
observations are used only to construct surrogate windows and labels.

Onset windows have no eligible positive during the first five future horizons;
only the sixth horizon is trained and predicted. Ongoing uses all six horizons.
All eight Task 2 panels are represented in selection and test for both conditions.
The two D12 I405 panels are excluded by the published Task 2 panel list.

Early stopping and a fixed probability-blend/threshold grid use February 1–14.
The selected configuration is frozen before evaluating February 15–28. The
published baseline had already used February for selection, so this is not a
pristine unseen-data comparison. Window labels use observed speed thresholds,
not the organizer's hidden queue state.

| Condition | Training rows | Selection windows | Test windows | Baseline test IoU | Selected test IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Onset | 303,688 | 124 | 110 | 0.917898 | 0.917898 |
| Ongoing | 2,497,790 | 159 | 150 | 0.765152 | 0.786906 |
| Equal condition/panel mean | — | 283 | 260 | 0.841525 | 0.852402 |

Onset retains the published ensemble, threshold 0.55; the newly trained onset
model is saved but not selected. Ongoing selects the new classifier alone,
threshold 0.50. Selected tree counts are 910 for the rejected onset model and
995 for ongoing. Both saved models reload successfully with 83 input features.
Total preparation, training and evaluation time: 371.7 seconds (6.2 minutes).

Ongoing improves seven of eight panels. D7_I10_E drops from 0.794504 to 0.781008;
the per-panel decisions were not retuned after observing test results. The macro
gain is 0.021754. A paired 2,000-replicate bootstrap resampling whole days within
each fixed panel gives a 95% gain interval [0.006867, 0.036510], with 99.85%
positive draws. This is conditional on these panels, surrogate labels, one seed
and the frozen selection; it does not quantify Public LB uncertainty.

**Decision:** ongoing passes the first local screen and is a candidate for broader
validation. No production model or submission is replaced. Another time holdout
and queue-label sensitivity checks remain before promotion, consistent with the
workflow's two-scheme validation gate. Do not interpret 0.852402 as Public LB.

Artifacts: `queue/report.json`, `queue/*_selection.json`, `queue/*.txt`,
`queue/window_manifest.csv`, `queue/holdout_windows.csv`, and `queue/coverage.csv`.
Date-parsing warnings were non-fatal; all windows passed causal-history checks.

## Task 3: physical consistency of the frozen GRIN blend

The existing two-panel GRIN pilot was audited without retraining, retuning blend
weights or applying new postprocessing. Scoring fields retain train observations
at non-target cells and replace only published Task 1 targets. This mirrors the
official scoring reconstruction; non-target train truth is evaluator-only and
never passed into model inference. Per-lane FD parameters come from the official
`network_parameters` helper. Stored pilot flow units are converted using the same
detector lanes as its original feature builder.

| February 15–28, two-panel macro | CatBoost | Frozen blend | GRIN alone |
| --- | ---: | ---: | ---: |
| S_state, float64 recomputation | 0.939097 | 0.939185 | 0.924793 |
| FD component, S_FD | 0.988324 | 0.988328 | 0.987361 |
| Target density relative error, lower better | 0.031268 | 0.031167 | 0.043075 |
| Capacity-normalized conservation proxy, lower better | 0.029201 | 0.029216 | 0.030536 |

Each method covers 146,081 test targets and 5,795 locally observable conservation
transitions. No panel/regime exceeds the low-flow guard; all target shares below
50 vph are zero. FD improves very slightly, but the conservation proxy worsens
slightly. This is mixed evidence, not a confirmed Task 3 improvement.

**Decision:** retain production CatBoost. The official full S_physics remains
unknown because organizer boundary flows are hidden. The conservation diagnostic
is not the official LWR score; missing transitions are never counted as perfect.
The audit covers only two panels. Full-panel/generalization evidence is still
needed before promoting GRIN.

The first audit invocation failed before producing metrics because daily state
files do not contain a `lanes` column. The runner was corrected to use the original
pilot's FD metadata lookup; alignment with saved target truth is asserted. The
successful run is `physics-v2/`, not the empty failed `physics/` directory.

## Task 4: nested held-out link-count evaluation

Six alternatives were evaluated on all ten panels: nonnegative ridge with lambda
0.005, 0.05, 0.5 and 5, count-weighted ridge, and KL regularization. Identical link
incidence equations are assigned to the same fold to avoid trivial duplicate-row
leakage. Fold 4 is reserved entirely for testing. Four-fold selection uses only
folds 0–3; reserved test counts never enter selection fits. Released weak priors
and path incidence remain fixed. All 240 selection solves converged.

| Metric, lower better | Baseline ridge 0.05 | Selected ridge 0.005 |
| --- | ---: | ---: |
| Inner-CV count relative error | 0.039272 | 0.039246 |
| Reserved-link test relative error | 0.025708 | 0.025679 |
| Full-count fit relative error | 0.00006512 | 0.00000654 |
| Path-flow sensitivity to 1% count noise | 0.041236 | 0.041421 |

Held-out count error improves only 0.115% relative, below the predeclared 5% gate.
The better in-sample count fit alone is not evidence of better OD/path recovery;
stability is slightly worse. Runtime: 54.9 seconds.

**Decision:** keep ridge 0.05. No ODME predictions were replaced. Hidden OD/path
truth is unavailable, so these figures do not establish S_ODME. Test results,
fold coverage and the selection decision are saved under `odme/`.

## Verification and reproduction

All **34 tests passed**. Independent aggregation from saved queue window IoUs
matches the report within 1e-12. Manifest checks confirm unique panel/condition/
origin keys and non-overlapping train, selection and test dates. Both saved queue
models reload with finite predictions. All three runner source hashes match their
run reports. The baseline submission SHA-256 remains:

`a15232fe32e11f27884ce7113632cce0f4798eba9a20583bf005bfab38a970d0`

Run from the solution worktree, using fresh output directories:

```powershell
rtk py -3.14 -B src/solution/queue_v6.py --release-root D:/TrafficFlowBench/release/kaggle_public --asset-root D:/TrafficFlowBench/artifacts/public-assets-v20 --output D:/TrafficFlowBench/artifacts/competition-solution/task234-new/queue
rtk py -3.14 -B src/solution/grin_physics.py --release-root D:/TrafficFlowBench/release/kaggle_public --pilot-root D:/TrafficFlowBench/artifacts/competition-solution/grin-pilot-v2 --output D:/TrafficFlowBench/artifacts/competition-solution/task234-new/physics
rtk py -3.14 -B src/solution/odme_holdout.py --release-root D:/TrafficFlowBench/release/kaggle_public --output D:/TrafficFlowBench/artifacts/competition-solution/task234-new/odme
rtk py -3.14 -B -m pytest tests -q -p no:cacheprovider
```

These runners perform local screening only. They do not call Kaggle, generate a
new complete submission or automatically promote candidates.
