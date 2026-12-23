# Public V20 reproduction

## Scope and attribution

This experiment reproduces the public Anubisyy pipeline using its published CC0-1.0 feature code and pretrained checkpoints. It is not a newly trained, original model and is not evidence of a score above 0.90.

- Notebook: https://www.kaggle.com/code/anubisyy/catboost-lgbm-nnls-pipeline-top-50-0-86517
- Assets: https://www.kaggle.com/datasets/anubisyy/trafficflowbench-086517-public-assets
- Source historical Public LB: 0.86517; this is not automatically our reproduced score.
- Runner: `src/solution/run_public_v20.py`.
- Artifact directory: `D:/TrafficFlowBench/artifacts/competition-solution/public-v20`.

## What changed from our V4

- State: four published CatBoost residual models, equal depth-8/depth-10 blend per target, 94 features including quality-aware temporal context.
- Queue: published 36-feature ongoing LightGBM, threshold 0.4000000000000001; 83-feature onset LightGBM/CatBoost equal blend, threshold 0.55, single-link fallback at T+30 only.
- ODME: retained our exact nonnegative ridge solver with regularization 0.05 and the correct split-specific counts/prior. Predictions are numerically identical to V4.
- Packaging: retained strict key coverage, task row counts, finite-value checks, and serialized readback verification.

Comparison to V4 predictions, not accuracy against hidden labels:

| Quantity | Difference |
| --- | ---: |
| State speed prediction RMSE | 1.5495086253 km/h |
| State flow prediction RMSE | 103.540310845 vehicles/h |
| Queue prediction disagreement | 2.88850575% |
| Queue positives, V4 / V20 | 11006 / 10362 |
| ODME maximum absolute difference | 0 |

## Validation and provenance

- Submission rows: 6,980,503 (state 6,735,795; queue 174,000; ODME 70,708).
- SHA-256: `a15232fe32e11f27884ce7113632cce0f4798eba9a20583bf005bfab38a970d0`.
- Asset manifest checksums and expected queue feature counts verified.
- Queue history is restricted to released pre-origin history; onset positives occur only at T+30.
- Serialized submission readback passed. Acceptance by Kaggle does not independently certify every competition rule.
- Runtime dependencies and verification details are stored in `run_report.json` beside the submission.
- Our V4 Public LB is 0.78797, submission 57056445, confirmed by Kaggle API.
- All 23 repository tests passed in 9.15 seconds after reproduction.
- V20 upload succeeded: submission 57062214, 2026-10-11 04:31:00.927 UTC. Kaggle reported three submissions remaining that day.
- Kaggle evaluation completed with Public LB **0.86518**, a gain of **0.07721** over V4. This essentially matches the source's historical 0.86517; it does not achieve the >0.90 target.
- Runner SHA-256: `c8caaca85069ba7ecba1cdf1a396b172c4e4a3989dbe256f3317d453b3f3c87a`; Git state `c88cddf+dirty`.
- Public leaderboard snapshot before evaluation: first 0.92406; 50th 0.87381. The source's historical top-50 rank is no longer current.

## Limits and next decision

Existing local queue IoU uses surrogate labels, not official hidden queue labels. ODME count fit is only the link-count component, not the complete ODME score. The hidden physics score is also unavailable locally. Therefore local component metrics cannot establish a composite Public LB above 0.90.

The fixed reproduction has now been measured once. Further candidates should be selected on a common held-out split, not through arbitrary public-leaderboard threshold tuning. A notebook titled “0.90+ target” inspected during this work actually reported 0.85460; its title is not evidence for adopting its postprocessing.
