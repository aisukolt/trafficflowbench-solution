# TrafficFlowBench competition solution

Reproducible experiments for the [2026 IEEE Big Data Cup TrafficFlowBench competition](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench). The best **reported Public Leaderboard score is 0.86571** for a four-task submission. This is the public validation score reported by the team; a final Private Leaderboard score is not recorded here.

## What this repository contains

| Task | Selected approach | Status |
| --- | --- | --- |
| 1: traffic state | Published CatBoost residual ensemble | Reproduced from credited public checkpoints |
| 2: queue | Published onset ensemble; retrained 83-feature LightGBM for ongoing queues | New ongoing model selected by a local holdout |
| 3: physics | Derived from Task 1 states | Alternative GRIN and projection methods screened locally; not promoted |
| 4: ODME | Nonnegative ridge solver, regularization 0.05 | Kept after nested held-out count evaluation |

The final V6 pipeline changes the ongoing queue predictions only. It retains the published state and onset models and the existing ODME solution. The submitted CSV had **6,980,503 rows**; its SHA-256 is `e972ac07360b67634823e7a1fbe46fd6dc701095956dfe8c3d1c279af5233725`. The earlier V20 reproduction scored **0.86518** Public LB. The V6 score improved by **0.00053**. Local surrogate scores are not official Kaggle scores.

## Attribution

- The benchmark schemas, evaluator, and original project structure come from the [organizers' MIT-licensed repository](https://github.com/jacky850/trafficflowbench-public). Its original README is preserved in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md); see [LICENSE](LICENSE) for its license.
- The CatBoost checkpoints, LightGBM baseline checkpoints, and feature modules come from [Anubisyy's public notebook](https://www.kaggle.com/code/anubisyy/catboost-lgbm-nnls-pipeline-top-50-0-86517) and [CC0 public assets](https://www.kaggle.com/datasets/anubisyy/trafficflowbench-086517-public-assets). We did not train those CatBoost checkpoints. `src/solution/run_public_v20.py` verifies the downloaded asset manifest before use.
- Kaggle competition data, pretrained checkpoints, and generated submissions are not stored in this repository. Obtain the competition data and public assets from their original sources, subject to their terms.

## Reproduce

Requirements: Python 3.14, enough disk space for the Kaggle release and generated predictions, and the packages in [requirements-advanced.txt](requirements-advanced.txt). Download and extract the competition release and public V20 assets separately. The asset directory must contain `manifest.json` and the checkpoint files named in `run_public_v20.py`.

```powershell
py -3.14 -m pip install -r requirements-advanced.txt
./scripts/reproduce_v6.ps1 -ReleaseRoot 'D:/path/to/kaggle_public' -AssetRoot 'D:/path/to/public-assets-v20' -OutputRoot 'D:/path/to/new-run'
```

The script builds the V20 baseline, trains and screens the queue candidate, then writes `new-run/final-v6/submission.csv`. It checks that the local selection chooses the frozen V6 configuration before packaging. Use a **new** output directory for each run. It does not submit to Kaggle. For more context, see [experiments/FINAL_V6.md](experiments/FINAL_V6.md), [experiments/TASK234_V1.md](experiments/TASK234_V1.md), and [WORKFLOW.md](WORKFLOW.md). The [data audit](docs/research/TRAFFICFLOWBENCH_DATA_AUDIT.md) and [methods research](docs/research/TRAFFICFLOWBENCH_METHODS_RESEARCH.md) document the release and model choices.

Run the code checks with `py -3.14 -m pytest tests -q -p no:cacheprovider`.

## Project contributions

- Audited the full competition release and built strict CSV coverage, row-count, key, and checksum verification.
- Implemented causal Task 2 history checks and retrained an 83-feature ongoing queue model with a February selection/test split.
- Compared Task 1, Task 3, and Task 4 alternatives on local holdouts, including negative results, instead of claiming a gain from training fit alone.
- Integrated the credited public models with the queue revision and the nonnegative ridge ODME solver into one four-task submission workflow.
- Logged provenance, experimental decisions, limitations, and reproducibility checks in `experiments/` and `tests/`.

The repository documents a competition project with AI-assisted implementation. Any personal contribution claim should reflect the work the author actually directed and reviewed.
