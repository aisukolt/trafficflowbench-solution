# GRIN state pilot (local only)

## Predeclared scope

This is an architecture screening experiment, not a Kaggle submission run. The
existing Public LB 0.86518 submission and all its model checkpoints are retained.
Queue and ODME are unchanged. No automatic submission or full-release prediction
is included in the pilot runner.

- Official architecture: https://github.com/Graph-Machine-Learning-Group/grin
- Pinned revision: `4a28afbb092600b6e6abeeabaaf67e87dbd1ed6e`.
- Official source is an external checkout, not vendored or modified in this repo.
- Pilot panels: `D12_I405_S` (44 links) and `D7_I210_W` (81 links), from different corridor families.
- Hardware: NVIDIA RTX 3050 Laptop, 6 GiB VRAM.
- Model: official GRINet; speed and flow/lane channels, hidden size 32,
  feed-forward size 32, node embedding 8, graph order 2, decoder order 1.
- Inputs: observed speed/flow, missingness mask, time-of-day/day-of-week sine and
  cosine, and eligibility indicator. The graph uses released directed mainline
  connectivity plus consecutive measured locations ordered by public milepost,
  without self-loops. This augmentation bridges absent detector neighbors; it
  is a modeling assumption, not a claim of direct physical link connectivity.
- Context: 24 five-minute steps; inference keeps the central 12 steps of
  overlapping windows. Context does not cross the selection/test boundary.

## Training and evaluation

Training values and normalization come only from June 2030 through January
2031. Random training windows stay within a day. Artificial masks hide eligible
cells at probabilities 0.2, 0.3 or 0.5. Natural missing values never become
training targets. Normalized inputs/targets are clipped to [-8, 8]. The bounded
pilot uses squared reconstruction loss on artificial holes and auxiliary GRIN
prediction losses on eligible observations; this is an adapted training recipe,
not a reproduction of the paper's benchmark result.

Checkpoint and blend selection use February 1--14, 2031. Testing uses February
15--28 only after the checkpoint and blend are frozen. Evaluation uses all
released Task 1 target keys in those periods, official masked input, speed RMSE
and flow/lane RMSE, and the state-score formula with equal regime weighting.

Published CatBoost checkpoints previously used February for model selection.
Consequently, this comparison favors an already-selected CatBoost baseline and
is not a pristine unseen-data estimate. It cannot establish the Public LB or
the hidden physics score. Both methods are evaluated on identical target keys.

The predeclared GRIN blend-weight grid is 0, 0.1, 0.25, 0.5, 0.75, 1; ties keep
CatBoost. The pilot passes its screening gate only if the selected blend improves
the two-panel test macro score and does not worsen either panel. Passing this
gate permits broader validation, not automatic promotion to submission.

## Run

Install `requirements-grin.txt` into the existing CUDA-capable Python environment.
Clone the official source into an external artifact directory and check out the
pinned revision. Run from the solution worktree:

```powershell
rtk py -3.14 -B src/solution/grin_pilot.py --release-root D:\TrafficFlowBench\release\kaggle_public --asset-root D:\TrafficFlowBench\artifacts\public-assets-v20 --grin-root D:\TrafficFlowBench\artifacts\grin-source --output D:\TrafficFlowBench\artifacts\competition-solution\grin-pilot-v2 --panel D12_I405_S --panel D7_I210_W --epochs 20 --steps 64 --batch-size 16
```

The runner refuses to overwrite an existing output directory. Each panel saves
its best checkpoint, training history, normalization/data manifest, selection
grid, target keys and compressed holdout predictions. The combined report saves
measured runtime, peak PyTorch CUDA allocation, score details and source hash.
The memory number does not include other applications or CatBoost's allocator.

If an execution ends unexpectedly, the same command with `--resume` preserves
completed panels and continues incomplete panels. New checkpoints include the
optimizer, scheduler and random states and are replaced atomically each epoch.
Only locally generated, trusted training checkpoints should be resumed.

During this pilot, the first panel completed and the second process ended after
epoch 2; the original execution's console was no longer available, so its exact
termination cause is unconfirmed. Its original checkpoint contained model
weights only. The second panel therefore continued with a recorded weights-only
warm restart and a fresh optimizer. It is not bitwise-equivalent to uninterrupted
training. The first panel's checkpoint, blend decision and results are unchanged.
See `resume_note.json` and the persistent stdout/stderr logs in the artifact run.

## Results

Completed 11 October 2026. Both panels ran 20 epochs (64 batches per epoch,
batch size 16); two trained checkpoints and keyed holdout predictions are saved
under `D:/TrafficFlowBench/artifacts/competition-solution/grin-pilot-v2`.
These are **local Task 1 scores**, not Public LB scores.

| Panel / aggregation | CatBoost | GRIN alone | Selected blend | GRIN weight |
| --- | ---: | ---: | ---: | ---: |
| D12_I405_S | 0.944648 | 0.928854 | 0.944648 | 0% |
| D7_I210_W | 0.933547 | 0.920733 | 0.933723 | 10% |
| Two-family pilot macro | 0.939097 | 0.924793 | 0.939185 | Per panel |

The predeclared screening gate passed, but the gain is only **0.00008785**.
GRIN alone is worse on both panels. The result supports a small complementary
effect on one panel, not replacing CatBoost or claiming Public LB >0.90.
`promote: true` in the runner report means only that this pilot's state-score
screening gate passed; it does not authorize production or Kaggle submission.

Independent float64 recomputation from saved predictions confirmed the scores
within 3e-7; differences are accumulation precision. There are 146,081 test
targets across the two panels. A paired 2,000-replicate day bootstrap within
each panel/regime gave a 95% macro-gain interval of approximately
`[0.00000524, 0.00015192]`, with 98.5% positive draws. This interval is conditional
on these two panels, selected weights and one training seed; it does not cover
new corridors, months, hyperparameter-selection bias or the hidden physics score.

Recorded training/validation time is approximately 931.8 seconds (15.5 minutes),
excluding the aborted run, data preparation, interruption and some pre-resume
validation overhead. Peak PyTorch CUDA allocation in the resumed session was
484.5 MiB; a total-device snapshot during training was about 957 MiB.

All 28 repository tests passed after training. Checks include hidden-target input
invariance, non-overlapping time splits, graph connectivity across detector gaps,
selection ties preserving CatBoost and inference context staying inside its split.

**Decision:** retain the existing 0.86518 Public LB submission unchanged. No
Kaggle call or submission was made, and no full-release GRIN submission was
generated. Broader validation across additional panels and a physical-consistency
check are required before treating this tiny pilot gain as a deployable improvement.

A separate tiny smoke run verifies execution only and must not be used as
model-quality evidence.

The initial full run (`grin-pilot-v1`) was stopped before test evaluation after
inspection showed only 10 direct sensor-to-sensor edges on its 44-node panel.
The augmented graph was chosen from metadata, not from test-score comparisons.
