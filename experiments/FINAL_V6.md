# Final V6 public submission

The team reported a Kaggle **Public Leaderboard score of 0.86571** for the V6 submission. The earlier V20 reproduction scored **0.86518**; the improvement is **0.00053**. A final Private Leaderboard score has not been verified in this repository.

V6 reused V20 Task 1 states, Task 2 onset predictions, and Task 4 ODME outputs. It replaced Task 2 ongoing predictions with a newly trained 83-feature LightGBM model. The local selection set was February 1–14, 2031; the local surrogate test set was February 15–28, 2031. The selected ongoing model used weight 1 and threshold 0.5. In the held-out local surrogate, ongoing mean IoU rose from 0.765152 to 0.786906 across 150 windows. Those labels come from observed speed thresholds and are **not** the hidden Kaggle queue labels.

The packaged file contained **6,980,503** rows: 6,735,795 state, 174,000 queue, and 70,708 ODME. Relative to V20, 627 queue cells changed across 80 ongoing validation/private windows. Serialized readback, unique-key coverage, and task row counts passed. The file SHA-256 was `e972ac07360b67634823e7a1fbe46fd6dc701095956dfe8c3d1c279af5233725`; the ongoing model SHA-256 was `651461ff5d775311a69a15506fdbae4ffcef68d4719d6d792f8d98c3c4c21b84`.

The submission CSV, Kaggle release, and external public checkpoints are excluded from Git. Reproduce them with [`scripts/reproduce_v6.ps1`](../scripts/reproduce_v6.ps1). See [`TASK234_V1.md`](TASK234_V1.md) for the local screening design and limitations, and [`PUBLIC_V20_RESULTS.md`](PUBLIC_V20_RESULTS.md) for the attributed baseline.
