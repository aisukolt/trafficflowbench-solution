"""Reproduce the public 0.86517 pipeline from its CC0 model assets.

Source: https://www.kaggle.com/code/anubisyy/catboost-lgbm-nnls-pipeline-top-50-0-86517
The downloaded asset directory supplies the original feature modules and model
checkpoints. Packaging and ODME reuse this repository's stricter implementations.
This script only writes local artifacts; it never submits to Kaggle.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solution.package_submission import package
from solution.task4_ridge import build_panel
from solution.verify_submission import verify


SOURCE_URL = (
    "https://www.kaggle.com/code/anubisyy/"
    "catboost-lgbm-nnls-pipeline-top-50-0-86517"
)
CHECKPOINTS = [
    "speed_d8.cbm", "speed_d10.cbm", "flow_d8.cbm", "flow_d10.cbm",
    "ongoing_lgb.txt", "onset_lgb.txt", "onset.cbm",
]


def onset_mask(probability: np.ndarray, threshold: float = 0.55) -> np.ndarray:
    """Threshold onset links and always retain the most likely link."""
    probability = np.asarray(probability, float)
    if probability.ndim != 1 or not len(probability) or not np.isfinite(probability).all():
        raise ValueError("Onset probabilities must be a non-empty finite vector")
    selected = probability >= threshold
    if not selected.any():
        selected[int(np.argmax(probability))] = True
    return selected


def verify_assets(asset_root: Path) -> dict:
    manifest = json.loads((asset_root / "manifest.json").read_text())
    if manifest.get("solution") != "v20" or manifest.get("public_score") != 0.86517:
        raise ValueError("Unexpected public asset manifest")
    for filename, expected in manifest["files"].items():
        actual = hashlib.sha256((asset_root / filename).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Asset checksum mismatch: {filename}")
    missing = [name for name in CHECKPOINTS if not (asset_root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing model checkpoints: {missing}")
    return manifest


def configure(release: Path, asset_root: Path, output: Path, threads: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        TFB_DATA_ROOT=str(release), TFB_OUTPUT_ROOT=str(output),
        TFB_THREADS=str(threads), OMP_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
    )
    sys.path.insert(0, str(asset_root))


def build_state(asset_root: Path) -> None:
    from state_inference import StatePredictor, predict_states

    predictor = StatePredictor(asset_root)
    predict_states(predictor)
    del predictor
    gc.collect()


def build_queue(release: Path, asset_root: Path, output: Path, threads: int) -> None:
    import lightgbm as lgb
    from catboost import CatBoostClassifier
    from queue_features import Panel, panel_names, HISTORY, HORIZON
    from queue_ongoing import Panel as OngoingPanel

    onset_lgb = lgb.Booster(model_file=str(asset_root / "onset_lgb.txt"))
    ongoing_lgb = lgb.Booster(model_file=str(asset_root / "ongoing_lgb.txt"))
    onset_cat = CatBoostClassifier()
    onset_cat.load_model(str(asset_root / "onset.cbm"))
    if onset_lgb.num_feature() != 83 or ongoing_lgb.num_feature() != 36:
        raise ValueError("Unexpected queue checkpoint feature count")

    pieces = []
    for split in ("validation", "private"):
        for panel_no, name in enumerate(panel_names()):
            panel, ongoing_panel = Panel(name, panel_no), OngoingPanel(name, panel_no)
            folder = release / "task2" / name / split
            windows = pd.read_csv(folder / "window_index.csv")
            history = pd.read_parquet(folder / "window_history.parquet")
            template = pd.read_csv(folder / "sample_submission_queue.csv", dtype={"link_id": str})
            predictions = []
            for window in windows.itertuples(index=False):
                origin = pd.Timestamp(window.forecast_origin)
                times = pd.date_range(
                    end=origin - pd.Timedelta(minutes=5), periods=HISTORY,
                    freq="5min", tz="UTC",
                ).strftime("%Y-%m-%dT%H:%M:%SZ")
                observed = history[history.window_id == window.window_id].copy()
                observed["link_id"] = observed.link_id.astype(str)
                if pd.to_datetime(observed.timestamp, utc=True).max() >= origin:
                    raise ValueError("Queue history contains data at/after forecast origin")

                def matrix(column: str) -> np.ndarray:
                    return observed.pivot(
                        index="timestamp", columns="link_id", values=column,
                    ).reindex(index=times, columns=panel.links).to_numpy(dtype=np.float32)

                speed, flow, eligible = [
                    matrix(column) for column in ("speed_kmh", "flow_vph", "is_score_eligible")
                ]
                if window.condition == "queue_onset":
                    features = panel.features(
                        speed, flow, eligible, origin, window.condition,
                    )[-len(panel.links):]
                    probability = 0.5 * (
                        onset_lgb.predict(features, num_threads=threads)
                        + onset_cat.predict_proba(features, thread_count=threads)[:, 1]
                    )
                    prediction = np.zeros((HORIZON, len(panel.links)), dtype=np.uint8)
                    prediction[-1] = onset_mask(probability)
                elif window.condition == "queue_ongoing":
                    observed_quality = np.nan_to_num(eligible, nan=0).astype(bool)
                    features = ongoing_panel.features(
                        speed, flow, observed_quality, origin, window.condition,
                    )
                    probability = ongoing_lgb.predict(features, num_threads=threads)
                    prediction = (probability >= 0.4000000000000001).reshape(
                        HORIZON, -1,
                    ).astype(np.uint8)
                else:
                    raise ValueError(f"Unknown queue condition: {window.condition}")

                stamps = [
                    (origin + pd.Timedelta(minutes=5 * step)).strftime("%Y-%m-%dT%H:%M:%SZ")
                    for step in range(1, HORIZON + 1)
                ]
                predictions.append(pd.DataFrame({
                    "window_id": window.window_id,
                    "timestamp": np.repeat(stamps, len(panel.links)),
                    "link_id": np.tile(panel.links, HORIZON),
                    "queue_pred": prediction.ravel(),
                }))
            keys = ["window_id", "timestamp", "link_id"]
            result = template[keys].merge(
                pd.concat(predictions, ignore_index=True), on=keys,
                how="left", validate="one_to_one",
            )
            if result.queue_pred.isna().any() or len(result) != len(template):
                raise ValueError(f"Incomplete queue predictions: {name}/{split}")
            pieces.append(result)
            print(f"Queue completed {name}/{split}", flush=True)

    queue = pd.concat(pieces, ignore_index=True)
    queue.to_csv(output / "queue.csv", index=False)
    print(f"Queue rows: {len(queue):,}; positives: {int(queue.queue_pred.sum()):,}", flush=True)


def build_odme(release: Path, output: Path) -> None:
    pieces, diagnostics = [], []
    for panel_dir in sorted((release / "task4").iterdir()):
        if not panel_dir.is_dir():
            continue
        for split in ("validation", "private"):
            frame, detail = build_panel(release, panel_dir.name, split)
            pieces.append(frame)
            diagnostics.append(detail)
            print(json.dumps(detail), flush=True)
    pd.concat(pieces, ignore_index=True).to_csv(output / "odme.csv", index=False)
    (output / "odme.diagnostics.json").write_text(json.dumps(diagnostics, indent=2))


def build_package(release: Path, output: Path, manifest: dict) -> None:
    submission = output.parent / "submission.csv"
    packed = package(
        output / "state.csv", output / "queue.csv", output / "odme.csv",
        release, submission,
    )
    readback = verify(submission, release / "sample_submission.csv")
    if packed["sha256"] != readback["sha256"]:
        raise ValueError("Submission checksum changed after serialization")
    versions = {}
    for name in ("numpy", "pandas", "scipy", "lightgbm", "catboost", "pyarrow"):
        versions[name] = importlib.metadata.version(name)
    report = {
        **readback, "source": SOURCE_URL, "license": "CC0-1.0",
        "source_recorded_public_score": manifest["public_score"],
        "versions": versions, "uploaded": False,
    }
    (output.parent / "run_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--stage", choices=("state", "queue", "odme", "package", "all"), default="all")
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.threads < 1:
        raise ValueError("threads must be positive")

    release, assets, root = map(
        lambda path: path.resolve(),
        (args.release_root, args.asset_root, args.artifact_root),
    )
    output = root / "predictions"
    manifest = verify_assets(assets)
    configure(release, assets, output, args.threads)
    stages = ("state", "queue", "odme", "package") if args.stage == "all" else (args.stage,)
    for stage in stages:
        if stage == "state":
            build_state(assets)
        elif stage == "queue":
            build_queue(release, assets, output, args.threads)
        elif stage == "odme":
            build_odme(release, output)
        else:
            build_package(release, output, manifest)
        print(f"Completed public-v20 stage: {stage}", flush=True)


if __name__ == "__main__":
    main()
