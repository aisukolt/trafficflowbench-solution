"""Historical profile and masked-only interpolation with explicit fitting cutoff."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE / "src"))
from task1.baseline_task1_historical_mean import masked_files, slot_values

KEYS = ["timestamp", "station_id", "link_id", "mask_regime"]
CHANNELS = ["speed_kmh", "flow_vph"]
COLUMNS = ["panel", *KEYS, *CHANNELS]


def interpolate_axis(values: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    if axis not in (0, 1):
        raise ValueError("axis must be 0 or 1")
    source = values if axis == 1 else values.T
    filled = np.zeros_like(source, dtype=float)
    distance = np.full_like(source, np.inf, dtype=float)
    positions = np.arange(source.shape[1])
    for i, row in enumerate(source):
        known = np.flatnonzero(np.isfinite(row))
        if not len(known):
            continue
        filled[i] = np.interp(positions, known, row[known])
        right = np.searchsorted(known, positions)
        distance[i] = np.minimum(
            abs(positions - known[np.clip(right - 1, 0, len(known) - 1)]),
            abs(positions - known[np.clip(right, 0, len(known) - 1)]),
        )
    return (filled, distance) if axis == 1 else (filled.T, distance.T)


def interpolate_residuals(residuals: np.ndarray, spatial_strength: float = 0.35) -> np.ndarray:
    temporal, td = interpolate_axis(residuals, 1)
    spatial, sd = interpolate_axis(residuals, 0)
    tw, sw = np.exp(-td / 6.0), spatial_strength * np.exp(-sd / 3.0)
    return np.divide(tw * temporal + sw * spatial, tw + sw,
                     out=np.zeros_like(residuals), where=(tw + sw) > 0)


def partition_date(path: Path) -> str:
    return path.stem.removeprefix("synthetic_mainline_").replace("_", "-")


def fit_profile(panel_dir: Path, before: str | None = None) -> dict:
    topology = pd.read_csv(panel_dir / "network/lwr_mainline_topology.csv",
                           dtype={"mainline_link_id": str}).sort_values("order_index")
    ids = topology.mainline_link_id.tolist()
    if len(ids) != len(set(ids)) or topology.order_index.duplicated().any():
        raise ValueError("Topology must define one order per link")
    links = pd.read_csv(panel_dir / "network/links.csv", dtype={"link_id": str}).set_index("link_id")
    lanes = links.reindex(ids).lanes.to_numpy(float)
    if not np.isfinite(lanes).all() or (lanes < 1).any():
        raise ValueError("Missing/invalid lane counts")
    index = {link: i for i, link in enumerate(ids)}
    sums = np.zeros((len(ids), 7 * 288, 2))
    counts = np.zeros((len(ids), 7 * 288), dtype=np.int32)
    paths = sorted((panel_dir / "train/mainline_states").glob("**/*.parquet"))
    paths = [p for p in paths if before is None or partition_date(p) < before]
    if not paths:
        raise ValueError("No fitting partitions before cutoff")
    for path in paths:
        frame = pd.read_parquet(path, columns=["timestamp", "link_id", "pct_observed", *CHANNELS])
        li = frame.link_id.map(index)
        if li.isna().any():
            raise ValueError("Link absent from topology")
        li = li.to_numpy(int)
        weekday, tod = slot_values(frame)
        slot = weekday * 288 + tod
        values = frame[CHANNELS].to_numpy(float)
        values[:, 1] /= lanes[li]
        valid = frame.pct_observed.ge(75).to_numpy() & np.isfinite(values).all(axis=1)
        np.add.at(sums, (li[valid], slot[valid]), values[valid])
        np.add.at(counts, (li[valid], slot[valid]), 1)
    if (counts.sum(axis=1) == 0).any():
        raise ValueError("Link without fitting observations")
    fallback = sums.sum(axis=1) / counts.sum(axis=1)[:, None]
    mean = np.divide(sums, counts[:, :, None], out=np.zeros_like(sums), where=counts[:, :, None] > 0)
    mean = np.where(counts[:, :, None] > 0, mean, fallback[:, None, :])
    return {"index": index, "lanes": lanes, "mean": mean,
            "fit_before": before, "fit_days": len(paths), "fit_last": max(map(partition_date, paths))}


def predict_frame(frame: pd.DataFrame, profile: dict) -> dict[str, np.ndarray]:
    """Consumes only masked observations; outputs flow in total veh/h."""
    mapped = frame.link_id.astype(str).map(profile["index"])
    if mapped.isna().any():
        raise ValueError("Unknown prediction link")
    li = mapped.to_numpy(int)
    weekday, tod = slot_values(frame)
    if frame.timestamp.astype(str).str[:10].nunique() != 1:
        raise ValueError("Prediction requires one daily partition")
    if pd.MultiIndex.from_arrays([li, tod]).has_duplicates:
        raise ValueError("Duplicate link-time cells")
    base = profile["mean"][li, weekday * 288 + tod].copy()
    obs = frame[CHANNELS].to_numpy(float).copy()
    obs[:, 1] /= profile["lanes"][li]
    obs[frame.pct_observed.to_numpy() < 75] = np.nan
    output = {"historical": base.copy(), "temporal": base.copy(), "spatiotemporal": base.copy()}
    for channel in range(2):
        residuals = np.full((len(profile["index"]), 288), np.nan)
        residuals[li, tod] = obs[:, channel] - base[:, channel]
        for name, strength in [("temporal", 0.0), ("spatiotemporal", 0.35)]:
            output[name][:, channel] += interpolate_residuals(residuals, strength)[li, tod]
    for prediction in output.values():
        prediction[:, 0] = np.clip(prediction[:, 0], 0, 160)
        prediction[:, 1] = np.maximum(prediction[:, 1], 0) * profile["lanes"][li]
        if not np.isfinite(prediction).all():
            raise ValueError("Non-finite prediction")
    return output


def template_index(release: Path, panel: str, split: str) -> pd.MultiIndex:
    template = pd.read_csv(release / "task1" / panel / split / "sample_submission_state.csv",
                           usecols=KEYS, dtype=str)
    index = pd.MultiIndex.from_frame(template[KEYS])
    if index.has_duplicates:
        raise ValueError("Duplicate template keys")
    return index


def build_panel(release: Path, panel: str, split: str, output: Path, method: str, profile=None) -> int:
    panel_dir = release / "corridors" / panel
    if profile is None:
        profile = fit_profile(panel_dir)
    wanted = template_index(release, panel, split)
    written = 0
    for path in masked_files(panel_dir, split):
        frame = pd.read_parquet(path)
        target = pd.MultiIndex.from_frame(frame[KEYS].astype(str)).isin(wanted)
        if not target.any():
            continue
        predictions = predict_frame(frame, profile)[method]
        out = frame.loc[target, KEYS].copy()
        out.insert(0, "panel", panel)
        out[CHANNELS] = predictions[target]
        out[COLUMNS].to_csv(output, index=False, mode="a", header=not output.exists())
        written += len(out)
    if written != len(wanted):
        raise ValueError(f"{panel}/{split}: {written} predictions != {len(wanted)} targets")
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-root", required=True, type=Path)
    parser.add_argument("--split", choices=["validation", "private"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", action="append")
    parser.add_argument("--method", choices=["historical", "temporal", "spatiotemporal"], default="spatiotemporal")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    panels = [p["corridor_id"] for p in json.loads((HERE / "config/corridors.json").read_text())["panels"]]
    if args.panel and not set(args.panel) <= set(panels):
        raise ValueError("Unknown panel")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for panel in panels:
        if args.panel and panel not in args.panel:
            continue
        rows = build_panel(args.release_root, panel, args.split, args.output, args.method)
        print(f"{panel}/{args.split}: {rows:,} targets", flush=True)


if __name__ == "__main__":
    main()
