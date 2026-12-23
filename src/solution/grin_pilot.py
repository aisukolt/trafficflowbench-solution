"""Local-only GRIN pilot on Task 1; never creates or uploads a submission.

Uses the unmodified official GRIN architecture from an external, pinned checkout.
Training is bounded to June--January. Checkpoint/blend selection uses Feb 1--14;
Feb 15--28 is not evaluated until those choices have been frozen. The published
CatBoost checkpoint previously used February for selection, so this comparison
is a screening experiment, not an untouched generalization estimate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

GRIN_COMMIT = "4a28afbb092600b6e6abeeabaaf67e87dbd1ed6e"
WINDOW = 24
CORE = 12
SEED = 20261011


def observed_input(values, observed, mean, std):
    """Hidden values must have no influence, including when caller supplies truth."""
    observed = np.asarray(observed, bool) & np.isfinite(values)
    scaled = np.clip((values - mean) / std, -8, 8)
    return np.where(observed, scaled, 0).astype(np.float32), observed


def split_rows(times):
    dates = np.asarray([str(t)[:10] for t in times])
    if not ((dates >= "2031-02-01") & (dates < "2031-03-01")).all():
        raise ValueError("Evaluation must be confined to February 2031")
    return dates < "2031-02-15", dates >= "2031-02-15"


def score(truth, prediction, regimes):
    if truth.shape != prediction.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid prediction shape or values")
    details = []
    for regime in sorted(set(regimes)):
        select = regimes == regime
        rmse = np.sqrt(np.mean((truth[select] - prediction[select]) ** 2, axis=0))
        details.append({"regime": str(regime), "targets": int(select.sum()),
                        "speed_rmse": float(rmse[0]), "flow_lane_rmse": float(rmse[1]),
                        "S_state": float(.54 * max(0, 1-rmse[0]/25)
                                         + .46 * max(0, 1-rmse[1]/600))})
    if len(details) != 3:
        raise ValueError("All three masking regimes are required")
    return float(np.mean([d["S_state"] for d in details])), details


def select_blend(truth, cat, grin, regimes):
    trials = []
    # A small, predeclared grid; ties retain the existing baseline.
    for weight in (0., .1, .25, .5, .75, 1.):
        value, _ = score(truth, (1-weight)*cat + weight*grin, regimes)
        trials.append({"grin_weight": weight, "S_state": value})
    return max(trials, key=lambda r: r["S_state"]), trials


def time_covariates(times, eligible):
    stamps = pd.to_datetime(times, utc=True)
    tod = (stamps.hour.to_numpy() * 60 + stamps.minute.to_numpy()) / 1440
    dow = stamps.dayofweek.to_numpy() / 7
    cyc = np.stack([np.sin(2*np.pi*tod), np.cos(2*np.pi*tod),
                    np.sin(2*np.pi*dow), np.cos(2*np.pi*dow)], axis=-1)
    expanded = np.broadcast_to(cyc[:, None, :], (*eligible.shape, 4))
    return np.concatenate([expanded, eligible[..., None]], axis=-1).astype(np.float32)


def sensor_graph(direct, milepost):
    """Retain direct topology and connect consecutive measured locations.

    Released topology includes neighbors without detectors. Dropping those
    links otherwise leaves many sensors isolated; no target labels are used.
    GRIN internally constructs both forward and reverse diffusion supports.
    """
    graph = np.array(direct, dtype=np.float32, copy=True)
    milepost = np.asarray(milepost)
    if graph.shape != (len(milepost), len(milepost)) or not np.isfinite(milepost).all():
        raise ValueError("Invalid sensor topology/locations")
    order = np.argsort(milepost, kind="stable")
    for previous, following in zip(order[:-1], order[1:]):
        graph[following, previous] = 1.
    np.fill_diagonal(graph, 0.)
    return graph


def load_panel(base, release, name):
    panel_no = base.all_panels().index(name)
    panel = base.Panel(name, panel_no)
    train_values, train_eligible, train_u, dates = [], [], [], []
    for month in base.TRAIN_MONTHS:
        times, v, q, e = base.matrices(base.month_frame(name, month), panel)
        train_values.append(np.stack([v, q/panel.lanes[None, :]], axis=-1))
        train_eligible.append(e & np.isfinite(v) & np.isfinite(q))
        train_u.append(time_covariates(times, e))
        dates.extend(str(t)[:10] for t in times)
    values, eligible = np.concatenate(train_values), np.concatenate(train_eligible)
    if max(dates) >= "2031-02-01":
        raise ValueError("Training cutoff violated")
    mean = values[eligible].mean(axis=0)
    std = np.maximum(values[eligible].std(axis=0), 1.)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Invalid train-only normalization")
    dates = np.asarray(dates)
    starts = np.flatnonzero(dates[:len(dates)-WINDOW+1] == dates[WINDOW-1:])
    observed = np.isfinite(values)
    x, observed = observed_input(values, observed, mean, std)
    train = {"x": x, "observed": observed, "eligible": eligible,
             "u": np.concatenate(train_u), "starts": starts}

    paths = sorted((release/"corridors"/name/"train"/"mainline_states_masked").rglob("*2031_02_*.parquet"))
    frame = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    frame["link_id"] = frame.link_id.astype(str)
    times, v, q, e = base.matrices(frame, panel)
    visible = np.stack([v, q/panel.lanes[None, :]], axis=-1)
    eval_x, eval_observed = observed_input(visible, np.isfinite(visible), mean, std)
    # Freeze input construction before loading any held-out truth.
    validation_rows, test_rows = split_rows(times)
    target = pd.read_csv(release/"task1"/name/"train"/"sample_submission_state.csv",
                         dtype={"station_id": str, "link_id": str})
    target = target[target.timestamp.str.startswith("2031-02")].reset_index(drop=True)
    rows = times.get_indexer(target.timestamp)
    cols = pd.Index(panel.links).get_indexer(target.link_id)
    if (rows < 0).any() or (cols < 0).any() or target.duplicated(["timestamp", "link_id"]).any():
        raise ValueError("Invalid target keys")
    if eval_observed[rows, cols].any():
        raise ValueError("Hidden target present in model inputs")
    truth_times, truth_v, truth_q, _ = base.matrices(base.month_frame(name, "2031-02"), panel)
    if not truth_times.equals(times):
        raise ValueError("Truth/input time grids differ")
    truth = np.stack([truth_v[rows, cols], truth_q[rows, cols]/panel.lanes[cols]], axis=-1)
    if not np.isfinite(truth).all():
        raise ValueError("Non-finite target truth")
    evaluation = {"x": eval_x, "observed": eval_observed, "u": time_covariates(times, e),
                  "times": times, "v": v, "q": q, "e": e, "rows": rows, "cols": cols,
                  "truth": truth, "regimes": target.mask_regime.to_numpy(),
                  "selection": validation_rows[rows], "test": test_rows[rows],
                  "target": target, "split_index": int(validation_rows.sum())}
    direct = panel.incoming.toarray().astype(np.float32)
    adj = sensor_graph(direct, panel.milepost)
    if not adj.any():
        raise ValueError("Empty road topology")
    manifest = {"panel": name, "links": len(panel.links), "train_first": str(min(dates)),
                "train_last": str(max(dates)), "train_timesteps": len(values),
                "normalization_mean": mean.tolist(), "normalization_std": std.tolist(),
                "selection_targets": int(evaluation["selection"].sum()),
                "test_targets": int(evaluation["test"].sum()), "directed_edges": int(adj.sum()),
                "direct_topology_edges": int(direct.sum()),
                "graph": "direct topology plus consecutive observed mileposts"}
    return panel, panel_no, train, evaluation, mean, std, adj, manifest


@torch.inference_mode()
def infer(model, data, mean, std, device, batch_size, start, stop):
    """Overlapping windows, retaining central predictions; no split-boundary context."""
    model.eval()
    output = np.empty((stop-start, data["x"].shape[1], 2), np.float32)
    anchors = np.arange(start, stop, CORE)
    margin = (WINDOW-CORE)//2
    for at in range(0, len(anchors), batch_size):
        batch_anchors = anchors[at:at+batch_size]
        indices = np.clip(batch_anchors[:, None] + np.arange(WINDOW)-margin, start, stop-1)
        x = torch.from_numpy(data["x"][indices]).to(device)
        mask = torch.from_numpy(data["observed"][indices]).to(device)
        u = torch.from_numpy(data["u"][indices]).to(device)
        values = model(x, mask=mask, u=u).cpu().numpy()*std + mean
        for anchor, value in zip(batch_anchors, values):
            count = min(CORE, stop-anchor)
            output[anchor-start:anchor-start+count] = value[margin:margin+count]
    output[..., 0] = np.clip(output[..., 0], 1, 180)
    output[..., 1] = np.clip(output[..., 1], 0, 150000)
    if not np.isfinite(output).all():
        raise ValueError("Non-finite GRIN predictions")
    return output


def fit(model, train, evaluation, mean, std, output, args, device):
    rng = np.random.default_rng(SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    # Keep the small pilot's input arrays resident on GPU, not a large data loader.
    arrays = {k: torch.from_numpy(train[k]).to(device)
              for k in ("x", "observed", "eligible", "u")}
    history, best, stale = [], -np.inf, 0
    previous_seconds = 0.
    if args.resume and (output/"training_history.json").exists():
        history = json.loads((output/"training_history.json").read_text())
        previous_seconds = sum(row["train_seconds"] for row in history)
        state_path = output/"training_state.pt"
        if state_path.exists():
            state = torch.load(state_path, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            history, best, stale = state["history"], state["best"], state["stale"]
            rng.bit_generator.state = state["numpy_rng"]
            torch.set_rng_state(state["torch_rng"].cpu())
            torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        else:
            # Old checkpoints contained weights only; record this warm restart.
            model.load_state_dict(torch.load(output/"grin_best.pt", map_location=device, weights_only=True))
            best = max(row.get("selection_S_state", -np.inf) for row in history)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.epochs-len(history)))
            rng = np.random.default_rng(SEED+len(history))
            torch.manual_seed(SEED+len(history))
            (output/"resume_note.json").write_text(json.dumps({
                "mode": "weights-only warm restart", "after_epoch": len(history),
                "optimizer_reset": True, "reason": "Earlier process ended without resumable optimizer state."
            }, indent=2))
    selection = evaluation["selection"]
    rows, cols = evaluation["rows"][selection], evaluation["cols"][selection]
    started = time.perf_counter()
    for epoch in range(len(history)+1, args.epochs+1):
        model.train()
        total_loss = 0.
        epoch_start = time.perf_counter()
        for _ in range(args.steps):
            starts = rng.choice(train["starts"], args.batch_size)
            indices = torch.as_tensor(starts[:, None] + np.arange(WINDOW), device=device)
            y = arrays["x"][indices]
            available = arrays["observed"][indices]
            eligible = arrays["eligible"][indices]
            rate = float(rng.choice([.2, .3, .5]))
            hidden = (torch.rand(eligible.shape, device=device) < rate) & eligible
            mask = available & ~hidden[..., None]
            x = torch.where(mask, y, 0.)
            imputed, auxiliary = model(x, mask=mask, u=arrays["u"][indices])
            # Artificially hidden eligible cells, never natural missing values.
            target_mask = hidden[..., None].expand_as(y)
            loss = (imputed-y).square()[target_mask].mean()
            aux_mask = eligible[..., None].expand_as(y)
            loss = loss + .25*sum((p-y).square()[aux_mask].mean() for p in auxiliary)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total_loss += float(loss.detach())
        scheduler.step()
        record = {"epoch": epoch, "train_loss": total_loss/args.steps,
                  "train_seconds": time.perf_counter()-epoch_start}
        if epoch % 2 == 0 or epoch == args.epochs:
            prediction = infer(model, evaluation, mean, std, device, args.batch_size,
                               0, evaluation["split_index"])[rows, cols]
            value, _ = score(evaluation["truth"][selection], prediction,
                             evaluation["regimes"][selection])
            record["selection_S_state"] = value
            if value > best:
                best, stale = value, 0
                torch.save(model.state_dict(), output/"grin_best.pt")
            else:
                stale += 1
        history.append(record)
        state_path = output/"training_state.pt"
        temporary = output/"training_state.partial.pt"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "history": history,
                    "best": best, "stale": stale, "numpy_rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}, temporary)
        temporary.replace(state_path)
        (output/"training_history.json").write_text(json.dumps(history, indent=2))
        print(json.dumps(record), flush=True)
        if stale >= 4:
            break
    model.load_state_dict(torch.load(output/"grin_best.pt", map_location=device, weights_only=True))
    return {"training_seconds": previous_seconds+time.perf_counter()-started,
            "timing_note": "On resume, earlier training seconds exclude earlier validation overhead.",
            "epochs_completed": len(history), "best_selection_S_state": best}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release-root", type=Path, required=True)
    ap.add_argument("--asset-root", type=Path, required=True)
    ap.add_argument("--grin-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--panel", action="append", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--resume", action="store_true", help="Continue only incomplete panels of this exact run")
    args = ap.parse_args()
    if min(args.epochs, args.steps, args.batch_size) < 1 or len(set(args.panel)) != len(args.panel):
        raise ValueError("Invalid run configuration")
    if args.output.exists() and not args.resume:
        raise FileExistsError(args.output)
    if args.resume and not (args.output/"run_report.json").is_file():
        raise FileNotFoundError("No run report to resume")
    revision = subprocess.check_output(["rtk", "git", "-C", str(args.grin_root), "rev-parse", "HEAD"],
                                       text=True).strip().splitlines()[-1]
    if revision != GRIN_COMMIT:
        raise ValueError("Unexpected official GRIN revision")
    sys.path.insert(0, str(args.grin_root.resolve()))
    from lib.nn.models.grin import GRINet
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from solution.run_public_v20 import verify_assets, configure
    verify_assets(args.asset_root)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    configure(args.release_root.resolve(), args.asset_root.resolve(), args.output, 4)
    from prepare_state import base, features
    from state_inference import StatePredictor
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("This bounded pilot requires the configured CUDA GPU")
    torch.cuda.reset_peak_memory_stats()
    predictor = StatePredictor(args.asset_root)
    report = {"status": "running", "submitted": False, "public_score": None,
              "official_grin_commit": revision, "seed": SEED,
              "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "configuration": {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
              "selection": "2031-02-01 through 2031-02-14",
              "test": "2031-02-15 through 2031-02-28",
              "limitation": "Published CatBoost used February for prior selection; pilot is not pristine holdout.",
              "panels": []}
    report_path = args.output/"run_report.json"
    if args.resume:
        previous = json.loads(report_path.read_text())
        for key, value in previous["configuration"].items():
            if key != "resume" and value != report["configuration"][key]:
                raise ValueError(f"Cannot change configuration on resume: {key}")
        report = previous
        report["resume_runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        report["resume_note"] = "Completed panels kept unchanged; incomplete panel resumed."
    report_path.write_text(json.dumps(report, indent=2))
    started = time.perf_counter()
    for name in args.panel:
        if any(p["panel"] == name for p in report["panels"]):
            print(f"Keeping completed {name}", flush=True)
            continue
        print(f"Preparing {name}", flush=True)
        panel, pi, train, ev, mean, std, adj, manifest = load_panel(base, args.release_root, name)
        folder = args.output/name
        folder.mkdir(exist_ok=args.resume)
        manifest["normalization_train_only"] = True
        (folder/"data_manifest.json").write_text(json.dumps(manifest, indent=2))
        # The same published CatBoost model and exactly the same target keys.
        regimes = pd.Series(ev["regimes"]).map({"R1":0, "R2":1, "R3":2}).to_numpy()
        cat = np.empty_like(ev["truth"])
        for select, start, stop in ((ev["selection"], 0, ev["split_index"]),
                                   (ev["test"], ev["split_index"], len(ev["times"]))):
            # No model may borrow input context from the other evaluation split.
            X, bv, bq = features(panel, pi, ev["times"][start:stop], ev["v"][start:stop],
                                ev["q"][start:stop], ev["e"][start:stop],
                                ev["rows"][select]-start, ev["cols"][select], regimes[select])
            cat[select] = np.stack([np.clip(bv+predictor.residual(X, "speed"), 1, 180),
                                   np.clip(bq+predictor.residual(X, "flow"), 0,
                                           150000/panel.lanes[ev["cols"][select]])], axis=-1)
            del X
        model = GRINet(adj=adj, d_in=2, d_hidden=32, d_ff=32, ff_dropout=0.,
                       d_emb=8, d_u=5, kernel_size=2, decoder_order=1).to(device)
        training = fit(model, train, ev, mean, std, folder, args, device)
        selection = ev["selection"]
        selected_prediction = infer(model, ev, mean, std, device, args.batch_size,
                                    0, ev["split_index"])
        grin_selection = selected_prediction[ev["rows"][selection], ev["cols"][selection]]
        chosen, trials = select_blend(ev["truth"][selection], cat[selection], grin_selection,
                                     ev["regimes"][selection])
        (folder/"selection.json").write_text(json.dumps({"chosen": chosen, "trials": trials}, indent=2))
        # First test inference happens after checkpoint and blend weights are frozen.
        test = ev["test"]
        test_prediction = infer(model, ev, mean, std, device, args.batch_size,
                                ev["split_index"], len(ev["times"]))
        grin_test = test_prediction[ev["rows"][test]-ev["split_index"], ev["cols"][test]]
        panel_result = {"panel": name, **training, "grin_weight": chosen["grin_weight"],
                        "selection": {}, "test": {}}
        for split, select, grin_values in (("selection", selection, grin_selection), ("test", test, grin_test)):
            for method, pred in (("catboost", cat[select]), ("grin", grin_values),
                                 ("blend", (1-chosen["grin_weight"])*cat[select]+chosen["grin_weight"]*grin_values)):
                value, detail = score(ev["truth"][select], pred, ev["regimes"][select])
                panel_result[split][method] = {"S_state": value, "regimes": detail}
            np.savez_compressed(folder/f"{split}_predictions.npz", truth=ev["truth"][select],
                                catboost=cat[select], grin=grin_values, regimes=ev["regimes"][select].astype(str),
                                rows=ev["rows"][select], cols=ev["cols"][select])
        ev["target"].to_csv(folder/"target_keys.csv", index=False)
        report["panels"].append(panel_result)
        report_path.write_text(json.dumps(report, indent=2))
        print(json.dumps(panel_result), flush=True)
        del model, train
        torch.cuda.empty_cache()
    report["status"] = "complete"
    report["session_seconds"] = time.perf_counter()-started
    report["training_seconds_known"] = sum(p["training_seconds"] for p in report["panels"])
    report["peak_torch_cuda_mib_this_session"] = torch.cuda.max_memory_allocated()/1024**2
    report["test_macro"] = {method: float(np.mean([p["test"][method]["S_state"] for p in report["panels"]]))
                            for method in ("catboost", "grin", "blend")}
    report["promote"] = (report["test_macro"]["blend"] > report["test_macro"]["catboost"]
                         and all(p["test"]["blend"]["S_state"] >= p["test"]["catboost"]["S_state"]
                                 for p in report["panels"]))
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k != "panels"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
