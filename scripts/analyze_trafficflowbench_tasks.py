"""Task-specific analysis of the complete TrafficFlowBench release."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import sparse


PANELS = [
    "D7_I10_E",
    "D7_I10_W",
    "D7_I210_E",
    "D7_I210_W",
    "D7_I405_N",
    "D7_I405_S",
    "D12_I5_N",
    "D12_I5_S",
    "D12_I405_N",
    "D12_I405_S",
]
SPLITS = ["train", "validation", "private"]


def query_frame(connection: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    return connection.execute(sql).fetchdf()


def task1_analysis(root: Path, connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    templates: list[pd.DataFrame] = []
    for split in SPLITS:
        pattern = (root / "task1" / "*" / split / "sample_submission_state.csv").as_posix()
        frame = query_frame(
            connection,
            f"""
            SELECT '{split}' AS split, panel, mask_regime, count(*)::BIGINT AS targets
            FROM read_csv_auto('{pattern}', union_by_name=true, header=true)
            GROUP BY panel, mask_regime
            ORDER BY panel, mask_regime
            """,
        )
        templates.append(frame)

    panel_stats: list[pd.DataFrame] = []
    for panel in PANELS:
        parquet_glob = (root / "corridors" / panel / "train" / "mainline_states" / "**" / "*.parquet").as_posix()
        fd_path = (root / "corridors" / panel / "network" / "fd_parameters.csv").as_posix()
        panel_stats.append(
            query_frame(
                connection,
                f"""
                SELECT
                    '{panel}' AS panel,
                    count(*)::BIGINT AS rows,
                    count(DISTINCT t.link_id)::BIGINT AS links,
                    count(DISTINCT station_id)::BIGINT AS stations,
                    count(DISTINCT date)::BIGINT AS days,
                    sum(CASE WHEN t.speed_kmh IS NULL THEN 1 ELSE 0 END)::BIGINT AS source_nulls,
                    avg(CASE WHEN is_score_eligible = 1 THEN 1.0 ELSE 0.0 END) AS eligible_rate,
                    avg(t.speed_kmh) AS speed_mean,
                    stddev_pop(t.speed_kmh) AS speed_std,
                    quantile_cont(t.speed_kmh, 0.01) AS speed_p01,
                    quantile_cont(t.speed_kmh, 0.50) AS speed_p50,
                    quantile_cont(t.speed_kmh, 0.99) AS speed_p99,
                    avg(t.flow_vph) AS flow_mean,
                    stddev_pop(t.flow_vph) AS flow_std,
                    corr(t.speed_kmh, t.flow_vph) AS speed_flow_corr,
                    avg(CASE WHEN t.is_score_eligible = 1 AND t.speed_kmh <= 0.60 * f.free_speed_kmh THEN 1.0
                             WHEN t.is_score_eligible = 1 AND t.speed_kmh IS NOT NULL THEN 0.0 ELSE NULL END) AS queue_proxy_rate
                FROM read_parquet('{parquet_glob}', union_by_name=true) t
                JOIN read_csv_auto('{fd_path}', header=true) f USING (link_id)
                """,
            )
        )
    stats = pd.concat(panel_stats, ignore_index=True)
    template = pd.concat(templates, ignore_index=True)
    return {
        "template_counts": template.to_dict(orient="records"),
        "panel_stats": stats.to_dict(orient="records"),
        "total_train_targets": int(template.loc[template.split == "train", "targets"].sum()),
        "total_validation_targets": int(template.loc[template.split == "validation", "targets"].sum()),
        "total_private_targets": int(template.loc[template.split == "private", "targets"].sum()),
    }


def task2_analysis(root: Path) -> dict[str, Any]:
    index_frames: list[pd.DataFrame] = []
    window_frames: list[pd.DataFrame] = []
    present_panels: set[str] = set()
    for split in SPLITS:
        for panel_dir in sorted((root / "task2").glob(f"*/{split}")):
            panel = panel_dir.parent.name
            present_panels.add(panel)
            index = pd.read_csv(panel_dir / "window_index.csv")
            index_frames.append(index)
            history = pd.read_parquet(panel_dir / "window_history.parquet")
            fd = pd.read_csv(root / "corridors" / panel / "network" / "fd_parameters.csv")[
                ["link_id", "free_speed_kmh"]
            ]
            history = history.merge(fd, on="link_id", how="left", validate="many_to_one")
            history["timestamp"] = pd.to_datetime(history.timestamp, utc=True)
            history["speed_ratio_to_cut"] = history.speed_kmh / (0.60 * history.free_speed_kmh)
            history["queue_proxy"] = history.speed_ratio_to_cut.le(1.0) & history.speed_kmh.notna()
            history["available"] = history.speed_kmh.notna()

            rows: list[dict[str, Any]] = []
            condition_map = index.set_index("window_id").condition.to_dict()
            for window_id, group in history.groupby("window_id", sort=False):
                by_time = group.groupby("timestamp", sort=True).agg(
                    ratio=("speed_ratio_to_cut", "mean"),
                    queue_share=("queue_proxy", "mean"),
                    available=("available", "mean"),
                )
                rows.append(
                    {
                        "split": split,
                        "panel": panel,
                        "window_id": window_id,
                        "condition": condition_map[window_id],
                        "history_rows": len(group),
                        "timestamps": group.timestamp.nunique(),
                        "links": group.link_id.nunique(),
                        "available_rate": float(group.available.mean()),
                        "queue_proxy_rate": float(group.queue_proxy.mean()),
                        "any_queue_proxy": bool(group.queue_proxy.any()),
                        "first_mean_speed_ratio": float(by_time.ratio.iloc[0]),
                        "last_mean_speed_ratio": float(by_time.ratio.iloc[-1]),
                        "mean_speed_ratio_change": float(by_time.ratio.iloc[-1] - by_time.ratio.iloc[0]),
                        "last_queue_proxy_share": float(by_time.queue_share.iloc[-1]),
                    }
                )
            window_frames.append(pd.DataFrame(rows))
    indexes = pd.concat(index_frames, ignore_index=True)
    windows = pd.concat(window_frames, ignore_index=True)
    aggregate = (
        windows.groupby(["split", "condition"], as_index=False)
        .agg(
            windows=("window_id", "count"),
            panels=("panel", "nunique"),
            mean_links=("links", "mean"),
            mean_available_rate=("available_rate", "mean"),
            any_queue_proxy_rate=("any_queue_proxy", "mean"),
            mean_queue_proxy_rate=("queue_proxy_rate", "mean"),
            mean_first_speed_ratio=("first_mean_speed_ratio", "mean"),
            mean_last_speed_ratio=("last_mean_speed_ratio", "mean"),
            mean_speed_ratio_change=("mean_speed_ratio_change", "mean"),
            mean_last_queue_share=("last_queue_proxy_share", "mean"),
        )
        .sort_values(["split", "condition"])
    )
    index_aggregate = (
        indexes.groupby(["split", "condition"], as_index=False)
        .agg(
            windows=("window_id", "count"),
            min_history_coverage=("history_coverage", "min"),
            mean_history_coverage=("history_coverage", "mean"),
            max_history_coverage=("history_coverage", "max"),
            min_future_coverage=("future_coverage", "min"),
        )
        .sort_values(["split", "condition"])
    )
    return {
        "present_panels": sorted(present_panels),
        "excluded_panels": sorted(set(PANELS) - present_panels),
        "window_summary": aggregate.to_dict(orient="records"),
        "coverage_summary": index_aggregate.to_dict(orient="records"),
        "total_windows": int(len(indexes)),
        "history_rows": int(sum(len(pd.read_parquet(path)) for path in (root / "task2").glob("*/*/window_history.parquet"))),
    }


def numeric_rank_and_condition(matrix: sparse.csr_matrix) -> tuple[int, float]:
    gram = (matrix @ matrix.T).toarray().astype(float)
    eigenvalues = np.linalg.eigvalsh(gram)
    largest = float(eigenvalues[-1]) if eigenvalues.size else 0.0
    tolerance = max(matrix.shape) * np.finfo(float).eps * largest
    positive = eigenvalues[eigenvalues > tolerance]
    rank = int(len(positive))
    condition = float(np.sqrt(positive[-1] / positive[0])) if len(positive) else float("inf")
    return rank, condition


def task4_analysis(root: Path) -> dict[str, Any]:
    panel_rows: list[dict[str, Any]] = []
    for panel in PANELS:
        network = root / "corridors" / panel / "network"
        paths = pd.read_csv(network / "path_set.csv", dtype=str)
        mainline_links = pd.read_csv(network / "links.csv", dtype={"link_id": str})
        incidence = pd.read_csv(network / "path_link_incidence.csv", dtype=str)
        operator_links = incidence.link_id.drop_duplicates().tolist()
        link_index = {value: index for index, value in enumerate(operator_links)}
        path_index = {value: index for index, value in enumerate(paths.path_id)}
        row = incidence.link_id.map(link_index).to_numpy()
        column = incidence.path_id.map(path_index).to_numpy()
        if pd.isna(row).any() or pd.isna(column).any():
            raise ValueError(f"unresolved incidence IDs for {panel}")
        matrix = sparse.coo_matrix(
            (np.ones(len(incidence), dtype=float), (row.astype(int), column.astype(int))),
            shape=(len(operator_links), len(paths)),
        ).tocsr()
        path_lengths = incidence.groupby("path_id").size()
        train_counts = pd.read_csv(root / "task4" / panel / "train" / "synthetic_link_counts.csv")
        train_prior = pd.read_csv(root / "task4" / panel / "train" / "synthetic_weak_prior.csv")
        prior_vector = train_prior.set_index("path_id").path_flow.reindex(paths.path_id).to_numpy(float)
        count_vector = train_counts.set_index("link_id")["count"].reindex(operator_links).to_numpy(float)
        measured = np.isfinite(count_vector)
        measured_matrix = matrix[measured]
        rank, condition = numeric_rank_and_condition(measured_matrix)
        predicted = measured_matrix @ prior_vector
        relative_l1 = float(
            np.abs(predicted - count_vector[measured]).sum()
            / np.abs(count_vector[measured]).sum()
        )
        panel_rows.append(
            {
                "panel": panel,
                "mainline_detector_links": int(len(mainline_links)),
                "operator_links": int(len(operator_links)),
                "measured_links": int(measured.sum()),
                "paths": int(len(paths)),
                "incidence_rows": int(len(incidence)),
                "matrix_density": float(measured_matrix.nnz / (measured_matrix.shape[0] * measured_matrix.shape[1])),
                "numeric_rank": rank,
                "nullity_lower_bound": int(len(paths) - rank),
                "paths_per_rank": float(len(paths) / max(rank, 1)),
                "condition_number_nonzero": condition,
                "path_length_mean": float(path_lengths.mean()),
                "path_length_p50": float(path_lengths.median()),
                "path_length_p95": float(path_lengths.quantile(0.95)),
                "path_length_max": int(path_lengths.max()),
                "origin_zones": int(paths.origin_zone.nunique()),
                "destination_zones": int(paths.destination_zone.nunique()),
                "train_count_rows": int(len(train_counts)),
                "weak_prior_link_relative_l1": relative_l1,
            }
        )
    return {"panel_stats": panel_rows}


def table(records: list[dict[str, Any]], columns: list[str]) -> list[str]:
    header = "| " + " | ".join(columns) + " |"
    separator = "|" + "|".join("---" if index == 0 else "---:" for index in range(len(columns))) + "|"
    rows = [header, separator]
    for record in records:
        values = []
        for column in columns:
            value = record.get(column, "")
            if isinstance(value, float):
                value = f"{value:.4f}"
            elif isinstance(value, int):
                value = f"{value:,}"
            values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return rows


def write_markdown(result: dict[str, Any], path: Path) -> None:
    task1 = result["task1"]
    task2 = result["task2"]
    task4 = result["task4"]
    lines = [
        "# Analisis Task-Specific TrafficFlowBench",
        "",
        "Analisis ini memakai seluruh release lokal setelah audit integritas penuh.",
        "",
        "## Task 1",
        "",
        f"Jumlah target train/validation/private: {task1['total_train_targets']:,} / {task1['total_validation_targets']:,} / {task1['total_private_targets']:,}.",
        "",
    ]
    lines.extend(
        table(
            task1["panel_stats"],
            [
                "panel",
                "rows",
                "links",
                "stations",
                "eligible_rate",
                "speed_std",
                "speed_flow_corr",
                "queue_proxy_rate",
            ],
        )
    )
    lines.extend(
        [
            "",
            "## Task 2",
            "",
            f"Panel tersedia: {', '.join(task2['present_panels'])}.",
            f"Panel dikecualikan: {', '.join(task2['excluded_panels'])}.",
            "",
        ]
    )
    lines.extend(
        table(
            task2["window_summary"],
            [
                "split",
                "condition",
                "windows",
                "mean_links",
                "mean_available_rate",
                "any_queue_proxy_rate",
                "mean_last_speed_ratio",
                "mean_speed_ratio_change",
            ],
        )
    )
    lines.extend(["", "## Task 4", ""])
    lines.extend(
        table(
            task4["panel_stats"],
            [
                "panel",
                "operator_links",
                "measured_links",
                "paths",
                "numeric_rank",
                "nullity_lower_bound",
                "paths_per_rank",
                "condition_number_nonzero",
                "weak_prior_link_relative_l1",
            ],
        )
    )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("release_root", type=Path)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()
    root = args.release_root.resolve()
    connection = duckdb.connect()
    connection.execute("SET threads=4")
    result = {
        "release_root": str(root),
        "task1": task1_analysis(root, connection),
        "task2": task2_analysis(root),
        "task4": task4_analysis(root),
    }
    args.json.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    write_markdown(result, args.markdown)
    print(f"wrote {args.json}")
    print(f"wrote {args.markdown}")


if __name__ == "__main__":
    main()
