"""Full integrity and structural audit for the TrafficFlowBench Kaggle release.

The audit opens and decodes every Parquet record batch, scans every CSV in
chunks, and writes machine-readable plus Markdown summaries.  It never changes
the competition release.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


TRACKED_RANGES = {
    "speed_kmh": (0.0, None),
    "flow_vph": (0.0, None),
    "occupancy": (0.0, None),
    "occupancy_pct": (0.0, 100.0),
    "pct_observed": (0.0, 100.0),
    "lanes": (1.0, None),
    "length_km": (0.0, None),
}


def human_bytes(value: int) -> str:
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.2f} {unit}"
        size /= 1024
    raise AssertionError("unreachable")


def classify(relative: Path) -> tuple[str, str | None, str | None]:
    parts = relative.parts
    panel = None
    split = None
    if len(parts) >= 3 and parts[0] == "corridors":
        panel = parts[1]
        if parts[2] == "network":
            return f"network/{relative.name}", panel, None
        split = parts[2] if parts[2] in {"train", "validation", "private"} else None
        if "mainline_states_masked" in parts:
            regime = next((p.split("=", 1)[1] for p in parts if p.startswith("mask_regime=")), "unknown")
            return f"mainline_masked/{split}/{regime}", panel, split
        if "mainline_states" in parts:
            return f"mainline_truth/{split}", panel, split
        if "ramp_states" in parts:
            return f"ramp_states/{split}", panel, split
    if len(parts) >= 4 and parts[0] in {"task1", "task2", "task4"}:
        panel = parts[1]
        split = parts[2]
        return f"{parts[0]}/{split}/{relative.name}", panel, split
    if parts and parts[0] == "config":
        return f"config/{relative.name}", None, None
    return f"root/{relative.name}", panel, split


def schema_fingerprint(schema: pa.Schema) -> str:
    normalized = "|".join(f"{field.name}:{field.type}:{field.nullable}" for field in schema)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]


def update_min_max(target: dict[str, dict[str, Any]], column: str, value: dict[str, Any] | None) -> None:
    if not value:
        return
    minimum = value.get("min")
    maximum = value.get("max")
    if minimum is not None:
        minimum = minimum.isoformat() if hasattr(minimum, "isoformat") else minimum
        current = target.setdefault(column, {})
        if "min" not in current or minimum < current["min"]:
            current["min"] = minimum
    if maximum is not None:
        maximum = maximum.isoformat() if hasattr(maximum, "isoformat") else maximum
        current = target.setdefault(column, {})
        if "max" not in current or maximum > current["max"]:
            current["max"] = maximum


def count_true(mask: pa.Array | pa.ChunkedArray) -> int:
    result = pc.sum(pc.fill_null(mask, False)).as_py()
    return int(result or 0)


def audit_parquet(path: Path, root: Path) -> dict[str, Any]:
    relative = path.relative_to(root)
    group, panel, split = classify(relative)
    result: dict[str, Any] = {
        "path": relative.as_posix(),
        "type": "parquet",
        "group": group,
        "panel": panel,
        "split": split,
        "size": path.stat().st_size,
        "rows": 0,
        "nulls": Counter(),
        "ranges": {},
        "range_violations": Counter(),
        "nonfinite": Counter(),
    }
    try:
        parquet_file = pq.ParquetFile(path)
        schema = parquet_file.schema_arrow
        result["schema"] = str(schema)
        result["schema_id"] = schema_fingerprint(schema)
        result["metadata_rows"] = parquet_file.metadata.num_rows
        result["row_groups"] = parquet_file.num_row_groups
        numeric_names = {
            field.name
            for field in schema
            if pa.types.is_integer(field.type)
            or pa.types.is_floating(field.type)
            or pa.types.is_decimal(field.type)
            or pa.types.is_timestamp(field.type)
            or pa.types.is_date(field.type)
        }
        for batch in parquet_file.iter_batches(batch_size=262_144, use_threads=False):
            result["rows"] += batch.num_rows
            for index, name in enumerate(batch.schema.names):
                column = batch.column(index)
                result["nulls"][name] += column.null_count
                if name in numeric_names and column.null_count < len(column):
                    update_min_max(result["ranges"], name, pc.min_max(column).as_py())
                if pa.types.is_floating(column.type):
                    result["nonfinite"][name] += count_true(pc.invert(pc.is_finite(column)))
                if name in TRACKED_RANGES:
                    lower, upper = TRACKED_RANGES[name]
                    if lower is not None:
                        result["range_violations"][f"{name}< {lower}"] += count_true(pc.less(column, lower))
                    if upper is not None:
                        result["range_violations"][f"{name}> {upper}"] += count_true(pc.greater(column, upper))
        if result["rows"] != result["metadata_rows"]:
            result["error"] = f"decoded rows {result['rows']} != metadata rows {result['metadata_rows']}"
    except Exception as exc:  # report all damaged/unreadable files, continue audit
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["nulls"] = dict(result["nulls"])
    result["range_violations"] = dict(result["range_violations"])
    result["nonfinite"] = dict(result["nonfinite"])
    return result


def audit_csv(path: Path, root: Path) -> dict[str, Any]:
    relative = path.relative_to(root)
    group, panel, split = classify(relative)
    result: dict[str, Any] = {
        "path": relative.as_posix(),
        "type": "csv",
        "group": group,
        "panel": panel,
        "split": split,
        "size": path.stat().st_size,
        "rows": 0,
        "nulls": Counter(),
        "ranges": {},
        "range_violations": Counter(),
        "nonfinite": Counter(),
    }
    try:
        columns: list[str] | None = None
        dtypes: dict[str, str] = {}
        for chunk in pd.read_csv(path, chunksize=500_000, low_memory=False):
            if columns is None:
                columns = list(chunk.columns)
            result["rows"] += len(chunk)
            for name in chunk.columns:
                series = chunk[name]
                result["nulls"][name] += int(series.isna().sum())
                dtypes[name] = str(series.dtype)
                if pd.api.types.is_numeric_dtype(series):
                    finite = pd.to_numeric(series, errors="coerce")
                    result["nonfinite"][name] += int((~finite.map(math.isfinite) & finite.notna()).sum())
                    minimum = finite.min(skipna=True)
                    maximum = finite.max(skipna=True)
                    if pd.notna(minimum):
                        update_min_max(result["ranges"], name, {"min": float(minimum), "max": float(maximum)})
                    if name in TRACKED_RANGES:
                        lower, upper = TRACKED_RANGES[name]
                        if lower is not None:
                            result["range_violations"][f"{name}< {lower}"] += int((finite < lower).sum())
                        if upper is not None:
                            result["range_violations"][f"{name}> {upper}"] += int((finite > upper).sum())
        result["columns"] = columns or []
        result["schema"] = "|".join(f"{name}:{dtypes.get(name, 'unknown')}" for name in result["columns"])
        result["schema_id"] = hashlib.sha256(result["schema"].encode("utf-8")).hexdigest()[:12]
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["nulls"] = dict(result["nulls"])
    result["range_violations"] = dict(result["range_violations"])
    result["nonfinite"] = dict(result["nonfinite"])
    return result


@dataclass
class Aggregate:
    files: int = 0
    bytes: int = 0
    rows: int = 0
    nulls: Counter[str] = field(default_factory=Counter)
    nonfinite: Counter[str] = field(default_factory=Counter)
    range_violations: Counter[str] = field(default_factory=Counter)
    ranges: dict[str, dict[str, Any]] = field(default_factory=dict)
    schemas: Counter[str] = field(default_factory=Counter)

    def add(self, result: dict[str, Any]) -> None:
        self.files += 1
        self.bytes += int(result.get("size", 0))
        self.rows += int(result.get("rows", 0))
        self.nulls.update(result.get("nulls", {}))
        self.nonfinite.update(result.get("nonfinite", {}))
        self.range_violations.update(result.get("range_violations", {}))
        if result.get("schema_id"):
            self.schemas[result["schema_id"]] += 1
        for name, bounds in result.get("ranges", {}).items():
            update_min_max(self.ranges, name, bounds)

    def serializable(self) -> dict[str, Any]:
        return {
            "files": self.files,
            "bytes": self.bytes,
            "rows": self.rows,
            "nulls": dict(self.nulls),
            "nonfinite": dict(self.nonfinite),
            "range_violations": dict(self.range_violations),
            "ranges": self.ranges,
            "schemas": dict(self.schemas),
        }


def markdown_report(summary: dict[str, Any], root: Path) -> str:
    lines = [
        "# Audit Data TrafficFlowBench",
        "",
        f"Release root: `{root}`",
        "",
        "Audit membuka dan mendekode setiap record batch Parquet serta membaca setiap CSV secara chunked. Pemeriksaan ini mencakup seluruh payload, bukan hanya nama file atau metadata arsip.",
        "",
        "## Ringkasan integritas",
        "",
        f"- File: {summary['total_files']:,}",
        f"- Ukuran: {human_bytes(summary['total_bytes'])}",
        f"- Parquet: {summary['file_types'].get('.parquet', 0):,}",
        f"- CSV: {summary['file_types'].get('.csv', 0):,}",
        f"- File gagal dibaca: {len(summary['errors']):,}",
        "",
        "## Kelompok data",
        "",
        "| Kelompok | File | Ukuran | Baris decoded | Schema |",
        "|---|---:|---:|---:|---:|",
    ]
    for group, values in sorted(summary["groups"].items()):
        lines.append(
            f"| `{group}` | {values['files']:,} | {human_bytes(values['bytes'])} | {values['rows']:,} | {len(values['schemas']):,} |"
        )
    lines.extend(["", "## Panel", "", "| Panel | File | Ukuran | Baris decoded |", "|---|---:|---:|---:|"])
    for panel, values in sorted(summary["panels"].items()):
        lines.append(f"| `{panel}` | {values['files']:,} | {human_bytes(values['bytes'])} | {values['rows']:,} |")
    lines.extend(["", "## Temuan otomatis", ""])
    if summary["errors"]:
        lines.append("### File gagal dibaca")
        lines.append("")
        for item in summary["errors"]:
            lines.append(f"- `{item['path']}`: {item['error']}")
    else:
        lines.append("- Semua Parquet dan CSV berhasil dibaca penuh.")
    violations = summary["range_violations"]
    nonfinite = summary["nonfinite"]
    lines.append(f"- Pelanggaran rentang dasar: {sum(violations.values()):,}.")
    lines.append(f"- Nilai numerik non-finite: {sum(nonfinite.values()):,}.")
    if violations:
        lines.extend(["", "### Pelanggaran rentang", ""])
        for name, count in sorted(violations.items()):
            if count:
                lines.append(f"- `{name}`: {count:,}")
    if nonfinite:
        lines.extend(["", "### Non-finite", ""])
        for name, count in sorted(nonfinite.items()):
            if count:
                lines.append(f"- `{name}`: {count:,}")
    lines.extend(
        [
            "",
            "## Catatan interpretasi",
            "",
            "Null pada layer masked adalah bagian dari desain Task 1. Null ramp berarti observasi tidak tersedia dan tidak boleh diubah menjadi nol. Pemeriksaan statistik task-specific dilanjutkan terpisah setelah audit integritas ini.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("release_root", type=Path)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    root = args.release_root.resolve()
    if not root.is_dir():
        raise SystemExit(f"release root not found: {root}")
    files = sorted(path for path in root.rglob("*") if path.is_file())
    data_files = [path for path in files if path.suffix.lower() in {".parquet", ".csv"}]
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(audit_parquet if path.suffix.lower() == ".parquet" else audit_csv, path, root): path
            for path in data_files
        }
        for index, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if index % 250 == 0 or index == len(futures):
                print(f"scanned {index:,}/{len(futures):,} data files", flush=True)

    groups: defaultdict[str, Aggregate] = defaultdict(Aggregate)
    panels: defaultdict[str, Aggregate] = defaultdict(Aggregate)
    range_violations: Counter[str] = Counter()
    nonfinite: Counter[str] = Counter()
    for result in results:
        groups[result["group"]].add(result)
        if result.get("panel"):
            panels[result["panel"]].add(result)
        range_violations.update(result.get("range_violations", {}))
        nonfinite.update(result.get("nonfinite", {}))

    summary = {
        "release_root": str(root),
        "total_files": len(files),
        "total_bytes": sum(path.stat().st_size for path in files),
        "file_types": dict(Counter(path.suffix.lower() or "<none>" for path in files)),
        "groups": {name: aggregate.serializable() for name, aggregate in groups.items()},
        "panels": {name: aggregate.serializable() for name, aggregate in panels.items()},
        "errors": [
            {"path": result["path"], "error": result["error"]}
            for result in results
            if result.get("error")
        ],
        "range_violations": dict(range_violations),
        "nonfinite": dict(nonfinite),
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    args.markdown.write_text(markdown_report(summary, root), encoding="utf-8")
    print(f"wrote {args.json}")
    print(f"wrote {args.markdown}")


if __name__ == "__main__":
    main()
