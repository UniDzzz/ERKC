#!/usr/bin/env python3
"""
Analyze network dynamics from merged Merge_seed *.spec.tab and unified network CSV.

Outputs (under --out-dir):
  - species_plots/: one PNG per network species (mean across seeds per temperature)
  - reaction_plots/: reaction occurrence histograms / summaries
  - tables/: seed segmentation info, per-species stability metrics, low-count instability diagnostics,
    reaction occurrence tables

Notes
-----
The merged spec.tab (merged_<T>K.spec.tab) is built by concatenating multiple seeds in time
(seed1 -> seed2 -> seed3). This script:
  1) detects seed boundaries via jumps in a marker species count (default: [S][S])
  2) converts each segment to local time (t - t_start)
  3) averages species counts across seeds at each local time index (truncating to min length)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

sys.dont_write_bytecode = True


def _configure_matplotlib_cache(out_dir: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(out_dir / ".mplconfig"))


def clean_output_dir(out_dir: Path) -> None:
    for name in ("species_plots", "reaction_plots", "tables"):
        p = out_dir / name
        if p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)


def discover_temperatures(data_root: Path) -> List[int]:
    temps: List[int] = []
    for p in data_root.glob("*K_0.2"):
        if not p.is_dir():
            continue
        m = re.search(r"(\d+)K_0\.2$", p.name)
        if not m:
            continue
        temps.append(int(m.group(1)))
    return sorted(temps)


def sanitize_filename(text: str, max_len: int = 80) -> str:
    out = re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_")
    if len(out) > max_len:
        out = out[:max_len]
    return out or "item"


def load_unified_species_from_gml(gml_path: Path) -> Tuple[List[str], Dict[str, Dict[str, object]]]:
    import networkx as nx

    G = nx.read_gml(gml_path)
    species = sorted(str(n) for n in G.nodes())
    info: Dict[str, Dict[str, object]] = {}
    for n, data in G.nodes(data=True):
        smi = str(n)
        info[smi] = {
            "formula": str(data.get("formula", "")),
            "is_start": int(float(data.get("is_start", 0) or 0)),
        }
    return species, info


def read_second_line_smiles(spec_path: Path) -> str:
    with spec_path.open("r", encoding="utf-8", errors="replace") as f:
        _ = f.readline()
        smiles_line = f.readline()
    return smiles_line.rstrip("\n")


def find_column_indices_from_smiles_line(smiles_line: str, targets: Set[str]) -> Dict[str, int]:
    """
    Parse the second line of *.spec.tab (SMILES per column) and return smile->column_index.
    Column index counts the time column as 0 (its SMILES field is empty at the line start).
    """
    found: Dict[str, int] = {}

    col = 0
    start = 0
    n_targets = len(targets)

    # The SMILES line can be multi-MB; avoid split() which allocates many strings.
    for i, ch in enumerate(smiles_line):
        if ch != ";":
            continue
        field = smiles_line[start:i]
        if col > 0 and field in targets and field not in found:
            found[field] = col
            if len(found) >= n_targets:
                return found
        col += 1
        start = i + 1

    # last field
    field = smiles_line[start:]
    if col > 0 and field in targets and field not in found:
        found[field] = col

    return found


def read_selected_columns_from_spec_tab(
    spec_path: Path,
    smiles_to_idx: Dict[str, int],
    target_smiles: Sequence[str],
    marker_smiles: str,
) -> "pd.DataFrame":
    import pandas as pd

    available_cols: Dict[int, str] = {}
    for s in target_smiles:
        idx = smiles_to_idx.get(s)
        if idx is None:
            continue
        available_cols[idx] = s
    marker_idx = smiles_to_idx.get(marker_smiles)
    if marker_idx is not None:
        available_cols[marker_idx] = marker_smiles

    usecols = [0] + sorted(set(available_cols.keys()))
    dtype: Dict[int, object] = {0: "float64"}
    for c in usecols:
        if c == 0:
            continue
        dtype[c] = "int64"

    df = pd.read_csv(
        spec_path,
        sep=";",
        header=None,
        skiprows=2,
        usecols=usecols,
        dtype=dtype,
        engine="c",
        memory_map=True,
        low_memory=False,
    )

    rename: Dict[int, str] = {0: "time"}
    rename.update({idx: smi for idx, smi in available_cols.items()})
    df = df.rename(columns=rename)

    # Fill missing requested species with zeros
    for s in target_smiles:
        if s not in df.columns:
            df[s] = 0

    if marker_smiles not in df.columns:
        raise FileNotFoundError(
            f"Marker species {marker_smiles!r} not found in {spec_path} (cannot detect seed boundaries)."
        )

    # Ensure consistent column order: time, marker, species...
    cols = ["time", marker_smiles] + list(target_smiles)
    cols_unique: List[str] = []
    for c in cols:
        if c in df.columns and c not in cols_unique:
            cols_unique.append(c)
    return df[cols_unique]


def detect_seed_boundaries(
    marker: "pd.Series",
    expected_seeds: int,
    jump_ratio: float,
    min_jump: int,
) -> List[int]:
    import numpy as np

    if expected_seeds < 1:
        return []

    marker0 = int(marker.iloc[0])
    threshold = max(min_jump, int(abs(marker0) * jump_ratio))
    jumps = marker.diff().fillna(0).to_numpy()
    boundary_candidates = np.where(jumps > threshold)[0].tolist()

    boundaries: List[int] = []
    for b in boundary_candidates:
        if b <= 0:
            continue
        boundaries.append(int(b))
        if len(boundaries) >= expected_seeds - 1:
            break

    return boundaries


@dataclass
class TempAveragedSeries:
    temperature: int
    time: "np.ndarray"  # (T,)
    mean: "np.ndarray"  # (T, S)
    std: "np.ndarray"  # (T, S)
    seed_final: "np.ndarray"  # (n_seeds, S)
    boundaries: List[int]
    n_seeds_used: int


def average_across_seeds(
    df: "pd.DataFrame",
    species: Sequence[str],
    marker_smiles: str,
    expected_seeds: int,
    jump_ratio: float,
    min_jump: int,
) -> Tuple["np.ndarray", "np.ndarray", "np.ndarray", "np.ndarray", List[int], int]:
    import numpy as np

    boundaries = detect_seed_boundaries(df[marker_smiles], expected_seeds=expected_seeds, jump_ratio=jump_ratio, min_jump=min_jump)
    starts = [0] + boundaries
    ends = boundaries + [len(df)]

    # NOTE: ChemTraYzer's analyzing.py merge mode can produce a *cumulative* spec.tab:
    # for seed2/seed3 segments, species counts are offset by the previous segment's final
    # counts so that the concatenated time series is continuous. To recover per-seed
    # absolute counts, we de-offset each segment by subtracting the previous segment's
    # last-row counts (vector over all species).
    segments_raw: List[Tuple[np.ndarray, np.ndarray]] = []
    for start, end in zip(starts, ends):
        seg = df.iloc[start:end]
        if seg.empty:
            continue
        t = seg["time"].to_numpy(dtype="float64")
        t_local = t - float(t[0])
        y = seg[list(species)].to_numpy(dtype="float64")
        segments_raw.append((t_local, y))

    if not segments_raw:
        raise RuntimeError("No seed segments detected (empty spec.tab?)")

    # Use up to expected_seeds segments
    if len(segments_raw) > expected_seeds:
        segments_raw = segments_raw[:expected_seeds]

    # De-offset cumulative counts
    segments: List[Tuple[np.ndarray, np.ndarray]] = []
    offset = np.zeros(len(species), dtype="float64")
    for idx, (t_local, y_raw) in enumerate(segments_raw):
        y = y_raw - offset
        if (y < -1e-6).any():
            # If this triggers, the merged spec.tab might not be cumulative; fail fast.
            min_val = float(y.min())
            raise RuntimeError(
                f"Negative counts after de-offset in segment {idx + 1}/{len(segments_raw)} (min={min_val}). "
                "This spec.tab may not be cumulative across seeds."
            )
        y = np.maximum(y, 0.0)
        segments.append((t_local, y))
        offset = y_raw[-1, :].copy()

    n_seeds_used = len(segments)
    min_len = min(len(t) for t, _ in segments)
    time = segments[0][0][:min_len]

    stack = np.stack([y[:min_len, :] for _, y in segments], axis=0)  # (seed, T, S)
    mean = stack.mean(axis=0)
    std = stack.std(axis=0, ddof=0)
    seed_final = np.stack([y[min_len - 1, :] for _, y in segments], axis=0)  # (seed, S)

    return time, mean, std, seed_final, boundaries, n_seeds_used


def plot_species_trends(
    out_dir: Path,
    species: Sequence[str],
    species_info: Dict[str, Dict[str, object]],
    temps: Sequence[int],
    series_by_temp: Dict[int, TempAveragedSeries],
    downsample: int = 1,
) -> None:
    _configure_matplotlib_cache(out_dir)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    species_dir = out_dir / "species_plots"
    species_dir.mkdir(parents=True, exist_ok=True)

    colors = plt.cm.viridis_r([i / max(1, len(temps) - 1) for i in range(len(temps))])

    for idx, smi in enumerate(species):
        formula = str(species_info.get(smi, {}).get("formula", ""))
        title = f"{formula} | {smi}"

        fig, ax = plt.subplots(figsize=(10, 4))
        for c, t in zip(colors, temps):
            s = series_by_temp.get(t)
            if not s:
                continue
            x = s.time[::downsample]
            y = s.mean[::downsample, idx]
            ax.plot(x, y, color=c, linewidth=1.2, label=f"{t}K")

        ax.set_title(title)
        ax.set_xlabel("t (steps, seed-averaged)")
        ax.set_ylabel("Count")
        ax.grid(True, alpha=0.25)
        ax.legend(ncol=3, fontsize=8, frameon=False)
        fig.tight_layout()

        fname = f"{idx:02d}_{sanitize_filename(formula)}_{sanitize_filename(smi, max_len=60)}.png"
        fig.savefig(species_dir / fname, dpi=200)
        plt.close(fig)


def write_species_stability_table(
    out_csv: Path,
    species: Sequence[str],
    species_info: Dict[str, Dict[str, object]],
    temps: Sequence[int],
    series_by_temp: Dict[int, TempAveragedSeries],
    cv_eps: float = 1e-9,
) -> None:
    fields = ["formula", "smiles"]
    for t in temps:
        fields += [f"mean_final_{t}K", f"std_final_{t}K", f"cv_final_{t}K"]
    fields += ["max_cv_final", "max_cv_temp"]

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for idx, smi in enumerate(species):
            row: Dict[str, object] = {
                "formula": str(species_info.get(smi, {}).get("formula", "")),
                "smiles": smi,
            }

            max_cv = -1.0
            max_cv_temp: Optional[int] = None

            for t in temps:
                s = series_by_temp.get(t)
                if not s:
                    row[f"mean_final_{t}K"] = ""
                    row[f"std_final_{t}K"] = ""
                    row[f"cv_final_{t}K"] = ""
                    continue

                finals = s.seed_final[:, idx]
                mean_final = float(finals.mean())
                std_final = float(finals.std(ddof=0))
                cv_final = std_final / (mean_final + cv_eps)

                row[f"mean_final_{t}K"] = mean_final
                row[f"std_final_{t}K"] = std_final
                row[f"cv_final_{t}K"] = cv_final

                if cv_final > max_cv:
                    max_cv = cv_final
                    max_cv_temp = t

            row["max_cv_final"] = max_cv if max_cv >= 0 else ""
            row["max_cv_temp"] = max_cv_temp if max_cv_temp is not None else ""
            w.writerow(row)


def _percentile_or_default(values: Sequence[float], percentile: float, default: float = 0.0) -> float:
    import numpy as np

    if not values:
        return default
    arr = np.asarray(values, dtype="float64")
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return default
    return float(np.nanpercentile(arr, percentile))


def classify_unstable_low_count_species(
    species: Sequence[str],
    species_info: Dict[str, Dict[str, object]],
    temps: Sequence[int],
    series_by_temp: Dict[int, TempAveragedSeries],
    out_dir: Path,
    active_count_threshold: float = 0.5,
    low_count_max_threshold: float = 5.0,
    borderline_max_threshold: float = 10.0,
    high_seed_cv_threshold: float = 0.7,
    high_temporal_cv_threshold: float = 1.0,
    high_roughness_threshold: float = 0.8,
    borderline_seed_cv_threshold: float = 1.0,
    borderline_temporal_cv_threshold: float = 1.5,
    intermittent_mean_threshold: float = 2.0,
    intermittent_active_fraction_threshold: float = 0.35,
    intermittent_seed_cv_threshold: float = 0.5,
) -> None:
    """Write low-count/high-fluctuation species diagnostics and a conservative recommendation table."""
    import numpy as np

    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    metric_fields = [
        "category",
        "species_index",
        "formula",
        "smiles",
        "mean_count_all_temp_time",
        "active_mean_count_ge_0p5",
        "max_count_all_temp_time",
        "max_count_temp_K",
        "active_fraction_ge_0p5",
        "seed_cv_p50_active",
        "seed_cv_p90_active",
        "seed_cv_max_active",
        "temporal_cv_all",
        "roughness_p90_step_norm",
        "max_final_cv",
        "max_final_cv_temp_K",
        "plot_file",
        "reason",
    ]
    per_temp_fields = [
        "temperature_K",
        "species_index",
        "formula",
        "smiles",
        "temp_mean_count",
        "temp_max_count",
        "temp_final_mean",
        "temp_final_std",
        "temp_final_cv",
        "temp_active_fraction_ge_0p5",
        "temp_seed_cv_p90_active",
        "temp_temporal_cv",
    ]

    category_order = {
        "unstable_low_count": 0,
        "intermittent_low_count": 1,
        "borderline_low_count_unstable": 2,
        "absent_or_trace": 3,
        "stable_or_abundant": 4,
    }
    rows: List[Dict[str, object]] = []
    per_temp_rows: List[Dict[str, object]] = []

    for idx, smi in enumerate(species):
        formula = str(species_info.get(smi, {}).get("formula", ""))
        all_mean: List[np.ndarray] = []
        all_std: List[np.ndarray] = []
        active_cv_values: List[float] = []
        roughness_values: List[float] = []
        max_count = -1.0
        max_count_temp: Optional[int] = None
        max_final_cv = -1.0
        max_final_cv_temp: Optional[int] = None

        for t in temps:
            s = series_by_temp.get(t)
            if not s:
                continue

            y = np.asarray(s.mean[:, idx], dtype="float64")
            sd = np.asarray(s.std[:, idx], dtype="float64")
            all_mean.append(y)
            all_std.append(sd)

            temp_max = float(np.max(y)) if y.size else 0.0
            if temp_max > max_count:
                max_count = temp_max
                max_count_temp = t

            finals = np.asarray(s.seed_final[:, idx], dtype="float64")
            final_mean = float(finals.mean()) if finals.size else 0.0
            final_std = float(finals.std(ddof=0)) if finals.size else 0.0
            final_cv = final_std / (final_mean + 1e-9)
            if final_cv > max_final_cv:
                max_final_cv = final_cv
                max_final_cv_temp = t

            active = y >= active_count_threshold
            cv = np.divide(sd, y, out=np.full_like(y, np.nan, dtype="float64"), where=y > 0)
            finite_active_cv = active & np.isfinite(cv)
            if finite_active_cv.any():
                active_cv_values.extend(float(v) for v in cv[finite_active_cv])
                if y.size > 1:
                    dy = np.abs(np.diff(y))
                    denom = np.maximum((y[:-1] + y[1:]) * 0.5, active_count_threshold)
                    roughness_values.extend(float(v) for v in (dy / denom))

            temp_mean = float(np.mean(y)) if y.size else 0.0
            temp_temporal_cv = float(np.std(y) / (temp_mean + 1e-9)) if temp_mean > 0 else 0.0
            per_temp_rows.append(
                {
                    "temperature_K": t,
                    "species_index": idx,
                    "formula": formula,
                    "smiles": smi,
                    "temp_mean_count": temp_mean,
                    "temp_max_count": temp_max,
                    "temp_final_mean": final_mean,
                    "temp_final_std": final_std,
                    "temp_final_cv": final_cv,
                    "temp_active_fraction_ge_0p5": float(np.mean(active)) if y.size else 0.0,
                    "temp_seed_cv_p90_active": _percentile_or_default(cv[finite_active_cv].tolist(), 90),
                    "temp_temporal_cv": temp_temporal_cv,
                }
            )

        if all_mean:
            all_y = np.concatenate(all_mean)
            active_global = all_y >= active_count_threshold
            mean_count = float(np.mean(all_y))
            active_mean = float(np.mean(all_y[active_global])) if active_global.any() else 0.0
            active_fraction = float(np.mean(active_global))
            temporal_cv = float(np.std(all_y) / (mean_count + 1e-9)) if mean_count > 0 else 0.0
        else:
            mean_count = 0.0
            active_mean = 0.0
            max_count = 0.0
            active_fraction = 0.0
            temporal_cv = 0.0

        seed_cv_p50 = _percentile_or_default(active_cv_values, 50)
        seed_cv_p90 = _percentile_or_default(active_cv_values, 90)
        seed_cv_max = max(active_cv_values) if active_cv_values else 0.0
        roughness_p90 = _percentile_or_default(roughness_values, 90)
        max_final_cv_out = max_final_cv if max_final_cv >= 0 else 0.0

        if max_count < active_count_threshold:
            category = "absent_or_trace"
            reason = "all/near-zero over the averaged 5 ns trajectories"
        elif max_count <= low_count_max_threshold and (
            seed_cv_p90 >= high_seed_cv_threshold
            or max_final_cv_out >= high_seed_cv_threshold
            or temporal_cv >= high_temporal_cv_threshold
            or roughness_p90 >= high_roughness_threshold
        ):
            category = "unstable_low_count"
            reason = "max count is low and seed/temporal fluctuation is high"
        elif mean_count <= intermittent_mean_threshold and active_fraction <= intermittent_active_fraction_threshold and (
            seed_cv_p90 >= intermittent_seed_cv_threshold or temporal_cv >= high_temporal_cv_threshold
        ):
            category = "intermittent_low_count"
            reason = "low mean count, sparse active windows, and high fluctuation"
        elif max_count <= borderline_max_threshold and (
            seed_cv_p90 >= borderline_seed_cv_threshold or temporal_cv >= borderline_temporal_cv_threshold
        ):
            category = "borderline_low_count_unstable"
            reason = "borderline low max count with strong fluctuation"
        else:
            category = "stable_or_abundant"
            reason = ""

        plot_file = f"{idx:02d}_{sanitize_filename(formula)}_{sanitize_filename(smi, max_len=60)}.png"
        rows.append(
            {
                "category": category,
                "species_index": idx,
                "formula": formula,
                "smiles": smi,
                "mean_count_all_temp_time": mean_count,
                "active_mean_count_ge_0p5": active_mean,
                "max_count_all_temp_time": max_count,
                "max_count_temp_K": max_count_temp if max_count_temp is not None else "",
                "active_fraction_ge_0p5": active_fraction,
                "seed_cv_p50_active": seed_cv_p50,
                "seed_cv_p90_active": seed_cv_p90,
                "seed_cv_max_active": seed_cv_max,
                "temporal_cv_all": temporal_cv,
                "roughness_p90_step_norm": roughness_p90,
                "max_final_cv": max_final_cv_out,
                "max_final_cv_temp_K": max_final_cv_temp if max_final_cv_temp is not None else "",
                "plot_file": plot_file,
                "reason": reason,
            }
        )

    rows.sort(
        key=lambda r: (
            category_order.get(str(r["category"]), 99),
            float(r["max_count_all_temp_time"]),
            -float(r["seed_cv_p90_active"]),
            -float(r["temporal_cv_all"]),
        )
    )

    def write_rows(path: Path, fieldnames: Sequence[str], rows_to_write: Sequence[Dict[str, object]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for row in rows_to_write:
                w.writerow(row)

    write_rows(tables_dir / "unstable_low_count_species_metrics.csv", metric_fields, rows)
    write_rows(tables_dir / "unstable_low_count_species_per_temp_metrics.csv", per_temp_fields, per_temp_rows)

    selected_categories = {
        "unstable_low_count",
        "intermittent_low_count",
        "borderline_low_count_unstable",
        "absent_or_trace",
    }
    selected_rows = [r for r in rows if str(r["category"]) in selected_categories]
    write_rows(tables_dir / "unstable_low_count_species_selected.csv", metric_fields, selected_rows)

    recommended_categories = {"unstable_low_count", "borderline_low_count_unstable"}
    recommended_rows = [r for r in rows if str(r["category"]) in recommended_categories]
    write_rows(tables_dir / "recommended_unstable_low_count_species.csv", metric_fields, recommended_rows)

    watchlist_rows = [r for r in rows if str(r["category"]) == "intermittent_low_count"]
    write_rows(tables_dir / "watchlist_intermittent_species_not_low_max.csv", metric_fields, watchlist_rows)


def analyze_reaction_occurrences(
    unified_csv: Path,
    out_dir: Path,
    temps: Sequence[int],
    occasional_N_threshold: int,
) -> None:
    import pandas as pd

    df = pd.read_csv(unified_csv)
    n_cols = [f"N_{t}K" for t in temps if f"N_{t}K" in df.columns]
    if not n_cols:
        raise FileNotFoundError(f"No N_<T>K columns found in {unified_csv}")

    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    out_reaction = tables_dir / "reaction_occurrences.csv"

    keep_cols = ["reaction_id", "formula", "temps_present", "stage", "total_N"] + n_cols
    for c in keep_cols:
        if c not in df.columns:
            df[c] = ""
    df_out = df[keep_cols].copy()
    df_out.to_csv(out_reaction, index=False)

    # Occasional reactions: any temperature with 0 < N <= threshold
    occasional_mask = None
    for c in n_cols:
        mask = (df_out[c].astype(float) > 0) & (df_out[c].astype(float) <= occasional_N_threshold)
        occasional_mask = mask if occasional_mask is None else (occasional_mask | mask)
    occasional_df = df_out[occasional_mask].copy() if occasional_mask is not None else df_out.iloc[0:0].copy()
    occasional_df.to_csv(tables_dir / "occasional_reactions.csv", index=False)

    # Per-temperature summary
    summary: Dict[str, object] = {}
    for t in temps:
        col = f"N_{t}K"
        if col not in df_out.columns:
            continue
        vals = df_out[col].astype(float)
        present = vals[vals > 0]
        summary[f"{t}K"] = {
            "n_reactions_total": int(len(df_out)),
            "n_present": int((vals > 0).sum()),
            "total_N": float(vals.sum()),
            "n_occasional_leq_threshold": int(((vals > 0) & (vals <= occasional_N_threshold)).sum()),
            "threshold": occasional_N_threshold,
            "min_N_nonzero": float(present.min()) if len(present) else 0.0,
            "median_N_nonzero": float(present.median()) if len(present) else 0.0,
            "max_N": float(vals.max()) if len(vals) else 0.0,
        }
    (tables_dir / "reaction_occurrence_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Histogram plots
    _configure_matplotlib_cache(out_dir)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plots_dir = out_dir / "reaction_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for ax, t in zip(axes, temps):
        col = f"N_{t}K"
        if col not in df_out.columns:
            ax.axis("off")
            continue
        vals = df_out[col].astype(float).to_numpy()
        vals = vals[vals > 0]
        if len(vals) == 0:
            ax.set_title(f"{t}K (no reactions)")
            ax.axis("off")
            continue
        logv = np.log10(vals)
        ax.hist(logv, bins=30, color="steelblue", alpha=0.85)
        ax.set_title(f"{t}K log10(N), n={len(vals)}")
        ax.set_xlabel("log10(N)")
        ax.set_ylabel("count")
        ax.grid(True, alpha=0.2)
    for ax in axes[len(temps) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(plots_dir / "reaction_occurrence_hist_log10N.png", dpi=200)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot species time evolution and reaction occurrences for unified network")
    parser.add_argument("--data-root", default="Total_required_remote_data", help="Input data root")
    parser.add_argument("--gml", default="Merge_temperature_test_2/unified_reaction_network.gml", help="Unified network GML")
    parser.add_argument("--unified-csv", default="Merge_temperature_test_2/unified_reaction_network.csv", help="Unified network CSV")
    parser.add_argument("--out-dir", default="Merge_temperature_test_2/dynamics_analysis", help="Output directory")
    parser.add_argument("--temps", nargs="*", type=int, default=None, help="Temperatures to include")
    parser.add_argument("--clean", action="store_true", help="Delete existing outputs under --out-dir before writing")

    parser.add_argument("--expected-seeds", type=int, default=3, help="Expected concatenated seeds in spec.tab")
    parser.add_argument("--marker-smiles", default="[S][S]", help="Marker species used for seed boundary detection")
    parser.add_argument("--jump-ratio", type=float, default=0.5, help="Jump threshold ratio for marker boundary detection")
    parser.add_argument("--min-jump", type=int, default=10, help="Minimum absolute jump for boundary detection")

    parser.add_argument("--plot-downsample", type=int, default=1, help="Downsample factor for plotting (default: 1)")
    parser.add_argument("--occasional-N-threshold", type=int, default=5, help="Occasional reaction threshold (0 < N <= threshold)")

    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.clean:
        clean_output_dir(out_dir)
    else:
        (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    temps = args.temps or discover_temperatures(data_root)
    if not temps:
        raise FileNotFoundError(f"No temperature folders found under {data_root}")

    species, species_info = load_unified_species_from_gml(Path(args.gml))

    import numpy as np
    import pandas as pd

    series_by_temp: Dict[int, TempAveragedSeries] = {}
    seed_seg_info: Dict[str, object] = {}

    for t in temps:
        spec_path = data_root / f"{t}K_0.2" / "Merge_seed" / f"merged_{t}K.spec.tab"
        if not spec_path.exists():
            raise FileNotFoundError(f"Missing spec.tab: {spec_path}")

        targets = set(species)
        targets.add(args.marker_smiles)
        smiles_line = read_second_line_smiles(spec_path)
        idx_map = find_column_indices_from_smiles_line(smiles_line, targets)

        missing = sorted(s for s in species if s not in idx_map)
        if missing:
            # Missing species for this temperature will be filled with zeros.
            (out_dir / "tables" / f"missing_species_{t}K.txt").write_text("\n".join(missing), encoding="utf-8")

        df = read_selected_columns_from_spec_tab(
            spec_path=spec_path,
            smiles_to_idx=idx_map,
            target_smiles=species,
            marker_smiles=args.marker_smiles,
        )

        time, mean, std, seed_final, boundaries, n_seeds_used = average_across_seeds(
            df=df,
            species=species,
            marker_smiles=args.marker_smiles,
            expected_seeds=args.expected_seeds,
            jump_ratio=args.jump_ratio,
            min_jump=args.min_jump,
        )

        series_by_temp[t] = TempAveragedSeries(
            temperature=t,
            time=time,
            mean=mean,
            std=std,
            seed_final=seed_final,
            boundaries=boundaries,
            n_seeds_used=n_seeds_used,
        )

        seed_seg_info[f"{t}K"] = {
            "spec_path": str(spec_path),
            "n_rows": int(len(df)),
            "marker_smiles": args.marker_smiles,
            "boundaries_row_index": boundaries,
            "n_seeds_used": n_seeds_used,
            "time_end_total": float(df["time"].iloc[-1]),
        }

        # Cache averaged series for quick reload
        np.savez_compressed(
            out_dir / "tables" / f"avg_series_{t}K.npz",
            time=time,
            mean=mean,
            std=std,
            seed_final=seed_final,
            species=np.array(list(species), dtype=object),
        )

    (out_dir / "tables" / "seed_segmentation_summary.json").write_text(
        json.dumps(seed_seg_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    plot_species_trends(
        out_dir=out_dir,
        species=species,
        species_info=species_info,
        temps=temps,
        series_by_temp=series_by_temp,
        downsample=max(1, int(args.plot_downsample)),
    )

    write_species_stability_table(
        out_csv=out_dir / "tables" / "species_stability_cv_final.csv",
        species=species,
        species_info=species_info,
        temps=temps,
        series_by_temp=series_by_temp,
    )

    classify_unstable_low_count_species(
        species=species,
        species_info=species_info,
        temps=temps,
        series_by_temp=series_by_temp,
        out_dir=out_dir,
    )

    analyze_reaction_occurrences(
        unified_csv=Path(args.unified_csv),
        out_dir=out_dir,
        temps=temps,
        occasional_N_threshold=int(args.occasional_N_threshold),
    )

    print(f"Done. Outputs in: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
