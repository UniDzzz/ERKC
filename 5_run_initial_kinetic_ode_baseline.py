#!/usr/bin/env python3
"""
Baseline deterministic ODE simulation for the pruned unified reaction network.

Goal
----
Use the temperature-specific rate constants k(T) from a unified reaction
network CSV to integrate the ODE state species defined by the companion GML.
to integrate a mass-action ODE system (reactant orders = 1 per appearance),
and compare predicted species counts vs the matching seed-averaged RMD
"truth" columns from:
  Merge_temperature_test_2/dynamics_analysis/tables/avg_series_<T>K.npz

Outputs (under --out-dir):
  <T>K/
    - ode_vs_rmd_counts.csv
    - ode_pred_counts.npz
    - error_by_species.csv
    - error_summary.json
    - plots_linear/*.png
  - error_summary_all_temperatures.csv

Notes
-----
- k values are computed by ChemTraYzer analyzing.py with reaction orders assumed 1;
  we keep the same assumption here.
- Species concentrations are in mol/cm^3, time in seconds. Counts are recovered by:
    N = C * NA * V_cm3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

AVOGADRO = 6.02214076e23  # molecules / mol


def _configure_matplotlib_cache(out_dir: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(out_dir / ".mplconfig"))


def sanitize_filename(text: str, max_len: int = 120) -> str:
    out = re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_")
    if len(out) > max_len:
        out = out[:max_len]
    return out or "item"


def parse_work_header(reac_path: Path) -> Tuple[int, float, float]:
    """
    Parse the first line of *.reac: "WORK <T> <Vol_A3> <dt_fs>"
    Returns (T_K, Vol_A3, dt_fs)
    """
    line = reac_path.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
    m = re.match(r"^WORK\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s*$", line)
    if not m:
        raise ValueError(f"Unrecognized WORK header in {reac_path}: {line!r}")
    return int(m.group(1)), float(m.group(2)), float(m.group(3))


def load_species_from_avg_npz(npz_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(npz_path, allow_pickle=True)
    time_steps = np.asarray(z["time"], dtype="float64")
    mean = np.asarray(z["mean"], dtype="float64")
    seed_final = np.asarray(z["seed_final"], dtype="float64")
    species = np.asarray(z["species"], dtype=object)
    return time_steps, mean, seed_final, species


def load_species_order_from_gml(gml_path: Path) -> List[str]:
    """Return ODE state species from the network GML node order."""
    import networkx as nx

    G = nx.read_gml(gml_path)
    species: List[str] = []
    for node, data in G.nodes(data=True):
        smi = str(data.get("smiles", node))
        species.append(smi)

    dupes = sorted([s for s, c in Counter(species).items() if c > 1])
    if dupes:
        raise ValueError(f"Duplicate species in {gml_path}: {dupes[:10]}")
    return species


def load_formula_map_from_gml(gml_path: Path) -> Dict[str, str]:
    import networkx as nx

    G = nx.read_gml(gml_path)
    out: Dict[str, str] = {}
    for n, data in G.nodes(data=True):
        smi = str(data.get("smiles", n))
        out[smi] = str(data.get("formula", "") or "")
    return out


def project_counts_to_species(
    counts: np.ndarray,
    observed_species: Sequence[object],
    target_species: Sequence[str],
    source_path: Path,
) -> np.ndarray:
    """Project avg_series counts onto the ODE species taken from the GML."""
    observed = [str(s) for s in observed_species]
    duplicate_observed = sorted([s for s, c in Counter(observed).items() if c > 1])
    if duplicate_observed:
        raise ValueError(f"Duplicate species in {source_path}: {duplicate_observed[:10]}")

    observed_idx = {s: i for i, s in enumerate(observed)}
    missing = [s for s in target_species if s not in observed_idx]
    if missing:
        raise KeyError(
            f"{source_path} is missing {len(missing)} GML species needed for ODE state: {missing[:10]}"
        )

    cols = [observed_idx[s] for s in target_species]
    return np.asarray(counts[:, cols], dtype="float64")


def discover_temperatures_from_npz(tables_dir: Path) -> List[int]:
    temps: List[int] = []
    for p in tables_dir.glob("avg_series_*K.npz"):
        m = re.search(r"avg_series_(\d+)K\.npz$", p.name)
        if not m:
            continue
        temps.append(int(m.group(1)))
    return sorted(temps)


@dataclass(frozen=True)
class ReactionSystem:
    species: List[str]
    formula_by_smiles: Dict[str, str]
    reactant_indices: List[np.ndarray]
    reactant_powers: List[np.ndarray]
    nu: np.ndarray  # (n_species, n_reactions)
    reaction_ids: List[str]


def build_reaction_system(unified_csv: Path, gml_path: Path, species_order: Sequence[str]) -> ReactionSystem:
    df = pd.read_csv(unified_csv)
    species = [str(s) for s in species_order]
    idx = {s: i for i, s in enumerate(species)}

    formula_by_smiles = load_formula_map_from_gml(gml_path)

    reactant_indices: List[np.ndarray] = []
    reactant_powers: List[np.ndarray] = []
    nu = np.zeros((len(species), len(df)), dtype="float64")
    reaction_ids: List[str] = []

    def parse_list(v: object) -> List[str]:
        if v is None:
            return []
        if isinstance(v, float) and pd.isna(v):
            return []
        s = str(v).strip()
        if not s:
            return []
        return [x for x in s.split(",") if x]

    for j, (_, r) in enumerate(df.iterrows()):
        rid = str(r["reaction_id"])
        reaction_ids.append(rid)

        reactants = parse_list(r.get("reactants"))
        products = parse_list(r.get("products"))

        rc = Counter(reactants)
        pc = Counter(products)

        # Stoichiometry
        for smi, c in pc.items():
            if smi not in idx:
                raise KeyError(f"Species {smi!r} in products not in species_order")
            nu[idx[smi], j] += float(c)
        for smi, c in rc.items():
            if smi not in idx:
                raise KeyError(f"Species {smi!r} in reactants not in species_order")
            nu[idx[smi], j] -= float(c)

        r_idx = np.array([idx[smi] for smi in rc.keys()], dtype=int)
        r_pow = np.array([float(v) for v in rc.values()], dtype="float64")
        reactant_indices.append(r_idx)
        reactant_powers.append(r_pow)

    return ReactionSystem(
        species=species,
        formula_by_smiles=formula_by_smiles,
        reactant_indices=reactant_indices,
        reactant_powers=reactant_powers,
        nu=nu,
        reaction_ids=reaction_ids,
    )


def build_k_vector(df: "pd.DataFrame", temperature_k: int) -> np.ndarray:
    col = f"k_{temperature_k}K"
    if col not in df.columns:
        raise KeyError(f"Missing column {col} in unified CSV")
    k = np.asarray(df[col].to_numpy(dtype="float64"), dtype="float64")
    k[~np.isfinite(k)] = 0.0
    k[k < 0] = 0.0
    return k


def make_rhs(system: ReactionSystem, k: np.ndarray):
    nu = system.nu
    reactant_indices = system.reactant_indices
    reactant_powers = system.reactant_powers
    n_reactions = len(reactant_indices)

    def rhs(_t: float, C: np.ndarray) -> np.ndarray:
        C = np.clip(C, 0.0, None)
        rates = np.zeros(n_reactions, dtype="float64")
        for j in range(n_reactions):
            kj = k[j]
            if kj <= 0.0:
                continue
            idxs = reactant_indices[j]
            pows = reactant_powers[j]
            if idxs.size == 0:
                continue
            prod = 1.0
            for si, pw in zip(idxs, pows):
                ci = C[si]
                if ci <= 0.0:
                    prod = 0.0
                    break
                # integer powers (pw is float but represents multiplicity)
                prod *= ci ** pw
            rates[j] = kj * prod
        dC = nu @ rates
        return dC

    return rhs


def solve_for_temperature(
    system: ReactionSystem,
    df_rxn: "pd.DataFrame",
    temperature_k: int,
    time_steps: np.ndarray,
    true_counts: np.ndarray,
    vol_a3: float,
    dt_fs: float,
    out_dir: Path,
    rtol: float,
    atol: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib_cache(out_dir)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_species = len(system.species)
    if true_counts.shape[1] != n_species:
        raise ValueError(f"true_counts has {true_counts.shape[1]} species, expected {n_species}")

    # Convert time to seconds using dt_fs (time_steps are in MD steps)
    time_s = time_steps * dt_fs * 1e-15
    t_eval = time_s
    t_end = float(t_eval[-1])

    # Initial concentrations from initial counts at t=0
    V_cm3 = vol_a3 * 1e-24
    C0 = (true_counts[0, :] / (AVOGADRO * V_cm3)).astype("float64")

    k = build_k_vector(df_rxn, temperature_k)
    rhs = make_rhs(system, k)

    # Solve (try a few methods for robustness)
    methods = ["BDF", "Radau", "LSODA"]
    sol = None
    last_err: str = ""
    for method in methods:
        try:
            sol = solve_ivp(
                rhs,
                t_span=(0.0, t_end),
                y0=C0,
                t_eval=t_eval,
                method=method,
                rtol=rtol,
                atol=atol,
            )
        except Exception as e:  # pragma: no cover
            last_err = f"{type(e).__name__}: {e}"
            sol = None
            continue
        if sol is not None and sol.success and sol.y.shape[1] == len(t_eval):
            break
        if sol is not None and not sol.success:
            last_err = str(sol.message)
            sol = None

    if sol is None:
        raise RuntimeError(f"ODE solve failed for {temperature_k}K. Last error: {last_err}")

    conc = np.clip(sol.y.T, 0.0, None)  # (T, S)
    pred_counts = conc * (AVOGADRO * V_cm3)

    # Save NPZ for reuse
    np.savez_compressed(
        out_dir / "ode_pred_counts.npz",
        time_s=t_eval,
        time_ns=t_eval * 1e9,
        species=np.array(system.species, dtype=object),
        pred_counts=pred_counts,
        true_counts=true_counts,
        temperature_K=temperature_k,
        vol_a3=vol_a3,
        dt_fs=dt_fs,
        rtol=rtol,
        atol=atol,
    )

    # Write CSV (time + (pred,true) per species)
    columns: Dict[str, np.ndarray] = {"time_ns": t_eval * 1e9}
    for i, smi in enumerate(system.species):
        columns[f"pred::{smi}"] = pred_counts[:, i]
        columns[f"true::{smi}"] = true_counts[:, i]
    df_out = pd.DataFrame(columns)
    df_out.to_csv(out_dir / "ode_vs_rmd_counts.csv", index=False)

    # Error metrics per species
    rows: List[Dict[str, object]] = []
    for i, smi in enumerate(system.species):
        diff = pred_counts[:, i] - true_counts[:, i]
        rmse = float(np.sqrt(np.mean(diff**2)))
        mae = float(np.mean(np.abs(diff)))
        max_abs = float(np.max(np.abs(diff)))
        end_abs = float(abs(diff[-1]))
        mean_true = float(np.mean(true_counts[:, i]))
        max_true = float(np.max(true_counts[:, i]))
        rows.append(
            {
                "formula": system.formula_by_smiles.get(smi, ""),
                "smiles": smi,
                "rmse": rmse,
                "mae": mae,
                "max_abs_error": max_abs,
                "end_abs_error": end_abs,
                "mean_true": mean_true,
                "max_true": max_true,
                "rmse_over_max_true": rmse / (max_true + 1e-9),
            }
        )
    df_err = pd.DataFrame(rows).sort_values(["rmse"], ascending=False)
    df_err.to_csv(out_dir / "error_by_species.csv", index=False)

    # Overall summary
    all_diff = pred_counts - true_counts
    overall = {
        "temperature_K": temperature_k,
        "n_species": n_species,
        "n_reactions": int(len(df_rxn)),
        "t_end_ns": float(t_end * 1e9),
        "rmse_all": float(np.sqrt(np.mean(all_diff**2))),
        "mae_all": float(np.mean(np.abs(all_diff))),
        "max_abs_error_all": float(np.max(np.abs(all_diff))),
        "solver": {"rtol": rtol, "atol": atol, "methods_tried": methods},
        "volume_A3": float(vol_a3),
        "dt_fs": float(dt_fs),
    }
    (out_dir / "error_summary.json").write_text(json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8")

    # Plots (linear)
    plots_dir = out_dir / "plots_linear"
    plots_dir.mkdir(parents=True, exist_ok=True)
    for old_plot in plots_dir.glob("*.png"):
        old_plot.unlink()
    for i, smi in enumerate(system.species):
        formula = system.formula_by_smiles.get(smi, "")
        title = f"{temperature_k}K | {formula} | {smi}"
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(t_eval * 1e9, true_counts[:, i], color="black", linewidth=1.2, label="RMD (avg)")
        ax.plot(t_eval * 1e9, pred_counts[:, i], color="tab:red", linewidth=1.2, linestyle="--", label="ODE baseline")
        ax.set_title(title)
        ax.set_xlabel("t (ns)")
        ax.set_ylabel("Count")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fname = f"{i:02d}_{sanitize_filename(formula)}_{sanitize_filename(smi, max_len=60)}.png"
        fig.savefig(plots_dir / fname, dpi=200)
        plt.close(fig)

    return df_out, df_err


def main() -> int:
    parser = argparse.ArgumentParser(description="Run baseline ODE simulation and compare to RMD trajectories")
    parser.add_argument("--unified-csv", default="Merge_temperature_test_2/unified_reaction_network.csv", help="Unified network CSV")
    parser.add_argument(
        "--gml",
        default="Merge_temperature_test_2/unified_reaction_network.gml",
        help="Unified network GML (defines ODE species order and formulas)",
    )
    parser.add_argument(
        "--tables-dir",
        default="Merge_temperature_test_2/dynamics_analysis/tables",
        help="Dynamics analysis tables dir (avg_series_<T>K.npz)",
    )
    parser.add_argument("--data-root", default="Total_required_remote_data", help="Root containing per-temperature folders")
    parser.add_argument(
        "--out-dir",
        default="Merge_temperature_test_2/Inital_kinetic_ODE_resluts",
        help="Output directory",
    )
    parser.add_argument("--temps", nargs="*", type=int, default=None, help="Temperatures to run (default: from npz files)")
    parser.add_argument("--rtol", type=float, default=1e-8, help="ODE solver relative tolerance")
    parser.add_argument("--atol", type=float, default=1e-20, help="ODE solver absolute tolerance (concentration units)")
    args = parser.parse_args()

    unified_csv = Path(args.unified_csv)
    gml = Path(args.gml)
    tables_dir = Path(args.tables_dir)
    data_root = Path(args.data_root)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    temps = args.temps or discover_temperatures_from_npz(tables_dir)
    if not temps:
        raise FileNotFoundError(f"No temperatures found from {tables_dir}")

    # The ODE state is defined by the network itself.  The RMD avg_series files
    # can contain extra observed species from an earlier, larger network, so we
    # project those trajectories onto this GML species set for comparison.
    species_order = load_species_order_from_gml(gml)

    system = build_reaction_system(unified_csv=unified_csv, gml_path=gml, species_order=species_order)
    df_rxn = pd.read_csv(unified_csv)

    all_err_rows: List[Dict[str, object]] = []
    overall_rows: List[Dict[str, object]] = []

    for t in temps:
        npz_path = tables_dir / f"avg_series_{t}K.npz"
        time_steps, mean_counts_all, _seed_final, species = load_species_from_avg_npz(npz_path)
        mean_counts = project_counts_to_species(
            counts=mean_counts_all,
            observed_species=species.tolist(),
            target_species=system.species,
            source_path=npz_path,
        )

        reac_path = data_root / f"{t}K_0.2" / "seed1" / "bonds.reaxff.reac"
        if not reac_path.exists():
            raise FileNotFoundError(f"Missing {reac_path} (needed for WORK header dt/volume)")
        t_hdr, vol_a3, dt_fs = parse_work_header(reac_path)
        if int(t_hdr) != int(t):
            raise ValueError(f"Temperature mismatch: folder {t}K but header has {t_hdr}K in {reac_path}")

        t_out_dir = out_root / f"{t}K"
        _df_ts, df_err = solve_for_temperature(
            system=system,
            df_rxn=df_rxn,
            temperature_k=int(t),
            time_steps=time_steps,
            true_counts=mean_counts,
            vol_a3=vol_a3,
            dt_fs=dt_fs,
            out_dir=t_out_dir,
            rtol=float(args.rtol),
            atol=float(args.atol),
        )
        overall_rows.append(json.loads((t_out_dir / "error_summary.json").read_text(encoding="utf-8")))

        for _, r in df_err.iterrows():
            all_err_rows.append(
                {
                    "temperature_K": int(t),
                    "formula": r["formula"],
                    "smiles": r["smiles"],
                    "rmse": float(r["rmse"]),
                    "mae": float(r["mae"]),
                    "max_abs_error": float(r["max_abs_error"]),
                    "end_abs_error": float(r["end_abs_error"]),
                    "mean_true": float(r["mean_true"]),
                    "max_true": float(r["max_true"]),
                    "rmse_over_max_true": float(r["rmse_over_max_true"]),
                }
            )

    df_all = pd.DataFrame(all_err_rows).sort_values(["temperature_K", "rmse"], ascending=[True, False])
    df_all.to_csv(out_root / "error_summary_all_temperatures.csv", index=False)

    df_overall = pd.DataFrame(overall_rows).sort_values("temperature_K")
    df_overall.to_csv(out_root / "overall_error_by_temperature.csv", index=False)

    print(f"Done. Outputs in: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
