
"""Element-reservoir kinetic closure for Mo/O/S system.

1. keep the filtered visible real network fixed;
2. add a visible nullspace closure basis for A^T z = 0;
3. add a three-element hidden bank, H_Mo/H_O/H_S, with bidirectional boundary
   atomization/reassembly.

The first implementation intentionally uses a pseudo-first-order availability
law for nullspace reactions and a bounded inventory availability law for bank
reassembly. This follows the Strategy4 recommendation to test the physical
skeleton before forcing a high-order Cantera-compatible mass-action form.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import lsq_linear

from fit_effective_kinetics_observation_aligned import (
    AVOGADRO,
    _compute_real_net_flux_timeseries,
    build_k_vector,
    build_reaction_system,
    load_species_from_avg_npz,
    parse_work_header,
    sanitize_filename,
)
from fit_conservative_hidden_pool import case_paths, smooth_timeseries
from fit_strategy3_minimal_packet_closure import (
    load_visible_species_from_baseline,
    real_rhs,
)


TEMPS = (900, 1050, 1200, 1350, 1500, 1650)
ELEMENTS = ("Mo", "O", "S")
RATE_CAP = 1.0e100
CONC_CAP = 1.0e6


@dataclass(frozen=True)
class EBNSCCandidate:
    candidate_id: str
    kind: str
    reactants: Tuple[int, ...]
    products: Tuple[int, ...]
    nu_visible: Tuple[float, ...]
    nu_hidden: Tuple[float, float, float]
    basis_index: int = -1
    species_index: int = -1
    source: str = ""


def tuple_counts(items: Iterable[int]) -> Tuple[Tuple[int, int], ...]:
    return tuple(sorted(Counter(int(x) for x in items).items()))


def make_nu(n_species: int, reactants: Sequence[int], products: Sequence[int]) -> Tuple[float, ...]:
    nu = np.zeros(n_species, dtype="float64")
    for i, c in Counter(int(x) for x in products).items():
        nu[i] += float(c)
    for i, c in Counter(int(x) for x in reactants).items():
        nu[i] -= float(c)
    return tuple(float(x) for x in nu.tolist())


def find_unit_element_pivots(element_counts: np.ndarray, species: Sequence[str]) -> Dict[str, int]:
    pivots: Dict[str, int] = {}
    for e_i, elem in enumerate(ELEMENTS):
        target = np.zeros(3, dtype=int)
        target[e_i] = 1
        matches = np.where(np.all(element_counts == target.reshape(1, 3), axis=1))[0]
        if matches.size == 0:
            raise ValueError(
                "Strategy4 v1 expects visible unit element species for a sparse "
                f"integer nullspace basis; missing {elem}. Species list contains: {list(species)}"
            )
        pivots[elem] = int(matches[0])
    return pivots


def build_kernel_basis_candidates(
    *,
    species: Sequence[str],
    element_counts: np.ndarray,
    pivots: Dict[str, int],
) -> Tuple[List[EBNSCCandidate], pd.DataFrame]:
    n_species = len(species)
    pivot_indices = set(pivots.values())
    rows: List[Dict[str, object]] = []
    candidates: List[EBNSCCandidate] = []
    basis_id = 0

    for j, atoms in enumerate(np.asarray(element_counts, dtype=int)):
        if j in pivot_indices:
            continue
        if int(np.sum(atoms)) <= 0:
            continue

        z = np.zeros(n_species, dtype=int)
        z[j] = 1
        for e_i, elem in enumerate(ELEMENTS):
            z[pivots[elem]] -= int(atoms[e_i])
        if not np.all(element_counts.T @ z == 0):
            raise AssertionError(f"Internal nullspace construction failed for {species[j]}")

        z_pos = np.where(z > 0)[0]
        z_neg = np.where(z < 0)[0]
        reactants_fwd: List[int] = []
        products_fwd: List[int] = []
        for idx in z_neg:
            reactants_fwd.extend([int(idx)] * int(-z[idx]))
        for idx in z_pos:
            products_fwd.extend([int(idx)] * int(z[idx]))
        reactants_rev = list(products_fwd)
        products_rev = list(reactants_fwd)

        base = f"kern_{basis_id:03d}_{sanitize_filename(species[j], max_len=45)}"
        candidates.append(
            EBNSCCandidate(
                candidate_id=f"{base}_assemble",
                kind="kernel_basis_assemble",
                reactants=tuple(reactants_fwd),
                products=tuple(products_fwd),
                nu_visible=make_nu(n_species, reactants_fwd, products_fwd),
                nu_hidden=(0.0, 0.0, 0.0),
                basis_index=basis_id,
                species_index=j,
                source=species[j],
            )
        )
        candidates.append(
            EBNSCCandidate(
                candidate_id=f"{base}_decompose",
                kind="kernel_basis_decompose",
                reactants=tuple(reactants_rev),
                products=tuple(products_rev),
                nu_visible=make_nu(n_species, reactants_rev, products_rev),
                nu_hidden=(0.0, 0.0, 0.0),
                basis_index=basis_id,
                species_index=j,
                source=species[j],
            )
        )
        rows.append(
            {
                "basis_index": int(basis_id),
                "source_species": species[j],
                "source_formula_atoms_Mo": int(atoms[0]),
                "source_formula_atoms_O": int(atoms[1]),
                "source_formula_atoms_S": int(atoms[2]),
                "z_nonzero": ";".join(f"{species[i]}:{int(z[i])}" for i in np.where(z != 0)[0]),
                "forward_reactants": ",".join(species[i] for i in reactants_fwd),
                "forward_products": ",".join(species[i] for i in products_fwd),
                "reverse_reactants": ",".join(species[i] for i in reactants_rev),
                "reverse_products": ",".join(species[i] for i in products_rev),
                "l1_norm": int(np.sum(np.abs(z))),
                "support_size": int(np.count_nonzero(z)),
            }
        )
        basis_id += 1

    return candidates, pd.DataFrame(rows)


def build_boundary_bank_candidates(
    *,
    species: Sequence[str],
    element_counts: np.ndarray,
) -> List[EBNSCCandidate]:
    n_species = len(species)
    candidates: List[EBNSCCandidate] = []
    for i, atoms in enumerate(np.asarray(element_counts, dtype=int)):
        if int(np.sum(atoms)) <= 0:
            continue
        base = f"bank_{i:02d}_{sanitize_filename(species[i], max_len=45)}"
        nu_out = np.zeros(n_species, dtype="float64")
        nu_out[i] = -1.0
        candidates.append(
            EBNSCCandidate(
                candidate_id=f"{base}_out",
                kind="bank_out",
                reactants=(i,),
                products=tuple(),
                nu_visible=tuple(float(x) for x in nu_out.tolist()),
                nu_hidden=tuple(float(x) for x in atoms.tolist()),
                species_index=i,
                source=species[i],
            )
        )
        nu_in = np.zeros(n_species, dtype="float64")
        nu_in[i] = 1.0
        candidates.append(
            EBNSCCandidate(
                candidate_id=f"{base}_in",
                kind="bank_in",
                reactants=tuple(),
                products=(i,),
                nu_visible=tuple(float(x) for x in nu_in.tolist()),
                nu_hidden=tuple(float(-x) for x in atoms.tolist()),
                species_index=i,
                source=species[i],
            )
        )
    return candidates


def availability_from_counts(C: np.ndarray, reactants: Sequence[int]) -> float:
    if not reactants:
        return 1.0
    counts = tuple_counts(reactants)
    vals = []
    for idx, coeff in counts:
        ci = float(C[int(idx)])
        if ci <= 0.0:
            return 0.0
        vals.append(ci / float(coeff))
    vals_arr = np.asarray(vals, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_sum = np.sum(1.0 / np.maximum(vals_arr, 1.0e-300))
    if not np.isfinite(inv_sum) or inv_sum <= 0.0:
        return 0.0
    return float(1.0 / inv_sum)


def availability_series(C_sample: np.ndarray, reactants: Sequence[int]) -> np.ndarray:
    if not reactants:
        return np.ones(C_sample.shape[0], dtype="float64")
    counts = tuple_counts(reactants)
    vals = []
    for idx, coeff in counts:
        vals.append(np.asarray(C_sample[:, int(idx)], dtype="float64") / float(coeff))
    V = np.vstack(vals).T
    positive = np.all(V > 0.0, axis=1)
    out = np.zeros(C_sample.shape[0], dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = np.sum(1.0 / np.maximum(V[positive, :], 1.0e-300), axis=1)
    good = np.isfinite(denom) & (denom > 0.0)
    tmp = np.zeros(np.count_nonzero(positive), dtype="float64")
    tmp[good] = 1.0 / denom[good]
    out[positive] = tmp
    return out


def bank_rho_series(H_sample: np.ndarray, atom_vec: np.ndarray, K_conc: np.ndarray) -> np.ndarray:
    H = np.clip(np.asarray(H_sample, dtype="float64"), 0.0, None)
    atoms = np.asarray(atom_vec, dtype=int)
    rho = np.ones(H.shape[0], dtype="float64")
    for e_i in range(3):
        if int(atoms[e_i]) > 0:
            denom = float(K_conc[e_i]) + H[:, e_i]
            rho *= np.divide(H[:, e_i], denom, out=np.zeros(H.shape[0], dtype="float64"), where=denom > 0.0)
    return np.clip(rho, 0.0, 1.0)


def bank_rho_value(H: np.ndarray, atom_vec: np.ndarray, K_conc: np.ndarray) -> float:
    H = np.clip(np.asarray(H, dtype="float64"), 0.0, None)
    atoms = np.asarray(atom_vec, dtype=int)
    rho = 1.0
    for e_i in range(3):
        if int(atoms[e_i]) > 0:
            denom = float(K_conc[e_i]) + float(H[e_i])
            if denom <= 0.0:
                return 0.0
            rho *= float(H[e_i]) / denom
    if not np.isfinite(rho):
        return 0.0
    return float(np.clip(rho, 0.0, 1.0))


def candidate_factor_series(
    *,
    cand: EBNSCCandidate,
    C_sample: np.ndarray,
    H_sample: np.ndarray,
    element_counts: np.ndarray,
    bank_K_conc: np.ndarray,
) -> np.ndarray:
    if cand.kind == "bank_out":
        return np.asarray(C_sample[:, int(cand.species_index)], dtype="float64")
    if cand.kind == "bank_in":
        return bank_rho_series(H_sample, element_counts[int(cand.species_index), :], bank_K_conc)
    return availability_series(C_sample, cand.reactants)


def build_design_matrix(
    *,
    candidates: Sequence[EBNSCCandidate],
    C_sample: np.ndarray,
    H_sample: np.ndarray,
    element_counts: np.ndarray,
    bank_K_conc: np.ndarray,
    include_hidden_rows: bool,
) -> np.ndarray:
    n_time, n_species = C_sample.shape
    row_width = n_species + (3 if include_hidden_rows else 0)
    A = np.zeros((n_time * row_width, len(candidates)), dtype="float64")
    for j, cand in enumerate(candidates):
        factor = candidate_factor_series(
            cand=cand,
            C_sample=C_sample,
            H_sample=H_sample,
            element_counts=element_counts,
            bank_K_conc=bank_K_conc,
        )
        if not np.any(factor > 0.0):
            continue
        block = np.zeros((n_time, row_width), dtype="float64")
        block[:, :n_species] = factor.reshape(-1, 1) * np.asarray(cand.nu_visible, dtype="float64").reshape(1, -1)
        if include_hidden_rows:
            block[:, n_species:] = factor.reshape(-1, 1) * np.asarray(cand.nu_hidden, dtype="float64").reshape(1, -1)
        A[:, j] = block.reshape(-1)
    return A


def fit_nonnegative_rates(
    *,
    A: np.ndarray,
    y: np.ndarray,
    row_weights: np.ndarray,
    ridge_lambda: float,
    k_max: float,
    max_iter: int,
) -> Tuple[np.ndarray, Dict[str, object]]:
    y = np.asarray(y, dtype="float64").reshape(-1)
    A = np.asarray(A, dtype="float64")
    w = np.asarray(row_weights, dtype="float64").reshape(-1)
    finite = np.isfinite(y) & np.all(np.isfinite(A), axis=1) & np.isfinite(w) & (w > 0.0)
    rates = np.zeros(A.shape[1], dtype="float64")
    if not np.any(finite) or A.shape[1] == 0:
        return rates, {"n_used_rows": int(np.count_nonzero(finite)), "n_active_columns": 0}

    Aw = A[finite, :] * w[finite].reshape(-1, 1)
    yw = y[finite] * w[finite]
    col_norm = np.linalg.norm(Aw, axis=0)
    active = np.isfinite(col_norm) & (col_norm > 0.0)
    if not np.any(active):
        return rates, {"n_used_rows": int(Aw.shape[0]), "n_active_columns": 0}

    As = Aw[:, active] / col_norm[active].reshape(1, -1)
    y_aug = yw
    A_aug = As
    if float(ridge_lambda) > 0.0:
        reg = math.sqrt(float(ridge_lambda)) * np.eye(As.shape[1], dtype="float64")
        A_aug = np.vstack([As, reg])
        y_aug = np.concatenate([yw, np.zeros(As.shape[1], dtype="float64")])

    upper = float(k_max) * col_norm[active]
    res = lsq_linear(
        A_aug,
        y_aug,
        bounds=(np.zeros(As.shape[1], dtype="float64"), upper),
        method="trf",
        tol=1e-8,
        max_iter=int(max_iter),
        lsmr_tol="auto",
        verbose=0,
    )
    rates[np.where(active)[0]] = np.asarray(res.x, dtype="float64") / col_norm[active]
    rates = np.clip(rates, 0.0, float(k_max))
    pred = A @ rates
    resid = pred - y
    return rates, {
        "cost": float(res.cost),
        "optimality": float(res.optimality),
        "status": int(res.status),
        "n_iter": int(res.nit),
        "n_used_rows": int(Aw.shape[0]),
        "n_active_columns": int(np.count_nonzero(active)),
        "derivative_rmse_unweighted": float(np.sqrt(np.mean(resid[np.isfinite(resid)] ** 2))) if np.any(np.isfinite(resid)) else float("nan"),
    }


def score_candidates(
    *,
    A: np.ndarray,
    y: np.ndarray,
    row_weights: np.ndarray,
) -> np.ndarray:
    y = np.asarray(y, dtype="float64").reshape(-1)
    w = np.asarray(row_weights, dtype="float64").reshape(-1)
    yw = y * w
    scores = np.zeros(A.shape[1], dtype="float64")
    for j in range(A.shape[1]):
        col = A[:, j] * w
        finite = np.isfinite(col) & np.isfinite(yw)
        if not np.any(finite):
            continue
        norm = float(np.linalg.norm(col[finite]))
        if norm <= 0.0:
            continue
        dot = float(np.dot(col[finite], yw[finite]))
        if dot > 0.0:
            scores[j] = dot / norm
    return scores


def candidate_row(c: EBNSCCandidate, species: Sequence[str], rate: float = 0.0, score: float = 0.0) -> Dict[str, object]:
    return {
        "candidate_id": c.candidate_id,
        "kind": c.kind,
        "reactants": ",".join(species[i] for i in c.reactants),
        "products": ",".join(species[i] for i in c.products),
        "nu_hidden_Mo": float(c.nu_hidden[0]),
        "nu_hidden_O": float(c.nu_hidden[1]),
        "nu_hidden_S": float(c.nu_hidden[2]),
        "basis_index": int(c.basis_index),
        "species_index": int(c.species_index),
        "source_species": c.source,
        "k_fit": float(rate),
        "selection_score": float(score),
    }


def make_rhs(
    *,
    system,
    k_real: np.ndarray,
    closure_candidates: Sequence[EBNSCCandidate],
    closure_rates: np.ndarray,
    bank_K_conc: np.ndarray,
) -> object:
    n_species = len(system.species)
    element_counts = np.asarray(system.element_counts, dtype=int)
    active = [(cand, float(k)) for cand, k in zip(closure_candidates, closure_rates) if float(k) > 0.0]

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        y = np.nan_to_num(np.asarray(y, dtype="float64"), nan=0.0, posinf=CONC_CAP, neginf=0.0)
        C = np.clip(y[:n_species], 0.0, CONC_CAP)
        H = np.clip(y[n_species:n_species + 3], 0.0, CONC_CAP)
        dC = real_rhs(system, k_real, C)
        dH = np.zeros(3, dtype="float64")

        for cand, k in active:
            if cand.kind == "bank_out":
                factor = float(C[int(cand.species_index)])
            elif cand.kind == "bank_in":
                factor = bank_rho_value(H, element_counts[int(cand.species_index), :], bank_K_conc)
            else:
                factor = availability_from_counts(C, cand.reactants)
            if factor <= 0.0:
                continue
            val = min(float(k) * factor, RATE_CAP)
            dC += np.asarray(cand.nu_visible, dtype="float64") * val
            dH += np.asarray(cand.nu_hidden, dtype="float64") * val
        return np.concatenate([dC, dH])

    return rhs


def solve_model(
    *,
    system,
    k_real: np.ndarray,
    closure_candidates: Sequence[EBNSCCandidate],
    closure_rates: np.ndarray,
    bank_K_conc: np.ndarray,
    time_s: np.ndarray,
    init_counts: np.ndarray,
    vol_a3: float,
    rtol: float,
    atol: float,
) -> Tuple[np.ndarray, np.ndarray, str]:
    V_cm3 = float(vol_a3) * 1e-24
    nscale = AVOGADRO * V_cm3
    y0 = np.concatenate([np.asarray(init_counts, dtype="float64") / nscale, np.zeros(3, dtype="float64")])
    rhs = make_rhs(
        system=system,
        k_real=k_real,
        closure_candidates=closure_candidates,
        closure_rates=closure_rates,
        bank_K_conc=bank_K_conc,
    )
    last = ""
    for method in ("BDF", "Radau", "LSODA"):
        try:
            sol = solve_ivp(
                rhs,
                (0.0, float(time_s[-1])),
                y0=y0,
                t_eval=time_s,
                method=method,
                rtol=float(rtol),
                atol=float(atol),
            )
        except Exception as exc:
            last = f"{method}: {type(exc).__name__}: {exc}"
            continue
        if sol.success and sol.y.shape[1] == len(time_s):
            conc = np.clip(sol.y.T, 0.0, None)
            return conc[:, : len(system.species)] * nscale, conc[:, len(system.species):] * nscale, method
        last = f"{method}: {getattr(sol, 'message', '')}"
    raise RuntimeError(f"ODE solve failed. Last error: {last}")


def error_tables(true_counts: np.ndarray, pred_counts: np.ndarray, species: Sequence[str], formula_by_smiles: Dict[str, str]) -> Tuple[Dict[str, float], pd.DataFrame]:
    diff = np.asarray(pred_counts, dtype="float64") - np.asarray(true_counts, dtype="float64")
    mae_by = np.mean(np.abs(diff), axis=0)
    rmse_by = np.sqrt(np.mean(diff**2, axis=0))
    rows = []
    for i, smi in enumerate(species):
        rows.append(
            {
                "smiles": smi,
                "formula": formula_by_smiles.get(smi, ""),
                "mae": float(mae_by[i]),
                "rmse": float(rmse_by[i]),
                "max_abs_error": float(np.max(np.abs(diff[:, i]))),
                "max_true": float(np.max(true_counts[:, i])),
            }
        )
    return {
        "mae_all": float(np.mean(np.abs(diff))),
        "rmse_all": float(np.sqrt(np.mean(diff**2))),
        "max_abs_error_all": float(np.max(np.abs(diff))),
    }, pd.DataFrame(rows).sort_values("mae", ascending=False)


def load_baseline_counts(paths: Dict[str, Path], T: int, species: Sequence[str], shape: Tuple[int, int]) -> Optional[np.ndarray]:
    p = paths["baseline_dir"] / f"{int(T)}K" / "ode_pred_counts.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=True)
    sp = [str(x) for x in z["species"].tolist()]
    arr = np.asarray(z["pred_counts"], dtype="float64")
    if sp == list(species) and arr.shape == shape:
        return arr
    return None


def compute_row_weights(
    *,
    residual_sample: np.ndarray,
    hdot_sample: np.ndarray,
    weight_mode: str,
    element_weight: float,
) -> Tuple[np.ndarray, np.ndarray]:
    n_species = residual_sample.shape[1]
    if str(weight_mode) == "relative":
        q_rms = np.sqrt(np.mean(residual_sample**2, axis=0))
        positive = q_rms[q_rms > 0.0]
        floor = float(np.quantile(positive, 0.25)) if positive.size else 1.0
        species_weights = 1.0 / np.maximum(q_rms, floor)
        species_weights = species_weights / max(float(np.mean(species_weights)), 1.0e-30)

        h_rms = np.sqrt(np.mean(hdot_sample**2, axis=0))
        h_pos = h_rms[h_rms > 0.0]
        h_floor = float(np.quantile(h_pos, 0.25)) if h_pos.size else 1.0
        element_weights = float(element_weight) / np.maximum(h_rms, h_floor)
        element_weights = element_weights / max(float(np.mean(element_weights)), 1.0e-30) * float(element_weight)
    else:
        species_weights = np.ones(n_species, dtype="float64")
        element_weights = np.ones(3, dtype="float64") * float(element_weight)
    return species_weights, element_weights


def compute_flux_feasibility(
    *,
    residual: np.ndarray,
    smooth_counts: np.ndarray,
    time_s: np.ndarray,
    element_counts: np.ndarray,
    nscale: float,
    temperature_k: int,
) -> Tuple[Dict[str, object], pd.DataFrame]:
    A = np.asarray(element_counts, dtype="float64")
    h_req_counts = smooth_counts[0, :] @ A - smooth_counts @ A
    h_req_conc = h_req_counts / float(nscale)
    h_clip_conc = np.maximum(h_req_conc, 0.0)
    e_dot_orig = residual @ A
    hdot_clip = np.gradient(h_clip_conc, time_s, axis=0)
    e_dot_feas = -hdot_clip

    gram_inv = np.linalg.pinv(A.T @ A)
    q_bank_orig = e_dot_orig @ gram_inv @ A.T
    q_ker = residual - q_bank_orig
    q_bank_feas = e_dot_feas @ gram_inv @ A.T
    q_feas = q_ker + q_bank_feas
    err = q_feas - residual
    denom = float(np.sqrt(np.mean(residual**2))) if residual.size else 0.0
    rmse = float(np.sqrt(np.mean(err**2))) if err.size else 0.0
    mae = float(np.mean(np.abs(err))) if err.size else 0.0
    min_hidden = np.min(h_req_counts, axis=0)
    neg_part = np.minimum(h_req_counts, 0.0)
    rows = pd.DataFrame(
        {
            "temperature_K": int(temperature_k),
            "time_ns": np.asarray(time_s, dtype="float64") * 1e9,
            "required_hidden_Mo": h_req_counts[:, 0],
            "required_hidden_O": h_req_counts[:, 1],
            "required_hidden_S": h_req_counts[:, 2],
            "clipped_hidden_Mo": h_clip_conc[:, 0] * float(nscale),
            "clipped_hidden_O": h_clip_conc[:, 1] * float(nscale),
            "clipped_hidden_S": h_clip_conc[:, 2] * float(nscale),
            "direction_error_l2": np.sqrt(np.mean(err**2, axis=1)),
        }
    )
    summary = {
        "temperature_K": int(temperature_k),
        "flux_feasibility_mae_conc_per_s": mae,
        "flux_feasibility_rmse_conc_per_s": rmse,
        "flux_feasibility_relative_rmse": rmse / max(denom, 1.0e-300),
        "stock_feasible_h0_zero": bool(np.all(h_req_counts >= -1.0e-7)),
        "min_required_hidden_Mo": float(min_hidden[0]),
        "min_required_hidden_O": float(min_hidden[1]),
        "min_required_hidden_S": float(min_hidden[2]),
        "negative_inventory_l1_atoms": float(np.sum(np.abs(neg_part))),
        "end_required_hidden_Mo": float(h_req_counts[-1, 0]),
        "end_required_hidden_O": float(h_req_counts[-1, 1]),
        "end_required_hidden_S": float(h_req_counts[-1, 2]),
    }
    return summary, rows


def plot_all_species(
    *,
    out_dir: Path,
    time_ns: np.ndarray,
    species: Sequence[str],
    formula_by_smiles: Dict[str, str],
    true_counts: np.ndarray,
    pred_counts: np.ndarray,
    baseline_counts: Optional[np.ndarray],
    temperature_k: int,
    dpi: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    plot_dir = out_dir / "plot_all"
    plot_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "all_species_overlays.pdf"
    with PdfPages(pdf_path) as pdf:
        for i, smi in enumerate(species):
            fig, ax = plt.subplots(figsize=(7.8, 2.9))
            ax.plot(time_ns, true_counts[:, i], color="black", linewidth=1.2, label="RMD avg")
            if baseline_counts is not None:
                ax.plot(time_ns, baseline_counts[:, i], color="tab:blue", linestyle=":", linewidth=1.0, label="baseline")
            ax.plot(time_ns, pred_counts[:, i], color="tab:purple", linestyle="--", linewidth=1.1, label="Strategy4")
            formula = formula_by_smiles.get(smi, "")
            ax.set_title(f"{temperature_k}K | {formula} | {smi}", fontsize=9)
            ax.set_xlabel("Time (ns)")
            ax.set_ylabel("Count")
            ax.grid(True, alpha=0.25)
            ax.legend(frameon=False, fontsize=8)
            fig.tight_layout()
            fig.savefig(plot_dir / f"{i:02d}_{sanitize_filename(formula)}_{sanitize_filename(smi, max_len=70)}.png", dpi=int(dpi))
            pdf.savefig(fig)
            plt.close(fig)


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "No rows."

    def fmt(value: object) -> str:
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(float(value)):
                return str(value)
            return f"{float(value):.4g}"
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        return str(value)

    cols = [str(c) for c in df.columns]
    rows = [[fmt(v) for v in row] for row in df.to_numpy(dtype=object)]
    widths = [len(c) for c in cols]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    header = "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cols)) + " |"
    sep = "| " + " | ".join("-" * widths[i] for i in range(len(cols))) + " |"
    body = ["| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(cols))) + " |" for row in rows]
    return "\n".join([header, sep, *body])


def fit_temperature(
    *,
    T: int,
    args: argparse.Namespace,
    paths: Dict[str, Path],
    data_root: Path,
    out_root: Path,
    system,
    df_rxn: pd.DataFrame,
    species: Sequence[str],
    candidates: Sequence[EBNSCCandidate],
    bank_K_count: np.ndarray,
) -> Tuple[Dict[str, object], Dict[str, object], pd.DataFrame]:
    time_steps, mean_all, _std, sp_all = load_species_from_avg_npz(paths["tables_dir"] / f"avg_series_{int(T)}K.npz")
    avg_species = [str(x) for x in sp_all.tolist()]
    avg_index = {s: i for i, s in enumerate(avg_species)}
    visible_idx = np.array([avg_index[s] for s in species], dtype=int)
    true_counts = np.asarray(mean_all[:, visible_idx], dtype="float64")

    T_hdr, vol_a3, dt_fs = parse_work_header(data_root / f"{int(T)}K_0.2" / "seed1" / "bonds.reaxff.reac")
    if int(T_hdr) != int(T):
        raise ValueError(f"WORK header temperature mismatch for {T}K: {T_hdr}")
    time_s = np.asarray(time_steps, dtype="float64") * float(dt_fs) * 1.0e-15
    time_ns = time_s * 1.0e9
    V_cm3 = float(vol_a3) * 1.0e-24
    nscale = AVOGADRO * V_cm3
    bank_K_conc = np.asarray(bank_K_count, dtype="float64") / nscale
    k_real = build_k_vector(df_rxn, int(T))

    smooth_counts = smooth_timeseries(true_counts, int(args.smooth_window))
    C_smooth = np.clip(smooth_counts / nscale, 0.0, None)
    real_net = _compute_real_net_flux_timeseries(system, k_eff=k_real, C_real=C_smooth)
    dCdt = np.gradient(C_smooth, time_s, axis=0)
    residual = np.nan_to_num(dCdt - real_net, nan=0.0, posinf=0.0, neginf=0.0)
    observed_deficit_counts = smooth_counts[0, :] @ system.element_counts.astype("float64") - smooth_counts @ system.element_counts.astype("float64")
    observed_deficit_conc = observed_deficit_counts / nscale
    H_proxy = np.clip(observed_deficit_conc, 0.0, None)
    hdot_target = -residual @ system.element_counts.astype("float64")

    flux_summary, flux_trace = compute_flux_feasibility(
        residual=residual,
        smooth_counts=smooth_counts,
        time_s=time_s,
        element_counts=system.element_counts,
        nscale=nscale,
        temperature_k=int(T),
    )

    sample_idx = np.arange(2, len(time_s) - 2, max(1, int(args.downsample)), dtype=int)
    if sample_idx.size > int(args.n_train):
        take = np.linspace(0, sample_idx.size - 1, int(args.n_train)).round().astype(int)
        sample_idx = sample_idx[take]
    C_sample = C_smooth[sample_idx, :]
    H_sample = H_proxy[sample_idx, :]
    residual_sample = residual[sample_idx, :]
    hdot_sample = hdot_target[sample_idx, :]

    include_hidden_rows = float(args.element_weight) > 0.0
    species_weights, element_weights = compute_row_weights(
        residual_sample=residual_sample,
        hdot_sample=hdot_sample,
        weight_mode=str(args.weight_mode),
        element_weight=float(args.element_weight),
    )
    target_block = residual_sample
    if include_hidden_rows:
        target_block = np.hstack([residual_sample, hdot_sample])
    y = target_block.reshape(-1)
    row_width = len(species) + (3 if include_hidden_rows else 0)
    row_weight_block = np.ones((len(sample_idx), row_width), dtype="float64")
    row_weight_block[:, : len(species)] = species_weights.reshape(1, -1)
    if include_hidden_rows:
        row_weight_block[:, len(species):] = element_weights.reshape(1, -1)
    row_weights = row_weight_block.reshape(-1)

    A = build_design_matrix(
        candidates=candidates,
        C_sample=C_sample,
        H_sample=H_sample,
        element_counts=system.element_counts,
        bank_K_conc=bank_K_conc,
        include_hidden_rows=include_hidden_rows,
    )
    scores = score_candidates(A=A, y=y, row_weights=row_weights)
    if int(args.max_total_candidates) > 0 and len(candidates) > int(args.max_total_candidates):
        selectable = np.where(scores > 0.0)[0]
        if selectable.size > int(args.max_total_candidates):
            selected_idx = selectable[np.argsort(scores[selectable])[::-1][: int(args.max_total_candidates)]]
        else:
            selected_idx = selectable[np.argsort(scores[selectable])[::-1]]
    else:
        selected_idx = np.arange(len(candidates), dtype=int)
    selected = [candidates[int(i)] for i in selected_idx]
    selected_scores = {candidates[int(i)].candidate_id: float(scores[int(i)]) for i in selected_idx}

    A_sel = A[:, selected_idx] if len(selected_idx) else np.zeros((A.shape[0], 0), dtype="float64")
    rates_base, fit_info = fit_nonnegative_rates(
        A=A_sel,
        y=y,
        row_weights=row_weights,
        ridge_lambda=float(args.ridge_lambda),
        k_max=float(args.k_max),
        max_iter=int(args.max_iter),
    )

    baseline_counts = load_baseline_counts(paths, int(T), species, true_counts.shape)
    baseline_mae_by = None
    baseline_mae_all = None
    if baseline_counts is not None:
        baseline_mae_by = np.mean(np.abs(baseline_counts - true_counts), axis=0)
        baseline_mae_all = float(np.mean(np.abs(baseline_counts - true_counts)))

    best = None
    scale_rows = []
    for raw in str(args.scale_grid).split(","):
        if not raw.strip():
            continue
        scale = float(raw)
        rates = rates_base * scale
        try:
            pred_counts, hidden_counts, method = solve_model(
                system=system,
                k_real=k_real,
                closure_candidates=selected,
                closure_rates=rates,
                bank_K_conc=bank_K_conc,
                time_s=time_s,
                init_counts=true_counts[0, :],
                vol_a3=float(vol_a3),
                rtol=float(args.search_rtol),
                atol=float(args.search_atol),
            )
            overall, _ = error_tables(true_counts, pred_counts, species, system.formula_by_smiles)
            mae_by = np.mean(np.abs(pred_counts - true_counts), axis=0)
            if baseline_mae_by is not None and baseline_mae_all is not None:
                worsen = np.maximum(0.0, mae_by - baseline_mae_by)
                score = float(overall["mae_all"] + 0.2 * np.mean(worsen))
            else:
                score = float(overall["mae_all"])
        except Exception as exc:
            pred_counts = np.full_like(true_counts, np.nan)
            hidden_counts = np.zeros((len(time_s), 3), dtype="float64")
            method = f"failed:{type(exc).__name__}:{exc}"
            overall = {"mae_all": float("inf"), "rmse_all": float("inf"), "max_abs_error_all": float("inf")}
            score = float("inf")
        row = {"temperature_K": int(T), "scale": float(scale), "score": float(score), "ode_method": method, **overall}
        scale_rows.append(row)
        if best is None or float(row["score"]) < float(best["row"]["score"]):
            best = {"row": row, "rates": rates, "pred_counts": pred_counts, "hidden_counts": hidden_counts, "method": method}

    if best is None:
        raise RuntimeError(f"No scale candidate evaluated for {T}K")

    rates = np.asarray(best["rates"], dtype="float64")
    pred_counts = np.asarray(best["pred_counts"], dtype="float64")
    hidden_counts = np.asarray(best["hidden_counts"], dtype="float64")
    overall, err_df = error_tables(true_counts, pred_counts, species, system.formula_by_smiles)
    overall.update(
        {
            "temperature_K": int(T),
            "selected_scale": float(best["row"]["scale"]),
            "ode_method": str(best["method"]),
            "n_candidates_available": int(len(candidates)),
            "n_candidates_selected": int(len(selected)),
            "n_rates_nonzero": int(np.count_nonzero(rates > 0.0)),
            "n_hidden_states": 3,
            "t_end_ns": float(time_ns[-1]),
            "bank_half_saturation_count_Mo": float(bank_K_count[0]),
            "bank_half_saturation_count_O": float(bank_K_count[1]),
            "bank_half_saturation_count_S": float(bank_K_count[2]),
        }
    )
    overall.update({k: v for k, v in flux_summary.items() if k != "temperature_K"})

    fits_dir = out_root / "fits" / f"{int(T)}K"
    fits_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "reaction_id": df_rxn["reaction_id"].astype(str),
            "k_base": k_real,
            "theta": np.ones(len(k_real), dtype="float64"),
            "k_eff": k_real,
        }
    ).to_csv(fits_dir / "k_eff_table.csv", index=False)
    rate_rows = [
        candidate_row(c, species, rate=float(r), score=selected_scores.get(c.candidate_id, 0.0))
        for c, r in zip(selected, rates)
    ]
    pd.DataFrame(rate_rows).to_csv(fits_dir / "closure_reaction_rates.csv", index=False)
    pd.DataFrame([r for r in rate_rows if float(r["k_fit"]) > 0.0]).to_csv(fits_dir / "active_closure_reactions.csv", index=False)
    pd.DataFrame(scale_rows).to_csv(fits_dir / "scale_search_trace.csv", index=False)
    flux_trace.to_csv(fits_dir / "flux_feasibility_timeseries.csv", index=False)
    (fits_dir / "fit_meta.json").write_text(
        json.dumps({"fit_info": fit_info, "flux_feasibility": flux_summary, **overall}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    ode_dir = out_root / "ode_results" / f"{int(T)}K"
    ode_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ode_dir / "ode_pred_counts.npz",
        time_s=time_s,
        time_ns=time_ns,
        species=np.array(species, dtype=object),
        true_counts=true_counts,
        pred_counts=pred_counts,
        hidden_counts=hidden_counts,
        hidden_species=np.array(["H_Mo", "H_O", "H_S"], dtype=object),
        temperature_K=int(T),
        vol_a3=float(vol_a3),
        dt_fs=float(dt_fs),
    )
    cols: Dict[str, np.ndarray] = {"time_ns": time_ns}
    for i, smi in enumerate(species):
        cols[f"true::{smi}"] = true_counts[:, i]
        if baseline_counts is not None:
            cols[f"baseline::{smi}"] = baseline_counts[:, i]
        cols[f"fit::{smi}"] = pred_counts[:, i]
    pd.DataFrame(cols).to_csv(ode_dir / "ode_vs_rmd_counts.csv", index=False)
    err_df.to_csv(ode_dir / "error_by_species.csv", index=False)

    visible_atom = pred_counts @ system.element_counts.astype("float64")
    true_visible_atom = true_counts @ system.element_counts.astype("float64")
    initial_atoms = true_counts[0, :] @ system.element_counts.astype("float64")
    total_atom = visible_atom + hidden_counts
    drift = total_atom - initial_atoms.reshape(1, 3)
    observed_deficit_raw = initial_atoms.reshape(1, 3) - true_visible_atom
    hidden_minus_deficit = hidden_counts - observed_deficit_raw
    overall.update(
        {
            "max_abs_atom_drift_real_plus_hidden": float(np.max(np.abs(drift))) if drift.size else 0.0,
            "hidden_vs_observed_deficit_mae_all": float(np.mean(np.abs(hidden_minus_deficit))) if hidden_minus_deficit.size else 0.0,
            "hidden_vs_observed_deficit_rmse_all": float(np.sqrt(np.mean(hidden_minus_deficit**2))) if hidden_minus_deficit.size else 0.0,
        }
    )
    (ode_dir / "error_summary.json").write_text(json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8")
    hidden_compare = pd.DataFrame(
        {
            "temperature_K": int(T),
            "time_ns": time_ns,
            "observed_deficit_Mo": observed_deficit_raw[:, 0],
            "observed_deficit_O": observed_deficit_raw[:, 1],
            "observed_deficit_S": observed_deficit_raw[:, 2],
            "hidden_Mo": hidden_counts[:, 0],
            "hidden_O": hidden_counts[:, 1],
            "hidden_S": hidden_counts[:, 2],
            "hidden_minus_deficit_Mo": hidden_minus_deficit[:, 0],
            "hidden_minus_deficit_O": hidden_minus_deficit[:, 1],
            "hidden_minus_deficit_S": hidden_minus_deficit[:, 2],
            "drift_Mo": drift[:, 0],
            "drift_O": drift[:, 1],
            "drift_S": drift[:, 2],
        }
    )
    hidden_compare.to_csv(ode_dir / "hidden_vs_observed_element_deficit.csv", index=False)
    pd.DataFrame(
        {
            "hidden_species": ["H_Mo", "H_O", "H_S"],
            "end_count": hidden_counts[-1, :],
            "max_count": np.max(hidden_counts, axis=0),
            "mean_count": np.mean(hidden_counts, axis=0),
            "observed_deficit_end": observed_deficit_raw[-1, :],
            "observed_deficit_max": np.max(observed_deficit_raw, axis=0),
        }
    ).to_csv(ode_dir / "hidden_element_counts_summary.csv", index=False)

    plot_all_species(
        out_dir=ode_dir,
        time_ns=time_ns,
        species=species,
        formula_by_smiles=system.formula_by_smiles,
        true_counts=true_counts,
        pred_counts=pred_counts,
        baseline_counts=baseline_counts,
        temperature_k=int(T),
        dpi=int(args.dpi),
    )
    return overall, flux_summary, hidden_compare


def write_report(out_root: Path, meta: Dict[str, object], summary_df: pd.DataFrame, baseline_df: Optional[pd.DataFrame], flux_df: pd.DataFrame) -> None:
    compact_cols = [
        "temperature_K",
        "mae_all",
        "rmse_all",
        "selected_scale",
        "n_rates_nonzero",
        "hidden_vs_observed_deficit_mae_all",
        "flux_feasibility_relative_rmse",
        "stock_feasible_h0_zero",
    ]
    compact = summary_df[[c for c in compact_cols if c in summary_df.columns]].copy()
    baseline_md = dataframe_to_markdown(baseline_df) if baseline_df is not None and not baseline_df.empty else "No baseline comparison table was available."
    report = f"""# Strategy4: Element-Bank + Nullspace Closure

## 1. Run Scope

This run implements EB-NSC on the filtered `Merge_temperature_test_6` network:

```text
visible species = {meta['n_visible_species']}
frozen real reactions = {meta['n_real_reactions']}
hidden states = 3 (H_Mo, H_O, H_S)
kernel basis reactions = {meta['n_kernel_candidates']}
bank boundary reactions = {meta['n_boundary_candidates']}
total closure candidates = {meta['n_total_candidates']}
```

The real 124-reaction layer remains frozen at the original `k_<T>K` values.

## 2. Skeleton

The augmented state is:

```text
N(t): visible species counts
h(t): [H_Mo, H_O, H_S] element-bank counts
```

The closure layer contains:

```text
kernel-visible layer:
  z_m^- -> z_m^+
  z_m^+ -> z_m^-
  with A^T z_m = 0

element-bank layer:
  S_i -> a_i,Mo H_Mo + a_i,O H_O + a_i,S H_S
  a_i,Mo H_Mo + a_i,O H_O + a_i,S H_S -> S_i
```

The first version uses a limiting-reactant pseudo-first-order availability for
kernel reactions and a bounded bank availability for reassembly:

```text
rho_i(h) = product_e [h_e / (K_e + h_e)] for required elements e
```

This avoids high-order hidden mass action in the initial skeleton test.

## 3. ODE Forward Error

{dataframe_to_markdown(compact)}

## 4. Baseline Comparison

{baseline_md}

## 5. Flux-Level Feasibility

{dataframe_to_markdown(flux_df)}

## 6. Main Outputs

```text
ode_error_summary.csv
ode_forward_error_by_temperature.csv
baseline_vs_fit_error.csv
flux_feasibility_error_by_temperature.csv
hidden_element_inventory_vs_observed_deficit.csv
kernel_nullspace_basis.csv
kernel_basis_candidate_pool.csv
boundary_bank_candidate_pool.csv
closure_candidate_pool.csv
fits/<T>K/closure_reaction_rates.csv
fits/<T>K/active_closure_reactions.csv
fits/<T>K/flux_feasibility_timeseries.csv
ode_results/<T>K/ode_pred_counts.npz
ode_results/<T>K/error_by_species.csv
ode_results/<T>K/hidden_vs_observed_element_deficit.csv
ode_results/<T>K/all_species_overlays.pdf
```
"""
    (out_root / "report.md").write_text(report, encoding="utf-8")


def main() -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*matmul.*")

    p = argparse.ArgumentParser(description="Fit Strategy4 Element-Bank + Nullspace Closure")
    p.add_argument("--case-dir", default="Merge_temperature_test_6")
    p.add_argument("--data-root", default="Total_required_remote_data")
    p.add_argument("--out-dir", default="Merge_temperature_test_6/7_fit_hidden_net/Strategy4")
    p.add_argument("--temps", nargs="*", type=int, default=None)
    p.add_argument("--smooth-window", type=int, default=101)
    p.add_argument("--downsample", type=int, default=12)
    p.add_argument("--n-train", type=int, default=300)
    p.add_argument("--weight-mode", choices=["relative", "absolute"], default="relative")
    p.add_argument("--element-weight", type=float, default=0.3)
    p.add_argument("--bank-half-saturation-count", default="25,25,25")
    p.add_argument("--max-total-candidates", type=int, default=0, help="0 means fit all Strategy4 candidates")
    p.add_argument("--ridge-lambda", type=float, default=1e-4)
    p.add_argument("--k-max", type=float, default=1e18)
    p.add_argument("--max-iter", type=int, default=300)
    p.add_argument("--scale-grid", default="0,0.03,0.05,0.08,0.1,0.2,0.35,0.5,0.75,1.0,1.5,2.0")
    p.add_argument("--search-rtol", type=float, default=1e-6)
    p.add_argument("--search-atol", type=float, default=1e-18)
    p.add_argument("--dpi", type=int, default=140)
    args = p.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(out_root / ".mplconfig"))

    case_dir = Path(args.case_dir)
    data_root = Path(args.data_root)
    paths = case_paths(case_dir)
    temps = tuple(int(t) for t in (args.temps if args.temps else TEMPS))
    bank_K_count = np.asarray([float(x) for x in str(args.bank_half_saturation_count).split(",") if x.strip()], dtype="float64")
    if bank_K_count.size == 1:
        bank_K_count = np.repeat(bank_K_count, 3)
    if bank_K_count.size != 3 or np.any(bank_K_count <= 0.0):
        raise ValueError("--bank-half-saturation-count must be one value or three positive comma-separated values")

    species = load_visible_species_from_baseline(paths["baseline_dir"], temps)
    df_rxn = pd.read_csv(paths["unified_csv"])
    system = build_reaction_system(paths["unified_csv"], paths["gml"], species)
    pivots = find_unit_element_pivots(system.element_counts, species)

    kernel_candidates, kernel_basis_df = build_kernel_basis_candidates(
        species=species,
        element_counts=system.element_counts,
        pivots=pivots,
    )
    boundary_candidates = build_boundary_bank_candidates(
        species=species,
        element_counts=system.element_counts,
    )
    candidates = [*kernel_candidates, *boundary_candidates]

    kernel_basis_df.to_csv(out_root / "kernel_nullspace_basis.csv", index=False)
    pd.DataFrame([candidate_row(c, species) for c in kernel_candidates]).to_csv(out_root / "kernel_basis_candidate_pool.csv", index=False)
    pd.DataFrame([candidate_row(c, species) for c in boundary_candidates]).to_csv(out_root / "boundary_bank_candidate_pool.csv", index=False)
    pd.DataFrame([candidate_row(c, species) for c in candidates]).to_csv(out_root / "closure_candidate_pool.csv", index=False)
    pd.DataFrame(
        {
            "hidden_species": ["H_Mo", "H_O", "H_S"],
            "element": list(ELEMENTS),
            "initial_count": [0.0, 0.0, 0.0],
            "half_saturation_count": bank_K_count,
        }
    ).to_csv(out_root / "element_bank_mapping.csv", index=False)

    summaries = []
    flux_summaries = []
    hidden_compare_rows = []
    for T in temps:
        print(f"=== Strategy4 EB-NSC {int(T)}K ===", flush=True)
        overall, flux_summary, hidden_compare = fit_temperature(
            T=int(T),
            args=args,
            paths=paths,
            data_root=data_root,
            out_root=out_root,
            system=system,
            df_rxn=df_rxn,
            species=species,
            candidates=candidates,
            bank_K_count=bank_K_count,
        )
        summaries.append(overall)
        flux_summaries.append(flux_summary)
        hidden_compare_rows.append(hidden_compare)

    summary_df = pd.DataFrame(summaries).sort_values("temperature_K")
    summary_df.to_csv(out_root / "ode_error_summary.csv", index=False)
    summary_df.to_csv(out_root / "ode_forward_error_by_temperature.csv", index=False)
    flux_df = pd.DataFrame(flux_summaries).sort_values("temperature_K")
    flux_df.to_csv(out_root / "flux_feasibility_error_by_temperature.csv", index=False)
    hidden_all = pd.concat(hidden_compare_rows, ignore_index=True) if hidden_compare_rows else pd.DataFrame()
    hidden_all.to_csv(out_root / "hidden_element_inventory_vs_observed_deficit.csv", index=False)

    compare_rows = []
    for row in summaries:
        T = int(row["temperature_K"])
        baseline_path = paths["baseline_dir"] / f"{T}K" / "error_summary.json"
        if not baseline_path.exists():
            continue
        bj = json.loads(baseline_path.read_text(encoding="utf-8"))
        compare_rows.append(
            {
                "temperature_K": T,
                "baseline_rmse_all": bj.get("rmse_all"),
                "baseline_mae_all": bj.get("mae_all"),
                "fit_rmse_all": row.get("rmse_all"),
                "fit_mae_all": row.get("mae_all"),
                "mae_improve": (bj.get("mae_all") - row.get("mae_all"))
                if bj.get("mae_all") is not None and row.get("mae_all") is not None
                else np.nan,
                "selected_scale": row.get("selected_scale"),
                "hidden_vs_observed_deficit_mae_all": row.get("hidden_vs_observed_deficit_mae_all"),
            }
        )
    baseline_df = pd.DataFrame(compare_rows).sort_values("temperature_K") if compare_rows else None
    if baseline_df is not None:
        baseline_df.to_csv(out_root / "baseline_vs_fit_error.csv", index=False)

    meta = {
        "strategy": "Strategy4 Element-Bank + Nullspace Closure",
        "case_dir": str(case_dir),
        "unified_csv": str(paths["unified_csv"]),
        "gml": str(paths["gml"]),
        "tables_dir": str(paths["tables_dir"]),
        "baseline_dir": str(paths["baseline_dir"]),
        "n_visible_species": int(len(species)),
        "n_real_reactions": int(len(df_rxn)),
        "n_kernel_candidates": int(len(kernel_candidates)),
        "n_boundary_candidates": int(len(boundary_candidates)),
        "n_total_candidates": int(len(candidates)),
        "n_hidden_states": 3,
        "pivots": {k: {"index": int(v), "species": species[v]} for k, v in pivots.items()},
        "bank_half_saturation_count": {ELEMENTS[i]: float(bank_K_count[i]) for i in range(3)},
        "temps": [int(t) for t in temps],
        "args": vars(args),
    }
    (out_root / "fit_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(out_root, meta, summary_df, baseline_df, flux_df)
    print(f"Done. Output: {out_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
