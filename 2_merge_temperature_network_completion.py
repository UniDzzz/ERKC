#!/usr/bin/env python3
"""
Merge and complete reaction networks across temperatures.

Inputs (per temperature):
  - Total_required_remote_data/<T>K_0.2/Merge_seed/merged_<T>K.gml
  - Total_required_remote_data/<T>K_0.2/Merge_seed/merged_<T>K.rate.tab
  - <roles-dir>/<T>K_0.2/node_roles.csv   (species role by net accumulation; default: Merge_temperature_test_2)

Outputs (under --out-dir, default: Merge_temperature_test_3):
  Step 1 (true subset / intersection across temperatures):
    - common_subset_unified_reaction_network.gml
    - common_subset_unified_reaction_network.csv
    - common_subset_reaction_equations.txt
    - common_subset_statistics_report.txt
    - common_subset_reaction_network.png
    - common_subset_species_roles.csv

  Step 2 (completed unified network):
    - unified_reaction_network.gml
    - unified_reaction_network.csv
    - reaction_equations.txt
    - statistics_report.txt
    - unified_reaction_network.png
    - species_roles.csv
    - network_completion_report.txt

Notes
-----
- "True subset" is defined as reactions present in ALL temperatures (intersection).
- Reaction identity uses canonicalized SMILES equation:
    sorted(reactants) + ':' + sorted(products)
- Completion modes:
    * dominant (default): keep the common-subset species set fixed and add reactions among
      these species by selecting dominant consuming/producing pathways per species per
      temperature (default: top reactions until cumulative share >= 80%, metric: N).
    * role_prune: keep the common-subset species set fixed and prune/keep reaction channels
      per temperature according to the per-temperature species roles:
        - reactant     : keep consuming(outgoing) reactions until cumulative share >= 80%
        - intermediate : keep top-K producing and top-K consuming channels (by metric)
        - product      : keep top-K producing channels (by metric)
    * greedy (legacy): iterative deficit fixing and optional new species introduction (kept
      for comparison/reproducibility).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple


# Matplotlib writes cache under ~/.matplotlib by default which is not writable in some sandboxes.
def _configure_matplotlib_cache(out_dir: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(out_dir / ".mplconfig"))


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


def canonical_reaction_key(smiles_reaction: str) -> Tuple[str, Tuple[str, ...], Tuple[str, ...]]:
    if ":" not in smiles_reaction:
        raise ValueError(f"Invalid reaction SMILES (missing ':'): {smiles_reaction}")
    left, right = smiles_reaction.split(":", 1)
    reactants = tuple(sorted(s.strip() for s in left.split(",") if s.strip()))
    products = tuple(sorted(s.strip() for s in right.split(",") if s.strip()))
    key = ",".join(reactants) + ":" + ",".join(products)
    return key, reactants, products


def safe_float(text: str, default: float = 0.0) -> float:
    try:
        return float(text)
    except Exception:
        return default


def safe_int(text: str, default: int = 0) -> int:
    try:
        return int(float(text))
    except Exception:
        return default


@dataclass
class TempReaction:
    reaction_id: int
    smiles_raw: str
    key: str
    reactants: Tuple[str, ...]
    products: Tuple[str, ...]
    k: float
    klo: float
    kup: float
    N: int
    flux: float
    formula_raw: str


@dataclass
class TemperatureNetwork:
    temperature: int
    reactions: Dict[str, TempReaction]  # key -> reaction
    produces: Dict[str, Set[str]]  # species -> set(reaction_key)
    consumes: Dict[str, Set[str]]
    is_start: Dict[str, int]  # species -> 0/1 from gml


def load_species_roles(role_csv: Path) -> Dict[str, Dict[str, object]]:
    """
    Load node_roles.csv generated earlier:
      smiles -> {role, delta_sum, is_start, ...}
    """
    out: Dict[str, Dict[str, object]] = {}
    with role_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            smiles = row.get("smiles", "")
            if not smiles:
                continue
            out[smiles] = {
                "role": row.get("role", ""),
                "delta_sum": safe_int(row.get("delta_sum", "0"), 0),
                "is_start": safe_int(row.get("is_start", "0"), 0),
            }
    return out


def load_exclude_smiles(*, exclude_list: Optional[List[str]], exclude_file: Optional[str]) -> Set[str]:
    out: Set[str] = set()
    if exclude_list:
        out.update(s for s in exclude_list if s)
    if exclude_file:
        p = Path(exclude_file)
        if not p.exists():
            raise FileNotFoundError(f"--exclude-smiles-file not found: {p}")
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            out.add(s)
    return out


def parse_gml_reaction_ids_and_starts(gml_path: Path) -> Tuple[Set[int], Dict[int, float], Dict[str, int]]:
    """
    Read ChemTraYzer gml via networkx and extract:
      - reaction_ids: set of reaction IDs referenced in edge labels
      - flux_by_id: reaction_id -> flux (if present in label)
      - is_start_by_smiles: smiles -> 0/1
    """
    import networkx as nx

    G = nx.read_gml(gml_path)

    reaction_ids: Set[int] = set()
    flux_by_id: Dict[int, float] = {}

    # Nodes are keyed by label (SMILES) when read_gml uses default label='label'
    is_start_by_smiles: Dict[str, int] = {}
    for node, data in G.nodes(data=True):
        smiles = str(node)
        is_start_by_smiles[smiles] = safe_int(str(data.get("is_start", 0)), 0)

    for _, _, data in G.edges(data=True):
        label = str(data.get("label", "") or "")
        for rid_s in re.findall(r"\[(\d+)\]", label):
            rid = int(rid_s)
            reaction_ids.add(rid)

        # Attempt to parse "[id]: value" segments
        for part in label.split("/"):
            part = part.strip()
            m = re.search(r"\[(\d+)\]\s*:\s*([0-9.eE+\-]+)%?", part)
            if not m:
                continue
            rid = int(m.group(1))
            val = safe_float(m.group(2), 0.0)
            flux_by_id[rid] = max(flux_by_id.get(rid, 0.0), val)

    return reaction_ids, flux_by_id, is_start_by_smiles


def parse_rate_tab_selective(rate_tab: Path, keep_ids: Set[int]) -> Dict[int, Dict[str, object]]:
    """
    Parse merged_<T>K.rate.tab but keep only reactions with IDs in keep_ids.

    Returns:
      rid -> {smiles, formula_raw, k, klo, kup, N}
    """
    out: Dict[int, Dict[str, object]] = {}
    with rate_tab.open("r", encoding="utf-8", errors="replace") as f:
        _ = f.readline()
        for line in f:
            if not line:
                continue
            parts = line.rstrip("\n").split(";")
            if len(parts) < 8:
                continue
            rid_s = parts[0].strip()
            if not rid_s.startswith("R"):
                continue
            if rid_s.endswith("*"):
                continue
            try:
                rid = int(rid_s[1:])
            except ValueError:
                continue
            if rid not in keep_ids:
                continue

            out[rid] = {
                "smiles": parts[3].strip(),
                "formula_raw": parts[2].strip(),
                "k": safe_float(parts[4].strip(), 0.0),
                "klo": safe_float(parts[5].strip(), 0.0),
                "kup": safe_float(parts[6].strip(), 0.0),
                "N": safe_int(parts[7].strip(), 0),
            }
    return out


def parse_rate_tab_full_filtered_by_species(
    rate_tab: Path,
    base_species: Set[str],
) -> Tuple[Dict[str, TempReaction], Dict[str, Set[str]], Dict[str, Set[str]]]:
    """
    Parse FULL merged_<T>K.rate.tab and keep only reactions whose participants are a subset
    of `base_species`.

    The *.rate.tab contains paired entries:
      - R<ID>  : forward direction, with occurrence count N_forward
      - R<ID>* : reverse direction, with occurrence count N_reverse

    ChemTraYzer's GML edge labels use net flux-like counts that closely match:
      flux = max(0, N_forward - N_reverse)

    Returns:
      - reactions: canonical_key -> TempReaction (direction as in forward smiles)
      - produces : species -> set(reaction_key)
      - consumes : species -> set(reaction_key)
    """
    reactions: Dict[str, TempReaction] = {}
    produces: Dict[str, Set[str]] = defaultdict(set)
    consumes: Dict[str, Set[str]] = defaultdict(set)

    forward_cache: Dict[int, Dict[str, object]] = {}
    reverse_N: Dict[int, int] = {}

    def _process_forward(rid: int, row: Dict[str, object], n_reverse: int) -> None:
        smiles_raw = str(row["smiles"])
        if not smiles_raw or ":" not in smiles_raw:
            return

        # Fast participant parsing (avoid canonicalization/sorting unless it passes the species filter).
        left, right = smiles_raw.split(":", 1)
        reactants_raw = [s.strip() for s in left.split(",") if s.strip()]
        products_raw = [s.strip() for s in right.split(",") if s.strip()]
        if not reactants_raw or not products_raw:
            return

        participants = set(reactants_raw).union(products_raw)
        if not participants.issubset(base_species):
            return

        # Net forward contribution (consistent with GML label values)
        n_forward = int(row.get("N", 0) or 0)
        flux = n_forward - int(n_reverse or 0)
        if flux <= 0:
            return

        key, reactants, products = canonical_reaction_key(smiles_raw)

        tr = TempReaction(
            reaction_id=rid,
            smiles_raw=smiles_raw,
            key=key,
            reactants=reactants,
            products=products,
            k=float(row.get("k", 0.0) or 0.0),
            klo=float(row.get("klo", 0.0) or 0.0),
            kup=float(row.get("kup", 0.0) or 0.0),
            N=n_forward,
            flux=float(flux),
            formula_raw=str(row.get("formula_raw", "")),
        )

        # If the same canonical reaction appears multiple times (rare), merge by summing N/flux.
        if key in reactions:
            existing = reactions[key]
            total_N = existing.N + tr.N
            if total_N > 0:
                existing.k = (existing.k * existing.N + tr.k * tr.N) / total_N
            existing.N = total_N
            existing.klo = max(existing.klo, tr.klo)
            existing.kup = max(existing.kup, tr.kup)
            existing.flux = float(existing.flux) + float(tr.flux)
        else:
            reactions[key] = tr

        for sp in reactants:
            consumes[sp].add(key)
        for sp in products:
            produces[sp].add(key)

    with rate_tab.open("r", encoding="utf-8", errors="replace") as f:
        _ = f.readline()
        for line in f:
            if not line:
                continue
            parts = line.rstrip("\n").split(";")
            if len(parts) < 8:
                continue
            rid_s = parts[0].strip()
            if not rid_s.startswith("R"):
                continue

            is_reverse = rid_s.endswith("*")
            try:
                rid = int(rid_s[1:-1] if is_reverse else rid_s[1:])
            except ValueError:
                continue

            N = safe_int(parts[7].strip(), 0)
            if N < 0:
                continue

            if is_reverse:
                reverse_N[rid] = N
                if rid in forward_cache:
                    row = forward_cache.pop(rid)
                    _process_forward(rid, row, N)
                continue

            row = {
                "smiles": parts[3].strip(),
                "formula_raw": parts[2].strip(),
                "k": safe_float(parts[4].strip(), 0.0),
                "klo": safe_float(parts[5].strip(), 0.0),
                "kup": safe_float(parts[6].strip(), 0.0),
                "N": N,
            }

            if rid in reverse_N:
                n_rev = reverse_N.pop(rid)
                _process_forward(rid, row, n_rev)
            else:
                forward_cache[rid] = row

    # Process any forward entries without explicit reverse line (treat as N_reverse=0).
    for rid, row in forward_cache.items():
        _process_forward(rid, row, 0)

    return reactions, produces, consumes


def load_temperature_network_full_rate_tab_filtered(
    temp_dir: Path,
    temperature: int,
    base_species: Set[str],
) -> TemperatureNetwork:
    """
    Build a per-temperature candidate pool by scanning FULL merged_<T>K.rate.tab but keeping
    only reactions among `base_species`.

    is_start flags are still read from merged_<T>K.gml.
    """
    merge_seed = temp_dir / "Merge_seed"
    gml_candidates = sorted(merge_seed.glob("merged_*K.gml"))
    rate_candidates = sorted(merge_seed.glob("merged_*K.rate.tab"))
    if not gml_candidates or not rate_candidates:
        raise FileNotFoundError(f"Missing merged gml/rate.tab in {merge_seed}")

    gml_path = gml_candidates[0]
    rate_path = rate_candidates[0]

    _, _, is_start_by_smiles = parse_gml_reaction_ids_and_starts(gml_path)
    reactions, produces, consumes = parse_rate_tab_full_filtered_by_species(rate_path, base_species)

    return TemperatureNetwork(
        temperature=temperature,
        reactions=reactions,
        produces=produces,
        consumes=consumes,
        is_start=is_start_by_smiles,
    )


def load_temperature_network(temp_dir: Path, temperature: int) -> TemperatureNetwork:
    merge_seed = temp_dir / "Merge_seed"
    gml_candidates = sorted(merge_seed.glob("merged_*K.gml"))
    rate_candidates = sorted(merge_seed.glob("merged_*K.rate.tab"))
    if not gml_candidates or not rate_candidates:
        raise FileNotFoundError(f"Missing merged gml/rate.tab in {merge_seed}")

    gml_path = gml_candidates[0]
    rate_path = rate_candidates[0]

    keep_ids, flux_by_id, is_start_by_smiles = parse_gml_reaction_ids_and_starts(gml_path)
    rate_rows = parse_rate_tab_selective(rate_path, keep_ids)

    reactions: Dict[str, TempReaction] = {}
    produces: Dict[str, Set[str]] = defaultdict(set)
    consumes: Dict[str, Set[str]] = defaultdict(set)

    for rid, row in rate_rows.items():
        smiles_raw = str(row["smiles"])
        try:
            key, reactants, products = canonical_reaction_key(smiles_raw)
        except ValueError:
            continue

        tr = TempReaction(
            reaction_id=rid,
            smiles_raw=smiles_raw,
            key=key,
            reactants=reactants,
            products=products,
            k=float(row["k"]),
            klo=float(row["klo"]),
            kup=float(row["kup"]),
            N=int(row["N"]),
            flux=float(flux_by_id.get(rid, 0.0)),
            formula_raw=str(row.get("formula_raw", "")),
        )

        # If the same canonical reaction appears multiple times (rare), merge by summing N and max flux.
        if key in reactions:
            existing = reactions[key]
            total_N = existing.N + tr.N
            if total_N > 0:
                # N-weighted average for k; keep uncertainty bounds as max
                existing_k = existing.k
                existing.k = (existing_k * existing.N + tr.k * tr.N) / total_N
            existing.N = total_N
            existing.klo = max(existing.klo, tr.klo)
            existing.kup = max(existing.kup, tr.kup)
            existing.flux = max(existing.flux, tr.flux)
        else:
            reactions[key] = tr

        for sp in reactants:
            consumes[sp].add(key)
        for sp in products:
            produces[sp].add(key)

    return TemperatureNetwork(
        temperature=temperature,
        reactions=reactions,
        produces=produces,
        consumes=consumes,
        is_start=is_start_by_smiles,
    )


class FormulaCache:
    def __init__(self) -> None:
        self._cache: Dict[str, str] = {}

    def formula(self, smiles: str) -> str:
        if smiles in self._cache:
            return self._cache[smiles]

        # Safe heuristic for Mo/O/S (and optional Al) systems.
        # Avoid OpenBabel here because malformed / uncommon SMILES can abort the process.
        counts = Counter()
        bracket_patterns = [
            (r"\[Mo[@]*\d*\]", "Mo"),
            (r"\[Al[@]*\d*\]", "Al"),
            (r"\[O[@]*\d*\]", "O"),
            (r"\[S[@]*\d*\]", "S"),
        ]
        for pattern, elem in bracket_patterns:
            counts[elem] += len(re.findall(pattern, smiles, re.IGNORECASE))

        smiles_no_brackets = re.sub(r"\[[^\]]+\]", "", smiles)
        counts["O"] += len(re.findall(r"o", smiles_no_brackets))
        counts["S"] += len(re.findall(r"s", smiles_no_brackets))
        counts["O"] += len(re.findall(r"O(?![a-z])", smiles_no_brackets))
        counts["S"] += len(re.findall(r"S(?![a-z])", smiles_no_brackets))

        parts: List[str] = []
        for elem in ["Mo", "Al", "O", "S"]:
            if counts[elem] > 0:
                parts.append(f"{elem}{counts[elem]}" if counts[elem] > 1 else elem)
        formula = "".join(parts) if parts else smiles[:15]
        self._cache[smiles] = formula
        return formula


def format_formula_reaction(formula_cache: FormulaCache, reactants: Iterable[str], products: Iterable[str]) -> str:
    left = " + ".join(formula_cache.formula(s) for s in reactants)
    right = " + ".join(formula_cache.formula(s) for s in products)
    return f"{left} -> {right}"


def write_species_roles_table(
    out_csv: Path,
    species: List[str],
    temperatures: List[int],
    roles_by_temp: Dict[int, Dict[str, Dict[str, object]]],
    formula_cache: FormulaCache,
) -> None:
    fieldnames = ["formula", "smiles"] + [f"role_{t}K" for t in temperatures] + [f"delta_{t}K" for t in temperatures]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for smi in species:
            row: Dict[str, object] = {"formula": formula_cache.formula(smi), "smiles": smi}
            for t in temperatures:
                info = roles_by_temp.get(t, {}).get(smi)
                row[f"role_{t}K"] = info.get("role") if info else ""
                row[f"delta_{t}K"] = info.get("delta_sum") if info else ""
            writer.writerow(row)


def build_global_reaction_index(
    nets: Dict[int, TemperatureNetwork],
) -> Tuple[
    Dict[str, Dict[int, TempReaction]],  # key -> temp -> TempReaction
    Dict[str, Tuple[str, ...]],  # key -> reactants
    Dict[str, Tuple[str, ...]],  # key -> products
    Dict[str, Set[str]],  # species -> keys producing it
    Dict[str, Set[str]],  # species -> keys consuming it
]:
    by_key_by_temp: Dict[str, Dict[int, TempReaction]] = defaultdict(dict)
    reactants_by_key: Dict[str, Tuple[str, ...]] = {}
    products_by_key: Dict[str, Tuple[str, ...]] = {}
    produces_global: Dict[str, Set[str]] = defaultdict(set)
    consumes_global: Dict[str, Set[str]] = defaultdict(set)

    for t, net in nets.items():
        for key, tr in net.reactions.items():
            by_key_by_temp[key][t] = tr
            reactants_by_key.setdefault(key, tr.reactants)
            products_by_key.setdefault(key, tr.products)
            for sp in tr.reactants:
                consumes_global[sp].add(key)
            for sp in tr.products:
                produces_global[sp].add(key)

    return by_key_by_temp, reactants_by_key, products_by_key, produces_global, consumes_global


def _dominant_metric_value(tr: TempReaction, metric: str) -> float:
    if metric == "N":
        return float(tr.N)
    if metric == "flux":
        return float(tr.flux)
    raise ValueError(f"Unknown dominant metric: {metric}")


def select_dominant_reactions_within_species(
    base_species: Set[str],
    temperatures: List[int],
    nets: Dict[int, TemperatureNetwork],
    by_key_by_temp: Dict[str, Dict[int, TempReaction]],
    reactants_by_key: Dict[str, Tuple[str, ...]],
    products_by_key: Dict[str, Tuple[str, ...]],
    *,
    metric: str = "N",
    per_temp_cumulative_fraction: float = 0.8,
) -> Tuple[Set[str], Dict[str, List[Dict[str, object]]], List[str]]:
    """
    Select reactions without introducing any new species.

    For each base species `s`, at each temperature `t`, consider reactions that consume `s`
    (s in reactants) and reactions that produce `s` (s in products), but only keep candidates
    whose participants are all within `base_species`.

    For each (s, t, direction), sort candidates by `metric` descending and include the smallest
    prefix whose cumulative share reaches `per_temp_cumulative_fraction`.

    Returns:
      selected_keys: set of selected reaction keys
      selected_by  : reaction_key -> list of selection context dicts
      warnings     : user-facing warnings (best-effort; not exhaustive)
    """
    if not (0.0 < per_temp_cumulative_fraction <= 1.0):
        raise ValueError("--dominant-per-temp-cum must be in (0, 1].")

    selected_keys: Set[str] = set()
    selected_by: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    warnings: List[str] = []

    for t in temperatures:
        if t not in nets:
            raise KeyError(f"Missing temperature network for {t}K")

    for species in sorted(base_species):
        for t in temperatures:
            net = nets[t]
            for direction, key_pool in (
                ("consume", net.consumes.get(species, set())),
                ("produce", net.produces.get(species, set())),
            ):
                pairs: List[Tuple[float, str]] = []
                total = 0.0

                for key in key_pool:
                    reactants = reactants_by_key.get(key)
                    products = products_by_key.get(key)
                    if not reactants or not products:
                        continue

                    participants = set(reactants).union(products)
                    if not participants.issubset(base_species):
                        continue

                    tr = by_key_by_temp.get(key, {}).get(t)
                    if not tr:
                        continue

                    w = _dominant_metric_value(tr, metric)
                    if w <= 0:
                        continue

                    pairs.append((w, key))
                    total += w

                if total <= 0 or not pairs:
                    continue

                pairs_sorted = sorted(pairs, key=lambda x: x[0], reverse=True)
                cum = 0.0
                for rank, (w, key) in enumerate(pairs_sorted, start=1):
                    cum += w
                    selected_keys.add(key)
                    selected_by[key].append(
                        {
                            "species": species,
                            "temperature": t,
                            "direction": direction,
                            "metric": metric,
                            "weight": w,
                            "total_weight": total,
                            "fraction": (w / total) if total > 0 else 0.0,
                            "cumulative_fraction": (cum / total) if total > 0 else 0.0,
                            "rank": rank,
                            "n_candidates": len(pairs_sorted),
                        }
                    )
                    if cum / total >= per_temp_cumulative_fraction:
                        break

    if not selected_keys:
        warnings.append(
            "Dominant selection: selected 0 reactions (check --dominant-per-temp-cum/metric and species filtering)."
        )

    return selected_keys, selected_by, warnings


def select_role_pruned_reactions_within_species(
    base_species: Set[str],
    temperatures: List[int],
    nets: Dict[int, TemperatureNetwork],
    roles_by_temp: Dict[int, Dict[str, Dict[str, object]]],
    *,
    metric: str = "flux",
    reactant_out_cumulative_fraction: float = 0.8,
    reactant_topk_produce: Optional[int] = None,
    reactant_topk_consume: Optional[int] = None,
    intermediate_topk_produce: int = 4,
    intermediate_topk_consume: int = 4,
    product_topk_produce: int = 4,
    product_topk_consume: int = 0,
    second_vs_first_min_ratio: float = 0.5,
    third_vs_second_min_ratio: float = 0.5,
) -> Tuple[Set[str], Dict[str, List[Dict[str, object]]], List[str]]:
    """
    Select reactions without introducing new species, but using per-temperature role rules.

    Per temperature t:
      - reactant: keep consuming reactions until cumulative share >= reactant_out_cumulative_fraction
      - intermediate: keep top-K producing + top-K consuming
      - product: keep top-K producing
    """
    if not (0.0 < reactant_out_cumulative_fraction <= 1.0):
        raise ValueError("--role-reactant-out-cum must be in (0, 1].")
    if not (0.0 <= second_vs_first_min_ratio <= 1.0):
        raise ValueError("--role-second-vs-first-min-ratio must be in [0, 1].")
    if not (0.0 <= third_vs_second_min_ratio <= 1.0):
        raise ValueError("--role-third-vs-second-min-ratio must be in [0, 1].")
    if (
        (reactant_topk_produce is not None and reactant_topk_produce < 0)
        or (reactant_topk_consume is not None and reactant_topk_consume < 0)
        or intermediate_topk_produce < 0
        or intermediate_topk_consume < 0
        or product_topk_produce < 0
        or product_topk_consume < 0
    ):
        raise ValueError("Top-K values must be >= 0.")

    selected_keys: Set[str] = set()
    selected_by: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    warnings: List[str] = []

    for t in temperatures:
        if t not in nets:
            raise KeyError(f"Missing temperature network for {t}K")

    def metric_value(tr: TempReaction) -> float:
        return _dominant_metric_value(tr, metric)

    def select_topk(
        *,
        temperature: int,
        species: str,
        role: str,
        direction: str,
        keys: Iterable[str],
        k: int,
    ) -> None:
        if k <= 0:
            return
        pairs: List[Tuple[float, str]] = []
        net = nets[temperature]
        for key in keys:
            tr = net.reactions.get(key)
            if not tr:
                continue
            w = metric_value(tr)
            if w <= 0:
                continue
            pairs.append((w, key))
        if not pairs:
            return

        pairs_sorted = sorted(pairs, key=lambda x: (-x[0], x[1]))
        take_k = _effective_topk_with_drop(
            pairs_sorted,
            k,
            second_vs_first_min_ratio,
            third_vs_second_min_ratio,
        )
        dropped_rank2 = bool(k >= 2 and take_k == 1 and len(pairs_sorted) >= 2)
        dropped_rank3 = bool(k >= 3 and take_k == 2 and len(pairs_sorted) >= 3)

        for rank, (w, key) in enumerate(pairs_sorted[:take_k], start=1):
            selected_keys.add(key)
            selected_by[key].append(
                {
                    "species": species,
                    "temperature": temperature,
                    "role": role,
                    "direction": direction,
                    "metric": metric,
                    "weight": w,
                    "rank": rank,
                    "n_candidates": len(pairs_sorted),
                    "selection": f"top{k}",
                    "rank2_dropped": dropped_rank2,
                    "rank3_dropped": dropped_rank3,
                    "second_vs_first_min_ratio": second_vs_first_min_ratio,
                    "third_vs_second_min_ratio": third_vs_second_min_ratio,
                }
            )

    def select_cumulative(
        *,
        temperature: int,
        species: str,
        role: str,
        direction: str,
        keys: Iterable[str],
        cumulative_fraction: float,
    ) -> None:
        net = nets[temperature]
        pairs: List[Tuple[float, str]] = []
        total = 0.0
        for key in keys:
            tr = net.reactions.get(key)
            if not tr:
                continue
            w = metric_value(tr)
            if w <= 0:
                continue
            pairs.append((w, key))
            total += w
        if total <= 0 or not pairs:
            return

        pairs_sorted = sorted(pairs, key=lambda x: (-x[0], x[1]))
        cum = 0.0
        for rank, (w, key) in enumerate(pairs_sorted, start=1):
            cum += w
            selected_keys.add(key)
            selected_by[key].append(
                {
                    "species": species,
                    "temperature": temperature,
                    "role": role,
                    "direction": direction,
                    "metric": metric,
                    "weight": w,
                    "total_weight": total,
                    "fraction": (w / total) if total > 0 else 0.0,
                    "cumulative_fraction": (cum / total) if total > 0 else 0.0,
                    "rank": rank,
                    "n_candidates": len(pairs_sorted),
                    "selection": f"cum>={cumulative_fraction}",
                }
            )
            if cum / total >= cumulative_fraction:
                break

    missing_role_count = 0
    for t in temperatures:
        net = nets[t]
        roles_t = roles_by_temp.get(t, {})
        for species in sorted(base_species):
            role = str((roles_t.get(species) or {}).get("role", ""))
            if role not in {"reactant", "intermediate", "product"}:
                missing_role_count += 1
                continue

            if role == "reactant":
                if reactant_topk_produce is not None or reactant_topk_consume is not None:
                    select_topk(
                        temperature=t,
                        species=species,
                        role=role,
                        direction="produce",
                        keys=net.produces.get(species, set()),
                        k=int(reactant_topk_produce or 0),
                    )
                    select_topk(
                        temperature=t,
                        species=species,
                        role=role,
                        direction="consume",
                        keys=net.consumes.get(species, set()),
                        k=int(reactant_topk_consume or 0),
                    )
                else:
                    select_cumulative(
                        temperature=t,
                        species=species,
                        role=role,
                        direction="consume",
                        keys=net.consumes.get(species, set()),
                        cumulative_fraction=reactant_out_cumulative_fraction,
                    )
                continue

            if role == "intermediate":
                select_topk(
                    temperature=t,
                    species=species,
                    role=role,
                    direction="produce",
                    keys=net.produces.get(species, set()),
                    k=intermediate_topk_produce,
                )
                select_topk(
                    temperature=t,
                    species=species,
                    role=role,
                    direction="consume",
                    keys=net.consumes.get(species, set()),
                    k=intermediate_topk_consume,
                )
                continue

            if role == "product":
                select_topk(
                    temperature=t,
                    species=species,
                    role=role,
                    direction="produce",
                    keys=net.produces.get(species, set()),
                    k=product_topk_produce,
                )
                select_topk(
                    temperature=t,
                    species=species,
                    role=role,
                    direction="consume",
                    keys=net.consumes.get(species, set()),
                    k=product_topk_consume,
                )
                continue

    if missing_role_count > 0:
        warnings.append(
            f"Role-prune selection: {missing_role_count} (species,temp) pairs had missing/unknown roles; skipped."
        )
    if not selected_keys:
        warnings.append("Role-prune selection: selected 0 reactions (check roles files and metric).")

    return selected_keys, selected_by, warnings


def _effective_topk_with_drop(
    sorted_pairs: List[Tuple[float, str]],
    requested_k: int,
    second_vs_first_min_ratio: float,
    third_vs_second_min_ratio: float,
) -> int:
    if requested_k <= 0:
        return 0
    take_k = min(requested_k, len(sorted_pairs))
    if take_k >= 2 and requested_k >= 2 and second_vs_first_min_ratio > 0:
        w1 = float(sorted_pairs[0][0])
        w2 = float(sorted_pairs[1][0])
        if w1 > 0 and (w2 / w1) < second_vs_first_min_ratio:
            return 1
    if take_k >= 3 and requested_k >= 3 and third_vs_second_min_ratio > 0:
        w2 = float(sorted_pairs[1][0])
        w3 = float(sorted_pairs[2][0])
        if w2 > 0 and (w3 / w2) < third_vs_second_min_ratio:
            return 2
    return take_k


def select_role_pruned_reactions_fill_from_initial(
    *,
    initial_reaction_keys: Set[str],
    base_species: Set[str],
    temperatures: List[int],
    nets: Dict[int, TemperatureNetwork],
    roles_by_temp: Dict[int, Dict[str, Dict[str, object]]],
    metric: str = "flux",
    reactant_topk_produce: int = 0,
    reactant_topk_consume: int = 0,
    intermediate_topk_produce: int = 0,
    intermediate_topk_consume: int = 0,
    product_topk_produce: int = 0,
    product_topk_consume: int = 0,
    second_vs_first_min_ratio: float = 0.5,
    third_vs_second_min_ratio: float = 0.5,
) -> Tuple[Set[str], Dict[str, List[Dict[str, object]]], List[str]]:
    """
    Start from `initial_reaction_keys` (e.g., the true-subset common reactions), then only
    ADD reactions to satisfy per-(species,temp,dir) channel quotas.

    Quota definition: take up to top-K by `metric` (usually flux), with an optional drop:
      if rank3 < third_vs_second_min_ratio * rank2, then only require top2.

    This tries to keep the network smaller than taking top-K unconditionally.
    """
    if not (0.0 <= second_vs_first_min_ratio <= 1.0):
        raise ValueError("--role-second-vs-first-min-ratio must be in [0, 1].")
    if not (0.0 <= third_vs_second_min_ratio <= 1.0):
        raise ValueError("--role-third-vs-second-min-ratio must be in [0, 1].")

    included_keys: Set[str] = set(initial_reaction_keys)
    added_keys: Set[str] = set()
    selected_by: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    warnings: List[str] = []

    def metric_value(tr: TempReaction) -> float:
        return _dominant_metric_value(tr, metric)

    def role_topk(role: str) -> Tuple[int, int]:
        if role == "reactant":
            return reactant_topk_produce, reactant_topk_consume
        if role == "intermediate":
            return intermediate_topk_produce, intermediate_topk_consume
        if role == "product":
            return product_topk_produce, product_topk_consume
        return 0, 0

    for t in temperatures:
        if t not in nets:
            raise KeyError(f"Missing temperature network for {t}K")

    missing_role_pairs = 0
    for t in temperatures:
        net = nets[t]
        roles_t = roles_by_temp.get(t, {})
        for species in sorted(base_species):
            role = str((roles_t.get(species) or {}).get("role", ""))
            if role not in {"reactant", "intermediate", "product"}:
                missing_role_pairs += 1
                continue

            k_produce_req, k_consume_req = role_topk(role)
            for direction, key_pool, k_req in (
                ("produce", net.produces.get(species, set()), int(k_produce_req or 0)),
                ("consume", net.consumes.get(species, set()), int(k_consume_req or 0)),
            ):
                if k_req <= 0:
                    continue

                pairs: List[Tuple[float, str]] = []
                for key in key_pool:
                    tr = net.reactions.get(key)
                    if not tr:
                        continue
                    w = metric_value(tr)
                    if w <= 0:
                        continue
                    pairs.append((w, key))

                if not pairs:
                    continue

                pairs_sorted = sorted(pairs, key=lambda x: (-x[0], x[1]))
                target_k = _effective_topk_with_drop(
                    pairs_sorted,
                    k_req,
                    second_vs_first_min_ratio,
                    third_vs_second_min_ratio,
                )
                if target_k <= 0:
                    continue

                desired_keys = [key for _w, key in pairs_sorted[:target_k]]
                for rank, (w, key) in enumerate(pairs_sorted, start=1):
                    if key not in desired_keys:
                        continue
                    if key in included_keys:
                        continue
                    included_keys.add(key)
                    added_keys.add(key)
                    selected_by[key].append(
                        {
                            "species": species,
                            "temperature": t,
                            "role": role,
                            "direction": direction,
                            "metric": metric,
                            "weight": w,
                            "rank": rank,
                            "n_candidates": len(pairs_sorted),
                            "selection": "fill_from_common",
                            "requested_k": k_req,
                            "target_k": target_k,
                            "second_vs_first_min_ratio": second_vs_first_min_ratio,
                            "third_vs_second_min_ratio": third_vs_second_min_ratio,
                        }
                    )

    if missing_role_pairs > 0:
        warnings.append(
            f"Role-prune fill: {missing_role_pairs} (species,temp) pairs had missing/unknown roles; skipped."
        )

    return added_keys, selected_by, warnings


def export_reaction_csv(
    out_csv: Path,
    reaction_keys: List[str],
    temperatures: List[int],
    by_key_by_temp: Dict[str, Dict[int, TempReaction]],
    reactants_by_key: Dict[str, Tuple[str, ...]],
    products_by_key: Dict[str, Tuple[str, ...]],
    formula_cache: FormulaCache,
    extra_columns: Optional[Dict[str, Dict[str, object]]] = None,
) -> None:
    """
    Write reaction list with per-temperature k/N/flux.
    extra_columns: reaction_key -> extra fields dict.
    """
    fieldnames = [
        "reaction_id",
        "formula",
        "smiles_reaction",
        "n_reactants",
        "n_products",
        "reactants",
        "products",
        "temps_present",
        "n_temps",
        "total_N",
    ]
    for t in temperatures:
        fieldnames += [f"k_{t}K", f"klo_{t}K", f"kup_{t}K", f"N_{t}K", f"flux_{t}K"]

    extra_fieldnames: List[str] = []
    if extra_columns:
        extra_fieldnames = sorted({k for d in extra_columns.values() for k in d.keys()})
        fieldnames += extra_fieldnames

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for idx, key in enumerate(reaction_keys, 1):
            reactants = reactants_by_key[key]
            products = products_by_key[key]

            temps_present = sorted(by_key_by_temp.get(key, {}).keys())
            total_N = sum(by_key_by_temp[key][t].N for t in temps_present)

            row: Dict[str, object] = {
                "reaction_id": f"R{idx:04d}",
                "formula": format_formula_reaction(formula_cache, reactants, products),
                "smiles_reaction": key,
                "n_reactants": len(reactants),
                "n_products": len(products),
                "reactants": ",".join(reactants),
                "products": ",".join(products),
                "temps_present": ",".join(str(t) for t in temps_present),
                "n_temps": len(temps_present),
                "total_N": total_N,
            }

            for t in temperatures:
                tr = by_key_by_temp.get(key, {}).get(t)
                row[f"k_{t}K"] = tr.k if tr else 0.0
                row[f"klo_{t}K"] = tr.klo if tr else 0.0
                row[f"kup_{t}K"] = tr.kup if tr else 0.0
                row[f"N_{t}K"] = tr.N if tr else 0
                row[f"flux_{t}K"] = tr.flux if tr else 0.0

            if extra_columns and key in extra_columns:
                for col in extra_fieldnames:
                    row[col] = extra_columns[key].get(col, "")

            writer.writerow(row)


def export_equations_txt(out_txt: Path, reaction_keys: List[str], formula_cache: FormulaCache) -> None:
    with out_txt.open("w", encoding="utf-8") as f:
        for idx, key in enumerate(reaction_keys, 1):
            _, reactants, products = canonical_reaction_key(key)
            f.write(f"R{idx:04d}\t{format_formula_reaction(formula_cache, reactants, products)}\t{key}\n")


def export_statistics_report(
    out_txt: Path,
    reaction_keys: List[str],
    temperatures: List[int],
    by_key_by_temp: Dict[str, Dict[int, TempReaction]],
    reactants_by_key: Dict[str, Tuple[str, ...]],
    products_by_key: Dict[str, Tuple[str, ...]],
    formula_cache: FormulaCache,
    title: str,
    extra_lines: Optional[List[str]] = None,
) -> None:
    species: Set[str] = set()
    type_count: Counter = Counter()
    temp_coverage_count: Counter = Counter()

    for key in reaction_keys:
        reactants = reactants_by_key[key]
        products = products_by_key[key]
        species.update(reactants)
        species.update(products)
        type_count[f"{len(reactants)}->{len(products)}"] += 1
        temp_coverage_count[len(by_key_by_temp.get(key, {}))] += 1

    formula_count: Counter = Counter(formula_cache.formula(s) for s in species)

    lines: List[str] = []
    lines.append("=" * 70)
    lines.append(title)
    lines.append("=" * 70)
    lines.append("")
    lines.append(f"Temperatures: {', '.join(str(t) for t in temperatures)}")
    lines.append("")
    lines.append("1. Overview")
    lines.append("-" * 70)
    lines.append(f"Total reactions: {len(reaction_keys)}")
    lines.append(f"Total species: {len(species)}")
    lines.append("")

    lines.append("2. Reaction Type Distribution")
    lines.append("-" * 70)
    for k, v in sorted(type_count.items()):
        lines.append(f"{k}: {v}")
    lines.append("")

    lines.append("3. Temperature Coverage Distribution")
    lines.append("-" * 70)
    for n, v in sorted(temp_coverage_count.items()):
        lines.append(f"{n} temp(s): {v}")
    lines.append("")

    lines.append("4. Top 20 Formulas")
    lines.append("-" * 70)
    for formula, count in formula_count.most_common(20):
        lines.append(f"{formula}: {count} isomers")
    lines.append("")

    lines.append("5. Sample Reactions (First 10)")
    lines.append("-" * 70)
    for idx, key in enumerate(reaction_keys[:10], 1):
        _, reactants, products = canonical_reaction_key(key)
        lines.append(f"R{idx:04d}: {format_formula_reaction(formula_cache, reactants, products)}")
        lines.append(f"        SMILES: {key}")
    lines.append("")

    if extra_lines:
        lines.extend(extra_lines)
        if not extra_lines[-1].endswith("\n"):
            lines.append("")

    lines.append("=" * 70)

    out_txt.write_text("\n".join(lines), encoding="utf-8")


def build_edge_aggregate_graph(
    reaction_keys: Iterable[str],
    reactants_by_key: Dict[str, Tuple[str, ...]],
    products_by_key: Dict[str, Tuple[str, ...]],
    reaction_id_by_key: Dict[str, str],
) -> "nx.DiGraph":
    import networkx as nx

    G = nx.DiGraph()

    for key in reaction_keys:
        rid = reaction_id_by_key[key]
        reactants = reactants_by_key[key]
        products = products_by_key[key]

        for r in reactants:
            if r not in G:
                G.add_node(r)
        for p in products:
            if p not in G:
                G.add_node(p)

        for r in reactants:
            for p in products:
                if r == p:
                    continue
                if G.has_edge(r, p):
                    G.edges[r, p]["rxn_ids"].append(rid)
                else:
                    G.add_edge(r, p, rxn_ids=[rid])

    # Finalize edge labels
    for u, v, data in G.edges(data=True):
        ids = data.get("rxn_ids", [])
        ids_sorted = sorted(set(ids))
        data["rxn_ids"] = ",".join(ids_sorted)
        if len(ids_sorted) <= 4:
            data["label"] = " / ".join(ids_sorted)
        else:
            data["label"] = " / ".join(ids_sorted[:3]) + f" / +{len(ids_sorted) - 3}"

    return G


def export_gml(
    out_gml: Path,
    graph_smiles: "nx.DiGraph",
    formula_cache: FormulaCache,
    temperatures: List[int],
    roles_by_temp: Dict[int, Dict[str, Dict[str, object]]],
    is_start_any: Dict[str, int],
) -> None:
    import networkx as nx

    # Use SMILES strings as node IDs to keep compatibility with ChemTraYzer-style graphs
    # and with downstream scripts that assume node IDs are SMILES.
    G = nx.DiGraph()

    for s in sorted(graph_smiles.nodes()):
        attrs: Dict[str, object] = {
            "smiles": s,
            "formula": formula_cache.formula(s),
            "is_start": int(is_start_any.get(s, 0)),
        }
        for t in temperatures:
            info = roles_by_temp.get(t, {}).get(s)
            if info:
                attrs[f"role_{t}K"] = str(info.get("role", ""))
                attrs[f"delta_{t}K"] = int(info.get("delta_sum", 0))
        G.add_node(s, **attrs)

    for u, v, data in graph_smiles.edges(data=True):
        G.add_edge(
            u,
            v,
            label=str(data.get("label", "")),
            rxn_ids=str(data.get("rxn_ids", "")),
        )

    nx.write_gml(G, out_gml)


def plot_network_png(
    out_png: Path,
    graph_smiles: "nx.DiGraph",
    formula_cache: FormulaCache,
    edge_label_font_size: int = 4,
    max_smiles_len: int = 40,
    with_edge_labels: bool = True,
) -> None:
    _configure_matplotlib_cache(out_png.parent)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx
    import numpy as np

    n_nodes = graph_smiles.number_of_nodes()
    n_edges = graph_smiles.number_of_edges()

    # Similar heuristic to ChemTraYzer analyzing.py
    if n_nodes > 50:
        pos = nx.spring_layout(graph_smiles, k=2.0, iterations=100, seed=42)
        fig_size = max(15, min(30, n_nodes * 0.4))
        node_size = 220
        font_size = 5
        edge_font = max(3, edge_label_font_size - 1)
    elif n_nodes > 20:
        pos = nx.spring_layout(graph_smiles, k=1.5, iterations=80, seed=42)
        fig_size = max(12, min(25, n_nodes * 0.5))
        node_size = 320
        font_size = 6
        edge_font = edge_label_font_size
    else:
        pos = nx.spring_layout(graph_smiles, k=1.0, iterations=50, seed=42)
        fig_size = 12
        node_size = 520
        font_size = 7
        edge_font = edge_label_font_size + 1

    fig = plt.figure(figsize=(fig_size, fig_size))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    nx.draw_networkx_edges(
        graph_smiles,
        pos,
        ax=ax,
        alpha=0.5,
        arrows=True,
        arrowsize=10,
        edge_color="gray",
        width=0.6,
    )

    nx.draw_networkx_nodes(
        graph_smiles,
        pos,
        ax=ax,
        node_size=node_size,
        node_color="lightblue",
        alpha=0.85,
        linewidths=0.8,
        edgecolors="darkblue",
    )

    labels: Dict[str, str] = {}
    for node in graph_smiles.nodes():
        smi = str(node)
        fml = formula_cache.formula(smi)
        smi_disp = smi if len(smi) <= max_smiles_len else smi[: max_smiles_len - 3] + "..."
        labels[node] = f"{fml}\n{smi_disp}"

    nx.draw_networkx_labels(graph_smiles, pos, labels=labels, ax=ax, font_size=font_size)

    if with_edge_labels and n_edges <= 800:
        edge_labels = {(u, v): d.get("label", "") for u, v, d in graph_smiles.edges(data=True)}
        nx.draw_networkx_edge_labels(
            graph_smiles,
            pos,
            edge_labels=edge_labels,
            ax=ax,
            font_size=edge_font,
            font_color="red",
            alpha=0.7,
            rotate=False,
        )

    plt.savefig(out_png, dpi=300, format="png", bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


def compute_role_flags_for_species(
    species: str,
    temperatures: List[int],
    roles_by_temp: Dict[int, Dict[str, Dict[str, object]]],
) -> Tuple[bool, bool, bool]:
    is_reactant = False
    is_intermediate = False
    is_product = False
    for t in temperatures:
        role = (roles_by_temp.get(t, {}).get(species) or {}).get("role", "")
        if role == "reactant":
            is_reactant = True
        elif role == "intermediate":
            is_intermediate = True
        elif role == "product":
            is_product = True
    return is_reactant, is_intermediate, is_product


def is_role_all_temperatures(
    species: str,
    temperatures: List[int],
    roles_by_temp: Dict[int, Dict[str, Dict[str, object]]],
    role: str,
) -> bool:
    for t in temperatures:
        r = (roles_by_temp.get(t, {}).get(species) or {}).get("role", "")
        if r != role:
            return False
    return True


def compute_deficits(
    graph: "nx.DiGraph",
    temperatures: List[int],
    roles_by_temp: Dict[int, Dict[str, Dict[str, object]]],
    formula_cache: "FormulaCache",
) -> Tuple[Set[str], Set[str], Set[str]]:
    """
    Returns:
      need_in: species requiring an incoming edge (but currently in_degree==0)
      need_out: species requiring an outgoing edge (but currently out_degree==0)
      need_in_nonisomer: product-like species requiring at least 1 incoming edge from a non-isomer formula
    """
    need_in: Set[str] = set()
    need_out: Set[str] = set()
    need_in_nonisomer: Set[str] = set()

    def role_at_temp(species: str, t: int) -> str:
        return str((roles_by_temp.get(t, {}).get(species) or {}).get("role", ""))

    def is_product_any(species: str) -> bool:
        return any(role_at_temp(species, t) == "product" for t in temperatures)

    def has_nonisomer_in_edge(species: str) -> bool:
        f_species = formula_cache.formula(species)
        for pred in graph.predecessors(species):
            if formula_cache.formula(str(pred)) != f_species:
                return True
        return False

    for s in graph.nodes():
        species = str(s)
        is_reactant, is_intermediate, is_product = compute_role_flags_for_species(species, temperatures, roles_by_temp)

        # 1) Intermediates must have both in/out edges.
        if is_intermediate:
            if graph.in_degree(species) == 0:
                need_in.add(species)
            if graph.out_degree(species) == 0:
                need_out.add(species)

        # 2) Reactants must have at least 1 outgoing edge (be consumed by something).
        if is_reactant and graph.out_degree(species) == 0:
            need_out.add(species)

        # 3) Products must have at least 1 incoming edge.
        if is_product and graph.in_degree(species) == 0:
            need_in.add(species)

        # 4) Products must have at least 1 incoming edge from a non-isomer formula.
        #    (Otherwise isomerization cycles can appear as "connected".)
        if is_product_any(species) and not has_nonisomer_in_edge(species):
            need_in_nonisomer.add(species)

    # If a species needs a non-isomer in-edge, the weaker "any in-edge" deficit is redundant.
    need_in.difference_update(need_in_nonisomer)

    return need_in, need_out, need_in_nonisomer


def reaction_fix_sets(
    reactants: Tuple[str, ...],
    products: Tuple[str, ...],
) -> Tuple[Set[str], Set[str]]:
    """
    Compute which species can gain a real in-edge/out-edge (non self-loop) by adding this reaction.
    """
    can_fix_in: Set[str] = set()
    can_fix_out: Set[str] = set()

    for p in products:
        if any(r != p for r in reactants):
            can_fix_in.add(p)
    for r in reactants:
        if any(p != r for p in products):
            can_fix_out.add(r)
    return can_fix_in, can_fix_out


def build_species_graph_for_reaction_keys(
    reaction_keys: Iterable[str],
    reactants_by_key: Dict[str, Tuple[str, ...]],
    products_by_key: Dict[str, Tuple[str, ...]],
) -> "nx.DiGraph":
    import networkx as nx

    G = nx.DiGraph()
    for key in reaction_keys:
        reactants = reactants_by_key.get(key)
        products = products_by_key.get(key)
        if not reactants or not products:
            continue
        participants = set(reactants).union(products)
        for sp in participants:
            G.add_node(sp)
        for r in reactants:
            for p in products:
                if r != p:
                    G.add_edge(r, p)
    return G


def compute_mo_only_reachable_from_start(
    full_graph: "nx.DiGraph",
    formula_cache: "FormulaCache",
    is_start_any: Dict[str, int],
    prefer_start_formula: str = "Mo3O9",
) -> Tuple["nx.DiGraph", List[str], Set[str]]:
    import networkx as nx

    mo_nodes = [n for n in full_graph.nodes() if "Mo" in formula_cache.formula(str(n))]
    mo_graph = full_graph.subgraph(mo_nodes).copy()

    start_nodes = [
        str(n)
        for n in mo_graph.nodes()
        if int(is_start_any.get(str(n), 0)) == 1 and formula_cache.formula(str(n)) == prefer_start_formula
    ]
    if not start_nodes:
        start_nodes = [str(n) for n in mo_graph.nodes() if int(is_start_any.get(str(n), 0)) == 1]

    reachable: Set[str] = set()
    for s in start_nodes:
        if s not in mo_graph:
            continue
        reachable.add(s)
        reachable.update(nx.descendants(mo_graph, s))
    return mo_graph, start_nodes, reachable


def find_rate_tab_path(temp_dir: Path) -> Path:
    merge_seed = temp_dir / "Merge_seed"
    rate_candidates = sorted(merge_seed.glob("merged_*K.rate.tab"))
    if not rate_candidates:
        raise FileNotFoundError(f"Missing merged rate.tab in {merge_seed}")
    return rate_candidates[0]


def augment_global_index_from_rate_tab_for_deficits(
    data_root: Path,
    temperatures: List[int],
    need_in: Set[str],
    need_out: Set[str],
    need_in_nonisomer: Set[str],
    current_nodes: Set[str],
    known_species: Set[str],
    by_key_by_temp: Dict[str, Dict[int, TempReaction]],
    reactants_by_key: Dict[str, Tuple[str, ...]],
    products_by_key: Dict[str, Tuple[str, ...]],
    produces_global: Dict[str, Set[str]],
    consumes_global: Dict[str, Set[str]],
    formula_cache: "FormulaCache",
    max_new_species_per_reaction: int,
    min_existing_participants: int,
    allow_unknown_species: bool = False,
) -> int:
    """
    Add low-frequency reactions from merged_<T>K.rate.tab to fix remaining deficits.

    ChemTraYzer's *.gml mechanism is thresholded by total net flux (-t), which can remove
    some low-occurrence consuming/producing reactions. Those missing edges can make the
    unified network appear non-closed (e.g., an "intermediate" with out_degree==0).

    This function scans the FULL merged_<T>K.rate.tab (including reverse-direction '*'
    entries) and adds reactions that can fix need_in/need_out, while applying simple
    pruning to avoid exploding the candidate pool.

    Returns:
      Number of (reaction_key, temperature) TempReaction entries added.
    """
    targets = set(need_in).union(need_out).union(need_in_nonisomer)
    if not targets:
        return 0

    added = 0

    for t in temperatures:
        rate_tab = find_rate_tab_path(data_root / f"{t}K_0.2")
        with rate_tab.open("r", encoding="utf-8", errors="replace") as f:
            _ = f.readline()
            for line in f:
                if not line:
                    continue
                parts = line.rstrip("\n").split(";")
                if len(parts) < 8:
                    continue

                rid_s = parts[0].strip()
                if not rid_s.startswith("R"):
                    continue

                smiles_raw = parts[3].strip()
                if not smiles_raw or ":" not in smiles_raw:
                    continue

                # quick substring pre-filter
                if not any(s in smiles_raw for s in targets):
                    continue

                N = safe_int(parts[7].strip(), 0)
                if N <= 0:
                    continue

                try:
                    key, reactants, products = canonical_reaction_key(smiles_raw)
                except ValueError:
                    continue

                can_fix_in, can_fix_out = reaction_fix_sets(reactants, products)
                fixes_in_nonisomer: Set[str] = set()
                for p in products:
                    if p not in need_in_nonisomer:
                        continue
                    fp = formula_cache.formula(p)
                    if any(formula_cache.formula(r) != fp for r in reactants if r):
                        fixes_in_nonisomer.add(p)

                if not (
                    can_fix_in.intersection(need_in)
                    or can_fix_out.intersection(need_out)
                    or fixes_in_nonisomer
                ):
                    continue

                participants = set(reactants).union(products)
                if not allow_unknown_species and any(sp not in known_species for sp in participants):
                    continue

                existing_participants = len(participants.intersection(current_nodes))
                if existing_participants < min_existing_participants:
                    continue

                new_species = participants - current_nodes
                if len(new_species) > max_new_species_per_reaction:
                    continue

                # Skip if already present for this temperature
                if key in by_key_by_temp and t in by_key_by_temp[key]:
                    continue

                try:
                    rid = int(rid_s[1:].rstrip("*"))
                except ValueError:
                    rid = 0

                tr = TempReaction(
                    reaction_id=rid,
                    smiles_raw=smiles_raw,
                    key=key,
                    reactants=reactants,
                    products=products,
                    k=safe_float(parts[4].strip(), 0.0),
                    klo=safe_float(parts[5].strip(), 0.0),
                    kup=safe_float(parts[6].strip(), 0.0),
                    N=N,
                    flux=0.0,  # not available outside thresholded GML mechanism
                    formula_raw=parts[2].strip(),
                )

                by_key_by_temp.setdefault(key, {})[t] = tr
                reactants_by_key.setdefault(key, reactants)
                products_by_key.setdefault(key, products)
                for sp in reactants:
                    consumes_global.setdefault(sp, set()).add(key)
                for sp in products:
                    produces_global.setdefault(sp, set()).add(key)

                added += 1

    return added


def complete_network_greedy(
    initial_reaction_keys: Set[str],
    temperatures: List[int],
    roles_by_temp: Dict[int, Dict[str, Dict[str, object]]],
    by_key_by_temp: Dict[str, Dict[int, TempReaction]],
    reactants_by_key: Dict[str, Tuple[str, ...]],
    products_by_key: Dict[str, Tuple[str, ...]],
    produces_global: Dict[str, Set[str]],
    consumes_global: Dict[str, Set[str]],
    formula_cache: "FormulaCache",
    max_iterations: int = 2000,
    max_new_species_total: int = 300,
    max_new_species_per_reaction: int = 5,
    stage: str = "gml_pool",
) -> Tuple[Set[str], List[Dict[str, object]], List[str], Set[str], Set[str], Set[str]]:
    """
    Greedy completion:
      - Start from initial_reaction_keys
      - Iteratively add reactions to satisfy deficits (need_in/need_out) for intermediates/products
    """
    import networkx as nx

    included: Set[str] = set(initial_reaction_keys)

    # Build initial graph
    G = build_species_graph_for_reaction_keys(included, reactants_by_key, products_by_key)

    base_species_count = G.number_of_nodes()
    actions: List[Dict[str, object]] = []
    warnings: List[str] = []

    # Progressive relaxation on new species per reaction
    current_max_new = 0
    while current_max_new <= max_new_species_per_reaction:
        for _ in range(max_iterations):
            need_in, need_out, need_in_nonisomer = compute_deficits(G, temperatures, roles_by_temp, formula_cache)
            if not need_in and not need_out and not need_in_nonisomer:
                return included, actions, warnings, set(), set(), set()

            candidate_keys: Set[str] = set()
            for s in need_in:
                candidate_keys.update(produces_global.get(s, set()))
            for s in need_in_nonisomer:
                candidate_keys.update(produces_global.get(s, set()))
            for s in need_out:
                candidate_keys.update(consumes_global.get(s, set()))
            candidate_keys.difference_update(included)

            best_key: Optional[str] = None
            best_score: Optional[Tuple[int, int, int, int, float]] = None
            best_fixes: Dict[str, List[str]] = {}
            best_new_species: List[str] = []

            current_nodes = set(G.nodes())
            for key in candidate_keys:
                reactants = reactants_by_key.get(key)
                products = products_by_key.get(key)
                if not reactants or not products:
                    continue

                can_fix_in, can_fix_out = reaction_fix_sets(reactants, products)
                fixes_in = sorted(can_fix_in.intersection(need_in))
                fixes_out = sorted(can_fix_out.intersection(need_out))

                # For product-like species, require at least one incoming edge from a non-isomer formula.
                fixes_in_nonisomer: List[str] = []
                for p in products:
                    if p not in need_in_nonisomer:
                        continue
                    fp = formula_cache.formula(p)
                    if any(formula_cache.formula(r) != fp for r in reactants if r):
                        fixes_in_nonisomer.append(p)

                fix_count = len(fixes_in) + len(fixes_out) + len(fixes_in_nonisomer)
                if fix_count == 0:
                    continue

                participants = set(reactants).union(products)
                new_species = sorted(participants - current_nodes)
                new_count = len(new_species)
                if new_count > current_max_new:
                    continue

                if (G.number_of_nodes() - base_species_count + new_count) > max_new_species_total:
                    continue

                temps_present = by_key_by_temp.get(key, {})
                temp_cov = len(temps_present)
                total_N = sum(tr.N for tr in temps_present.values())
                total_flux = sum(tr.flux for tr in temps_present.values())

                score = (
                    fix_count,
                    -new_count,
                    temp_cov,
                    total_N,
                    total_flux,
                )

                if best_score is None or score > best_score:
                    best_score = score
                    best_key = key
                    best_fixes = {"in": fixes_in, "out": fixes_out, "in_nonisomer": fixes_in_nonisomer}
                    best_new_species = new_species

            if best_key is None:
                # No more candidates under current_max_new; break to relax threshold
                break

            included.add(best_key)
            reactants = reactants_by_key[best_key]
            products = products_by_key[best_key]

            for sp in set(reactants).union(products):
                G.add_node(sp)
            for r in reactants:
                for p in products:
                    if r != p:
                        G.add_edge(r, p)

            actions.append(
                {
                    "added_reaction": best_key,
                    "stage": stage,
                    "score": best_score,
                    "fixes": best_fixes,
                    "new_species": best_new_species,
                    "temps_present": sorted(by_key_by_temp.get(best_key, {}).keys()),
                }
            )

        current_max_new += 1
        if current_max_new <= max_new_species_per_reaction:
            warnings.append(
                f"Relaxation: increased max_new_species_per_reaction to {current_max_new} "
                f"(target max {max_new_species_per_reaction})"
            )

    # Final deficits report (returned to caller; caller decides on fallback/pruning)
    need_in, need_out, need_in_nonisomer = compute_deficits(G, temperatures, roles_by_temp, formula_cache)
    return included, actions, warnings, need_in, need_out, need_in_nonisomer


def complete_connectivity_mo_products_to_start(
    data_root: Path,
    temperatures: List[int],
    roles_by_temp: Dict[int, Dict[str, Dict[str, object]]],
    known_species: Set[str],
    is_start_any: Dict[str, int],
    included_keys: Set[str],
    by_key_by_temp: Dict[str, Dict[int, TempReaction]],
    reactants_by_key: Dict[str, Tuple[str, ...]],
    products_by_key: Dict[str, Tuple[str, ...]],
    produces_global: Dict[str, Set[str]],
    consumes_global: Dict[str, Set[str]],
    formula_cache: "FormulaCache",
    max_iterations: int,
    max_new_species_total: int,
    max_new_species_per_reaction: int,
    rate_tab_max_new_species_per_reaction: int,
    rate_tab_min_existing_participants: int,
    rate_tab_allow_unknown_species: bool,
    per_temp_cumulative_N_fraction: float,
) -> Tuple[Set[str], List[Dict[str, object]], List[str], Set[str]]:
    """
    Extra completion stage:
      Ensure Mo-containing 'product in ALL temperatures' species are reachable from Mo3O9 start
      in the Mo-only directed projection (used by Mo3O9 pathway plotting).

    Returns:
      (updated included_keys, actions, warnings, remaining_unreachable_targets)
    """
    import networkx as nx

    actions: List[Dict[str, object]] = []
    warnings: List[str] = []

    if per_temp_cumulative_N_fraction <= 0.0 or per_temp_cumulative_N_fraction > 1.0:
        raise ValueError("--connectivity-per-temp-cum-N must be in (0, 1].")

    # Track introduced species relative to the stage start.
    stage_base_graph = build_species_graph_for_reaction_keys(included_keys, reactants_by_key, products_by_key)
    base_species_count = stage_base_graph.number_of_nodes()

    prev_unreachable: Optional[Set[str]] = None
    for _ in range(max_iterations):
        full_graph = build_species_graph_for_reaction_keys(included_keys, reactants_by_key, products_by_key)
        mo_graph, start_nodes, reachable_mo = compute_mo_only_reachable_from_start(
            full_graph, formula_cache, is_start_any, prefer_start_formula="Mo3O9"
        )

        if not start_nodes:
            warnings.append("Connectivity stage: no start nodes found (is_start_any==1); skipping")
            return included_keys, actions, warnings, set()

        product_all_mo = {
            str(n)
            for n in mo_graph.nodes()
            if is_role_all_temperatures(str(n), temperatures, roles_by_temp, "product")
        }
        unreachable_targets = product_all_mo - reachable_mo
        if not unreachable_targets:
            return included_keys, actions, warnings, set()

        if prev_unreachable == unreachable_targets:
            warnings.append(
                "Connectivity stage: unreachable target set did not shrink; stopping to avoid infinite loop."
            )
            break
        prev_unreachable = set(unreachable_targets)

        current_nodes = set(full_graph.nodes())
        introduced_total = full_graph.number_of_nodes() - base_species_count
        if introduced_total > max_new_species_total:
            warnings.append(
                f"Connectivity stage: introduced_total={introduced_total} exceeded max_new_species_total={max_new_species_total}; stopping."
            )
            break

        # Ensure candidate pool contains low-flux producers of these unreachable targets.
        added_entries = augment_global_index_from_rate_tab_for_deficits(
            data_root=data_root,
            temperatures=temperatures,
            need_in=set(unreachable_targets),
            need_out=set(),
            need_in_nonisomer=set(),
            current_nodes=current_nodes,
            known_species=known_species,
            by_key_by_temp=by_key_by_temp,
            reactants_by_key=reactants_by_key,
            products_by_key=products_by_key,
            produces_global=produces_global,
            consumes_global=consumes_global,
            formula_cache=formula_cache,
            max_new_species_per_reaction=rate_tab_max_new_species_per_reaction,
            min_existing_participants=rate_tab_min_existing_participants,
            allow_unknown_species=rate_tab_allow_unknown_species,
        )
        if added_entries:
            warnings.append(
                f"Connectivity stage: rate.tab augmentation added {added_entries} candidate entries for unreachable targets"
            )

        # Select dominant reaction channels per temperature (by N share), instead of a single best reaction.
        selected_keys: Set[str] = set()
        selected_for: Dict[str, Dict[str, object]] = defaultdict(lambda: {"targets": set(), "temps": set()})

        for target in sorted(unreachable_targets):
            keys = set(produces_global.get(target, set()))
            keys.difference_update(included_keys)
            if not keys:
                continue

            # Build per-temperature N lists for reactions that can connect reachable Mo -> target.
            n_by_temp: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
            total_n_by_temp: Dict[int, int] = defaultdict(int)

            for key in keys:
                reactants = reactants_by_key.get(key)
                products = products_by_key.get(key)
                if not reactants or not products:
                    continue
                if target not in products:
                    continue

                participants = set(reactants).union(products)
                new_species = participants - current_nodes
                if len(new_species) > rate_tab_max_new_species_per_reaction:
                    continue
                if len(participants.intersection(current_nodes)) < rate_tab_min_existing_participants:
                    continue

                # Must have at least one reachable Mo reactant; then adding this reaction creates a Mo->Mo edge.
                mo_reactants = [r for r in reactants if "Mo" in formula_cache.formula(r)]
                if not mo_reactants or not any(r in reachable_mo for r in mo_reactants):
                    continue

                temps_present = by_key_by_temp.get(key, {})
                for t in temperatures:
                    tr = temps_present.get(t)
                    if not tr or tr.N <= 0:
                        continue
                    n_by_temp[t].append((tr.N, key))
                    total_n_by_temp[t] += tr.N

            # Per temperature: take top reactions until cumulative N share exceeds threshold.
            for t, pairs in n_by_temp.items():
                total_n = total_n_by_temp.get(t, 0)
                if total_n <= 0:
                    continue
                pairs_sorted = sorted(pairs, key=lambda x: x[0], reverse=True)
                cum = 0
                for n, key in pairs_sorted:
                    if key in selected_keys:
                        # Still record target/temp contribution
                        selected_for[key]["targets"].add(target)
                        selected_for[key]["temps"].add(t)
                        cum += n
                        if cum / total_n >= per_temp_cumulative_N_fraction:
                            break
                        continue

                    selected_keys.add(key)
                    selected_for[key]["targets"].add(target)
                    selected_for[key]["temps"].add(t)
                    cum += n
                    if cum / total_n >= per_temp_cumulative_N_fraction:
                        break

        if not selected_keys:
            warnings.append(
                "Connectivity stage: no candidate reactions met constraints to connect unreachable targets."
            )
            break

        for key in sorted(selected_keys):
            reactants = reactants_by_key.get(key, tuple())
            products = products_by_key.get(key, tuple())
            participants = set(reactants).union(products)
            new_species = sorted(participants - current_nodes)
            included_keys.add(key)
            actions.append(
                {
                    "added_reaction": key,
                    "stage": "connectivity_mo_products_topN",
                    "score": None,
                    "fixes": {"connectivity": sorted(selected_for[key]["targets"])},
                    "new_species": new_species,
                    "temps_present": sorted(by_key_by_temp.get(key, {}).keys()),
                }
            )

    # Final remaining targets (best-effort)
    final_graph = build_species_graph_for_reaction_keys(included_keys, reactants_by_key, products_by_key)
    mo_graph, _, reachable_mo = compute_mo_only_reachable_from_start(final_graph, formula_cache, is_start_any, prefer_start_formula="Mo3O9")
    product_all_mo = {
        str(n)
        for n in mo_graph.nodes()
        if is_role_all_temperatures(str(n), temperatures, roles_by_temp, "product")
    }
    remaining = product_all_mo - reachable_mo
    return included_keys, actions, warnings, remaining


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge and complete reaction networks across temperatures")
    parser.add_argument("--data-root", default="Total_required_remote_data", help="Input data root")
    parser.add_argument("--out-dir", default="Merge_temperature_test_3", help="Output directory")
    parser.add_argument(
        "--roles-dir",
        default="Merge_temperature_test_2",
        help="Directory containing per-temperature node_roles.csv (default: Merge_temperature_test_2)",
    )
    parser.add_argument("--temps", nargs="*", type=int, default=None, help="Temperatures to include (e.g. 900 1050 ...)")
    parser.add_argument(
        "--exclude-smiles",
        nargs="*",
        default=None,
        help="Exclude these SMILES species from the network (nodes and any reactions containing them)",
    )
    parser.add_argument(
        "--exclude-smiles-file",
        default=None,
        help="File containing SMILES to exclude, one per line (blank lines and # comments ignored)",
    )
    parser.add_argument(
        "--exclude-smiles-from-common",
        action="store_true",
        help="Also apply --exclude-smiles to the common subset export (default: exclude only affects completion/network outputs)",
    )

    parser.add_argument(
        "--completion-mode",
        choices=["dominant", "role_prune", "greedy"],
        default="dominant",
        help="Completion strategy (default: dominant, keeps species fixed to common-subset)",
    )
    parser.add_argument(
        "--dominant-per-temp-cum",
        type=float,
        default=0.8,
        help="Dominant mode: per (species, temp, direction) include reactions until cumulative share >= this fraction (default: 0.8)",
    )
    parser.add_argument(
        "--dominant-metric",
        choices=["N", "flux"],
        default="flux",
        help="Dominant/role_prune mode: contribution metric to rank reactions (default: flux)",
    )

    parser.add_argument(
        "--role-reactant-out-cum",
        type=float,
        default=0.8,
        help="Role-prune mode: reactant species keep consuming reactions until cumulative share >= this fraction (default: 0.8)",
    )
    parser.add_argument(
        "--role-reactant-topk-produce",
        type=int,
        default=None,
        help="Role-prune mode (optional override): reactants keep top-K producing channels; when set, reactants use top-K instead of cumulative selection",
    )
    parser.add_argument(
        "--role-reactant-topk-consume",
        type=int,
        default=None,
        help="Role-prune mode (optional override): reactants keep top-K consuming channels; when set, reactants use top-K instead of cumulative selection",
    )
    parser.add_argument(
        "--role-intermediate-topk-produce",
        type=int,
        default=4,
        help="Role-prune mode: intermediates keep top-K producing channels (default: 4)",
    )
    parser.add_argument(
        "--role-intermediate-topk-consume",
        type=int,
        default=4,
        help="Role-prune mode: intermediates keep top-K consuming channels (default: 4)",
    )
    parser.add_argument(
        "--role-product-topk-produce",
        type=int,
        default=4,
        help="Role-prune mode: products keep top-K producing channels (default: 4)",
    )
    parser.add_argument(
        "--role-product-topk-consume",
        type=int,
        default=0,
        help="Role-prune mode: products keep top-K consuming channels (default: 0)",
    )
    parser.add_argument(
        "--role-third-vs-second-min-ratio",
        type=float,
        default=0.5,
        help="Role-prune mode: when selecting top-3, drop rank-3 if (flux_3 / flux_2) < this ratio (default: 0.5)",
    )
    parser.add_argument(
        "--role-second-vs-first-min-ratio",
        type=float,
        default=0.5,
        help="Role-prune mode: when selecting top-2, drop rank-2 if (flux_2 / flux_1) < this ratio (default: 0.5)",
    )
    parser.add_argument(
        "--role-fill-from-common",
        action="store_true",
        help="Role-prune mode: start from common (true-subset) reactions and only add channels to satisfy per-(species,temp,dir) top-K quotas",
    )

    parser.add_argument("--max-iterations", type=int, default=2000, help="Max completion iterations")
    parser.add_argument("--max-new-species-total", type=int, default=300, help="Max total new species introduced")
    parser.add_argument("--max-new-species-per-reaction", type=int, default=5, help="Max new species allowed per added reaction")

    parser.add_argument("--no-plots", action="store_true", help="Skip PNG plotting")

    parser.add_argument(
        "--no-rate-tab-fallback",
        action="store_true",
        help="Disable fallback: scan full merged_<T>K.rate.tab to fix remaining deficits",
    )
    parser.add_argument(
        "--rate-tab-max-new-species-per-reaction",
        type=int,
        default=0,
        help="Fallback scan: keep reactions introducing at most this many new species (default: 0)",
    )
    parser.add_argument(
        "--rate-tab-min-existing-participants",
        type=int,
        default=2,
        help="Fallback scan: require at least this many participants already in current network (default: 2)",
    )
    parser.add_argument(
        "--rate-tab-allow-unknown-species",
        action="store_true",
        help="Fallback scan: allow reactions containing species absent from any GML roles tables",
    )
    parser.add_argument(
        "--connectivity-per-temp-cum-N",
        type=float,
        default=0.7,
        help="Connectivity stage: per temperature, include reactions until cumulative N share >= this fraction (default: 0.7)",
    )

    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    roles_dir = Path(args.roles_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exclude_smiles = load_exclude_smiles(exclude_list=args.exclude_smiles, exclude_file=args.exclude_smiles_file)

    temperatures = args.temps or discover_temperatures(data_root)
    if not temperatures:
        raise FileNotFoundError(f"No temperature folders found under {data_root}")

    # Load per-temperature roles (from previous step you requested)
    roles_by_temp: Dict[int, Dict[str, Dict[str, object]]] = {}
    for t in temperatures:
        role_csv = roles_dir / f"{t}K_0.2" / "node_roles.csv"
        if not role_csv.exists():
            raise FileNotFoundError(f"Missing roles file: {role_csv}")
        roles_by_temp[t] = load_species_roles(role_csv)

    known_species: Set[str] = set()
    for t in temperatures:
        known_species.update(roles_by_temp.get(t, {}).keys())

    # Load networks
    nets: Dict[int, TemperatureNetwork] = {}
    for t in temperatures:
        temp_dir = data_root / f"{t}K_0.2"
        nets[t] = load_temperature_network(temp_dir, t)
        print(f"{t}K: reactions={len(nets[t].reactions)}")

    by_key_by_temp, reactants_by_key, products_by_key, produces_global, consumes_global = build_global_reaction_index(nets)

    # True subset (intersection across all temps)
    key_sets = [set(nets[t].reactions.keys()) for t in temperatures]
    common_keys = set.intersection(*key_sets) if key_sets else set()
    common_keys_sorted = sorted(common_keys)

    if exclude_smiles and args.exclude_smiles_from_common:
        filtered: List[str] = []
        dropped = 0
        for key in common_keys_sorted:
            _, reactants, products = canonical_reaction_key(key)
            participants = set(reactants).union(products)
            if participants.intersection(exclude_smiles):
                dropped += 1
                continue
            filtered.append(key)
        common_keys_sorted = filtered
        print(
            f"\nCommon (true subset) reactions: {len(common_keys)} (before exclude), {len(common_keys_sorted)} (after exclude, dropped {dropped})"
        )
    else:
        print(f"\nCommon (true subset) reactions: {len(common_keys_sorted)}")

    formula_cache = FormulaCache()

    # is_start flag aggregated (any temp)
    is_start_any: Dict[str, int] = {}
    for t in temperatures:
        for smi, v in nets[t].is_start.items():
            if v:
                is_start_any[smi] = 1

    # Export common subset
    common_csv = out_dir / "common_subset_unified_reaction_network.csv"
    common_gml = out_dir / "common_subset_unified_reaction_network.gml"
    common_txt = out_dir / "common_subset_reaction_equations.txt"
    common_stats = out_dir / "common_subset_statistics_report.txt"
    common_roles_csv = out_dir / "common_subset_species_roles.csv"
    common_png = out_dir / "common_subset_reaction_network.png"

    export_reaction_csv(
        common_csv,
        common_keys_sorted,
        temperatures,
        by_key_by_temp,
        reactants_by_key,
        products_by_key,
        formula_cache,
    )
    export_equations_txt(common_txt, common_keys_sorted, formula_cache)
    export_statistics_report(
        common_stats,
        common_keys_sorted,
        temperatures,
        by_key_by_temp,
        reactants_by_key,
        products_by_key,
        formula_cache,
        title="Common Reaction Network (True Subset) - Statistics Report",
    )

    common_species = sorted({sp for k in common_keys_sorted for sp in reactants_by_key[k] + products_by_key[k]})
    write_species_roles_table(common_roles_csv, common_species, temperatures, roles_by_temp, formula_cache)

    reaction_id_by_key_common = {k: f"R{i:04d}" for i, k in enumerate(common_keys_sorted, 1)}
    graph_common = build_edge_aggregate_graph(common_keys_sorted, reactants_by_key, products_by_key, reaction_id_by_key_common)
    export_gml(common_gml, graph_common, formula_cache, temperatures, roles_by_temp, is_start_any)

    if not args.no_plots:
        plot_network_png(common_png, graph_common, formula_cache, with_edge_labels=True)

    # Completion (step 2)
    actions: List[Dict[str, object]] = []
    warnings: List[str] = []
    completion_meta: Dict[str, object] = {}
    export_by_key_by_temp = by_key_by_temp
    export_reactants_by_key = reactants_by_key
    export_products_by_key = products_by_key

    if args.completion_mode == "dominant":
        base_species_set = set(common_species)
        # Build dominant candidate pool from FULL merged_<T>K.rate.tab, but keep only reactions
        # whose participants are all within base_species_set (no new species introduced).
        dom_nets: Dict[int, TemperatureNetwork] = {}
        for t in temperatures:
            temp_dir = data_root / f"{t}K_0.2"
            dom_nets[t] = load_temperature_network_full_rate_tab_filtered(temp_dir, t, base_species_set)
            print(f"{t}K dominant pool: reactions={len(dom_nets[t].reactions)}")

        dom_by_key_by_temp, dom_reactants_by_key, dom_products_by_key, _, _ = build_global_reaction_index(dom_nets)
        export_by_key_by_temp = dom_by_key_by_temp
        export_reactants_by_key = dom_reactants_by_key
        export_products_by_key = dom_products_by_key

        selected_keys, selected_by, warnings_sel = select_dominant_reactions_within_species(
            base_species=base_species_set,
            temperatures=temperatures,
            nets=dom_nets,
            by_key_by_temp=dom_by_key_by_temp,
            reactants_by_key=dom_reactants_by_key,
            products_by_key=dom_products_by_key,
            metric=args.dominant_metric,
            per_temp_cumulative_fraction=args.dominant_per_temp_cum,
        )
        warnings.extend(warnings_sel)

        included_keys = set(common_keys_sorted).union(selected_keys)
        added_keys = sorted(set(included_keys) - set(common_keys_sorted))

        for key in added_keys:
            contexts = selected_by.get(key, [])
            temps_selected = sorted({int(c["temperature"]) for c in contexts if "temperature" in c})
            species_selected = sorted({str(c["species"]) for c in contexts if "species" in c})
            actions.append(
                {
                    "added_reaction": key,
                    "stage": "dominant_selection",
                    "metric": args.dominant_metric,
                    "per_temp_cumulative_fraction": args.dominant_per_temp_cum,
                    "n_contexts": len(contexts),
                    "temps_selected": temps_selected,
                    "species_selected_count": len(species_selected),
                    "species_selected_examples": species_selected[:8],
                    "new_species": [],
                    "temps_present": sorted(export_by_key_by_temp.get(key, {}).keys()),
                }
            )

        completion_meta = {
            "mode": "dominant",
            "metric": args.dominant_metric,
            "per_temp_cumulative_fraction": args.dominant_per_temp_cum,
            "candidate_pool": "full_rate_tab_filtered_by_base_species",
            "base_species_count": len(base_species_set),
            "base_reaction_count": len(common_keys_sorted),
            "selected_reaction_count": len(selected_keys),
            "added_reaction_count": len(added_keys),
            "final_reaction_count": len(included_keys),
        }

        (out_dir / "dominant_selection_trace.json").write_text(
            json.dumps(
                {
                    "meta": completion_meta,
                    "selected_by": selected_by,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    elif args.completion_mode == "role_prune":
        base_species_set = set(common_species)
        base_keys_for_completion: Set[str] = set(common_keys_sorted)
        if exclude_smiles:
            base_species_set.difference_update(exclude_smiles)
            filtered_keys: Set[str] = set()
            for key in common_keys_sorted:
                _, reactants, products = canonical_reaction_key(key)
                if set(reactants).union(products).issubset(base_species_set):
                    filtered_keys.add(key)
            base_keys_for_completion = filtered_keys
        # Candidate pool: FULL merged_<T>K.rate.tab filtered to participants ⊆ base_species_set.
        dom_nets: Dict[int, TemperatureNetwork] = {}
        for t in temperatures:
            temp_dir = data_root / f"{t}K_0.2"
            dom_nets[t] = load_temperature_network_full_rate_tab_filtered(temp_dir, t, base_species_set)
            print(f"{t}K role_prune pool: reactions={len(dom_nets[t].reactions)}")

        dom_by_key_by_temp, dom_reactants_by_key, dom_products_by_key, _, _ = build_global_reaction_index(dom_nets)
        export_by_key_by_temp = dom_by_key_by_temp
        export_reactants_by_key = dom_reactants_by_key
        export_products_by_key = dom_products_by_key

        if args.role_fill_from_common:
            selected_keys, selected_by, warnings_sel = select_role_pruned_reactions_fill_from_initial(
                initial_reaction_keys=base_keys_for_completion,
                base_species=base_species_set,
                temperatures=temperatures,
                nets=dom_nets,
                roles_by_temp=roles_by_temp,
                metric=args.dominant_metric,
                reactant_topk_produce=int(args.role_reactant_topk_produce or 0),
                reactant_topk_consume=int(args.role_reactant_topk_consume or 0),
                intermediate_topk_produce=int(args.role_intermediate_topk_produce or 0),
                intermediate_topk_consume=int(args.role_intermediate_topk_consume or 0),
                product_topk_produce=int(args.role_product_topk_produce or 0),
                product_topk_consume=int(args.role_product_topk_consume or 0),
                second_vs_first_min_ratio=args.role_second_vs_first_min_ratio,
                third_vs_second_min_ratio=args.role_third_vs_second_min_ratio,
            )
        else:
            selected_keys, selected_by, warnings_sel = select_role_pruned_reactions_within_species(
                base_species=base_species_set,
                temperatures=temperatures,
                nets=dom_nets,
                roles_by_temp=roles_by_temp,
                metric=args.dominant_metric,
                reactant_out_cumulative_fraction=args.role_reactant_out_cum,
                reactant_topk_produce=args.role_reactant_topk_produce,
                reactant_topk_consume=args.role_reactant_topk_consume,
                intermediate_topk_produce=args.role_intermediate_topk_produce,
                intermediate_topk_consume=args.role_intermediate_topk_consume,
                product_topk_produce=args.role_product_topk_produce,
                product_topk_consume=args.role_product_topk_consume,
                second_vs_first_min_ratio=args.role_second_vs_first_min_ratio,
                third_vs_second_min_ratio=args.role_third_vs_second_min_ratio,
            )
        warnings.extend(warnings_sel)

        included_keys = set(base_keys_for_completion).union(selected_keys)
        added_keys = sorted(set(included_keys) - set(base_keys_for_completion))

        for key in added_keys:
            contexts = selected_by.get(key, [])
            temps_selected = sorted({int(c["temperature"]) for c in contexts if "temperature" in c})
            species_selected = sorted({str(c["species"]) for c in contexts if "species" in c})
            roles_selected = sorted({str(c.get("role", "")) for c in contexts if c.get("role", "")})
            actions.append(
                {
                    "added_reaction": key,
                    "stage": "role_prune_selection",
                    "metric": args.dominant_metric,
                    "reactant_out_cumulative_fraction": args.role_reactant_out_cum,
                    "reactant_topk_produce": args.role_reactant_topk_produce,
                    "reactant_topk_consume": args.role_reactant_topk_consume,
                    "intermediate_topk_produce": args.role_intermediate_topk_produce,
                    "intermediate_topk_consume": args.role_intermediate_topk_consume,
                    "product_topk_produce": args.role_product_topk_produce,
                    "product_topk_consume": args.role_product_topk_consume,
                    "second_vs_first_min_ratio": args.role_second_vs_first_min_ratio,
                    "third_vs_second_min_ratio": args.role_third_vs_second_min_ratio,
                    "fill_from_common": bool(args.role_fill_from_common),
                    "n_contexts": len(contexts),
                    "temps_selected": temps_selected,
                    "species_selected_count": len(species_selected),
                    "roles_selected": roles_selected,
                    "species_selected_examples": species_selected[:8],
                    "new_species": [],
                    "temps_present": sorted(export_by_key_by_temp.get(key, {}).keys()),
                }
            )

        completion_meta = {
            "mode": "role_prune",
            "metric": args.dominant_metric,
            "reactant_out_cumulative_fraction": args.role_reactant_out_cum,
            "reactant_topk_produce": args.role_reactant_topk_produce,
            "reactant_topk_consume": args.role_reactant_topk_consume,
            "intermediate_topk_produce": args.role_intermediate_topk_produce,
            "intermediate_topk_consume": args.role_intermediate_topk_consume,
            "product_topk_produce": args.role_product_topk_produce,
            "product_topk_consume": args.role_product_topk_consume,
            "second_vs_first_min_ratio": args.role_second_vs_first_min_ratio,
            "third_vs_second_min_ratio": args.role_third_vs_second_min_ratio,
            "fill_from_common": bool(args.role_fill_from_common),
            "candidate_pool": "full_rate_tab_filtered_by_base_species",
            "base_species_count": len(base_species_set),
            "base_reaction_count": len(base_keys_for_completion),
            "selected_reaction_count": len(selected_keys),
            "added_reaction_count": len(added_keys),
            "final_reaction_count": len(included_keys),
        }

        (out_dir / "role_prune_selection_trace.json").write_text(
            json.dumps(
                {
                    "meta": completion_meta,
                    "selected_by": selected_by,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    else:
        included_keys, actions, warnings, need_in, need_out, need_in_nonisomer = complete_network_greedy(
            initial_reaction_keys=set(common_keys_sorted),
            temperatures=temperatures,
            roles_by_temp=roles_by_temp,
            by_key_by_temp=by_key_by_temp,
            reactants_by_key=reactants_by_key,
            products_by_key=products_by_key,
            produces_global=produces_global,
            consumes_global=consumes_global,
            formula_cache=formula_cache,
            max_iterations=args.max_iterations,
            max_new_species_total=args.max_new_species_total,
            max_new_species_per_reaction=args.max_new_species_per_reaction,
            stage="gml_pool",
        )

        # If still not closed, scan full rate.tab for low-frequency reactions to fix deficits.
        if (need_in or need_out or need_in_nonisomer) and not args.no_rate_tab_fallback:
            current_graph = build_species_graph_for_reaction_keys(included_keys, reactants_by_key, products_by_key)
            added_entries = augment_global_index_from_rate_tab_for_deficits(
                data_root=data_root,
                temperatures=temperatures,
                need_in=need_in,
                need_out=need_out,
                need_in_nonisomer=need_in_nonisomer,
                current_nodes=set(current_graph.nodes()),
                known_species=known_species,
                by_key_by_temp=by_key_by_temp,
                reactants_by_key=reactants_by_key,
                products_by_key=products_by_key,
                produces_global=produces_global,
                consumes_global=consumes_global,
                formula_cache=formula_cache,
                max_new_species_per_reaction=args.rate_tab_max_new_species_per_reaction,
                min_existing_participants=args.rate_tab_min_existing_participants,
                allow_unknown_species=args.rate_tab_allow_unknown_species,
            )
            warnings.append(
                f"Rate.tab fallback: added {added_entries} (reaction_key, temperature) entries to candidate pool"
            )

            included_keys, actions2, warnings2, need_in, need_out, need_in_nonisomer = complete_network_greedy(
                initial_reaction_keys=set(included_keys),
                temperatures=temperatures,
                roles_by_temp=roles_by_temp,
                by_key_by_temp=by_key_by_temp,
                reactants_by_key=reactants_by_key,
                products_by_key=products_by_key,
                produces_global=produces_global,
                consumes_global=consumes_global,
                formula_cache=formula_cache,
                max_iterations=args.max_iterations,
                max_new_species_total=args.max_new_species_total,
                max_new_species_per_reaction=args.max_new_species_per_reaction,
                stage="rate_tab_fallback",
            )
            actions.extend(actions2)
            warnings.extend(warnings2)

        # Extra stage: ensure Mo-only product_all species are reachable from Mo3O9 start(s)
        included_keys, actions3, warnings3, remaining_unreachable = complete_connectivity_mo_products_to_start(
            data_root=data_root,
            temperatures=temperatures,
            roles_by_temp=roles_by_temp,
            known_species=known_species,
            is_start_any=is_start_any,
            included_keys=set(included_keys),
            by_key_by_temp=by_key_by_temp,
            reactants_by_key=reactants_by_key,
            products_by_key=products_by_key,
            produces_global=produces_global,
            consumes_global=consumes_global,
            formula_cache=formula_cache,
            max_iterations=args.max_iterations,
            max_new_species_total=args.max_new_species_total,
            max_new_species_per_reaction=args.max_new_species_per_reaction,
            rate_tab_max_new_species_per_reaction=args.rate_tab_max_new_species_per_reaction,
            rate_tab_min_existing_participants=args.rate_tab_min_existing_participants,
            rate_tab_allow_unknown_species=args.rate_tab_allow_unknown_species,
            per_temp_cumulative_N_fraction=args.connectivity_per_temp_cum_N,
        )
        actions.extend(actions3)
        warnings.extend(warnings3)
        if remaining_unreachable:
            warnings.append(
                "Unresolved Mo-only connectivity targets (product_all not reachable): "
                + ", ".join(sorted(remaining_unreachable)[:20])
            )

        # Re-check deficits after connectivity stage (in case new species were introduced).
        current_graph = build_species_graph_for_reaction_keys(included_keys, reactants_by_key, products_by_key)
        need_in, need_out, need_in_nonisomer = compute_deficits(
            current_graph, temperatures, roles_by_temp, formula_cache
        )
        if (need_in or need_out or need_in_nonisomer) and not args.no_rate_tab_fallback:
            # Ensure candidate pool contains missing low-flux reactions, then close again.
            added_entries = augment_global_index_from_rate_tab_for_deficits(
                data_root=data_root,
                temperatures=temperatures,
                need_in=need_in,
                need_out=need_out,
                need_in_nonisomer=need_in_nonisomer,
                current_nodes=set(current_graph.nodes()),
                known_species=known_species,
                by_key_by_temp=by_key_by_temp,
                reactants_by_key=reactants_by_key,
                products_by_key=products_by_key,
                produces_global=produces_global,
                consumes_global=consumes_global,
                formula_cache=formula_cache,
                max_new_species_per_reaction=args.rate_tab_max_new_species_per_reaction,
                min_existing_participants=args.rate_tab_min_existing_participants,
                allow_unknown_species=args.rate_tab_allow_unknown_species,
            )
            if added_entries:
                warnings.append(
                    f"Post-connectivity rate.tab augmentation: added {added_entries} (reaction_key, temperature) entries"
                )

        included_keys, actions4, warnings4, need_in, need_out, need_in_nonisomer = complete_network_greedy(
            initial_reaction_keys=set(included_keys),
            temperatures=temperatures,
            roles_by_temp=roles_by_temp,
            by_key_by_temp=by_key_by_temp,
            reactants_by_key=reactants_by_key,
            products_by_key=products_by_key,
            produces_global=produces_global,
            consumes_global=consumes_global,
            formula_cache=formula_cache,
            max_iterations=args.max_iterations,
            max_new_species_total=args.max_new_species_total,
            max_new_species_per_reaction=args.max_new_species_per_reaction,
            stage="post_connectivity",
        )
        actions.extend(actions4)
        warnings.extend(warnings4)

        if need_in:
            warnings.append("Unresolved need_in species (first 20): " + ", ".join(sorted(need_in)[:20]))
        if need_out:
            warnings.append("Unresolved need_out species (first 20): " + ", ".join(sorted(need_out)[:20]))
        if need_in_nonisomer:
            warnings.append(
                "Unresolved need_in_nonisomer species (first 20): " + ", ".join(sorted(need_in_nonisomer)[:20])
            )

    included_sorted = sorted(included_keys)
    print(f"\nCompleted unified reaction set size: {len(included_sorted)}")

    # Export unified network
    unified_csv = out_dir / "unified_reaction_network.csv"
    unified_gml = out_dir / "unified_reaction_network.gml"
    unified_txt = out_dir / "reaction_equations.txt"
    unified_stats = out_dir / "statistics_report.txt"
    unified_roles_csv = out_dir / "species_roles.csv"
    unified_png = out_dir / "unified_reaction_network.png"
    completion_report = out_dir / "network_completion_report.txt"

    extra_cols: Dict[str, Dict[str, object]] = {}
    if args.completion_mode == "dominant":
        for act in actions:
            key = str(act["added_reaction"])
            extra_cols[key] = {
                "added": True,
                "stage": str(act.get("stage", "")),
                "metric": str(act.get("metric", "")),
                "per_temp_cumulative_fraction": act.get("per_temp_cumulative_fraction", ""),
                "n_contexts": act.get("n_contexts", ""),
                "temps_selected": ",".join(str(t) for t in act.get("temps_selected", [])),
                "species_selected_count": act.get("species_selected_count", ""),
                "species_selected_examples": ",".join(act.get("species_selected_examples", [])),
                "new_species": "",
            }
    elif args.completion_mode == "role_prune":
        for act in actions:
            key = str(act["added_reaction"])
            extra_cols[key] = {
                "added": True,
                "stage": str(act.get("stage", "")),
                "metric": str(act.get("metric", "")),
                "reactant_out_cumulative_fraction": act.get("reactant_out_cumulative_fraction", ""),
                "reactant_topk_produce": act.get("reactant_topk_produce", ""),
                "reactant_topk_consume": act.get("reactant_topk_consume", ""),
                "intermediate_topk_produce": act.get("intermediate_topk_produce", ""),
                "intermediate_topk_consume": act.get("intermediate_topk_consume", ""),
                "product_topk_produce": act.get("product_topk_produce", ""),
                "product_topk_consume": act.get("product_topk_consume", ""),
                "second_vs_first_min_ratio": act.get("second_vs_first_min_ratio", ""),
                "third_vs_second_min_ratio": act.get("third_vs_second_min_ratio", ""),
                "fill_from_common": act.get("fill_from_common", ""),
                "n_contexts": act.get("n_contexts", ""),
                "temps_selected": ",".join(str(t) for t in act.get("temps_selected", [])),
                "roles_selected": ",".join(act.get("roles_selected", [])),
                "species_selected_count": act.get("species_selected_count", ""),
                "species_selected_examples": ",".join(act.get("species_selected_examples", [])),
                "new_species": "",
            }
    else:
        for act in actions:
            key = str(act["added_reaction"])
            extra_cols[key] = {
                "added": True,
                "stage": str(act.get("stage", "")),
                "fixes_in": ",".join(act["fixes"].get("in", [])),
                "fixes_in_nonisomer": ",".join(act["fixes"].get("in_nonisomer", [])),
                "fixes_out": ",".join(act["fixes"].get("out", [])),
                "fixes_connectivity": ",".join(act["fixes"].get("connectivity", [])),
                "new_species": ",".join(act.get("new_species", [])),
            }

    export_reaction_csv(
        unified_csv,
        included_sorted,
        temperatures,
        export_by_key_by_temp,
        export_reactants_by_key,
        export_products_by_key,
        formula_cache,
        extra_columns=extra_cols,
    )
    export_equations_txt(unified_txt, included_sorted, formula_cache)

    export_statistics_report(
        unified_stats,
        included_sorted,
        temperatures,
        export_by_key_by_temp,
        export_reactants_by_key,
        export_products_by_key,
        formula_cache,
        title=(
            "Unified Reaction Network (Completed; dominant selection within common species) - Statistics Report"
            if args.completion_mode == "dominant"
            else (
                "Unified Reaction Network (Completed; role-based pruning within common species) - Statistics Report"
                if args.completion_mode == "role_prune"
                else "Unified Reaction Network (Completed) - Statistics Report"
            )
        ),
        extra_lines=[
            "",
            "6. Completion summary",
            "-" * 70,
            f"Initial common reactions: {len(common_keys_sorted)}",
            f"Added reactions: {len(actions)}",
            f"Final reactions: {len(included_sorted)}",
        ],
    )

    unified_species = sorted({sp for k in included_sorted for sp in export_reactants_by_key[k] + export_products_by_key[k]})
    write_species_roles_table(unified_roles_csv, unified_species, temperatures, roles_by_temp, formula_cache)

    reaction_id_by_key_unified = {k: f"R{i:04d}" for i, k in enumerate(included_sorted, 1)}
    graph_unified = build_edge_aggregate_graph(included_sorted, export_reactants_by_key, export_products_by_key, reaction_id_by_key_unified)
    export_gml(unified_gml, graph_unified, formula_cache, temperatures, roles_by_temp, is_start_any)
    if not args.no_plots:
        plot_network_png(unified_png, graph_unified, formula_cache, with_edge_labels=False)

    # Closure / deficit check (global across temperatures, role flags aggregated)
    need_in_u, need_out_u, need_in_nonisomer_u = compute_deficits(graph_unified, temperatures, roles_by_temp, formula_cache)
    closure_report = out_dir / "closure_deficits_report.txt"
    closure_lines: List[str] = []
    closure_lines.append("=" * 70)
    closure_lines.append("Closure Deficits Report (Unified Network)")
    closure_lines.append("=" * 70)
    closure_lines.append("")
    closure_lines.append(f"Temperatures: {', '.join(str(t) for t in temperatures)}")
    closure_lines.append(f"Completion mode: {args.completion_mode}")
    closure_lines.append(f"Reactions: {len(included_sorted)}")
    closure_lines.append(f"Species: {len(set(graph_unified.nodes()))}")
    closure_lines.append("")
    closure_lines.append(f"need_in: {len(need_in_u)}")
    if need_in_u:
        closure_lines.append("  " + ", ".join(sorted(need_in_u)))
    closure_lines.append(f"need_out: {len(need_out_u)}")
    if need_out_u:
        closure_lines.append("  " + ", ".join(sorted(need_out_u)))
    closure_lines.append(f"need_in_nonisomer: {len(need_in_nonisomer_u)}")
    if need_in_nonisomer_u:
        closure_lines.append("  " + ", ".join(sorted(need_in_nonisomer_u)))
    closure_report.write_text("\n".join(closure_lines), encoding="utf-8")

    # Completion report (trace)
    report_lines: List[str] = []
    report_lines.append("=" * 70)
    report_lines.append("Network Completion Report")
    report_lines.append("=" * 70)
    report_lines.append("")
    report_lines.append(f"Temperatures: {', '.join(str(t) for t in temperatures)}")
    report_lines.append(f"Completion mode: {args.completion_mode}")
    report_lines.append(f"Initial common reactions: {len(common_keys_sorted)}")
    report_lines.append(f"Added reactions: {len(actions)}")
    report_lines.append(f"Final reactions: {len(included_sorted)}")
    if completion_meta:
        report_lines.append("")
        report_lines.append("Completion meta:")
        report_lines.append("-" * 70)
        for k in sorted(completion_meta.keys()):
            report_lines.append(f"{k}: {completion_meta[k]}")
    report_lines.append("")
    report_lines.append("Closure deficits (global; aggregated roles)")
    report_lines.append("-" * 70)
    report_lines.append(f"need_in: {len(need_in_u)}")
    report_lines.append(f"need_out: {len(need_out_u)}")
    report_lines.append(f"need_in_nonisomer: {len(need_in_nonisomer_u)}")
    report_lines.append("")
    if warnings:
        report_lines.append("Warnings / Relaxations:")
        for w in warnings:
            report_lines.append(f"  - {w}")
        report_lines.append("")
    report_lines.append("Added reactions (in order):")
    for i, act in enumerate(actions, 1):
        report_lines.append(f"{i:04d}\t[{act.get('stage','')}]\t{act['added_reaction']}")
        if args.completion_mode in {"dominant", "role_prune"}:
            if act.get("metric") is not None:
                report_lines.append(f"      metric: {act.get('metric','')}")
            if act.get("per_temp_cumulative_fraction") is not None:
                report_lines.append(f"      per_temp_cumulative_fraction: {act.get('per_temp_cumulative_fraction','')}")
            if act.get("reactant_out_cumulative_fraction") is not None:
                report_lines.append(f"      reactant_out_cumulative_fraction: {act.get('reactant_out_cumulative_fraction','')}")
            if act.get("reactant_topk_produce") is not None:
                report_lines.append(f"      reactant_topk_produce: {act.get('reactant_topk_produce','')}")
            if act.get("reactant_topk_consume") is not None:
                report_lines.append(f"      reactant_topk_consume: {act.get('reactant_topk_consume','')}")
            if act.get("intermediate_topk_produce") is not None:
                report_lines.append(f"      intermediate_topk_produce: {act.get('intermediate_topk_produce','')}")
            if act.get("intermediate_topk_consume") is not None:
                report_lines.append(f"      intermediate_topk_consume: {act.get('intermediate_topk_consume','')}")
            if act.get("product_topk_produce") is not None:
                report_lines.append(f"      product_topk_produce: {act.get('product_topk_produce','')}")
            if act.get("product_topk_consume") is not None:
                report_lines.append(f"      product_topk_consume: {act.get('product_topk_consume','')}")
            if act.get("second_vs_first_min_ratio") is not None:
                report_lines.append(f"      second_vs_first_min_ratio: {act.get('second_vs_first_min_ratio','')}")
            if act.get("third_vs_second_min_ratio") is not None:
                report_lines.append(f"      third_vs_second_min_ratio: {act.get('third_vs_second_min_ratio','')}")
            report_lines.append(f"      n_contexts: {act.get('n_contexts','')}")
            report_lines.append(f"      temps_selected: {', '.join(str(t) for t in act.get('temps_selected', []))}")
            if act.get("roles_selected"):
                report_lines.append(f"      roles_selected: {', '.join(act.get('roles_selected', []))}")
            report_lines.append(f"      species_selected_examples: {', '.join(act.get('species_selected_examples', []))}")
            report_lines.append(f"      temps_present: {', '.join(str(t) for t in act.get('temps_present', []))}")
        else:
            report_lines.append(f"      fixes_in:  {', '.join(act['fixes'].get('in', []))}")
            report_lines.append(f"      fixes_in_nonisomer: {', '.join(act['fixes'].get('in_nonisomer', []))}")
            report_lines.append(f"      fixes_out: {', '.join(act['fixes'].get('out', []))}")
            if act["fixes"].get("connectivity"):
                report_lines.append(f"      fixes_connectivity: {', '.join(act['fixes'].get('connectivity', []))}")
            report_lines.append(f"      new_species: {', '.join(act.get('new_species', []))}")
            report_lines.append(f"      temps_present: {', '.join(str(t) for t in act.get('temps_present', []))}")
    completion_report.write_text("\n".join(report_lines), encoding="utf-8")

    # Save machine-readable trace too
    (out_dir / "network_completion_trace.json").write_text(json.dumps(actions, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nDone. Outputs in: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
