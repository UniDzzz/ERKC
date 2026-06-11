#!/usr/bin/env python3
"""
Classify Merge_seed network nodes as reactant / intermediate / product by net accumulation.

For each temperature directory under Total_required_remote_data/<T>K_0.2:
  - Read Merge_seed/merged_*.gml to get node SMILES labels (species).
  - For each seed*/bonds.reaxff.reac, compute per-species initial and final counts:
      * Initial counts: virtual creation reactions at the first timestep (lines like "t::SMILES")
      * Final counts: destructor reactions at the last timestep (lines like "t:SMILES:")
    Net accumulation (delta) = final - initial.
  - Aggregate deltas across seeds and classify:
      delta_sum < 0 -> reactant
      delta_sum == 0 -> intermediate
      delta_sum > 0 -> product

This avoids scanning multi-GB merged *.spec.tab files while producing the same net-accumulation
classification (it uses the exact seed start/end states that are encoded in the *.reac files).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class SeedCounts:
    seed_name: str
    reac_path: Path
    t_init: int
    t_final: int
    init_counts: Counter
    final_counts: Counter


def _natural_seed_key(path: Path) -> Tuple[int, str]:
    name = path.name
    m = re.search(r"(\d+)", name)
    return (int(m.group(1)) if m else 10**9, name)


def _parse_gml_string(value_text: str) -> str:
    value_text = value_text.strip()
    if len(value_text) >= 2 and value_text[0] == '"' and value_text[-1] == '"':
        return value_text[1:-1]
    return value_text


def load_gml_nodes(gml_path: Path) -> List[Dict[str, object]]:
    """
    Minimal GML parser for ChemTraYzer outputs.
    Returns a list of {node_id:int|str, label:str, is_start:int|None}.
    """
    nodes: List[Dict[str, object]] = []
    in_node = False
    node_id: Optional[str] = None
    label: Optional[str] = None
    is_start: Optional[int] = None

    with gml_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if line == "node [":
                in_node = True
                node_id = None
                label = None
                is_start = None
                continue
            if not in_node:
                continue

            if line.startswith("id "):
                node_id = line.split(" ", 1)[1].strip()
            elif line.startswith("label "):
                label = _parse_gml_string(line.split(" ", 1)[1])
            elif line.startswith("is_start "):
                try:
                    is_start = int(line.split(" ", 1)[1].strip())
                except ValueError:
                    is_start = None
            elif line == "]":
                in_node = False
                if label is not None:
                    nodes.append({"node_id": node_id, "label": label, "is_start": is_start})

    return nodes


def parse_seed_reac_initial_final_counts(reac_path: Path) -> SeedCounts:
    """
    Parse a bonds.reaxff.reac file and return initial and final counts per SMILES.

    The file encodes reactions as:
        <timestep>:<reactants_comma_separated>:<products_comma_separated>

    We compute:
      - init_counts: species counts after applying *all* reactions at the first timestep (t_init)
      - final_counts: species counts after applying all reactions in the file, *excluding*
        destructor reactions at the last timestep (t_final).

    Destructor reactions (if present) have empty products and clear all molecules at the end.
    For net-accumulation purposes we want the state *before* that clearing.
    """
    seed_name = reac_path.parent.name
    init_counts: Counter = Counter()
    final_counts: Counter = Counter()

    t_init: Optional[int] = None
    t_final: Optional[int] = None

    # Pass 1: find first and last timestep (cheap parse)
    with reac_path.open("r", encoding="utf-8", errors="replace") as f:
        _ = f.readline()
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            parts = line.split(":", 1)
            if len(parts) < 2:
                continue
            try:
                t = int(parts[0])
            except ValueError:
                continue
            if t_init is None:
                t_init = t
            t_final = t

    if t_init is None or t_final is None:
        raise RuntimeError(f"Failed to parse timesteps from {reac_path}")

    # Pass 2: accumulate counts; skip end-of-file destructor reactions if present.
    with reac_path.open("r", encoding="utf-8", errors="replace") as f:
        _ = f.readline()
        for raw in f:
            line = raw.strip()
            if not line:
                continue

            parts = line.split(":", 2)
            if len(parts) != 3:
                continue

            t_str, reactants_str, products_str = parts
            try:
                t = int(t_str)
            except ValueError:
                continue

            # Destructor reactions (if present) occur at the final timestep with empty products.
            is_destructor = (t == t_final and products_str == "" and reactants_str != "")
            if is_destructor:
                continue

            reactants = [s.strip() for s in reactants_str.split(",") if s.strip()]
            products = [s.strip() for s in products_str.split(",") if s.strip()]

            for sp in reactants:
                final_counts[sp] -= 1
                if t == t_init:
                    init_counts[sp] -= 1
            for sp in products:
                final_counts[sp] += 1
                if t == t_init:
                    init_counts[sp] += 1

    return SeedCounts(
        seed_name=seed_name,
        reac_path=reac_path,
        t_init=t_init,
        t_final=t_final,
        init_counts=init_counts,
        final_counts=final_counts,
    )


def classify_delta(delta_sum: int) -> str:
    if delta_sum < 0:
        return "reactant"
    if delta_sum > 0:
        return "product"
    return "intermediate"


def write_text_list(path: Path, items: Iterable[Tuple[str, int]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for smiles, delta in items:
            f.write(f"{smiles}\t{delta}\n")


def analyze_temperature_dir(temp_dir: Path, out_root: Path) -> Dict[str, object]:
    merge_seed_dir = temp_dir / "Merge_seed"
    if not merge_seed_dir.is_dir():
        raise FileNotFoundError(f"Missing directory: {merge_seed_dir}")

    gml_candidates = sorted(merge_seed_dir.glob("*.gml"))
    if not gml_candidates:
        raise FileNotFoundError(f"No .gml found in {merge_seed_dir}")
    gml_path = gml_candidates[0]

    nodes = load_gml_nodes(gml_path)
    node_by_label: Dict[str, Dict[str, object]] = {}
    for n in nodes:
        node_by_label[str(n["label"])] = n
    node_labels = sorted(node_by_label.keys())

    seed_reac_paths = sorted(temp_dir.glob("seed*/bonds.reaxff.reac"), key=_natural_seed_key)
    if not seed_reac_paths:
        raise FileNotFoundError(f"No seed*/bonds.reaxff.reac found under {temp_dir}")

    seed_counts: List[SeedCounts] = [parse_seed_reac_initial_final_counts(p) for p in seed_reac_paths]

    # Output folder for this temperature
    out_dir = out_root / temp_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build CSV rows
    seed_names = [s.seed_name for s in seed_counts]
    fieldnames = [
        "node_id",
        "is_start",
        "smiles",
        "role",
        "delta_sum",
        "init_sum",
        "final_sum",
        "delta_mean",
    ]
    for seed in seed_names:
        fieldnames += [f"init_{seed}", f"final_{seed}", f"delta_{seed}"]

    rows: List[Dict[str, object]] = []
    role_counts = Counter()

    for smiles in node_labels:
        init_sum = 0
        final_sum = 0
        deltas_by_seed: Dict[str, int] = {}
        init_by_seed: Dict[str, int] = {}
        final_by_seed: Dict[str, int] = {}

        for sc in seed_counts:
            init_val = int(sc.init_counts.get(smiles, 0))
            final_val = int(sc.final_counts.get(smiles, 0))
            delta_val = final_val - init_val

            init_sum += init_val
            final_sum += final_val
            init_by_seed[sc.seed_name] = init_val
            final_by_seed[sc.seed_name] = final_val
            deltas_by_seed[sc.seed_name] = delta_val

        delta_sum = final_sum - init_sum
        role = classify_delta(delta_sum)
        role_counts[role] += 1

        node_meta = node_by_label.get(smiles, {})
        row: Dict[str, object] = {
            "node_id": node_meta.get("node_id", ""),
            "is_start": node_meta.get("is_start", ""),
            "smiles": smiles,
            "role": role,
            "delta_sum": delta_sum,
            "init_sum": init_sum,
            "final_sum": final_sum,
            "delta_mean": (delta_sum / float(len(seed_counts))) if seed_counts else 0.0,
        }
        for seed in seed_names:
            row[f"init_{seed}"] = init_by_seed.get(seed, 0)
            row[f"final_{seed}"] = final_by_seed.get(seed, 0)
            row[f"delta_{seed}"] = deltas_by_seed.get(seed, 0)

        rows.append(row)

    # Sort for readability: role then delta magnitude
    role_order = {"reactant": 0, "intermediate": 1, "product": 2}
    rows.sort(key=lambda r: (role_order.get(str(r["role"]), 99), int(r["delta_sum"])))

    csv_path = out_dir / "node_roles.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Write role lists
    reactants = [(r["smiles"], int(r["delta_sum"])) for r in rows if r["role"] == "reactant"]
    intermediates = [(r["smiles"], int(r["delta_sum"])) for r in rows if r["role"] == "intermediate"]
    products = [(r["smiles"], int(r["delta_sum"])) for r in rows if r["role"] == "product"]

    reactants.sort(key=lambda x: x[1])  # most negative first
    products.sort(key=lambda x: x[1], reverse=True)  # most positive first

    write_text_list(out_dir / "reactants.txt", reactants)
    write_text_list(out_dir / "intermediates.txt", intermediates)
    write_text_list(out_dir / "products.txt", products)

    summary = {
        "temperature_dir": temp_dir.name,
        "gml": str(gml_path),
        "n_nodes": len(node_labels),
        "n_seeds": len(seed_counts),
        "seeds": [
            {
                "seed": sc.seed_name,
                "reac": str(sc.reac_path),
                "t_init": sc.t_init,
                "t_final": sc.t_final,
                "n_init_species": len(sc.init_counts),
                "n_final_species": len(sc.final_counts),
                "n_init_molecules": int(sum(sc.init_counts.values())),
                "n_final_molecules": int(sum(sc.final_counts.values())),
            }
            for sc in seed_counts
        ],
        "role_counts": dict(role_counts),
        "outputs": {
            "node_roles_csv": str(csv_path),
            "reactants_txt": str(out_dir / "reactants.txt"),
            "intermediates_txt": str(out_dir / "intermediates.txt"),
            "products_txt": str(out_dir / "products.txt"),
        },
    }

    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Classify Merge_seed nodes as reactant/intermediate/product by net accumulation"
    )
    parser.add_argument(
        "--data-root",
        default="Total_required_remote_data",
        help="Root directory containing <T>K_0.2 folders (default: Total_required_remote_data)",
    )
    parser.add_argument(
        "--out-dir",
        default="Merge_temperature_test_2",
        help="Output directory (default: Merge_temperature_test_2)",
    )
    parser.add_argument(
        "--pattern",
        default="*K_0.2",
        help='Glob pattern under data-root (default: "*K_0.2")',
    )

    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    temp_dirs = sorted([Path(p) for p in glob(str(data_root / args.pattern)) if Path(p).is_dir()])
    if not temp_dirs:
        raise FileNotFoundError(f"No temperature directories found under {data_root} with pattern {args.pattern}")

    all_summaries: List[Dict[str, object]] = []
    for temp_dir in temp_dirs:
        print(f"\n=== Processing {temp_dir.name} ===")
        summary = analyze_temperature_dir(temp_dir, out_root)
        all_summaries.append(summary)
        print(
            f"  nodes={summary['n_nodes']}, seeds={summary['n_seeds']}, "
            f"roles={summary['role_counts']}"
        )

    with (out_root / "summary_all_temperatures.json").open("w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2, ensure_ascii=False)

    print(f"\nDone. Output root: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
