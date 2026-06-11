#!/usr/bin/env python3
"""
Filter an existing unified reaction network (GML + CSV) by removing selected species.

This is a post-processing step intended for pruning unstable / negligible species without
re-running the full merge+completion pipeline.

Overwrites in --out-dir (default: Merge_temperature_test_2):
  - unified_reaction_network.gml
  - unified_reaction_network.csv
  - unified_reaction_network.png
  - reaction_equations.txt
  - species_roles.csv (if present; rows removed)
  - statistics_report.txt (updated summary + connectivity check)

Also writes:
  - connectivity_report.txt
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import pandas as pd

import networkx as nx

import sys

sys.dont_write_bytecode = True


def _configure_matplotlib_cache(out_dir: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(out_dir / ".mplconfig"))


def parse_smiles_list(value: object) -> List[str]:
    if value is None:
        return []
    if isinstance(value, float) and pd.isna(value):
        return []
    s = str(value).strip()
    if not s:
        return []
    return [x for x in s.split(",") if x]


def reaction_mentions_removed(row: "pd.Series", removed: Set[str]) -> bool:
    reactants = set(parse_smiles_list(row.get("reactants")))
    products = set(parse_smiles_list(row.get("products")))
    return bool((reactants | products) & removed)


def label_for_rids(ids_sorted: Sequence[str]) -> str:
    if len(ids_sorted) <= 4:
        return " / ".join(ids_sorted)
    return " / ".join(ids_sorted[:3]) + f" / +{len(ids_sorted) - 3}"


def build_edge_map_from_reactions(df: "pd.DataFrame") -> Dict[Tuple[str, str], List[str]]:
    edge_map: Dict[Tuple[str, str], List[str]] = defaultdict(list)

    for _, r in df.iterrows():
        rid = str(r["reaction_id"])
        reactants = parse_smiles_list(r.get("reactants"))
        products = parse_smiles_list(r.get("products"))

        for u in reactants:
            for v in products:
                if u == v:
                    continue
                edge_map[(u, v)].append(rid)

    return edge_map


def build_filtered_graph(
    original_gml: Path,
    filtered_reactions: "pd.DataFrame",
    removed_species: Set[str],
) -> "nx.DiGraph":
    G0 = nx.read_gml(original_gml)
    G = nx.DiGraph()

    for n, data in G0.nodes(data=True):
        smi = str(n)
        if smi in removed_species:
            continue
        G.add_node(smi, **deepcopy(dict(data)))

    edge_map = build_edge_map_from_reactions(filtered_reactions)
    for (u, v), rids in edge_map.items():
        if u in removed_species or v in removed_species:
            continue
        if u not in G:
            G.add_node(u, smiles=u)
        if v not in G:
            G.add_node(v, smiles=v)
        ids_sorted = sorted(set(rids))
        G.add_edge(u, v, rxn_ids=",".join(ids_sorted), label=label_for_rids(ids_sorted))

    return G


def plot_network_png(
    out_png: Path,
    graph: "nx.DiGraph",
    edge_label_font_size: int = 4,
    max_smiles_len: int = 40,
    with_edge_labels: bool = True,
) -> None:
    _configure_matplotlib_cache(out_png.parent)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    n_nodes = graph.number_of_nodes()
    n_edges = graph.number_of_edges()

    # Similar heuristic to ChemTraYzer analyzing.py
    if n_nodes > 50:
        pos = nx.spring_layout(graph, k=2.0, iterations=100, seed=42)
        fig_size = max(15, min(30, n_nodes * 0.4))
        node_size = 220
        font_size = 5
        edge_font = max(3, edge_label_font_size - 1)
    elif n_nodes > 20:
        pos = nx.spring_layout(graph, k=1.5, iterations=80, seed=42)
        fig_size = max(12, min(25, n_nodes * 0.5))
        node_size = 320
        font_size = 6
        edge_font = edge_label_font_size
    else:
        pos = nx.spring_layout(graph, k=1.0, iterations=50, seed=42)
        fig_size = 12
        node_size = 520
        font_size = 7
        edge_font = edge_label_font_size + 1

    fig = plt.figure(figsize=(fig_size, fig_size))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    nx.draw_networkx_edges(
        graph,
        pos,
        ax=ax,
        alpha=0.5,
        arrows=True,
        arrowsize=10,
        edge_color="gray",
        width=0.6,
    )

    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        node_size=node_size,
        node_color="lightblue",
        alpha=0.85,
        linewidths=0.8,
        edgecolors="darkblue",
    )

    labels: Dict[str, str] = {}
    for node, data in graph.nodes(data=True):
        smi = str(node)
        formula = str(data.get("formula", ""))
        smi_disp = smi if len(smi) <= max_smiles_len else smi[: max_smiles_len - 3] + "..."
        labels[node] = f"{formula}\n{smi_disp}" if formula else smi_disp

    nx.draw_networkx_labels(graph, pos, labels=labels, ax=ax, font_size=font_size)

    if with_edge_labels and n_edges <= 800:
        edge_labels = {(u, v): d.get("label", "") for u, v, d in graph.edges(data=True)}
        nx.draw_networkx_edge_labels(
            graph,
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


def export_equations_txt(out_txt: Path, reactions: "pd.DataFrame") -> None:
    with out_txt.open("w", encoding="utf-8") as f:
        for _, r in reactions.sort_values("reaction_id").iterrows():
            f.write(f"{r['reaction_id']}\t{r['formula']}\t{r['smiles_reaction']}\n")


def export_species_roles_csv(out_csv: Path, removed_species: Set[str]) -> None:
    if not out_csv.exists():
        return
    df = pd.read_csv(out_csv)
    if "smiles" not in df.columns:
        return
    df = df[~df["smiles"].astype(str).isin(removed_species)].copy()
    df.to_csv(out_csv, index=False)


def _as_int(x: object, default: int = 0) -> int:
    try:
        if x is None:
            return default
        if isinstance(x, str) and not x.strip():
            return default
        return int(float(x))
    except Exception:
        return default


def check_connectivity(graph: "nx.DiGraph") -> Dict[str, object]:
    starts = [n for n, d in graph.nodes(data=True) if _as_int(d.get("is_start", 0), 0) == 1]
    reachable: Set[str] = set(starts)
    for s in starts:
        reachable |= nx.descendants(graph, s)

    unreachable = sorted([str(n) for n in graph.nodes() if str(n) not in reachable])
    weak_comps = list(nx.weakly_connected_components(graph))
    comp_sizes = sorted([len(c) for c in weak_comps], reverse=True)

    # Identify components without any start node
    starts_set = set(starts)
    comps_without_start: List[List[str]] = []
    for comp in weak_comps:
        if not (comp & starts_set):
            comps_without_start.append(sorted(str(n) for n in comp))

    return {
        "n_nodes": graph.number_of_nodes(),
        "n_edges": graph.number_of_edges(),
        "starts": sorted(str(s) for s in starts),
        "n_starts": len(starts),
        "n_unreachable": len(unreachable),
        "unreachable": unreachable,
        "n_weak_components": len(weak_comps),
        "weak_component_sizes": comp_sizes,
        "components_without_start": comps_without_start,
    }


def export_statistics_report(
    out_txt: Path,
    reactions: "pd.DataFrame",
    graph: "nx.DiGraph",
    title: str,
    connectivity: Dict[str, object],
    removed_species: Sequence[str],
) -> None:
    # Reaction type distribution
    type_count: Counter = Counter()
    for _, r in reactions.iterrows():
        n_r = int(r.get("n_reactants", 0))
        n_p = int(r.get("n_products", 0))
        type_count[f"{n_r}->{n_p}"] += 1

    # Temperature coverage distribution
    temp_cov: Counter = Counter()
    for _, r in reactions.iterrows():
        n_t = int(r.get("n_temps", 0))
        temp_cov[n_t] += 1

    # Species formula distribution
    formula_count: Counter = Counter()
    for _, d in graph.nodes(data=True):
        formula = str(d.get("formula", "")).strip()
        if formula:
            formula_count[formula] += 1

    lines: List[str] = []
    lines.append("=" * 70)
    lines.append(title)
    lines.append("=" * 70)
    lines.append("")

    lines.append("1. Overview")
    lines.append("-" * 70)
    lines.append(f"Total reactions: {len(reactions)}")
    lines.append(f"Total species: {graph.number_of_nodes()}")
    lines.append("")

    lines.append("2. Reaction Type Distribution")
    lines.append("-" * 70)
    for k, v in sorted(type_count.items()):
        lines.append(f"{k}: {v}")
    lines.append("")

    lines.append("3. Temperature Coverage Distribution")
    lines.append("-" * 70)
    for n, v in sorted(temp_cov.items()):
        lines.append(f"{n} temp(s): {v}")
    lines.append("")

    lines.append("4. Top 20 Formulas")
    lines.append("-" * 70)
    for formula, count in formula_count.most_common(20):
        lines.append(f"{formula}: {count} isomers")
    lines.append("")

    lines.append("5. Sample Reactions (First 10 by reaction_id)")
    lines.append("-" * 70)
    for _, r in reactions.sort_values("reaction_id").head(10).iterrows():
        lines.append(f"{r['reaction_id']}: {r['formula']}")
        lines.append(f"        SMILES: {r['smiles_reaction']}")
    lines.append("")

    lines.append("6. Filter summary")
    lines.append("-" * 70)
    lines.append("Removed species (SMILES):")
    for s in removed_species:
        lines.append(f"  - {s}")
    lines.append("")

    lines.append("7. Connectivity check")
    lines.append("-" * 70)
    lines.append(f"Start nodes: {connectivity.get('n_starts')} (is_start==1)")
    lines.append(f"Weakly connected components: {connectivity.get('n_weak_components')}")
    lines.append(f"Unreachable from start set (directed): {connectivity.get('n_unreachable')}")
    if connectivity.get("n_unreachable"):
        for s in connectivity.get("unreachable", [])[:50]:
            lines.append(f"  - {s}")
        if len(connectivity.get("unreachable", [])) > 50:
            lines.append("  - ...")
    if connectivity.get("components_without_start"):
        lines.append("")
        lines.append("Components without any start node:")
        for comp in connectivity["components_without_start"][:5]:
            lines.append(f"  - size={len(comp)}")
            for s in comp[:20]:
                lines.append(f"      {s}")
            if len(comp) > 20:
                lines.append("      ...")
        if len(connectivity["components_without_start"]) > 5:
            lines.append("  - ...")
    lines.append("")
    lines.append("=" * 70)

    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Filter unified reaction network by removing selected species")
    parser.add_argument("--in-gml", default="Merge_temperature_test_2/unified_reaction_network.gml", help="Input unified GML")
    parser.add_argument("--in-csv", default="Merge_temperature_test_2/unified_reaction_network.csv", help="Input unified CSV")
    parser.add_argument("--out-dir", default="Merge_temperature_test_2", help="Output directory (will overwrite files)")
    parser.add_argument(
        "--remove-smiles",
        nargs="+",
        required=True,
        help="One or more species SMILES to remove (exact node IDs in GML)",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    in_gml = Path(args.in_gml)
    in_csv = Path(args.in_csv)

    removed_species = set(str(s) for s in args.remove_smiles)

    # Load + filter reactions CSV
    df = pd.read_csv(in_csv)
    mask_remove = df.apply(lambda r: reaction_mentions_removed(r, removed_species), axis=1)
    removed_reactions = df[mask_remove].copy()
    kept_reactions = df[~mask_remove].copy()

    # Overwrite unified CSV
    out_csv = out_dir / "unified_reaction_network.csv"
    kept_reactions.to_csv(out_csv, index=False)

    # Build filtered graph from kept reactions but keep original node attrs
    graph = build_filtered_graph(original_gml=in_gml, filtered_reactions=kept_reactions, removed_species=removed_species)

    out_gml = out_dir / "unified_reaction_network.gml"
    nx.write_gml(graph, out_gml)

    # Network PNG
    out_png = out_dir / "unified_reaction_network.png"
    plot_network_png(out_png, graph)

    # Equations and species roles
    export_equations_txt(out_dir / "reaction_equations.txt", kept_reactions)
    export_species_roles_csv(out_dir / "species_roles.csv", removed_species=removed_species)

    # Connectivity + statistics
    connectivity = check_connectivity(graph)
    (out_dir / "connectivity_report.txt").write_text(
        "\n".join(
            [
                f"nodes={connectivity['n_nodes']}",
                f"edges={connectivity['n_edges']}",
                f"starts={connectivity['n_starts']}",
                f"weak_components={connectivity['n_weak_components']} sizes={connectivity['weak_component_sizes']}",
                f"unreachable_from_start={connectivity['n_unreachable']}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    export_statistics_report(
        out_txt=out_dir / "statistics_report.txt",
        reactions=kept_reactions,
        graph=graph,
        title="Unified Reaction Network (Filtered) - Statistics Report",
        connectivity=connectivity,
        removed_species=sorted(removed_species),
    )

    print(f"Removed reactions: {len(removed_reactions)}")
    print(f"Kept reactions: {len(kept_reactions)}")
    print(f"Wrote: {out_gml}")
    print(f"Wrote: {out_csv}")
    print(f"Wrote: {out_png}")
    print(f"Wrote: {out_dir / 'reaction_equations.txt'}")
    print(f"Wrote: {out_dir / 'statistics_report.txt'}")
    print(f"Wrote: {out_dir / 'connectivity_report.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

