"""
Runs every search method on the short test sequences and all eight benchmarks.
Each method is stopped once it expands MAX_NODES nodes, so no run can use up all the memory.

Usage (from hp-folding):
    python experiments/search_benchmarks.py           # full run 
    python experiments/search_benchmarks.py --quick   # small node limit, for a fast check
Writes results/search_benchmarks.csv (one row per run) and saves three figures:
    figures/search_nodes_bar.png    nodes expanded by each method on the 12 and 20 amino acid sequences
    figures/search_energy.png       percent of the best-known contacts each method found on each benchmark
    figures/search_folds_S1-1.png   the fold each method found on S1-1
"""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from functools import partial
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from data.benchmarks import BENCHMARKS, SHORT
from hp.runner import run_experiments
from hp.search import (astar, astar_tight, dfs, dfs_exhaustive, greedy, greedy_tight, ucs,
                       weighted_astar)
from hp.visualize import plot_folds

QUICK = "--quick" in sys.argv
MAX_NODES = 100_000 if QUICK else 2_000_000
OUT_CSV = Path("results/search_benchmarks.csv")

# Methods that are fast enough to try on every sequence
METHODS = {
    "DFS": partial(dfs, max_nodes=MAX_NODES),
    "UCS": partial(ucs, max_nodes=MAX_NODES),
    "A*": partial(astar, max_nodes=MAX_NODES),
    "A* tight": partial(astar_tight, max_nodes=MAX_NODES),
    "Weighted A* 1.5": partial(weighted_astar, weight=1.5, max_nodes=MAX_NODES),
    "Weighted A* 2": partial(weighted_astar, weight=2.0, max_nodes=MAX_NODES),
    "Weighted A* 3": partial(weighted_astar, weight=3.0, max_nodes=MAX_NODES),
    "Greedy": partial(greedy, max_nodes=MAX_NODES),
    "Greedy tight": partial(greedy_tight, max_nodes=MAX_NODES),
}

def read_rows():
    with OUT_CSV.open() as f:
        return list(csv.DictReader(f))

def plot_nodes_bar(rows, seq_ids, path):
    # Grouped bar chart of nodes expanded, one group per sequence, on a log scale
    methods = ["Exhaustive DFS"] + list(METHODS)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    width = 0.8 / len(methods)
    for m_i, method in enumerate(methods):
        heights = []
        for sid in seq_ids:
            match = [r for r in rows if r["method"] == method and r["seq_id"] == sid and r["status"] == "ok"]
            heights.append(int(match[0]["nodes_expanded"]) if match else np.nan)
        x = np.arange(len(seq_ids)) + (m_i - len(methods) / 2 + 0.5) * width
        ax.bar(x, heights, width, label=method)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(seq_ids)))
    ax.set_xticklabels(seq_ids)
    ax.set_ylabel("nodes expanded (log scale)")
    ax.set_title("Nodes expanded by each search method (missing bars did not finish)")
    ax.legend(fontsize=8, ncol=2, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)

def plot_energy(rows, path):
    # Grouped bar chart of the percent of best-known contacts each method found on each benchmark
    seq_ids = [b[0] for b in BENCHMARKS]
    methods = list(METHODS)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    width = 0.8 / len(methods)
    for m_i, method in enumerate(methods):
        heights = []
        for sid in seq_ids:
            match = [r for r in rows if r["method"] == method and r["seq_id"] == sid and r["status"] == "ok"]
            heights.append(100 * int(match[0]["energy"]) / int(match[0]["best_known"]) if match else np.nan)
        x = np.arange(len(seq_ids)) + (m_i - len(methods) / 2 + 0.5) * width
        ax.bar(x, heights, width, label=method)
    ax.axhline(100, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(np.arange(len(seq_ids)))
    ax.set_xticklabels([f"{b[0]}\n(n={len(b[1])})" for b in BENCHMARKS])
    ax.set_ylabel("percent of best-known contacts")
    ax.set_ylim(0, 110)
    ax.set_title("Fold quality on the benchmarks (missing bars did not finish)")
    ax.legend(fontsize=8, ncol=2, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)

if __name__ == "__main__":
    Path("figures").mkdir(exist_ok=True)
    if OUT_CSV.exists():
        OUT_CSV.unlink()  
    # Exhaustive DFS checks every fold, so it only runs on the short sequences
    found = run_experiments({"Exhaustive DFS": partial(dfs_exhaustive, max_nodes=MAX_NODES)},
                            SHORT, OUT_CSV)
    found.update(run_experiments(METHODS, SHORT + BENCHMARKS, OUT_CSV))
    rows = read_rows()
    plot_nodes_bar(rows, ["hand12", "S1-1", "S1-1b"], "figures/search_nodes_bar.png")
    plot_energy(rows, "figures/search_energy.png")
    s1 = [b for b in BENCHMARKS if b[0] == "S1-1"][0][1]
    folds = {m: found[(m, "S1-1", None)].coords for m in METHODS if (m, "S1-1", None) in found}
    plot_folds(s1, folds, save_path="figures/search_folds_S1-1.png", cols=3)
    # Print a short summary table
    print(f"\n{'method':>16} {'sequence':>8} {'energy':>7} {'best':>5} {'nodes':>10} {'time (s)':>9}")
    for r in rows:
        energy = r["energy"] if r["status"] == "ok" else "limit"
        print(f"{r['method']:>16} {r['seq_id']:>8} {energy:>7} {r['best_known']:>5} "
              f"{r['nodes_expanded'] or '':>10} {float(r['runtime_s']):>9.2f}")
    print("\nSaved results/search_benchmarks.csv and three figures in figures/")
    plt.show()  