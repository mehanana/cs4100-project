"""
Scaling experiment for the search methods on random sequences.
For each length, several random sequences are made, and every method is run on each one.
Exact methods are stopped once they expand MAX_NODES nodes, so no run can use up all the memory.

Usage (from hp-folding):
    python experiments/search_scaling.py           # lengths 10 to 25, 5 sequences each 
    python experiments/search_scaling.py --quick   # lengths 10 to 14, 2 sequences each, for a fast check
Writes results/search_scaling.csv (one row per run) and saves figures/search_scaling.png,
which shows runtime, nodes expanded, and energy gap against sequence length.
"""
import csv, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collections import defaultdict
from functools import partial
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from hp.runner import run_experiments
from hp.search import (SearchLimitReached, astar, astar_tight, dfs, dfs_exhaustive, greedy, ucs,
                       weighted_astar)

QUICK = "--quick" in sys.argv
LENGTHS = [10, 12, 14] if QUICK else [10, 13, 16, 19, 22, 25]
PER_LENGTH = 2 if QUICK else 5
H_FRACTION = 0.5
MAX_NODES = 200_000 if QUICK else 2_000_000
OUT_CSV = Path("results/search_scaling.csv")

METHODS = {
    "Exhaustive DFS": partial(dfs_exhaustive, max_nodes=MAX_NODES),
    "DFS": partial(dfs, max_nodes=MAX_NODES),
    "UCS": partial(ucs, max_nodes=MAX_NODES),
    "A*": partial(astar, max_nodes=MAX_NODES),
    "A* tight": partial(astar_tight, max_nodes=MAX_NODES),
    "Weighted A* 1.5": partial(weighted_astar, weight=1.5, max_nodes=MAX_NODES),
    "Weighted A* 2": partial(weighted_astar, weight=2.0, max_nodes=MAX_NODES),
    "Greedy": partial(greedy, max_nodes=MAX_NODES),
}

def random_sequence(n, seed):
    # Each amino acid is H with probability H_FRACTION. Same seed always gives the same sequence.
    rng = random.Random(1000 * n + seed)
    return "".join("H" if rng.random() < H_FRACTION else "P" for _ in range(n))

def make_sequences():
    # The optimal energy comes from A* with the tighter heuristic, which is exact.
    # If it hits the node limit, the optimum is unknown and the energy gap is left blank.
    seqs = []
    for n in LENGTHS:
        for seed in range(PER_LENGTH):
            seq = random_sequence(n, seed)
            try:
                best = astar_tight(seq, max_nodes=MAX_NODES).energy
            except SearchLimitReached:
                best = None
            seqs.append((f"n{n}_s{seed}", seq, best))
    return seqs

def plot_scaling(path):
    with OUT_CSV.open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for method in METHODS:
        by_length = defaultdict(list)
        for r in rows:
            if r["method"] == method:
                by_length[int(r["length"])].append(r)
        xs, runtime, nodes, gap_xs, gap = [], [], [], [], []
        for n in LENGTHS:
            ok = [r for r in by_length[n] if r["status"] == "ok"]
            if len(ok) < len(by_length[n]) or not ok:
                # skip lengths where any run hit the node limit
                continue  
            xs.append(n)
            runtime.append(np.median([float(r["runtime_s"]) for r in ok]))
            nodes.append(np.median([int(r["nodes_expanded"]) for r in ok]))
            # blank when the optimum is unknown
            known = [int(r["gap"]) for r in ok if r["gap"] != ""]  
            if known:
                gap_xs.append(n)
                gap.append(np.mean(known))
        axes[0].plot(xs, runtime, marker="o", label=method)
        axes[1].plot(xs, nodes, marker="o", label=method)
        axes[2].plot(gap_xs, gap, marker="o", label=method)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("median runtime (s, log scale)")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("median nodes expanded (log scale)")
    axes[2].set_ylabel("mean energy gap from optimal")
    for ax in axes:
        ax.set_xlabel("sequence length (amino acids)")
        ax.set_xticks(LENGTHS)
    axes[2].legend(fontsize=8)
    fig.suptitle(f"Search methods on random sequences ({PER_LENGTH} per length, "
                 f"lines stop where a method hit the {MAX_NODES:,} node limit)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)

if __name__ == "__main__":
    Path("figures").mkdir(exist_ok=True)
    if OUT_CSV.exists():
        OUT_CSV.unlink()  
    run_experiments(METHODS, make_sequences(), OUT_CSV)
    plot_scaling("figures/search_scaling.png")
    print("\nSaved results/search_scaling.csv and figures/search_scaling.png")
    plt.show() 