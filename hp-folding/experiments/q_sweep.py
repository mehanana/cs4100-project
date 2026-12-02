"""Quick hyperparameter sweep for tabular Q-learning, one factor at a time.

Starts from a baseline config and varies one hyperparameter at a time, so each row of the
summary answers "what happens if I change just this?" Much cheaper than a full grid.

Usage (from hp-folding):
    python experiments/q_sweep.py           # full sweep on the 20-residue benchmarks (~10 min)
    python experiments/q_sweep.py --quick   # tiny smoke test (~20 s)
Writes results/q_sweep.csv (one row per run) and prints a summary table.
"""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collections import defaultdict
from functools import partial
from pathlib import Path

from data.benchmarks import BENCHMARKS
from hp.rl import tabular_q
from hp.runner import run_experiments

QUICK = "--quick" in sys.argv
BASE = dict(episodes=2000 if QUICK else 20000, alpha=0.5, dead_end_penalty=-10.0, eps_end=0.05)
VARY = {
    "alpha": [0.1, 0.9],
    "dead_end_penalty": [-2.0, -30.0],
    "eps_end": [0.01, 0.2],
    "episodes": [500, 5000] if QUICK else [5000, 50000],
}
SEEDS = [0, 1] if QUICK else [0, 1, 2]
SEQS = [b for b in BENCHMARKS if b[0] in ("S1-20", "S1-20b")]
OUT = Path("results/q_sweep_quick.csv" if QUICK else "results/q_sweep.csv")

configs = {"baseline": BASE}
for name, values in VARY.items():
    for v in values:
        configs[f"{name}={v}"] = {**BASE, name: v}
solvers = {label: partial(tabular_q, **cfg) for label, cfg in configs.items()}

if OUT.exists():
    OUT.unlink()  # fresh file each sweep
run_experiments(solvers, SEQS, OUT, seeds=SEEDS)

# ---- summary: one line per config, averaged over sequences and seeds ----
rows = defaultdict(list)
with OUT.open() as f:
    for r in csv.DictReader(f):
        rows[r["method"]].append(r)

print(f"\n{'config':24} {'optimal':>8} {'mean gap':>9} {'greedy optimal':>15} {'mean s':>7}")
for label in configs:
    rs = [r for r in rows[label] if r["status"] == "ok"]
    if not rs:
        print(f"{label:24} all runs failed")
        continue
    hits = sum(r["gap"] == "0" for r in rs)
    gap = sum(int(r["gap"]) for r in rs) / len(rs)
    notes = [dict(kv.split("=") for kv in r["notes"].split(";")) for r in rs]
    greedy_hits = sum(n["greedy_energy"] == r["best_known"] for n, r in zip(notes, rs))
    secs = sum(float(r["runtime_s"]) for r in rs) / len(rs)
    print(f"{label:24} {hits:>3}/{len(rs):<4} {gap:>9.2f} {greedy_hits:>8}/{len(rs):<6} {secs:>7.1f}")
print(f"\nPer-run details in {OUT}")