"""Compare state representations for tabular Q-learning: the same algorithm, only the
Q-table key changes (full partial fold vs local windows around the chain end), plus linear approximate
Q-learning with hand-designed features.

Usage (from hp-folding):
    python experiments/state_space_compare.py           # ~5 min
    python experiments/state_space_compare.py --quick   # ~30 s smoke test
Writes results/state_space.csv and prints a summary table.
"""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collections import defaultdict
from functools import partial
from pathlib import Path

from data.benchmarks import BENCHMARKS, SHORT
from hp.rl import approx_q, tabular_q, tabular_q_window
from hp.runner import run_experiments

QUICK = "--quick" in sys.argv
SEEDS = [0] if QUICK else [0, 1, 2]
OUT = Path("results/state_space_quick.csv" if QUICK else "results/state_space.csv")

# Full-fold uses the alpha chosen by the sweep (0.9). Window states are aliased: one key covers
# many real states with different futures, so the environment LOOKS stochastic from the agent's
# point of view, and a small alpha (averaging) works better than overwriting with alpha = 0.9.
CONFIGS = {
    "full":         partial(tabular_q, alpha=0.9),
    "window r1":    partial(tabular_q_window, radius=1, alpha=0.1),
    "window r1+k":  partial(tabular_q_window, radius=1, include_index=True, alpha=0.1),
    "window r2":    partial(tabular_q_window, radius=2, alpha=0.1),
    "window r2+k":  partial(tabular_q_window, radius=2, include_index=True, alpha=0.1),
    "linear":       partial(approx_q, alpha=0.01),  # table size column = number of weights
}
EPISODES = {10: 3000, 12: 3000, 20: 20000}
if QUICK:
    EPISODES = {k: v // 10 for k, v in EPISODES.items()}

seqs = SHORT + [b for b in BENCHMARKS if b[0] in ("S1-1", "S1-1b")]
if OUT.exists():
    OUT.unlink()
for sid, seq, best in seqs:  # episodes depend on length, so run one sequence at a time
    ep = EPISODES[len(seq)]
    solvers = {name: partial(f, episodes=ep) for name, f in CONFIGS.items()}
    run_experiments(solvers, [(sid, seq, best)], OUT, seeds=SEEDS)

# ---- summary: one block per sequence, one line per representation ----
rows = defaultdict(list)
with OUT.open() as f:
    for r in csv.DictReader(f):
        rows[(r["seq_id"], r["method"])].append(r)

def notes(r):
    return dict(kv.split("=", 1) for kv in r["notes"].split(";")) if r["notes"] else {}

print(f"\n{'sequence':8} {'representation':14} {'best opt':>9} {'greedy opt':>11} "
      f"{'mean greedy gap':>16} {'table size':>11} {'mean s':>7}")
for sid, seq, best in seqs:
    for name in CONFIGS:
        rs = [r for r in rows[(sid, name)] if r["status"] == "ok"]
        if not rs:
            print(f"{sid:8} {name:14} all runs failed")
            continue
        n = [notes(r) for r in rs]
        hits = sum(r["gap"] == "0" for r in rs)
        g = [int(x["greedy_energy"]) if x["greedy_energy"] != "trapped" else None for x in n]
        ghits = sum(e == best for e in g)
        gaps = [e - best for e in g if e is not None]
        gap = f"{sum(gaps) / len(gaps):.2f}" if gaps else "trapped"
        size = sum(int(x["q_entries"]) for x in n) // len(n)
        secs = sum(float(r["runtime_s"]) for r in rs) / len(rs)
        print(f"{sid:8} {name:14} {hits:>4}/{len(rs):<4} {ghits:>5}/{len(rs):<5} "
              f"{gap:>16} {size:>11,} {secs:>7.1f}")
    print()
print(f"Per-run details in {OUT}")