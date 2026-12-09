"""Zero-shot generalization: train linear approximate Q-learning on ONE sequence, then fold every
benchmark with the greedy policy and no further training. Tabular Q-learning cannot do this:
its table entries belong to one sequence. Compared against random folds as a baseline.

Usage (from hp-folding): python experiments/generalization.py [TRAIN_SEQ_ID] [SEED]
Writes results/generalization.csv.
"""
import csv, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pathlib import Path

from data.benchmarks import BENCHMARKS
from hp.env import energy, is_goal
from hp.rl import FEATURE_NAMES, greedy_rollout_approx, train_approx_q
from hp.runner import random_baseline

train_id = sys.argv[1] if len(sys.argv) > 1 else "S1-1b"
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
train_seq = dict((sid, s) for sid, s, _ in BENCHMARKS)[train_id]

t = time.perf_counter()
w, _ = train_approx_q(train_seq, seed=seed, episodes=20000, alpha=0.01)
print(f"trained on {train_id} in {time.perf_counter() - t:.1f}s")
print("weights:", ", ".join(f"{n}={wi:.3f}" for n, wi in zip(FEATURE_NAMES, w)))

Path("results").mkdir(exist_ok=True)
out = Path(f"results/generalization_{train_id}_s{seed}.csv")
with out.open("w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["seq_id", "length", "best_known", "zero_shot_greedy", "random_mean", "random_best_of_50"])
    print(f"\n{'sequence':8} {'n':>3} {'best known':>11} {'zero-shot':>10} {'random mean':>12} {'random best/50':>15}")
    for sid, seq, best in BENCHMARKS:
        g = greedy_rollout_approx(seq, w)
        ge = energy(seq, g.coords) if is_goal(g) else "trapped"
        rnd = [random_baseline(seq, s).energy for s in range(50)]
        row = [sid, len(seq), best, ge, round(sum(rnd) / 50, 2), min(rnd)]
        wr.writerow(row)
        tag = "  (trained on)" if sid == train_id else ""
        print(f"{sid:8} {len(seq):>3} {best:>11} {str(ge):>10} {row[4]:>12} {row[5]:>15}{tag}")
print(f"\nWrote {out}")