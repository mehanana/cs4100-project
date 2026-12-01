"""
1. Train tabular Q-learning on one sequence
2. save the learning curve and the best fold.

Usage (from hp-folding): python experiments/q_learning_curve.py [SEQUENCE] [EPISODES] [SEED]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hp.env import energy, is_goal
from hp.rl import greedy_rollout, train_q
from hp.visualize import plot_fold

seq = sys.argv[1] if len(sys.argv) > 1 else "HPHPPHHPHH"
episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
Path("figures").mkdir(exist_ok=True)

Q, hist = train_q(seq, seed=seed, episodes=episodes)
returns = np.array(hist["returns"])
window = max(1, episodes // 50)
smooth = np.convolve(returns, np.ones(window) / window, mode="valid")
best = [-b if b is not None else np.nan for b in hist["best_energy"]]  # as contacts

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(returns, alpha=0.25, lw=0.8, label="return per episode")
ax.plot(range(window - 1, episodes), smooth, lw=2, label=f"moving average ({window} episodes)")
ax.plot(best, lw=2, ls="--", label="best contacts found so far")
ax.set_xlabel("episode")
ax.set_ylabel("return (contacts, minus penalty if trapped)")
ax.set_title(f"Tabular Q-learning on {seq} (seed {seed})")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(f"figures/q_curve_{seq}_s{seed}.png", dpi=150)

e_best = energy(seq, hist["best_coords"])
plot_fold(seq, hist["best_coords"], title=f"Q-learning best fold  E = {e_best}",
          save_path=f"figures/q_fold_{seq}_s{seed}.png")
g = greedy_rollout(seq, Q)
print(f"best energy seen: {e_best}")
print(f"greedy policy:    {energy(seq, g.coords) if is_goal(g) else 'trapped'}")
print(f"Q-table entries:  {len(Q)}")
print(f"saved figures/q_curve_{seq}_s{seed}.png and figures/q_fold_{seq}_s{seed}.png")