"""Day 1 end-to-end check: hand folds -> plots, random baseline -> CSV + comparison plot."""
import matplotlib
matplotlib.use("Agg")  # save figures without opening windows; remove to view interactively
from pathlib import Path

from hp.env import moves_to_coords
from hp.runner import random_baseline, run_experiments
from hp.visualize import plot_fold, plot_folds

Path("figures").mkdir(exist_ok=True)

# 1. Hand-built folds: check the plot shows exactly the contacts you expect.
plot_fold("HHHHHH", moves_to_coords("HHHHHH", "FLLF"), save_path="figures/day1_u_shape.png")
plot_fold("HPHPPHHPHH", moves_to_coords("HPHPPHHPHH", "LFLLRFLL"),  # optimal, E = -4
          save_path="figures/day1_hand_fold.png")

# 2. Run the pipeline with a placeholder solver. Real methods plug in the same way tomorrow.
sequences = [
    ("hand4", "HHHH", -1),
    ("hand10", "HPHPPHHPHH", -4),
    ("hand12", "HPHPPHHPHPPH", -5),
]
results = run_experiments({"random": random_baseline}, sequences,
                          out_csv="results/day1.csv", seeds=[0, 1, 2])

# 3. Comparison figure (on Day 4 the keys become DFS / UCS / A* / greedy / Q-learning).
seq = "HPHPPHHPHPPH"
plot_folds(seq, {f"random seed {s}": results[("random", "hand12", s)].coords for s in (0, 1, 2)},
           save_path="figures/day1_comparison.png")
print("Wrote results/day1.csv and figures/*.png")
