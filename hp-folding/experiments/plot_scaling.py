"""Figures for the Q-learning scaling experiment. Reads the CSV written by experiments/scaling.py.

Usage (from hp-folding): python experiments/plot_scaling.py [results/scaling.csv]
Writes to figures/:
    scaling_memory.png    Q-learning: table entries (or weights) vs sequence length, log scale
    scaling_gap.png       energy gap vs length, every method
    scaling_runtime.png   runtime vs length, every method, log scale
    linear_weights.png    learned linear-Q weights, mean and spread over all runs
and prints a summary table (also saved as results/scaling_summary.csv).

Gap: for benchmarks, energy minus the best-known energy. Random sequences have no published optimum,
so their gap is measured against the best energy any method in the CSV found on that sequence
(a relative measure: 0 means "as good as the best Q-learning run", not "proven optimal"). Means only use runs that finished; the summary table
reports how many runs timed out or failed at each length.
"""
import csv, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = Path(sys.argv[1] if len(sys.argv) > 1 else "results/scaling.csv")
rows = list(csv.DictReader(src.open()))
Path("figures").mkdir(exist_ok=True)

# Fixed method order -> fixed color and marker (validated categorical palette; markers make
# identity readable without color, since several hues are below 3:1 contrast on white).
ORDER = ["Q full", "Q window r2+k", "Q linear", "random"]
PALETTE = ["#257de0", "#f47230", "#00b894", "#9c9c9c"]
MARKERS = ["o", "s", "^", "x"]
methods = sorted({r["method"] for r in rows}, key=lambda m: (ORDER.index(m) if m in ORDER else 99, m))
STYLE = {}
for m in methods:
    i = ORDER.index(m) if m in ORDER else len(ORDER) - 1
    STYLE[m] = dict(color=PALETTE[i % len(PALETTE)], marker=MARKERS[i % len(MARKERS)])
TEXT, GRID = "#333333", "#e6e6e6"
plt.rcParams.update({"axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "xtick.color": TEXT,
                     "ytick.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def notes(r):
    return dict(kv.split("=", 1) for kv in r["notes"].split(";") if "=" in kv) if r["notes"] else {}


ok = [r for r in rows if r["status"] == "ok"]
best_found = defaultdict(lambda: math.inf)
for r in ok:
    best_found[r["seq_id"]] = min(best_found[r["seq_id"]], int(r["energy"]))


def gap(r):
    ref = int(r["best_known"]) if r["best_known"] else best_found[r["seq_id"]]
    return int(r["energy"]) - ref


def by_length(method, value, only_random=True):
    """Mean of value(row) per length over finished runs of method."""
    acc = defaultdict(list)
    for r in ok:
        if r["method"] == method and (not only_random or r["seq_id"].startswith("rand")):
            v = value(r)
            if v is not None:
                acc[int(r["length"])].append(v)
    xs = sorted(acc)
    return xs, [sum(acc[x]) / len(acc[x]) for x in xs]


def line_chart(fname, title, ylabel, series, log=False, note=None):
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.set_axisbelow(True)
    for m, (xs, ys) in series.items():
        if xs:
            ax.plot(xs, ys, lw=2, ms=7, label=m, **STYLE[m])
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("sequence length (amino acids)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.legend(frameon=False, fontsize=9, loc="best")
    if note:
        fig.text(0.01, 0.01, note, fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.04 if note else 0, 1, 1))
    fig.savefig(f"figures/{fname}", dpi=160)
    plt.close(fig)
    print(f"wrote figures/{fname}")


q_methods = [m for m in methods if m.startswith("Q ")]

line_chart("scaling_memory.png", "Q-learning memory grows with length only for table-based states",
           "learned values stored (log scale)",
           {m: by_length(m, lambda r: int(notes(r).get("q_entries", 0)) or None) for m in q_methods},
           log=True, note="Tables: number of (state, action) entries. Linear: number of weights. "
                          "Mean over random sequences and seeds.")
line_chart("scaling_gap.png", "Energy gap to the best fold found by any method",
           "mean energy gap (0 = best found)", {m: by_length(m, gap) for m in methods},
           note="Random sequences; Q-learning reports the best fold seen in training. Finished runs only.")
line_chart("scaling_runtime.png", "Runtime vs length", "seconds per run (log scale)",
           {m: by_length(m, lambda r: float(r["runtime_s"])) for m in methods}, log=True,
           note="Finished runs only; runs that hit the time cap are counted in the summary table.")

# ---- learned weights ----
wruns = [notes(r)["weights"] for r in ok if r["method"] == "Q linear" and "weights" in notes(r)]
if wruns:
    names = [kv.split(":")[0] for kv in wruns[0].split("|")]
    vals = [[float(kv.split(":")[1]) for kv in w.split("|")] for w in wruns]
    means = [sum(v[i] for v in vals) / len(vals) for i in range(len(names))]
    sds = [math.sqrt(sum((v[i] - means[i]) ** 2 for v in vals) / max(1, len(vals) - 1))
           for i in range(len(names))]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.set_axisbelow(True)
    labels = [f"{n}\n{m:+.2f} ± {s:.2f}" for n, m, s in zip(names, means, sds)]
    ax.bar(labels, means, width=0.6, color="#257de0", yerr=sds, capsize=4,
           error_kw=dict(ecolor="#555555", lw=1))
    ax.axhline(0, color="#888888", lw=1)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("weight")
    ax.set_title(f"Learned linear Q weights (mean ± SD over {len(vals)} runs)", loc="left",
                 fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig("figures/linear_weights.png", dpi=160)
    plt.close(fig)
    print("wrote figures/linear_weights.png")

# ---- summary table ----
summary = []
for m in methods:
    for n in sorted({int(r["length"]) for r in rows if r["method"] == m}):
        rs = [r for r in rows if r["method"] == m and int(r["length"]) == n and r["seq_id"].startswith("rand")]
        if not rs:
            continue
        fin = [r for r in rs if r["status"] == "ok"]
        gaps = [gap(r) for r in fin]
        summary.append([m, n, len(rs), len(fin),
                        sum(r["status"] == "timeout" for r in rs), sum(r["status"] == "error" for r in rs),
                        round(sum(gaps) / len(gaps), 2) if gaps else "",
                        round(sum(float(r["runtime_s"]) for r in fin) / len(fin), 2) if fin else ""])
hdr = ["method", "length", "runs", "finished", "timeouts", "errors", "mean_gap", "mean_runtime_s"]
with open("results/scaling_summary.csv", "w", newline="") as f:
    csv.writer(f).writerows([hdr] + summary)
print(f"\n{'method':14} {'n':>3} {'runs':>5} {'done':>5} {'t/o':>4} {'err':>4} {'gap':>6} {'secs':>8}")
for s in summary:
    print(f"{s[0]:14} {s[1]:>3} {s[2]:>5} {s[3]:>5} {s[4]:>4} {s[5]:>4} {str(s[6]):>6} {str(s[7]):>8}")
print("\nwrote results/scaling_summary.csv")