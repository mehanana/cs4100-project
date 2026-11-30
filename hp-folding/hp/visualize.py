"""Fold plotting: H = dark filled, P = white, chain = grey line, contacts = dotted red."""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .env import contacts, energy

H_COLOR, P_COLOR, CHAIN_COLOR, CONTACT_COLOR = "#222222", "#ffffff", "#9a9a9a", "#d62728"


def plot_fold(seq, coords, title=None, ax=None, save_path=None, show_indices=True):
    """Draw one fold. Returns the matplotlib Axes."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    xs, ys = [c[0] for c in coords], [c[1] for c in coords]

    for i, j in contacts(seq, coords):
        ax.plot([xs[i], xs[j]], [ys[i], ys[j]], ":", color=CONTACT_COLOR, lw=2, zorder=1)
    ax.plot(xs, ys, "-", color=CHAIN_COLOR, lw=3, zorder=2)
    for i, (x, y) in enumerate(coords):
        is_h = seq[i] == "H"
        ax.scatter(x, y, s=420, zorder=3, color=H_COLOR if is_h else P_COLOR,
                   edgecolors="black", linewidths=2.5 if i == 0 else 1.2)
        if show_indices:
            ax.text(x, y, str(i), ha="center", va="center", fontsize=8, zorder=4,
                    color="white" if is_h else "black")

    ax.set_aspect("equal")
    ax.set_xticks(range(min(xs) - 1, max(xs) + 2))
    ax.set_yticks(range(min(ys) - 1, max(ys) + 2))
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelbottom=False, labelleft=False, length=0)
    ax.set_title(title if title is not None else f"{seq}\nE = {energy(seq, coords)}", fontsize=9)
    legend = [
        Line2D([], [], marker="o", ls="", color=H_COLOR, markersize=9, label="H"),
        Line2D([], [], marker="o", ls="", markerfacecolor=P_COLOR, markeredgecolor="black",
               markersize=9, label="P"),
        Line2D([], [], ls=":", color=CONTACT_COLOR, lw=2, label="H-H contact"),
    ]
    ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False)
    if save_path:
        ax.figure.savefig(save_path, dpi=150, bbox_inches="tight")
    return ax


def plot_folds(seq, folds: dict, save_path=None, cols=3):
    """Side-by-side comparison of the same sequence folded by several methods.
    folds = {"A*": coords, "Q-learning": coords, ...}"""
    rows = math.ceil(len(folds) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows), squeeze=False)
    for ax, (name, coords) in zip(axes.flat, folds.items()):
        plot_fold(seq, coords, title=f"{name}  (E = {energy(seq, coords)})", ax=ax)
    for ax in list(axes.flat)[len(folds):]:
        ax.axis("off")
    fig.suptitle(seq, fontsize=10)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig