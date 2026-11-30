"""Experiment runner: every method plugs in as a solver and gets logged to one CSV.

SOLVER CONTRACT (frozen 11/30):
    solver(seq: str, seed: int | None) -> Result
Deterministic methods ignore seed. Fill nodes_expanded (search) or episodes (RL).
"""
from __future__ import annotations

import csv
import random
import time
import tracemalloc
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from .env import apply_move, energy, initial_state, is_goal, valid_moves, validate_fold


@dataclass
class Result:
    coords: tuple
    energy: int
    nodes_expanded: Optional[int] = None
    episodes: Optional[int] = None
    extra: dict = field(default_factory=dict)  # anything method-specific (e.g. weight for weighted A*)


Solver = Callable[[str, Optional[int]], Result]

FIELDS = ["timestamp", "method", "seq_id", "sequence", "length", "h_fraction", "seed",
          "energy", "best_known", "gap", "nodes_expanded", "episodes", "runtime_s",
          "peak_mem_mb", "status", "notes"]


def run_experiments(solvers: dict[str, Solver], sequences, out_csv, seeds=(None,),
                    track_memory=False, verbose=True):
    """sequences: iterable of (seq_id, sequence, best_known_energy_or_None).
    Appends one row per (method, sequence, seed). Returns {(method, seq_id, seed): Result}."""
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out_csv.exists()
    results = {}
    with out_csv.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for seq_id, seq, best in sequences:
            for method, solver in solvers.items():
                for seed in seeds:
                    row = {"timestamp": datetime.now().isoformat(timespec="seconds"),
                           "method": method, "seq_id": seq_id, "sequence": seq,
                           "length": len(seq), "h_fraction": round(seq.count("H") / len(seq), 3),
                           "seed": seed, "best_known": best}
                    if track_memory:
                        tracemalloc.start()
                    start = time.perf_counter()
                    try:
                        res = solver(seq, seed)
                        row["runtime_s"] = round(time.perf_counter() - start, 6)
                        validate_fold(seq, res.coords)
                        true_e = energy(seq, res.coords)
                        if true_e != res.energy:
                            raise ValueError(f"solver reported E={res.energy}, actual E={true_e}")
                        row.update(energy=true_e, nodes_expanded=res.nodes_expanded,
                                   episodes=res.episodes, status="ok",
                                   gap=None if best is None else true_e - best,
                                   notes=";".join(f"{k}={v}" for k, v in res.extra.items()))
                        results[(method, seq_id, seed)] = res
                    except Exception as e:  # log the failure, keep the batch running
                        row.setdefault("runtime_s", round(time.perf_counter() - start, 6))
                        row.update(status="error", notes=f"{type(e).__name__}: {e}")
                    finally:
                        if track_memory:
                            row["peak_mem_mb"] = round(tracemalloc.get_traced_memory()[1] / 1e6, 3)
                            tracemalloc.stop()
                    writer.writerow(row)
                    f.flush()
                    if verbose:
                        print(f"{method:>14} | {seq_id:<10} seed={seed} | E={row.get('energy')} "
                              f"| {row['runtime_s']}s | {row['status']}")
    return results


def random_baseline(seq: str, seed: Optional[int] = None, max_tries: int = 10_000) -> Result:
    """Random self-avoiding fold (restarts when trapped). A sanity check for the pipeline
    and a 'how bad is random?' baseline for the report."""
    rng = random.Random(seed)
    for attempt in range(1, max_tries + 1):
        s = initial_state(seq)
        while not is_goal(s):
            moves = valid_moves(s)
            if not moves:
                break
            s = apply_move(s, rng.choice(moves))
        if is_goal(s):
            return Result(s.coords, energy(seq, s.coords), episodes=attempt)
    raise RuntimeError("random_baseline got trapped every time")