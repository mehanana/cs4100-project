"""Scaling experiment for the Q-learning methods: random sequences of increasing length
(+ benchmarks), with a per-run time cap.

Usage (from hp-folding):
    python experiments/scaling.py --quick          # ~2 min smoke test, results/scaling_quick.csv
    python experiments/scaling.py                  # full run, results/scaling.csv (can take hours)
    python experiments/scaling.py --benchmarks     # also run every benchmark sequence
    python experiments/scaling.py --methods "Q full,Q linear"   # only some methods
Re-running continues where it stopped: (method, sequence, seed) rows already in the CSV are skipped,
so an interrupted overnight run can simply be started again.
"""
import argparse, csv, multiprocessing as mp, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datetime import datetime
from functools import partial
from pathlib import Path

from data.benchmarks import BENCHMARKS
from hp.env import energy, validate_fold
from hp.rl import approx_q, tabular_q, tabular_q_window
from hp.runner import FIELDS, random_baseline

EPISODES = 20000

# Every method is stochastic, so each runs once per seed.
METHODS = {
    "Q full":        partial(tabular_q, episodes=EPISODES, alpha=0.9),
    "Q window r2+k": partial(tabular_q_window, episodes=EPISODES, radius=2, include_index=True, alpha=0.1),
    "Q linear":      partial(approx_q, episodes=EPISODES, alpha=0.01),
    "random":        random_baseline,  # one random self-avoiding fold: the floor every method must beat
}


def random_sequences(lengths, per_length, h_fraction=0.5, seed=4100):
    """Fixed random HP sequences (the same every run, so results are reproducible)."""
    rng = random.Random(seed)
    out = []
    for n in lengths:
        for i in range(per_length):
            n_h = round(h_fraction * n)
            letters = list("H" * n_h + "P" * (n - n_h))
            rng.shuffle(letters)
            out.append((f"rand{n}-{i}", "".join(letters), None))
    return out


QUICK_EPISODES = 2000
Q_METHODS = ("Q full", "Q window r2+k", "Q linear")


def _worker(method, seq, seed, quick, queue):
    try:
        solver = METHODS[method]
        if quick and method in Q_METHODS:
            solver = partial(solver, episodes=QUICK_EPISODES)
        queue.put(("ok", solver(seq, seed)))
    except Exception as e:  # report the failure to the parent instead of dying silently
        queue.put(("error", f"{type(e).__name__}: {e}"))


def run_capped(method, seq, seed, timeout, quick=False):
    """Run one solver in a child process; kill it if it exceeds timeout seconds."""
    queue = mp.Queue()
    proc = mp.Process(target=_worker, args=(method, seq, seed, quick, queue))
    start = time.perf_counter()
    proc.start()
    try:
        status, payload = queue.get(timeout=timeout)
    except Exception:
        status, payload = "timeout", f"exceeded {timeout}s"
    elapsed = time.perf_counter() - start
    if proc.is_alive():
        proc.terminate()
    proc.join()
    return status, payload, elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--benchmarks", action="store_true")
    ap.add_argument("--methods", default="", help="comma-separated subset of method names")
    ap.add_argument("--timeout", type=float, default=None, help="seconds per run (default 120)")
    args = ap.parse_args()

    if args.quick:
        lengths, per_length, seeds, timeout = [10, 15], 1, [0], 30
        out = Path("results/scaling_quick.csv")
    else:
        lengths, per_length, seeds, timeout = [10, 15, 20, 25, 30, 36], 3, [0, 1], 120
        out = Path("results/scaling.csv")
    timeout = args.timeout or timeout

    chosen = [m.strip() for m in args.methods.split(",") if m.strip()] or list(METHODS)
    unknown = [m for m in chosen if m not in METHODS]
    if unknown:
        sys.exit(f"Unknown methods {unknown}. Available: {list(METHODS)}")

    seqs = random_sequences(lengths, per_length)
    if args.benchmarks:
        seqs += BENCHMARKS

    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with out.open() as f:
            done = {(r["method"], r["seq_id"], r["seed"]) for r in csv.DictReader(f)}
    new_file = not out.exists()

    with out.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for seq_id, seq, best in seqs:
            for method in chosen:
                for seed in seeds:
                    if (method, seq_id, str(seed)) in done:
                        continue
                    row = {"timestamp": datetime.now().isoformat(timespec="seconds"),
                           "method": method, "seq_id": seq_id, "sequence": seq, "length": len(seq),
                           "h_fraction": round(seq.count("H") / len(seq), 3), "seed": seed,
                           "best_known": best}
                    status, payload, elapsed = run_capped(method, seq, seed, timeout, args.quick)
                    row["runtime_s"] = round(elapsed, 3)
                    if status == "ok":
                        try:
                            validate_fold(seq, payload.coords)
                            e = energy(seq, payload.coords)
                            row.update(energy=e, nodes_expanded=payload.nodes_expanded,
                                       episodes=payload.episodes, status="ok",
                                       gap=None if best is None else e - best,
                                       notes=";".join(f"{k}={v}" for k, v in payload.extra.items()))
                        except Exception as ex:
                            row.update(status="error", notes=f"invalid fold: {ex}")
                    else:
                        row.update(status=status, notes=payload)
                    writer.writerow(row)
                    f.flush()
                    print(f"{method:>14} | {seq_id:<9} seed={seed} | E={row.get('energy')} "
                          f"| {row['runtime_s']}s | {row['status']}", flush=True)
    print(f"\nResults in {out}. Make figures with: python experiments/plot_scaling.py {out}")


if __name__ == "__main__":  # required on Windows for multiprocessing
    mp.set_start_method("spawn", force=True)  # same behaviour on every OS
    main()