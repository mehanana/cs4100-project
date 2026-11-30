# HP Protein Folding (CS4100)

## Setup
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python -m pytest            # or: python tests/test_env.py
    python demo_day1.py         # writes results/day1.csv and figures/

## Layout
    hp/env.py        shared environment (FROZEN interface; see docstring)
    hp/visualize.py  plot_fold, plot_folds
    hp/runner.py     Result, run_experiments, random_baseline
    tests/           hand-checked tests + KNOWN_OPTIMA for verifying new methods

## Adding a method
Write `def my_solver(seq: str, seed: int | None) -> Result`, put it in
`hp/search.py` (Jahnavi) or `hp/rl.py` (Mehana), and pass it to `run_experiments`.
The runner validates every fold and rechecks the reported energy.

## Conventions
- Residue 0 at (0,0), residue 1 at (1,0). Actions L/F/R are relative to the chain direction.
- Energy = -(H-H contacts). Lower is better.
- Step cost (UCS/A*) = 3 - new contacts for H, 0 for P. Never negative.
- `is_dead_end(state)` = incomplete with no legal move (RL penalty case).
