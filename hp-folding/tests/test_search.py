"""
Tests for the search methods.
Run with `python -m pytest` or `python tests/test_search.py`.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import random
from hp.env import apply_move, energy, initial_state, is_goal, step_cost, valid_moves, validate_fold
from hp.heuristics import h_parity
from hp.search import astar, astar_zero, dfs, dfs_exhaustive, greedy, ucs
from test_env import FOLD_COUNTS, KNOWN_OPTIMA

# Random sequences of length 6 to 12, for checking A* against DFS beyond the hand-solved ones
_rng = random.Random(0)
RANDOM_SEQS = ["".join(_rng.choice("HP") for _ in range(n)) for n in range(6, 13) for _ in range(5)]

def test_dfs_exhaustive_matches_known_optima():
    # Exhaustive DFS should find the best energy for every sequence we already know the answer to
    for seq, best in KNOWN_OPTIMA.items():
        res = dfs_exhaustive(seq)
        validate_fold(seq, res.coords)
        assert energy(seq, res.coords) == res.energy == best, seq

def test_dfs_exhaustive_visits_every_fold():
    # Exhaustive DFS should check every possible fold exactly once
    for n, expected in FOLD_COUNTS.items():
        assert dfs_exhaustive("P" * n).extra["complete_folds"] == expected, n

def test_dfs_exhaustive_short_sequences():
    # Very short chains can't make any contacts
    for seq, best in [("H", 0), ("HH", 0), ("HHH", 0)]:
        assert dfs_exhaustive(seq).energy == best, seq

def test_dfs_returns_valid_folds():
    # Regular DFS is not always optimal, but its folds must be legal and never beat the optimum
    for seq, best in KNOWN_OPTIMA.items():
        res = dfs(seq)
        validate_fold(seq, res.coords)
        assert energy(seq, res.coords) == res.energy >= best, seq

def test_dfs_expands_fewer_nodes_than_exhaustive():
    # Regular DFS stops at the first complete fold, so it should never do more work than exhaustive DFS
    for seq in list(KNOWN_OPTIMA) + RANDOM_SEQS:
        assert dfs(seq).nodes_expanded <= dfs_exhaustive(seq).nodes_expanded, seq

def test_ucs_matches_known_optima():
    # UCS should find the same best energy as DFS
    for seq, best in KNOWN_OPTIMA.items():
        res = ucs(seq)
        validate_fold(seq, res.coords)
        assert energy(seq, res.coords) == res.energy == best, seq

def test_ucs_cost_matches_energy():
    # Total cost should equal 3 * (number of H after the first two amino acids) minus contacts
    for seq in KNOWN_OPTIMA:
        res = ucs(seq)
        assert res.extra["path_cost"] == 3 * seq[2:].count("H") + res.energy, seq

def test_ucs_short_sequences():
    # Very short chains can't make any contacts
    for seq, best in [("H", 0), ("HH", 0), ("HHH", 0)]:
        assert ucs(seq).energy == best, seq

def test_astar_matches_known_optima():
    # A* should find the same best energy as DFS
    for seq, best in KNOWN_OPTIMA.items():
        res = astar(seq)
        validate_fold(seq, res.coords)
        assert energy(seq, res.coords) == res.energy == best, seq

def test_astar_matches_dfs_on_random_sequences():
    # A* and DFS should agree on sequences we did not solve by hand
    for seq in RANDOM_SEQS:
        assert astar(seq).energy == dfs_exhaustive(seq).energy, seq

def test_astar_zero_matches_ucs():
    # A* with a heuristic of 0 is UCS, so the energies should match
    for seq in KNOWN_OPTIMA:
        assert astar_zero(seq).energy == ucs(seq).energy, seq

def test_astar_expands_fewer_nodes_than_ucs():
    # The heuristic should save work on longer sequences
    seq = "HPHPPHHPHPPH"
    assert astar(seq).nodes_expanded < ucs(seq).nodes_expanded

def _check_heuristic(state):
    # Tries every way to finish the fold and returns the lowest real cost.
    # Along the way, checks that h is never more than that cost. None means every path gets trapped.
    if is_goal(state):
        best = 0
    else:
        costs = []
        for a in valid_moves(state):
            rest = _check_heuristic(apply_move(state, a))
            if rest is not None:
                costs.append(step_cost(state, a) + rest)
        best = min(costs) if costs else None
    if best is not None:
        assert h_parity(state) <= best, (state.seq, state.coords)
    return best

def test_parity_heuristic_never_overestimates():
    # For A* to be optimal, h must never be more than the real remaining cost
    for seq in list(KNOWN_OPTIMA) + RANDOM_SEQS:
        _check_heuristic(initial_state(seq))

def test_greedy_returns_valid_folds():
    # Greedy is not always optimal, but its folds must be legal and never beat the optimum
    for seq, best in KNOWN_OPTIMA.items():
        res = greedy(seq)
        validate_fold(seq, res.coords)
        assert energy(seq, res.coords) == res.energy >= best, seq

if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"All {len(tests)} tests passed.")