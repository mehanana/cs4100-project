"""Tests for tabular Q-learning. These fail with NotImplementedError until the TODOs in
hp/rl.py are filled in. Run with `python -m pytest tests/test_rl.py`."""
import os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collections import defaultdict

from hp.env import apply_move, initial_state, is_goal, validate_fold
from hp.rl import choose_action, greedy_rollout, td_target, tabular_q, train_q
from tests.test_env import KNOWN_OPTIMA


def test_choose_action_greedy_and_valid():
    s = apply_move(initial_state("HHHHH"), "L")  # valid moves: L, F, R
    Q = defaultdict(float, {(s.coords, "F"): 5.0})
    rng = random.Random(0)
    assert all(choose_action(Q, s, 0.0, rng) == "F" for _ in range(20))  # epsilon 0 -> greedy
    picks = {choose_action(Q, s, 1.0, rng) for _ in range(200)}
    assert picks == {"L", "F", "R"}  # epsilon 1 -> uniform over valid moves only


def test_td_target_cases():
    Q = defaultdict(float)
    done = apply_move(initial_state("HHH"), "L")
    assert td_target(Q, 1, done, 1.0, -10) == 1  # goal: just the reward
    trapped = initial_state("P" * 20)
    for a in "LFLFLL":
        trapped = apply_move(trapped, a)
    assert td_target(Q, 0, trapped, 1.0, -10) == -10  # dead end: reward + penalty
    mid = apply_move(initial_state("HHHH"), "L")
    Q[(mid.coords, "L")] = 2.0
    assert td_target(Q, 0, mid, 0.5, -10) == 1.0  # otherwise: r + gamma * max Q


def test_history_lengths():
    _, hist = train_q("HPPH", seed=0, episodes=50)
    assert len(hist["returns"]) == len(hist["energies"]) == len(hist["best_energy"]) == 50


def test_finds_known_optima():
    for seq, opt in KNOWN_OPTIMA.items():
        if len(seq) > 10:
            continue
        res = tabular_q(seq, seed=0, episodes=3000)
        validate_fold(seq, res.coords)
        assert res.energy == opt, (seq, res.energy, opt)


def test_greedy_policy_learns_optimum():
    Q, _ = train_q("HPHPPHHPHH", seed=0, episodes=3000)
    g = greedy_rollout("HPHPPHHPHH", Q)
    assert is_goal(g)


def test_reproducible_with_seed():
    a = tabular_q("HPHPPHHPHH", seed=1, episodes=500)
    b = tabular_q("HPHPPHHPHH", seed=1, episodes=500)
    assert a.coords == b.coords