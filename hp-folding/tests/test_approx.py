"""Tests for linear approximate Q-learning. These fail with NotImplementedError until
features() in hp/rl.py is filled in. Run with `python -m pytest tests/test_approx.py -v`."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hp.env import apply_move, initial_state, is_goal, validate_fold
from hp.rl import FEATURE_NAMES, approx_q, features, greedy_rollout_approx, train_approx_q


def close(a, b):
    return all(abs(x - y) < 1e-9 for x, y in zip(a, b))


def test_feature_values_worked_example():
    # (0,0) (1,0) (1,1), heading north, next residue (index 3) is H.
    s = apply_move(initial_state("HHHHH"), "L")
    # L -> (0,1): touches residue 0 (1 contact), 2 free neighbours.
    assert close(features(s, "L"), [1, 1/3, 2/3, 0, 2/3, 0])
    # F -> (1,2) and R -> (2,1): no contacts, 3 free neighbours.
    assert close(features(s, "F"), [1, 0, 1, 0, 1, 0])
    assert close(features(s, "R"), [1, 0, 1, 0, 1, 0])


def test_p_residue_features():
    # Same shape, but the residue being placed (index 3) is P.
    s = apply_move(initial_state("HHHPH"), "L")
    # L -> (0,1): next to H residue 0, so a P is wasting a spot; no contacts, no H_room.
    assert close(features(s, "L"), [1, 0, 2/3, 0, 0, 1/3])


def test_trap_feature():
    # Spiral: from here, moving L puts residue 7 at (0,1), walled in on all four sides.
    s = initial_state("P" * 20)
    for a in "LFLFL":
        s = apply_move(s, a)
    assert features(s, "L")[FEATURE_NAMES.index("trap")] == 1
    # Filling the last cell of a finished chain is not a trap.
    s8 = initial_state("P" * 8)
    for a in "LFLFL":
        s8 = apply_move(s8, a)
    assert features(s8, "L")[FEATURE_NAMES.index("trap")] == 0


def test_features_in_unit_range():
    s = apply_move(apply_move(initial_state("HPHPPHHPHH"), "L"), "F")
    for a in "LFR":
        f = features(s, a)
        assert len(f) == len(FEATURE_NAMES) and all(0 <= x <= 1 for x in f)


def test_learns_short_optimum():
    res = approx_q("HPHPPHHPHH", seed=0, episodes=3000)
    validate_fold("HPHPPHHPHH", res.coords)
    assert res.energy == -4 and res.extra["greedy_energy"] == -4
    assert res.extra["q_entries"] == len(FEATURE_NAMES)  # 6 numbers, whatever the length


def test_weights_have_sensible_signs():
    w, _ = train_approx_q("HPHPPHHPHPPH", seed=0, episodes=3000)
    named = dict(zip(FEATURE_NAMES, w))
    assert named["contacts"] > 0  # making contacts is good
    assert named["trap"] < 0      # getting trapped is bad


def test_policy_runs_on_unseen_sequence():
    w, _ = train_approx_q("HPHPPHHPHH", seed=0, episodes=2000)
    g = greedy_rollout_approx("HHPPHPPHPPHH", w)  # never trained on this one
    assert is_goal(g) or g.k > 2