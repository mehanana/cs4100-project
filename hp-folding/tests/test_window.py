"""Tests for the local-window state representation (hp.rl.window_key).
These fail with NotImplementedError until window_key is filled in.
Run with `python -m pytest tests/test_window.py -v`."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hp.env import apply_move, initial_state, validate_fold
from hp.rl import tabular_q_window, window_key


def test_window_contents_square():
    # (0,0) (1,0) (1,1) (0,1): chain end at (0,1) heading west, next residue H.
    s = initial_state("HHHHH")
    for a in "LL":
        s = apply_move(s, a)
    # Cell order: f = -1 (behind row), then f = 0, then f = +1 (ahead row); within each row
    # l = -1 (right), 0, +1 (left). Behind = residue 2, behind-left = residue 1, left = residue 0.
    assert window_key(s, radius=1) == ("H", ".HH.H...")


def test_same_local_picture_same_key():
    # Chain end heading east at k=3 vs heading north at k=4: in both, the only occupied cell
    # within radius 1 is the predecessor directly behind. Same picture -> same key.
    a = apply_move(initial_state("HHHHHH"), "F")
    b = apply_move(apply_move(initial_state("HHHHHH"), "L"), "F")
    assert a.k != b.k and a.coords[-1] != b.coords[-1]
    assert window_key(a, radius=1) == window_key(b, radius=1)
    # Including the index makes them different states again.
    assert window_key(a, radius=1, include_index=True) != window_key(b, radius=1, include_index=True)


def test_window_sizes():
    s = apply_move(initial_state("HPHPPH"), "L")
    assert len(window_key(s, radius=1)[1]) == 8
    assert len(window_key(s, radius=2)[1]) == 24
    assert window_key(s, radius=1, include_index=True)[-1] == s.k


def test_complete_fold_has_no_next_type():
    done = apply_move(initial_state("HHH"), "L")
    assert window_key(done)[0] == "-"


def test_window_solver_finds_short_optimum():
    res = tabular_q_window("HPHPPHHPHH", seed=0, episodes=3000, radius=2, include_index=True,
                           alpha=0.1)
    validate_fold("HPHPPHHPHH", res.coords)
    assert res.energy == -4
    assert res.extra["q_entries"] < 2000  # far smaller than the ~2,500-entry full-fold table