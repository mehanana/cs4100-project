"""Day 1 tests. Run with `python -m pytest` or just `python tests/test_env.py`."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hp.env import (apply_move, contacts, energy, initial_state, is_dead_end, is_goal,
                    moves_to_coords, step_cost, valid_moves, validate_fold)

# Optimal energies for short sequences. Day 2: exhaustive DFS and UCS must reproduce all of these
# (add a test in tests/test_search.py once they exist).
KNOWN_OPTIMA = {
    "HHHH": -1, "HPPH": -1, "HPHP": 0, "HHPPHH": -2, "HHHHHH": -2,
    "PHPPHPPHP": -2, "HPHPPHHPHH": -4, "HPHPPHHPHPPH": -5,
}
# Distinct folds up to rotation AND reflection. Self-avoiding walks / 4 (OEIS A001411) counts
# folds up to rotation; every fold except the straight line has a mirror twin, so the count
# with mirror symmetry broken is (walks / 4 + 1) / 2.
SAW_OVER_4 = {2: 1, 3: 3, 4: 9, 5: 25, 6: 71, 7: 195, 8: 543, 9: 1479, 10: 4067}
FOLD_COUNTS = {n: (c + 1) // 2 for n, c in SAW_OVER_4.items()}  # 1, 2, 5, 13, 36, ..., 2034


def count_folds(n):
    def rec(s):
        return 1 if is_goal(s) else sum(rec(apply_move(s, a)) for a in valid_moves(s))
    return rec(initial_state("P" * n))


def test_initial_state():
    s = initial_state("hphp")
    assert s.seq == "HPHP" and s.coords == ((0, 0), (1, 0))


def test_square_has_one_contact():
    sq = ((0, 0), (1, 0), (1, 1), (0, 1))
    assert energy("HHHH", sq) == -1 and contacts("HHHH", sq) == [(0, 3)]
    assert energy("HPHP", sq) == 0  # residues 0 and 2 are both even: parity forbids contact


def test_moves_to_coords_and_u_shape():
    coords = moves_to_coords("HHHHHH", "FLLF")  # E, E, N, W, W
    assert coords == ((0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (0, 1))
    assert sorted(contacts("HHHHHH", coords)) == [(0, 5), (1, 4)]


def test_straight_line_is_zero():
    assert energy("HHHHH", moves_to_coords("HHHHH", "FFF")) == 0


def test_valid_moves_blocks_occupied_cells():
    s = initial_state("HHHHH")
    for a in "LL":  # (0,0) (1,0) (1,1) (0,1), now heading west
        s = apply_move(s, a)
    assert valid_moves(s) == ["F", "R"]  # left would hit residue 0


def test_step_cost():
    s = apply_move(initial_state("HHHH"), "L")  # 3 placed: (0,0) (1,0) (1,1); next is H
    assert step_cost(s, "L") == 3 - 1  # closing the square makes one contact
    assert step_cost(s, "F") == 3
    p = apply_move(initial_state("HHHP"), "L")  # next residue (index 3) is P
    assert step_cost(p, "L") == 0  # P residues are free


def test_mirror_symmetry_broken():
    s = initial_state("HHHHH")
    assert valid_moves(s) == ["L", "F"]  # no R before the first turn
    s = apply_move(s, "F")
    assert valid_moves(s) == ["L", "F"]  # still on y = 0
    s = apply_move(s, "L")
    assert valid_moves(s) == ["L", "F", "R"]  # after the first turn, R is allowed
    # Hand-built folds may still start with R; it's just the mirror of starting with L.
    seq = "HPPHPPH"
    assert energy(seq, moves_to_coords(seq, "RRFLL")) == energy(seq, moves_to_coords(seq, "LLFRR"))


def test_step_cost_rejects_complete_fold():
    done = apply_move(initial_state("HHH"), "L")
    try:
        step_cost(done, "L")
    except ValueError:
        return
    raise AssertionError("step_cost should raise on a complete fold")


def test_dead_end_detection():
    # Spiral that walls the chain end in at (0,1): all four neighbours are occupied.
    s = initial_state("P" * 20)
    for a in "LFLFLL":
        s = apply_move(s, a)
    assert s.coords[-1] == (0, 1)
    assert valid_moves(s) == [] and is_dead_end(s) and not is_goal(s)
    assert not is_dead_end(apply_move(initial_state("HHH"), "F"))  # complete != dead end


def test_fold_counts_match_saw_numbers():
    for n, expected in FOLD_COUNTS.items():
        assert count_folds(n) == expected, n


def test_validate_fold_rejects_bad_folds():
    for bad in [((0, 0), (1, 0), (0, 0)), ((0, 0), (2, 0), (3, 0)), ((0, 0), (1, 0))]:
        try:
            validate_fold("HHH", bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted illegal fold {bad}")


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"All {len(tests)} tests passed.")