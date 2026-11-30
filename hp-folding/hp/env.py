"""Shared HP-model environment (2D square lattice).

FROZEN INTERFACE (agreed 11/30). Both search and RL code should only use these:

    initial_state(seq)            -> State  (residue 0 at (0,0), residue 1 at (1,0))
    valid_moves(state)            -> list of actions from ("L", "F", "R"); R is excluded
                                     until the first turn, so mirror images are not counted
    apply_move(state, action)     -> new State
    step_cost(state, action)      -> 3 - new H-H contacts if next residue is H, else 0
    new_contacts(state, pos)      -> contacts the next residue would form at pos
    is_goal(state) / is_dead_end(state)
    contacts(seq, coords)         -> list of (i, j) H-H contact pairs
    energy(seq, coords)           -> -(number of contacts)
    validate_fold(seq, coords)    -> raises ValueError if the fold is illegal
    moves_to_coords(seq, moves)   -> coords, for building folds by hand

Actions are relative to the current chain direction: L = turn left,
F = straight, R = turn right. Fixing residues 0 and 1 removes rotations; forbidding R
before the first turn removes mirror images. apply_move / moves_to_coords still accept
any non-colliding move, so hand-built folds may start with R.

The search space is a tree: a State stores every coordinate, so two different move
sequences never produce the same State. UCS/A* do not need an explored set. A State is hashable, so it can go in sets/dicts
(explored sets for search, Q-tables for learning).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

Coord = tuple[int, int]

# Counter-clockwise order, so "turn left" = index + 1 and "turn right" = index - 1.
DIRS: tuple[Coord, ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))  # E, N, W, S
ACTIONS: tuple[str, ...] = ("L", "F", "R")
_TURN = {"L": 1, "F": 0, "R": -1}
MAX_NEW_CONTACTS = 3  # a newly placed residue has 4 neighbours, one is its predecessor


@dataclass(frozen=True)
class State:
    seq: str
    coords: tuple[Coord, ...]

    @property
    def k(self) -> int:
        """Number of residues placed so far (index of the next residue to place)."""
        return len(self.coords)

    @property
    def n(self) -> int:
        return len(self.seq)

    @cached_property
    def occupied(self) -> dict[Coord, int]:
        """Map from grid cell to the index of the residue sitting there."""
        return {c: i for i, c in enumerate(self.coords)}


def _neighbors(c: Coord):
    x, y = c
    return ((x + dx, y + dy) for dx, dy in DIRS)


def initial_state(seq: str) -> State:
    seq = seq.strip().upper()
    if not seq or set(seq) - {"H", "P"}:
        raise ValueError(f"Sequence must be a non-empty string of H and P, got {seq!r}")
    coords = ((0, 0),) if len(seq) == 1 else ((0, 0), (1, 0))
    return State(seq, coords)


def is_goal(state: State) -> bool:
    return state.k == state.n


def heading(state: State) -> int:
    """Index into DIRS of the direction from the second-to-last to the last residue."""
    (x0, y0), (x1, y1) = state.coords[-2], state.coords[-1]
    return DIRS.index((x1 - x0, y1 - y0))


def target(state: State, action: str) -> Coord:
    """Cell the next residue would occupy if we took `action`."""
    dx, dy = DIRS[(heading(state) + _TURN[action]) % 4]
    x, y = state.coords[-1]
    return (x + dx, y + dy)


def valid_moves(state: State) -> list[str]:
    """Legal actions from state. Until the chain makes its first turn, R is forbidden:
    every fold has a mirror twin (flip across the x-axis, swap L and R), and this keeps
    exactly one of each pair. The chain starts heading east along y = 0, so "no turn yet"
    means every placed residue still has y == 0."""
    if is_goal(state):
        return []
    moves = [a for a in ACTIONS if target(state, a) not in state.occupied]
    if all(y == 0 for _, y in state.coords):  # no turn yet: break mirror symmetry
        moves = [a for a in moves if a != "R"]
    return moves


def is_dead_end(state: State) -> bool:
    """Trapped: chain is incomplete but no move is legal (RL gives a big penalty here)."""
    return not is_goal(state) and not valid_moves(state)


def apply_move(state: State, action: str) -> State:
    if is_goal(state):
        raise ValueError("Fold is already complete")
    pos = target(state, action)
    if pos in state.occupied:
        raise ValueError(f"Action {action} collides at {pos}")
    return State(state.seq, state.coords + (pos,))


def new_contacts(state: State, pos: Coord) -> int:
    """H-H contacts the next residue (index state.k) would form if placed at pos."""
    k = state.k
    if state.seq[k] != "H":
        return 0
    occ = state.occupied
    return sum(
        1 for nb in _neighbors(pos)
        if nb in occ and occ[nb] != k - 1 and state.seq[occ[nb]] == "H"
    )


def step_cost(state: State, action: str) -> int:
    """Nonnegative cost for UCS/A*. Total path cost = 3 * (#H after the first two) - contacts."""
    if is_goal(state):
        raise ValueError("Fold is already complete; there is no next residue to place")
    if state.seq[state.k] != "H":
        return 0
    return MAX_NEW_CONTACTS - new_contacts(state, target(state, action))


def contacts(seq: str, coords) -> list[tuple[int, int]]:
    """All topological H-H contacts (i < j, lattice neighbours, not chain neighbours)."""
    index = {c: i for i, c in enumerate(coords)}
    pairs = []
    for i, c in enumerate(coords):
        if seq[i] != "H":
            continue
        for nb in _neighbors(c):
            j = index.get(nb)
            if j is not None and j > i + 1 and seq[j] == "H":
                pairs.append((i, j))
    return pairs


def energy(seq: str, coords) -> int:
    return -len(contacts(seq, coords))


def validate_fold(seq: str, coords) -> None:
    """Raise ValueError unless coords is a complete, self-avoiding chain for seq."""
    coords = [tuple(c) for c in coords]
    if len(coords) != len(seq):
        raise ValueError(f"Fold has {len(coords)} residues, sequence has {len(seq)}")
    if len(set(coords)) != len(coords):
        raise ValueError("Fold is not self-avoiding (two residues share a cell)")
    for i in range(1, len(coords)):
        (x0, y0), (x1, y1) = coords[i - 1], coords[i]
        if abs(x0 - x1) + abs(y0 - y1) != 1:
            raise ValueError(f"Residues {i-1} and {i} are not adjacent")


def moves_to_coords(seq: str, moves) -> tuple[Coord, ...]:
    """Build a fold from an action string like 'LLRF' (one action per residue after the 2nd)."""
    s = initial_state(seq)
    for a in moves:
        s = apply_move(s, a)
    return s.coords