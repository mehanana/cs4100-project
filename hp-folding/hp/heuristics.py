"""
Heuristics for A* and greedy search.
Each heuristic takes a State and returns a guess of the cost still to come.
For A* to stay optimal, the guess must never be more than the real remaining cost.
"""
from __future__ import annotations
from functools import lru_cache
from .env import MAX_NEW_CONTACTS, State

def h_zero(state: State) -> int:
    """Always guesses 0. A* with this heuristic is the same as UCS."""
    return 0

@lru_cache(maxsize=None)
def _parity_bounds(seq: str) -> tuple[int, ...]:
    """For each position k, the lowest possible cost of placing residues (amino acid) k to the end.
    Each H costs 3 minus the contacts it makes when placed. We count the most
    contacts it could possibly make, which is the smaller of two limits.
    1. Room on the grid. A new residue has 4 neighbours and one is taken by the
       residue before it. If it is not the last residue, one more must stay free
       for the residue after it. So the limit is 2, or 3 for the last residue.
    2. Partners. It can only touch earlier H residues at the opposite parity
       (checkerboard colour) that are not right next to it in the chain.
    """
    n = len(seq)
    cost = [0] * n
    for j in range(2, n):  # residues 0 and 1 are placed for free at the start
        if seq[j] != "H":
            continue
        room = MAX_NEW_CONTACTS if j == n - 1 else MAX_NEW_CONTACTS - 1
        partners = sum(1 for i in range(j - 3, -1, -2) if seq[i] == "H")
        cost[j] = MAX_NEW_CONTACTS - min(room, partners)
    # remaining[k] = total cost of residues k, k+1, ..., n-1
    remaining = [0] * (n + 1)
    for k in range(n - 1, -1, -1):
        remaining[k] = remaining[k + 1] + cost[k]
    return tuple(remaining)

def h_parity(state: State) -> int:
    """Lowest possible cost of placing the rest of the chain, using the parity rule."""
    return _parity_bounds(state.seq)[state.k]