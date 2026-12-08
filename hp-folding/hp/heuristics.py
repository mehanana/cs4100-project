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

@lru_cache(maxsize=None)
def _tight_tables(seq: str):
    """Lookup tables for h_tight that only depend on the sequence.
    h_index lists the positions of the H amino acids.
    h_before[p][x] is the number of H amino acids with parity p at positions before x.
    """
    n = len(seq)
    h_index = tuple(i for i, a in enumerate(seq) if a == "H")
    h_before = [[0] * (n + 1), [0] * (n + 1)]
    for x in range(n):
        for p in (0, 1):
            h_before[p][x + 1] = h_before[p][x] + (1 if seq[x] == "H" and x % 2 == p else 0)
    return h_index, h_before

def h_tight(state: State) -> int:
    """A tighter version of the parity heuristic that also looks at the shape of the fold.
    It uses the same two limits as h_parity, plus three more facts.
    1. A placed H with no free squares around it can never make another contact,
       so it no longer counts as a possible partner.
    2. A placed H can make at most as many new contacts as it has free squares
       around it. The end of the chain has one fewer, since the next amino acid takes one.
    3. Every contact joins one even H to one odd H, and each H can have at most 2 contacts
       in total (3 for the two ends of the chain). So the remaining contacts can never be
       more than the remaining room on either the even side or the odd side.
    It never guesses more than h_parity's best case, so A* stays optimal.
    """
    seq, k, n = state.seq, state.k, state.n
    if k >= n:
        return 0
    h_index, h_before = _tight_tables(seq)
    occ = state.occupied
    capacity = [0, 0]  # free squares around placed H amino acids, by parity
    partners = [0, 0]  # placed H amino acids that can still make contacts, by parity
    side_room = [0, 0]  # contacts each parity side can still take part in
    end_is_partner = False
    for i in h_index:
        lifetime = 3 if i == 0 or i == n - 1 else 2  # most contacts this H can ever have
        if i >= k:
            side_room[i % 2] += lifetime
            continue
        x, y = state.coords[i]
        free = 0
        made = 0  # contacts this H already has
        for nb in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            other = occ.get(nb)
            if other is None:
                free += 1
            elif abs(other - i) > 1 and seq[other] == "H":
                made += 1
        if i == k - 1:
            free -= 1  # the next amino acid will take one of these squares
            end_is_partner = free > 0
        if free > 0:
            capacity[i % 2] += free
            partners[i % 2] += 1
        side_room[i % 2] += max(0, min(free, lifetime - made))
    total = 0  # best case using every limit for each amino acid
    with_placed = [0, 0]  # best case contacts with placed H amino acids, by their parity
    with_unplaced = 0  # best case contacts with H amino acids placed later
    unplaced_h = 0
    for j in h_index:
        if j < k:
            continue
        unplaced_h += 1
        p = 1 - j % 2  # partners must have the opposite parity
        room = 3 if j == n - 1 else 2
        placed = partners[p] - (1 if j == k and end_is_partner else 0)  # j == k sits next to the chain end
        later = h_before[p][j - 2] - h_before[p][k] if j - 2 > k else 0
        total += min(room, placed + later)
        with_placed[p] += min(room, placed)
        with_unplaced += min(room, later)
    split = min(with_placed[0], capacity[0]) + min(with_placed[1], capacity[1]) + with_unplaced
    return 3 * unplaced_h - min(total, split, side_room[0], side_room[1])