"""
Search methods.
Every method takes a sequence and a seed and returns a Result.
Search methods don't use the seed.
nodes_expanded counts the partial folds we added moves to.
Complete folds are checked but not counted, since there's nothing left to add.
Every method also takes max_nodes. If it expands that many nodes without finishing,
it stops with a SearchLimitReached error, so long runs can't use up all the memory.
Run `python -m hp.search` from the hp-folding folder to save fold plots to figures/.
"""
from __future__ import annotations
import heapq
from itertools import count
from typing import Optional
from .env import apply_move, energy, initial_state, is_goal, step_cost, valid_moves
from .heuristics import h_parity, h_tight, h_zero
from .runner import Result

class SearchLimitReached(RuntimeError):
    """Raised when a search expands max_nodes nodes without finishing."""

def _check_limit(expanded, max_nodes):
    # Stops the search once it has expanded max_nodes nodes
    if max_nodes is not None and expanded >= max_nodes:
        raise SearchLimitReached(f"stopped after expanding {expanded} nodes")

def dfs(seq: str, seed: Optional[int] = None, max_nodes: Optional[int] = None) -> Result:
    """
    Regular depth-first search: stop at the first complete fold found.
    This is fast and uses very little memory, but it ignores energy,
    so the fold it returns is usually not optimal.
    """
    stack = [initial_state(seq)]
    expanded = 0
    while stack:
        state = stack.pop()
        if is_goal(state):
            return Result(state.coords, energy(seq, state.coords), nodes_expanded=expanded)
        _check_limit(expanded, max_nodes)
        expanded += 1
        # a trapped fold has no moves, so it just gets dropped
        for action in valid_moves(state):  
            stack.append(apply_move(state, action))
    raise RuntimeError(f"No complete fold exists for {seq!r}")

def dfs_exhaustive(seq: str, seed: Optional[int] = None, max_nodes: Optional[int] = None) -> Result:
    """Try every possible fold and keep the one with the lowest energy.
    The answer is always optimal, so we use it to check the other methods.
    It gets slow quickly as the sequence gets longer.
    """
    stack = [initial_state(seq)]
    best_coords, best_energy = None, None
    expanded = 0
    complete = 0
    while stack:
        state = stack.pop()
        if is_goal(state):
            # A complete fold: keep it if it beats the best so far
            complete += 1
            e = energy(seq, state.coords)
            if best_energy is None or e < best_energy:
                best_coords, best_energy = state.coords, e
            continue
        _check_limit(expanded, max_nodes)
        expanded += 1
        for action in valid_moves(state):  # a trapped fold has no moves, so it just gets dropped
            stack.append(apply_move(state, action))
    if best_coords is None:
        raise RuntimeError(f"No complete fold exists for {seq!r}")
    return Result(best_coords, best_energy, nodes_expanded=expanded,
                  extra={"complete_folds": complete})

def ucs(seq: str, seed: Optional[int] = None, max_nodes: Optional[int] = None) -> Result:
    """
    Uniform-cost search: always grow the partial fold with the lowest cost so far.
    Cost is 3 minus the new contacts for each H placed, and 0 for each P.
    The first complete fold we take off the queue has the lowest cost,
    which means it has the most contacts, so it is optimal.
    """
    tie = count()  # breaks ties between equal costs so states never get compared directly
    queue = [(0, next(tie), initial_state(seq))]
    expanded = 0
    while queue:
        cost, _, state = heapq.heappop(queue)
        if is_goal(state):
            return Result(state.coords, energy(seq, state.coords), nodes_expanded=expanded,
                          extra={"path_cost": cost})
        _check_limit(expanded, max_nodes)
        expanded += 1
        for action in valid_moves(state):
            new_cost = cost + step_cost(state, action)
            heapq.heappush(queue, (new_cost, next(tie), apply_move(state, action)))
    raise RuntimeError(f"No complete fold exists for {seq!r}")

def _best_first(seq, heuristic, use_cost, weight=1.0, max_nodes=None):
    """Shared loop for A*, weighted A*, and greedy. Always grows the partial fold with the lowest score.
    A* scores a fold by cost so far + heuristic. Weighted A* multiplies the heuristic by weight.
    Greedy scores it by the heuristic alone.
    Ties go to the fold with the lower heuristic, then the lower cost so far.
    """
    tie = count()
    start = initial_state(seq)
    h = heuristic(start)
    queue = [(weight * h if use_cost else h, h, 0, next(tie), start)]  # cost so far is 0
    expanded = 0
    while queue:
        _, _, cost, _, state = heapq.heappop(queue)
        if is_goal(state):
            return Result(state.coords, energy(seq, state.coords), nodes_expanded=expanded,
                          extra={"path_cost": cost, "heuristic": heuristic.__name__, "weight": weight})
        _check_limit(expanded, max_nodes)
        expanded += 1
        for action in valid_moves(state):
            new_cost = cost + step_cost(state, action)
            child = apply_move(state, action)
            h = heuristic(child)
            score = new_cost + weight * h if use_cost else h
            heapq.heappush(queue, (score, h, new_cost, next(tie), child))
    raise RuntimeError(f"No complete fold exists for {seq!r}")

def astar(seq: str, seed: Optional[int] = None, heuristic=h_parity,
          max_nodes: Optional[int] = None) -> Result:
    """A* search. Finds an optimal fold as long as the heuristic never overestimates."""
    return _best_first(seq, heuristic, use_cost=True, max_nodes=max_nodes)

def astar_zero(seq: str, seed: Optional[int] = None, max_nodes: Optional[int] = None) -> Result:
    """A* with a heuristic of 0, which behaves like UCS. Used as a baseline."""
    return astar(seq, seed, heuristic=h_zero, max_nodes=max_nodes)

def astar_tight(seq: str, seed: Optional[int] = None, max_nodes: Optional[int] = None) -> Result:
    """A* with the tighter heuristic. Still optimal, but expands fewer nodes."""
    return astar(seq, seed, heuristic=h_tight, max_nodes=max_nodes)

def weighted_astar(seq: str, seed: Optional[int] = None, weight: float = 1.5, heuristic=h_parity,
                   max_nodes: Optional[int] = None) -> Result:
    """
    Weighted A*: like A*, but the heuristic counts weight times as much as the cost so far.
    A higher weight makes the search faster but less careful. The fold it finds
    is never worse than weight times the optimal cost, but it may not be optimal.
    """
    return _best_first(seq, heuristic, use_cost=True, weight=weight, max_nodes=max_nodes)

def greedy(seq: str, seed: Optional[int] = None, heuristic=h_parity,
           max_nodes: Optional[int] = None) -> Result:
    """Greedy best-first search: ignores the cost so far and follows the heuristic.
    Fast, but the fold it finds is not guaranteed to be optimal.
    """
    return _best_first(seq, heuristic, use_cost=False, max_nodes=max_nodes)

def greedy_tight(seq: str, seed: Optional[int] = None, max_nodes: Optional[int] = None) -> Result:
    """Greedy search with the tighter heuristic, which looks at the shape of the fold."""
    return greedy(seq, seed, heuristic=h_tight, max_nodes=max_nodes)

if __name__ == "__main__":
    # Save one fold plot per method, plus a side-by-side comparison
    from pathlib import Path
    import matplotlib.pyplot as plt
    from .visualize import plot_fold, plot_folds

    Path("figures").mkdir(exist_ok=True)
    seq = "HPHPPHHPHH"  # best possible energy is -4
    methods = {"Exhaustive DFS": dfs_exhaustive, "DFS": dfs, "UCS": ucs, "A*": astar,
               "A* tight": astar_tight, "Weighted A*": weighted_astar, "Greedy": greedy}
    folds = {}
    for name, solver in methods.items():
        res = solver(seq, None)
        folds[name] = res.coords
        file_name = name.lower().replace("*", "star").replace(" ", "_")
        plot_fold(seq, res.coords, save_path=f"figures/day3_{file_name}.png")
        print(f"{name}: E = {res.energy}, nodes expanded = {res.nodes_expanded}")
    plot_folds(seq, folds, save_path="figures/day3_comparison.png", cols=4)
    print("Saved one fold plot per method and figures/day3_comparison.png")
    plt.show()  # opens every plot in its own windows