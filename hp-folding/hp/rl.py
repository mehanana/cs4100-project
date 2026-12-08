"""
Tabular Q-learning for HP folding

MDP:
    state   = partial fold (hp.env.State)
    actions = valid_moves(state)
    reward  = new H-H contacts formed by the move; dead_end_penalty added if the move traps the chain
    episode ends at is_goal(state) or is_dead_end(state)
    gamma   = 1.0 by default: episodes always end within n - 2 steps, and the return then equals
              total contacts, which is exactly what we want to maximise.

STATE REPRESENTATIONS. The Q-table is keyed by (key_fn(state), action). Swapping key_fn changes
the state space while every other line of training code stays the same:
    full_key    the whole partial fold (exact and Markov, but grows exponentially with n)
    window_key  next residue type + local window around the chain end, rotated into the chain's
                frame (bounded size and generalizes, but aliases states that differ outside the window)
"""
from __future__ import annotations

import random
from collections import defaultdict
from functools import partial

from .env import (DIRS, apply_move, energy, heading, initial_state, is_dead_end, is_goal,
                  new_contacts, target, valid_moves)
from .runner import Result


# state representations

def full_key(state):
    """Exact state: every coordinate of the partial fold."""
    return state.coords


def window_key(state, radius: int = 1, include_index: bool = False):
    """Compact state: what the agent sees around the chain end.

    Returns a hashable key made of
        - the type of the next residue to place ("H" or "P"; "-" if the fold is complete)
        - the contents of every cell in the (2*radius+1) x (2*radius+1) square around the chain
          end, excluding the chain end itself, as one string: "." (empty), "H", or "P"
        - optionally the index k of the next residue (makes the table sequence-specific)

    The window is read in the CHAIN'S frame, not the grid's: "forward" is the current heading
    and "left" is 90 degrees counter-clockwise from it. Actions L/F/R are relative too, so the
    same local picture always gets the same key no matter which way the chain is pointing.
    """
    next_type = state.seq[state.k] if not is_goal(state) else "-"
    fx, fy = DIRS[heading(state)] 
    lx, ly = -fy, fx
    ex, ey = state.coords[-1]
    cells = []
    for f in range(-radius, radius + 1):
        for l in range(-radius, radius + 1):
            if f == 0 and l == 0:
                continue
            cell = (ex + f * fx + l * lx, ey + f * fy + l * ly)
            i = state.occupied.get(cell)
            cells.append("." if i is None else state.seq[i])
    key = (next_type, "".join(cells))
    if include_index:
        key = key + (state.k,)
    return key


# Q-learning

def epsilon_at(episode: int, episodes: int, eps_start: float, eps_end: float,
               decay_fraction: float = 0.8) -> float:
    """Linear decay from eps_start to eps_end over the first decay_fraction of training."""
    frac = min(1.0, episode / max(1, decay_fraction * episodes))
    return eps_start + frac * (eps_end - eps_start)


def choose_action(Q, state, epsilon: float, rng: random.Random, key_fn=full_key) -> str:
    """Epsilon-greedy over valid_moves(state), ties broken randomly."""
    moves = valid_moves(state)
    if rng.random() < epsilon:
        return rng.choice(moves)
    s = key_fn(state)
    best_value = max(Q[(s, a)] for a in moves)
    best_moves = [a for a in moves if Q[(s, a)] == best_value]
    return rng.choice(best_moves)


def td_target(Q, reward: float, next_state, gamma: float, dead_end_penalty: float,
              key_fn=full_key) -> float:
    """The value Q(s, a) is pulled toward after taking a and landing in next_state."""
    if is_goal(next_state):
        return reward
    elif is_dead_end(next_state):
        return reward + dead_end_penalty
    else:
        s2 = key_fn(next_state)
        best_next = max(Q[(s2, a)] for a in valid_moves(next_state))
        return reward + gamma * best_next


def train_q(seq: str, seed=None, episodes: int = 3000, alpha: float = 0.9, gamma: float = 1.0,
            eps_start: float = 1.0, eps_end: float = 0.05, dead_end_penalty: float = -10.0,
            key_fn=full_key):
    """Run tabular Q-learning on one sequence. Returns (Q, history):
        "returns"      total reward of each episode (contacts, plus penalty if trapped)
        "energies"     energy of each episode's fold, or None if it got trapped
        "best_energy"  best energy found so far, per episode
        "best_coords"  the best complete fold seen during training
    """
    rng = random.Random(seed)
    Q = defaultdict(float)  # (key_fn(state), action) -> value; unseen pairs default to 0
    history = {"returns": [], "energies": [], "best_energy": [], "best_coords": None}
    best_e = 1  # any real fold has energy <= 0

    for ep in range(episodes):
        eps = epsilon_at(ep, episodes, eps_start, eps_end)
        state = initial_state(seq)
        total = 0.0
        # episode loop
        while valid_moves(state):
            a = choose_action(Q, state, eps, rng, key_fn)
            r = new_contacts(state, target(state, a))
            next_state = apply_move(state, a)

            key = (key_fn(state), a)
            Q[key] += alpha * (td_target(Q, r, next_state, gamma, dead_end_penalty, key_fn) - Q[key])

            total += r
            if is_dead_end(next_state):
                total += dead_end_penalty
            state = next_state

        if is_goal(state):
            e = energy(seq, state.coords)
            if e < best_e:
                best_e = e
                history["best_coords"] = state.coords

        history["returns"].append(total)
        history["energies"].append(energy(seq, state.coords) if is_goal(state) else None)
        history["best_energy"].append(best_e if best_e <= 0 else None)
    return Q, history


def greedy_rollout(seq: str, Q, key_fn=full_key):
    """Follow the learned policy (no exploration). May end in a dead end; check is_goal."""
    state = initial_state(seq)
    while valid_moves(state):
        moves = valid_moves(state)
        s = key_fn(state)
        best_value = max(Q[(s, a)] for a in moves)
        best_moves = [a for a in moves if Q[(s, a)] == best_value]
        state = apply_move(state, best_moves[0])
    return state


def tabular_q(seq: str, seed=None, episodes: int = 3000, key_fn=full_key, **train_kwargs) -> Result:
    """Solver for hp.runner.run_experiments. Reports the best fold seen during training
    (always a complete fold) and records what the final greedy policy achieves."""
    Q, hist = train_q(seq, seed=seed, episodes=episodes, key_fn=key_fn, **train_kwargs)
    coords = hist["best_coords"]
    if coords is None:
        raise RuntimeError("No complete fold found during training")
    g = greedy_rollout(seq, Q, key_fn)
    greedy_e = energy(seq, g.coords) if is_goal(g) else "trapped"
    return Result(coords, energy(seq, coords), episodes=episodes,
                  extra={"greedy_energy": greedy_e, "q_entries": len(Q)})


def tabular_q_window(seq: str, seed=None, episodes: int = 3000, radius: int = 1,
                     include_index: bool = False, **train_kwargs) -> Result:
    """Tabular Q-learning on the local-window state space."""
    key_fn = partial(window_key, radius=radius, include_index=include_index)
    Q_res = tabular_q(seq, seed=seed, episodes=episodes, key_fn=key_fn, **train_kwargs)
    Q_res.extra.update(radius=radius, include_index=include_index)
    return Q_res