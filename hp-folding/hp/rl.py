"""
Tabular Q-learning for HP folding

MDP:
    state   = partial fold (hp.env.State); Q-table key = state.coords (seq is fixed per run)
    actions = valid_moves(state)
    reward  = new H-H contacts formed by the move; dead_end_penalty added if the move traps the chain
    episode ends at is_goal(state) or is_dead_end(state)
    gamma   = 1.0 by default: episodes always end within n - 2 steps, and the return then equals
              total contacts, which is exactly what we want to maximise.
"""
from __future__ import annotations

import random
from collections import defaultdict

from .env import (apply_move, energy, initial_state, is_dead_end, is_goal, new_contacts,
                  target, valid_moves)
from .runner import Result


def epsilon_at(episode: int, episodes: int, eps_start: float, eps_end: float,
               decay_fraction: float = 0.8) -> float:
    """Linear decay from eps_start to eps_end over the first decay_fraction of training."""
    frac = min(1.0, episode / max(1, decay_fraction * episodes))
    return eps_start + frac * (eps_end - eps_start)


def choose_action(Q, state, epsilon: float, rng: random.Random) -> str:
    """Epsilon-greedy over valid_moves(state). Break ties between equal Q-values randomly
    (all Q-values start at 0, so deterministic tie-breaking would bias early exploration)."""
    moves = valid_moves(state)
    if rng.random() < epsilon:
        return rng.choice(moves)
    else:
        best_value = max(Q[(state.coords, a)] for a in moves)
        best_moves = [a for a in moves if Q[(state.coords, a)] == best_value]
        return rng.choice(best_moves)


def td_target(Q, reward: float, next_state, gamma: float, dead_end_penalty: float) -> float:
    """The value Q(s, a) is pulled toward after taking a and landing in next_state."""
    if is_goal(next_state):
        return reward
    elif is_dead_end(next_state):
        return reward + dead_end_penalty
    else:
        best_next = max(Q[(next_state.coords, a)] for a in valid_moves(next_state))
        return reward + gamma * best_next


def train_q(seq: str, seed=None, episodes: int = 3000, alpha: float = 0.9, gamma: float = 1.0,
            eps_start: float = 1.0, eps_end: float = 0.05, dead_end_penalty: float = -10.0):
    """Run tabular Q-learning on one sequence.

    Returns (Q, history). history has one entry per episode in each list:
        "returns"      total reward of the episode (contacts, plus penalty if trapped)
        "energies"     energy of the episode's fold, or None if it got trapped
        "best_energy"  best energy found so far
    plus "best_coords", the best complete fold seen during training.
    """
    rng = random.Random(seed)
    Q = defaultdict(float)  # (coords, action) -> value; unseen pairs default to 0
    history = {"returns": [], "energies": [], "best_energy": [], "best_coords": None}
    best_e = 1  # any real fold has energy <= 0

    for ep in range(episodes):
        eps = epsilon_at(ep, episodes, eps_start, eps_end)
        state = initial_state(seq)
        total = 0.0
        # episode loop
        while valid_moves(state):
            a = choose_action(Q, state, eps, rng)
            r = new_contacts(state, target(state, a))
            next_state = apply_move(state, a)

            key = (state.coords, a)
            Q[(state.coords, a)] += alpha * (td_target(Q, r, next_state, gamma, dead_end_penalty) - Q[key])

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


def greedy_rollout(seq: str, Q):
    """Follow the learned policy (no exploration). May end in a dead end; check is_goal."""
    # TODO: from initial_state(seq), repeatedly take the valid move with the highest Q-value.
    state = initial_state(seq)
    while valid_moves(state):
        moves = valid_moves(state)
        best_value = max(Q[(state.coords, a)] for a in moves)
        best_moves = [a for a in moves if Q[(state.coords, a)] == best_value]
        state = apply_move(state, best_moves[0])
    return state


def tabular_q(seq: str, seed=None, episodes: int = 3000, **train_kwargs) -> Result:
    """Solver for hp.runner.run_experiments. Reports the best fold seen during training
    (always a complete fold) and records what the final greedy policy achieves."""
    Q, hist = train_q(seq, seed=seed, episodes=episodes, **train_kwargs)
    coords = hist["best_coords"]
    if coords is None:
        raise RuntimeError("No complete fold found during training")
    g = greedy_rollout(seq, Q)
    greedy_e = energy(seq, g.coords) if is_goal(g) else "trapped"
    return Result(coords, energy(seq, coords), episodes=episodes,
                  extra={"greedy_energy": greedy_e, "q_entries": len(Q)})