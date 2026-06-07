"""
Tabular Q-learning agent for the Snake gym environment.
"""

import random
from pathlib import Path

import torch


class TabularQAgent:

    def __init__(
        self,
        n_states: int,
        lr: float,
        gamma: float,
        eps_start: float = 1.0,
        eps_end: float = 0.1,
        n_episodes: int = 200000,
        n_actions: int = 4,
    ):
        self.n_actions  = n_actions
        self.lr         = lr
        self.gamma      = gamma
        self.eps_start  = eps_start
        self.eps_end    = eps_end
        self._eps_step  = (eps_start - eps_end) / max(1, n_episodes - 1)    # Linear decay step: how much epsilon drops each episode
        self._episode   = 0   # counts how many times decay() has been called
        self.q = torch.zeros(n_states, n_actions, dtype=torch.float32)

    @property
    def epsilon(self) -> float:
        return max(
            self.eps_end,
            self.eps_start - self._eps_step * self._episode # current epsilon at episode k (self._episode)
        )

    def decay_epsilon(self):
        """Call once at the end of each episode."""
        self._episode += 1

    def select_action(self, state_idx: int) -> int:
        """Epsilon-greedy using the current epsilon."""
        if random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        return int(self.q[state_idx].argmax().item())

    def greedy_action(self, state_idx: int) -> int:
        return int(self.q[state_idx].argmax().item())


    def update(self, s: int, a: int, r: float, s_next: int, done: bool):
        current = self.q[s, a]  # total future rewards estimates of taking the action a in state s
        if done:    # whether the episode ended or not
            target = r  # no future reward (episode ended)
        else:
            target = r + self.gamma * self.q[s_next].max().item()   # discounted total future expected reward
        self.q[s, a] += self.lr * (target - current)    # bellman equation update

    def save(self, path: Path):
        torch.save(self.q, path)
        print(f"Q-table saved to {path}  ({self.q.shape}, "
              f"{self.q.numel() * 4 / 1024:.1f} KB)")

    def load(self, path: Path):
        self.q = torch.load(path)
        print(f"Q-table loaded from {path}  ({self.q.shape})")
