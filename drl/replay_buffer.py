# ==================== drl/replay_buffer.py ====================
"""
Fixed-capacity circular replay buffer for Double DQN training.

Stores transitions produced by the DRL meta-controller when a macro-action
episode terminates:
    (map_obs, scalar_obs, action, reward, next_map_obs, next_scalar_obs, done)

All tensors are stored on CPU as numpy arrays; the trainer moves batches to
its working device at sample time.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Tuple

import numpy as np

# ---------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------
DEFAULT_CAPACITY: int = 10_000


@dataclass
class Transition:
    """One (s, a, r, s', done) tuple. All arrays are numpy, float32/int64."""
    map_obs: np.ndarray           # [4, 11, 11]  float32
    scalar_obs: np.ndarray        # [scalar_in]  float32
    action: int                   # int in [0, n_goals)
    reward: float
    next_map_obs: np.ndarray      # [4, 11, 11]  float32
    next_scalar_obs: np.ndarray   # [scalar_in]  float32
    done: bool


class ReplayBuffer:
    """Circular buffer with uniform random sampling."""

    def __init__(self, capacity: int = DEFAULT_CAPACITY) -> None:
        self.capacity: int = int(capacity)
        self._buf: Deque[Transition] = deque(maxlen=self.capacity)

    def __len__(self) -> int:
        return len(self._buf)

    def push(self, tr: Transition) -> None:
        self._buf.append(tr)

    def can_sample(self, batch_size: int) -> bool:
        return len(self._buf) >= batch_size

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                                                np.ndarray, np.ndarray, np.ndarray,
                                                np.ndarray]:
        """Return a stacked batch of (map, scalar, action, reward, next_map,
        next_scalar, done) as numpy arrays. Caller converts to tensors."""
        batch: List[Transition] = random.sample(self._buf, batch_size)

        map_obs       = np.stack([t.map_obs       for t in batch], axis=0).astype(np.float32)
        scalar_obs    = np.stack([t.scalar_obs    for t in batch], axis=0).astype(np.float32)
        actions       = np.asarray([t.action      for t in batch], dtype=np.int64)
        rewards       = np.asarray([t.reward      for t in batch], dtype=np.float32)
        next_map_obs  = np.stack([t.next_map_obs  for t in batch], axis=0).astype(np.float32)
        next_scl_obs  = np.stack([t.next_scalar_obs for t in batch], axis=0).astype(np.float32)
        dones         = np.asarray([t.done        for t in batch], dtype=np.float32)

        return map_obs, scalar_obs, actions, rewards, next_map_obs, next_scl_obs, dones
