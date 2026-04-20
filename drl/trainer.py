# ==================== drl/trainer.py ====================
"""
DQNTrainer -- Double DQN training loop around LightweightMADENet.

Owns:
    * the policy network
    * the target network (hard-synced every TARGET_SYNC_STEPS)
    * Adam optimiser
    * replay buffer
    * a global step counter (for target syncs)

Exposes:
    * train_step()         -> one gradient update (if buffer has enough data)
    * act(map_obs, scalar_obs, hidden, epsilon) -> (action_idx, q_values, hidden_next)
    * push(transition)     -> append to replay buffer
    * save() / load()      -> checkpoint I/O (state_dict of policy net only)
"""
from __future__ import annotations

import copy
import random
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from drl.lw_made_net import LightweightMADENet, HIDDEN_DIM
from drl.replay_buffer import ReplayBuffer, Transition

# ---------------------------------------------------------------
# Training hyper-parameters (spec)
# ---------------------------------------------------------------
LR: float = 1e-3
GAMMA: float = 0.99
BATCH_SIZE: int = 16
TARGET_SYNC_STEPS: int = 200

EPSILON_START: float = 1.0
EPSILON_END: float = 0.05
EPSILON_DECAY_EPISODES: int = 500       # linear decay horizon (episodes, not steps)


class DQNTrainer:
    """Double DQN trainer wrapping LightweightMADENet."""

    def __init__(
        self,
        n_goals: int = 4,
        scalar_in: Optional[int] = None,
        capacity: int = 10_000,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device: torch.device = device if device is not None else torch.device("cpu")
        self.n_goals: int = int(n_goals)

        self.policy: LightweightMADENet = LightweightMADENet(
            n_goals=n_goals, scalar_in=scalar_in
        ).to(self.device)
        self.target: LightweightMADENet = copy.deepcopy(self.policy).to(self.device)
        self.target.eval()
        for p in self.target.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=LR)
        self.buffer: ReplayBuffer = ReplayBuffer(capacity=capacity)

        self.global_step: int = 0
        self.episode_count: int = 0

    # -----------------------------------------------------------
    # Epsilon schedule
    # -----------------------------------------------------------
    def current_epsilon(self) -> float:
        frac = min(1.0, self.episode_count / float(max(1, EPSILON_DECAY_EPISODES)))
        return EPSILON_START + (EPSILON_END - EPSILON_START) * frac

    def on_episode_end(self) -> None:
        self.episode_count += 1

    # -----------------------------------------------------------
    # Inference (epsilon-greedy)
    # -----------------------------------------------------------
    @torch.no_grad()
    def act(
        self,
        map_obs: np.ndarray,          # [4, 11, 11]
        scalar_obs: np.ndarray,       # [scalar_in]
        hidden: Optional[torch.Tensor],
        epsilon: Optional[float] = None,
    ) -> Tuple[int, np.ndarray, torch.Tensor]:
        """Select an action using epsilon-greedy over policy Q-values.

        Returns (action_idx, q_values_numpy, next_hidden). The hidden state
        is always updated (so the caller may keep it between calls if desired),
        even when the action itself is chosen randomly.
        """
        eps = self.current_epsilon() if epsilon is None else float(epsilon)

        m = torch.as_tensor(map_obs,    dtype=torch.float32, device=self.device).unsqueeze(0)
        s = torch.as_tensor(scalar_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        q, next_hidden = self.policy(m, s, hidden)
        q_np = q.squeeze(0).detach().cpu().numpy()

        if random.random() < eps:
            action = random.randrange(self.n_goals)
        else:
            action = int(np.argmax(q_np))
        return action, q_np, next_hidden

    # -----------------------------------------------------------
    # Experience intake
    # -----------------------------------------------------------
    def push(self, transition: Transition) -> None:
        self.buffer.push(transition)

    # -----------------------------------------------------------
    # One training step (Double DQN)
    # -----------------------------------------------------------
    def train_step(self) -> Optional[float]:
        """Perform a single Double DQN gradient update if the buffer has at
        least BATCH_SIZE transitions. Returns the scalar loss value, or None
        if training was skipped.

        Target construction:
            a_next = argmax_a Q_policy(s', a)
            y      = r + gamma * Q_target(s', a_next) * (1 - done)
            loss   = MSE(Q_policy(s, a), y)

        Hidden states are reset to zero at every training call -- the spec's
        lightweight GRU is used only for a single step during inference, so
        stateful BPTT isn't required here.
        """
        if not self.buffer.can_sample(BATCH_SIZE):
            return None

        map_b, scl_b, act_b, rew_b, n_map_b, n_scl_b, done_b = self.buffer.sample(BATCH_SIZE)

        m  = torch.as_tensor(map_b,   dtype=torch.float32, device=self.device)
        s  = torch.as_tensor(scl_b,   dtype=torch.float32, device=self.device)
        a  = torch.as_tensor(act_b,   dtype=torch.int64,   device=self.device)
        r  = torch.as_tensor(rew_b,   dtype=torch.float32, device=self.device)
        nm = torch.as_tensor(n_map_b, dtype=torch.float32, device=self.device)
        ns = torch.as_tensor(n_scl_b, dtype=torch.float32, device=self.device)
        d  = torch.as_tensor(done_b,  dtype=torch.float32, device=self.device)

        # Q(s, a) under the policy net
        q_all, _ = self.policy(m, s, None)                       # [B, N]
        q_sa = q_all.gather(1, a.unsqueeze(1)).squeeze(1)        # [B]

        # Double-DQN target
        with torch.no_grad():
            q_next_policy, _ = self.policy(nm, ns, None)          # [B, N]
            a_next = q_next_policy.argmax(dim=1, keepdim=True)    # [B, 1]
            q_next_target, _ = self.target(nm, ns, None)          # [B, N]
            q_next = q_next_target.gather(1, a_next).squeeze(1)   # [B]
            y = r + GAMMA * q_next * (1.0 - d)

        loss = F.mse_loss(q_sa, y)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.global_step += 1
        if self.global_step % TARGET_SYNC_STEPS == 0:
            self.target.load_state_dict(self.policy.state_dict())

        return float(loss.item())

    # -----------------------------------------------------------
    # Checkpoints
    # -----------------------------------------------------------
    def save(self, path: str) -> None:
        """Persist full training state so learning resumes across runs.

        Saves the policy net, target net, optimizer state, and the counters
        that drive epsilon decay + target sync. The replay buffer is *not*
        serialised (it can be large and is easy to repopulate after a warmup).
        """
        import os as _os
        _os.makedirs(_os.path.dirname(_os.path.abspath(path)) or ".", exist_ok=True)
        torch.save(
            {
                "policy": self.policy.state_dict(),
                "target": self.target.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "global_step": int(self.global_step),
                "episode_count": int(self.episode_count),
            },
            path,
        )

    def load(self, path: str, map_location: Optional[str] = None) -> None:
        """Load a checkpoint. Accepts either the new dict format or the legacy
        bare-state_dict format so older saves keep working."""
        ckpt = torch.load(path, map_location=map_location or self.device)
        if isinstance(ckpt, dict) and "policy" in ckpt:
            self.policy.load_state_dict(ckpt["policy"])
            self.target.load_state_dict(ckpt.get("target", ckpt["policy"]))
            if "optimizer" in ckpt:
                try:
                    self.optimizer.load_state_dict(ckpt["optimizer"])
                except Exception:
                    pass
            self.global_step = int(ckpt.get("global_step", 0))
            self.episode_count = int(ckpt.get("episode_count", 0))
        else:
            self.policy.load_state_dict(ckpt)
            self.target.load_state_dict(ckpt)

    # -----------------------------------------------------------
    # GRU hidden helper
    # -----------------------------------------------------------
    def zero_hidden(self, batch_size: int = 1) -> torch.Tensor:
        return torch.zeros(1, batch_size, HIDDEN_DIM, device=self.device)
