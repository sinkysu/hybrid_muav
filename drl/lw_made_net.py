# ==================== drl/lw_made_net.py ====================
"""
LightweightMADENet -- the per-drone Q-network used by the DRL meta-controller.

Architecture (matches spec exactly):
    Map encoder:
        Conv2d(4->8,  k=3, s=1) + LeakyReLU(0.1) -> [B, 8, 9, 9]
        Conv2d(8->16, k=3, s=2) + LeakyReLU(0.1) -> [B, 16, 4, 4]
        Flatten                                  -> [B, 256]
        Linear(256 -> 32) + LeakyReLU(0.1)

    Scalar encoder:
        Linear(3+N -> 16) + LeakyReLU(0.1)

    Fusion:
        concat([32, 16]) -> [B, 48]
        Linear(48 -> 32) + LeakyReLU(0.1)

    Recurrence:
        GRU(input_size=32, hidden_size=32, batch_first=True)

    Q-head:
        Linear(32 -> 32) + LeakyReLU(0.1)
        Linear(32 -> N)

forward(map_obs, scalar_obs, hidden) -> (q_values, hidden)
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------
# Architectural constants
# ---------------------------------------------------------------
MAP_CHANNELS: int = 4
MAP_SIZE: int = 11
LEAKY_SLOPE: float = 0.1
HIDDEN_DIM: int = 32
MAP_EMB_DIM: int = 32
SCALAR_EMB_DIM: int = 16
FUSION_DIM: int = MAP_EMB_DIM + SCALAR_EMB_DIM   # 48
DEFAULT_N_GOALS: int = 4
DEFAULT_SCALAR_IN: int = 3 + DEFAULT_N_GOALS     # pos_x, pos_y, explored_ratio + N distances


class LightweightMADENet(nn.Module):
    """Compact map + scalar + GRU Q-network for per-drone goal selection."""

    def __init__(
        self,
        n_goals: int = DEFAULT_N_GOALS,
        scalar_in: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.n_goals: int = int(n_goals)
        self.scalar_in: int = int(scalar_in) if scalar_in is not None else (3 + self.n_goals)

        # ---- Map encoder ----
        self.conv1 = nn.Conv2d(MAP_CHANNELS, 8, kernel_size=3, stride=1)   # 11 -> 9
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, stride=2)             # 9  -> 4
        self.map_fc = nn.Linear(16 * 4 * 4, MAP_EMB_DIM)

        # ---- Scalar encoder ----
        self.scalar_fc = nn.Linear(self.scalar_in, SCALAR_EMB_DIM)

        # ---- Fusion ----
        self.fuse_fc = nn.Linear(FUSION_DIM, HIDDEN_DIM)

        # ---- Recurrence ----
        self.gru = nn.GRU(
            input_size=HIDDEN_DIM,
            hidden_size=HIDDEN_DIM,
            num_layers=1,
            batch_first=True,
        )

        # ---- Q-head ----
        self.q_fc1 = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.q_fc2 = nn.Linear(HIDDEN_DIM, self.n_goals)

    # -----------------------------------------------------------
    # Forward pass
    # -----------------------------------------------------------
    def forward(
        self,
        map_obs: torch.Tensor,        # [B, 4, 11, 11]
        scalar_obs: torch.Tensor,     # [B, scalar_in]
        hidden: Optional[torch.Tensor] = None,   # [1, B, HIDDEN_DIM]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Q-values and the next GRU hidden state.

        The GRU expects a time-step dimension (seq_len=1 here because we run
        one inference per call). If `hidden` is None the GRU initialises it
        to zeros internally.
        """
        b = map_obs.shape[0]

        # Map encoder
        x = F.leaky_relu(self.conv1(map_obs), LEAKY_SLOPE)     # [B, 8, 9, 9]
        x = F.leaky_relu(self.conv2(x), LEAKY_SLOPE)           # [B, 16, 4, 4]
        x = x.reshape(b, -1)                                    # [B, 256]
        map_emb = F.leaky_relu(self.map_fc(x), LEAKY_SLOPE)    # [B, 32]

        # Scalar encoder
        scalar_emb = F.leaky_relu(self.scalar_fc(scalar_obs), LEAKY_SLOPE)  # [B, 16]

        # Fusion
        fused = torch.cat([map_emb, scalar_emb], dim=-1)        # [B, 48]
        fused = F.leaky_relu(self.fuse_fc(fused), LEAKY_SLOPE)  # [B, 32]

        # GRU (seq_len = 1)
        gru_in = fused.unsqueeze(1)                             # [B, 1, 32]
        gru_out, hidden = self.gru(gru_in, hidden)              # [B, 1, 32], [1, B, 32]
        z = gru_out.squeeze(1)                                  # [B, 32]

        # Q-head
        q = F.leaky_relu(self.q_fc1(z), LEAKY_SLOPE)
        q = self.q_fc2(q)                                       # [B, N]
        return q, hidden

    # -----------------------------------------------------------
    # Convenience
    # -----------------------------------------------------------
    def init_hidden(self, batch_size: int = 1, device: Optional[torch.device] = None) -> torch.Tensor:
        """Return a zeroed hidden state of shape [1, batch_size, HIDDEN_DIM]."""
        return torch.zeros(1, batch_size, HIDDEN_DIM, device=device)
