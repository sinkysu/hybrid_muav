# ==================== drl/drl_controller.py ====================
"""
DRLController -- STATE 3 of the hybrid FSM.

When TrapMonitor flags drone.TRAPPED, the hybrid controller pauses ACO and
calls this module to pick a macro-action goal. Responsibilities:

    build_observation(drone, map_manager)
        -> (map_obs[4,11,11], scalar_obs[3+N], goal_candidates[N])

    select_goal(drone, map_manager)
        -> (macro_goal_xy, action_idx, map_obs, scalar_obs)

    compute_reward(drone, prev_new_cells, reached_goal, timeout)
        -> float  (instantaneous reward for a macro step or its termination)

The controller owns a DQNTrainer instance (policy + target net + replay
buffer). The hybrid controller decides *when* to push transitions and call
trainer.train_step().
"""
from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple

import numpy as np
import torch

from map_manager import (
    CELL_SIZE, GRID_W, GRID_H,
    SCREEN_WIDTH, MAP_HEIGHT,
    CELL_FREE, CELL_OBSTACLE,
)
from drl.lw_made_net import MAP_SIZE
from drl.trainer import DQNTrainer

# ---------------------------------------------------------------
# Controller-scoped constants
# ---------------------------------------------------------------
N_GOALS: int = 4
HALF_WIN: int = MAP_SIZE // 2                 # 5

# Map diagonal used to normalise distances into ~[0, 1]
_MAP_DIAG_PX: float = float(math.hypot(SCREEN_WIDTH, MAP_HEIGHT))

# Reward shaping (spec leaves these open; sensible defaults below)
REWARD_PER_NEW_CELL: float = 0.1
REWARD_GOAL_REACHED: float = 1.0
REWARD_TIMEOUT: float = -0.5
REWARD_STEP_PENALTY: float = -0.01


class DRLController:
    """Owns the LightweightMADENet (via DQNTrainer) and goal-selection logic."""

    def __init__(
        self,
        n_goals: int = N_GOALS,
        device: Optional[torch.device] = None,
    ) -> None:
        self.n_goals: int = int(n_goals)
        self.trainer: DQNTrainer = DQNTrainer(
            n_goals=self.n_goals,
            scalar_in=3 + self.n_goals,
            device=device,
        )

    # =================================================================
    # OBSERVATION BUILDER
    # =================================================================
    def build_observation(
        self,
        drone: Any,
        map_manager: Any,
    ) -> Tuple[np.ndarray, np.ndarray, List[Tuple[float, float]]]:
        """Construct the 4-channel local map + scalar vector + N goal points.

        Channels (all binary float32):
            ch0 -- explored (CELL_FREE within the 11x11 window)
            ch1 -- obstacle (CELL_OBSTACLE within the 11x11 window)
            ch2 -- self position (1.0 at the window centre, else 0)
            ch3 -- frontier goals (1.0 at any chosen candidate goal inside window)

        Scalar vector (length 3 + N):
            [pos_x_norm, pos_y_norm, explored_ratio, d1_norm, ..., dN_norm]

        If fewer than N frontiers exist, the goal list is padded with the
        drone's current position so `select_goal` still has N valid actions.
        """
        grid = map_manager.grid
        gx, gy = drone.grid_cell()

        # --- Select N candidate goals from global frontier list ---
        goal_xy = self._pick_goals(drone, map_manager)

        # --- Build 4 x 11 x 11 map window centred on the drone ---
        map_obs = np.zeros((4, MAP_SIZE, MAP_SIZE), dtype=np.float32)

        # Compute window bounds in grid space and clip to map
        wx0, wy0 = gx - HALF_WIN, gy - HALF_WIN
        for lx in range(MAP_SIZE):
            for ly in range(MAP_SIZE):
                wx, wy = wx0 + lx, wy0 + ly
                if 0 <= wx < GRID_W and 0 <= wy < GRID_H:
                    cell = grid[wx, wy]
                    if cell == CELL_FREE:
                        map_obs[0, lx, ly] = 1.0
                    elif cell == CELL_OBSTACLE:
                        map_obs[1, lx, ly] = 1.0

        # ch2 -- self at centre
        map_obs[2, HALF_WIN, HALF_WIN] = 1.0

        # ch3 -- mark any goal that falls inside the 11x11 window
        for (tx, ty) in goal_xy:
            tgx, tgy = int(tx // CELL_SIZE), int(ty // CELL_SIZE)
            lx, ly = tgx - wx0, tgy - wy0
            if 0 <= lx < MAP_SIZE and 0 <= ly < MAP_SIZE:
                map_obs[3, lx, ly] = 1.0

        # --- Scalar vector ---
        px, py = float(drone.pos[0]), float(drone.pos[1])
        explored_ratio = float((grid == CELL_FREE).sum()) / float(GRID_W * GRID_H)
        scalar_parts: List[float] = [
            px / float(SCREEN_WIDTH),
            py / float(MAP_HEIGHT),
            explored_ratio,
        ]
        for (tx, ty) in goal_xy:
            d = math.hypot(tx - px, ty - py) / _MAP_DIAG_PX
            scalar_parts.append(float(d))
        scalar_obs = np.asarray(scalar_parts, dtype=np.float32)

        return map_obs, scalar_obs, goal_xy

    # =================================================================
    # GOAL CANDIDATE SELECTION
    # =================================================================
    def _pick_goals(
        self,
        drone: Any,
        map_manager: Any,
    ) -> List[Tuple[float, float]]:
        """Choose up to N frontier-based goal candidates.

        Strategy: take every frontier pixel from MapManager.get_frontiers(),
        compute Euclidean distance from the drone, and pick N evenly spaced
        samples across the sorted distance list so candidates span both near
        and far frontiers (prevents all 4 goals collapsing to the same cluster).
        Pads with the drone's current position if we run out of frontiers.
        """
        px, py = float(drone.pos[0]), float(drone.pos[1])
        frontiers = map_manager.get_frontiers()

        if not frontiers:
            return [(px, py)] * self.n_goals

        # Sort by distance from drone (ascending)
        sorted_front = sorted(
            frontiers,
            key=lambda p: (p[0] - px) ** 2 + (p[1] - py) ** 2,
        )

        # Pick n evenly-spaced indices across the sorted list
        n_avail = len(sorted_front)
        if n_avail <= self.n_goals:
            picks = sorted_front[:]
        else:
            step = n_avail / float(self.n_goals)
            picks = [sorted_front[int(i * step)] for i in range(self.n_goals)]

        # Cast to float tuples (pixel centres, not grid indices)
        out: List[Tuple[float, float]] = [
            (float(p[0]) + CELL_SIZE * 0.5, float(p[1]) + CELL_SIZE * 0.5) for p in picks
        ]
        while len(out) < self.n_goals:
            out.append((px, py))
        return out[: self.n_goals]

    # =================================================================
    # GOAL SELECTION (epsilon-greedy over Q-values)
    # =================================================================
    def select_goal(
        self,
        drone: Any,
        map_manager: Any,
        epsilon: Optional[float] = None,
    ) -> Tuple[Tuple[float, float], int, np.ndarray, np.ndarray, List[Tuple[float, float]]]:
        """Pick a macro-action goal for the trapped drone.

        Returns:
            goal_xy    -- (x, y) pixel target chosen by the policy
            action_idx -- index in [0, n_goals)
            map_obs    -- observation tensor (stored by caller for replay)
            scalar_obs -- observation tensor (stored by caller for replay)
            goal_list  -- all N candidates (useful for debugging / rendering)
        """
        map_obs, scalar_obs, goal_list = self.build_observation(drone, map_manager)

        action_idx, _q, next_hidden = self.trainer.act(
            map_obs=map_obs,
            scalar_obs=scalar_obs,
            hidden=drone.hidden_state,
            epsilon=epsilon,
        )
        drone.hidden_state = next_hidden    # preserve GRU state within this macro
        goal_xy = goal_list[action_idx]
        return goal_xy, int(action_idx), map_obs, scalar_obs, goal_list

    # =================================================================
    # REWARD
    # =================================================================
    @staticmethod
    def compute_reward(
        new_cells_this_step: int,
        reached_goal: bool,
        timeout: bool,
    ) -> float:
        """Shape: small positive per new cell + terminal bonus/penalty.

        Called once per macro tick by the hybrid controller; the caller sums
        these into a scalar episodic reward before pushing to the buffer.
        """
        r = REWARD_STEP_PENALTY + REWARD_PER_NEW_CELL * float(new_cells_this_step)
        if reached_goal:
            r += REWARD_GOAL_REACHED
        elif timeout:
            r += REWARD_TIMEOUT
        return float(r)
