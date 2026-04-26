# ==================== aco_controller.py ====================
"""
Ant Colony Optimisation navigation controller (Fan Yang style).

Per the spec:
    P_ij = (tau_j^ALPHA * eta_ijk^BETA) / sum(tau_j^ALPHA * eta_ijk^BETA)
    eta_ijk = heading_factor * distance_factor
        heading_factor: 0->1/4, 45->5/24, 90->1/6, 135->1/8, 180->1/12
        distance_factor: cardinal -> 1.0, diagonal -> 1.4
    ALPHA = 3.0, BETA = 5.0

After every move:
    delta = (1/(2*sqrt(2*pi))) * exp(-(Q/dist)^2 / 2), Q = 100
    tau_j = clamp(tau_j - delta, 0.1, 1.0)

This controller is pure navigation -- trap detection, DRL, macro execution,
and drone-drone separation are the responsibility of other modules.
"""
from __future__ import annotations

import math
import os
import random
from typing import Any, List, Optional, Tuple

import numpy as np

from map_manager import CELL_SIZE, GRID_W, GRID_H, CELL_OBSTACLE, CELL_UNKNOWN, CELL_FREE
from drone import SPEED

# ---------------------------------------------------------------
# ACO hyper-parameters (spec)
# ---------------------------------------------------------------
ALPHA: float = 3.0
BETA: float = 5.0
Q: float = 100.0                # Gaussian reduction scale (pixel units)

TAU_MIN: float = 0.1
TAU_MAX: float = 1.0

# Patch radius (in cells) over which the Gaussian pheromone reduction is
# applied around the drone's new position each step.
REDUCTION_PATCH_CELLS: int = 25     # ~100 px at CELL_SIZE=4

# ---------------------------------------------------------------
# Novelty / frontier bias (fuel-efficiency improvement)
#
# The vanilla ACO weight (tau^ALPHA * eta^BETA) treats CELL_UNKNOWN and
# CELL_FREE neighbours equally, so drones happily wander back over already-
# mapped territory -- pure wasted flight time. Multiplying the weight by
# NOVELTY_BONUS for unknown cells (and 1.0 for already-explored cells)
# strongly biases the next step toward frontiers, dramatically reducing
# revisit-distance and therefore fuel.
#
# Set environment variable HYBRID_ACO_BASELINE=1 to disable this bias and
# fall back to the original behaviour -- this is the "traditional ACO"
# baseline you compare against to demonstrate the hybrid system's energy
# savings.
# ---------------------------------------------------------------
NOVELTY_BONUS: float = 8.0

_BASELINE_FLAG = os.environ.get("HYBRID_ACO_BASELINE", "0").strip().lower()
USE_NOVELTY_BIAS: bool = _BASELINE_FLAG not in ("1", "true", "yes", "on")

# ---------------------------------------------------------------
# Direction table -- 8-connected, ordered by 45 deg increments so turn
# magnitude equals |di - dj| wrapped into [0, 4].
# ---------------------------------------------------------------
DIRECTIONS: List[Tuple[int, int]] = [
    ( 1,  0),   # 0   E
    ( 1,  1),   # 1   SE
    ( 0,  1),   # 2   S
    (-1,  1),   # 3   SW
    (-1,  0),   # 4   W
    (-1, -1),   # 5   NW
    ( 0, -1),   # 6   N
    ( 1, -1),   # 7   NE
]

_HEADING_TABLE: Tuple[float, ...] = (
    6.0 / 24.0,   # 0 deg    turn (same direction)
    5.0 / 24.0,   # 45 deg   turn
    4.0 / 24.0,   # 90 deg   turn   (= 1/6)
    3.0 / 24.0,   # 135 deg  turn
    2.0 / 24.0,   # 180 deg  turn (reverse)
)

_GAUSS_NORM: float = 1.0 / (2.0 * math.sqrt(2.0 * math.pi))


class ACOController:
    """Owns the pheromone field and produces per-drone navigation velocities."""

    def __init__(
        self,
        use_novelty_bias: Optional[bool] = None,
        novelty_bonus: float = NOVELTY_BONUS,
    ) -> None:
        # Pheromone grid shares shape with MapManager.grid; initialised to TAU_MAX.
        self.tau: np.ndarray = np.full((GRID_W, GRID_H), TAU_MAX, dtype=np.float32)
        # Resolve novelty config: explicit arg wins, otherwise env-var default
        self.use_novelty_bias: bool = USE_NOVELTY_BIAS if use_novelty_bias is None else bool(use_novelty_bias)
        self.novelty_bonus: float = float(novelty_bonus)

    @property
    def mode_label(self) -> str:
        """Short string identifying the controller mode for logging/diagnostics."""
        return "hybrid_novelty" if self.use_novelty_bias else "baseline_aco"

    # -----------------------------------------------------------
    # Public API
    # -----------------------------------------------------------
    def reset(self) -> None:
        self.tau.fill(TAU_MAX)

    def step_drone(self, drone: Any, map_manager: Any) -> None:
        """Choose a next direction for `drone` and set its velocity toward it.

        Steps:
            1. Enumerate the 8 neighbours; filter out OOB and known obstacles.
            2. Compute P_ij = tau_j^ALPHA * eta_ijk^BETA for each candidate.
            3. Sample via roulette wheel (falls back to argmax on ties).
            4. Set drone.vel toward the chosen neighbour's centre at SPEED.
            5. Apply the Gaussian pheromone reduction in a local patch.
        """
        gx, gy = drone.grid_cell()
        last_dir = self._infer_last_direction(drone.vel)

        candidates = self._build_candidates(gx, gy, map_manager.grid, last_dir)
        if not candidates:
            # Completely boxed in -- stop; the hybrid controller will handle it.
            drone.vel = np.array([0.0, 0.0])
            return

        chosen = self._sample(candidates)
        dir_idx, ngx, ngy, _p = chosen

        # Drive the drone toward the chosen neighbour centre at SPEED.
        target_px = ngx * CELL_SIZE + CELL_SIZE * 0.5
        target_py = ngy * CELL_SIZE + CELL_SIZE * 0.5
        dx = target_px - float(drone.pos[0])
        dy = target_py - float(drone.pos[1])
        norm = math.hypot(dx, dy)
        if norm > 1e-6:
            drone.vel = np.array([dx / norm * SPEED, dy / norm * SPEED])
        else:
            drone.vel = np.array([0.0, 0.0])

        drone.current_target = (target_px, target_py)

        # Deposit (reduce) pheromone around the drone's *current* position.
        self._apply_pheromone_reduction(drone.pos)

    # -----------------------------------------------------------
    # Internals
    # -----------------------------------------------------------
    @staticmethod
    def _infer_last_direction(vel: np.ndarray) -> Optional[int]:
        """Map a velocity vector to the nearest 45 deg direction index, or None
        if the drone is stationary (first step)."""
        if float(np.linalg.norm(vel)) < 1e-6:
            return None
        ang = math.atan2(float(vel[1]), float(vel[0]))     # [-pi, pi]
        sector = int(round(ang / (math.pi / 4))) % 8       # 0..7
        return sector

    @staticmethod
    def _heading_factor(last_dir: Optional[int], new_dir: int) -> float:
        """Return eta heading factor for the turn magnitude."""
        if last_dir is None:
            return _HEADING_TABLE[0]
        diff = abs(new_dir - last_dir) % 8
        turn_units = min(diff, 8 - diff)                   # 0..4
        return _HEADING_TABLE[turn_units]

    @staticmethod
    def _distance_factor(dir_idx: int) -> float:
        return 1.0 if dir_idx % 2 == 0 else 1.4

    def _build_candidates(
        self,
        gx: int,
        gy: int,
        ground: np.ndarray,
        last_dir: Optional[int],
    ) -> List[Tuple[int, int, int, float]]:
        """Build the list of admissible (dir_idx, ngx, ngy, weight) tuples.

        A neighbour is admissible iff it is in-bounds and not a known obstacle.
        The weight is the unnormalised ACO score tau^ALPHA * eta^BETA.
        """
        out: List[Tuple[int, int, int, float]] = []
        for d_idx, (dxg, dyg) in enumerate(DIRECTIONS):
            ngx, ngy = gx + dxg, gy + dyg
            if not (0 <= ngx < GRID_W and 0 <= ngy < GRID_H):
                continue
            cell = ground[ngx, ngy]
            if cell == CELL_OBSTACLE:
                continue
            tau_j = float(self.tau[ngx, ngy])
            eta = self._heading_factor(last_dir, d_idx) * self._distance_factor(d_idx)
            # Novelty bias: prefer unknown cells over already-explored free cells.
            # Disabled when running the baseline-ACO comparison.
            if self.use_novelty_bias and cell == CELL_UNKNOWN:
                novelty = self.novelty_bonus
            else:
                novelty = 1.0
            weight = (tau_j ** ALPHA) * (eta ** BETA) * novelty
            out.append((d_idx, ngx, ngy, weight))
        return out

    @staticmethod
    def _sample(
        candidates: List[Tuple[int, int, int, float]],
    ) -> Tuple[int, int, int, float]:
        """Roulette-wheel sample over non-negative weights; falls back to argmax."""
        total = sum(c[3] for c in candidates)
        if total <= 0.0:
            return max(candidates, key=lambda c: c[3])
        r = random.random() * total
        acc = 0.0
        for c in candidates:
            acc += c[3]
            if r <= acc:
                return c
        return candidates[-1]

    def _apply_pheromone_reduction(self, pos: np.ndarray) -> None:
        """Apply delta = (1/(2*sqrt(2*pi))) * exp(-(Q/dist)^2 / 2) over a local patch.

        The formula is implemented exactly as specified. Because (Q/dist)
        sits in the exponent numerator, cells very close to the drone receive
        effectively zero reduction while cells near the patch edge receive
        the largest reduction -- this is the literal reading of the spec.
        Clamping keeps tau in [TAU_MIN, TAU_MAX].
        """
        px, py = float(pos[0]), float(pos[1])
        gx, gy = int(px // CELL_SIZE), int(py // CELL_SIZE)
        r = REDUCTION_PATCH_CELLS

        x0, x1 = max(0, gx - r), min(GRID_W, gx + r + 1)
        y0, y1 = max(0, gy - r), min(GRID_H, gy + r + 1)
        if x1 <= x0 or y1 <= y0:
            return

        xs = (np.arange(x0, x1) * CELL_SIZE + CELL_SIZE * 0.5) - px
        ys = (np.arange(y0, y1) * CELL_SIZE + CELL_SIZE * 0.5) - py
        dx2 = xs[:, None] ** 2
        dy2 = ys[None, :] ** 2
        dist = np.sqrt(dx2 + dy2)

        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(dist > 0.0, Q / dist, np.inf)
            delta = _GAUSS_NORM * np.exp(-(ratio ** 2) * 0.5)
        delta = np.where(np.isfinite(delta), delta, 0.0).astype(np.float32)

        patch = self.tau[x0:x1, y0:y1]
        np.clip(patch - delta, TAU_MIN, TAU_MAX, out=patch)
