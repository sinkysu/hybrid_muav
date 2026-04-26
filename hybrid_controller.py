# ==================== hybrid_controller.py ====================
"""
HybridController -- orchestrator for the 5-state FSM described in the spec.

Per-tick flow for each drone (see STATE_* constants in drone.py):

    STATE_ACO      -> ACO picks next direction, sets drone.vel.
                      Monitor (STATE 2) always runs silently afterwards.
                      If TRAPPED is raised -> transition to STATE_DRL.
    STATE_DRL      -> one-shot: run LightweightMADENet, pick macro goal,
                      snapshot observation, transition to STATE_MACRO.
    STATE_MACRO    -> fly straight toward macro_target with basic repulsion.
                      Accumulate macro reward each tick.
                      Terminate when close enough OR macro_steps >= 15.
    STATE_RESET    -> push experience (if TRAIN_MODE), reset FSM, back to ACO.

TRAIN_MODE toggles experience collection and gradient updates; inference-only
deployment uses the same code path with TRAIN_MODE = False.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from map_manager import CELL_SIZE, GRID_W, GRID_H, CELL_OBSTACLE
from drone import (
    Drone, SPEED, REPULSION_RADIUS,
    STATE_ACO, STATE_DRL, STATE_MACRO, STATE_RESET,
)
from aco_controller import ACOController
from trap_monitor import TrapMonitor
from drl.drl_controller import DRLController
from drl.replay_buffer import Transition

# ---------------------------------------------------------------
# Hybrid-level constants
# ---------------------------------------------------------------
TRAIN_MODE: bool = True                      # flip to False for deployment-only
MACRO_STEP_LIMIT: int = 15
MACRO_REACH_PX: float = float(CELL_SIZE)     # "< 1 cell" termination distance
TRAIN_EVERY_N_STEPS: int = 4                 # gradient steps per sim tick (while training)

# ---------------------------------------------------------------
# Checkpoint location -- persists DRL learning across simulation runs
# ---------------------------------------------------------------
CHECKPOINT_DIR: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
CHECKPOINT_PATH: str = os.path.join(CHECKPOINT_DIR, "drl_policy.pt")


@dataclass
class _PendingExperience:
    """Scratch state for an in-flight macro episode (one per trapped drone)."""
    map_obs: np.ndarray
    scalar_obs: np.ndarray
    action: int
    reward_sum: float = 0.0
    steps: int = 0
    goal_xy: Tuple[float, float] = field(default=(0.0, 0.0))


class HybridController:
    """Drives the 5-state FSM for every drone in the swarm."""

    def __init__(
        self,
        train_mode: bool = TRAIN_MODE,
        checkpoint_path: str = CHECKPOINT_PATH,
        run_logger: Any = None,
    ) -> None:
        self.aco: ACOController = ACOController()
        self.trap_monitor: TrapMonitor = TrapMonitor()
        self.drl: DRLController = DRLController()
        self.train_mode: bool = bool(train_mode)
        self.checkpoint_path: str = checkpoint_path
        self.run_logger = run_logger      # optional RunLogger (or None)

        # Per-drone pending experience (keyed by drone.id)
        self._pending: Dict[int, _PendingExperience] = {}

        # Per-drone "was TRAPPED last tick?" flag for rising-edge trap counting
        self._was_trapped: Dict[int, bool] = {}

        # Load prior learning if a checkpoint exists (persistent training)
        if os.path.isfile(self.checkpoint_path):
            try:
                self.drl.trainer.load(self.checkpoint_path)
                print(f"[HybridController] Loaded DRL checkpoint from {self.checkpoint_path} "
                      f"(episodes={self.drl.trainer.episode_count}, "
                      f"global_step={self.drl.trainer.global_step})")
            except Exception as e:
                print(f"[HybridController] Failed to load checkpoint ({e}); starting fresh.")

    # -----------------------------------------------------------
    # Checkpoint helper -- called from SimulationManager on end-of-run
    # -----------------------------------------------------------
    def save_checkpoint(self) -> None:
        try:
            self.drl.trainer.save(self.checkpoint_path)
            print(f"[HybridController] Saved DRL checkpoint to {self.checkpoint_path} "
                  f"(episodes={self.drl.trainer.episode_count}, "
                  f"global_step={self.drl.trainer.global_step})")
        except Exception as e:
            print(f"[HybridController] Failed to save checkpoint: {e}")

    # =================================================================
    # Simulation hook -- one call per pygame tick
    # =================================================================
    def step(self, drones: List[Drone], map_manager: Any) -> None:
        """Advance every drone through one FSM tick.

        Order of operations per drone:
            1. sense() -- updates local map + global render grid
            2. track new-cell visitation
            3. FSM dispatch (sets drone.vel)
            4. update() -- integrate velocity into position

        Drone-drone separation is intentionally NOT performed here; it remains
        the responsibility of SimulationManager._resolve_drone_collisions().
        """
        tick_new_cells = 0
        tick_distance_px = 0.0
        for drone in drones:
            # --- 1. Sensing
            drone.sense()

            # --- 2. Cell-visit bookkeeping (coverage delta signal)
            drone.new_cells_this_step = 0
            drone.register_cell_visit()
            is_new = drone.new_cells_this_step > 0
            tick_new_cells += drone.new_cells_this_step

            # --- 3. FSM dispatch
            if drone.state == STATE_ACO:
                self._tick_aco(drone, map_manager, is_new)
            elif drone.state == STATE_DRL:
                self._tick_drl(drone, map_manager)
                self._tick_macro(drone, map_manager, is_new)   # first macro step same tick
            elif drone.state == STATE_MACRO:
                self._tick_macro(drone, map_manager, is_new)
            elif drone.state == STATE_RESET:
                self._tick_reset(drone, map_manager)

            # --- 4. Physics integration (snapshot pos to measure true displacement)
            prev = np.array(drone.pos, dtype=float)
            drone.update()
            tick_distance_px += float(np.linalg.norm(drone.pos - prev))

        # --- 5. Periodic training (shared across all drones)
        if self.train_mode:
            for _ in range(TRAIN_EVERY_N_STEPS):
                loss = self.drl.trainer.train_step()
                if self.run_logger is not None:
                    self.run_logger.on_train_loss(loss)

        # --- 6. Per-tick log bookkeeping (coverage delta + flight distance)
        if self.run_logger is not None:
            self.run_logger.on_tick(tick_new_cells, tick_distance_px)

    # =================================================================
    # STATE 1 + 2 -- ACO + silent monitor
    # =================================================================
    def _tick_aco(self, drone: Drone, map_manager: Any, is_new_cell: bool) -> None:
        """Run ACO navigation then silently update the trap monitor.

        If TRAPPED flips True the drone is pushed into STATE_DRL immediately;
        the caller (step) will finish the tick by integrating drone.vel, which
        was just written by ACO -- giving one last ACO step before the macro.
        """
        self.aco.step_drone(drone, map_manager)
        trapped = self.trap_monitor.update(drone, is_new_cell)
        # Rising-edge trap count for the logger (don't double-count consecutive ticks)
        if trapped and not self._was_trapped.get(drone.id, False):
            if self.run_logger is not None:
                self.run_logger.on_trap()
        self._was_trapped[drone.id] = bool(trapped)
        if trapped:
            drone.state = STATE_DRL

    # =================================================================
    # STATE 3 -- DRL meta-controller (single tick, transitions to MACRO)
    # =================================================================
    def _tick_drl(self, drone: Drone, map_manager: Any) -> None:
        """Query LightweightMADENet for a macro goal and stash a pending exp."""
        goal_xy, action_idx, map_obs, scalar_obs, _goals = self.drl.select_goal(
            drone=drone, map_manager=map_manager,
        )
        drone.macro_target = goal_xy
        drone.macro_steps = 0
        drone.state = STATE_MACRO

        if self.run_logger is not None:
            self.run_logger.on_macro_start()

        if self.train_mode:
            self._pending[drone.id] = _PendingExperience(
                map_obs=map_obs,
                scalar_obs=scalar_obs,
                action=action_idx,
                goal_xy=goal_xy,
            )

    # =================================================================
    # STATE 4 -- macro execution: straight-line + basic repulsion
    # =================================================================
    def _tick_macro(self, drone: Drone, map_manager: Any, is_new_cell: bool) -> None:
        """Drive the drone toward drone.macro_target and check termination.

        Velocity = unit vector toward goal * SPEED + local obstacle repulsion.
        Pheromone is intentionally ignored here per the spec. Terminates when
        the drone is within MACRO_REACH_PX of the goal or exceeds MACRO_STEP_LIMIT.
        """
        if drone.macro_target is None:
            drone.state = STATE_RESET
            return

        px, py = float(drone.pos[0]), float(drone.pos[1])
        tx, ty = drone.macro_target
        dx, dy = tx - px, ty - py
        dist = math.hypot(dx, dy)

        if dist < MACRO_REACH_PX:
            self._finalize_macro(drone, reached_goal=True, timeout=False,
                                 map_manager=map_manager, is_new_cell=is_new_cell)
            return

        # Attractive term toward goal
        attr = np.array([dx / dist * SPEED, dy / dist * SPEED], dtype=float)

        # Basic local obstacle repulsion (same pattern as original APF)
        repl = self._local_repulsion(drone, map_manager)

        vel = attr + repl
        spd = float(np.linalg.norm(vel))
        if spd > SPEED:
            vel = vel / spd * SPEED
        drone.vel = vel

        drone.macro_steps += 1

        # Reward accumulation + timeout check
        if self.train_mode and drone.id in self._pending:
            pending = self._pending[drone.id]
            pending.reward_sum += self.drl.compute_reward(
                new_cells_this_step=drone.new_cells_this_step,
                reached_goal=False,
                timeout=False,
            )
            pending.steps += 1

        if drone.macro_steps >= MACRO_STEP_LIMIT:
            self._finalize_macro(drone, reached_goal=False, timeout=True,
                                 map_manager=map_manager, is_new_cell=is_new_cell)

    def _local_repulsion(self, drone: Drone, map_manager: Any) -> np.ndarray:
        """Obstacle-only repulsive force inside a REPULSION_RADIUS patch."""
        px, py = float(drone.pos[0]), float(drone.pos[1])
        ground = map_manager.grid
        gx, gy = drone.grid_cell()
        rcells = max(1, REPULSION_RADIUS // CELL_SIZE)

        x_lo, x_hi = max(0, gx - rcells), min(GRID_W, gx + rcells + 1)
        y_lo, y_hi = max(0, gy - rcells), min(GRID_H, gy + rcells + 1)
        patch = ground[x_lo:x_hi, y_lo:y_hi]
        obs = np.argwhere(patch == CELL_OBSTACLE)

        repl = np.zeros(2, dtype=float)
        for oi, oj in obs:
            opx = (x_lo + int(oi)) * CELL_SIZE + CELL_SIZE * 0.5
            opy = (y_lo + int(oj)) * CELL_SIZE + CELL_SIZE * 0.5
            diff = np.array([px - opx, py - opy], dtype=float)
            d = float(np.linalg.norm(diff))
            if 1e-6 < d < float(REPULSION_RADIUS):
                repl += (diff / d) * (80.0 / (d * d))
        return repl

    def _finalize_macro(
        self,
        drone: Drone,
        reached_goal: bool,
        timeout: bool,
        map_manager: Any,
        is_new_cell: bool,
    ) -> None:
        """Add terminal reward, push transition (if training), transition to RESET."""
        if self.train_mode and drone.id in self._pending:
            pending = self._pending[drone.id]
            pending.reward_sum += self.drl.compute_reward(
                new_cells_this_step=drone.new_cells_this_step,
                reached_goal=reached_goal,
                timeout=timeout,
            )
            # Build s' observation at termination
            next_map, next_scalar, _ = self.drl.build_observation(drone, map_manager)
            self.drl.trainer.push(
                Transition(
                    map_obs=pending.map_obs,
                    scalar_obs=pending.scalar_obs,
                    action=pending.action,
                    reward=float(pending.reward_sum),
                    next_map_obs=next_map,
                    next_scalar_obs=next_scalar,
                    done=True,
                )
            )
            self.drl.trainer.on_episode_end()
            del self._pending[drone.id]

        if self.run_logger is not None:
            self.run_logger.on_macro_end(reached_goal=reached_goal, timeout=timeout)

        drone.state = STATE_RESET

    # =================================================================
    # STATE 5 -- reset and return to ACO
    # =================================================================
    def _tick_reset(self, drone: Drone, map_manager: Any) -> None:
        """Clear FSM histories; ACOController is stateless per-drone so nothing
        else needs resetting. Drone returns to STATE_ACO next tick via reset_fsm()."""
        drone.reset_fsm()
        # reset_fsm() already sets drone.state = STATE_ACO

    # =================================================================
    # External hooks (used by SimulationManager on Reset button)
    # =================================================================
    def reset(self, drones: List[Drone]) -> None:
        """Full reset: clear pheromone field and drop all pending experiences."""
        self.aco.reset()
        self._pending.clear()
        self._was_trapped.clear()
        for d in drones:
            d.reset_fsm()
