# ==================== run_logger.py ====================
"""
Per-run logger for hybrid-MUAV simulations.

Each call to `RunLogger.start(...)` marks the beginning of a new run (when
the user presses Start). `RunLogger.finish(...)` writes one JSON Lines record
to `logs/runs.jsonl` summarising what happened: duration, coverage, traps
triggered, macro outcomes, DRL training progress, etc.

The file is opened in append mode and fsynced after every write, so a run
whose process is killed mid-simulation still ends up with a record as long
as `finish()` was reached.

Record schema (one JSON object per line):
    run_id              UTC timestamp string, unique per run
    started_at          UTC ISO8601
    ended_at            UTC ISO8601
    duration_s          wall-clock seconds between start and finish
    num_drones          drones spawned for this run
    obstacle_seed       seed passed to obstacle_generator (may be null)
    obstacle_summary    dict returned by obstacle_generator.generate
    ticks               simulation ticks elapsed
    coverage_ratio      fraction of free cells at end of run
    traps_triggered     number of times any drone was flagged TRAPPED
    macros_started      DRL macro actions begun
    macros_reached      macros that reached their goal
    macros_timeout      macros that hit the step limit
    total_new_cells     new-cell discoveries summed over all drones
    drl_episodes_start  trainer.episode_count before this run
    drl_episodes_end    trainer.episode_count after this run
    drl_global_step     trainer.global_step after this run
    drl_epsilon_end     epsilon at end of run
    drl_avg_loss        mean of per-tick training losses (nan if no updates)
    drl_loss_count      number of gradient steps with a finite loss
    aco_mode            "hybrid_novelty" or "baseline_aco"
    total_distance_px   sum of |velocity| over every drone-tick (rough flight distance)
    total_energy        HOVER_COST_PER_DRONE_TICK * drone-ticks
                        + MOVE_COST_PER_PIXEL * total_distance_px
    energy_per_coverage total_energy / max(coverage_ratio, 1e-6) -- the headline
                        fuel-efficiency metric (lower is better)
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from map_manager import GRID_W, GRID_H, CELL_FREE


DEFAULT_LOG_DIR: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
DEFAULT_LOG_FILE: str = os.path.join(DEFAULT_LOG_DIR, "runs.jsonl")

# ---------------------------------------------------------------
# Simple drone-energy model
#
# Real quadrotors burn the bulk of their battery on hovering (rotor RPM
# fighting gravity), with a smaller marginal cost per metre of horizontal
# motion. We approximate this as a fixed per-tick "hover" charge plus a
# per-pixel "movement" charge. Absolute units are arbitrary -- only the
# ratio between baseline and hybrid runs matters for the comparison.
# ---------------------------------------------------------------
HOVER_COST_PER_DRONE_TICK: float = 1.0
MOVE_COST_PER_PIXEL: float = 0.5


class RunLogger:
    """Holds per-run counters and appends one JSONL row on finish()."""

    def __init__(self, log_path: str = DEFAULT_LOG_FILE) -> None:
        self.log_path: str = log_path
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

        self._active: bool = False
        self._start_dt: Optional[datetime] = None
        self._start_ticks: int = 0
        self._run_id: Optional[str] = None
        self._num_drones: int = 0
        self._obstacle_seed: Optional[int] = None
        self._obstacle_summary: Dict[str, Any] = {}
        self._drl_episodes_start: int = 0
        self._aco_mode: str = ""

        # Live counters updated by HybridController during the run
        self.ticks: int = 0
        self.traps_triggered: int = 0
        self.macros_started: int = 0
        self.macros_reached: int = 0
        self.macros_timeout: int = 0
        self.total_new_cells: int = 0
        self.loss_sum: float = 0.0
        self.loss_count: int = 0
        self.total_distance_px: float = 0.0
        self.total_energy: float = 0.0

    # -----------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------
    def start(
        self,
        num_drones: int,
        obstacle_seed: Optional[int],
        obstacle_summary: Dict[str, Any],
        drl_episodes_start: int,
        aco_mode: str = "",
    ) -> None:
        self._active = True
        self._start_dt = datetime.now(timezone.utc)
        self._run_id = self._start_dt.strftime("%Y%m%dT%H%M%SZ")
        self._num_drones = int(num_drones)
        self._obstacle_seed = obstacle_seed
        self._obstacle_summary = dict(obstacle_summary)
        self._drl_episodes_start = int(drl_episodes_start)
        self._aco_mode = str(aco_mode)

        self.ticks = 0
        self.traps_triggered = 0
        self.macros_started = 0
        self.macros_reached = 0
        self.macros_timeout = 0
        self.total_new_cells = 0
        self.loss_sum = 0.0
        self.loss_count = 0
        self.total_distance_px = 0.0
        self.total_energy = 0.0

    @property
    def active(self) -> bool:
        return self._active

    # -----------------------------------------------------------
    # Live counters (called from the hybrid controller)
    # -----------------------------------------------------------
    def on_tick(self, new_cells_delta: int, distance_delta_px: float = 0.0) -> None:
        if not self._active:
            return
        self.ticks += 1
        self.total_new_cells += int(new_cells_delta)
        self.total_distance_px += float(distance_delta_px)
        # Hover cost is per drone-tick; movement cost is per pixel travelled
        self.total_energy += (
            HOVER_COST_PER_DRONE_TICK * float(self._num_drones)
            + MOVE_COST_PER_PIXEL * float(distance_delta_px)
        )

    def on_trap(self) -> None:
        if self._active:
            self.traps_triggered += 1

    def on_macro_start(self) -> None:
        if self._active:
            self.macros_started += 1

    def on_macro_end(self, reached_goal: bool, timeout: bool) -> None:
        if not self._active:
            return
        if reached_goal:
            self.macros_reached += 1
        elif timeout:
            self.macros_timeout += 1

    def on_train_loss(self, loss: Optional[float]) -> None:
        if not self._active or loss is None:
            return
        if not math.isfinite(float(loss)):
            return
        self.loss_sum += float(loss)
        self.loss_count += 1

    # -----------------------------------------------------------
    # Finalise and persist
    # -----------------------------------------------------------
    def finish(
        self,
        map_manager: Any,
        drl_episodes_end: int,
        drl_global_step: int,
        drl_epsilon_end: float,
    ) -> Optional[Dict[str, Any]]:
        if not self._active:
            return None
        end_dt = datetime.now(timezone.utc)
        duration_s = (end_dt - self._start_dt).total_seconds() if self._start_dt else 0.0
        coverage_ratio = float((map_manager.grid == CELL_FREE).sum()) / float(GRID_W * GRID_H)

        avg_loss = (self.loss_sum / self.loss_count) if self.loss_count > 0 else float("nan")

        # Headline efficiency metric: energy spent per unit of map covered.
        # Lower is better. We clamp coverage to a tiny floor so a 0-coverage
        # run doesn't divide-by-zero and instead produces a (huge) finite number.
        energy_per_coverage = self.total_energy / max(coverage_ratio, 1e-6)
        distance_per_new_cell = (
            self.total_distance_px / float(self.total_new_cells)
            if self.total_new_cells > 0 else float("nan")
        )

        record: Dict[str, Any] = {
            "run_id": self._run_id,
            "started_at": self._start_dt.isoformat() if self._start_dt else None,
            "ended_at": end_dt.isoformat(),
            "duration_s": round(duration_s, 3),
            "num_drones": self._num_drones,
            "obstacle_seed": self._obstacle_seed,
            "obstacle_summary": self._obstacle_summary,
            "aco_mode": self._aco_mode,
            "ticks": self.ticks,
            "coverage_ratio": round(coverage_ratio, 5),
            "traps_triggered": self.traps_triggered,
            "macros_started": self.macros_started,
            "macros_reached": self.macros_reached,
            "macros_timeout": self.macros_timeout,
            "total_new_cells": self.total_new_cells,
            "total_distance_px": round(self.total_distance_px, 2),
            "total_energy": round(self.total_energy, 3),
            "energy_per_coverage": round(energy_per_coverage, 3),
            "distance_per_new_cell": (
                None if math.isnan(distance_per_new_cell) else round(distance_per_new_cell, 4)
            ),
            "drl_episodes_start": self._drl_episodes_start,
            "drl_episodes_end": int(drl_episodes_end),
            "drl_global_step": int(drl_global_step),
            "drl_epsilon_end": round(float(drl_epsilon_end), 4),
            "drl_avg_loss": None if math.isnan(avg_loss) else round(avg_loss, 6),
            "drl_loss_count": self.loss_count,
        }

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass

        self._active = False
        return record
