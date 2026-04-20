# ==================== trap_monitor.py ====================
"""
Trap Monitor -- STATE 2 of the hybrid FSM.

Runs every simulation step in parallel with ACO navigation. Detects the
classic ACO failure mode: the drone is stuck in a small region AND isn't
discovering new cells. When both signals co-occur for several ticks in a
row, the monitor flips drone.TRAPPED = True so the hybrid controller can
hand control to the DRL meta-controller.

Signals:
    var_low  = variance of last 30 positions < V_THRESHOLD
    cov_low  = new cells entered in last 15 steps < C_THRESHOLD
Counter:
    if var_low AND cov_low:  trap_counter += 1
    else:                    trap_counter = max(0, trap_counter - 1)
    TRAPPED = (trap_counter >= TRAP_TRIGGER)
"""
from __future__ import annotations

from typing import Any

import numpy as np

# ---------------------------------------------------------------
# Thresholds (spec-suggested values)
# ---------------------------------------------------------------
V_THRESHOLD: float = 200.0          # pixel^2 -- mean squared distance from centroid
C_THRESHOLD: int = 3                # new cells in COV_WINDOW_LEN steps
TRAP_TRIGGER: int = 5               # consecutive-confirmation ticks to declare TRAPPED

POS_HISTORY_LEN: int = 30
COV_WINDOW_LEN: int = 15


class TrapMonitor:
    """Stateless helper that reads/writes FSM fields on the Drone object."""

    def __init__(
        self,
        v_threshold: float = V_THRESHOLD,
        c_threshold: int = C_THRESHOLD,
        trap_trigger: int = TRAP_TRIGGER,
    ) -> None:
        self.v_threshold = float(v_threshold)
        self.c_threshold = int(c_threshold)
        self.trap_trigger = int(trap_trigger)

    # -----------------------------------------------------------
    # Per-step update
    # -----------------------------------------------------------
    def update(self, drone: Any, is_new_cell: bool) -> bool:
        """Push the drone's current position & coverage flag, recompute signals,
        update the hysteresis counter, and return the (possibly changed) TRAPPED
        flag. The hybrid controller should call this once per tick per drone,
        immediately after sense() and cell-visit registration.

        Args:
            drone: Drone instance with pos_history, coverage_window, trap_counter,
                   and TRAPPED attributes.
            is_new_cell: True iff the drone entered a previously unvisited cell
                         on this tick (derived from drone.new_cells_this_step > 0).
        Returns:
            drone.TRAPPED after this update.
        """
        drone.pos_history.append(np.array(drone.pos, dtype=float))
        drone.coverage_window.append(1 if is_new_cell else 0)

        var_low = self._variance_low(drone)
        cov_low = self._coverage_low(drone)

        if var_low and cov_low:
            drone.trap_counter += 1
        else:
            drone.trap_counter = max(0, drone.trap_counter - 1)

        drone.TRAPPED = (drone.trap_counter >= self.trap_trigger)
        return drone.TRAPPED

    # -----------------------------------------------------------
    # Signal computations
    # -----------------------------------------------------------
    def _variance_low(self, drone: Any) -> bool:
        """Return True iff position-scatter variance is below V_THRESHOLD.

        Defined as mean squared Euclidean distance from the centroid over the
        last POS_HISTORY_LEN positions. Requires the deque to be full so the
        window length is constant during comparisons.
        """
        hist = drone.pos_history
        if len(hist) < POS_HISTORY_LEN:
            return False
        arr = np.asarray(hist, dtype=float)                  # shape (N, 2)
        centroid = arr.mean(axis=0)
        diffs = arr - centroid
        variance = float((diffs ** 2).sum(axis=1).mean())     # mean((xi-mx)^2 + (yi-my)^2)
        return variance < self.v_threshold

    def _coverage_low(self, drone: Any) -> bool:
        """Return True iff fewer than C_THRESHOLD new cells were entered in the
        last COV_WINDOW_LEN ticks. Requires the window to be full."""
        win = drone.coverage_window
        if len(win) < COV_WINDOW_LEN:
            return False
        return sum(win) < self.c_threshold
