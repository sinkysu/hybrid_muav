# ==================== drone.py ====================
"""
Drone class for the 2D multi-UAV exploration simulation.

Visuals (draw method) and physics primitives (sense, update) are preserved
byte-for-byte from the original monolithic algoA.py. The old plan() method
is intentionally removed -- its responsibilities now live in the controllers
(ACO, TrapMonitor, DRL) orchestrated by HybridController.

This class adds the five-state machine bookkeeping fields required by the
hybrid controller:
    state, trap_counter, TRAPPED, pos_history, coverage_window,
    hidden_state, macro_target, macro_steps, new_cells_this_step, visited_set.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Deque, Optional, Set, Tuple

import numpy as np
import pygame

from map_manager import (
    CELL_SIZE, GRID_W, GRID_H, MAP_HEIGHT, SCREEN_WIDTH,
    CELL_FREE, CELL_OBSTACLE,
)

# ---------------------------------------------------------------
# Drone-scoped constants (originally at top of algoA.py)
# ---------------------------------------------------------------
SENSOR_RANGE: int = 60                  # Visual coverage circle radius (px)
SPEED: float = 4.0
REPULSION_RADIUS: int = 50              # Legacy APF radius (kept for macro-exec avoidance)
DRONE_BODY_RADIUS: int = 12
MIN_DRONE_SEPARATION: int = DRONE_BODY_RADIUS * 2

LIDAR_RAYS: int = 48                    # Not directly used here (preserved for parity)
RAY_STEP: int = max(1, CELL_SIZE // 2)

# ---------------------------------------------------------------
# FSM state labels (the "5-state machine")
# ---------------------------------------------------------------
STATE_ACO: str = "ACO"         # (1) default ACO navigation
STATE_MONITOR: str = "MONITOR" # (2) trap-monitor -- runs every step silently alongside ACO
STATE_DRL: str = "DRL"         # (3) DRL meta-controller picks a macro goal (single tick)
STATE_MACRO: str = "MACRO"     # (4) fly toward DRL-chosen goal
STATE_RESET: str = "RESET"     # (5) clear histories, return to STATE_ACO

# ---------------------------------------------------------------
# Legacy state labels (kept so existing UI/state checks won't KeyError)
# ---------------------------------------------------------------
STATE_EXPLORER: str = "EXPLORER"
STATE_COLLECTOR: str = "COLLECTOR"

# ---------------------------------------------------------------
# FSM buffer sizes (mirror TrapMonitor -- duplicated intentionally so
# both modules declare their own hard invariants on the drone's deques)
# ---------------------------------------------------------------
POS_HISTORY_LEN: int = 30
COV_WINDOW_LEN: int = 15


class Drone:
    """Single UAV: holds sensor data, FSM state, and rendering info."""

    def __init__(
        self,
        id: int,
        start_x: float,
        start_y: float,
        global_map: Any,                          # MapManager (forward ref to avoid cycle)
        color_pair: Tuple[Tuple[int, int, int], Tuple[int, int, int, int]],
    ) -> None:
        # --- identity / kinematics ---
        self.id: int = id
        self.pos: np.ndarray = np.array([start_x, start_y], dtype=float)
        self.vel: np.ndarray = np.array([0.0, 0.0])
        self.angle: float = 0.0
        self.map = global_map                     # reference to shared MapManager

        # --- visuals ---
        self.body_color: Tuple[int, int, int] = color_pair[0]
        self.coverage_color: Tuple[int, int, int, int] = color_pair[1]

        # --- sensing / per-drone map (values: -1=UNKNOWN, 0=FREE, 1=OBSTACLE) ---
        self.local_2D_map: np.ndarray = np.full((GRID_W, GRID_H), -1, dtype=np.int8)
        self.current_target: Optional[Tuple[float, float]] = None
        self.target: Optional[Tuple[float, float]] = None
        self.WIFI_RANGE: int = 150
        self.SENSOR_RANGE: int = 40               # ray-cast range (distinct from visual 60)

        # -----------------------------------------------------------
        # Hybrid FSM fields (STRICT REQ #5 -- visited_set on drone)
        # -----------------------------------------------------------
        self.state: str = STATE_ACO
        self.trap_counter: int = 0
        self.TRAPPED: bool = False

        self.pos_history: Deque[np.ndarray] = deque(maxlen=POS_HISTORY_LEN)
        self.coverage_window: Deque[int] = deque(maxlen=COV_WINDOW_LEN)
        self.visited_set: Set[Tuple[int, int]] = set()
        self.new_cells_this_step: int = 0         # cells entered this tick that were not in visited_set

        # DRL bookkeeping
        self.hidden_state: Any = None             # torch.Tensor once DRLController touches it
        self.macro_target: Optional[Tuple[float, float]] = None
        self.macro_steps: int = 0

    # =================================================================
    # RENDERING -- copied verbatim from original algoA.py (DO NOT EDIT)
    # =================================================================
    def draw(self, screen: pygame.Surface) -> None:
        """Draw X-shaped quadrotor drone (visuals must remain pixel-identical)."""
        x, y = int(self.pos[0]), int(self.pos[1])

        # Draw coverage area (transparent circle)
        coverage_surface = pygame.Surface((SENSOR_RANGE * 2, SENSOR_RANGE * 2), pygame.SRCALPHA)
        pygame.draw.circle(coverage_surface, self.coverage_color,
                           (SENSOR_RANGE, SENSOR_RANGE), SENSOR_RANGE)
        screen.blit(coverage_surface, (x - SENSOR_RANGE, y - SENSOR_RANGE))

        # Draw sensor range outline
        pygame.draw.circle(screen, self.body_color, (x, y), SENSOR_RANGE, 1)

        # Draw X-shaped drone body
        arm_length = 7
        rotor_radius = 3
        center_radius = 4

        arms = [
            (math.cos(math.pi / 4),     math.sin(math.pi / 4)),      # Top-right
            (math.cos(3 * math.pi / 4), math.sin(3 * math.pi / 4)),  # Top-left
            (math.cos(5 * math.pi / 4), math.sin(5 * math.pi / 4)),  # Bottom-left
            (math.cos(7 * math.pi / 4), math.sin(7 * math.pi / 4)),  # Bottom-right
        ]

        for dx, dy in arms:
            end_x = x + dx * arm_length
            end_y = y + dy * arm_length
            pygame.draw.line(screen, (50, 50, 50), (x, y), (end_x, end_y), 4)
            pygame.draw.circle(screen, (30, 30, 30), (int(end_x), int(end_y)), rotor_radius)
            pygame.draw.circle(screen, (100, 100, 100), (int(end_x), int(end_y)), rotor_radius - 2)

        # Draw center body
        pygame.draw.circle(screen, self.body_color, (x, y), center_radius)
        pygame.draw.circle(screen, (0, 0, 0), (x, y), center_radius, 2)

        # Draw direction indicator
        if np.linalg.norm(self.vel) > 0.1:
            angle = math.atan2(self.vel[1], self.vel[0])
            indicator_x = x + math.cos(angle) * (center_radius - 2)
            indicator_y = y + math.sin(angle) * (center_radius - 2)
            pygame.draw.circle(screen, (255, 255, 255), (int(indicator_x), int(indicator_y)), 2)

    # =================================================================
    # SENSING -- 360 deg raycast LiDAR, projects discoveries to global grid
    # =================================================================
    def sense(self) -> None:
        """Update the drone's local map via 72-direction raycasting and
        promote newly discovered free cells into the shared global grid."""
        px, py = float(self.pos[0]), float(self.pos[1])
        ground = self.map.grid
        lm = self.local_2D_map

        # Cast rays in a flat 360 deg circle (5 deg step)
        for deg in range(0, 360, 5):
            angle = math.radians(deg)
            ca, sa = math.cos(angle), math.sin(angle)
            for r in range(0, int(self.SENSOR_RANGE), RAY_STEP):
                rx = px + ca * r
                ry = py + sa * r
                gx, gy = int(rx // CELL_SIZE), int(ry // CELL_SIZE)
                if not (0 <= gx < GRID_W and 0 <= gy < GRID_H):
                    break
                if ground[gx, gy] == CELL_OBSTACLE:
                    lm[gx, gy] = 1
                    break
                lm[gx, gy] = 0

        # Project newly discovered free cells to the global render grid
        newly_free = (lm == 0) & (ground == 0)
        ground[newly_free] = CELL_FREE

    # =================================================================
    # PHYSICS -- simple Euler integration + hard map bounds
    # =================================================================
    def update(self) -> None:
        """Advance position by current velocity and clamp into the map area."""
        self.pos += self.vel
        self.pos[0] = np.clip(self.pos[0], DRONE_BODY_RADIUS, SCREEN_WIDTH - DRONE_BODY_RADIUS)
        self.pos[1] = np.clip(self.pos[1], DRONE_BODY_RADIUS, MAP_HEIGHT - DRONE_BODY_RADIUS)

    # =================================================================
    # FSM helpers
    # =================================================================
    def grid_cell(self) -> Tuple[int, int]:
        """Return the drone's current (gx, gy) grid index."""
        return int(self.pos[0] // CELL_SIZE), int(self.pos[1] // CELL_SIZE)

    def register_cell_visit(self) -> bool:
        """Mark the current cell visited; return True if it was newly entered.

        Also increments `new_cells_this_step` (which the hybrid controller
        resets to zero at the start of each tick, before calling sense()).
        """
        cell = self.grid_cell()
        if cell in self.visited_set:
            return False
        self.visited_set.add(cell)
        self.new_cells_this_step += 1
        return True

    def reset_fsm(self) -> None:
        """STATE 5 -- clear histories and drop out of TRAPPED.

        Called when a macro action terminates or when the hybrid controller
        wants to force the drone back to pure ACO navigation.
        """
        self.pos_history.clear()
        self.coverage_window.clear()
        self.trap_counter = 0
        self.TRAPPED = False
        self.macro_target = None
        self.macro_steps = 0
        self.hidden_state = None
        self.state = STATE_ACO
