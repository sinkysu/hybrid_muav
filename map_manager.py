# ==================== map_manager.py ====================
"""
Occupancy grid manager for the 2D multi-UAV exploration simulation.

Responsibilities:
    * Hold the global occupancy grid (UNKNOWN / FREE / OBSTACLE).
    * Allow interactive obstacle placement & removal (Setup mode).
    * Accept online updates from drones during exploration.
    * Extract frontier cells for downstream planners.

This module also owns the simulation-wide grid/screen constants so every
other module imports them from exactly one place (no circular imports).
"""
from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

# ---------------------------------------------------------------
# Screen & grid constants (single source of truth)
# ---------------------------------------------------------------
SCREEN_WIDTH: int = 1000
SCREEN_HEIGHT: int = 600
UI_BAR_HEIGHT: int = 80                         # Bottom UI bar reserved for buttons
MAP_HEIGHT: int = SCREEN_HEIGHT - UI_BAR_HEIGHT # Drones may not enter the UI bar

CELL_SIZE: int = 4
GRID_W: int = SCREEN_WIDTH // CELL_SIZE
GRID_H: int = MAP_HEIGHT // CELL_SIZE

# ---------------------------------------------------------------
# Cell encoding (matches original algoA.py)
# ---------------------------------------------------------------
CELL_UNKNOWN: int = 0
CELL_FREE: int = 1
CELL_OBSTACLE: int = 2

# ---------------------------------------------------------------
# Palette (used by main.py draw_map; kept here to preserve visuals)
# ---------------------------------------------------------------
COLOR_UNKNOWN: Tuple[int, int, int] = (40, 40, 40)
COLOR_FREE: Tuple[int, int, int] = (255, 255, 255)
COLOR_OBSTACLE: Tuple[int, int, int] = (0, 0, 0)
COLOR_LASER: Tuple[int, int, int] = (255, 255, 0)

# ---------------------------------------------------------------
# Frontier subsampling cap (keeps UI FPS stable on large maps)
# ---------------------------------------------------------------
MAX_FRONTIER_POINTS: int = 1200


class MapManager:
    """Occupancy grid plus a list of circular obstacles for rebuild-on-removal."""

    def __init__(self) -> None:
        self.grid: np.ndarray = np.zeros((GRID_W, GRID_H), dtype=int)
        self.obstacles: List[Tuple[int, int, int]] = []   # (cx_px, cy_px, radius_px)

    # -----------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------
    def clear(self) -> None:
        self.grid.fill(0)
        self.obstacles = []

    # -----------------------------------------------------------
    # Setup-mode obstacle placement
    # -----------------------------------------------------------
    def add_obstacle(self, cx: int, cy: int, radius: int) -> None:
        """Stamp a circular obstacle at pixel coords (cx, cy) with the given
        pixel radius. Internally discretised to a grid-aligned disk."""
        self.obstacles.append((cx, cy, radius))
        gx, gy = int(cx // CELL_SIZE), int(cy // CELL_SIZE)
        r = int(radius // CELL_SIZE)

        x_range = slice(max(0, gx - r), min(GRID_W, gx + r))
        y_range = slice(max(0, gy - r), min(GRID_H, gy + r))
        mask_h = y_range.stop - y_range.start
        mask_w = x_range.stop - x_range.start

        if mask_w > 0 and mask_h > 0:
            y, x = np.ogrid[-r:r, -r:r]
            mask = (x ** 2 + y ** 2) <= r ** 2
            mask = mask[:mask_h, :mask_w]
            self.grid[x_range, y_range][mask] = CELL_OBSTACLE

    def remove_obstacle_at(self, x: int, y: int) -> bool:
        """Remove the first obstacle that covers pixel (x, y) and rebuild the grid."""
        gx, gy = int(x // CELL_SIZE), int(y // CELL_SIZE)
        if 0 <= gx < GRID_W and 0 <= gy < GRID_H:
            if self.grid[gx, gy] == CELL_OBSTACLE:
                for i, (ox, oy, r) in enumerate(self.obstacles):
                    dist = math.sqrt((x - ox) ** 2 + (y - oy) ** 2)
                    if dist <= r:
                        self.obstacles.pop(i)
                        self._rebuild_grid()
                        return True
        return False

    def _rebuild_grid(self) -> None:
        """Rebuild the occupancy grid from scratch using the obstacles list.

        Called after remove_obstacle_at so stale obstacle cells are cleared
        without touching any drone-discovered free space (since the grid is
        fully repopulated from obstacles only; drones will re-discover free
        cells on the next sense() call).
        """
        self.grid.fill(0)
        for cx, cy, radius in self.obstacles:
            gx, gy = int(cx // CELL_SIZE), int(cy // CELL_SIZE)
            r = int(radius // CELL_SIZE)
            x_range = slice(max(0, gx - r), min(GRID_W, gx + r))
            y_range = slice(max(0, gy - r), min(GRID_H, gy + r))
            mask_h = y_range.stop - y_range.start
            mask_w = x_range.stop - x_range.start
            if mask_w > 0 and mask_h > 0:
                y, x = np.ogrid[-r:r, -r:r]
                mask = (x ** 2 + y ** 2) <= r ** 2
                mask = mask[:mask_h, :mask_w]
                self.grid[x_range, y_range][mask] = CELL_OBSTACLE

    # -----------------------------------------------------------
    # Online updates from drones
    # -----------------------------------------------------------
    def update_map(self, x: float, y: float, state: int) -> None:
        """Record a cell state at pixel (x, y); never overwrites a known obstacle."""
        gx, gy = int(x // CELL_SIZE), int(y // CELL_SIZE)
        if 0 <= gx < GRID_W and 0 <= gy < GRID_H:
            if self.grid[gx, gy] != CELL_OBSTACLE:
                self.grid[gx, gy] = state

    # -----------------------------------------------------------
    # Frontier extraction
    # -----------------------------------------------------------
    def get_frontiers(self) -> List[Tuple[int, int]]:
        """Return pixel-space frontier cells (Unknown with any Free 8-neighbour).

        Uses shifted masks to compute the full frontier set vectorially, then
        optionally subsamples to MAX_FRONTIER_POINTS for UI performance.
        """
        g = self.grid
        unknown = (g == CELL_UNKNOWN)
        free = (g == CELL_FREE)

        # 8-neighbour shifted-free masks
        free_left = np.zeros_like(free);  free_left[1:, :]   = free[:-1, :]
        free_right = np.zeros_like(free); free_right[:-1, :] = free[1:, :]
        free_up = np.zeros_like(free);    free_up[:, 1:]     = free[:, :-1]
        free_down = np.zeros_like(free);  free_down[:, :-1]  = free[:, 1:]
        free_ul = np.zeros_like(free);    free_ul[1:, 1:]    = free[:-1, :-1]
        free_ur = np.zeros_like(free);    free_ur[:-1, 1:]   = free[1:, :-1]
        free_dl = np.zeros_like(free);    free_dl[1:, :-1]   = free[:-1, 1:]
        free_dr = np.zeros_like(free);    free_dr[:-1, :-1]  = free[1:, 1:]

        frontier_mask = unknown & (
            free_left | free_right | free_up | free_down |
            free_ul   | free_ur    | free_dl | free_dr
        )
        xs, ys = np.where(frontier_mask)
        if xs.size == 0:
            return []

        if xs.size > MAX_FRONTIER_POINTS:
            idx = np.random.choice(xs.size, size=MAX_FRONTIER_POINTS, replace=False)
            xs = xs[idx]
            ys = ys[idx]

        return list(zip(xs * CELL_SIZE, ys * CELL_SIZE))
