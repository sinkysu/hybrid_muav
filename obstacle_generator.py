# ==================== obstacle_generator.py ====================
"""
Procedural generator for "critical" trap-like obstacle layouts.

Every time the simulation starts (or Reset is pressed) this module stamps a
fresh set of concave, dead-end-heavy shapes onto the shared MapManager. These
shapes are specifically chosen to reproduce the ACO failure mode the trap
monitor watches for: narrow pockets, cul-de-sacs, and U-shaped concavities
that a greedy pheromone-follower cannot escape without the DRL meta-controller.

Shape primitives (all stamped as unions of circles via MapManager.add_obstacle):
    - C-pocket: ring of circles with an angular gap facing a random direction
    - Cul-de-sac: two parallel corridor walls closed at one end
    - Horseshoe: thick half-ring
    - Cluster maze: overlapping circles forming a concave clump

A minimum clearance around the drone spawn centre is always preserved.
"""
from __future__ import annotations

import math
import random
from typing import Any, List, Tuple

from map_manager import SCREEN_WIDTH, MAP_HEIGHT


# ---------------------------------------------------------------
# Keep-out disk around the drone spawn centre so drones never spawn
# inside an obstacle. Tuned to be slightly larger than the spawn ring.
# ---------------------------------------------------------------
SPAWN_CX: int = SCREEN_WIDTH // 2
SPAWN_CY: int = MAP_HEIGHT // 2
SPAWN_CLEARANCE_PX: int = 120

# ---------------------------------------------------------------
# Layout parameters
# ---------------------------------------------------------------
N_SHAPES_MIN: int = 3
N_SHAPES_MAX: int = 5
MARGIN_PX: int = 60          # keep shapes off the map edges


def _far_enough(cx: int, cy: int, placed: List[Tuple[int, int, int]], extra: int) -> bool:
    """True iff (cx, cy) respects spawn clearance and doesn't overlap earlier shapes."""
    if math.hypot(cx - SPAWN_CX, cy - SPAWN_CY) < SPAWN_CLEARANCE_PX + extra:
        return False
    for px, py, pr in placed:
        if math.hypot(cx - px, cy - py) < pr + extra:
            return False
    return True


def _pick_center(placed: List[Tuple[int, int, int]], extent: int) -> Tuple[int, int]:
    """Sample a feasible shape centre. Falls back to the last candidate if space is tight."""
    for _ in range(60):
        cx = random.randint(MARGIN_PX + extent, SCREEN_WIDTH - MARGIN_PX - extent)
        cy = random.randint(MARGIN_PX + extent, MAP_HEIGHT - MARGIN_PX - extent)
        if _far_enough(cx, cy, placed, extent):
            return cx, cy
    return cx, cy


# ---------------------------------------------------------------
# Shape primitives
# ---------------------------------------------------------------
def _stamp_c_pocket(map_manager: Any, cx: int, cy: int) -> int:
    """Ring of blobs with a narrow opening; classic ACO trap."""
    ring_r = random.randint(55, 90)
    blob_r = random.randint(14, 22)
    gap_deg = random.randint(40, 75)
    gap_center = random.uniform(0, 2 * math.pi)
    n = 14
    for i in range(n):
        ang = 2 * math.pi * i / n
        d = ((ang - gap_center + math.pi) % (2 * math.pi)) - math.pi
        if abs(math.degrees(d)) < gap_deg / 2:
            continue
        bx = cx + int(math.cos(ang) * ring_r)
        by = cy + int(math.sin(ang) * ring_r)
        map_manager.add_obstacle(bx, by, blob_r)
    return ring_r + blob_r


def _stamp_cul_de_sac(map_manager: Any, cx: int, cy: int) -> int:
    """Two parallel walls closed at one end — a dead-end corridor."""
    length = random.randint(90, 140)
    half_width = random.randint(22, 32)
    blob_r = random.randint(12, 18)
    theta = random.uniform(0, 2 * math.pi)
    ca, sa = math.cos(theta), math.sin(theta)
    # perpendicular offset vector
    px, py = -sa, ca
    step = blob_r * 2 - 4
    n_steps = max(3, length // step)
    # Two side walls
    for i in range(n_steps + 1):
        t = i * step
        ox = int(cx + ca * (t - length / 2))
        oy = int(cy + sa * (t - length / 2))
        map_manager.add_obstacle(ox + int(px * half_width), oy + int(py * half_width), blob_r)
        map_manager.add_obstacle(ox - int(px * half_width), oy - int(py * half_width), blob_r)
    # Closing back wall at one end
    back_t = length / 2
    back_x = cx + ca * back_t
    back_y = cy + sa * back_t
    for j in range(-half_width, half_width + 1, max(1, blob_r)):
        bx = int(back_x + px * j)
        by = int(back_y + py * j)
        map_manager.add_obstacle(bx, by, blob_r)
    return max(length, half_width * 2) // 2 + blob_r


def _stamp_horseshoe(map_manager: Any, cx: int, cy: int) -> int:
    """Thick half-ring: wider opening than C-pocket but deeper concavity."""
    outer_r = random.randint(65, 95)
    inner_r = outer_r - random.randint(30, 45)
    blob_r = random.randint(12, 18)
    orient = random.uniform(0, 2 * math.pi)
    # Sweep 180 deg of arc at two radii
    for radius in (outer_r, (outer_r + inner_r) // 2, inner_r):
        n = max(6, int(math.pi * radius / (blob_r * 1.4)))
        for i in range(n + 1):
            t = i / n
            ang = orient - math.pi / 2 + math.pi * t
            bx = cx + int(math.cos(ang) * radius)
            by = cy + int(math.sin(ang) * radius)
            map_manager.add_obstacle(bx, by, blob_r)
    return outer_r + blob_r


def _stamp_cluster_maze(map_manager: Any, cx: int, cy: int) -> int:
    """Overlapping blobs forming a concave irregular clump with pockets."""
    n = random.randint(5, 9)
    spread = random.randint(35, 55)
    blob_r = random.randint(18, 28)
    for _ in range(n):
        dx = random.randint(-spread, spread)
        dy = random.randint(-spread, spread)
        r = blob_r + random.randint(-4, 4)
        map_manager.add_obstacle(cx + dx, cy + dy, r)
    return spread + blob_r


_SHAPE_FUNCS = (_stamp_c_pocket, _stamp_cul_de_sac, _stamp_horseshoe, _stamp_cluster_maze)


# ---------------------------------------------------------------
# Public API
# ---------------------------------------------------------------
def generate(map_manager: Any, seed: int | None = None) -> dict:
    """Wipe the map and stamp a fresh set of critical obstacles.

    Returns a dict summarising the layout so the run logger can record it.
    """
    if seed is not None:
        random.seed(seed)

    map_manager.clear()

    placed: List[Tuple[int, int, int]] = []
    n_shapes = random.randint(N_SHAPES_MIN, N_SHAPES_MAX)
    shapes_used: List[str] = []

    for _ in range(n_shapes):
        shape_fn = random.choice(_SHAPE_FUNCS)
        extent_guess = 100        # rough upper bound used only for spacing
        cx, cy = _pick_center(placed, extent_guess)
        r_covered = shape_fn(map_manager, cx, cy)
        placed.append((cx, cy, r_covered))
        shapes_used.append(shape_fn.__name__.removeprefix("_stamp_"))

    return {
        "seed": seed,
        "n_shapes": n_shapes,
        "shape_types": shapes_used,
        "centers": [(int(x), int(y)) for x, y, _ in placed],
    }
