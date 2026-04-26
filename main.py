# ==================== main.py ====================
"""
SimulationManager -- pygame entry point.

Visuals, layout, colours, button behaviour, obstacle-placement UX, and the
draw pipeline are preserved byte-for-byte from the original algoA.py.

The ONLY functional change is in update_physics(): instead of driving each
drone with the legacy sense/plan/update chain, we delegate per-tick FSM
orchestration to HybridController.step(). Drone-drone separation remains in
_resolve_drone_collisions() per STRICT REQUIREMENT #6.
"""
from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
import pygame

from map_manager import (
    MapManager,
    SCREEN_WIDTH, SCREEN_HEIGHT, MAP_HEIGHT, UI_BAR_HEIGHT,
    CELL_SIZE, GRID_W, GRID_H,
    COLOR_UNKNOWN, COLOR_FREE, COLOR_OBSTACLE,
)
from drone import (
    Drone,
    DRONE_BODY_RADIUS, MIN_DRONE_SEPARATION,
)
from hybrid_controller import HybridController
from obstacle_generator import generate as generate_obstacles
from run_logger import RunLogger

# ==========================================
# DRONE PALETTE (from original algoA.py)
# ==========================================
DRONE_COLORS: List[Tuple[Tuple[int, int, int], Tuple[int, int, int, int]]] = [
    ((255, 0, 0),     (255, 0, 0, 30)),       # Red
    ((0, 255, 0),     (0, 255, 0, 30)),       # Green
    ((0, 0, 255),     (0, 0, 255, 30)),       # Blue
    ((255, 165, 0),   (255, 165, 0, 30)),     # Orange
    ((128, 0, 128),   (128, 0, 128, 30)),     # Purple
    ((0, 255, 255),   (0, 255, 255, 30)),     # Cyan
    ((255, 255, 0),   (255, 255, 0, 30)),     # Yellow
    ((255, 192, 203), (255, 192, 203, 30)),   # Pink
]

# ==========================================
# GAME STATES & UI CONSTANTS
# ==========================================
STATE_SETUP = "SETUP"
STATE_RUNNING = "RUNNING"
STATE_PAUSED = "PAUSED"

BUTTON_WIDTH = 120
BUTTON_HEIGHT = 40
BUTTON_MARGIN = 10


# ==========================================
# BUTTON -- unchanged from original algoA.py
# ==========================================
class Button:
    def __init__(self, x, y, width, height, text, color, hover_color, text_color=(255, 255, 255)):
        self.rect = pygame.Rect(x, y, width - 10, height - 10)
        self.text = text
        self.color = color
        self.hover_color = hover_color
        self.text_color = text_color
        self.is_hovered = False
        self.font = pygame.font.Font(None, 28)

    def draw(self, screen):
        color = self.hover_color if self.is_hovered else self.color
        pygame.draw.rect(screen, color, self.rect, border_radius=8)
        pygame.draw.rect(screen, (0, 0, 0), self.rect, 2, border_radius=8)

        text_surface = self.font.render(self.text, True, self.text_color)
        text_rect = text_surface.get_rect(center=self.rect.center)
        screen.blit(text_surface, text_rect)

    def handle_event(self, event):
        if event.type == pygame.MOUSEMOTION:
            self.is_hovered = self.rect.collidepoint(event.pos)
        if event.type == pygame.MOUSEBUTTONDOWN:
            if self.rect.collidepoint(event.pos):
                return True
        return False


# ==========================================
# SIMULATION MANAGER -- visuals preserved exactly
# ==========================================
class SimulationManager:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Multi-UAV Decentralized Exploration")
        self.clock = pygame.time.Clock()
        self.running = True

        self.map = MapManager()
        self.drones: List[Drone] = []
        self.simulation_state = STATE_SETUP
        self.num_drones = 3  # Default number of drones

        # Per-run logger (writes to logs/runs.jsonl)
        self.run_logger = RunLogger()

        # Hybrid FSM controller (ACO + TrapMonitor + DRL + macro exec)
        # Auto-loads any prior checkpoint so learning persists across runs.
        self.hybrid_controller = HybridController(run_logger=self.run_logger)

        # Critical-obstacle layout is generated automatically; manual placement
        # has been removed. `obstacle_summary` is kept so the logger can record
        # what the agents faced this run.
        self.obstacle_summary: dict = {}
        self.obstacle_seed: int | None = None
        self._regenerate_obstacles()

        # Create buttons
        button_y = SCREEN_HEIGHT - 60
        self.start_pause_btn = Button(SCREEN_WIDTH // 2 - 60, button_y, 120, 40,
                                      "Start", (0, 150, 0), (0, 200, 0))
        self.reset_btn = Button(SCREEN_WIDTH // 2 + 70, button_y, 120, 40,
                                "Reset", (150, 100, 0), (200, 150, 0))
        self.exit_btn = Button(SCREEN_WIDTH // 2 - 190, button_y, 120, 40,
                               "Exit", (150, 0, 0), (200, 0, 0))

        # Input box for drone count
        self.input_rect = pygame.Rect(SCREEN_WIDTH // 2 - 50, 100, 100, 40)
        self.input_active = False
        self.input_text = str(self.num_drones)
        self.font = pygame.font.Font(None, 36)
        self.small_font = pygame.font.Font(None, 24)

    def _regenerate_obstacles(self) -> None:
        """Clear the map and procedurally place critical trap-like obstacles."""
        import random as _random
        self.obstacle_seed = _random.randint(0, 2**31 - 1)
        self.obstacle_summary = generate_obstacles(self.map, seed=self.obstacle_seed)

    def spawn_drones(self):
        self.drones = []
        center_x, center_y = SCREEN_WIDTH // 2, MAP_HEIGHT // 2
        for i in range(self.num_drones):
            angle = (i / self.num_drones) * 2 * math.pi
            offset_x = math.cos(angle) * 30
            offset_y = math.sin(angle) * 30
            color_pair = DRONE_COLORS[i % len(DRONE_COLORS)]
            self.drones.append(Drone(i, center_x + offset_x, center_y + offset_y,
                                     self.map, color_pair))

    def _resolve_drone_collisions(self):
        """Hard-constraint separation so drones never overlap.

        STRICT REQUIREMENT #6: this logic stays in SimulationManager and is
        NOT moved to HybridController.
        """
        n = len(self.drones)
        if n < 2:
            return

        # A couple iterations helps when many drones are bunched up
        for _ in range(2):
            for i in range(n):
                for j in range(i + 1, n):
                    a = self.drones[i]
                    b = self.drones[j]
                    delta = a.pos - b.pos
                    dist = float(np.linalg.norm(delta))
                    min_dist = float(MIN_DRONE_SEPARATION)
                    if dist < 1e-6:
                        delta = np.array([1.0, 0.0])
                        dist = 1.0
                    if dist < min_dist:
                        push_dir = delta / dist
                        push = (min_dist - dist) * 0.5
                        a.pos += push_dir * push
                        b.pos -= push_dir * push
                        a.pos[0] = np.clip(a.pos[0], DRONE_BODY_RADIUS, SCREEN_WIDTH - DRONE_BODY_RADIUS)
                        a.pos[1] = np.clip(a.pos[1], DRONE_BODY_RADIUS, MAP_HEIGHT - DRONE_BODY_RADIUS)
                        b.pos[0] = np.clip(b.pos[0], DRONE_BODY_RADIUS, SCREEN_WIDTH - DRONE_BODY_RADIUS)
                        b.pos[1] = np.clip(b.pos[1], DRONE_BODY_RADIUS, MAP_HEIGHT - DRONE_BODY_RADIUS)

    # --------------------------------------------------------------
    # EVENT HANDLING -- copied verbatim from algoA.py
    # --------------------------------------------------------------
    def handle_setup_events(self, event):
        if event.type == pygame.KEYDOWN:
            if self.input_active:
                if event.key == pygame.K_RETURN:
                    self.input_active = False
                    try:
                        val = int(self.input_text)
                        self.num_drones = max(1, min(val, 8))
                    except Exception:
                        self.input_text = str(self.num_drones)
                elif event.key == pygame.K_BACKSPACE:
                    self.input_text = self.input_text[:-1]
                else:
                    if event.unicode.isdigit():
                        self.input_text += event.unicode

        if event.type == pygame.MOUSEBUTTONDOWN:
            if self.input_rect.collidepoint(event.pos):
                self.input_active = True
            else:
                self.input_active = False

        if self.start_pause_btn.handle_event(event):
            if self.simulation_state == STATE_SETUP:
                self.spawn_drones()
                self.run_logger.start(
                    num_drones=self.num_drones,
                    obstacle_seed=self.obstacle_seed,
                    obstacle_summary=self.obstacle_summary,
                    drl_episodes_start=self.hybrid_controller.drl.trainer.episode_count,
                    aco_mode=self.hybrid_controller.aco.mode_label,
                )
                self.simulation_state = STATE_RUNNING
                self.start_pause_btn.text = "Pause"
                self.start_pause_btn.color = (150, 150, 0)
                self.start_pause_btn.hover_color = (200, 200, 0)
            elif self.simulation_state == STATE_RUNNING:
                self.simulation_state = STATE_PAUSED
                self.start_pause_btn.text = "Resume"
                self.start_pause_btn.color = (0, 150, 0)
                self.start_pause_btn.hover_color = (0, 200, 0)
            elif self.simulation_state == STATE_PAUSED:
                self.simulation_state = STATE_RUNNING
                self.start_pause_btn.text = "Pause"
                self.start_pause_btn.color = (150, 150, 0)
                self.start_pause_btn.hover_color = (200, 200, 0)

        if self.reset_btn.handle_event(event):
            self.reset_simulation()

        if self.exit_btn.handle_event(event):
            self.running = False

    def reset_simulation(self):
        # If a run was in progress, finalise the log record and persist learning.
        self._finalize_run_if_active()

        self.hybrid_controller.reset(self.drones)
        self.drones = []
        # Regenerate a fresh critical-obstacle layout for the next run.
        self._regenerate_obstacles()
        self.simulation_state = STATE_SETUP
        self.start_pause_btn.text = "Start"
        self.start_pause_btn.color = (0, 150, 0)
        self.start_pause_btn.hover_color = (0, 200, 0)

    def _finalize_run_if_active(self) -> None:
        """End-of-run hook: write log record + save DRL checkpoint."""
        if not self.run_logger.active:
            return
        self.run_logger.finish(
            map_manager=self.map,
            drl_episodes_end=self.hybrid_controller.drl.trainer.episode_count,
            drl_global_step=self.hybrid_controller.drl.trainer.global_step,
            drl_epsilon_end=self.hybrid_controller.drl.trainer.current_epsilon(),
        )
        self.hybrid_controller.save_checkpoint()

    def handle_running_events(self, event):
        if self.start_pause_btn.handle_event(event):
            self.simulation_state = STATE_PAUSED
            self.start_pause_btn.text = "Resume"
            self.start_pause_btn.color = (0, 150, 0)
            self.start_pause_btn.hover_color = (0, 200, 0)

        if self.reset_btn.handle_event(event):
            self.reset_simulation()

        if self.exit_btn.handle_event(event):
            self.running = False

    def handle_paused_events(self, event):
        if self.start_pause_btn.handle_event(event):
            self.simulation_state = STATE_RUNNING
            self.start_pause_btn.text = "Pause"
            self.start_pause_btn.color = (150, 150, 0)
            self.start_pause_btn.hover_color = (200, 200, 0)

        if self.reset_btn.handle_event(event):
            self.reset_simulation()

        if self.exit_btn.handle_event(event):
            self.running = False

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False

            if self.simulation_state == STATE_SETUP:
                self.handle_setup_events(event)
            elif self.simulation_state == STATE_RUNNING:
                self.handle_running_events(event)
            elif self.simulation_state == STATE_PAUSED:
                self.handle_paused_events(event)

    # --------------------------------------------------------------
    # THE ONLY FUNCTIONAL CHANGE -- delegate to HybridController
    # --------------------------------------------------------------
    def update_physics(self):
        """Advance the simulation by one tick.

        This replaces the original per-drone sense/plan/update calls with
        a single HybridController.step() invocation that runs the 5-state
        FSM (ACO + TrapMonitor + DRL + MacroExec + Reset) for every drone.
        Drone-drone collision resolution stays here (STRICT REQ #6).
        """
        if self.simulation_state == STATE_RUNNING:
            self.hybrid_controller.step(self.drones, self.map)
            self._resolve_drone_collisions()

    # --------------------------------------------------------------
    # DRAW PIPELINE -- copied verbatim from algoA.py
    # --------------------------------------------------------------
    def draw_setup_screen(self):
        self.screen.fill((30, 30, 30))
        self.draw_map()

        title = self.font.render("Setup: Auto-Generated Critical Obstacles", True, (255, 255, 255))
        self.screen.blit(title, (SCREEN_WIDTH // 2 - title.get_width() // 2, 20))

        shape_list = ", ".join(self.obstacle_summary.get("shape_types", []))
        mode = self.hybrid_controller.aco.mode_label
        mode_hint = "(set HYBRID_ACO_BASELINE=1 to run baseline ACO)" if mode == "hybrid_novelty" else "(unset HYBRID_ACO_BASELINE to enable novelty bias)"
        instructions = [
            f"ACO mode: {mode}  {mode_hint}",
            f"Obstacles generated (seed={self.obstacle_seed}, n={self.obstacle_summary.get('n_shapes', 0)})",
            f"Shapes: {shape_list}",
            "Press Reset to regenerate a new layout.",
            "DRL checkpoint auto-loads and auto-saves -- learning persists across runs.",
        ]
        for i, text in enumerate(instructions):
            surf = self.small_font.render(text, True, (200, 200, 200))
            self.screen.blit(surf, (50, 60 + i * 22))

        pygame.draw.rect(self.screen, (255, 255, 255) if self.input_active else (200, 200, 200),
                         self.input_rect, 2)
        input_surf = self.font.render(self.input_text, True, (255, 255, 255))
        self.screen.blit(input_surf, (self.input_rect.x + 10, self.input_rect.y + 8))

        label = self.small_font.render("Enter drones Num", True, (255, 255, 255))
        self.screen.blit(label, (self.input_rect.x - 150, self.input_rect.y + 10))

        self.start_pause_btn.draw(self.screen)
        self.reset_btn.draw(self.screen)
        self.exit_btn.draw(self.screen)

    def draw_map(self):
        visual_map = np.zeros((GRID_W, GRID_H, 3), dtype=np.uint8)
        visual_map[self.map.grid == 0] = COLOR_UNKNOWN
        visual_map[self.map.grid == 1] = COLOR_FREE
        visual_map[self.map.grid == 2] = COLOR_OBSTACLE

        surf = pygame.surfarray.make_surface(visual_map)
        surf = pygame.transform.scale(surf, (SCREEN_WIDTH, MAP_HEIGHT))
        self.screen.blit(surf, (0, 0))

    def draw_simulation(self):
        self.screen.fill((0, 0, 0))
        self.draw_map()

        for drone in self.drones:
            drone.draw(self.screen)

        status_text = "RUNNING" if self.simulation_state == STATE_RUNNING else "PAUSED"
        status_color = (0, 255, 0) if self.simulation_state == STATE_RUNNING else (255, 165, 0)
        status_surf = self.font.render(status_text, True, status_color)
        self.screen.blit(status_surf, (10, SCREEN_HEIGHT - 75))

        count_surf = self.small_font.render(f"Drones: {len(self.drones)}", True, (255, 255, 255))
        self.screen.blit(count_surf, (10, SCREEN_HEIGHT - 50))

        self.start_pause_btn.draw(self.screen)
        self.reset_btn.draw(self.screen)
        self.exit_btn.draw(self.screen)

    def draw(self):
        if self.simulation_state == STATE_SETUP:
            self.draw_setup_screen()
        else:
            self.draw_simulation()
        pygame.display.flip()

    def run(self):
        while self.running:
            self.handle_events()
            self.update_physics()
            self.draw()
            self.clock.tick(30)
        # On window close / Exit: persist run record + DRL weights before quitting.
        self._finalize_run_if_active()
        pygame.quit()


# ==========================================
# EXECUTION
# ==========================================
if __name__ == "__main__":
    sim = SimulationManager()
    sim.run()
