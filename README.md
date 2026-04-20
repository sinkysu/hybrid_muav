# Hybrid Multi-UAV Exploration (ACO + DRL)

2D grid-based multi-UAV exploration simulation in pygame, refactored into
a 5-state hybrid algorithm: **ACO navigation + Trap Monitor + DRL meta-controller
(Lightweight MADE-Net) + Macro-action execution + Reset**.

## Project layout

```
hybrid_uav/
├── main.py                    # pygame entry point (SimulationManager)
├── map_manager.py             # occupancy grid + frontier extraction
├── drone.py                   # Drone class (visuals, sensing, physics, FSM fields)
├── aco_controller.py          # Fan Yang ACO navigation
├── trap_monitor.py            # variance + coverage trap detection
├── hybrid_controller.py       # 5-state FSM orchestrator
├── drl/
│   ├── __init__.py
│   ├── lw_made_net.py         # LightweightMADENet Q-network
│   ├── replay_buffer.py       # Double DQN replay buffer
│   ├── trainer.py             # DQNTrainer (Double DQN + target sync)
│   └── drl_controller.py      # observation builder + goal selector
├── requirements.txt
└── README.md
```

## Setup in VS Code

1. **Unzip** the project and open the folder in VS Code
   (`File -> Open Folder... -> hybrid_uav`).

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv .venv
   ```

   On Windows:
   ```bash
   .venv\Scripts\activate
   ```

   On macOS / Linux:
   ```bash
   source .venv/bin/activate
   ```

3. **Select the interpreter** in VS Code:
   `Ctrl+Shift+P` -> `Python: Select Interpreter` -> pick the one inside `.venv`.

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

5. **Run the simulation**:
   ```bash
   python main.py
   ```

   Or hit the green Run button in VS Code with `main.py` open.

## Controls

| Action                    | Input                                     |
| ------------------------- | ----------------------------------------- |
| Place circular obstacle   | Left-click + drag in Setup mode           |
| Remove obstacle           | Right-click an obstacle in Setup mode     |
| Set drone count           | Click input box, type number (1-8), Enter |
| Start / Pause / Resume    | Start button (bottom centre)              |
| Reset everything          | Reset button                              |
| Exit                      | Exit button or window close               |

## Flags

- `hybrid_controller.py` -> `TRAIN_MODE = True/False`
  Toggles experience collection and gradient updates. Set to `False` for
  inference-only deployment (after you've trained and saved a model).

- `hybrid_controller.py` -> `TRAIN_EVERY_N_STEPS`
  Gradient updates per pygame tick while training. Lower this (e.g. to 1)
  if you see FPS drops on a CPU-only machine.

## Saving / loading a policy

From Python (e.g., after training for a while, before closing the window):

```python
sim.hybrid_controller.drl.trainer.save("policy.pt")
```

To load a previously trained policy on startup, add after `SimulationManager()` is created in `main.py`:

```python
sim.hybrid_controller.drl.trainer.load("policy.pt")
```

## Notes

- PyTorch is CPU-only by default in `requirements.txt`. If you have a CUDA
  GPU and the matching `torch` build installed, the DRL controller will use
  it automatically (the `DQNTrainer` accepts a `device` argument).
- First launch can take a few seconds while PyTorch imports.
