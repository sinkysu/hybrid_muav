# How to Showcase Your Fuel-Efficiency Claim

## Overview

The goal is to collect logged run data for both **baseline ACO** (traditional) and **hybrid ACO + novelty bias + DRL**, then use the notebook to generate comparison charts that prove the hybrid system uses less fuel.

Plan ~1 hour to collect the data.

---

## Step 1 — Collect Baseline (Traditional ACO) Data First

You want the network untrained for the baseline so the comparison is fair (same DRL maturity in both modes — ideally none, since baseline is mostly testing ACO).

**Move any existing checkpoint and log out of the way** so the comparison starts from a clean slate:

```bash
mkdir -p archive
mv checkpoints/drl_policy.pt archive/policy_old.pt   # if exists
mv logs/runs.jsonl archive/runs_old.jsonl            # if exists
```

> **Note:** This step is optional. The notebook handles old rows gracefully — rows without `aco_mode` will show as `"unknown"` and won't pollute the hybrid vs baseline comparison charts.

Then in PowerShell, enable baseline mode:

```powershell
$env:HYBRID_ACO_BASELINE = "1"
python main.py
```

Run **5 simulations** in this mode. For each:

1. Press **Start** → let the drones explore until coverage plateaus (~85–95%, around 600–800 seconds)
2. Press **Reset** (this writes the log row + saves the checkpoint, then regenerates obstacles)
3. Press **Start** again to begin the next run

The setup screen will show `ACO mode: baseline_aco` — confirm this before pressing Start.

---

## Step 2 — Collect Hybrid Data

In the same PowerShell window, disable baseline mode:

```powershell
Remove-Item Env:HYBRID_ACO_BASELINE
python main.py
```

The setup screen now shows `ACO mode: hybrid_novelty`. Run **5 more simulations** the same way (Start → wait → Reset → repeat).

---

## Step 3 — Open the Notebook

```bash
jupyter notebook analysis.ipynb
```

Click **Run All Cells**. You will see:

1. **Section 1 — Exploration progress**: Confirms drones are actually exploring under both modes.
2. **Section 2 — Fuel/energy**: Bars colour-coded by mode. Hybrid bars (green) should be visibly shorter than baseline bars (red) for `total_distance_px`, `total_energy`, and `energy_per_coverage`.
3. **Section 3 — Hybrid vs baseline comparison**: The headline payoff. Three side-by-side bars with error bars showing mean ± std for each mode, and a print line:

   > `Hybrid is +XX.X% cheaper than baseline.`

That single line is what you put in your slide or report.

---

## Step 4 — What to Report

For your paper or presentation, fill in this table from the `by_mode` summary table in Section 3 of the notebook:

| Metric | Baseline ACO | Hybrid (ACO + novelty + DRL) | Improvement |
|---|---|---|---|
| Final coverage ratio | from `by_mode` table | from `by_mode` table | should be similar |
| Total flight distance (px) | from `by_mode` table | from `by_mode` table | hybrid lower |
| **Energy per coverage** | from `by_mode` table | from `by_mode` table | **hybrid lower (key claim)** |
| Distance per new cell | from `by_mode` table | from `by_mode` table | hybrid lower |

### The story you tell

> *"By biasing ACO toward unexplored cells (novelty factor) and using DRL to escape concave traps, total flight distance dropped X% and energy-per-unit-coverage dropped Y% versus traditional ACO, while final map coverage stayed within Z% of the baseline."*

---

## Step 5 — Strengthening the Result

If you want stronger evidence:

- **More runs** — 10 of each mode instead of 5 reduces the std-dev error bars in the comparison chart
- **Same obstacle layouts** — currently every run regenerates obstacles. To test on identical maps, fix the seed manually (e.g. set `obstacle_seed=42` in `main.py`) and run 5+5 on the same layout
- **Vary `NOVELTY_BONUS`** — try values of 4, 8, and 16 in `aco_controller.py` to find the sweet spot, and report the best
- **Tune the energy model constants** — `HOVER_COST_PER_DRONE_TICK` and `MOVE_COST_PER_PIXEL` in `run_logger.py` can be adjusted to match real drone specs (e.g. DJI or Parrot datasheets) if you want the units to mean watt-hours instead of arbitrary values

> The current model uses unitless values, which is fine for showing **relative** improvement — that is what fuel-efficiency comparison papers normally do.
