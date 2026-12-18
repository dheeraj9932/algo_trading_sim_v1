# algo_trading_sim_v1 — a tug-of-war market simulator

An agent-based simulation of a market as a **tug of war**: on one side of a rope, red dots (bears) pull left; on the other, blue dots (bulls) pull right. Every dot is an independent agent with its own wallet-sized influence. The knot on the rope is the price. Nothing in the system knows it is a market — and a market's statistics emerge anyway.

![Tug of War simulation UI](assets/screenshot.png)

## Why it exists

Markets are usually modeled with equations that assume equilibrium, rational agents, or both. This project takes the opposite road: build many **simple, imperfect agents**, let them interact, and see whether the complex statistics of real markets — trends, crashes, fat tails, volatility clustering — grow out of the interactions themselves.

The founding idea, in one sentence: **at any moment a stock can go up, stay, or go down, and that decision is a tug of war between market forces — individuals, groups of traders, and institutions — pulling with strengths proportional to their money, switching sides as sentiments shift.**

The long-term research question driving the project: **are there patterns that reliably appear just before the market shifts from bull to bear?** The plan is to generate mountains of labeled synthetic data from this simulator, learn pre-shift patterns from it, and eventually evaluate whether those patterns survive on real market data — where, unlike in the simulation, the minds and wallets of the bulls and bears are invisible.

## Philosophy

1. **Simulate before you speculate.** A flight simulator is where pilots crash for free. This project is the crash-safe version of a market: real money is never involved, and the lesson costs only compute time.
2. **Build the wheel to understand the car.** Existing ABM frameworks exist, but the core loop of this model is small enough to write by hand — and writing it is the curriculum. Frameworks are added later, only for bells and whistles.
3. **Emergence over prediction.** No agent predicts prices. Everything interesting — herding transitions, pinned majorities, fat tails — is an emergent property of local rules.
4. **Honesty gates.** A simulation only earns the right to teach us about markets if it reproduces the statistical fingerprints of real markets (fat tails, volatility clustering, unforecastable returns). Any conclusion drawn from an uncalibrated simulator is suspect. The project treats that check as a hard gate, not a nice-to-have.
5. **Short iterations, written memory.** Every session is compressed into `JOURNEY.md` — what was learned, what broke, what is next.

## What is in the repo

| File | What it is |
|---|---|
| `tug.py` | The desktop simulator (pygame): dots, teams, herding, rope physics, live price charts, phase-diagram-grade performance. |
| `app.py` | The original Streamlit web version (kept for reference). |
| `run_grid.py` | Batch experiment runner: 96 parameter combinations × 20 simulated years each, parallel with resume support. |
| `experiments.py` | The self-driving experiment chain: phase-transition mapping, seed-replicated grids, news-shock tests — fills any compute budget you give it. |
| `report.py` | Interactive Streamlit report over all experiment data: price explorer, return statistics, phase diagrams, regime-shift detection, shock-recovery analysis. |
| `JOURNEY.md` | The full project log: every iteration, every roadblock, every finding. |

## Progress so far

- **A working simulator** with every knob as a live slider: number of agents, switch rate, neighbor influence, neighborhood size, rope stiffness and damping, center-pull anchor, world size, simulation speed. GPU hook included (auto-uses CuPy on a CUDA machine; runs on NumPy CPU here).
- **1,416 completed 20-year simulations** (~248 million simulated hours) swept across the parameter space, all seeded and resumable.
- **A discovered phase transition**: herding stays balanced through most of the influence range, then snaps sharply — near total herding the market pins itself to one side for years at a time. The transition boundary moves with the switch rate.
- **An honest negative result**: fat tails (real markets' signature) only appear at *total* herding in the current model. Moderate herding produces well-behaved statistics — meaning the copy rule alone is not enough, and the next model iteration adds mean-reverting agents (the Lux–Marchesi style).
- **News-shock experiments**: flipping 20–50% of agents mid-run and measuring how excursion size and recovery time depend on herding strength.
- **An interactive report** with seven analysis tabs over the full dataset: price explorer, return distributions, volatility memory, drawdowns, phase diagrams, regime-shift detection with pre-onset features, and shock recovery.
- **A regime-shift detector** (zigzag pivots on smoothed price) that labels bear onsets and extracts features from the 14 days before each one — the first step toward the pre-shift pattern library.

## Running it

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt

# the simulator (desktop window)
.venv/bin/python tug.py

# the experiment campaign (self-driving, ~3 h by default)
.venv/bin/python run_grid.py      # base grid
.venv/bin/python experiments.py   # phase map + shocks + seed extensions

# the report (works on partial data while experiments run)
.venv/bin/streamlit run report.py
```

Simulator keys: `SPACE` play/pause · `R` reset · `F` fast-forward · `D` default sliders · `Q` quit. Everything is drag-and-drop sliders.

## Where it goes next

1. A trained predictor on the simulated regime-shift labels (can pre-onset features predict decline magnitude better than chance?).
2. The stylized-facts gate: systematic comparison of simulator statistics against real BTC/SPY data.
3. Mean-reverting agent types, then heterogeneous strengths, loyalty levels, and collectives — the hierarchy the original tug-of-war idea called for.
4. The final gate: transferring what the simulator taught us to real market data, where the tug-of-war teams are invisible.

The detailed story — including every bug that taught something — lives in [`JOURNEY.md`](JOURNEY.md).
