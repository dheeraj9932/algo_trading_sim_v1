# JOURNEY.md

## North Star Milestone
Agent-based market simulator (tug-of-war: dots choose sides, herding, rope = price) with:
1. a fast desktop sim + live charts,
2. a self-driving experiment campaign sweeping the parameter space over 20-year runs,
3. an interactive report to explore results, phase transitions, regime shifts, and shocks,
4. (future) labeled pre-shift patterns transferring to real data.

## Mandelbrot Iteration Log

### Iterations 1-7 (done — summary)
- Basics of algo trading; backtest mechanics (equity, drawdown, Sharpe, costs, look-ahead rule).
- Desktop pygame sim (tug.py): dots, teams, herding switch rule, rope physics; GPU hook (no NVIDIA on this machine — AMD iGPU only, cupy auto-detects); grid layout with price charts; resizable Hyprland-friendly window; speed rework: spatial-grid neighbors (exact-verified), preallocated buffers, ticks/frame slider, F fast-forward; DEFAULT button (midpoints, center pull pinned 0.0).

### Iteration 8: Experiment campaign + report (DONE)
- Base grid DONE: 96 runs (dots 400/1500 x switch rate 3 x influence 2 x stiffness 2 x damping 2 x center pull 2), 20 simulated years (175,200 ticks) each, parallel 11 workers, resume support. data/grid_runs + summary.csv.
- Self-driving chain COMPLETE at 165 min (experiments.py):
  - Phase B: phase map — influence (11) x switch rate (8) x 3 seeds = 264 runs.
  - Phase C: base grid x 2 extra seeds = 192 runs.
  - Phase D: news shocks — flip 20%/50% of dots mid-run (apply_shock), 72 runs, excursion/recovery metrics.
  - Phase E: seeds 4-12 extended phase map = 792 runs.
  - **Total: 1416 completed 20-year runs (~248M ticks), 782 MB.**
- report.py v2 verified on full data: 7 tabs (Price, Returns & Vol, Tails & Memory, Drawdown, Phase diagram, Regime shifts, Shock tests) + summary table/CSV. Lazy per-file history loading (RAM-safe). Zigzag regime-shift detector with pre-onset features. AppTest-verified: zero exceptions across all tabs/filters/sliders.
- Headline findings:
  1. **Phase transition exists and sharpens with switch rate**: mean |knot offset| grows smoothly with influence at slow switch rates, but jumps sharply (up to 335 px per influence step) near influence ~ 1.0 at faster switch rates. At influence = 1.0 the market pins to a wall (offset ~ 345-377 px = max travel) at every switch rate.
  2. **Fat tails only at total herding**: median excess kurtosis ~ 0 for influence 0.0-0.9, then 133 at influence 1.0. The pure copy rule does not produce real-market fat tails at moderate herding — next model iteration needs a mean-reverting agent type (Lux-Marchesi style) to get fat tails in the interesting parameter region.
  3. Shock metric bug found + fixed: recovery_h was measured at impact (always 0); now measured after the excursion peak, recomputed from stored histories in the report, fixed in experiments.py for future runs.

## Roadblocks Solved
- Git master/main branch mismatch; .venv setup; pygame wheel fail -> pygame-ce.
- Streamlit frame-loop glitches -> desktop pygame app.
- Mean pinned at 100 -> centering spring made optional; space size slider.
- 600s background-shell cap killed first batch at 88/96 -> resume support + long timeout.
- Python 3.15 multiprocessing = forkserver (globals not inherited) -> pass out_dir in job payload.
- Dense O(k*N) neighbors + per-tick allocations -> spatial hash grid + buffer reuse (2.6x typical, more at scale).
- RAM blow-up risk loading 1400 histories in report -> lazy per-selection loading.

## Next Zoom Options
- Regime-shift feature probe: trained predictor on sim labels (logistic on pre-onset features), evaluated across seeds/params.
- Stylized-facts gate: systematic comparison of sim stats vs real BTC/SPY data.
- Vol-surface of recovery time after shocks vs herding strength.
- LLM-based agents at sparse decision points (Phase 7+).
- Real-data transfer evaluation (final gate of the north star).
