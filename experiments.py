"""Elaborate experiment chain, ~3h self-driving budget.

Phases (each resumes; existing files skipped):
  B: phase map — influence x switch rate x 3 seeds (the herding transition surface)
  C: full base grid x 2 extra seeds (seed-variance of every combo)
  D: news shocks — flip 20%/50% of dots mid-run, measure excursion & recovery
  E: keep adding seeds to the phase map while the time budget remains

Run:  .venv/bin/python experiments.py
Smoke: SMOKE_TICKS=300 BUDGET_MIN=0.3 .venv/bin/python experiments.py
"""

import itertools
import json
import multiprocessing as mp
import os
import time

import numpy as np

import tug

YEARS = 20
TICKS = YEARS * 8760  # 1 tick = 1 simulated hour
if os.environ.get("SMOKE_TICKS"):
    TICKS = int(os.environ["SMOKE_TICKS"])
BUDGET_S = float(os.environ.get("BUDGET_MIN", 170)) * 60  # ~3h minus margin
START = time.perf_counter()
BASE = "data"
_OUT_DIR = ""

PHASE_B = {
    "influence": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    "switch_rate": [0.002, 0.004, 0.008, 0.012, 0.02, 0.03, 0.05, 0.08],
    "seed": [1, 2, 3],
}
PHASE_B_FIXED = dict(dots=800, neighborhood=25, stiffness=0.6, damping=0.92,
                     center_pull=0.0, sim_w=880)

PHASE_C_SEEDS = [2, 3]  # seed 1 lives in data/grid_runs already

PHASE_D = {
    "influence": [0.3, 0.7, 0.95],
    "switch_rate": [0.005, 0.02, 0.05],
    "shock_frac": [0.2, 0.5],
    "shock_dir": [0, 1],
    "seed": [1, 2],
}
PHASE_D_FIXED = dict(dots=800, neighborhood=25, stiffness=0.6, damping=0.92,
                     center_pull=0.0, sim_w=880)


def stats_of(hist):
    price = 100.0 + hist.astype(np.float64) / 100.0
    rets = np.diff(price)
    m, s = price.mean(), price.std()
    peak = np.maximum.accumulate(price)
    dd = (price - peak) / peak
    m2 = ((rets - rets.mean()) ** 2).mean()
    m4 = ((rets - rets.mean()) ** 4).mean()
    kurt = m4 / m2 ** 2 - 3 if m2 > 0 else 0.0
    acf1 = float(np.corrcoef(rets[:-1], rets[1:])[0, 1]) if rets.std() > 0 else 0.0
    ar = np.abs(rets)
    acf1a = float(np.corrcoef(ar[:-1], ar[1:])[0, 1]) if ar.std() > 0 else 0.0
    return {
        "final": round(float(price[-1]), 4), "mean": round(float(m), 4),
        "std": round(float(s), 4), "min": round(float(price.min()), 4),
        "max": round(float(price.max()), 4), "max_dd_pct": round(float(dd.min()) * 100, 3),
        "kurtosis": round(float(kurt), 3), "acf1_ret": round(acf1, 4),
        "acf1_abs": round(acf1a, 4),
        "mean_abs_offset": round(float(np.abs(hist).mean()), 2),
    }


def simulate(job, out_dir, shock=None):
    idx, params = job
    path = f"{out_dir}/run_{idx:04d}.npz"
    if os.path.exists(path):
        return None  # resume
    np.random.seed(1000 + 977 * params.get("seed", 0) + idx % 977)
    w = tug.new_world(params["dots"], params["sim_w"])
    t0 = time.perf_counter()
    t_half = TICKS // 2
    shock_at, flipped = -1, -1
    if shock is not None:
        for t in range(TICKS):
            if t == t_half:
                flipped = tug.apply_shock(w, shock["frac"], shock["dir"])
                shock_at = t
            tug.step(w, params["switch_rate"], params["influence"], params["neighborhood"],
                     params["stiffness"], params["damping"], params["center_pull"])
    else:
        for t in range(TICKS):
            tug.step(w, params["switch_rate"], params["influence"], params["neighborhood"],
                     params["stiffness"], params["damping"], params["center_pull"])
    runtime = time.perf_counter() - t0
    hist = np.asarray(w["history"], dtype=np.float32)
    stats = stats_of(hist)
    stats["crossings"] = int(w["crossings"])
    stats["runtime_s"] = round(runtime, 1)
    if shock is not None:
        stats.update(shock_metrics(hist, t_half, shock, flipped))
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(path, history=hist,
                        params_json=np.array(json.dumps(params)),
                        stats_json=np.array(json.dumps({**stats, "shock_at": shock_at})))
    return {"idx": idx, "file": path, **params, **stats}


def shock_metrics(hist, t_half, shock, flipped):
    off = np.abs(hist.astype(np.float64))
    pre = off[max(0, t_half - 168):t_half].mean()      # avg |offset|, week before
    post = off[t_half:t_half + 4320]                   # 6 months after shock
    post_max = float(post.max())
    peak_i = int(np.argmax(post))                      # recovery counted after the
    after_peak = post[peak_i:]                         # excursion, not at impact
    rec = after_peak <= max(pre * 1.2, 5.0)
    recovery_h = int(np.argmax(rec)) + peak_i if rec.any() else -1
    return {
        "shock_frac": shock["frac"], "shock_dir": shock["dir"], "shock_flipped": flipped,
        "pre_abs_offset": round(pre, 2), "post_max_abs": round(post_max, 2),
        "recovery_h": recovery_h,
    }


def _worker(job):
    """Module-level so multiprocessing can pickle it (forkserver-safe)."""
    i, p, out_dir, shock = job[0], job[1], job[2], job[3]
    return simulate((i, p), out_dir, shock=shock)


def run_batch(name, jobs_builder, out_dir, with_shock=False):
    if (time.perf_counter() - START) > BUDGET_S:
        print(f"[budget] skipping phase {name} "
              f"({(time.perf_counter() - START) / 60:.0f} min elapsed)", flush=True)
        return
    os.makedirs(out_dir, exist_ok=True)
    jobs = jobs_builder()
    todo = [j for j in jobs if not os.path.exists(f"{out_dir}/run_{j[0]:04d}.npz")]
    print(f"[{name}] {len(todo)}/{len(jobs)} to run -> {out_dir}", flush=True)
    if not todo:
        return
    t0 = time.perf_counter()
    workers = max(1, (os.cpu_count() or 2) - 1)
    payload = [(j[0], j[1], out_dir, j[2] if with_shock and len(j) > 2 else None)
               for j in todo]
    done = 0
    with mp.Pool(workers) as pool:
        for res in pool.imap_unordered(_worker, payload):
            done += 1
            if done % 20 == 0 or done == len(todo):
                el = (time.perf_counter() - t0) / 60
                eta = el / done * (len(todo) - done)
                print(f"[{name}] {done}/{len(todo)} elapsed {el:.0f}m eta {eta:.0f}m "
                      f"(total {(time.perf_counter() - START) / 60:.0f}m)", flush=True)
    rebuild_summary(out_dir)
    print(f"[{name}] DONE {done} runs in {(time.perf_counter() - t0) / 60:.0f} min",
          flush=True)


def rebuild_summary(out_dir):
    import csv
    rows = []
    for f in sorted(os.listdir(out_dir)):
        if not f.endswith(".npz"):
            continue
        z = np.load(f"{out_dir}/{f}")
        rows.append({"idx": int(f[4:8]), "file": f"{out_dir}/{f}",
                     **json.loads(z["params_json"].item()),
                     **json.loads(z["stats_json"].item())})
    if not rows:
        return
    with open(f"{out_dir}/summary.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


def phase_b_jobs():
    jobs, i = [], 0
    for inf, sr, seed in itertools.product(PHASE_B["influence"], PHASE_B["switch_rate"],
                                           PHASE_B["seed"]):
        jobs.append((i, dict(influence=inf, switch_rate=sr, seed=seed, **PHASE_B_FIXED)))
        i += 1
    return jobs


def phase_c_jobs():
    import run_grid
    base = jobs_from(run_grid.GRID, {})  # the 96 base combos, same order as run_grid
    jobs, i = [], 0
    for p, seed in itertools.product(base, PHASE_C_SEEDS):
        jobs.append((i, {**p, "seed": seed}))
        i += 1
    return jobs


def phase_d_jobs():
    jobs, i = [], 0
    for inf, sr, frac, sdir, seed in itertools.product(
            PHASE_D["influence"], PHASE_D["switch_rate"], PHASE_D["shock_frac"],
            PHASE_D["shock_dir"], PHASE_D["seed"]):
        p = dict(influence=inf, switch_rate=sr, seed=seed, **PHASE_D_FIXED)
        jobs.append((i, p, dict(frac=frac, dir=sdir)))
        i += 1
    return jobs


def phase_e_jobs(seed):
    jobs, i = [], 0
    for inf, sr in itertools.product(PHASE_B["influence"], PHASE_B["switch_rate"]):
        jobs.append((i, dict(influence=inf, switch_rate=sr, seed=seed, **PHASE_B_FIXED)))
        i += 1
    return jobs


def jobs_from(grid, fixed):
    keys = list(grid.keys())
    return [dict(zip(keys, combo)) | fixed for combo in itertools.product(*grid.values())]


def main():
    print(f"experiments chain start, budget {BUDGET_S / 60:.0f} min, ticks/run {TICKS}",
          flush=True)
    run_batch("B-phase-map", phase_b_jobs, f"{BASE}/exp_b")
    run_batch("C-grid-seeds", phase_c_jobs, f"{BASE}/exp_c")
    run_batch("D-shocks", phase_d_jobs, f"{BASE}/exp_d", with_shock=True)

    seed = 4  # phase E: extend the phase map until the budget runs out
    while (time.perf_counter() - START) < BUDGET_S and seed <= 12:
        run_batch(f"E-seed{seed}", lambda s=seed: phase_e_jobs(s), f"{BASE}/exp_e_s{seed}")
        seed += 1
    print(f"CHAIN COMPLETE at {(time.perf_counter() - START) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
