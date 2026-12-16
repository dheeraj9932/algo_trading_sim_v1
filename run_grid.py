"""Batch runner: parameter grid, 20-year runs each, parallel, saves npz + summary.csv.

Run:  .venv/bin/python run_grid.py
Smoke: QUICK_TICKS=500 .venv/bin/python run_grid.py   (short ticks for testing)
Resume: existing run files are skipped; summary.csv is rebuilt from all files.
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
OUT = "data/grid_runs"

GRID = {
    "dots": [400, 1500],
    "switch_rate": [0.005, 0.02, 0.05],
    "influence": [0.0, 0.9],
    "neighborhood": [25],
    "stiffness": [0.3, 1.2],
    "damping": [0.75, 0.95],
    "center_pull": [0.0, 0.0005],
    "sim_w": [880],
}

if os.environ.get("QUICK_TICKS"):
    TICKS = int(os.environ["QUICK_TICKS"])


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
        "final": round(float(price[-1]), 4),
        "mean": round(float(m), 4),
        "std": round(float(s), 4),
        "min": round(float(price.min()), 4),
        "max": round(float(price.max()), 4),
        "max_dd_pct": round(float(dd.min()) * 100, 3),
        "kurtosis": round(float(kurt), 3),
        "acf1_ret": round(acf1, 4),
        "acf1_abs": round(acf1a, 4),
    }


def run_one(job):
    idx, params = job
    path = f"{OUT}/run_{idx:04d}.npz"
    np.random.seed(1000 + idx)
    w = tug.new_world(params["dots"], params["sim_w"])
    t0 = time.perf_counter()
    for _ in range(TICKS):
        tug.step(w,
                 params["switch_rate"], params["influence"], params["neighborhood"],
                 params["stiffness"], params["damping"], params["center_pull"])
    runtime = time.perf_counter() - t0
    hist = np.asarray(w["history"], dtype=np.float32)
    stats = stats_of(hist)
    stats["crossings"] = int(w["crossings"])
    np.savez_compressed(
        path, history=hist,
        params_json=np.array(json.dumps(params)),
        stats_json=np.array(json.dumps({**stats, "runtime_s": round(runtime, 1)})),
    )
    return {"idx": idx, "file": path, "runtime_s": round(runtime, 1), **stats}


def rebuild_summary():
    import csv
    rows = []
    for f in sorted(os.listdir(OUT)):
        if not f.endswith(".npz"):
            continue
        z = np.load(f"{OUT}/{f}")
        rows.append({"idx": int(f[4:8]), "file": f"{OUT}/{f}",
                     **json.loads(z["params_json"].item()),
                     **json.loads(z["stats_json"].item())})
    keys = list(rows[0].keys()) if rows else []
    with open(f"{OUT}/summary.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    keys = list(GRID.keys())
    jobs = []
    for i, combo in enumerate(itertools.product(*GRID.values())):
        path = f"{OUT}/run_{i:04d}.npz"
        if os.path.exists(path):
            continue  # resume support
        jobs.append((i, dict(zip(keys, combo))))
    total = len(jobs) + sum(1 for i in range(len(list(itertools.product(*GRID.values()))))
                            if os.path.exists(f"{OUT}/run_{i:04d}.npz"))
    print(f"plan: {total} runs x {TICKS} ticks ({YEARS}y), "
          f"{len(jobs)} to run, workers={max(1, os.cpu_count() - 1)}", flush=True)

    t0 = time.perf_counter()
    workers = max(1, (os.cpu_count() or 2) - 1)
    with mp.Pool(workers) as pool:
        done = 0
        for res in pool.imap_unordered(run_one, jobs):
            done += 1
            print(f"[{done}/{len(jobs)}] idx {res['idx']} runtime {res['runtime_s']}s "
                  f"final {res['final']} dd {res['max_dd_pct']}% kurt {res['kurtosis']}",
                  flush=True)
    rows = rebuild_summary()
    print(f"DONE: {len(rows)} runs, wall {(time.perf_counter() - t0) / 60:.1f} min, "
          f"summary at {OUT}/summary.csv", flush=True)


if __name__ == "__main__":
    main()
