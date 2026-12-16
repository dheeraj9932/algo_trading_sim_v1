"""Streamlit report: explore tug-of-war experiments (grid + phase map + shocks).

Run: .venv/bin/streamlit run report.py
Data: data/grid_runs/*.npz + data/exp_*/run_*.npz (from run_grid.py / experiments.py)
Histories are loaded lazily per selection; summaries load eagerly.
"""

import glob
import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA_GLOB = ["data/grid_runs/run_*.npz", "data/exp_b/run_*.npz", "data/exp_c/run_*.npz",
             "data/exp_d/run_*.npz"] + sorted(glob.glob("data/exp_e_s*/run_*.npz"))
YEARS = 20
HPY = 8760  # hours per simulated year

st.set_page_config(page_title="Tug of War — Experiment Report", layout="wide")
st.title("Tug of War — experiment report")
st.caption(f"{YEARS}-year runs (1 tick = 1 simulated hour). All plots interactive. "
           "Configure in the sidebar.")


@st.cache_data
def load_summary():
    rows = []
    for path in sorted(sum([glob.glob(g) for g in DATA_GLOB], [])):
        z = np.load(path)
        params = json.loads(str(z["params_json"]))
        stats = json.loads(str(z["stats_json"]))
        params["idx"] = int(os.path.basename(path)[4:8])
        params["source"] = os.path.dirname(path).split("/")[-1]
        params["file"] = path
        rows.append({**params, **stats})
    return pd.DataFrame(rows)


@st.cache_data
def load_history(path):
    return np.load(path)["history"].astype(np.float32)


@st.cache_data
def detect_regimes(path, smooth_win=168, pct=0.015):
    """Zigzag pivots on the smoothed price. Returns list of dicts:
    bear onsets (peaks that start a >=pct decline) with pre-onset features."""
    hist = load_history(path)
    p = 100.0 + hist.astype(np.float64) / 100.0
    if len(p) < smooth_win * 4:
        return pd.DataFrame()
    k = np.ones(smooth_win) / smooth_win
    s = np.convolve(p, k, mode="valid")
    s_off = smooth_win // 2  # align smoothed index to price index
    pivots = [0]
    direction = 0
    for i in range(1, len(s)):
        last = pivots[-1]
        chg = (s[i] - s[last]) / s[last]
        if direction == 0 and abs(chg) >= pct:
            direction = np.sign(chg)
            pivots.append(i)
        elif direction > 0 and s[i] >= s[pivots[-1]]:
            pivots[-1] = i
        elif direction < 0 and s[i] <= s[pivots[-1]]:
            pivots[-1] = i
        elif direction > 0 and chg <= -pct:
            pivots.append(i)
            direction = -1.0
        elif direction < 0 and chg >= pct:
            pivots.append(i)
            direction = 1.0
    rets = np.diff(p) / p[:-1]
    dmax = p / np.maximum.accumulate(p) - 1.0
    feats, events = [], []
    for a, b in zip(pivots[:-1], pivots[1:]):
        if s[a] < s[b]:
            continue  # only peaks -> bear onsets
        mag = (s[a] - s[b]) / s[a] * 100.0
        t0 = max(0, a + s_off - 336)   # 14 days before onset
        pre = slice(t0, a + s_off)
        r_pre = rets[pre]
        if len(r_pre) < 48:
            continue
        sd = np.convolve(np.abs(rets), k, mode="valid")
        feat = {
            "pre_vol": float(r_pre.std()),
            "pre_slope": float((s[a] - s[max(0, a - 336)]) / 336 * 24),  # per day
            "pre_dd": float(dmax[a + s_off] * 100),
            "pre_chop": int(np.sum(np.diff(np.sign(
                np.convolve(rets, np.ones(24) / 24, mode="valid")[pre.start:pre.stop])) != 0)),
        }
        feats.append(feat)
        events.append({"onset_h": a + s_off, "magnitude_pct": mag,
                       "duration_h": (b - a) * 1})
    df = pd.DataFrame(events)
    for c in feats[0] if feats else []:
        df[c] = [f[c] for f in feats]
    return df


df_all = load_summary()
if df_all.empty:
    st.error("No runs found. Run run_grid.py / experiments.py first.")
    st.stop()

PARAMS = ["dots", "switch_rate", "influence", "neighborhood",
          "stiffness", "damping", "center_pull", "sim_w"]

# ---------- sidebar: filters + plot configuration ----------
st.sidebar.header("Filter runs")
fdf = df_all.copy()
for key in ["source"] + PARAMS:
    vals = sorted(fdf[key].dropna().unique())
    if len(vals) > 1:
        choice = st.sidebar.selectbox(key, ["all"] + [str(v) for v in vals], key=f"f_{key}")
        if choice != "all":
            fdf = fdf[fdf[key].astype(str) == choice]

st.sidebar.header("Plot configuration")
if fdf.empty:
    st.sidebar.error("No runs match the current filters.")
    st.warning("No runs match the current filters — loosen a filter.")
    st.stop()

overlay_all = st.sidebar.toggle("Overlay all filtered runs", value=False, key="overlay",
                                help="Loads every filtered history (bounded to 60).")
filtered = fdf if len(fdf) <= 60 else fdf.sample(60, random_state=0)
sel_label = st.sidebar.selectbox(
    "Focus run",
    [f"idx {r.idx} [{r.source}]  (dots={r.dots:.0f}, sw={r.switch_rate}, inf={r.influence}, "
     f"st={r.stiffness}, dm={r.damping}, cp={r.center_pull})"
     for r in fdf.itertuples()],
    key="focus",
)
sel_idx = int(sel_label.split("idx ")[1].split(" ")[0])
sel_source = sel_label.split("[")[1].split("]")[0]
focus_row = fdf[(fdf["idx"] == sel_idx) & (fdf["source"] == sel_source)].iloc[0]

roll_win = st.sidebar.slider("Rolling window (hours)", 24, 8760, 720, 24, key="roll")
ds = st.sidebar.slider("Downsample price (1 = every hour)", 1, 100, 5, key="ds")
norm = st.sidebar.radio("Price axis", ["raw (start=100)", "normalized (start=0)"], key="norm")
log_hist_y = st.sidebar.toggle("Histogram log y", value=True, key="logy")
bins = st.sidebar.slider("Histogram bins", 20, 300, 120, 10, key="bins")
acf_lags = st.sidebar.slider("ACF lags (days)", 1, 90, 30, 1, key="acf")
metric = st.sidebar.selectbox(
    "Phase-map metric", ["std", "kurtosis", "acf1_abs", "mean_abs_offset",
                         "crossings", "max_dd_pct", "acf1_ret"], key="metric")

focus_hist = load_history(focus_row["file"])


def price_of(hist, normalize):
    p = 100.0 + hist.astype(np.float64) / 100.0
    return p if not normalize else p - p[0]


def year_axis(fig):
    fig.update_xaxes(tickvals=[i * HPY for i in range(YEARS + 1)],
                     ticktext=[f"y{i}" for i in range(YEARS + 1)])
    return fig


tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    ["Price", "Returns & Volatility", "Tails & Memory", "Drawdown",
     "Phase diagram", "Regime shifts", "Shock tests"])

with tab1:
    show_rolling = st.checkbox("Show rolling mean", value=True)
    if overlay_all:
        fig = go.Figure()
        for _, r in filtered.iterrows():
            p = price_of(load_history(r["file"]), norm == "normalized (start=0)")
            step = max(1, len(p) // 2000)
            fig.add_trace(go.Scattergl(x=np.arange(len(p))[::step], y=p[::step],
                                       mode="lines", name=f"idx {r['idx']}",
                                       line=dict(width=1), opacity=0.7))
        fig.update_layout(height=520, title=f"{len(filtered)} filtered runs overlaid")
        st.plotly_chart(year_axis(fig), width="stretch")
    else:
        p = price_of(focus_hist, norm == "normalized (start=0)")
        step = max(1, len(p) // (24000 // ds) if ds == 1 else ds)
        fig = go.Figure(go.Scattergl(x=np.arange(len(p))[::step], y=p[::step],
                                     mode="lines", line=dict(width=1), name="price"))
        if show_rolling and not (norm == "normalized (start=0)"):
            r_mean = np.convolve(p, np.ones(roll_win) / roll_win, mode="valid")
            fig.add_trace(go.Scattergl(x=np.arange(len(r_mean)), y=r_mean, mode="lines",
                                       name=f"rolling mean {roll_win}h",
                                       line=dict(width=2, color="orange")))
        fig.update_layout(height=520,
                          title=f"idx {sel_idx} [{sel_source}] — {YEARS}-year price history")
        st.plotly_chart(year_axis(fig), width="stretch")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Final", f"{focus_row['final']:.2f}")
    c2.metric("Mean", f"{focus_row['mean']:.2f}")
    c3.metric("Std", f"{focus_row['std']:.3f}")
    c4.metric("Max drawdown", f"{focus_row['max_dd_pct']}%")
    c5.metric("Crossings", f"{int(focus_row['crossings']):,}")

with tab2:
    p = 100.0 + focus_hist.astype(np.float64) / 100.0
    rets = np.diff(p) / p[:-1] * 100.0
    h = go.Figure(go.Histogram(x=rets, nbinsx=bins))
    if log_hist_y:
        h.update_yaxes(type="log")
    h.update_layout(height=380, title=f"Hourly returns (%) — idx {sel_idx}")
    st.plotly_chart(h, width="stretch")
    rv = np.convolve(np.abs(rets), np.ones(roll_win) / roll_win, mode="valid")
    f2 = go.Figure(go.Scattergl(x=np.arange(len(rv)), y=rv, mode="lines",
                                line=dict(width=1, color="red")))
    f2.update_layout(height=320,
                     title=f"Rolling |return| ({roll_win}h window) — volatility clustering")
    st.plotly_chart(f2, width="stretch")

with tab3:
    r_ = rets - rets.mean()
    var = (r_ ** 2).mean()
    acf = [float((r_[:-k] * r_[k:]).mean() / var) for k in range(1, acf_lags * 24 + 1)]
    ar_ = np.abs(rets) - np.abs(rets).mean()
    avar = (ar_ ** 2).mean()
    acfa = [float((ar_[:-k] * ar_[k:]).mean() / avar) for k in range(1, acf_lags * 24 + 1)]
    f3 = go.Figure()
    f3.add_trace(go.Bar(x=list(range(1, len(acf) + 1)), y=acf, name="returns",
                        marker_color="green"))
    f3.add_trace(go.Bar(x=list(range(1, len(acfa) + 1)), y=acfa, name="|returns|",
                        marker_color="purple"))
    f3.update_layout(barmode="overlay", height=400,
                     title=f"ACF, lags 1..{acf_lags}d (returns vs |returns|)")
    st.plotly_chart(f3, width="stretch")
    st.caption("Real markets: returns ACF ~ 0, |returns| ACF decays slowly.")
    kk = go.Figure(go.Bar(
        x=[f"idx {int(r['idx'])}" for _, r in fdf.iterrows()],
        y=[r["kurtosis"] for _, r in fdf.iterrows()], marker_color="steelblue"))
    kk.update_layout(height=350, title="Excess kurtosis per run (fat tails > 0)")
    st.plotly_chart(kk, width="stretch")

with tab4:
    f4 = go.Figure()
    if overlay_all:
        for _, r in filtered.iterrows():
            p = 100.0 + load_history(r["file"]).astype(np.float64) / 100.0
            dd = (p / np.maximum.accumulate(p) - 1.0) * 100.0
            step = max(1, len(dd) // 4000)
            f4.add_trace(go.Scattergl(x=np.arange(len(dd))[::step], y=dd[::step],
                                      mode="lines", name=f"idx {int(r['idx'])}",
                                      line=dict(width=1)))
    else:
        dd = (p / np.maximum.accumulate(p) - 1.0) * 100.0
        step = max(1, len(dd) // 4000)
        f4.add_trace(go.Scattergl(x=np.arange(len(dd))[::step], y=dd[::step], mode="lines",
                                  name="drawdown", line=dict(width=1),
                                  fill="tozeroy", fillcolor="rgba(255,80,80,0.25)"))
    f4.update_layout(height=480, yaxis_title="drawdown %")
    st.plotly_chart(year_axis(f4), width="stretch")

with tab5:
    st.subheader("Phase map: influence x switch rate")
    pdf = fdf[fdf["source"].isin(["exp_b"] + [d for d in fdf["source"].unique()
                                              if d.startswith("exp_e")])]
    if pdf.empty:
        st.info("No phase-map runs (exp_b) match the current filters.")
    else:
        seed_opts = ["mean of seeds"] + [str(int(s)) for s in sorted(pdf["seed"].dropna().unique())]
        seed_choice = st.selectbox("Seeds", seed_opts, key="ph_seed")
        sub = pdf if seed_choice == "mean of seeds" else pdf[pdf["seed"] == float(seed_choice)]
        piv = sub.pivot_table(index="influence", columns="switch_rate",
                              values=metric, aggfunc="mean")
        hm = px.imshow(piv, aspect="auto", origin="lower",
                       labels=dict(x="switch rate", y="influence", color=metric),
                       title=f"{metric} across the herding transition "
                             f"({len(sub)} runs)")
        st.plotly_chart(hm, width="stretch")
        st.caption("Watch for a sharp boundary: below it the market stays balanced "
                   "(low |offset|), above it majorities lock in (high |offset|). "
                   "That boundary is the phase transition.")
        st.dataframe(piv.round(3), width="stretch", height=380)

with tab6:
    st.subheader("Regime shifts (bear onsets) & pre-shift features")
    st.caption("Zigzag pivots on the smoothed price. A bear onset = peak followed by a "
               ">=" "1.5% decline. Features measured in the 14 days BEFORE the onset.")
    ev_all, srcs = [], []
    prog = st.progress(0.0, text="scanning runs...")
    runs_to_scan = filtered if overlay_all else fdf.head(12)
    for i, (_, r) in enumerate(runs_to_scan.iterrows()):
        d = detect_regimes(r["file"])
        if len(d):
            d["idx"], d["source"] = int(r["idx"]), r["source"]
            ev_all.append(d)
        prog.progress((i + 1) / len(runs_to_scan), text=f"scanned {i + 1}/{len(runs_to_scan)}")
    prog.empty()
    if not ev_all:
        st.info("No regime shifts detected in the scanned runs (threshold too high or "
               "very calm runs).")
    else:
        ev = pd.concat(ev_all, ignore_index=True)
        c1, c2 = st.columns(2)
        c1.metric("Events pooled", len(ev))
        c2.metric("Median magnitude", f"{ev['magnitude_pct'].median():.2f}%")
        feat = st.selectbox("Feature vs ensuing decline",
                            ["pre_vol", "pre_slope", "pre_dd", "pre_chop"], key="feat")
        sc = px.scatter(ev, x=feat, y="magnitude_pct", color="source",
                        hover_data=["idx", "onset_h", "duration_h"],
                        title=f"{feat} before onset vs ensuing decline magnitude")
        st.plotly_chart(sc, width="stretch")
        st.caption(f"Pooled correlation: "
                   f"{ev[feat].corr(ev['magnitude_pct']):+.2f} "
                   "(descriptive probe over simulated data, not a trained model)")
        # event overlay on the focus run
        ev_f = ev[ev["idx"] == sel_idx]
        if len(ev_f):
            pshow = 100.0 + focus_hist.astype(np.float64) / 100.0
            f6 = go.Figure(go.Scattergl(y=pshow[::20], mode="lines", line=dict(width=1)))
            for _, e in ev_f.iterrows():
                f6.add_vline(x=e["onset_h"], line_color="red", opacity=0.5)
            f6.update_layout(height=380, title=f"idx {sel_idx}: red lines = bear onsets "
                                               f"({len(ev_f)} events)")
            st.plotly_chart(year_axis(f6), width="stretch")

with tab7:
    st.subheader("News-shock experiments")
    sdf = fdf[fdf["source"] == "exp_d"]
    if sdf.empty:
        st.info("No shock runs (exp_d) match the current filters.")
    else:
        align = st.slider("Show hours around shock", 720, 4320, 2160, 240, key="shock_win")
        f7 = go.Figure()
        t_half = YEARS * HPY // 2
        for _, r in sdf.iterrows():
            hist = load_history(r["file"]).astype(np.float64)
            lo, hi = max(0, t_half - align), min(len(hist), t_half + align)
            x = np.arange(lo, hi) - t_half
            f7.add_trace(go.Scattergl(x=x, y=hist[lo:hi], mode="lines",
                                      name=f"idx {int(r['idx'])} f{r['shock_frac']} "
                                           f"d{int(r['shock_dir'])}",
                                      line=dict(width=1), opacity=0.8))
        f7.update_layout(height=460, xaxis_title="hours since shock (0 = shock)",
                         yaxis_title="knot offset (px)", title="Offset around the shock")
        st.plotly_chart(f7, width="stretch")
        cols = ["idx", "influence", "switch_rate", "shock_frac", "shock_dir",
                "pre_abs_offset", "post_max_abs", "recovery_h", "crossings"]
        # recovery_h in stored summaries was measured at impact (bug); recompute
        # from history: hours after the excursion peak until |offset| <= 1.2 x pre
        def fix_recovery(r):
            if r["source"] != "exp_d":
                return r["recovery_h"]
            off = np.abs(load_history(r["file"]).astype(np.float64))
            t_half = YEARS * HPY // 2
            pre = off[max(0, t_half - 168):t_half].mean()
            post = off[t_half:t_half + 4320]
            pk = int(np.argmax(post))
            rec = post[pk:] <= max(pre * 1.2, 5.0)
            return int(np.argmax(rec)) + pk if rec.any() else -1
        show_df = sdf.copy()
        show_df["recovery_h"] = show_df.apply(fix_recovery, axis=1)
        st.dataframe(show_df[cols].sort_values(["shock_frac", "recovery_h"]),
                     width="stretch", height=400)
        st.caption("recovery_h = hours after the post-shock excursion peak until "
                   "|offset| is back within 20% of pre-shock level (-1 = never in "
                   "the 6-month window). Recomputed from stored histories.")

st.subheader("All runs (filtered)")
show = fdf.drop(columns=["file"]) if "file" in fdf.columns else fdf
st.dataframe(show, width="stretch", height=500)
st.download_button("Download summary CSV", fdf.to_csv(index=False).encode(),
                   "summary_filtered.csv", "text/csv")
st.caption(f"{len(fdf)} of {len(df_all)} runs shown. Sources: "
           f"{sorted(fdf['source'].unique())}")
