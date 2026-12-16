"""Tug of War v0 — dots, two teams, one rope.

Each dot is an agent. It wanders a 2D box, drifts toward its team's side of
the rope, and can switch teams. The rope knot moves with the pressure
difference between the two teams, like two gases pushing a wall.
"""

import time

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

W, H = 960, 540
CENTER = W // 2
ROPE_Y = H // 2
MARGIN = 40  # how far the knot may travel from center

LEFT_COLOR = (230, 80, 70)
RIGHT_COLOR = (70, 140, 240)
BG = (18, 18, 24)
ROPE_COLOR = (95, 95, 108)
KNOT_COLOR = (250, 210, 90)

st.set_page_config(page_title="Tug of War v0", layout="wide")
st.title("Tug of War — dots choosing sides")
st.caption("Every dot is an agent. It wanders, drifts toward its own side, "
           "and copies nearby dots on the other team when switching.")


def new_world(n):
    rng = np.random.default_rng()
    return {
        "n": n,
        "x": rng.uniform(0, W, n),
        "y": rng.uniform(0, H, n),
        "team": rng.integers(0, 2, n),      # 0 = left team, 1 = right team
        "cross_to": np.zeros(n, dtype=int), # 0 none, -1 walking left, +1 walking right
        "knot_x": float(CENTER),
        "knot_v": 0.0,
        "crossings": 0,
        "rng": rng,
    }


def step(w, consider, influence, radius, stiffness, damping):
    """One tick of the simulation."""
    n = w["n"]
    x, y, team, cross = w["x"], w["y"], w["team"], w["cross_to"]
    rng = w["rng"]
    knot = w["knot_x"]

    # --- movement: random wander + drift toward own side ---
    x += rng.normal(0.0, 2.0, n)
    y += rng.normal(0.0, 2.0, n)
    side = np.where(team == 0, -1.0, 1.0)
    x += np.where(cross == 0, side * 1.5, 0.0)  # only non-crossing dots drift
    x[:] = np.clip(x, 6, W - 6)
    y[:] = np.clip(y, 6, H - 6)

    # --- walking across the rope ---
    idx = np.where(cross != 0)[0]
    if idx.size:
        x[idx] += cross[idx] * 6.0
        to_right = cross[idx] == 1
        passed = np.where(to_right, x[idx] >= knot + 6, x[idx] <= knot - 6)
        done = idx[passed]
        team[done] = (cross[done] == 1).astype(int)
        cross[done] = 0
        w["crossings"] += int(done.size)

    # --- switch decision: consider, then copy the neighborhood ---
    free = cross == 0
    fi = np.where(free)[0]
    if fi.size:
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        near = (dx * dx + dy * dy) < radius * radius
        other = team[None, :] != team[:, None]
        frac = (near & other).sum(axis=1) / np.maximum(near.sum(axis=1), 1)

        p_switch = (1.0 - influence) + influence * frac
        decide = free & (rng.random(n) < consider)
        switch = decide & (rng.random(n) < p_switch)
        cross[switch] = np.where(team[switch] == 0, 1, -1)

    # --- rope: pressure difference moves the knot ---
    pressure = ((team == 1).sum() - (team == 0).sum()) / n
    w["knot_v"] += pressure * stiffness
    w["knot_v"] -= (knot - CENTER) * 0.0005   # gentle pull back to center
    w["knot_v"] *= damping
    w["knot_x"] = float(np.clip(knot + w["knot_v"], MARGIN, W - MARGIN))


def draw(w):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.line((0, ROPE_Y, W, ROPE_Y), fill=ROPE_COLOR, width=3)
    d.line((CENTER, ROPE_Y - 14, CENTER, ROPE_Y + 14), fill=(60, 60, 70), width=2)

    for i in range(w["n"]):
        px, py = w["x"][i], w["y"][i]
        color = LEFT_COLOR if w["team"][i] == 0 else RIGHT_COLOR
        d.ellipse((px - 5, py - 5, px + 5, py + 5), fill=color)

    kx = w["knot_x"]
    d.ellipse((kx - 9, ROPE_Y - 9, kx + 9, ROPE_Y + 9), fill=KNOT_COLOR)
    return img


# --- session state ---
ss = st.session_state
if "running" not in ss:
    ss.running = False
if "w" not in ss:
    ss.w = new_world(150)

# --- UI: stats + canvas in the center, controls below ---
ph_stats = st.empty()
ph_canvas = st.empty()

b1, b2, _ = st.columns([1, 1, 5])
with b1:
    play_btn = st.button("⏸ Pause" if ss.running else "▶ Play")
with b2:
    reset_btn = st.button("↺ Reset")

col = st.columns(2)
with col[0]:
    n_agents = st.slider("Number of dots", 20, 500, 150, 10)
    consider = st.slider("Switch rate", 0.0, 0.10, 0.02, 0.005,
                         help="Chance per tick a dot considers switching teams.")
    influence = st.slider("Neighbor influence", 0.0, 1.0, 0.70, 0.05,
                          help="0 = pure random switching, 1 = fully copy the neighborhood.")
    radius = st.slider("Neighborhood size", 5, 60, 25, 5)
with col[1]:
    stiffness = st.slider("Rope stiffness", 0.0, 2.0, 0.6, 0.05)
    damping = st.slider("Rope damping", 0.50, 0.98, 0.92, 0.01)
    fps = st.slider("Speed (frames/sec)", 5, 60, 24, 1)

# --- logic ---
if play_btn:
    ss.running = not ss.running
if reset_btn:
    ss.w = new_world(n_agents)
    ss.running = False
if ss.w["n"] != n_agents:  # slider changed: fresh world with new size
    ss.w = new_world(n_agents)

w = ss.w
ph_canvas.image(draw(w), width="stretch")
left_n = int((w["team"] == 0).sum())
right_n = int((w["team"] == 1).sum())
knot_off = int(w["knot_x"] - CENTER)
ph_stats.caption(
    f"Left {left_n} • Right {right_n} • knot {knot_off:+d} px • total crossings {w['crossings']}"
)

if ss.running:
    step(w, consider, influence, radius, stiffness, damping)
    time.sleep(1.0 / fps)
    st.rerun()
