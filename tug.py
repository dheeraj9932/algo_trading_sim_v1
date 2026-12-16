"""Tug of War v2.1 — desktop (pygame), grid layout, GPU hook included.

Layout (3x3 grid of the window):
- top-left  2/3 x 2/3 : the two plots (recent + total history)
- top-right 1/3 x 1/3 : the simulation (the world is bigger than the cell,
                        so it is scaled to fit, like a minimap)
- right, lower 1/3 x 1/3 and the full-width bottom 1/3 : controls

Controls: SPACE play/pause, R reset, Q/ESC quit, drag sliders with mouse.
Window is resizable/minimizable under Hyprland (Omarchy); rendering scales.
Backend: cupy (GPU) if installed and an NVIDIA GPU is present, else numpy.
"""

import time

import numpy as np  # host-side fallback / array helpers

try:
    import cupy as xp  # GPU backend: pip install cupy-cuda12x (NVIDIA GPU required)
    BACKEND = "cupy GPU"

    def to_cpu(a):
        return xp.asnumpy(a)
except Exception:
    xp = np
    BACKEND = "numpy CPU"

    def to_cpu(a):
        return np.asarray(a)

import pygame

LW, LH = 1440, 760             # logical canvas size (scaled to window)
PLOT_W, TOP_H = 960, 507       # top-left 2/3 x 2/3 block: the two plots
SIM_CELL = (960, 0, 480, 253)  # top-right 1/3 x 1/3: simulation minimap
CTRL_A = (960, 253, 480, 254)  # right, lower 1/3 x 1/3: controls
BOTTOM_Y = 507                 # bottom 1/3, full width: controls
DEFAULT_BTN = (LW - 150, BOTTOM_Y + 12, 130, 30)  # clickable "DEFAULT" button
DEFAULT_SIM_W = 880            # simulation space width (slider-controlled)

ROPE_COLOR = (95, 95, 108)
KNOT_COLOR = (250, 210, 90)
LEFT_COLOR = (230, 80, 70)
RIGHT_COLOR = (70, 140, 240)
PRICE_COLOR = (0, 200, 120)
TEXT_COLOR = (200, 200, 210)
DIM_COLOR = (120, 120, 132)
BG = (16, 16, 22)
PANEL_BG = (12, 12, 18)
BORDER = (45, 45, 55)
TICKS_PER_HOUR = 1  # each simulation tick = one simulated hour


def new_world(n, sim_w=DEFAULT_SIM_W):
    return {
        "n": n,
        "sim_w": sim_w,
        "center": sim_w // 2,
        "x": xp.random.uniform(6, sim_w - 6, n).astype(xp.float32),
        "y": xp.random.uniform(6, LH - 6, n).astype(xp.float32),
        "team": xp.random.randint(0, 2, n),   # 0 = left team, 1 = right team
        "cross": xp.zeros(n, dtype=xp.int8),  # 0 none, -1 walking left, +1 walking right
        "knot_x": float(sim_w // 2),
        "knot_v": 0.0,
        "crossings": 0,
        "history": [0.0],  # knot offset from center, one value per tick
        # preallocated buffers: zero per-tick allocation for the O(N) passes
        "noise": xp.empty((2, n), xp.float32),
        "side": xp.empty(n, xp.float32),
        "free": xp.empty(n, xp.bool_),
        "decide": xp.empty(n, xp.bool_),
        "tbuf": xp.empty(n, xp.bool_),
        "cx": xp.empty(n, xp.int32),
        "cy": xp.empty(n, xp.int32),
        "cid": xp.empty(n, xp.int32),
    }


SIDE_LUT = xp.array([-1.5, 1.5], dtype=xp.float32)

_IS_GPU = BACKEND == "cupy GPU"
try:
    np.random.normal(0.0, 1.0, 3, out=np.zeros(3, np.float32))
    _NOISE_F32_OK = True
except TypeError:
    _NOISE_F32_OK = False


def randn2(w):
    """Fill w['noise'] (2,n) with float32 normals, no allocation on numpy."""
    buf = w["noise"]
    if _IS_GPU:
        return xp.random.normal(0.0, 2.0, buf.shape, dtype=xp.float32)
    if _NOISE_F32_OK:
        np.random.normal(0.0, 2.0, buf.shape, out=buf)
    else:
        np.copyto(buf, np.random.normal(0.0, 2.0, buf.shape))
    return buf


def resize_world(w, new_sw):
    """Change the space size without losing history. Offsets rescale with it."""
    old = w["sim_w"]
    if new_sw == old:
        return
    ratio = new_sw / old
    x = to_cpu(w["x"]) * ratio
    w["x"] = xp.asarray(np.clip(x, 6, new_sw - 6).astype(np.float32))
    w["knot_x"] *= ratio
    w["knot_v"] *= ratio
    w["history"] = [h * ratio for h in w["history"]]
    w["sim_w"] = new_sw
    w["center"] = new_sw // 2


def apply_shock(w, frac, direction):
    """News shock: instantly flips a fraction of dots to `direction` (0 left, 1 right).
    Cancels in-flight crossings; the usual drift/copy dynamics take over after."""
    n = w["n"]
    k = max(1, int(frac * n))
    idx = xp.random.choice(n, size=k, replace=False)
    idx = idx[w["team"][idx] != direction]
    w["team"][idx] = direction
    w["cross"][idx] = 0
    return int(idx.size)


def neighbor_fracs(w, di, radius, influence):
    """Fraction of dots within `radius` px that are on the other team, for the
    decided dots only. Spatial hash grid: cost O(N log N + candidates), not O(k*N).
    Matches the dense k x N definition exactly (circle neighborhood, any team)."""
    if influence <= 0.0:
        return None  # p_switch is 1 regardless; skip the whole computation
    x, y, team = w["x"], w["y"], w["team"]
    sim_w = w["sim_w"]
    g = max(float(radius), 1.0)
    gx = int(sim_w // g) + 1
    gy = int(LH // g) + 1
    C = gx * gy
    cx, cy, cid = w["cx"], w["cy"], w["cid"]

    xp.floor_divide(x, g, out=cx, casting="unsafe")
    xp.floor_divide(y, g, out=cy, casting="unsafe")
    xp.multiply(cy, gx, out=cid)
    cid += cx
    order = xp.argsort(cid)                      # dots sorted by cell
    counts = xp.bincount(cid, minlength=C)
    counts = xp.concatenate([counts, xp.zeros(1, counts.dtype)])  # cell C = off-grid
    cum = xp.cumsum(counts)
    start = cum - counts                         # first index of each cell in `order`

    k = int(di.size)
    T = xp.empty((9, k), dtype=xp.int32)
    r = 0
    for dyy in (-1, 0, 1):
        tcy = cy[di] + dyy
        oky = (tcy >= 0) & (tcy < gy)
        for dxx in (-1, 0, 1):
            tcx = cx[di] + dxx
            ok = oky & (tcx >= 0) & (tcx < gx)
            cell = tcy * gx + tcx
            T[r] = xp.where(ok, cell, C)         # off-grid -> empty dump cell
            r += 1
    Tf = T.ravel()
    Df = xp.tile(di, 9)                          # decided dot per candidate slot

    c = counts[Tf]                               # dots per candidate cell (0 off-grid)
    s = start[Tf]
    total = int(c.sum())
    if total == 0:
        return xp.zeros(k, dtype=xp.float32)

    cc = xp.cumsum(c)
    pos = xp.repeat(s - cc + c, c) + xp.arange(total)
    cand = order[pos]                            # candidate dot ids, grouped by slot
    Drep = xp.repeat(Df, c)                      # the deciding dot of each candidate
    dx = x[cand] - x[Drep]
    dy = y[cand] - y[Drep]
    rr = float(radius) * float(radius)
    near = (dx * dx + dy * dy) <= rr             # circle neighborhood, any team

    # per-slot counts via one cumsum each (den = all near, num = near & other team)
    vn = xp.concatenate([xp.zeros(1, xp.int64), xp.cumsum(near.astype(xp.int64))])
    den_flat = vn[cc] - vn[cc - c]
    vo = xp.concatenate([xp.zeros(1, xp.int64),
                         xp.cumsum((near & (team[cand] != team[Drep])).astype(xp.int64))])
    num_flat = vo[cc] - vo[cc - c]

    num = num_flat.reshape(9, k).sum(axis=0)
    den = den_flat.reshape(9, k).sum(axis=0)
    return num / xp.maximum(den, 1)


def step(w, consider, influence, radius, stiffness, damping, tension):
    """One tick."""
    n = w["n"]
    sim_w, center = w["sim_w"], w["center"]
    x, y, team, cross = w["x"], w["y"], w["team"], w["cross"]
    knot = w["knot_x"]

    # movement: random wander + drift toward own side (all buffer-reused)
    noise = randn2(w)
    x += noise[0]
    y += noise[1]
    xp.take(SIDE_LUT, team, out=w["side"])
    xp.equal(cross, 0, out=w["free"])
    xp.add(x, w["side"], out=x, where=w["free"])
    xp.clip(x, 6, sim_w - 6, out=x)
    xp.clip(y, 6, LH - 6, out=y)

    # walking across the rope
    idx = xp.flatnonzero(cross)
    if idx.size:
        x[idx] += cross[idx].astype(xp.float32) * 6.0
        to_right = cross[idx] == 1
        passed = xp.where(to_right, x[idx] >= knot + 6, x[idx] <= knot - 6)
        done = idx[passed]
        team[done] = (cross[done] == 1).astype(xp.int64)
        cross[done] = 0
        w["crossings"] += int(done.size)

    # switch decision: who considers, then grid lookup only for those dots
    decide = w["decide"]
    xp.less(xp.random.random(n), consider, out=decide)
    decide &= w["free"]
    di = xp.flatnonzero(decide)
    if di.size:
        frac = neighbor_fracs(w, di, radius, influence)
        if frac is None:                          # influence 0 -> pure coin flip
            p_switch = xp.ones(di.size, dtype=xp.float32)
        else:
            p_switch = (1.0 - influence) + influence * frac
        sw = di[xp.random.random(di.size) < p_switch]
        if sw.size:
            cross[sw] = xp.where(team[sw] == 0, 1, -1).astype(xp.int8)

    # rope: pressure difference moves the knot
    xp.equal(team, 1, out=w["tbuf"])
    right = int(w["tbuf"].sum())
    pressure = (2 * right - n) / n
    w["knot_v"] += pressure * stiffness
    w["knot_v"] -= (knot - center) * tension   # anchor to the start price (0 = free)
    w["knot_v"] *= damping
    w["knot_x"] = float(xp.clip(knot + w["knot_v"], 60, sim_w - 60))
    w["history"].append(w["knot_x"] - center)


def draw_sim(surface, w):
    """Draw the world onto its own full-size surface (scaled into the UI later)."""
    sim_w = w["sim_w"]
    rope_y = LH // 2
    surface.fill(BG)
    pygame.draw.line(surface, ROPE_COLOR, (0, rope_y), (sim_w, rope_y), 3)
    pygame.draw.line(surface, (60, 60, 70), (w["center"], rope_y - 14),
                     (w["center"], rope_y + 14), 2)

    xs, ys = to_cpu(w["x"]), to_cpu(w["y"])
    teams = to_cpu(w["team"])
    for i in range(w["n"]):
        color = LEFT_COLOR if teams[i] == 0 else RIGHT_COLOR
        pygame.draw.circle(surface, color, (float(xs[i]), float(ys[i])), 5)

    pygame.draw.circle(surface, KNOT_COLOR, (w["knot_x"], rope_y), 10)


def fmt_time(hours):
    """Adaptive time label: hours -> days -> months -> years."""
    if hours < 24:
        return f"{hours:.0f}h"
    if hours < 720:  # 30 days
        d = hours / 24
        return f"{d:.1f}d" if d < 10 else f"{d:.0f}d"
    if hours < 8760:  # 365 days
        m = hours / 720
        return f"{m:.1f}mo" if m < 10 else f"{m:.0f}mo"
    y = hours / 8760
    return f"{y:.1f}y" if y < 10 else f"{y:.0f}y"


def draw_line_chart(surface, rect, offsets, font, title, xlabels=None):
    """Stock-style chart of knot offsets. Right = up, left = down, start = 100."""
    px, py, pw, ph = rect
    pygame.draw.rect(surface, PANEL_BG, (px, py, pw, ph))
    pygame.draw.rect(surface, BORDER, (px, py, pw, ph), 1)

    prices = [100.0 + h / 100.0 for h in offsets]
    lo, hi = min(prices), max(prices)
    if hi - lo < 0.4:
        mid = (hi + lo) / 2
        lo, hi = mid - 0.2, mid + 0.2
    pad = (hi - lo) * 0.1
    lo, hi = lo - pad, hi + pad

    def ymap(p):
        return py + (hi - p) / (hi - lo) * ph

    # baseline at the starting price (100.0 = knot at center)
    if lo <= 100.0 <= hi:
        yb = ymap(100.0)
        pygame.draw.line(surface, (70, 70, 82), (px + 6, yb), (px + pw - 6, yb), 1)
        surface.blit(font.render("start", True, DIM_COLOR), (px + 8, yb - 14))

    # vertical time gridlines + labels (total history only)
    if xlabels:
        for frac, text in xlabels:
            gx = px + 6 + frac * (pw - 12)
            pygame.draw.line(surface, (40, 40, 50), (gx, py + 2), (gx, py + ph - 2), 1)
            tx = gx + 2
            tw = font.size(text)[0]
            if tx + tw > px + pw - 2:  # keep the last label inside the box
                tx = px + pw - 2 - tw
            surface.blit(font.render(text, True, DIM_COLOR), (tx, py + ph - 14))

    if len(prices) > 1:
        step_x = (pw - 12) / max(len(prices) - 1, 1)
        pts = [(px + 6 + i * step_x, ymap(p)) for i, p in enumerate(prices)]
        pygame.draw.lines(surface, PRICE_COLOR, False, pts, 2)
        lx, ly = pts[-1]
        pygame.draw.circle(surface, (255, 255, 255), (int(lx), int(ly)), 3)
        surface.blit(font.render(f"{prices[-1]:.2f}", True, TEXT_COLOR), (lx - 24, ly - 18))

    surface.blit(font.render(title, True, DIM_COLOR), (px + 8, py + 6))


def draw_plots(surface, w, font):
    hist = w["history"]
    draw_line_chart(surface, (10, 10, PLOT_W // 2 - 15, TOP_H - 20),
                    hist[-600:], font, "RECENT (last 600h)")
    span = max(len(hist) - 1, 0) * TICKS_PER_HOUR
    stride = max(1, len(hist) // 380)
    offs = hist[::stride]
    if offs[-1] != hist[-1]:
        offs.append(hist[-1])
    xlabels = [(f, fmt_time(f * span)) for f in (0.0, 0.25, 0.5, 0.75, 1.0)] if span > 0 else None
    draw_line_chart(surface, (PLOT_W // 2 + 5, 10, PLOT_W // 2 - 15, TOP_H - 20),
                    offs, font, f"TOTAL HISTORY (t={fmt_time(span)})", xlabels)


def draw_sim_cell(surface, sim_surf, w, font):
    """Scale the full-size world surface into the top-right cell, like a minimap."""
    cx, cy, cw, ch = SIM_CELL
    pygame.draw.rect(surface, BG, (cx, cy, cw, ch))
    scale = min(cw / w["sim_w"], ch / LH)
    tw, th = int(w["sim_w"] * scale), int(LH * scale)
    scaled = pygame.transform.smoothscale(sim_surf, (tw, th))
    surface.blit(scaled, (cx + (cw - tw) // 2, cy + (ch - th) // 2))
    pygame.draw.rect(surface, BORDER, (cx, cy, cw, ch), 1)
    surface.blit(font.render("SIMULATION", True, DIM_COLOR), (cx + 8, cy + 6))


class Slider:
    def __init__(self, label, vmin, vmax, value, fmt="{:.2f}"):
        self.label, self.vmin, self.vmax, self.value = label, vmin, vmax, value
        self.fmt = fmt
        self.x, self.y, self.w = 0, 0, 200  # positions assigned in draw_controls
        self.drag = False

    def _pos_to_val(self, mx):
        t = max(0.0, min(1.0, (mx - self.x) / self.w))
        return self.vmin + t * (self.vmax - self.vmin)

    def handle_event(self, etype, mx, my):
        tx, ty = self.x, self.y + 8
        if etype == pygame.MOUSEBUTTONDOWN:
            if tx - 8 <= mx <= tx + self.w + 8 and ty - 8 <= my <= ty + 16:
                self.drag = True
                self.value = self._pos_to_val(mx)
        elif etype == pygame.MOUSEMOTION and self.drag:
            self.value = self._pos_to_val(mx)
        elif etype == pygame.MOUSEBUTTONUP and self.drag:
            self.drag = False

    def draw(self, surface, font):
        surface.blit(font.render(self.label, True, DIM_COLOR), (self.x, self.y - 16))
        ty = self.y + 8
        pygame.draw.line(surface, (60, 60, 72), (self.x, ty), (self.x + self.w, ty), 4)
        t = (self.value - self.vmin) / (self.vmax - self.vmin)
        kx = int(self.x + t * self.w)
        pygame.draw.circle(surface, TEXT_COLOR, (kx, ty), 8)
        surface.blit(font.render(self.fmt.format(self.value), True, TEXT_COLOR),
                     (self.x + self.w + 12, ty - 9))


def make_sliders():
    return {s.label: s for s in [
        Slider("dots", 50, 5000, 400, "{:.0f}"),
        Slider("switch rate", 0.0, 0.10, 0.02, "{:.3f}"),
        Slider("neighbor influence", 0.0, 1.0, 0.70),
        Slider("neighborhood px", 5, 80, 25, "{:.0f}"),
        Slider("rope stiffness", 0.0, 2.0, 0.60),
        Slider("rope damping", 0.50, 0.98, 0.92),
        Slider("center pull", 0.0, 0.01, 0.0, "{:.4f}"),
        Slider("sim width", 600, 2400, DEFAULT_SIM_W, "{:.0f}"),
        Slider("ticks/frame", 1, 500, 1, "{:.0f}"),
    ]}


# 4 sliders in the right-middle cell, 5 sliders in the bottom band
GROUP_A = ["dots", "switch rate", "neighbor influence", "neighborhood px"]
GROUP_B = ["rope stiffness", "rope damping", "center pull", "sim width", "ticks/frame"]


def reset_defaults(sliders):
    """All sliders to the midpoint of their range, except center pull = 0."""
    for s in sliders.values():
        s.value = (s.vmin + s.vmax) / 2.0
        s.drag = False
    sliders["center pull"].value = 0.0


def draw_controls(surface, w, sliders, font, font_big, running, fps_actual, tps):
    ax, ay, aw, ah = CTRL_A
    pygame.draw.rect(surface, PANEL_BG, (ax, ay, aw, ah))
    pygame.draw.rect(surface, PANEL_BG, (0, BOTTOM_Y, LW, LH - BOTTOM_Y))

    # right-middle cell: 4 sliders stacked in one column
    for i, label in enumerate(GROUP_A):
        s = sliders[label]
        s.x = ax + 15
        s.y = ay + 55 + i * 44
    for label in GROUP_A:
        sliders[label].draw(surface, font)

    # bottom band: 5 sliders in one row
    for i, label in enumerate(GROUP_B):
        s = sliders[label]
        s.x = 20 + i * 285
        s.y = BOTTOM_Y + 55
    for label in GROUP_B:
        sliders[label].draw(surface, font)

    # stats + hints
    left_n = int((w["team"] == 0).sum())
    right_n = int((w["team"] == 1).sum())
    y0 = BOTTOM_Y + 105
    lines = [
        f"LEFT {left_n}   RIGHT {right_n}   crossings {w['crossings']}",
        f"fps {fps_actual:.0f}   ticks/s {tps:,.0f}   {'RUNNING' if running else 'PAUSED'}",
        f"backend {BACKEND}",
    ]
    for i, line in enumerate(lines):
        surface.blit(font.render(line, True, TEXT_COLOR), (20, y0 + i * 24))
    surface.blit(font_big.render("SPACE play/pause • R reset • F fast-forward • D default • Q quit", True, DIM_COLOR),
                 (20, LH - 40))

    # clickable DEFAULT button (top-right of the bottom band)
    bx, by, bw, bh = DEFAULT_BTN
    pygame.draw.rect(surface, (30, 30, 40), (bx, by, bw, bh))
    pygame.draw.rect(surface, BORDER, (bx, by, bw, bh), 1)
    label = font_big.render("DEFAULT", True, TEXT_COLOR)
    surface.blit(label, (bx + (bw - label.get_width()) // 2, by + (bh - label.get_height()) // 2))


def render(canvas, screen, sim_surf, w, sliders, font, font_big, running, fps_actual, tps):
    draw_sim(sim_surf, w)
    canvas.fill(BG)
    draw_plots(canvas, w, font)
    draw_sim_cell(canvas, sim_surf, w, font)
    draw_controls(canvas, w, sliders, font, font_big, running, fps_actual, tps)
    win_w, win_h = screen.get_size()
    if (win_w, win_h) != canvas.get_size():
        screen.blit(pygame.transform.smoothscale(canvas, (win_w, win_h)), (0, 0))
    else:
        screen.blit(canvas, (0, 0))
    pygame.display.flip()


def main():
    pygame.init()
    screen = pygame.display.set_mode((LW, LH), pygame.RESIZABLE)
    pygame.display.set_caption("Tug of War v2.1")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 18)
    font_big = pygame.font.SysFont(None, 22)

    sliders = make_sliders()
    w = new_world(int(sliders["dots"].value), int(sliders["sim width"].value))
    running = True
    canvas = pygame.Surface((LW, LH))
    sim_surf = pygame.Surface((w["sim_w"], LH))
    ticks_acc = 0
    last_report = time.perf_counter()
    tps = 0.0

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_ESCAPE, pygame.K_q):
                    pygame.quit()
                    return
                if e.key == pygame.K_SPACE:
                    running = not running
                if e.key == pygame.K_r:
                    w = new_world(int(sliders["dots"].value), int(sliders["sim width"].value))
                    sim_surf = pygame.Surface((w["sim_w"], LH))
                if e.key == pygame.K_d:
                    reset_defaults(sliders)
                if e.key == pygame.K_f:  # fast-forward: 2000 ticks, no render
                    for _ in range(2000):
                        step(w,
                             sliders["switch rate"].value,
                             sliders["neighbor influence"].value,
                             sliders["neighborhood px"].value,
                             sliders["rope stiffness"].value,
                             sliders["rope damping"].value,
                             sliders["center pull"].value)
                    ticks_acc += 2000
            if e.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION, pygame.MOUSEBUTTONUP):
                win_w, win_h = screen.get_size()
                mx = e.pos[0] * LW / win_w  # window -> logical canvas coords
                my = e.pos[1] * LH / win_h
                if e.type == pygame.MOUSEBUTTONDOWN:
                    bx, by, bw, bh = DEFAULT_BTN
                    if bx <= mx <= bx + bw and by <= my <= by + bh:
                        reset_defaults(sliders)
                for s in sliders.values():
                    s.handle_event(e.type, mx, my)

        n_new = int(sliders["dots"].value)
        sw_new = int(sliders["sim width"].value)
        if sw_new != w["sim_w"]:
            resize_world(w, sw_new)
            sim_surf = pygame.Surface((sw_new, LH))
        if n_new != w["n"]:
            w = new_world(n_new, sw_new)
            sim_surf = pygame.Surface((sw_new, LH))

        now = time.perf_counter()
        if now - last_report >= 1.0:
            tps = ticks_acc / (now - last_report)
            ticks_acc = 0
            last_report = now

        if running:
            for _ in range(int(sliders["ticks/frame"].value)):
                step(w,
                     sliders["switch rate"].value,
                     sliders["neighbor influence"].value,
                     sliders["neighborhood px"].value,
                     sliders["rope stiffness"].value,
                     sliders["rope damping"].value,
                     sliders["center pull"].value)
            ticks_acc += int(sliders["ticks/frame"].value)
            render(canvas, screen, sim_surf, w, sliders, font, font_big, running,
                   clock.get_fps(), tps)
            clock.tick(60)
        else:
            render(canvas, screen, sim_surf, w, sliders, font, font_big, running,
                   clock.get_fps(), tps)
            clock.tick(30)


if __name__ == "__main__":
    main()
