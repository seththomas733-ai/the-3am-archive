"""The 3AM Archive - scene library.

Every scene is a class registered in SCENES by name. The engine (make_short.py)
creates it once per video with:
    scene = Cls(W, H, params, timing)
timing: dict with
    "dur":   scene length in seconds
    "lines": list of {"start", "end", "text", "words": [{"w", "start", "end"}]}
             (times relative to the scene start)
    "word_time(word, line=None)": helper -> first time the word is spoken

Scene API (all optional except static):
    static(ctx)            draw the layers that never change (called once)
    dynamic(ctx, t)        draw moving parts on top of the static layer (per frame)
    has_dynamic            True if dynamic() draws anything
    camera(t) -> (zoom, fx, fy)   zoom >= 1, focus point as 0..1 of the frame
    fog, flicker, grain, vignette  post-effect strengths (0..1)
    post_mask              optional uint8 HxW mask applied after the camera (e.g. binoculars)
    show_captions          False to hide captions (end card)

To add a scene for a new story: write a class here using the helpers below,
add it to SCENES, and draw a few stills (make_short.py --stills) before rendering.
"""
import math
import numpy as np
import cairocffi as cairo
import cv2

TAU = math.tau
from collections import namedtuple
_TE = namedtuple("_TE", "x_bearing y_bearing width height x_advance y_advance")


def extents(ctx, s):
    return _TE(*ctx.text_extents(s))


# ----------------------------------------------------------------- helpers
def hexc(h, a=1.0):
    h = h.lstrip("#")
    return (int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255, a)


def setc(ctx, h, a=1.0):
    ctx.set_source_rgba(*hexc(h, a))


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ramp(t, t0, t1):
    if t1 <= t0:
        return 1.0 if t >= t0 else 0.0
    return smooth((t - t0) / (t1 - t0))


def vgrad(ctx, x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for off, col, a in stops:
        g.add_color_stop_rgba(off, *hexc(col, a)[:3], a)
    return g


def rgrad(cx, cy, r0, r1, stops):
    g = cairo.RadialGradient(cx, cy, r0, cx, cy, r1)
    for off, col, a in stops:
        g.add_color_stop_rgba(off, *hexc(col, a)[:3], a)
    return g


def glow(ctx, cx, cy, r, col, a):
    ctx.set_source(rgrad(cx, cy, 0, r, [(0, col, a), (0.35, col, a * 0.45), (1, col, 0)]))
    ctx.arc(cx, cy, r, 0, TAU)
    ctx.fill()


def moon(ctx, x, y, r):
    glow(ctx, x, y, r * 6, "#9fb3cc", 0.22)
    glow(ctx, x, y, r * 2.2, "#dfe8f2", 0.35)
    ctx.set_source(rgrad(x - r * 0.3, y - r * 0.3, 0, r * 1.2,
                         [(0, "#f4f7fa", 1), (1, "#b9c4d0", 1)]))
    ctx.arc(x, y, r, 0, TAU)
    ctx.fill()
    setc(ctx, "#8e9aa8", 0.35)
    for dx, dy, rr in [(-0.3, -0.2, 0.22), (0.25, 0.15, 0.16), (-0.05, 0.4, 0.12)]:
        ctx.arc(x + dx * r, y + dy * r, rr * r, 0, TAU)
        ctx.fill()


def tree(ctx, x, y, length, ang, width, depth, rng):
    x2 = x + math.cos(ang) * length
    y2 = y + math.sin(ang) * length
    ctx.set_line_width(max(width, 1.2))
    ctx.move_to(x, y)
    ctx.line_to(x2, y2)
    ctx.stroke()
    if depth <= 0:
        return
    for _ in range(int(rng.integers(2, 4))):
        tree(ctx, x2, y2, length * rng.uniform(0.6, 0.78),
             ang + rng.uniform(-0.6, 0.6), width * 0.66, depth - 1, rng)


def treeline(ctx, y, h, col, rng, W, step=18):
    setc(ctx, col)
    ctx.move_to(0, y + h)
    x = 0
    while x <= W + step:
        ctx.line_to(x, y + rng.uniform(0, h * 0.75) - (h * 0.6 if rng.random() < 0.2 else 0))
        x += step * rng.uniform(0.6, 1.4)
    ctx.line_to(W, y + h)
    ctx.close_path()
    ctx.fill()
    ctx.rectangle(0, y + h - 2, W, 400)
    ctx.fill()


def house(ctx, cx, base, w, h, roof_h, col, chimney=True):
    setc(ctx, col)
    ctx.rectangle(cx - w / 2, base - h, w, h)
    ctx.fill()
    ctx.move_to(cx - w / 2 - 26, base - h + 4)
    ctx.line_to(cx, base - h - roof_h)
    ctx.line_to(cx + w / 2 + 26, base - h + 4)
    ctx.close_path()
    ctx.fill()
    if chimney:
        ctx.rectangle(cx + w * 0.22, base - h - roof_h * 0.85, w * 0.08, roof_h * 0.6)
        ctx.fill()


def lit_window(ctx, x, y, w, h, inner="#f2c46a", outer="#a8681f", frame="#0b0805", bars=True):
    ctx.set_source(rgrad(x + w / 2, y + h * 0.45, 0, max(w, h) * 0.8,
                         [(0, inner, 1), (1, outer, 1)]))
    ctx.rectangle(x, y, w, h)
    ctx.fill()
    if bars:
        setc(ctx, frame)
        bw = max(3, w * 0.05)
        ctx.rectangle(x + w / 2 - bw / 2, y, bw, h)
        ctx.rectangle(x, y + h * 0.42 - bw / 2, w, bw)
        ctx.fill()


def figure(ctx, cx, top, h, col="#000000", a=1.0, thin=1.0, neck=0.0,
           head_dx=0.0, tilt=0.0, arms=(), legs=False, shoulders=1.0):
    """Front-on silhouette. h ~ height from head top to hips.
    arms: list of dicts {side: -1|1, a1, a2, l1, l2, w, hand} ; angles in degrees from
    straight down, positive = away from the body; > 180 points back across the body."""
    setc(ctx, col, a)
    hrx, hry = 0.085 * h * thin, 0.105 * h
    hx, hy = cx + head_dx, top + hry
    ctx.save()
    ctx.translate(hx, hy)
    ctx.rotate(math.radians(tilt))
    ctx.scale(hrx, hry)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    ctx.fill()
    n_top = hy + hry * 0.75
    sh_y = n_top + (0.05 + neck) * h
    nw = hrx * 0.55
    ctx.move_to(hx - nw, n_top)
    ctx.line_to(cx - nw * 1.1, sh_y + 4)
    ctx.line_to(cx + nw * 1.1, sh_y + 4)
    ctx.line_to(hx + nw, n_top)
    ctx.close_path()
    ctx.fill()
    sw = 0.17 * h * thin * shoulders
    ww = sw * 0.72
    by = top + h * 1.4
    ctx.move_to(cx - nw * 1.2, sh_y)
    ctx.curve_to(cx - sw * 0.7, sh_y - 2, cx - sw, sh_y + 6, cx - sw, sh_y + 0.06 * h)
    ctx.curve_to(cx - sw * 0.95, sh_y + 0.3 * h, cx - ww, sh_y + 0.4 * h, cx - ww * 1.02, by)
    ctx.line_to(cx + ww * 1.02, by)
    ctx.curve_to(cx + ww, sh_y + 0.4 * h, cx + sw * 0.95, sh_y + 0.3 * h, cx + sw, sh_y + 0.06 * h)
    ctx.curve_to(cx + sw, sh_y + 6, cx + sw * 0.7, sh_y - 2, cx + nw * 1.2, sh_y)
    ctx.close_path()
    ctx.fill()
    ends = []
    for arm in arms:
        s = arm["side"]
        x0, y0 = cx + s * sw * 0.92, sh_y + 0.045 * h
        a1, a2 = math.radians(arm["a1"]), math.radians(arm["a2"])
        l1, l2 = arm.get("l1", 0.3) * h, arm.get("l2", 0.28) * h
        x1, y1 = x0 + s * math.sin(a1) * l1, y0 + math.cos(a1) * l1
        x2, y2 = x1 + s * math.sin(a2) * l2, y1 + math.cos(a2) * l2
        ctx.set_line_width(arm.get("w", 0.07) * h * thin)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        ctx.move_to(x0, y0)
        ctx.line_to(x1, y1)
        ctx.set_line_width(arm.get("w", 0.07) * h * thin * 0.85)
        ctx.line_to(x2, y2)
        ctx.stroke()
        if arm.get("hand", True):
            hand(ctx, x2, y2, 0.11 * h * thin, math.degrees(math.atan2(y2 - y1, x2 - x1)) + 90, col, a)
        ends.append((x2, y2))
    return {"head": (hx, hy, hrx, hry), "shoulder_y": sh_y, "hands": ends}


def hand(ctx, x, y, size, rot_deg, col="#000000", a=1.0, spread=1.0):
    """Open hand, palm centred at (x, y), fingers pointing up when rot_deg = 0."""
    setc(ctx, col, a)
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(math.radians(rot_deg))
    ctx.save()
    ctx.scale(size * 0.36, size * 0.44)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    ctx.fill()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    fingers = [(-0.95, 0.55, -38), (-0.36, 0.95, -9), (0.08, 1.05, 0), (0.48, 0.98, 9), (0.82, 0.8, 22)]
    for i, (fx, fl, fa) in enumerate(fingers):
        ang = math.radians(fa * spread) - math.pi / 2
        bx, by = fx * size * 0.3, -size * 0.25 if i else size * 0.02
        ctx.set_line_width(size * (0.15 if i == 0 else 0.12))
        ctx.move_to(bx, by)
        ctx.line_to(bx + math.cos(ang) * fl * size * 0.74, by + math.sin(ang) * fl * size * 0.74)
        ctx.stroke()
    ctx.restore()


def fill_bg(ctx, W, H, col="#000000"):
    setc(ctx, col)
    ctx.rectangle(0, 0, W, H)
    ctx.fill()


# ----------------------------------------------------------------- base
class Scene:
    has_dynamic = False
    fog = 0.5
    flicker = 0.0
    grain = 1.0
    vignette = 0.75
    push = 0.06
    focus = (0.5, 0.5)
    post_mask = None
    show_captions = True

    def __init__(self, W, H, params, timing):
        self.W, self.H, self.p, self.tm = W, H, params or {}, timing
        self.rng = np.random.default_rng(self.p.get("seed", 1))
        self.dur = timing["dur"]

    def line_start(self, i):
        lines = self.tm["lines"]
        if not lines:
            return 0.0
        i = max(0, min(i, len(lines) - 1))
        return lines[i]["start"]

    def word_time(self, word, line=None, default=None):
        lines = self.tm["lines"] if line is None else [self.tm["lines"][line]]
        for ln in lines:
            for w in ln["words"]:
                if w["w"].lower().strip(".,!?;:'\"") == word.lower():
                    return w["start"]
        return default if default is not None else 0.0

    def camera(self, t):
        k = smooth(t / max(self.dur, 0.01))
        return 1.0 + self.push * k, self.focus[0], self.focus[1]

    def static(self, ctx):
        fill_bg(ctx, self.W, self.H)

    def dynamic(self, ctx, t):
        pass


# ----------------------------------------------------------------- scenes
class WindowAcross(Scene):
    """Through the narrator's dark bedroom window: the house across the street,
    one lit upstairs window with a figure in it (optionally waving)."""
    has_dynamic = True
    fog = 0.55
    push = 0.16
    focus = (620 / 1080, 930 / 1920)
    WIN = (564, 862, 112, 142)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 300, 0, 1300, [(0, "#0f1724", 1), (0.7, "#273246", 1), (1, "#323c50", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        moon(ctx, 300, 540, 46)
        treeline(ctx, 1080, 120, "#121822", rng, W)
        setc(ctx, "#080a0e")
        ctx.rectangle(0, 1270, W, 700)
        ctx.fill()
        # streetlight
        setc(ctx, "#040507")
        ctx.rectangle(206, 1000, 12, 290)
        ctx.fill()
        ctx.rectangle(206, 1000, 46, 9)
        ctx.fill()
        glow(ctx, 250, 1012, 170, "#ffb062", 0.42)
        ctx.save()
        ctx.translate(250, 1300)
        ctx.scale(1.0, 0.18)
        glow(ctx, 0, 0, 230, "#ffa850", 0.35)
        ctx.restore()
        # trees and the house
        setc(ctx, "#05070a")
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        tree(ctx, 330, 1290, 150, -math.pi / 2 + 0.05, 20, 7, rng)
        tree(ctx, 905, 1290, 170, -math.pi / 2 - 0.06, 22, 7, rng)
        house(ctx, 620, 1295, 500, 320, 225, "#06080b")
        x, y, w, h = self.WIN
        lit_window(ctx, 470, 1150, 70, 90, inner="#1a1d24", outer="#101216")
        lit_window(ctx, 700, 1150, 70, 90, inner="#1a1d24", outer="#101216")
        glow(ctx, x + w / 2, y + h / 2, 230, "#f0b45a", 0.26)
        # room around our window
        ctx.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
        ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#06070a", 1), (0.5, "#0b0d12", 1), (1, "#040506", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.rectangle(120, 360, 840, 1140)
        ctx.fill()
        ctx.set_fill_rule(cairo.FILL_RULE_WINDING)
        setc(ctx, "#0a0b0f")
        ctx.rectangle(120, 360, 840, 30)
        ctx.rectangle(120, 1470, 840, 30)
        ctx.rectangle(120, 360, 30, 1140)
        ctx.rectangle(930, 360, 30, 1140)
        ctx.rectangle(529, 360, 22, 1140)
        ctx.rectangle(120, 835, 840, 22)
        ctx.fill()
        ctx.set_source(vgrad(ctx, 0, 1500, 0, 1560, [(0, "#2a3242", 1), (1, "#07080b", 1)]))
        ctx.rectangle(90, 1500, 900, 60)
        ctx.fill()
        for side in (-1, 1):
            x0 = 120 if side < 0 else 960
            setc(ctx, "#030304")
            ctx.move_to(x0 - side * 60, 330)
            ctx.curve_to(x0 + side * 70, 700, x0 + side * 40, 1100, x0 + side * 95, 1520)
            ctx.line_to(x0 - side * 130, 1520)
            ctx.line_to(x0 - side * 130, 330)
            ctx.close_path()
            ctx.fill()

    def dynamic(self, ctx, t):
        x, y, w, h = self.WIN
        ctx.save()
        ctx.rectangle(x, y, w, h)
        ctx.clip()
        flick = 0.94 + 0.06 * math.sin(t * 17.0) * math.sin(t * 3.1)
        lit_window(ctx, x, y, w, h, bars=False,
                   inner="#f2c46a", outer="#a8681f")
        setc(ctx, "#000000", 1 - flick)
        ctx.rectangle(x, y, w, h)
        ctx.fill()
        sway = math.sin(t * 0.7) * 2.0
        arms = []
        if self.p.get("wave", True):
            osc = math.sin(TAU * 0.55 * t)
            arms = [{"side": 1, "a1": 128, "a2": 168 + 20 * osc, "l1": 0.26, "l2": 0.24, "w": 0.06}]
        figure(ctx, x + w * 0.47 + sway, y + 16, 150, "#140b04", thin=0.95, arms=arms)
        ctx.restore()
        setc(ctx, "#0b0805")
        ctx.set_line_width(5)
        ctx.rectangle(x, y, w, h)
        ctx.stroke()


class GlassHands(Scene):
    """Close-up of the neighbor's lit window: the figure presses both hands to the
    glass (at the word 'pressed') and shakes its head (from the word 'shook')."""
    has_dynamic = True
    fog = 0.3
    flicker = 0.06
    push = 0.07
    focus = (0.5, 0.47)
    WIN = (150, 360, 780, 1160)

    def static(self, ctx):
        W, H = self.W, self.H
        x, y, w, h = self.WIN
        fill_bg(ctx, W, H, "#07080b")
        setc(ctx, "#0d0f14")
        for yy in range(0, H, 46):
            ctx.rectangle(0, yy, W, 3)
        ctx.fill()
        glow(ctx, x + w / 2, y + h / 2, 900, "#f0b45a", 0.16)
        setc(ctx, "#17130d")
        ctx.rectangle(x - 40, y - 40, w + 80, h + 80)
        ctx.fill()
        ctx.set_source(rgrad(x + w / 2, y + h * 0.4, 30, h * 0.75,
                             [(0, "#e9bb66", 1), (0.55, "#b0721f", 1), (1, "#4f2e0d", 1)]))
        ctx.rectangle(x, y, w, h)
        ctx.fill()
        for side in (-1, 1):
            cx0 = x if side < 0 else x + w
            ctx.set_source(vgrad(ctx, cx0, 0, cx0 - side * 140, 0, [(0, "#3a230c", 0.95), (1, "#3a230c", 0)]))
            ctx.rectangle(min(cx0, cx0 - side * 140), y, 140, h)
            ctx.fill()
        self.bar_y = y + 250

    def dynamic(self, ctx, t):
        x, y, w, h = self.WIN
        ctx.save()
        ctx.rectangle(x, y, w, h)
        ctx.clip()
        t_press = self.word_time("pressed", default=self.dur * 0.3)
        t_shake = self.word_time("shook", default=self.dur * 0.45)
        shake = 0.0
        if t > t_shake:
            shake = 30 * math.sin(TAU * 0.42 * (t - t_shake)) * ramp(t, t_shake, t_shake + 0.6)
        breathe = math.sin(t * 1.1) * 3
        col = "#170d05"
        info = figure(ctx, 540, 690 + breathe, 600, col, head_dx=shake, thin=1.0, shoulders=1.55)
        sh_y = info["shoulder_y"] + 40
        up = ramp(t, t_press - 0.12, t_press + 0.05)
        k = 1 + 0.08 * (1 - ramp(t, t_press, t_press + 0.15))
        setc(ctx, col)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        for side in (-1, 1):
            sx = 540 + side * 140
            hx_up, hy_up = 540 + side * 245, 830
            hx_dn, hy_dn = 540 + side * 152, 1560
            hx = hx_dn + (hx_up - hx_dn) * up
            hy = hy_dn + (hy_up - hy_dn) * up
            ex = sx + side * (14 + 86 * up)
            ey = sh_y + 190 - 100 * up
            ctx.set_line_width(64)
            ctx.move_to(sx, sh_y)
            ctx.line_to(ex, ey)
            ctx.set_line_width(52)
            ctx.line_to(hx, hy + 60)
            ctx.stroke()
            if up > 0.5:
                glow(ctx, hx, hy, 170, "#fff3dc", 0.12 * ramp(t, t_press, t_press + 1.5))
                hand(ctx, hx, hy, 165 * k, side * 10, "#0a0603", spread=1.1)
        setc(ctx, "#140f09")
        ctx.rectangle(x, self.bar_y, w, 24)
        ctx.fill()
        for i in range(3):
            setc(ctx, "#ffffff", 0.035)
            ctx.move_to(x + 120 + i * 230, y)
            ctx.line_to(x + 220 + i * 230, y)
            ctx.line_to(x - 60 + i * 230, y + h)
            ctx.line_to(x - 160 + i * 230, y + h)
            ctx.close_path()
            ctx.fill()
        ctx.restore()


class Binoculars(Scene):
    """Binocular view of the neighbor's dark glass. In the reflection: the narrator's
    own lit bedroom window, the narrator holding binoculars, and - from line
    params.reveal_line - something tall standing behind them that waves at params.wave_line."""
    has_dynamic = True
    fog = 0.18
    vignette = 0.5
    push = 0.1
    focus = (0.5, 1000 / 1920)
    WIN = (320, 760, 440, 460)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        m = np.zeros((H, W), np.uint8)
        cy = int(H * 0.5)
        for cx in (int(W * 0.31), int(W * 0.69)):
            cv2.circle(m, (cx, cy), 400, 255, -1, cv2.LINE_AA)
        m = cv2.GaussianBlur(m, (0, 0), 14)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.minimum(np.hypot(xx - W * 0.31, yy - cy), np.hypot(xx - W * 0.69, yy - cy)) / 400.0
        ring = np.clip(1.25 - d * d * 0.55, 0, 1)
        self.post_mask = (m.astype(np.float32) * ring).astype(np.uint8)

    def camera(self, t):
        z, fx, fy = super().camera(t)
        z += 0.04
        fx += 0.006 * math.sin(t * 1.3) + 0.003 * math.sin(t * 3.7)
        fy += 0.005 * math.sin(t * 1.1 + 1) + 0.002 * math.sin(t * 4.3)
        return z, fx, fy

    def static(self, ctx):
        W, H = self.W, self.H
        ctx.set_source(vgrad(ctx, 0, 0, W, H, [(0, "#070a10", 1), (0.5, "#0a0e16", 1), (1, "#05070b", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        house(ctx, 540, 1480, 720, 470, 250, "#0e131c")
        x, y, w, h = self.WIN
        glow(ctx, x + w / 2, y + h / 2, 420, "#7d93b4", 0.12)
        ctx.set_source(rgrad(x + w / 2, y + h * 0.45, 20, h * 0.8,
                             [(0, "#56657d", 1), (1, "#2c3647", 1)]))
        ctx.rectangle(x, y, w, h)
        ctx.fill()

    def dynamic(self, ctx, t):
        x, y, w, h = self.WIN
        r_line = self.p.get("reveal_line", 3)
        w_line = self.p.get("wave_line", r_line + 2)
        t_rev = self.line_start(r_line)
        t_full = self.line_start(r_line + 1)
        t_wave = self.line_start(w_line)
        ctx.save()
        ctx.rectangle(x, y, w, h)
        ctx.clip()
        a = 0.55 * ramp(t, t_rev, t_full) + 0.45 * ramp(t, t_full, t_full + 0.35)
        if a > 0.001:
            arms = [{"side": 1, "a1": 8, "a2": 3, "l1": 0.36, "l2": 0.34, "w": 0.045}]
            if t >= t_wave:
                up = ramp(t, t_wave, t_wave + 0.7)
                osc = math.sin(TAU * 0.5 * (t - t_wave)) * up
                arms.append({"side": -1, "a1": 8 + 92 * up, "a2": 3 + 160 * up + 16 * osc,
                             "l1": 0.36 - 0.11 * up, "l2": 0.34 - 0.09 * up, "w": 0.045})
            else:
                arms.append({"side": -1, "a1": 8, "a2": 3, "l1": 0.36, "l2": 0.34, "w": 0.045})
            info = figure(ctx, 482, 790, 300, "#020305", a=a, thin=0.62, neck=0.07, tilt=-14, arms=arms)
            if t >= t_wave:
                hx, hy, _, _ = info["head"]
                ea = 0.75 * ramp(t, t_wave + 0.2, t_wave + 0.6)
                for ex in (-9, 9):
                    glow(ctx, hx + ex, hy + 2, 9, "#dfe7f0", ea)
        # the narrator, binoculars raised to the face
        ncol = "#06080d"
        info = figure(ctx, 596, 880, 260, ncol, thin=0.95, shoulders=1.35)
        hx, hy, hrx, hry = info["head"]
        sy = info["shoulder_y"] + 12
        setc(ctx, ncol)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        for side in (-1, 1):
            ctx.set_line_width(22)
            ctx.move_to(hx + side * 52, sy)
            ctx.line_to(hx + side * 66, sy + 52)
            ctx.set_line_width(18)
            ctx.line_to(hx + side * 26, hy + 14)
            ctx.stroke()
        setc(ctx, "#030406")
        ctx.rectangle(hx - 30, hy - 4, 60, 22)
        ctx.fill()
        for bx in (hx - 17, hx + 17):
            ctx.arc(bx, hy + 6, 15, 0, TAU)
            ctx.fill()
        for bx in (hx - 17, hx + 17):
            setc(ctx, "#7f93b0", 0.55)
            ctx.set_line_width(2.2)
            ctx.arc(bx, hy + 6, 10, 0, TAU)
            ctx.stroke()
        ctx.restore()
        setc(ctx, "#0b0f16")
        ctx.set_line_width(14)
        ctx.rectangle(x, y, w, h)
        ctx.stroke()
        for i in range(4):
            setc(ctx, "#9fb3cc", 0.03)
            xx = 120 + i * 260 + 30 * math.sin(t * 0.3 + i)
            ctx.move_to(xx, 0)
            ctx.line_to(xx + 70, 0)
            ctx.line_to(xx - 180, self.H)
            ctx.line_to(xx - 250, self.H)
            ctx.close_path()
            ctx.fill()


class EndCard(Scene):
    has_dynamic = True
    fog = 0.25
    push = 0.02
    vignette = 0.9
    show_captions = False

    def static(self, ctx):
        W, H = self.W, self.H
        fill_bg(ctx, W, H, "#040405")
        glow(ctx, W / 2, H * 0.47, 700, "#5a0a0a", 0.35)
        ec = self.p
        ctx.select_font_face("Anton")
        ctx.set_font_size(124)
        txt = ec.get("line1", "ARCHIVE FILE")
        ext = extents(ctx, txt)
        setc(ctx, "#e9e6df")
        ctx.move_to(W / 2 - ext.width / 2 - ext.x_bearing, H * 0.44)
        ctx.show_text(txt)
        ctx.select_font_face("Anonymous Pro")
        ctx.set_font_size(46)
        txt = ec.get("line3", "A new file every night")
        ext = extents(ctx, txt)
        setc(ctx, "#9a978f")
        ctx.move_to(W / 2 - ext.width / 2 - ext.x_bearing, H * 0.62)
        ctx.show_text(txt)

    def dynamic(self, ctx, t):
        k = ramp(t, 0.45, 0.6)
        if k <= 0:
            return
        W, H = self.W, self.H
        s = 1 + 0.35 * (1 - k)
        ctx.save()
        ctx.translate(W / 2, H * 0.52)
        ctx.rotate(math.radians(-7))
        ctx.scale(s, s)
        ctx.select_font_face("Anton")
        ctx.set_font_size(110)
        txt = self.p.get("line2", "CLOSED")
        ext = extents(ctx, txt)
        setc(ctx, "#c4161c", k)
        ctx.set_line_width(9)
        ctx.rectangle(-ext.width / 2 - 34, -ext.height / 2 - 26, ext.width + 68, ext.height + 52)
        ctx.stroke()
        ctx.move_to(-ext.width / 2 - ext.x_bearing, ext.height / 2)
        ctx.show_text(txt)
        ctx.restore()


# ----------------------------------------------------------------- File 006: group chat / hallway
def rrect(ctx, x, y, w, h, r):
    r = max(0.0, min(r, w / 2, h / 2))
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def ellipse(ctx, cx, cy, rx, ry):
    ctx.save()
    ctx.translate(cx, cy)
    ctx.scale(rx, ry)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()


def ui_font(ctx, size, bold=False):
    ctx.select_font_face("Fira Sans", cairo.FONT_SLANT_NORMAL,
                         cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)


def night_photo(pic, w, h, seed):
    """A grainy 3 AM phone photo, drawn as silhouettes. Returns an ImageSurface."""
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    ctx = cairo.Context(surf)
    rng = np.random.default_rng(seed)
    ctx.set_source(vgrad(ctx, 0, 0, 0, h, [(0, "#24303c", 1), (1, "#10161d", 1)]))
    ctx.rectangle(0, 0, w, h)
    ctx.fill()
    if pic in ("mom", "dad", "brother"):
        setc(ctx, "#151c24")
        ctx.rectangle(0, 0, w, h * 0.3)
        ctx.fill()
        if pic == "brother":
            # bed pushed against the right wall; a poster; he faces the wall
            setc(ctx, "#1a222c")
            ctx.move_to(w * 0.72, 0)
            ctx.line_to(w, 0)
            ctx.line_to(w, h)
            ctx.line_to(w * 0.86, h)
            ctx.close_path()
            ctx.fill()
            setc(ctx, "#222c37")
            ctx.rectangle(w * 0.18, h * 0.06, w * 0.16, h * 0.2)
            ctx.fill()
        setc(ctx, "#33414f")
        rrect(ctx, w * 0.06, h * 0.36, w * 0.86, h * 0.72, 16)
        ctx.fill()
        setc(ctx, "#56677a")
        px = w * (0.22 if pic != "dad" else 0.74)
        ellipse(ctx, px, h * 0.5, w * 0.13, h * 0.09)
        ctx.fill()
        if pic == "mom":
            setc(ctx, "#0b0f14")
            ellipse(ctx, w * 0.235, h * 0.5, w * 0.055, h * 0.075)
            ctx.fill()
            setc(ctx, "#26313d")
            ctx.move_to(w * 0.3, h * 0.44)
            ctx.curve_to(w * 0.45, h * 0.36, w * 0.65, h * 0.42, w * 0.9, h * 0.42)
            ctx.line_to(w * 0.9, h * 0.95)
            ctx.line_to(w * 0.3, h * 0.95)
            ctx.close_path()
            ctx.fill()
        elif pic == "dad":
            setc(ctx, "#0b0f14")
            ellipse(ctx, w * 0.72, h * 0.49, w * 0.06, h * 0.08)
            ctx.fill()
            setc(ctx, "#26313d")
            ctx.move_to(w * 0.66, h * 0.43)
            ctx.curve_to(w * 0.5, h * 0.34, w * 0.3, h * 0.46, w * 0.1, h * 0.44)
            ctx.line_to(w * 0.1, h * 0.95)
            ctx.line_to(w * 0.66, h * 0.95)
            ctx.close_path()
            ctx.fill()
            setc(ctx, "#0e1319")
            ctx.rectangle(w * 0.9, h * 0.32, w * 0.1, h * 0.4)
            ctx.fill()
            ctx.move_to(w * 0.9, h * 0.2)
            ctx.line_to(w * 0.98, h * 0.2)
            ctx.line_to(w * 0.96, h * 0.1)
            ctx.line_to(w * 0.92, h * 0.1)
            ctx.close_path()
            ctx.fill()
        else:
            setc(ctx, "#0b0f14")
            ellipse(ctx, w * 0.27, h * 0.48, w * 0.05, h * 0.075)
            ctx.fill()
            setc(ctx, "#202a35")
            ctx.move_to(w * 0.3, h * 0.42)
            ctx.curve_to(w * 0.42, h * 0.3, w * 0.62, h * 0.33, w * 0.7, h * 0.5)
            ctx.curve_to(w * 0.76, h * 0.62, w * 0.82, h * 0.7, w * 0.86, h * 0.95)
            ctx.line_to(w * 0.3, h * 0.95)
            ctx.close_path()
            ctx.fill()
    elif pic == "hall":
        vx, vy = w * 0.5, h * 0.46
        setc(ctx, "#0e141a")
        ctx.move_to(0, 0)
        ctx.line_to(w, 0)
        ctx.line_to(vx + w * 0.15, vy - h * 0.2)
        ctx.line_to(vx - w * 0.15, vy - h * 0.2)
        ctx.close_path()
        ctx.fill()
        setc(ctx, "#1d2731")
        ctx.rectangle(vx - w * 0.15, vy - h * 0.2, w * 0.3, h * 0.42)
        ctx.fill()
        setc(ctx, "#0c1116")
        ctx.rectangle(vx - w * 0.08, vy - h * 0.12, w * 0.16, h * 0.34)
        ctx.fill()
        setc(ctx, "#e8b968", 0.9)
        ctx.rectangle(vx - w * 0.08, vy + h * 0.215, w * 0.16, 3)
        ctx.fill()
        setc(ctx, "#141b22")
        ctx.move_to(0, h)
        ctx.line_to(w, h)
        ctx.line_to(vx + w * 0.15, vy + h * 0.22)
        ctx.line_to(vx - w * 0.15, vy + h * 0.22)
        ctx.close_path()
        ctx.fill()
        glow(ctx, w * 0.43, h * 0.62, w * 0.14, "#8fd6ff", 0.35)
        figure(ctx, w * 0.5, h * 0.3, h * 0.5, "#05070a", thin=1.05)
        setc(ctx, "#05070a")
        ctx.rectangle(w * 0.36, h * 0.98, w * 0.28, h * 0.1)
        ctx.fill()
    # flash falloff and grain
    ctx.set_source(rgrad(w * 0.5, h * 0.45, 0, w * 0.75, [(0, "#d8e6f2", 0.1), (0.6, "#000000", 0.1), (1, "#000000", 0.55)]))
    ctx.rectangle(0, 0, w, h)
    ctx.fill()
    for _ in range(int(w * h / 500)):
        setc(ctx, "#ffffff" if rng.random() < 0.6 else "#000000", float(rng.uniform(0.03, 0.1)))
        ctx.rectangle(float(rng.uniform(0, w)), float(rng.uniform(0, h)), 2, 2)
        ctx.fill()
    surf.flush()
    return surf


class PhoneChat(Scene):
    """A family group chat on a phone held close. The fifth member has no name and no
    picture and only ever posts photos. params: mode intro|reveal, messages:
    [{type photo|system|text, pic, text, line, word, typing_line, typing_word}]."""
    has_dynamic = True
    fog = 0.12
    push = 0.05
    focus = (0.5, 0.45)
    vignette = 0.8
    PX, PY, PW, PH = 90, 255, 900, 1360
    ANCHOR = 995
    PHOTO_W, PHOTO_H = 540, 350

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.items = []
        if self.p.get("mode", "intro") == "intro":
            self.items.append({"type": "members", "t": -1.0, "h": 300})
        for m in self.p.get("messages", []):
            ln = m.get("line", 0)
            t = -1.0 if ln < 0 else (self.word_time(m["word"], ln) if m.get("word") else self.line_start(ln))
            it = dict(m)
            it["t"] = t
            it["h"] = {"photo": self.PHOTO_H + 86, "system": 96, "text": 150}[m["type"]]
            if m["type"] == "text" and m.get("typing_line") is not None:
                it["typing_t"] = self.word_time(m.get("typing_word", ""), m["typing_line"]) if m.get("typing_word") else self.line_start(m["typing_line"])
            self.items.append(it)
        self.photos = {}
        for i, it in enumerate(self.items):
            if it["type"] == "photo":
                self.photos[i] = night_photo(it["pic"], self.PHOTO_W, self.PHOTO_H, self.p.get("seed", 1) * 31 + i)
        self.ring_t = None
        if self.p.get("ring_word"):
            self.ring_t = self.word_time(self.p["ring_word"], self.p.get("ring_line", 0))
        self.buzz_ts = [it["t"] for it in self.items if it["type"] in ("photo", "text") and it["t"] >= 0]

    def camera(self, t):
        z, fx, fy = super().camera(t)
        for bt in self.buzz_ts:
            d = t - bt
            if 0 <= d < 0.55:
                k = (1 - d / 0.55)
                fx += 0.004 * k * math.sin(d * 140)
                fy += 0.002 * k * math.sin(d * 97 + 1)
        return z, fx, fy

    def static(self, ctx):
        W, H = self.W, self.H
        ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#050608", 1), (0.5, "#0a0c10", 1), (1, "#040405", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        glow(ctx, W / 2, H * 0.48, 900, "#4a6a8c", 0.22)
        x, y, w, h = self.PX, self.PY, self.PW, self.PH
        setc(ctx, "#1d2026")
        rrect(ctx, x - 6, y - 6, w + 12, h + 12, 100)
        ctx.fill()
        setc(ctx, "#050506")
        rrect(ctx, x, y, w, h, 94)
        ctx.fill()
        sx, sy, sw, sh = x + 16, y + 16, w - 32, h - 32
        self.S = (sx, sy, sw, sh)
        setc(ctx, "#0d1015")
        rrect(ctx, sx, sy, sw, sh, 80)
        ctx.fill()
        # status bar and island
        setc(ctx, "#000000")
        rrect(ctx, W / 2 - 110, sy + 22, 220, 60, 30)
        ctx.fill()
        ui_font(ctx, 40, True)
        setc(ctx, "#eef1f5")
        ctx.move_to(sx + 70, sy + 66)
        ctx.show_text("3:00")
        setc(ctx, "#eef1f5", 0.9)
        rrect(ctx, sx + sw - 130, sy + 40, 62, 30, 8)
        ctx.set_line_width(3)
        ctx.stroke()
        rrect(ctx, sx + sw - 125, sy + 45, 22, 20, 4)
        ctx.fill()
        for k in range(4):
            ctx.rectangle(sx + sw - 220 + k * 14, sy + 66 - (k + 1) * 7, 9, (k + 1) * 7)
        ctx.fill()
        # header
        hy = sy + 110
        setc(ctx, "#4ea1ff")
        ctx.set_line_width(7)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(sx + 62, hy + 32)
        ctx.line_to(sx + 40, hy + 56)
        ctx.line_to(sx + 62, hy + 80)
        ctx.stroke()
        for k, (dx, col) in enumerate(((0, "#6b7a8c"), (26, "#8a6f5c"), (52, "#5c7f6a"))):
            setc(ctx, col)
            ctx.arc(sx + 120 + dx, hy + 56, 32, 0, TAU)
            ctx.fill()
            setc(ctx, "#0d1015")
            ctx.set_line_width(4)
            ctx.arc(sx + 120 + dx, hy + 56, 32, 0, TAU)
            ctx.stroke()
        ui_font(ctx, 46, True)
        setc(ctx, "#f2f4f7")
        ctx.move_to(sx + 230, hy + 52)
        ctx.show_text("Family")
        ui_font(ctx, 30)
        setc(ctx, "#8b94a1")
        ctx.move_to(sx + 230, hy + 92)
        ctx.show_text("5 members")
        setc(ctx, "#1f242c")
        ctx.rectangle(sx, hy + 130, sw, 3)
        ctx.fill()
        self.chat_top = hy + 133
        # input bar
        iy = 1318
        setc(ctx, "#1f242c")
        ctx.rectangle(sx, iy - 26, sw, 3)
        ctx.fill()
        setc(ctx, "#1a1e25")
        rrect(ctx, sx + 110, iy, sw - 230, 84, 42)
        ctx.fill()
        ui_font(ctx, 34)
        setc(ctx, "#6a7380")
        ctx.move_to(sx + 150, iy + 54)
        ctx.show_text("Message")
        setc(ctx, "#6a7380")
        ctx.set_line_width(5)
        ctx.new_path()
        ctx.arc(sx + 58, iy + 42, 26, 0, TAU)
        ctx.stroke()
        ctx.move_to(sx + 58, iy + 28)
        ctx.line_to(sx + 58, iy + 56)
        ctx.move_to(sx + 44, iy + 42)
        ctx.line_to(sx + 72, iy + 42)
        ctx.stroke()
        setc(ctx, "#eef1f5", 0.6)
        rrect(ctx, W / 2 - 120, sy + sh - 34, 240, 10, 5)
        ctx.fill()
        self.chat_bottom = iy - 28

    # -- drawing of each kind of item, top-left at (x, y)
    def draw_unknown_avatar(self, ctx, cx, cy, r=34):
        ctx.new_path()
        setc(ctx, "#2b3038")
        ctx.arc(cx, cy, r, 0, TAU)
        ctx.fill()

    def draw_members(self, ctx, y, t):
        sx, sy, sw, sh = self.S
        setc(ctx, "#151a21")
        rrect(ctx, sx + 40, y, sw - 80, 270, 34)
        ctx.fill()
        ui_font(ctx, 30)
        setc(ctx, "#8b94a1")
        txt = "Group members"
        e = extents(ctx, txt)
        ctx.move_to(self.W / 2 - e.width / 2, y + 52)
        ctx.show_text(txt)
        names = [("M", "Mom", "#6b7a8c"), ("D", "Dad", "#8a6f5c"), ("E", "Eli", "#5c7f6a"),
                 ("Y", "You", "#7a6b8c"), ("", "", "#2b3038")]
        gap = (sw - 160) / 5
        for i, (ini, nm, col) in enumerate(names):
            cx = sx + 80 + gap * (i + 0.5)
            cy = y + 140
            ctx.new_path()
            setc(ctx, col)
            ctx.arc(cx, cy, 52, 0, TAU)
            ctx.fill()
            if ini:
                ui_font(ctx, 46, True)
                setc(ctx, "#f2f4f7")
                e = extents(ctx, ini)
                ctx.move_to(cx - e.width / 2 - e.x_bearing, cy + e.height / 2)
                ctx.show_text(ini)
                ui_font(ctx, 30)
                setc(ctx, "#c9ced6")
                e = extents(ctx, nm)
                ctx.move_to(cx - e.width / 2 - e.x_bearing, cy + 100)
                ctx.show_text(nm)
            elif self.ring_t is not None and t >= self.ring_t:
                k = 0.55 + 0.45 * math.sin((t - self.ring_t) * 5.0)
                setc(ctx, "#ff3b30", 0.35 + 0.55 * k)
                ctx.set_line_width(7)
                ctx.arc(cx, cy, 64, 0, TAU)
                ctx.stroke()

    def draw_photo(self, ctx, i, y):
        sx, sy, sw, sh = self.S
        self.draw_unknown_avatar(ctx, sx + 80, y + self.PHOTO_H - 10)
        bx = sx + 136
        ctx.save()
        rrect(ctx, bx, y, self.PHOTO_W, self.PHOTO_H, 30)
        ctx.clip()
        ctx.set_source_surface(self.photos[i], bx, y)
        ctx.paint()
        ctx.restore()
        ui_font(ctx, 28)
        setc(ctx, "#7c8592")
        ctx.move_to(bx + 10, y + self.PHOTO_H + 44)
        ctx.show_text("3:00 AM")

    def draw_system(self, ctx, it, y):
        ui_font(ctx, 32)
        e = extents(ctx, it["text"])
        w = e.width + 64
        setc(ctx, "#1c2129")
        rrect(ctx, self.W / 2 - w / 2, y + 10, w, 66, 33)
        ctx.fill()
        setc(ctx, "#a3abb6")
        ctx.move_to(self.W / 2 - e.width / 2 - e.x_bearing, y + 55)
        ctx.show_text(it["text"])

    def draw_text(self, ctx, it, y, typing=False, t=0.0):
        sx, sy, sw, sh = self.S
        self.draw_unknown_avatar(ctx, sx + 80, y + 80)
        bx = sx + 136
        if typing:
            setc(ctx, "#262b33")
            rrect(ctx, bx, y + 30, 170, 96, 48)
            ctx.fill()
            for k in range(3):
                a = 0.35 + 0.65 * max(0.0, math.sin(t * 6.0 - k * 0.9))
                setc(ctx, "#c9ced6", a)
                ctx.arc(bx + 50 + k * 36, y + 78, 12, 0, TAU)
                ctx.fill()
            return
        ui_font(ctx, 48, True)
        e = extents(ctx, it["text"])
        setc(ctx, "#2a2f37")
        rrect(ctx, bx, y + 20, e.x_advance + 70, 116, 40)
        ctx.fill()
        setc(ctx, "#ff3b30", 0.9)
        ctx.set_line_width(4)
        rrect(ctx, bx, y + 20, e.x_advance + 70, 116, 40)
        ctx.stroke()
        setc(ctx, "#f4f6f8")
        ctx.move_to(bx + 35, y + 96)
        ctx.show_text(it["text"])

    def dynamic(self, ctx, t):
        vis = []
        for i, it in enumerate(self.items):
            if t >= it["t"]:
                vis.append((i, it, False))
            elif it.get("typing_t") is not None and t >= it["typing_t"]:
                vis.append((i, it, True))
        if not vis:
            return
        last_i, last_it, last_typ = vis[-1]
        t_new = last_it.get("typing_t") if last_typ else last_it["t"]
        if not last_typ and last_it.get("typing_t") is not None:
            t_new = -10.0  # the message replaces its typing bubble in place
        k = ramp(t, t_new, t_new + 0.38) if t_new >= 0 else 1.0
        h_last = 150 if last_typ else last_it["h"]
        y = self.ANCHOR + (1 - k) * h_last * 0.9
        ctx.save()
        ctx.rectangle(0, self.chat_top, self.W, self.chat_bottom - self.chat_top)
        ctx.clip()
        for n, (i, it, typ) in enumerate(reversed(vis)):
            hh = 150 if typ else it["h"]
            y -= hh
            if y + hh < self.chat_top:
                break
            alpha = k if n == 0 else 1.0
            ctx.push_group()
            if it["type"] == "members":
                self.draw_members(ctx, y, t)
            elif it["type"] == "photo":
                self.draw_photo(ctx, i, y)
            elif it["type"] == "system":
                self.draw_system(ctx, it, y)
            elif it["type"] == "text":
                self.draw_text(ctx, it, y, typ, t)
            ctx.pop_group_to_source()
            ctx.paint_with_alpha(alpha)
        ctx.restore()


class DarkHallway(Scene):
    """First person at night, standing in a dark upstairs hallway: the brother's door
    at the end, two more doors on the side walls, light under each. The narrator's phone
    in hand at the bottom right. params: mode wait|locks; wait flips 2:59 -> 3:00 at
    flip_word and buzzes at buzz_word; locks: the three door lights die one by one
    after lock_word (in step with the locks3 cue)."""
    has_dynamic = True
    fog = 0.22
    push = 0.12
    focus = (0.5, 0.5)
    vignette = 0.85
    VX0, VX1, VY0, VY1 = 380, 700, 600, 1190

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        mode = self.p.get("mode", "wait")
        self.flip_t = self.buzz_t = None
        self.lock_ts = []
        if mode == "wait":
            if self.p.get("flip_word"):
                self.flip_t = self.word_time(self.p["flip_word"], self.p.get("flip_line", 0))
            if self.p.get("buzz_word"):
                self.buzz_t = self.word_time(self.p["buzz_word"], self.p.get("buzz_line", 0))
        else:
            self.push = 0.07
            lt = self.word_time(self.p.get("lock_word", "click"), 0)
            self.lock_ts = [lt + 0.55, lt + 1.05, lt + 1.45]

    def side_door(self, side, x1, x2, frac_top=0.24):
        W, H = self.W, self.H
        X0, Y0, Y1 = self.VX0, self.VY0, self.VY1

        def pt(x, f):
            u = x / X0 if side < 0 else (W - x) / (W - self.VX1)
            yt, yb = Y0 * u, H - (H - Y1) * u
            return x, yt + f * (yb - yt)
        return [pt(x1, frac_top), pt(x2, frac_top), pt(x2, 1.0), pt(x1, 1.0)]

    def doors(self):
        W = self.W
        left = self.side_door(-1, 150, 300)
        right = self.side_door(1, W - 300, W - 150)
        end = [(462, 772), (618, 772), (618, 1190), (462, 1190)]
        return [left, right, end]

    def static(self, ctx):
        W, H = self.W, self.H
        X0, X1, Y0, Y1 = self.VX0, self.VX1, self.VY0, self.VY1
        fill_bg(ctx, W, H, "#030406")
        ctx.set_source(vgrad(ctx, 0, 0, 0, Y0, [(0, "#050608", 1), (1, "#0b0e13", 1)]))
        ctx.move_to(0, 0)
        ctx.line_to(W, 0)
        ctx.line_to(X1, Y0)
        ctx.line_to(X0, Y0)
        ctx.close_path()
        ctx.fill()
        for side in (-1, 1):
            xa, xb = (0, X0) if side < 0 else (W, X1)
            g = vgrad(ctx, xa, 0, xb, 0, [(0, "#06080b", 1), (1, "#121720", 1)])
            ctx.set_source(cairo.LinearGradient(xa, 0, xb, 0))
            lg = cairo.LinearGradient(xa, 0, xb, 0)
            lg.add_color_stop_rgba(0, *hexc("#05070a"))
            lg.add_color_stop_rgba(1, *hexc("#131923"))
            ctx.set_source(lg)
            ctx.move_to(xa, 0)
            ctx.line_to(xb, Y0)
            ctx.line_to(xb, Y1)
            ctx.line_to(xa, H)
            ctx.close_path()
            ctx.fill()
        setc(ctx, "#151b25")
        ctx.rectangle(X0, Y0, X1 - X0, Y1 - Y0)
        ctx.fill()
        ctx.set_source(vgrad(ctx, 0, Y1, 0, H, [(0, "#10141b", 1), (1, "#050608", 1)]))
        ctx.move_to(0, H)
        ctx.line_to(W, H)
        ctx.line_to(X1, Y1)
        ctx.line_to(X0, Y1)
        ctx.close_path()
        ctx.fill()
        # runner rug
        setc(ctx, "#0b0d12")
        ctx.move_to(250, H)
        ctx.line_to(W - 250, H)
        ctx.line_to(X1 - 70, Y1 + 6)
        ctx.line_to(X0 + 70, Y1 + 6)
        ctx.close_path()
        ctx.fill()
        # baseboards
        setc(ctx, "#1a202a")
        ctx.set_line_width(4)
        ctx.move_to(0, H - 30)
        ctx.line_to(X0, Y1 - 4)
        ctx.line_to(X1, Y1 - 4)
        ctx.line_to(W, H - 30)
        ctx.stroke()
        # an empty picture frame on the right wall
        fr = self.side_door(1, W - 120, W - 40, 0.3)
        setc(ctx, "#1b222c")
        ctx.move_to(*fr[0])
        ctx.line_to(fr[1][0], fr[1][1])
        ctx.line_to(fr[1][0], fr[1][1] + 150)
        ctx.line_to(fr[0][0], fr[0][1] + 230)
        ctx.close_path()
        ctx.fill()
        # the three doors
        for k, d in enumerate(self.doors()):
            setc(ctx, "#080a0e")
            ctx.move_to(*d[0])
            for q in d[1:]:
                ctx.line_to(*q)
            ctx.close_path()
            ctx.fill()
            setc(ctx, "#1e2531")
            ctx.set_line_width(5 if k < 2 else 4)
            ctx.move_to(*d[3])
            ctx.line_to(*d[0])
            ctx.line_to(*d[1])
            ctx.line_to(*d[2])
            ctx.stroke()
            kx = d[1][0] - (d[1][0] - d[0][0]) * 0.14 if k != 0 else d[0][0] + (d[1][0] - d[0][0]) * 0.86
            ky = (d[1][1] + d[2][1]) / 2 + 10
            setc(ctx, "#39414d")
            ctx.arc(kx, ky, 7 if k == 2 else 10, 0, TAU)
            ctx.fill()

    def door_light(self, ctx, d, a, col):
        if a <= 0.01:
            return
        (x1, _), (x2, _), (x2b, y2), (x1b, y1) = d
        cx, cy = (x1b + x2b) / 2, (y1 + y2) / 2
        ang = math.atan2(y2 - y1, x2b - x1b)
        ln = math.hypot(x2b - x1b, y2 - y1)
        side = abs(ang) > 0.05
        ctx.new_path()
        ctx.save()
        ctx.translate(cx, cy)
        ctx.rotate(ang)
        ctx.scale(1.0, 0.16)
        glow(ctx, 0, 0, ln * 0.7 + 30, col, (0.25 if side else 0.45) * a)
        ctx.restore()
        setc(ctx, col, (0.5 if side else 0.95) * a)
        ctx.set_line_width(3 if side else 5)
        ctx.move_to(x1b + 4, y1 - 3)
        ctx.line_to(x2b - 4, y2 - 3)
        ctx.stroke()

    def phone(self, ctx, t):
        lit = 0.75
        buzz = 0.0
        if self.buzz_t is not None and t >= self.buzz_t:
            d = t - self.buzz_t
            lit = 1.0
            buzz = max(0.0, 1 - d / 0.9)
        jx = 6 * buzz * math.sin(t * 150)
        ctx.save()
        ctx.translate(800 + jx, 1500)
        ctx.rotate(math.radians(-9))
        glow(ctx, 0, -40, 380, "#7fc8ff", 0.16 * lit)
        setc(ctx, "#040507")
        rrect(ctx, -115, -215, 230, 430, 34)
        ctx.fill()
        ctx.set_source(vgrad(ctx, 0, -200, 0, 200, [(0, "#2f4b66", lit), (1, "#141f2b", lit)]))
        rrect(ctx, -104, -204, 208, 408, 28)
        ctx.fill()
        late = self.flip_t is not None and t >= self.flip_t or self.p.get("mode") == "locks"
        ui_font(ctx, 78, True)
        setc(ctx, "#eef4fa", 0.95 * lit)
        txt = "3:00" if late else "2:59"
        e = extents(ctx, txt)
        ctx.move_to(-e.width / 2 - e.x_bearing, -100)
        ctx.show_text(txt)
        if (self.buzz_t is not None and t >= self.buzz_t) or self.p.get("mode") == "locks":
            setc(ctx, "#dfe7ef", 0.85 * lit)
            rrect(ctx, -92, -50, 184, 74, 18)
            ctx.fill()
            setc(ctx, "#2b3038")
            ctx.arc(-60, -13, 20, 0, TAU)
            ctx.fill()
            ui_font(ctx, 24, True)
            setc(ctx, "#111418")
            ctx.move_to(-30, -18)
            ctx.show_text("Family")
            ui_font(ctx, 21)
            ctx.move_to(-30, 10)
            ctx.show_text("Photo")
        ctx.restore()
        # the hand: thumb over the left edge, fingers wrapped round the right
        ctx.save()
        ctx.translate(800 + jx, 1500)
        ctx.rotate(math.radians(-9))
        setc(ctx, "#020203")
        ctx.move_to(-150, 420)
        ctx.curve_to(-160, 250, -150, 120, -110, 60)
        ctx.curve_to(-90, 30, -60, 40, -70, 80)
        ctx.curve_to(-80, 140, -70, 180, -40, 230)
        ctx.line_to(120, 230)
        ctx.curve_to(160, 200, 150, 120, 120, 90)
        ctx.line_to(116, 40)
        ctx.curve_to(150, 30, 150, -10, 116, -16)
        ctx.line_to(116, -60)
        ctx.curve_to(152, -70, 150, -110, 116, -114)
        ctx.line_to(116, 420)
        ctx.close_path()
        ctx.fill()
        ctx.restore()

    def camera(self, t):
        z, fx, fy = super().camera(t)
        if self.buzz_t is not None and 0 <= t - self.buzz_t < 0.6:
            k = 1 - (t - self.buzz_t) / 0.6
            fx += 0.003 * k * math.sin(t * 120)
        for lt in self.lock_ts:
            if 0 <= t - lt < 0.25:
                fy += 0.0025 * (1 - (t - lt) / 0.25)
        return z, fx, fy

    def dynamic(self, ctx, t):
        warm = ["#e8b066", "#d9a35e", "#f0c47a"]
        blue = "#9fd4ff"
        for k, d in enumerate(self.doors()):
            a = 0.8 + 0.06 * math.sin(t * 2.1 + k)
            col = warm[k]
            if self.buzz_t is not None and t >= self.buzz_t:
                b = ramp(t, self.buzz_t + 0.08 * k, self.buzz_t + 0.08 * k + 0.15)
                col = blue if b > 0.5 else col
                a = 0.8 + 0.4 * b
            if self.lock_ts:
                col = blue
                a = 1.0 - ramp(t, self.lock_ts[k], self.lock_ts[k] + 0.12)
                a = max(a, 0.0)
            self.door_light(ctx, d, a, col)
            if self.lock_ts and 0 <= t - self.lock_ts[k] < 0.2:
                setc(ctx, "#000000", 0.4 * (1 - (t - self.lock_ts[k]) / 0.2))
                ctx.move_to(*d[0])
                for q in d[1:]:
                    ctx.line_to(*q)
                ctx.close_path()
                ctx.fill()
        self.phone(ctx, t)


SCENES = {
    "window_across": WindowAcross,
    "glass_hands": GlassHands,
    "binoculars": Binoculars,
    "end_card": EndCard,
    "phone_chat": PhoneChat,
    "dark_hallway": DarkHallway,
}
