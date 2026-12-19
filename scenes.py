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


# ----------------------------------------------------------------- file 002: the frozen lake
def shanty(ctx, cx, base, s, col, win_col=None, win_a=1.0):
    """Ice-fishing shanty seen front-on: box, shed roof, stovepipe, one window."""
    w, h = 140 * s, 120 * s
    x0 = cx - w / 2
    setc(ctx, col)
    ctx.move_to(x0 - 6 * s, base - h)
    ctx.line_to(x0 - 6 * s, base - h - 30 * s)
    ctx.line_to(x0 + w + 6 * s, base - h - 6 * s)
    ctx.line_to(x0 + w + 6 * s, base - h)
    ctx.close_path()
    ctx.fill()
    ctx.rectangle(x0, base - h, w, h)
    ctx.fill()
    ctx.rectangle(x0 + w * 0.72, base - h - 62 * s, 9 * s, 52 * s)
    ctx.fill()
    win = (cx - 17 * s, base - h + 34 * s, 34 * s, 28 * s)
    if win_col:
        x, y, ww, hh = win
        setc(ctx, win_col, win_a)
        ctx.rectangle(x, y, ww, hh)
        ctx.fill()
    return win


def plank_wall(ctx, x0, y0, x1, y1, rng, base=(0.12, 0.08, 0.05), width=96):
    x = x0
    while x < x1:
        pw = width * rng.uniform(0.85, 1.15)
        v = rng.uniform(0.8, 1.2)
        ctx.set_source_rgb(base[0] * v, base[1] * v, base[2] * v)
        ctx.rectangle(x, y0, pw, y1 - y0)
        ctx.fill()
        for _ in range(3):
            gx = x + rng.uniform(8, pw - 8)
            setc(ctx, "#000000", rng.uniform(0.05, 0.12))
            ctx.set_line_width(rng.uniform(1, 3))
            ctx.move_to(gx, y0)
            ctx.line_to(gx + rng.uniform(-6, 6), y1)
            ctx.stroke()
        setc(ctx, "#050302")
        ctx.rectangle(x + pw - 3, y0, 4, y1 - y0)
        ctx.fill()
        for ny in (y0 + 120, y1 - 140):
            setc(ctx, "#050302", 0.8)
            ctx.arc(x + pw / 2, ny, 3.5, 0, TAU)
            ctx.fill()
        x += pw


def rrect(ctx, x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


def shake(t, hits, amp=0.006, decay=0.18):
    """Camera-shake offset from a list of impact times."""
    dx = dy = 0.0
    for th in hits:
        if th <= t < th + 1.0:
            k = math.exp(-(t - th) / decay)
            dx += amp * k * math.sin((t - th) * 70)
            dy += amp * 0.7 * k * math.cos((t - th) * 55)
    return dx, dy


def safe_cam(z, fx, fy):
    lim = max(0.0, (z - 1) / (2 * z))
    return z, min(max(fx, 0.5 - lim), 0.5 + lim), min(max(fy, 0.5 - lim), 0.5 + lim)


class SafeScene(Scene):
    def camera(self, t):
        z, fx, fy = super().camera(t)
        return safe_cam(z + 0.015, fx, fy)


class FrozenLake(SafeScene):
    """A frozen lake at night: far treeline, five lit shanties near the horizon and
    the narrator's own shanty in the foreground, footprints leading to it, light snow."""
    has_dynamic = True
    fog = 0.35
    push = 0.08
    focus = (0.45, 0.6)
    FAR = [(110, 872, 0.55), (290, 850, 0.36), (560, 846, 0.3), (760, 866, 0.48), (950, 896, 0.62)]
    MINE = (430, 1395, 2.2)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 0, 0, 830, [(0, "#03050a", 1), (0.6, "#0c1220", 1), (1, "#1c2638", 1)]))
        ctx.rectangle(0, 0, W, 830)
        ctx.fill()
        for _ in range(170):
            x, y = rng.uniform(0, W), rng.uniform(0, 760) ** 1.0
            setc(ctx, "#dfe8f5", rng.uniform(0.15, 0.8))
            ctx.arc(x, y, rng.uniform(0.7, 2.1), 0, TAU)
            ctx.fill()
        moon(ctx, 820, 440, 30)
        treeline(ctx, 772, 52, "#070a10", rng, W, step=14)
        ctx.set_source(vgrad(ctx, 0, 822, 0, H, [(0, "#2a3446", 1), (0.2, "#1d2533", 1), (1, "#0b0f16", 1)]))
        ctx.rectangle(0, 822, W, H - 822)
        ctx.fill()
        ctx.save()
        ctx.translate(820, 980)
        ctx.scale(1.0, 0.35)
        glow(ctx, 0, 0, 420, "#9fb3cc", 0.16)
        ctx.restore()
        for _ in range(60):
            y = 830 + (rng.random() ** 1.6) * 1050
            k = (y - 822) / 1100
            ww = 40 + 520 * k * rng.uniform(0.5, 1.2)
            hh = 2 + 16 * k
            ctx.save()
            ctx.translate(rng.uniform(-100, W + 100), y)
            ctx.scale(ww, hh)
            setc(ctx, "#4a5870", rng.uniform(0.12, 0.3))
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.fill()
            ctx.restore()
        setc(ctx, "#6a7b92", 0.35)
        ctx.set_line_width(2)
        for _ in range(5):
            x, y = rng.uniform(0, W), rng.uniform(1450, 1850)
            ctx.move_to(x, y)
            for _ in range(6):
                x += rng.uniform(-90, 90)
                y += rng.uniform(-40, 40)
                ctx.line_to(x, y)
            ctx.stroke()
        for cx, base, sc in self.FAR:
            ctx.save()
            ctx.translate(cx, base + 6 * sc)
            ctx.scale(1.0, 0.25)
            glow(ctx, 0, 0, 110 * sc, "#ffae55", 0.28)
            ctx.restore()
            x, y, w, h = shanty(ctx, cx, base, sc, "#05070b", "#f6c46e")
            glow(ctx, x + w / 2, y + h / 2, 34 * sc + 8, "#ffc06a", 0.45)
        # footprints to my shanty
        cx, base, sc = self.MINE
        for i in range(14):
            k = i / 13
            x = 640 + (cx + 110 - 640) * k + 40 * math.sin(k * 3)
            y = 1900 + (base + 10 - 1900) * k
            s = 1.0 - 0.45 * k
            for side in (-1, 1):
                ctx.save()
                ctx.translate(x + side * 16 * s + (8 if i % 2 else -8) * s, y + side * 5)
                ctx.scale(10 * s, 5 * s)
                setc(ctx, "#05070a", 0.6)
                ctx.arc(0, 0, 1, 0, TAU)
                ctx.fill()
                ctx.restore()
        ctx.save()
        ctx.translate(cx, base + 10)
        ctx.scale(1.0, 0.22)
        glow(ctx, 0, 0, 380, "#ffae55", 0.3)
        ctx.restore()
        x, y, w, h = shanty(ctx, cx, base, sc, "#04060a")
        self.my_win = (x, y, w, h)
        setc(ctx, "#030406")
        ctx.rectangle(cx - 140 * sc / 2 - 8, base - 6, 140 * sc + 16, 10)
        ctx.fill()
        rng2 = np.random.default_rng(self.p.get("seed", 1) + 100)
        self.snow = [(rng2.uniform(0, W), rng2.uniform(0, H), rng2.uniform(25, 70), rng2.uniform(1.2, 3.4),
                      rng2.uniform(0, TAU)) for _ in range(90)]

    def dynamic(self, ctx, t):
        x, y, w, h = self.my_win
        flick = 0.9 + 0.1 * math.sin(t * 13) * math.sin(t * 2.3 + 1)
        lit_window(ctx, x, y, w, h, inner="#ffd585", outer="#c27a26", frame="#04060a")
        setc(ctx, "#000000", 1 - flick)
        ctx.rectangle(x, y, w, h)
        ctx.fill()
        glow(ctx, x + w / 2, y + h / 2, 150, "#ffb860", 0.22 * flick)
        # stovepipe smoke
        cx, base, sc = self.MINE
        px, py = cx - 70 * sc + 140 * sc * 0.72 + 4 * sc, base - 120 * sc - 62 * sc
        for i in range(7):
            ph = (t * 0.22 + i / 7) % 1.0
            setc(ctx, "#8a96a8", 0.10 * (1 - ph))
            ctx.arc(px + 40 * ph + 8 * math.sin(t + i), py - 260 * ph, 10 + 40 * ph, 0, TAU)
            ctx.fill()
        for x0, y0, sp, r, ph in self.snow:
            yy = (y0 + sp * t) % self.H
            xx = x0 + 14 * math.sin(t * 0.6 + ph)
            setc(ctx, "#e8eef6", 0.55)
            ctx.arc(xx, yy, r, 0, TAU)
            ctx.fill()


class ShantyHole(SafeScene):
    """Inside the shanty, looking down at the ice floor: plank wall, small window,
    hanging lantern, bucket with a camera monitor. Knocks shake the room, cracks spread
    at 'underneath', the hole opens at 'drill' and the cable goes in at 'camera'."""
    has_dynamic = True
    fog = 0.12
    flicker = 0.04
    push = 0.07
    focus = (0.52, 0.6)
    HOLE = (560, 1430, 175, 60)

    def camera(self, t):
        z, fx, fy = super().camera(t)
        hits = [self.word_time("twice", 0, 0.0), self.word_time("twice", 0, 0.0) + 0.3,
                self.word_time("come", 1, 0.0), self.word_time("come", 1, 0.0) + 0.3]
        dx, dy = shake(t, hits, 0.005)
        bx, by = shake(t, [self.word_time("underneath", 1, 0.0)], 0.012, 0.3)
        return safe_cam(z + 0.02, fx + dx + bx, fy + dy + by)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        plank_wall(ctx, 0, 0, W, 890, rng)
        # window with the lake outside
        wx, wy, ww, wh = 650, 400, 250, 200
        ctx.set_source(vgrad(ctx, 0, wy, 0, wy + wh, [(0, "#060a12", 1), (0.6, "#16202e", 1), (1, "#1b2331", 1)]))
        ctx.rectangle(wx, wy, ww, wh)
        ctx.fill()
        setc(ctx, "#05070b")
        ctx.rectangle(wx, wy + 118, ww, 10)
        ctx.fill()
        for dx, dy in ((40, 128), (150, 132), (205, 126)):
            glow(ctx, wx + dx, wy + dy - 6, 16, "#ffbf66", 0.6)
            setc(ctx, "#ffd486")
            ctx.rectangle(wx + dx - 3, wy + dy - 9, 6, 5)
            ctx.fill()
        for cx, cy in ((wx, wy), (wx + ww, wy), (wx, wy + wh), (wx + ww, wy + wh)):
            ctx.save()
            ctx.rectangle(wx, wy, ww, wh)
            ctx.clip()
            glow(ctx, cx, cy, 90, "#dfe8f2", 0.35)
            ctx.restore()
        setc(ctx, "#0e0905")
        ctx.set_line_width(16)
        ctx.rectangle(wx, wy, ww, wh)
        ctx.stroke()
        ctx.rectangle(wx + ww / 2 - 5, wy, 10, wh)
        ctx.fill()
        # floor of ice
        ctx.set_source(vgrad(ctx, 0, 880, 0, H, [(0, "#3a3c42", 1), (0.35, "#262a31", 1), (1, "#101216", 1)]))
        ctx.rectangle(0, 880, W, H - 880)
        ctx.fill()
        for _ in range(40):
            setc(ctx, "#8a96a6", rng.uniform(0.04, 0.12))
            ctx.save()
            ctx.translate(rng.uniform(0, W), rng.uniform(920, 1900))
            ctx.scale(rng.uniform(40, 200), rng.uniform(4, 16))
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.fill()
            ctx.restore()
        setc(ctx, "#070504")
        ctx.rectangle(0, 878, W, 22)
        ctx.fill()
        # lantern light over everything
        glow(ctx, 290, 440, 1100, "#ffae55", 0.2)
        # auger leaning on the wall
        setc(ctx, "#08090a")
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_width(12)
        ctx.move_to(968, 1250)
        ctx.line_to(930, 640)
        ctx.stroke()
        ctx.set_line_width(14)
        ctx.move_to(880, 642)
        ctx.line_to(985, 636)
        ctx.stroke()
        ctx.set_line_width(5)
        for i in range(6):
            yy = 1236 - i * 40
            xx = 968 - (1250 - yy) * 38 / 610
            ctx.save()
            ctx.translate(xx, yy)
            ctx.rotate(-0.35)
            ctx.scale(42, 13)
            ctx.arc(0, 0, 1, 0.1, math.pi - 0.1)
            ctx.restore()
            ctx.stroke()
        setc(ctx, "#3b4048", 0.5)
        ctx.set_line_width(3)
        ctx.move_to(963, 1240)
        ctx.line_to(927, 660)
        ctx.stroke()
        # bucket and the monitor on it
        setc(ctx, "#0c0d10")
        ctx.move_to(118, 1150)
        ctx.line_to(302, 1150)
        ctx.line_to(288, 1340)
        ctx.line_to(132, 1340)
        ctx.close_path()
        ctx.fill()
        setc(ctx, "#2b2f36", 0.8)
        ctx.rectangle(112, 1146, 196, 10)
        ctx.fill()
        setc(ctx, "#121418")
        rrect(ctx, 138, 1040, 146, 110, 12)
        ctx.fill()
        setc(ctx, "#030404")
        ctx.rectangle(152, 1054, 118, 78)
        ctx.fill()
        # where the hole will be: a scuffed ring
        x, y, rx, ry = self.HOLE
        ctx.save()
        ctx.translate(x, y)
        ctx.scale(rx + 10, ry + 4)
        setc(ctx, "#a9b4c0", 0.12)
        ctx.set_line_width(0.06)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.stroke()
        ctx.restore()
        rng3 = np.random.default_rng(self.p.get("seed", 1) + 7)
        self.cracks = []
        for i in range(9):
            a = TAU * i / 9 + rng3.uniform(-0.2, 0.2)
            pts, r = [], 1.0
            for _ in range(6):
                r += rng3.uniform(0.25, 0.6)
                aa = a + rng3.uniform(-0.12, 0.12)
                pts.append((x + math.cos(aa) * rx * r, y + math.sin(aa) * ry * r))
            self.cracks.append(pts)
        self.shavings = [(x + math.cos(a) * rx * rr, y + math.sin(a) * ry * rr, rng3.uniform(2, 6))
                         for a, rr in zip(rng3.uniform(0, TAU, 160), rng3.uniform(1.08, 1.7, 160))]

    def dynamic(self, ctx, t):
        x, y, rx, ry = self.HOLE
        t_crack = self.word_time("underneath", 1, self.dur * 0.3)
        t_drill = self.word_time("drill", 3, self.dur * 0.7)
        t_cam = self.word_time("camera", 3, self.dur * 0.85)
        # lantern
        sw = math.radians(3 * math.sin(t * 1.3))
        for th in (self.word_time("underneath", 1, -9),):
            if th <= t < th + 2:
                sw += math.radians(9 * math.exp(-(t - th) / 0.5) * math.sin((t - th) * 9))
        ctx.save()
        ctx.translate(290, 0)
        ctx.rotate(sw)
        setc(ctx, "#060606")
        ctx.set_line_width(4)
        ctx.move_to(0, 0)
        ctx.line_to(0, 330)
        ctx.stroke()
        ctx.set_line_width(5)
        ctx.arc(0, 380, 48, math.pi, TAU)
        ctx.stroke()
        flick = 0.9 + 0.1 * math.sin(t * 19) * math.sin(t * 3.7)
        glow(ctx, 0, 410, 190, "#ffb45c", 0.45 * flick)
        ctx.set_source(rgrad(0, 410, 4, 40, [(0, "#fff1c8", 1), (0.6, "#ffbe62", 1), (1, "#c47a2a", 1)]))
        ctx.save()
        ctx.translate(0, 412)
        ctx.scale(34, 44)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.fill()
        setc(ctx, "#0a0a0a")
        ctx.rectangle(-38, 358, 76, 14)
        ctx.rectangle(-42, 452, 84, 18)
        ctx.fill()
        ctx.restore()
        # cracks under the floor
        k = ramp(t, t_crack, t_crack + 0.35)
        if k > 0:
            setc(ctx, "#d5dee8", 0.42)
            ctx.set_line_width(2.2)
            for pts in self.cracks:
                n = max(1, int(len(pts) * k))
                ctx.move_to(x, y)
                for px, py in pts[:n]:
                    ctx.line_to(px, py)
                ctx.stroke()
        # the hole
        h = ramp(t, t_drill, t_drill + 0.5)
        if h > 0:
            for sx, sy, r in self.shavings:
                setc(ctx, "#d9e1ea", 0.55 * h)
                ctx.arc(sx, sy, r, 0, TAU)
                ctx.fill()
            ctx.save()
            ctx.translate(x, y)
            ctx.scale(rx * (0.6 + 0.4 * h), ry * (0.6 + 0.4 * h))
            setc(ctx, "#c5d0db", 0.8 * h)
            ctx.arc(0, 0, 1.13, 0, TAU)
            ctx.fill()
            ctx.set_source(rgrad(0, -0.2, 0.1, 1.0, [(0, "#0d1a24", h), (1, "#010203", h)]))
            ctx.arc(0, 0, 1.0, 0, TAU)
            ctx.fill()
            ctx.restore()
            for i in range(3):
                ph = (t * 0.4 + i / 3) % 1
                setc(ctx, "#ffcf8a", 0.16 * h * (1 - ph))
                ctx.set_line_width(2)
                ctx.save()
                ctx.translate(x - 50, y - 12)
                ctx.scale(30 + 90 * ph, 8 + 22 * ph)
                ctx.arc(0, 0, 1, 0, TAU)
                ctx.restore()
                ctx.stroke()
        # monitor and cable
        c = ramp(t, t_cam, t_cam + 0.4)
        if c > 0:
            ctx.set_source(rgrad(211, 1093, 5, 80, [(0, "#7fd3a0", c), (1, "#1f5a3a", c)]))
            ctx.rectangle(152, 1054, 118, 78)
            ctx.fill()
            glow(ctx, 211, 1093, 160, "#6fd39a", 0.18 * c)
            drop = ramp(t, t_cam, t_cam + 1.2)
            setc(ctx, "#030303", c)
            ctx.set_line_width(6)
            ctx.move_to(270, 1150)
            ctx.curve_to(360, 1420, 470, 1380, x + 10, y - 10 + 40 * (1 - drop))
            ctx.stroke()


class IceCamera(SafeScene):
    """Close-up of the underwater camera monitor, looking up at the underside of the ice.
    Handprints appear at line 1, a hand slides in at line 3, knocks at 'knocks', the
    feed dies at 'black'."""
    has_dynamic = True
    fog = 0.05
    flicker = 0.03
    push = 0.06
    focus = (0.5, 0.45)
    SCR = (140, 380, 800, 960)
    HOLE = (560, 468)
    ICE_END = 820

    def camera(self, t):
        z, fx, fy = super().camera(t)
        tk = self.word_time("knocks", 4, -9)
        dx, dy = shake(t, [tk, tk + 0.3], 0.007)
        return safe_cam(z + 0.02, fx + dx, fy + dy)

    def _ice_y(self, d):
        return self.SCR[1] + (self.ICE_END - self.SCR[1]) * (d ** 0.75)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        fill_bg(ctx, W, H, "#0b0806")
        glow(ctx, 160, 200, 900, "#ffae55", 0.14)
        # device body
        setc(ctx, "#15171b")
        rrect(ctx, 90, 320, 900, 1200, 46)
        ctx.fill()
        setc(ctx, "#262a30", 0.9)
        ctx.set_line_width(4)
        rrect(ctx, 92, 322, 896, 1196, 44)
        ctx.stroke()
        setc(ctx, "#050607")
        rrect(ctx, 126, 366, 828, 988, 16)
        ctx.fill()
        for i, bx in enumerate((400, 540, 680)):
            setc(ctx, "#0a0b0d")
            ctx.arc(bx, 1435, 34, 0, TAU)
            ctx.fill()
            setc(ctx, "#30353c", 0.8)
            ctx.set_line_width(3)
            ctx.arc(bx, 1435, 34, 0, TAU)
            ctx.stroke()
        ctx.select_font_face("Anonymous Pro")
        ctx.set_font_size(24)
        setc(ctx, "#5d636c")
        ctx.move_to(150, 1442)
        ctx.show_text("CAM-1")
        setc(ctx, "#2bd46a")
        ctx.arc(860, 1435, 7, 0, TAU)
        ctx.fill()
        # screen: underside of the ice, then open water
        x, y, w, h = self.SCR
        ctx.save()
        ctx.rectangle(x, y, w, h)
        ctx.clip()
        ctx.set_source(vgrad(ctx, 0, y, 0, y + h, [(0, "#8dbaa0", 1), (0.46, "#2f5b49", 1),
                                                  (0.5, "#24493b", 1), (1, "#06120c", 1)]))
        ctx.rectangle(x, y, w, h)
        ctx.fill()
        for _ in range(70):
            d = rng.random()
            yy = self._ice_y(d)
            ctx.save()
            ctx.translate(rng.uniform(x - 60, x + w + 60), yy)
            ctx.scale((220 - 170 * d) * rng.uniform(0.5, 1.4), (26 - 20 * d) * rng.uniform(0.5, 1.4))
            setc(ctx, "#d6f2df" if rng.random() < 0.5 else "#123326", rng.uniform(0.04, 0.12))
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.fill()
            ctx.restore()
        hx, hy = self.HOLE
        for i in range(5):
            a = -0.5 + i * 0.25
            setc(ctx, "#e8fff0", 0.05)
            ctx.move_to(hx - 40, hy)
            ctx.line_to(hx + 40, hy)
            ctx.line_to(hx + 40 + math.sin(a) * 900 + 120, hy + 900)
            ctx.line_to(hx - 40 + math.sin(a) * 900 - 120, hy + 900)
            ctx.close_path()
            ctx.fill()
        glow(ctx, hx, hy, 220, "#f2fff5", 0.55)
        ctx.save()
        ctx.translate(hx, hy)
        ctx.scale(92, 38)
        setc(ctx, "#fbfffc")
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.fill()
        ctx.restore()
        setc(ctx, "#04100a", 0.9)
        ctx.set_line_width(6)
        ctx.move_to(hx + 4, hy)
        ctx.line_to(hx + 70, y)
        ctx.stroke()
        ctx.restore()
        # handprints, pre-rendered and faded in later
        self.prints = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        pc = cairo.Context(self.prints)
        pc.rectangle(x, y, w, h)
        pc.clip()
        r2 = np.random.default_rng(self.p.get("seed", 1) + 31)
        placed = []
        tries = 0
        while len(placed) < 46 and tries < 6000:
            tries += 1
            d = 0.03 + 0.9 * r2.random() ** 1.3
            u = r2.uniform(-1.15, 1.15)
            sz = 105 * (1 - 0.72 * d)
            px = hx + u * (1 - 0.5 * d) * 560
            py = self._ice_y(d)
            if py < y + 70 and abs(px - (x + w / 2)) < 330:
                continue
            if math.hypot(px - hx, (py - hy) * 2.2) < 170:
                continue
            if any(math.hypot(px - qx, py - qy) < 0.95 * max(sz, qs) for qx, qy, qs in placed):
                continue
            placed.append((px, py, sz))
            ang = 70 + r2.uniform(-35, 35) + (180 if r2.random() < 0.15 else 0)
            hand(pc, px, py, sz, ang, "#0a1f16", r2.uniform(0.5, 0.72), spread=r2.uniform(1.05, 1.35))
        self.prints.flush()
        # scanlines + screen vignette
        self.scan = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        sc2 = cairo.Context(self.scan)
        setc(sc2, "#000000", 0.16)
        for yy in range(y, y + h, 4):
            sc2.rectangle(x, yy, w, 1.6)
        sc2.fill()
        sc2.set_source(rgrad(x + w / 2, y + h / 2, h * 0.3, h * 0.72,
                             [(0, "#000000", 0), (1, "#000000", 0.6)]))
        sc2.rectangle(x, y, w, h)
        sc2.fill()
        self.scan.flush()
        r3 = np.random.default_rng(5)
        self.motes = [(r3.uniform(x, x + w), r3.uniform(y, y + h), r3.uniform(4, 16), r3.uniform(1, 3), r3.uniform(0, TAU))
                      for _ in range(70)]
        self.fish = [(260, 1000, 22, 0.0), (620, 1120, -16, 1.2), (820, 940, 12, 2.3)]

    def _perch(self, ctx, x, y, s, flip, t, ph):
        ctx.save()
        ctx.translate(x, y)
        ctx.scale(flip * s, s)
        wig = math.sin(t * 6 + ph) * 0.25
        setc(ctx, "#0b2018", 0.8)
        ctx.save()
        ctx.scale(46, 15)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.fill()
        ctx.move_to(-40, 0)
        ctx.line_to(-70, -16 + 10 * wig)
        ctx.line_to(-70, 16 + 10 * wig)
        ctx.close_path()
        ctx.fill()
        ctx.move_to(-10, -12)
        ctx.line_to(8, -26)
        ctx.line_to(22, -12)
        ctx.close_path()
        ctx.fill()
        ctx.restore()

    def dynamic(self, ctx, t):
        x, y, w, h = self.SCR
        hx, hy = self.HOLE
        t_hp = self.line_start(1)
        t_hand = self.line_start(3)
        t_hand_end = self.line_start(4)
        t_kn = self.word_time("knocks", 4, self.line_start(4))
        t_blk = self.word_time("black", 5, self.line_start(5))
        ctx.save()
        ctx.rectangle(x, y, w, h)
        ctx.clip()
        for mx, my, sp, r, ph in self.motes:
            yy = y + (my - y + sp * t) % h
            setc(ctx, "#cfeedd", 0.22)
            ctx.arc(mx + 8 * math.sin(t * 0.7 + ph), yy, r, 0, TAU)
            ctx.fill()
        flee = max(0.0, t - t_hp)
        for fx, fy, v, ph in self.fish:
            xx = fx + v * t + (v * 14) * flee
            self._perch(ctx, xx, fy + 10 * math.sin(t * 0.8 + ph), 1.0, 1 if v > 0 else -1, t, ph)
        a = ramp(t, t_hp - 0.05, t_hp + 0.6)
        if a > 0:
            ctx.set_source_surface(self.prints, 0, 0)
            ctx.paint_with_alpha(a)
        if t >= t_hand:
            k = ramp(t, t_hand, t_hand_end)
            px = 1040 + (hx + 175 - 1040) * k
            py = hy + 150 - 40 * k
            if t >= t_kn:
                for th in (t_kn, t_kn + 0.3):
                    if th <= t < th + 0.25:
                        q = (t - th) / 0.25
                        py += 34 * math.sin(math.pi * q) * (1 if q < 1 else 0)
            col = "#04100b"
            setc(ctx, col, 0.95)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.set_line_width(70)
            ctx.move_to(px + 80, py + 40)
            ctx.line_to(px + 420, py + 230)
            ctx.stroke()
            hand(ctx, px, py, 215, -62, col, 0.95, spread=1.15)
        if t >= t_kn:
            for th in (t_kn, t_kn + 0.3):
                if th <= t < th + 0.2:
                    setc(ctx, "#eafff0", 0.18 * (1 - (t - th) / 0.2))
                    ctx.rectangle(x, y, w, h)
                    ctx.fill()
        rng = np.random.default_rng(int(t * 30) + 1)
        for _ in range(140):
            setc(ctx, "#e4ffe9", rng.uniform(0.05, 0.22))
            ctx.rectangle(rng.uniform(x, x + w), rng.uniform(y, y + h), rng.uniform(1, 4), rng.uniform(1, 3))
        ctx.fill()
        ctx.set_source_surface(self.scan, 0, 0)
        ctx.paint()
        # on-screen display
        ctx.select_font_face("Anonymous Pro")
        ctx.set_font_size(32)
        setc(ctx, "#e2fbe6", 0.85)
        ctx.move_to(x + 30, y + 52)
        ctx.show_text("CAM 1   DEPTH 14.2 FT")
        ctx.move_to(x + w - 120, y + 52)
        ctx.show_text("34°F")
        secs = 37 + int(t)
        ctx.move_to(x + 30, y + h - 30)
        ctx.show_text(f"02:{14 + secs // 60:02d}:{secs % 60:02d}")
        if int(t * 1.6) % 2 == 0:
            setc(ctx, "#ff3b30", 0.9)
            ctx.arc(x + w - 132, y + h - 41, 9, 0, TAU)
            ctx.fill()
            setc(ctx, "#e2fbe6", 0.85)
            ctx.move_to(x + w - 112, y + h - 30)
            ctx.show_text("REC")
        # signal dies
        if t >= t_blk - 0.05:
            k = (t - t_blk + 0.05) / 0.4
            if k < 1:
                rr = np.random.default_rng(int(t * 60) + 7)
                for _ in range(40):
                    v = rr.uniform(0.2, 1.0)
                    ctx.set_source_rgba(v, v, v, 0.8)
                    ctx.rectangle(x, rr.uniform(y, y + h), w, rr.uniform(2, 30))
                    ctx.fill()
            else:
                setc(ctx, "#020303")
                ctx.rectangle(x, y, w, h)
                ctx.fill()
                if True:
                    ctx.set_font_size(54)
                    e = extents(ctx, "NO SIGNAL")
                    setc(ctx, "#d8d8d8", 0.85)
                    ctx.move_to(x + w / 2 - e.width / 2 - e.x_bearing, y + 330)
                    ctx.show_text("NO SIGNAL")
        ctx.restore()
        setc(ctx, "#ffffff", 0.035)
        ctx.move_to(x + 80, y)
        ctx.line_to(x + 300, y)
        ctx.line_to(x + 40, y + h)
        ctx.line_to(x - 180, y + h)
        ctx.close_path()
        ctx.fill()


class ShantyDoor(SafeScene):
    """Inside the shanty, facing the door and a small window. The lanterns across the lake
    go dark one by one from 'dark' (line 0); two knocks shake the door (params.door_line,
    word 'knocks'); from params.seep_line, lake water seeps in under the door."""
    has_dynamic = True
    fog = 0.08
    flicker = 0.05
    push = 0.04
    DOOR = (150, 430, 400, 1020)
    WIN = (640, 520, 300, 250)
    LIGHTS = [(690, 650, 0.8), (745, 640, 0.6), (812, 646, 0.7), (868, 656, 1.0), (905, 642, 0.55)]

    def _times(self):
        dl = self.p.get("door_line", 2)
        sl = self.p.get("seep_line", 3)
        t_dark = self.word_time("dark", 0, self.line_start(0) + 1.5)
        t_k = self.word_time("knocks", dl, self.line_start(dl))
        return t_dark, t_k, self.line_start(sl)

    def camera(self, t):
        t_dark, t_k, t_seep = self._times()
        k = smooth(t / max(self.dur, 0.01))
        s = ramp(t, t_seep - 0.3, t_seep + 3.2)
        z = 1 + 0.04 * k + 0.2 * s
        fx = 0.5 + (0.36 - 0.5) * s
        fy = 0.5 + (0.66 - 0.5) * s
        dx, dy = shake(t, [t_k, t_k + 0.3], 0.004)
        return safe_cam(z + 0.02, fx + dx, fy + dy)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        plank_wall(ctx, 0, 0, W, 1452, rng, base=(0.11, 0.075, 0.045))
        ctx.set_source(vgrad(ctx, 0, 1450, 0, H, [(0, "#34363c", 1), (0.4, "#1f2227", 1), (1, "#0e1013", 1)]))
        ctx.rectangle(0, 1450, W, H - 1450)
        ctx.fill()
        for _ in range(25):
            setc(ctx, "#8a96a6", rng.uniform(0.04, 0.1))
            ctx.save()
            ctx.translate(rng.uniform(0, W), rng.uniform(1470, 1900))
            ctx.scale(rng.uniform(60, 240), rng.uniform(4, 14))
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.restore()
            ctx.fill()
        x, y, w, h = self.DOOR
        setc(ctx, "#060403")
        ctx.rectangle(x - 22, y - 22, w + 44, h + 22)
        ctx.fill()
        # gap under the door: moonlit snow outside
        setc(ctx, "#9fb4c9", 0.9)
        ctx.rectangle(x + 10, y + h - 2, w - 20, 12)
        ctx.fill()
        ctx.save()
        ctx.translate(x + w / 2, y + h + 14)
        ctx.scale(1.0, 0.12)
        glow(ctx, 0, 0, 260, "#9fb4c9", 0.3)
        ctx.restore()
        # window and the lake
        wx, wy, ww, wh = self.WIN
        ctx.set_source(vgrad(ctx, 0, wy, 0, wy + wh, [(0, "#04070d", 1), (0.5, "#111a28", 1), (1, "#1b2331", 1)]))
        ctx.rectangle(wx, wy, ww, wh)
        ctx.fill()
        setc(ctx, "#05070b")
        ctx.rectangle(wx, wy + 122, ww, 12)
        ctx.fill()
        for lx, ly, s in self.LIGHTS:
            setc(ctx, "#04060a")
            ctx.rectangle(lx - 14 * s, ly - 20 * s, 28 * s, 22 * s)
            ctx.fill()
        for _ in range(30):
            setc(ctx, "#dfe8f5", rng.uniform(0.2, 0.7))
            ctx.arc(rng.uniform(wx, wx + ww), rng.uniform(wy, wy + 100), rng.uniform(0.6, 1.6), 0, TAU)
            ctx.fill()
        # lantern light from up right
        glow(ctx, 1020, 260, 1300, "#ffae55", 0.2)
        # the door itself, pre-rendered so it can rattle
        self.door = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
        dc = cairo.Context(self.door)
        plank_wall(dc, 0, 0, w, h, np.random.default_rng(77), base=(0.15, 0.1, 0.06), width=100)
        dc.set_source(rgrad(w + 300, -200, 100, 1400, [(0, "#ffae55", 0.18), (1, "#ffae55", 0)]))
        dc.rectangle(0, 0, w, h)
        dc.fill()
        setc(dc, "#0b0704")
        for by in (150, h - 190):
            dc.rectangle(0, by, w, 46)
        dc.fill()
        dc.set_line_width(46)
        dc.move_to(20, h - 170)
        dc.line_to(w - 20, 196)
        dc.stroke()
        setc(dc, "#050505")
        for by in (160, h - 180):
            dc.rectangle(-4, by + 6, 120, 30)
        dc.fill()
        dc.set_line_width(10)
        dc.arc(w - 70, h * 0.5, 28, -math.pi / 2, math.pi / 2)
        dc.stroke()
        dc.rectangle(w - 82, h * 0.5 - 40, 18, 80)
        dc.fill()
        self.door.flush()
        r2 = np.random.default_rng(3)
        self.dust = [(r2.uniform(x, x + w), r2.uniform(0, 0.25), r2.uniform(1.5, 3.5)) for _ in range(40)]

    def dynamic(self, ctx, t):
        t_dark, t_k, t_seep = self._times()
        x, y, w, h = self.DOOR
        wx, wy, ww, wh = self.WIN
        # lights across the lake, going out one by one
        ctx.save()
        ctx.rectangle(wx, wy, ww, wh)
        ctx.clip()
        order = [3, 0, 4, 1, 2]
        for n, i in enumerate(order):
            lx, ly, s = self.LIGHTS[i]
            off = t_dark + n * 0.55
            on = 1 - ramp(t, off, off + 0.15)
            if on > 0:
                f = on * (0.9 + 0.1 * math.sin(t * 11 + i))
                glow(ctx, lx, ly - 10 * s, 34 * s, "#ffbf66", 0.6 * f)
                setc(ctx, "#ffd486", f)
                ctx.rectangle(lx - 5 * s, ly - 15 * s, 10 * s, 7 * s)
                ctx.fill()
        for cx, cy in ((wx, wy), (wx + ww, wy), (wx, wy + wh), (wx + ww, wy + wh)):
            glow(ctx, cx, cy, 110, "#dfe8f2", 0.3)
        ctx.restore()
        setc(ctx, "#0e0905")
        ctx.set_line_width(18)
        ctx.rectangle(wx, wy, ww, wh)
        ctx.stroke()
        ctx.rectangle(wx + ww / 2 - 6, wy, 12, wh)
        ctx.rectangle(wx, wy + wh / 2 - 6, ww, 12)
        ctx.fill()
        # something standing outside, blocking the gap
        fa = ramp(t, t_k - 0.4, t_k)
        if fa > 0:
            for fx0 in (x + 135, x + 245):
                setc(ctx, "#020203", fa)
                ctx.rectangle(fx0, y + h - 2, 62, 12)
                ctx.fill()
        # the door rattles on each knock
        dx = 0.0
        for th in (t_k, t_k + 0.3):
            if th <= t < th + 0.3:
                dx += 5 * math.exp(-(t - th) / 0.07) * math.sin((t - th) * 90)
        ctx.set_source_surface(self.door, x + dx, y)
        ctx.paint()
        if t >= t_k:
            for dx0, d0, r in self.dust:
                fall = (t - t_k) - d0
                if 0 < fall < 1.6:
                    setc(ctx, "#cdbfa8", 0.5 * (1 - fall / 1.6))
                    ctx.arc(dx0 + 10 * math.sin(fall * 3 + r), y + 260 * fall * fall + 4, r, 0, TAU)
                    ctx.fill()
        # lake water seeping in under the door
        k = ramp(t, t_seep, t_seep + 3.0)
        if k > 0:
            ctx.save()
            ctx.rectangle(0, y + h + 6, self.W, self.H)
            ctx.clip()
            cx, cy = x + w / 2, y + h + 6
            ctx.save()
            ctx.translate(cx, cy)
            ctx.scale(70 + 250 * k, 10 + 120 * k)
            ctx.set_source(rgrad(0, 0, 0.1, 1.0, [(0, "#020406", 0.92), (0.85, "#05090d", 0.85), (1, "#05090d", 0)]))
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.fill()
            ctx.restore()
            for i, (ox, sx) in enumerate(((-0.55, 0.35), (0.5, 0.3), (0.05, 0.5))):
                ctx.save()
                ctx.translate(cx + ox * (70 + 250 * k), cy + (20 + 60 * k) * (0.6 + 0.3 * i))
                ctx.scale((60 + 120 * k) * sx * 2, (6 + 40 * k) * 0.8)
                setc(ctx, "#04070a", 0.8 * k)
                ctx.arc(0, 0, 1, 0, TAU)
                ctx.fill()
                ctx.restore()
            ctx.save()
            ctx.translate(cx + 90 * k, cy + 30 + 40 * k)
            ctx.scale(90 * k + 1, 3.5 * k + 0.5)
            setc(ctx, "#ffcf8a", 0.12 * k * (0.85 + 0.15 * math.sin(t * 2.2)))
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.fill()
            ctx.restore()
            ctx.restore()


# ----------------------------------------------------------------- file 003: the drive-in
def ell(ctx, cx, cy, rx, ry):
    """Elliptical path (does not touch the source)."""
    ctx.save()
    ctx.translate(cx, cy)
    ctx.scale(max(rx, 0.01), max(ry, 0.01))
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()


def car_side(ctx, cx, base, s, col, win_col=None):
    """Old sedan, side view, facing left. base = ground line."""
    def P(x, y):
        return cx + x * s, base + y * s
    setc(ctx, col)
    ctx.move_to(*P(-235, -40))
    ctx.curve_to(*P(-240, -70), *P(-232, -92), *P(-200, -98))
    ctx.line_to(*P(-110, -102))
    ctx.curve_to(*P(-85, -150), *P(-60, -158), *P(-20, -160))
    ctx.line_to(*P(70, -160))
    ctx.curve_to(*P(110, -158), *P(130, -140), *P(150, -104))
    ctx.line_to(*P(215, -98))
    ctx.curve_to(*P(238, -92), *P(242, -70), *P(238, -40))
    ctx.line_to(*P(238, -26))
    ctx.line_to(*P(-235, -26))
    ctx.close_path()
    ctx.fill()
    for wx in (-145, 140):
        setc(ctx, col)
        ctx.arc(*P(wx, -30), 38 * s, 0, TAU)
        ctx.fill()
        setc(ctx, "#000000", 0.6)
        ctx.arc(*P(wx, -30), 16 * s, 0, TAU)
        ctx.fill()
    if win_col:
        setc(ctx, win_col)
        ctx.move_to(*P(-92, -106))
        ctx.curve_to(*P(-72, -144), *P(-55, -150), *P(-25, -150))
        ctx.line_to(*P(20, -150))
        ctx.line_to(*P(20, -106))
        ctx.close_path()
        ctx.fill()
        ctx.move_to(*P(32, -106))
        ctx.line_to(*P(32, -150))
        ctx.line_to(*P(68, -150))
        ctx.curve_to(*P(100, -148), *P(118, -132), *P(132, -106))
        ctx.close_path()
        ctx.fill()


def speaker_post(ctx, x, base, s, col):
    setc(ctx, col)
    ctx.rectangle(x - 4 * s, base - 120 * s, 8 * s, 120 * s)
    ctx.fill()
    for side in (-1, 1):
        rrect(ctx, x + side * 10 * s - (36 * s if side < 0 else 0), base - 128 * s, 36 * s, 44 * s, 5 * s)
        ctx.fill()


def screen_frame(ctx, x, y, w, h, col="#05060a"):
    setc(ctx, col)
    ctx.rectangle(x - 18, y - 18, w + 36, h + 36)
    ctx.fill()
    ctx.set_line_width(7)
    for lx in (x + w * 0.2, x + w * 0.5, x + w * 0.8):
        ctx.rectangle(lx - 16, y + h, 32, 140)
        ctx.fill()
        ctx.move_to(lx - 70, y + h + 140)
        ctx.line_to(lx + 70, y + h + 18)
        ctx.move_to(lx + 70, y + h + 140)
        ctx.line_to(lx - 70, y + h + 18)
        ctx.stroke()


class DriveIn(SafeScene):
    """Wide night shot of an empty drive-in: the big screen, rows of speaker posts,
    the projection booth, and one car left in the back row. The screen flashes white
    twice from the word 'flashed'."""
    has_dynamic = True
    fog = 0.4
    push = 0.07
    SCR = (130, 420, 820, 420)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 0, 0, 1000, [(0, "#04050a", 1), (0.7, "#0e1320", 1), (1, "#1a2030", 1)]))
        ctx.rectangle(0, 0, W, 1000)
        ctx.fill()
        for _ in range(150):
            setc(ctx, "#dfe8f5", rng.uniform(0.15, 0.75))
            ctx.arc(rng.uniform(0, W), rng.uniform(0, 900), rng.uniform(0.7, 2.0), 0, TAU)
            ctx.fill()
        treeline(ctx, 930, 70, "#06080d", rng, W, step=16)
        ctx.set_source(vgrad(ctx, 0, 995, 0, H, [(0, "#1a1d24", 1), (0.4, "#121419", 1), (1, "#08090b", 1)]))
        ctx.rectangle(0, 995, W, H - 995)
        ctx.fill()
        for _ in range(900):
            y = 1000 + rng.random() ** 1.4 * 920
            setc(ctx, "#5c6270", rng.uniform(0.05, 0.18))
            ctx.arc(rng.uniform(0, W), y, 0.6 + 2.2 * (y - 1000) / 920, 0, TAU)
            ctx.fill()
        x, y, w, h = self.SCR
        screen_frame(ctx, x, y, w, h)
        for row, (ry, sc) in enumerate(((1050, 0.35), (1120, 0.45), (1215, 0.6), (1345, 0.8))):
            n = int(10 / sc)
            for i in range(n + 1):
                px = (i + 0.5 * (row % 2)) * W / n
                speaker_post(ctx, px, ry, sc, "#07080b")
        # projection booth
        setc(ctx, "#0a0b0e")
        ctx.rectangle(420, 1060, 240, 130)
        ctx.fill()
        ctx.rectangle(405, 1050, 270, 16)
        ctx.fill()
        lit_window(ctx, 470, 1100, 50, 40, inner="#ffd48a", outer="#b9772a", frame="#0a0b0e", bars=False)
        setc(ctx, "#1c1a16")
        ctx.rectangle(590, 1110, 40, 80)
        ctx.fill()
        glow(ctx, 495, 1120, 90, "#ffbf6a", 0.25)
        # the car that stayed
        ctx.save()
        ctx.translate(760, 1520)
        ctx.scale(1.0, 0.18)
        glow(ctx, 0, 0, 380, "#000000", 0.6)
        ctx.restore()
        car_side(ctx, 760, 1520, 1.25, "#040507", win_col="#0d1119")
        setc(ctx, "#2a3140", 0.35)
        ctx.set_line_width(3)
        ctx.move_to(760 - 230 * 1.25, 1520 - 70 * 1.25)
        ctx.line_to(760 + 235 * 1.25, 1520 - 70 * 1.25)
        ctx.stroke()
        speaker_post(ctx, 1000, 1540, 1.2, "#030304")

    def dynamic(self, ctx, t):
        x, y, w, h = self.SCR
        t_f = self.word_time("flashed", 3, self.line_start(3))
        b = 0.0
        t_tw = self.word_time("twice", 3, t_f + 0.7)
        for tf in (t_f, t_tw):
            if tf <= t < tf + 0.5:
                b = max(b, 1 - ((t - tf) / 0.5) ** 2)
        ctx.set_source(vgrad(ctx, 0, y, 0, y + h, [(0, "#2b303a", 1), (1, "#20242c", 1)]))
        ctx.rectangle(x, y, w, h)
        ctx.fill()
        if b > 0:
            setc(ctx, "#f2f4f6", b)
            ctx.rectangle(x, y, w, h)
            ctx.fill()
            glow(ctx, x + w / 2, y + h / 2, 900, "#dfe6ee", 0.35 * b)
            setc(ctx, "#e9eef4", 0.12 * b)
            ctx.move_to(470, 1110)
            ctx.line_to(520, 1110)
            ctx.line_to(x + w, y + h)
            ctx.line_to(x, y)
            ctx.close_path()
            ctx.fill()


class FoggedWindow(SafeScene):
    """Flashlight on the fogged side window of the empty car. A drive-in speaker hangs
    on the glass. The fog is wiped clear at 'wipe' (line 2), showing an empty seat."""
    has_dynamic = True
    fog = 0.1
    push = 0.08
    WIN = (150, 470, 780, 560)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        fill_bg(ctx, W, H, "#050507")
        x, y, w, h = self.WIN
        # car door and body
        ctx.set_source(vgrad(ctx, 0, 300, 0, 1700, [(0, "#1a1012", 1), (0.5, "#24161a", 1), (1, "#0c0809", 1)]))
        ctx.rectangle(0, 380, W, 1320)
        ctx.fill()
        setc(ctx, "#8d939c", 0.55)
        ctx.rectangle(0, 1150, W, 10)
        ctx.fill()
        setc(ctx, "#020203")
        ctx.rectangle(0, 1310, W, 4)
        ctx.fill()
        setc(ctx, "#a7adb5", 0.6)
        rrect(ctx, 760, 1215, 130, 26, 12)
        ctx.fill()
        # the interior behind the glass
        ctx.save()
        rrect(ctx, x, y, w, h, 40)
        ctx.clip()
        ctx.set_source(vgrad(ctx, 0, y, 0, y + h, [(0, "#121318", 1), (1, "#1c1d22", 1)]))
        ctx.rectangle(x, y, w, h)
        ctx.fill()
        setc(ctx, "#0c0d10")
        ctx.rectangle(x + w - 160, y, 160, h)
        ctx.fill()
        ctx.set_source(vgrad(ctx, 0, y + 150, 0, y + h, [(0, "#5a4a4c", 1), (1, "#2e2527", 1)]))
        rrect(ctx, x + 60, y + 150, 600, 470, 70)
        ctx.fill()
        setc(ctx, "#241c1e")
        for i in range(6):
            ctx.rectangle(x + 105 + i * 95, y + 175, 7, 380)
        ctx.fill()
        setc(ctx, "#7a6a6c", 0.5)
        ctx.rectangle(x + 80, y + 160, 560, 8)
        ctx.fill()
        glow(ctx, x + 380, y + 330, 380, "#e9f0f8", 0.18)
        ctx.restore()
        setc(ctx, "#a7adb5", 0.7)
        ctx.set_line_width(14)
        rrect(ctx, x, y, w, h, 40)
        ctx.stroke()
        self.fogs = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        fc = cairo.Context(self.fogs)
        rrect(fc, x, y, w, h, 40)
        fc.clip()
        setc(fc, "#5d6876", 0.88)
        fc.rectangle(x, y, w, h)
        fc.fill()
        for _ in range(120):
            setc(fc, "#9aa5b2" if rng.random() < 0.6 else "#3d4652", rng.uniform(0.05, 0.15))
            ell(fc, rng.uniform(x, x + w), rng.uniform(y, y + h), rng.uniform(30, 160), rng.uniform(20, 90))
            fc.fill()
        fc.set_operator(cairo.OPERATOR_DEST_OUT)
        fc.set_line_cap(cairo.LINE_CAP_ROUND)
        for _ in range(16):
            dx = rng.uniform(x + 30, x + w - 30)
            dy = rng.uniform(y + h * 0.45, y + h - 60)
            setc(fc, "#000000", 0.55)
            fc.set_line_width(rng.uniform(4, 7))
            fc.move_to(dx, dy)
            fc.curve_to(dx + 3, dy + 30, dx - 3, dy + 60, dx + rng.uniform(-6, 6), y + h)
            fc.stroke()
        fc.set_operator(cairo.OPERATOR_OVER)
        self.fogs.flush()

    def dynamic(self, ctx, t):
        x, y, w, h = self.WIN
        t_w = self.word_time("wipe", 2, self.line_start(2))
        k = ramp(t, t_w, t_w + 1.1)
        ctx.save()
        rrect(ctx, x, y, w, h, 40)
        if k > 0:
            ctx.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
            cx, cy = x + 140 + 300 * k, y + 300
            ell(ctx, (x + 140 + cx) / 2, cy, 70 + 150 * k, 85)
        ctx.clip()
        ctx.set_source_surface(self.fogs, 0, 0)
        ctx.paint()
        ctx.restore()
        ctx.set_fill_rule(cairo.FILL_RULE_WINDING)
        # flashlight
        fx = 560 + 40 * math.sin(t * 0.9) + 14 * math.sin(t * 2.3)
        fy = 760 + 30 * math.sin(t * 0.7 + 1)
        glow(ctx, fx, fy, 520, "#e9f0f8", 0.28)
        glow(ctx, fx, fy, 200, "#ffffff", 0.18)
        # the speaker hooked on the glass
        setc(ctx, "#1b1d21")
        ctx.set_line_width(9)
        ctx.move_to(250, 470)
        ctx.curve_to(220, 380, 120, 330, -20, 300)
        ctx.stroke()
        ctx.set_source(vgrad(ctx, 200, 440, 330, 640, [(0, "#8a9099", 1), (1, "#3c4048", 1)]))
        rrect(ctx, 190, 455, 140, 190, 14)
        ctx.fill()
        setc(ctx, "#15171a")
        rrect(ctx, 208, 478, 104, 110, 8)
        ctx.fill()
        setc(ctx, "#5a6069")
        for gy in range(490, 580, 14):
            for gx in range(220, 302, 14):
                ctx.arc(gx, gy, 3, 0, TAU)
                ctx.fill()
        setc(ctx, "#2a2d33")
        ctx.rectangle(245, 600, 30, 22)
        ctx.fill()
        setc(ctx, "#c9cfd6", 0.5)
        ctx.rectangle(206, 445, 108, 14)
        ctx.fill()


class ScreenTrailer(SafeScene):
    """From the back row: the big screen lights up on its own (line 0), shows a
    'COMING SOON' card (line 1), a bedroom seen through closet slats (lines 2-3) and a
    'TONIGHT' card (line 4). A beam comes from the booth whenever the screen is lit."""
    has_dynamic = True
    fog = 0.35
    push = 0.08
    SCR = (110, 400, 860, 470)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 0, 0, 1000, [(0, "#04050a", 1), (1, "#141a28", 1)]))
        ctx.rectangle(0, 0, W, 1000)
        ctx.fill()
        for _ in range(120):
            setc(ctx, "#dfe8f5", rng.uniform(0.15, 0.7))
            ctx.arc(rng.uniform(0, W), rng.uniform(0, 380), rng.uniform(0.7, 1.9), 0, TAU)
            ctx.fill()
        treeline(ctx, 900, 60, "#06080d", rng, W, step=16)
        ctx.set_source(vgrad(ctx, 0, 955, 0, H, [(0, "#16181e", 1), (1, "#070809", 1)]))
        ctx.rectangle(0, 955, W, H - 955)
        ctx.fill()
        x, y, w, h = self.SCR
        screen_frame(ctx, x, y, w, h)
        setc(ctx, "#08090c")
        ctx.rectangle(440, 1080, 200, 110)
        ctx.fill()
        ctx.rectangle(428, 1072, 224, 14)
        ctx.fill()
        for ry, sc in ((1060, 0.4), (1150, 0.55), (1300, 0.85)):
            n = int(9 / sc)
            for i in range(n + 1):
                speaker_post(ctx, (i + 0.3) * W / n, ry, sc, "#050608")
        speaker_post(ctx, 120, 1640, 1.9, "#020203")
        # the bedroom shot, pre-rendered at screen size
        self.room = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
        rc = cairo.Context(self.room)
        rc.set_source(vgrad(rc, 0, 0, 0, h, [(0, "#5a6578", 1), (1, "#353c48", 1)]))
        rc.rectangle(0, 0, w, h)
        rc.fill()
        setc(rc, "#2a303a")
        rc.rectangle(0, 300, w, h - 300)
        rc.fill()
        # window with blinds
        setc(rc, "#9aa6b8")
        rc.rectangle(330, 40, 190, 150)
        rc.fill()
        setc(rc, "#4a5262")
        for by in range(46, 190, 16):
            rc.rectangle(330, by, 190, 6)
        rc.fill()
        # bed: headboard, rumpled blanket, pillow
        setc(rc, "#171a20")
        rc.rectangle(40, 170, 34, 260)
        rc.fill()
        setc(rc, "#20242c")
        rc.rectangle(60, 290, 480, 120)
        rc.fill()
        setc(rc, "#8a93a6")
        rc.move_to(74, 300)
        for i in range(10):
            rc.line_to(74 + i * 47, 270 + (22 if i % 2 else -4))
        rc.line_to(540, 300)
        rc.line_to(540, 360)
        rc.curve_to(420, 390, 250, 330, 74, 370)
        rc.close_path()
        rc.fill()
        setc(rc, "#c3cad6")
        ell(rc, 140, 262, 62, 24)
        rc.fill()
        # chair with the jacket
        setc(rc, "#14161b")
        rc.rectangle(640, 280, 120, 14)
        rc.rectangle(645, 292, 12, 120)
        rc.rectangle(745, 292, 12, 120)
        rc.rectangle(744, 150, 14, 140)
        rc.fill()
        setc(rc, "#7a4a3a")
        rc.move_to(712, 150)
        rc.curve_to(735, 140, 765, 140, 772, 160)
        rc.line_to(790, 330)
        rc.line_to(700, 335)
        rc.close_path()
        rc.fill()
        setc(rc, "#5a3428")
        rc.rectangle(738, 160, 8, 160)
        rc.fill()
        # closet slats in the foreground
        setc(rc, "#07080a")
        for sy in range(0, h, 70):
            rc.rectangle(0, sy, w, 18)
        rc.fill()
        rc.set_source(rgrad(w / 2, h / 2, h * 0.25, w * 0.62, [(0, "#000000", 0), (1, "#000000", 0.75)]))
        rc.rectangle(0, 0, w, h)
        rc.fill()
        self.room.flush()

    def _card(self, ctx, text, size, col="#eeeeee"):
        x, y, w, h = self.SCR
        setc(ctx, "#060606")
        ctx.rectangle(x, y, w, h)
        ctx.fill()
        ctx.select_font_face("Anton")
        ctx.set_font_size(size)
        e = extents(ctx, text)
        setc(ctx, col)
        ctx.move_to(x + w / 2 - e.width / 2 - e.x_bearing, y + h / 2 + e.height / 2)
        ctx.show_text(text)

    def dynamic(self, ctx, t):
        x, y, w, h = self.SCR
        t_on = self.word_time("flickers", 0, self.line_start(0))
        t_card = self.line_start(1)
        t_room = self.line_start(2)
        t_last = self.line_start(4)
        lit = 0.0
        ctx.save()
        ctx.rectangle(x, y, w, h)
        ctx.clip()
        setc(ctx, "#23272f")
        ctx.rectangle(x, y, w, h)
        ctx.fill()
        if t >= t_on:
            fl = 0.75 + 0.25 * math.sin(t * 31) * math.sin(t * 7.7)
            if t < t_card:
                lit = fl * ramp(t, t_on, t_on + 0.15)
                setc(ctx, "#eceff2", lit)
                ctx.rectangle(x, y, w, h)
                ctx.fill()
            elif t < t_room:
                self._card(ctx, "COMING SOON", 120)
                lit = 0.35
            elif t < t_last:
                z = 1 + 0.06 * (t - t_room) / max(t_last - t_room, 0.1)
                ctx.save()
                ctx.translate(x + w / 2, y + h / 2)
                ctx.scale(z, z)
                ctx.set_source_surface(self.room, -w / 2, -h / 2)
                ctx.paint()
                ctx.restore()
                lit = 0.45
            else:
                self._card(ctx, "TONIGHT", 190, "#f2eeea")
                lit = 0.3
            setc(ctx, "#000000", 0.12 * (1 - fl))
            ctx.rectangle(x, y, w, h)
            ctx.fill()
            rr = np.random.default_rng(int(t * 24))
            setc(ctx, "#ffffff", 0.25)
            for _ in range(3):
                sx = rr.uniform(x, x + w)
                ctx.rectangle(sx, y, 1.5, h)
            ctx.fill()
            for _ in range(25):
                setc(ctx, "#000000" if rr.random() < 0.5 else "#ffffff", 0.3)
                ctx.arc(rr.uniform(x, x + w), rr.uniform(y, y + h), rr.uniform(1, 3), 0, TAU)
                ctx.fill()
        ctx.restore()
        if lit > 0:
            glow(ctx, x + w / 2, y + h / 2, 900, "#d8e0ea", 0.18 * lit)
            setc(ctx, "#dfe6ee", 0.07 * lit)
            ctx.move_to(520, 1095)
            ctx.line_to(560, 1095)
            ctx.line_to(x + w, y + h)
            ctx.line_to(x, y)
            ctx.close_path()
            ctx.fill()
            glow(ctx, 540, 1100, 60, "#f4f6f8", 0.6 * lit)


class Headlights(SafeScene):
    """The empty car, front-on and close, beside the narrator under a dark screen.
    At the word 'snap' its headlights blaze on and flood the frame."""
    has_dynamic = True
    fog = 0.3
    push = 0.05

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 0, 0, 900, [(0, "#04050a", 1), (1, "#10141f", 1)]))
        ctx.rectangle(0, 0, W, 900)
        ctx.fill()
        for _ in range(110):
            setc(ctx, "#dfe8f5", rng.uniform(0.15, 0.6))
            ctx.arc(rng.uniform(0, W), rng.uniform(0, 300), rng.uniform(0.7, 1.8), 0, TAU)
            ctx.fill()
        screen_frame(ctx, 220, 330, 640, 300)
        setc(ctx, "#15181e")
        ctx.rectangle(220, 330, 640, 300)
        ctx.fill()
        treeline(ctx, 820, 50, "#05070b", rng, W, step=16)
        ctx.set_source(vgrad(ctx, 0, 865, 0, H, [(0, "#14161b", 1), (1, "#060607", 1)]))
        ctx.rectangle(0, 865, W, H - 865)
        ctx.fill()
        # the car, front-on
        cx, base = 540, 1480
        setc(ctx, "#000000", 0.7)
        ell(ctx, cx, base + 10, 470, 40)
        ctx.fill()
        setc(ctx, "#0a0b0e")
        ctx.move_to(cx - 330, base - 470)
        ctx.curve_to(cx - 300, base - 560, cx + 300, base - 560, cx + 330, base - 470)
        ctx.line_to(cx + 420, base - 330)
        ctx.line_to(cx - 420, base - 330)
        ctx.close_path()
        ctx.fill()
        setc(ctx, "#121620")
        ctx.move_to(cx - 300, base - 470)
        ctx.curve_to(cx - 270, base - 535, cx + 270, base - 535, cx + 300, base - 470)
        ctx.line_to(cx + 370, base - 345)
        ctx.line_to(cx - 370, base - 345)
        ctx.close_path()
        ctx.fill()
        setc(ctx, "#2a3242", 0.4)
        ctx.move_to(cx - 200, base - 500)
        ctx.line_to(cx - 120, base - 500)
        ctx.line_to(cx - 250, base - 360)
        ctx.line_to(cx - 330, base - 360)
        ctx.close_path()
        ctx.fill()
        setc(ctx, "#08090b")
        rrect(ctx, cx - 460, base - 340, 920, 260, 50)
        ctx.fill()
        setc(ctx, "#1e2128")
        rrect(ctx, cx - 220, base - 250, 440, 110, 20)
        ctx.fill()
        setc(ctx, "#0b0c0f")
        for gx in range(int(cx - 200), int(cx + 210), 30):
            ctx.rectangle(gx, base - 240, 12, 90)
        ctx.fill()
        setc(ctx, "#5d636d", 0.6)
        ctx.rectangle(cx - 470, base - 110, 940, 26)
        ctx.fill()
        setc(ctx, "#040405")
        ctx.rectangle(cx - 430, base - 84, 140, 90)
        ctx.rectangle(cx + 290, base - 84, 140, 90)
        ctx.fill()
        self.lamps = [(cx - 340, base - 230), (cx + 340, base - 230)]
        for lx, ly in self.lamps:
            setc(ctx, "#2c313a")
            ctx.arc(lx, ly, 62, 0, TAU)
            ctx.fill()
            setc(ctx, "#15181d")
            ctx.arc(lx, ly, 48, 0, TAU)
            ctx.fill()

    def dynamic(self, ctx, t):
        t_s = self.word_time("snap", 1, self.line_start(1))
        if t < t_s:
            return
        k = ramp(t, t_s, t_s + 0.05)
        for lx, ly in self.lamps:
            glow(ctx, lx, ly, 900, "#fff6dc", 0.55 * k)
            glow(ctx, lx, ly, 260, "#ffffff", 0.9 * k)
            setc(ctx, "#ffffff", k)
            ctx.arc(lx, ly, 52, 0, TAU)
            ctx.fill()
            ctx.save()
            ctx.translate(lx, ly)
            ctx.scale(1.0, 0.05)
            glow(ctx, 0, 0, 700, "#fffaf0", 0.6 * k)
            ctx.restore()
        burst = 1 - ramp(t, t_s, t_s + 0.9)
        setc(ctx, "#fffdf6", 0.85 * burst * k)
        ctx.rectangle(0, 0, self.W, self.H)
        ctx.fill()


SCENES = {
    "window_across": WindowAcross,
    "glass_hands": GlassHands,
    "binoculars": Binoculars,
    "frozen_lake": FrozenLake,
    "shanty_hole": ShantyHole,
    "ice_camera": IceCamera,
    "shanty_door": ShantyDoor,
    "drive_in": DriveIn,
    "fogged_window": FoggedWindow,
    "screen_trailer": ScreenTrailer,
    "headlights": Headlights,
    "end_card": EndCard,
}
