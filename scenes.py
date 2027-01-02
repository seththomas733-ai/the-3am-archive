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


# ----------------------------------------------------------------- File 010 scenes
def rrect(ctx, x, y, w, h, r):
    r = min(r, w / 2, h / 2)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -TAU / 4, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, TAU / 4)
    ctx.arc(x + r, y + h - r, r, TAU / 4, TAU / 2)
    ctx.arc(x + r, y + r, r, TAU / 2, TAU * 3 / 4)
    ctx.close_path()


def poly(ctx, pts):
    ctx.move_to(*pts[0])
    for q in pts[1:]:
        ctx.line_to(*q)
    ctx.close_path()


class GarageLevel4(Scene):
    """Concrete parking deck, level 4. The narrator's car in the far corner under a
    broken, flickering tube light, a phone glowing through the rear window."""
    has_dynamic = True
    fog = 0.35
    push = 0.16
    focus = (600 / 1080, 0.5)
    VP = (540, 860)
    F = 700.0

    def pr(self, X, Y, Z):
        return (self.VP[0] + self.F * X / Z, self.VP[1] + self.F * Y / Z)

    def quad(self, ctx, a, b, c, d):
        poly(ctx, [self.pr(*a), self.pr(*b), self.pr(*c), self.pr(*d)])

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        fill_bg(ctx, W, H, "#050506")
        ZB, YC, YF, XL, XR = 8.5, -1.6, 1.2, -4.0, 4.0
        # floor
        self.quad(ctx, (XL, YF, 0.9), (XR, YF, 0.9), (XR, YF, ZB), (XL, YF, ZB))
        ctx.set_source(vgrad(ctx, 0, 960, 0, 1920, [(0, "#2a2b2c", 1), (1, "#141415", 1)]))
        ctx.fill()
        # ceiling
        self.quad(ctx, (XL, YC, 0.9), (XR, YC, 0.9), (XR, YC, ZB), (XL, YC, ZB))
        ctx.set_source(vgrad(ctx, 0, 0, 0, 730, [(0, "#131314", 1), (1, "#2c2d2e", 1)]))
        ctx.fill()
        # side walls
        self.quad(ctx, (XL, YC, 0.9), (XL, YC, ZB), (XL, YF, ZB), (XL, YF, 0.9))
        setc(ctx, "#1a1b1c")
        ctx.fill()
        self.quad(ctx, (XR, YC, 0.9), (XR, YC, ZB), (XR, YF, ZB), (XR, YF, 0.9))
        setc(ctx, "#1d1e1f")
        ctx.fill()
        # back wall
        self.quad(ctx, (XL, YC, ZB), (XR, YC, ZB), (XR, YF, ZB), (XL, YF, ZB))
        setc(ctx, "#2b2c2d")
        ctx.fill()
        # open slot in the back wall: the city at night
        self.quad(ctx, (XL + 0.3, -0.55, ZB), (XR - 0.3, -0.55, ZB), (XR - 0.3, 0.15, ZB), (XL + 0.3, 0.15, ZB))
        setc(ctx, "#0a1018")
        ctx.fill()
        x0, y0 = self.pr(XL + 0.3, -0.55, ZB)
        x1, y1 = self.pr(XR - 0.3, 0.15, ZB)
        for _ in range(26):
            bx = rng.uniform(x0, x1)
            bw = rng.uniform(8, 26)
            bh = rng.uniform(10, (y1 - y0) * 0.9)
            setc(ctx, "#070a0f")
            ctx.rectangle(bx, y1 - bh, bw, bh)
            ctx.fill()
            if rng.random() < 0.6:
                setc(ctx, "#d9a85a", 0.55)
                ctx.rectangle(bx + bw * 0.3, y1 - bh * rng.uniform(0.3, 0.9), 2.5, 2.5)
                ctx.fill()
        # painted sign on the back wall
        ctx.select_font_face("Anton")
        ctx.set_font_size(54)
        lx, ly = self.pr(-3.2, 0.85, ZB)
        setc(ctx, "#c9a227", 0.75)
        ctx.move_to(lx, ly)
        ctx.show_text("LEVEL 4")
        # ceiling beams
        for z in (1.3, 1.9, 2.6, 3.4, 4.3, 5.3, 6.4, 7.5):
            self.quad(ctx, (XL, YC, z), (XR, YC, z), (XR, YC + 0.32, z + 0.05), (XL, YC + 0.32, z + 0.05))
            setc(ctx, "#08090a")
            ctx.fill()
            self.quad(ctx, (XL, YC + 0.32, z + 0.05), (XR, YC + 0.32, z + 0.05), (XR, YC + 0.32, z + 0.35), (XL, YC + 0.32, z + 0.35))
            setc(ctx, "#232425")
            ctx.fill()
        # stall lines on the floor
        ctx.set_line_cap(cairo.LINE_CAP_BUTT)
        for x in (-3.3, -1.0, 0.5, 3.4):
            a, b = self.pr(x, YF, 1.2), self.pr(x, YF, ZB)
            setc(ctx, "#cfcabb", 0.16)
            ctx.set_line_width(5)
            ctx.move_to(*a)
            ctx.line_to(*b)
            ctx.stroke()
        # working light, mid deck, left
        lx0, ly0 = self.pr(-2.4, YC + 0.34, 3.0)
        lx1, _ = self.pr(-1.1, YC + 0.34, 3.0)
        glow(ctx, (lx0 + lx1) / 2, ly0 + 20, 520, "#b9d4c4", 0.16)
        setc(ctx, "#e6f2ea", 0.9)
        ctx.rectangle(lx0, ly0, lx1 - lx0, 9)
        ctx.fill()
        fx, fy = self.pr(-1.8, YF, 3.2)
        ctx.save()
        ctx.translate(fx, fy)
        ctx.scale(1.0, 0.25)
        glow(ctx, 0, 0, 420, "#a9c2b4", 0.18)
        ctx.restore()
        # near pillar with the big 4
        self.quad(ctx, (-2.25, YC, 2.6), (-1.65, YC, 2.6), (-1.65, YF, 2.6), (-2.25, YF, 2.6))
        setc(ctx, "#303132")
        ctx.fill()
        self.quad(ctx, (-1.65, YC, 2.6), (-1.65, YC, 3.2), (-1.65, YF, 3.2), (-1.65, YF, 2.6))
        setc(ctx, "#141516")
        ctx.fill()
        px0, py0 = self.pr(-2.25, YC, 2.6)
        px1, py1 = self.pr(-1.65, YF, 2.6)
        pw = px1 - px0
        # hazard stripes at the base
        ctx.save()
        ctx.rectangle(px0, py1 - 120, pw, 120)
        ctx.clip()
        setc(ctx, "#b58f1c", 0.75)
        ctx.rectangle(px0, py1 - 120, pw, 120)
        ctx.fill()
        setc(ctx, "#0c0c0c", 0.9)
        for i in range(-4, 8):
            xx = px0 + i * 44
            poly(ctx, [(xx, py1), (xx + 22, py1), (xx + 22 + 120, py1 - 120), (xx + 120, py1 - 120)])
            ctx.fill()
        ctx.restore()
        ctx.select_font_face("Anton")
        ctx.set_font_size(190)
        e = extents(ctx, "4")
        setc(ctx, "#c9a227", 0.85)
        ctx.move_to(px0 + pw / 2 - e.width / 2 - e.x_bearing, 760)
        ctx.show_text("4")
        # the car, seen from behind, in the far corner
        self.car(ctx)

    def car(self, ctx):
        Z = 5.2
        X0, X1 = 0.9, 3.0
        bx0, _ = self.pr(X0, 0, Z)
        bx1, _ = self.pr(X1, 0, Z)
        _, yb = self.pr(0, 1.2, Z)
        _, yt = self.pr(0, -0.28, Z)
        w = bx1 - bx0
        h = yb - yt
        self.car_box = (bx0, yt, w, h)
        cx = (bx0 + bx1) / 2
        # soft shadow
        ctx.save()
        ctx.translate(cx, yb)
        ctx.scale(1.0, 0.12)
        glow(ctx, 0, 0, w * 0.75, "#000000", 0.8)
        ctx.restore()
        setc(ctx, "#050506")
        # body
        ctx.move_to(bx0 + 4, yb - h * 0.08)
        ctx.line_to(bx0, yb - h * 0.45)
        ctx.curve_to(bx0 + w * 0.06, yb - h * 0.55, bx0 + w * 0.14, yt + h * 0.12, bx0 + w * 0.26, yt)
        ctx.line_to(bx1 - w * 0.26, yt)
        ctx.curve_to(bx1 - w * 0.14, yt + h * 0.12, bx1 - w * 0.06, yb - h * 0.55, bx1, yb - h * 0.45)
        ctx.line_to(bx1 - 4, yb - h * 0.08)
        ctx.close_path()
        ctx.fill()
        # wheels
        for wx in (bx0 + w * 0.12, bx1 - w * 0.12 - w * 0.13):
            rrect(ctx, wx, yb - h * 0.12, w * 0.13, h * 0.12, 6)
            ctx.fill()
        # rear window
        rw = (bx0 + w * 0.2, yt + h * 0.08, w * 0.6, h * 0.3)
        self.rear_win = rw
        poly(ctx, [(rw[0] + rw[2] * 0.08, rw[1]), (rw[0] + rw[2] * 0.92, rw[1]),
                   (rw[0] + rw[2], rw[1] + rw[3]), (rw[0], rw[1] + rw[3])])
        setc(ctx, "#10161f")
        ctx.fill()
        # narrator's head in the driver's seat, lit by the phone
        hx, hy = rw[0] + rw[2] * 0.3, rw[1] + rw[3] * 0.62
        glow(ctx, hx + 6, hy + 18, 70, "#8fb6ff", 0.55)
        setc(ctx, "#020203")
        ctx.save()
        ctx.translate(hx, hy)
        ctx.scale(17, 21)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.fill()
        ctx.rectangle(hx - 32, hy + 14, 64, rw[1] + rw[3] - hy - 14)
        ctx.fill()
        # number plate (blank) and tail lights
        setc(ctx, "#2a2a2a")
        ctx.rectangle(cx - w * 0.1, yb - h * 0.33, w * 0.2, h * 0.08)
        ctx.fill()
        for lx in (bx0 + w * 0.03, bx1 - w * 0.03 - w * 0.16):
            setc(ctx, "#ff2a1a", 0.9)
            ctx.rectangle(lx, yb - h * 0.5, w * 0.16, h * 0.07)
            ctx.fill()
            glow(ctx, lx + w * 0.08, yb - h * 0.465, 60, "#ff2a1a", 0.35)

    def dynamic(self, ctx, t):
        # broken tube light over the car: mostly off, stuttering on
        on = 0.0
        ph = t * 1.0
        k = (math.sin(ph * 5.1) + math.sin(ph * 13.7 + 1.1) + math.sin(ph * 2.3 + 0.4))
        if k > 1.35:
            on = 0.85
        elif k > 1.0:
            on = 0.3
        lx0, ly0 = self.pr(1.2, -1.6 + 0.34, 4.9)
        lx1, _ = self.pr(2.7, -1.6 + 0.34, 4.9)
        setc(ctx, "#3a3d3b")
        ctx.rectangle(lx0, ly0, lx1 - lx0, 8)
        ctx.fill()
        if on > 0:
            setc(ctx, "#eaf4ee", on)
            ctx.rectangle(lx0, ly0, (lx1 - lx0) * 0.62, 8)
            ctx.fill()
            glow(ctx, (lx0 + lx1) / 2, ly0 + 40, 340, "#c8dcd0", 0.22 * on)
            bx, by, bw, bh = self.car_box
            ctx.save()
            ctx.translate(bx + bw / 2, by + bh)
            ctx.scale(1.0, 0.2)
            glow(ctx, 0, 0, 260, "#c8dcd0", 0.10 * on)
            ctx.restore()
        # the phone glow breathing inside the car
        rw = self.rear_win
        glow(ctx, rw[0] + rw[2] * 0.3, rw[1] + rw[3] * 0.8, 46, "#a8c6ff", 0.25 + 0.08 * math.sin(t * 2.0))


class PhoneSuggest(Scene):
    """Close on the narrator's phone: a blank note filling up, one word at a time,
    from the middle predictive-text suggestion."""
    has_dynamic = True
    fog = 0.15
    push = 0.07
    focus = (0.5, 0.5)
    PX, PY, PW, PH = 230, 300, 620, 1360

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.typed = []
        for li in self.p.get("type_lines", []):
            if li < len(timing["lines"]):
                for w in timing["lines"][li]["words"]:
                    self.typed.append((w["start"], w["w"], li))
        self.alts = [("I", "the"), ("and", "my"), ("is", "a"), ("you", "it"), ("so", "we")]

    def static(self, ctx):
        W, H = self.W, self.H
        ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#06070a", 1), (1, "#020203", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        # steering wheel rim behind the phone
        setc(ctx, "#0d0f13")
        ctx.set_line_width(70)
        ctx.arc(540, 1650, 760, math.radians(205), math.radians(335))
        ctx.stroke()
        x, y, w, h = self.PX, self.PY, self.PW, self.PH
        glow(ctx, x + w / 2, y + h * 0.4, 900, "#6f93d6", 0.16)
        rrect(ctx, x - 14, y - 14, w + 28, h + 28, 86)
        setc(ctx, "#15171b")
        ctx.fill()
        rrect(ctx, x, y, w, h, 72)
        setc(ctx, "#0b0b0d")
        ctx.fill()
        # status bar
        ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(30)
        setc(ctx, "#f2f2f2")
        ctx.move_to(x + 70, y + 74)
        ctx.show_text("11:52")
        rrect(ctx, x + w / 2 - 80, y + 30, 160, 46, 23)
        setc(ctx, "#000000")
        ctx.fill()
        setc(ctx, "#f2f2f2", 0.9)
        rrect(ctx, x + w - 120, y + 52, 50, 24, 6)
        ctx.set_line_width(2.5)
        ctx.stroke()
        ctx.rectangle(x + w - 116, y + 56, 30, 16)
        ctx.fill()
        # note header
        ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(34)
        setc(ctx, "#e5b93c")
        ctx.move_to(x + 44, y + 150)
        ctx.show_text("< Notes")
        e = extents(ctx, "Done")
        ctx.move_to(x + w - 44 - e.x_advance, y + 150)
        ctx.show_text("Done")
        ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(24)
        setc(ctx, "#8a8a8e")
        txt = "Today at 11:52 PM"
        e = extents(ctx, txt)
        ctx.move_to(x + w / 2 - e.x_advance / 2, y + 205)
        ctx.show_text(txt)
        # suggestion bar + keyboard
        ky = y + 620
        self.ky = ky
        setc(ctx, "#1f1f22")
        rrect(ctx, x, ky, w, h - (ky - y), 72)
        ctx.fill()
        ctx.rectangle(x, ky, w, 60)
        ctx.fill()
        setc(ctx, "#3a3a3e")
        for i in (1, 2):
            ctx.rectangle(x + w * i / 3 - 1, ky + 22, 2, 52)
            ctx.fill()
        rows = [10, 9, 7]
        kw, kh, gap = (w - 40) / 10, 92, 14
        for r, n in enumerate(rows):
            ry = ky + 120 + r * (kh + gap)
            off = (w - n * kw) / 2
            for i in range(n):
                rrect(ctx, x + off + i * kw + 5, ry, kw - 10, kh, 10)
                setc(ctx, "#38383c")
                ctx.fill()
        ry = ky + 120 + 3 * (kh + gap)
        rrect(ctx, x + w * 0.26, ry, w * 0.48, kh, 10)
        setc(ctx, "#38383c")
        ctx.fill()

    def wrap(self, ctx, words, maxw):
        lines, cur = [], ""
        for wd in words:
            if wd == "\n":
                lines.append(cur)
                cur = ""
                continue
            trial = (cur + " " + wd).strip()
            if extents(ctx, trial).x_advance > maxw and cur:
                lines.append(cur)
                cur = wd
            else:
                cur = trial
        lines.append(cur)
        return lines

    def dynamic(self, ctx, t):
        x, y, w, ky = self.PX, self.PY, self.PW, self.ky
        done = [(ts, wd, li) for ts, wd, li in self.typed if ts <= t]
        words, prev = [], None
        for ts, wd, li in done:
            if prev is not None and li != prev:
                words.append("\n")
            words.append(wd)
            prev = li
        ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(42)
        lines = self.wrap(ctx, words, w - 90)
        LH = 56
        top = y + 280
        maxn = int((ky - 30 - top) / LH) + 1
        lines = lines[-maxn:]
        ly = top
        setc(ctx, "#f4f4f4")
        for ln in lines:
            ctx.move_to(x + 46, ly)
            ctx.show_text(ln)
            ly += LH
        # cursor
        last = lines[-1] if lines else ""
        cxp = x + 46 + extents(ctx, last).x_advance + 6
        if int(t * 2.2) % 2 == 0 or (done and t - done[-1][0] < 0.5):
            setc(ctx, "#e5b93c")
            ctx.rectangle(cxp, ly - LH - 34, 4, 44)
            ctx.fill()
        # suggestions
        nxt = next(((ts, wd, li) for ts, wd, li in self.typed if ts > t), None)
        n_done = len(done)
        alt = self.alts[n_done % len(self.alts)]
        mid = nxt[1].strip(".,") if nxt else ""
        last_tap = done[-1][0] if done else -9
        tap = max(0.0, 1 - (t - last_tap) / 0.25)
        cells = [alt[0], mid, alt[1]]
        for i, txt in enumerate(cells):
            cx = x + w * (i + 0.5) / 3
            if i == 1 and tap > 0:
                setc(ctx, "#5a5a60", 0.85 * tap)
                rrect(ctx, x + w / 3 + 8, ky + 14, w / 3 - 16, 70, 14)
                ctx.fill()
            if not txt:
                continue
            ctx.set_font_size(36 if i == 1 else 32)
            txt2 = '"%s"' % txt if i == 1 else txt
            e = extents(ctx, txt2)
            setc(ctx, "#ffffff" if i == 1 else "#c8c8cc")
            ctx.move_to(cx - e.x_advance / 2, ky + 62)
            ctx.show_text(txt2)
        # thumb (silhouette) hovering over the middle suggestion, dipping on each tap
        dip = 18 * tap
        tx, ty = x + w * 0.5 + 18, ky + 70 + dip
        setc(ctx, "#000000", 0.97)
        ctx.save()
        ctx.translate(tx, ty)
        ctx.rotate(math.radians(-24))
        ctx.move_to(-44, 40)
        ctx.curve_to(-44, -14, 44, -14, 44, 40)
        ctx.curve_to(52, 200, 70, 330, 96, 470)
        ctx.line_to(-80, 520)
        ctx.curve_to(-62, 360, -46, 200, -44, 40)
        ctx.close_path()
        ctx.fill()
        ctx.restore()
        ctx.save()
        ctx.translate(tx + 280, ty + 720)
        ctx.rotate(math.radians(-30))
        ctx.scale(250, 360)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.fill()
        # fingertips curling around the left edge
        for i in range(4):
            fy = y + 760 + i * 104
            ctx.save()
            ctx.translate(x + 4, fy)
            ctx.scale(34, 44)
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.restore()
            ctx.fill()


class RideshareMirror(Scene):
    """From the back seat of a ride at night: the driver's silhouette, his eyes in the
    rear-view mirror flicking to the empty seat beside the narrator."""
    has_dynamic = True
    fog = 0.12
    push = 0.10
    focus = (0.5, 0.52)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        lines = timing["lines"]
        self.glance0 = self.word_time("glancing", default=(lines[-1]["start"] if lines else 0.0))
        self.lights = [(i * 1.15 + self.rng.uniform(0, 0.5), self.rng.choice([-1, 1])) for i in range(40)]

    def static(self, ctx):
        W, H = self.W, self.H
        fill_bg(ctx, W, H, "#030304")
        # windshield
        self.ws = [(150, 330), (930, 330), (1060, 860), (20, 860)]
        poly(ctx, self.ws)
        ctx.set_source(vgrad(ctx, 0, 330, 0, 860, [(0, "#0b111b", 1), (0.62, "#1a2130", 1), (1, "#0d0f14", 1)]))
        ctx.fill()

    def dynamic(self, ctx, t):
        W, H = self.W, self.H
        VPx, VPy = 540, 640
        # road outside the windshield
        ctx.save()
        poly(ctx, self.ws)
        ctx.clip()
        setc(ctx, "#07080a")
        poly(ctx, [(VPx - 8, VPy), (VPx + 8, VPy), (1200, 900), (-120, 900)])
        ctx.fill()
        for i in range(8):
            z = ((i * 0.6 - t * 1.6) % 4.8) + 0.25
            yy = VPy + 300 / z
            ln = 60 / z
            setc(ctx, "#d6c79a", min(0.7, 0.9 / z))
            ctx.set_line_width(max(2, 14 / z))
            ctx.move_to(VPx, yy)
            ctx.line_to(VPx, yy + ln)
            ctx.stroke()
        for t0, side in self.lights:
            z = 5.0 - (t - t0) * 2.2
            if 0.35 < z < 5.0:
                lx = VPx + side * 520 / z
                ly = VPy - 260 / z
                glow(ctx, lx, ly, 60 + 260 / z, "#ffa64d", min(0.6, 0.5 / z + 0.1))
        ctx.restore()
        # dashboard
        setc(ctx, "#050506")
        poly(ctx, [(0, 800), (1080, 800), (1080, 1920), (0, 1920)])
        ctx.fill()
        glow(ctx, 330, 860, 90, "#6fb2ff", 0.18)
        glow(ctx, 760, 1000, 700, "#4a5a78", 0.10)
        # front seats: passenger headrest (right), driver (left)
        setc(ctx, "#101216")
        rrect(ctx, 660, 650, 230, 230, 60)
        ctx.fill()
        rrect(ctx, 600, 860, 360, 900, 80)
        ctx.fill()
        # driver: head, neck, shoulders
        setc(ctx, "#010101")
        ctx.save()
        ctx.translate(340, 690)
        ctx.scale(112, 138)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.fill()
        ctx.rectangle(285, 780, 110, 120)
        ctx.fill()
        ctx.move_to(80, 1700)
        ctx.curve_to(70, 1000, 160, 900, 340, 880)
        ctx.curve_to(520, 900, 610, 1000, 600, 1700)
        ctx.close_path()
        ctx.fill()
        # passing light sweeps through the cabin
        for t0, side in self.lights:
            z = 5.0 - (t - t0) * 2.2
            if 0.0 < z < 0.6:
                k = 1 - z / 0.6
                sx = 540 + side * (100 + 900 * k)
                ctx.save()
                ctx.rectangle(0, 860, W, 1060)
                ctx.clip()
                glow(ctx, sx, 1350, 520, "#ff9a3c", 0.10 * math.sin(math.pi * k))
                ctx.restore()
        # rear-view mirror with the driver's eyes
        mx, my, mw, mh = 395, 360, 290, 118
        setc(ctx, "#050506")
        ctx.rectangle(mx + mw / 2 - 8, 300, 16, 70)
        ctx.fill()
        rrect(ctx, mx - 10, my - 10, mw + 20, mh + 20, 30)
        ctx.fill()
        rrect(ctx, mx, my, mw, mh, 24)
        setc(ctx, "#2a2520")
        ctx.fill()
        ctx.save()
        rrect(ctx, mx, my, mw, mh, 24)
        ctx.clip()
        ctx.set_source(rgrad(mx + mw / 2, my + mh / 2, 10, mw * 0.7, [(0, "#4a3a2c", 1), (1, "#120e0b", 1)]))
        ctx.paint()
        # look direction: 0 = at the road, 1 = at the empty seat (screen right)
        look = 0.0
        if t >= self.glance0:
            ph = (t - self.glance0) % 2.6
            look = ramp(ph, 0.0, 0.25) * (1 - ramp(ph, 1.6, 1.9))
        blink = 1.0
        if 0.9 < (t % 4.3) < 1.0:
            blink = 0.15
        for ex in (mx + mw * 0.34, mx + mw * 0.66):
            ey = my + mh * 0.52
            setc(ctx, "#d8cbb6", 0.9)
            ctx.save()
            ctx.translate(ex, ey)
            ctx.scale(30, 13 * blink)
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.restore()
            ctx.fill()
            setc(ctx, "#0a0806")
            ctx.arc(ex - 4 + 18 * look, ey + 1, 9 * min(1, blink * 1.2), 0, TAU)
            ctx.fill()
            # brow, pulled down when he looks
            setc(ctx, "#0e0b08")
            ctx.set_line_width(7)
            ctx.move_to(ex - 32, ey - 24 + 6 * look)
            ctx.line_to(ex + 30, ey - 26 + (2 if ex < mx + mw / 2 else 9) * look)
            ctx.stroke()
        ctx.restore()
        # the empty seat beside the narrator (bottom right), with its belt hanging
        setc(ctx, "#15171c")
        rrect(ctx, 640, 1560, 520, 420, 60)
        ctx.fill()
        setc(ctx, "#1d1f26")
        rrect(ctx, 700, 1500, 460, 120, 40)
        ctx.fill()
        setc(ctx, "#2a2c33")
        ctx.set_line_width(26)
        ctx.move_to(1040, 1180)
        ctx.curve_to(1000, 1380, 960, 1480, 900, 1620)
        ctx.stroke()
        # the seat cushion is pressed down, as if someone is sitting there
        sink = ramp(t, self.glance0 + 1.2, self.glance0 + 3.0)
        if sink > 0:
            ctx.save()
            ctx.translate(880, 1570)
            ctx.scale(1.0, 0.28)
            glow(ctx, 0, 0, 170, "#000000", 0.9 * sink)
            ctx.restore()


class PorchTwoShadows(Scene):
    """The sister's front door at night, porch light on. The narrator's shadow falls on
    the door from the streetlight behind her. Her text appears; then a second shadow."""
    has_dynamic = True
    fog = 0.3
    push = 0.12
    focus = (540 / 1080, 860 / 1920)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        lines = timing["lines"]
        self.t_type = self.word_time("I'm", line=1 if len(lines) > 1 else None, default=self.line_start(1))
        self.t_second = self.line_start(2)
        self.t_change = self.word_time("We're", line=2 if len(lines) > 2 else None, default=self.line_start(2) + 1.0)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        # siding
        ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#0d1016", 1), (0.6, "#1a1f27", 1), (1, "#0a0c10", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        setc(ctx, "#05070a", 0.6)
        ctx.set_line_width(3)
        for yy in range(240, 1420, 46):
            ctx.move_to(0, yy)
            ctx.line_to(W, yy)
            ctx.stroke()
        # porch floor and steps
        ctx.set_source(vgrad(ctx, 0, 1400, 0, 1920, [(0, "#1d1a16", 1), (1, "#0a0908", 1)]))
        ctx.rectangle(0, 1400, W, 520)
        ctx.fill()
        setc(ctx, "#070605", 0.8)
        for yy in (1520, 1660, 1800):
            ctx.rectangle(0, yy, W, 8)
            ctx.fill()
        # door frame and door
        dx, dy, dw, dh = 330, 500, 420, 900
        self.door = (dx, dy, dw, dh)
        setc(ctx, "#e4ddd0")
        ctx.rectangle(dx - 34, dy - 34, dw + 68, dh + 34)
        ctx.fill()
        ctx.set_source(vgrad(ctx, 0, dy, 0, dy + dh, [(0, "#4a2a22", 1), (1, "#2c1813", 1)]))
        ctx.rectangle(dx, dy, dw, dh)
        ctx.fill()
        setc(ctx, "#1d0f0b", 0.7)
        ctx.set_line_width(6)
        for (px, py, pw, ph) in ((dx + 40, dy + 260, 150, 260), (dx + dw - 190, dy + 260, 150, 260),
                                 (dx + 40, dy + 580, 150, 260), (dx + dw - 190, dy + 580, 150, 260)):
            ctx.rectangle(px, py, pw, ph)
            ctx.stroke()
        # small lit window in the door: she's up
        lit_window(ctx, dx + 90, dy + 60, dw - 180, 150, inner="#f6cf7d", outer="#b4722a", bars=False)
        setc(ctx, "#2c1813")
        ctx.rectangle(dx + dw / 2 - 4, dy + 60, 8, 150)
        ctx.fill()
        # knob
        setc(ctx, "#c9a45a")
        ctx.arc(dx + dw - 60, dy + 520, 16, 0, TAU)
        ctx.fill()
        # porch light (left of the door)
        lx, ly = 200, 640
        glow(ctx, lx, ly, 420, "#ffcf7a", 0.28)
        setc(ctx, "#0b0a08")
        ctx.rectangle(lx - 30, ly - 70, 60, 16)
        ctx.fill()
        rrect(ctx, lx - 26, ly - 54, 52, 92, 8)
        setc(ctx, "#ffe3a6")
        ctx.fill()
        setc(ctx, "#0b0a08")
        ctx.set_line_width(4)
        rrect(ctx, lx - 26, ly - 54, 52, 92, 8)
        ctx.stroke()
        ctx.move_to(lx, ly - 54)
        ctx.line_to(lx, ly + 38)
        ctx.stroke()
        # moths
        for _ in range(5):
            setc(ctx, "#2a2418", 0.8)
            ctx.arc(lx + rng.uniform(-90, 90), ly + rng.uniform(-110, 80), 3, 0, TAU)
            ctx.fill()
        # potted plant silhouette right
        setc(ctx, "#050605")
        ctx.rectangle(860, 1300, 120, 110)
        ctx.fill()
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for i in range(9):
            a = math.radians(-150 + i * 15)
            ctx.set_line_width(12)
            ctx.move_to(920, 1300)
            ctx.line_to(920 + math.cos(a) * 170, 1300 + math.sin(a) * 200)
            ctx.stroke()

    def shadow(self, ctx, cx, top, h, a, lean=0.0, tall=1.0):
        ctx.save()
        dx, dy, dw, dh = self.door
        ctx.rectangle(dx - 34, dy - 34, dw + 68, 1420 - dy + 34)
        ctx.rectangle(0, 1400, self.W, 520)
        ctx.clip()
        ctx.translate(cx, top + h * 1.6)
        ctx.transform(cairo.Matrix(1, 0, lean, 1, 0, 0))
        ctx.scale(1.0, tall)
        ctx.translate(-cx, -(top + h * 1.6))
        figure(ctx, cx, top, h, col="#000000", a=a)
        ctx.rectangle(cx - 0.12 * h, top + h * 1.38, 0.24 * h, 900)
        ctx.fill()
        ctx.restore()

    def dynamic(self, ctx, t):
        # narrator's shadow on the door
        self.shadow(ctx, 520, 700, 420, 0.55)
        # the second one: taller, right behind her, leaning in
        k = ramp(t, self.t_second, self.t_second + 0.5)
        if k > 0:
            self.shadow(ctx, 600, 470, 520, 0.62 * k, lean=-0.06, tall=1.0)
        # her phone: the message she is typing
        if t < self.t_type - 0.2:
            return
        a = ramp(t, self.t_type - 0.2, self.t_type + 0.1)
        bx, by, bw, bh = 170, 250, 740, 220
        rrect(ctx, bx, by, bw, bh, 36)
        setc(ctx, "#0b0b0d", 0.92 * a)
        ctx.fill()
        ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(28)
        setc(ctx, "#9a9aa0", a)
        ctx.move_to(bx + 36, by + 52)
        ctx.show_text("To: Sis")
        changed = t >= self.t_change
        glitch = 0 <= t - self.t_change < 0.22
        txt = "We're here." if changed else "I'm here."
        ctx.set_font_size(52)
        ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        e = extents(ctx, txt)
        pw = e.x_advance + 70
        px = bx + bw - 36 - pw
        py = by + 80
        rrect(ctx, px, py, pw, 100, 46)
        setc(ctx, "#2f6fe0" if not changed else "#3a76e6", a)
        ctx.fill()
        if glitch:
            setc(ctx, "#ff3b30", 0.7)
            ctx.move_to(px + 35 + 6, py + 68)
            ctx.show_text(txt)
        setc(ctx, "#ffffff", a)
        ctx.move_to(px + 35, py + 68)
        ctx.show_text(txt)
        if changed:
            ctx.set_font_size(24)
            ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
            setc(ctx, "#9a9aa0", ramp(t, self.t_change + 0.6, self.t_change + 1.0))
            ctx.move_to(px + pw - 110, py + 136)
            ctx.show_text("Delivered")



# ----------------------------------------------------------------- File 011 scenes
def campfire(ctx, x, y, s, t, a=1.0, seed=0.0, glow_r=None):
    """Campfire with its base centred at (x, y); s = flame height in px."""
    if a <= 0.002:
        return
    fl = 0.86 + 0.14 * math.sin(t * 9.1 + seed) * math.sin(t * 5.3 + seed * 2.1)
    glow(ctx, x, y - s * 0.3, (glow_r or s * 6.5) * fl, "#ff7a1f", 0.30 * a)
    glow(ctx, x, y - s * 0.35, s * 2.0 * fl, "#ffb24a", 0.55 * a)
    if s > 14:
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        setc(ctx, "#1c0e06", a)
        ctx.set_line_width(max(2.0, s * 0.17))
        ctx.move_to(x - s * 0.75, y + s * 0.06)
        ctx.line_to(x + s * 0.6, y - s * 0.12)
        ctx.stroke()
        ctx.move_to(x + s * 0.75, y + s * 0.06)
        ctx.line_to(x - s * 0.6, y - s * 0.12)
        ctx.stroke()
    tongues = [(-0.3, 0.72, "#ff5f14"), (0.28, 0.66, "#ff7420"), (0.0, 1.0, "#ff9a2e"), (0.02, 0.6, "#ffd36a")]
    for i, (dx, hh, col) in enumerate(tongues):
        h = s * hh * (0.84 + 0.2 * math.sin(t * (10.7 + i * 3.1) + seed + i * 1.3))
        w = s * (0.3 if i < 3 else 0.17)
        sway = s * 0.13 * math.sin(t * (6.1 + i * 0.9) + seed * 1.7 + i)
        bx = x + dx * s
        ctx.move_to(bx - w, y)
        ctx.curve_to(bx - w * 1.05, y - h * 0.45, bx + sway - w * 0.25, y - h * 0.72, bx + sway, y - h)
        ctx.curve_to(bx + sway + w * 0.25, y - h * 0.72, bx + w * 1.05, y - h * 0.45, bx + w, y)
        ctx.close_path()
        setc(ctx, col, a)
        ctx.fill()


def conifer(ctx, x, base, h, col, a=1.0):
    setc(ctx, col, a)
    w = h * 0.3
    for i in range(4):
        ty = base - h * 0.22 * i
        tw = w * (1 - i * 0.2)
        ctx.move_to(x - tw, ty)
        ctx.line_to(x, ty - h * 0.42)
        ctx.line_to(x + tw, ty)
        ctx.close_path()
        ctx.fill()
    ctx.rectangle(x - h * 0.025, base - 2, h * 0.05, h * 0.07)
    ctx.fill()


def profile_path(ctx, fn, x0, x1, ybot, step=12):
    ctx.move_to(x0, ybot)
    x = x0
    while x <= x1:
        ctx.line_to(x, fn(x))
        x += step
    ctx.line_to(x1, fn(x1))
    ctx.line_to(x1, ybot)
    ctx.close_path()


class TowerRidge(Scene):
    """Night panorama: the narrator's fire lookout on the right-hand summit, the valley,
    the creek and the far ridge. A campfire on the far ridge; each night it is lower
    and closer. Radio rings leave the cab when it is called in; dawn finds nothing."""
    has_dynamic = True
    fog = 0.3
    vignette = 0.7
    FIRES = [(262, 748, 7), (372, 1000, 12), (452, 1452, 23)]
    TOWER = (812, 1066, 600)          # cx, base y, leg height

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.t_n1 = self.word_time("campfire", line=0, default=1.0)
        self.t_radio = self.word_time("radio", line=3, default=self.line_start(3))
        self.t_dawn = self.line_start(4)
        self.t_dawn_end = self.line_start(5)
        self.t_n2 = self.word_time("second", line=5, default=self.line_start(5))
        self.t_n3 = self.word_time("third", line=5, default=self.line_start(5) + 2.0)

    def camera(self, t):
        k = smooth(t / max(self.dur, 0.01))
        return 1.0 + 0.1 * k, 0.5 - 0.03 * k, 0.5 + 0.035 * k

    @staticmethod
    def far_ridge(x):
        return 742 + 0.00055 * (x - 230) ** 2 + 10 * math.sin(x * 0.03) + 6 * math.sin(x * 0.071 + 1)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 0, 0, 1300, [(0, "#020409", 1), (0.5, "#08101e", 1), (1, "#111c30", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        for _ in range(190):
            x, y = rng.uniform(0, W), rng.uniform(0, 760)
            setc(ctx, "#dfe8f5", rng.uniform(0.12, 0.7))
            ctx.arc(x, y, rng.uniform(0.7, 2.0), 0, TAU)
            ctx.fill()
        moon(ctx, 165, 455, 30)
        # back range, hazy
        profile_path(ctx, lambda x: 676 - 38 * math.sin(x * 0.006 + 0.4) - 16 * math.sin(x * 0.019 + 2), 0, W, H)
        setc(ctx, "#0e1828")
        ctx.fill()
        # far ridge: crest at upper left, face falling to the creek
        profile_path(ctx, self.far_ridge, 0, W, H, 8)
        ctx.set_source(vgrad(ctx, 0, 720, 0, 1380, [(0, "#0b121e", 1), (1, "#060a10", 1)]))
        ctx.fill()
        for _ in range(420):
            x = rng.uniform(0, W)
            y0 = self.far_ridge(x)
            y = rng.uniform(y0 + 6, 1360)
            hh = 14 + (y - 740) * 0.035
            conifer(ctx, x, y, hh * rng.uniform(0.8, 1.3), "#04070b", rng.uniform(0.6, 1.0))
        for x in range(0, W, 9):
            conifer(ctx, x + rng.uniform(-4, 4), self.far_ridge(x) + 4, rng.uniform(12, 22), "#05080d")
        # creek
        creek = lambda x: 1352 - 26 * math.sin(x * 0.006 + 0.6) - 10 * math.sin(x * 0.017)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(0, creek(0))
        for x in range(0, W + 10, 10):
            ctx.line_to(x, creek(x))
        setc(ctx, "#2a3c58", 0.9)
        ctx.set_line_width(16)
        ctx.stroke_preserve()
        setc(ctx, "#6f88aa", 0.5)
        ctx.set_line_width(4)
        ctx.stroke()
        for _ in range(26):
            x = rng.uniform(40, W - 40)
            setc(ctx, "#c9d8ec", rng.uniform(0.25, 0.6))
            ctx.rectangle(x, creek(x) - 2, rng.uniform(6, 18), 2.5)
            ctx.fill()
        # near slope: our mountain, rising to the summit on the right
        cx, base, hgt = self.TOWER
        pts = [(0, 1392), (180, 1405), (330, 1398), (520, 1372), (600, 1300), (660, 1205),
               (720, 1120), (775, base + 2), (850, base - 2), (930, base + 10), (1000, 1090), (W, 1120), (W, H), (0, H)]
        ctx.move_to(*pts[0])
        for q in pts[1:]:
            ctx.line_to(*q)
        ctx.close_path()
        ctx.set_source(vgrad(ctx, 0, 1050, 0, H, [(0, "#070a10", 1), (1, "#020305", 1)]))
        ctx.fill()
        for _ in range(60):
            x = rng.uniform(560, W)
            ytop = 1100 + max(0, 640 - x) * 1.2
            y = rng.uniform(max(ytop, 1150), 1700)
            if abs(x - cx) < 140 and y < 1200:
                continue
            conifer(ctx, x, y, rng.uniform(50, 95), "#020305")
        for x, y, hh in ((548, 1372, 70), (585, 1350, 88), (520, 1398, 60)):
            conifer(ctx, x, y, hh, "#020305")
        for x in list(range(-20, 300, 46)) + list(range(600, W + 40, 52)):
            conifer(ctx, x, rng.uniform(1640, 1760), rng.uniform(150, 230), "#010203")
        self.draw_tower(ctx)

    def draw_tower(self, ctx):
        cx, base, hgt = self.TOWER
        top = base - hgt
        bw, tw = 112, 62
        col = "#030407"
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        setc(ctx, col)
        n = 7
        lx = lambda y, s: cx + s * (tw + (bw - tw) * (y - top) / hgt)
        ctx.set_line_width(8)
        for s in (-1, 1):
            ctx.move_to(cx + s * bw, base)
            ctx.line_to(cx + s * tw, top)
            ctx.stroke()
        ctx.set_line_width(4)
        for i in range(n + 1):
            y = top + hgt * i / n
            ctx.move_to(lx(y, -1), y)
            ctx.line_to(lx(y, 1), y)
            ctx.stroke()
        ctx.set_line_width(2.6)
        for i in range(n):
            y0, y1 = top + hgt * i / n, top + hgt * (i + 1) / n
            ctx.move_to(lx(y0, -1), y0)
            ctx.line_to(lx(y1, 1), y1)
            ctx.move_to(lx(y0, 1), y0)
            ctx.line_to(lx(y1, -1), y1)
            ctx.stroke()
        # switchback stairs, faintly lit by the cab
        for i in range(n):
            y0, y1 = top + hgt * i / n + 6, top + hgt * (i + 1) / n - 4
            s = 1 if i % 2 else -1
            setc(ctx, "#2a2116", 0.55 * (1 - i / n))
            ctx.set_line_width(3)
            ctx.move_to(lx(y0, s) - s * 14, y0)
            ctx.line_to(lx(y1, -s) + s * 14, y1)
            ctx.stroke()
        # catwalk and railing
        setc(ctx, col)
        ctx.rectangle(cx - 112, top - 8, 224, 12)
        ctx.fill()
        ctx.set_line_width(3)
        ctx.move_to(cx - 112, top - 46)
        ctx.line_to(cx + 112, top - 46)
        ctx.stroke()
        for x in range(int(cx - 112), int(cx + 113), 28):
            ctx.move_to(x, top - 46)
            ctx.line_to(x, top - 4)
            ctx.stroke()
        # the glass cab, lantern lit
        cw, ch = 164, 112
        x0, y0 = cx - cw / 2, top - 8 - ch
        glow(ctx, cx, y0 + ch * 0.5, 360, "#ffb45a", 0.16)
        ctx.set_source(rgrad(cx, y0 + ch * 0.55, 6, cw * 0.75, [(0, "#ffe2a4", 1), (0.6, "#f0a64c", 1), (1, "#a8601f", 1)]))
        ctx.rectangle(x0, y0, cw, ch)
        ctx.fill()
        setc(ctx, col)
        ctx.set_line_width(5)
        for i in range(5):
            xx = x0 + cw * i / 4
            ctx.move_to(xx, y0)
            ctx.line_to(xx, y0 + ch)
            ctx.stroke()
        ctx.rectangle(x0, y0 + ch * 0.72, cw, ch * 0.28)
        ctx.fill()
        # narrator at the window
        figure(ctx, cx + 30, y0 + ch * 0.2, 54, col, thin=0.9)
        # railing again in front of the glass
        ctx.set_line_width(3)
        ctx.move_to(cx - 112, top - 46)
        ctx.line_to(cx + 112, top - 46)
        ctx.stroke()
        # roof and antenna
        ctx.move_to(x0 - 26, y0 + 4)
        ctx.line_to(cx, y0 - 52)
        ctx.line_to(x0 + cw + 26, y0 + 4)
        ctx.close_path()
        ctx.fill()
        ctx.set_line_width(3)
        ctx.move_to(cx, y0 - 50)
        ctx.line_to(cx, y0 - 118)
        ctx.stroke()
        self.antenna = (cx, y0 - 118)

    def dynamic(self, ctx, t):
        # dawn: the sky greys a little, the fire is gone
        k = ramp(t, self.t_dawn, self.t_dawn + 1.2) * (1 - ramp(t, self.t_dawn_end - 1.0, self.t_dawn_end + 0.2))
        if k > 0.002:
            ctx.set_source(vgrad(ctx, 0, 0, 0, 1500, [(0, "#3a4660", 0.08 * k), (0.45, "#5a6680", 0.3 * k),
                                                      (0.7, "#5a6680", 0.16 * k), (1, "#5a6680", 0)]))
            ctx.rectangle(0, 0, self.W, self.H)
            ctx.fill()
        a1 = ramp(t, self.t_n1, self.t_n1 + 0.6) * (1 - ramp(t, self.t_dawn, self.t_dawn + 0.6))
        a2 = ramp(t, self.t_n2, self.t_n2 + 0.4) * (1 - ramp(t, self.t_n3, self.t_n3 + 0.4))
        a3 = ramp(t, self.t_n3, self.t_n3 + 0.4)
        for (x, y, s), a, sd in zip(self.FIRES, (a1, a2, a3), (0.3, 1.9, 3.7)):
            campfire(ctx, x, y, s, t, a, sd)
        # radio rings from the antenna while it is being called in
        if self.t_radio <= t < self.t_dawn:
            ax, ay = self.antenna
            lt = t - self.t_radio
            for j in range(4):
                p = (lt - j * 0.55) % 2.2
                if lt - j * 0.55 < 0:
                    continue
                r = 16 + p * 110
                setc(ctx, "#cfe3ff", 0.45 * (1 - p / 2.2))
                ctx.set_line_width(3)
                ctx.arc(ax, ay, r, math.radians(200), math.radians(340))
                ctx.stroke()


class FireBinoculars(Scene):
    """Binocular view across the creek: the campfire on the near bank and the long,
    seated shape beside it, knees up past its shoulders, facing the tower."""
    has_dynamic = True
    fog = 0.12
    vignette = 0.5
    push = 0.1
    focus = (0.52, 0.47)
    FIRE = (420, 960)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        m = np.zeros((H, W), np.uint8)
        cy = int(H * 0.47)
        for cx in (int(W * 0.31), int(W * 0.69)):
            cv2.circle(m, (cx, cy), 400, 255, -1, cv2.LINE_AA)
        m = cv2.GaussianBlur(m, (0, 0), 14)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.minimum(np.hypot(xx - W * 0.31, yy - cy), np.hypot(xx - W * 0.69, yy - cy)) / 400.0
        ring = np.clip(1.25 - d * d * 0.55, 0, 1)
        self.post_mask = (m.astype(np.float32) * ring).astype(np.uint8)
        self.t_face = self.word_time("facing", default=self.dur * 0.7)

    def camera(self, t):
        z, fx, fy = super().camera(t)
        z += 0.04
        fx += 0.006 * math.sin(t * 1.3) + 0.003 * math.sin(t * 3.7)
        fy += 0.005 * math.sin(t * 1.1 + 1) + 0.002 * math.sin(t * 4.3)
        return z, fx, fy

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        fx, fy = self.FIRE
        ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#04050a", 1), (0.5, "#07080c", 1), (1, "#0c0806", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        # creek behind them
        setc(ctx, "#1a2536", 0.9)
        ctx.rectangle(0, 792, W, 30)
        ctx.fill()
        for _ in range(30):
            x = rng.uniform(0, W)
            setc(ctx, "#8fa6c4", rng.uniform(0.15, 0.4))
            ctx.rectangle(x, 800 + rng.uniform(0, 14), rng.uniform(8, 26), 2)
            ctx.fill()
        # far bank and trunks, warm on the side facing the fire
        setc(ctx, "#050608")
        ctx.rectangle(0, 500, W, 296)
        ctx.fill()
        for _ in range(14):
            x = rng.uniform(80, W - 60)
            w = rng.uniform(22, 60)
            ctx.set_source(vgrad(ctx, x, 0, x + w, 0, [(0, "#24140a" if x > fx else "#060506", 1),
                                                         (1, "#060506" if x > fx else "#24140a", 1)]))
            ctx.rectangle(x, 470, w, 330)
            ctx.fill()
            ctx.set_source(vgrad(ctx, 0, 470, 0, 560, [(0, "#000000", 1), (1, "#000000", 0)]))
            ctx.rectangle(x, 470, w, 90)
            ctx.fill()
        # the near bank
        ctx.set_source(vgrad(ctx, 0, 820, 0, 1400, [(0, "#120c08", 1), (1, "#070504", 1)]))
        ctx.rectangle(0, 820, W, 1100)
        ctx.fill()
        ctx.set_source(rgrad(fx, fy, 10, 520, [(0, "#7a3a12", 0.75), (0.4, "#3a1c0b", 0.4), (1, "#000000", 0)]))
        ctx.rectangle(0, 810, W, 750)
        ctx.fill()
        for _ in range(40):
            x, y = rng.uniform(0, W), rng.uniform(850, 1360)
            setc(ctx, "#050302", 0.7)
            ctx.save()
            ctx.translate(x, y)
            ctx.scale(rng.uniform(8, 22), rng.uniform(3, 7))
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.restore()
            ctx.fill()
        # its shadow, thrown away from the fire
        setc(ctx, "#000000", 0.6)
        ctx.save()
        ctx.translate(830, 994)
        ctx.scale(240, 30)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.fill()
        self.sitter(ctx, "#ff8a36", 0.42, -3)
        self.sitter(ctx, "#030203", 1.0, 0)

    def sitter(self, ctx, col, a, dx):
        """Crouched on the ground facing us: shins up in front of the body, knees
        level with its shoulders, arms long enough to rest its hands flat on the dirt."""
        cx, ground = 650 + dx, 984
        h = 250
        top = ground - 1.28 * h
        info = figure(ctx, cx, top, h, col, a=a, thin=0.78, neck=0.06, tilt=6, shoulders=1.05)
        sy = info["shoulder_y"]
        setc(ctx, col, a)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        sw = 0.17 * h * 0.78 * 1.05
        for s in (-1, 1):
            # shins, seen from the front, knees jutting up past the shoulders
            kx, ky = cx + s * 30, sy - 10
            ctx.set_line_width(30)
            ctx.move_to(kx, ky)
            ctx.line_to(cx + s * 36, ground - 8)
            ctx.stroke()
            ctx.arc(kx, ky, 19, 0, TAU)
            ctx.fill()
            # feet
            ctx.save()
            ctx.translate(cx + s * 40, ground - 4)
            ctx.scale(30, 11)
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.restore()
            ctx.fill()
            # long arms hanging outside the knees, hands flat on the ground
            sh = (cx + s * (sw - 6), sy + 10)
            elb = (cx + s * (sw + 30), sy + 120)
            wr = (cx + s * (sw + 44), ground - 22)
            ctx.set_line_width(14)
            ctx.move_to(*sh)
            ctx.line_to(*elb)
            ctx.set_line_width(11)
            ctx.line_to(*wr)
            ctx.stroke()
            ctx.set_line_width(5)
            for j in range(5):
                ang = math.radians(90 + s * (-40 + j * 22))
                ctx.move_to(wr[0], wr[1] + 6)
                ctx.line_to(wr[0] + math.cos(ang) * 46 * s * 0.0 + s * (j - 1) * 12, wr[1] + 26 + abs(j - 2) * -3)
                ctx.stroke()
        self.head = info["head"]

    def dynamic(self, ctx, t):
        fx, fy = self.FIRE
        campfire(ctx, fx, fy, 74, t, 1.0, 1.2, glow_r=420)
        k = ramp(t, self.t_face, self.t_face + 0.5)
        if k > 0:
            hx, hy, hrx, hry = self.head
            for ex in (-8, 8):
                glow(ctx, hx + ex, hy + 2, 7, "#ffd9a8", 0.85 * k)


class TowerStairsDown(Scene):
    """Straight down the middle of the tower from the catwalk: the switchback stairs
    narrowing to the ground, the fire at the bottom, the thing beside it with the
    crew's radio held to its head. The lantern goes off; then the fire does."""
    has_dynamic = True
    fog = 0.15
    vignette = 0.6
    C = (540, 820)
    LEVELS = 6

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.t_radio = self.word_time("radio", line=1, default=self.line_start(1))
        self.t_listen = self.line_start(2)
        self.t_lamp = self.word_time("lantern", line=3, default=self.line_start(3) + 2.0)
        self.t_out = self.word_time("out", line=4, default=self.line_start(4) + 1.5)

    def sq(self, k):
        w = 1.0 + 0.11 * k
        return 600.0 * w / (1.0 + 0.62 * k)

    def camera(self, t):
        z1 = 1.0 + 0.75 * ramp(t, self.line_start(0), self.t_radio + 1.4)
        z2 = 0.25 * ramp(t, self.t_listen, self.t_lamp)
        z = z1 - z2 + 0.08 * ramp(t, self.t_lamp, self.dur)
        lim = (1 - 1 / z) / 2
        fy = 0.5 - min(lim, 0.5 - 820 / 1920.0)
        return z, 0.5, fy

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        cx, cy = self.C
        g = self.sq(self.LEVELS)
        # the ground far below, the summit clearing
        fill_bg(ctx, W, H, "#040302")
        ctx.set_source(rgrad(cx, cy, 0, 520, [(0, "#2a1a10", 1), (0.5, "#120b07", 1), (1, "#040302", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        for _ in range(70):
            a = rng.uniform(0, TAU)
            r = rng.uniform(40, 520)
            setc(ctx, "#0a0604", 0.8)
            ctx.arc(cx + math.cos(a) * r, cy + math.sin(a) * r, rng.uniform(3, 9), 0, TAU)
            ctx.fill()
        for _ in range(26):
            a = rng.uniform(0, TAU)
            r = rng.uniform(300, 520)
            setc(ctx, "#010101", 0.95)
            ctx.arc(cx + math.cos(a) * r, cy + math.sin(a) * r * 1.1, rng.uniform(40, 80), 0, TAU)
            ctx.fill()
        # footings
        for sx in (-1, 1):
            for sy in (-1, 1):
                setc(ctx, "#2b241d")
                ctx.rectangle(cx + sx * g - 12, cy + sy * g - 12, 24, 24)
                ctx.fill()
        self.structure(ctx)

    def structure(self, ctx):
        cx, cy = self.C
        n = self.LEVELS
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)

        def col(k):
            f = k / n
            r = int(0x30 + (0x5a - 0x30) * f)
            g = int(0x34 + (0x34 - 0x34) * f)
            b = int(0x3c + (0x22 - 0x3c) * f)
            return "#%02x%02x%02x" % (r, g, b)

        for k in range(n, -1, -1):
            s0 = self.sq(k)
            lw = 26 / (1 + 0.62 * k)
            setc(ctx, col(k))
            ctx.set_line_width(lw)
            ctx.rectangle(cx - s0, cy - s0, 2 * s0, 2 * s0)
            ctx.stroke()
            if k < n:
                s1 = self.sq(k + 1)
                ctx.set_line_width(lw * 0.5)
                for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    ctx.move_to(cx + sx * s0, cy + sy * s0)
                    ctx.line_to(cx + sx * s1, cy + sy * s1)
                ctx.stroke()
                # cross braces on two faces
                setc(ctx, col(k), 0.7)
                ctx.set_line_width(lw * 0.3)
                ctx.move_to(cx - s0, cy - s0)
                ctx.line_to(cx - s1, cy + s1)
                ctx.move_to(cx - s0, cy + s0)
                ctx.line_to(cx - s1, cy - s1)
                ctx.move_to(cx + s0, cy - s0)
                ctx.line_to(cx + s1, cy + s1)
                ctx.move_to(cx + s0, cy + s0)
                ctx.line_to(cx + s1, cy - s1)
                ctx.stroke()
                # a stair flight along one side, switching sides each level
                side = k % 4
                o0, o1 = s0 * 0.98, s1 * 0.98
                pts = {0: [(cx - o0, cy + o0), (cx + o0 * 0.1, cy + o0), (cx + o1, cy + o1), (cx - o1 * 0.1, cy + o1)],
                       1: [(cx + o0, cy + o0), (cx + o0, cy - o0 * 0.1), (cx + o1, cy - o1), (cx + o1, cy + o1 * 0.1)],
                       2: [(cx + o0, cy - o0), (cx - o0 * 0.1, cy - o0), (cx - o1, cy - o1), (cx + o1 * 0.1, cy - o1)],
                       3: [(cx - o0, cy - o0), (cx - o0, cy + o0 * 0.1), (cx - o1, cy + o1), (cx - o1, cy - o1 * 0.1)]}[side]
                inner = [(cx + (px - cx) * 0.8, cy + (py - cy) * 0.8) for px, py in pts]
                band = [pts[0], pts[1], pts[2], pts[3]]
                setc(ctx, "#0b0a09", 0.92)
                ctx.move_to(*band[0])
                ctx.line_to(*band[1])
                ctx.line_to(*inner[1])
                ctx.line_to(*inner[0])
                ctx.close_path()
                ctx.fill()
                setc(ctx, col(k + 1), 0.9)
                ctx.set_line_width(max(1.0, lw * 0.22))
                for j in range(1, 9):
                    f = j / 9
                    ax = band[0][0] + (band[1][0] - band[0][0]) * f
                    ay = band[0][1] + (band[1][1] - band[0][1]) * f
                    bx = inner[0][0] + (inner[1][0] - inner[0][0]) * f
                    by = inner[0][1] + (inner[1][1] - inner[0][1]) * f
                    ctx.move_to(ax, ay)
                    ctx.line_to(bx, by)
                ctx.stroke()
        # the catwalk railing at the frame edge, nearest of all
        setc(ctx, "#12141a")
        ctx.set_line_width(46)
        s = self.sq(-0.35)
        ctx.rectangle(cx - s, cy - s, 2 * s, 2 * s)
        ctx.stroke()

    def sitter_above(self, ctx, t, sa):
        cx, cy = self.C
        u = 1.45
        sx, sy = cx + 64, cy + 2
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        setc(ctx, "#000000", 0.55 * sa)
        ctx.save()
        ctx.translate(sx + 70 * u, sy + 22 * u)
        ctx.rotate(0.28)
        ctx.scale(95 * u, 24 * u)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.fill()

        def body(colr, a, off):
            setc(ctx, colr, a)
            x, y = sx + off, sy
            # hunched back and shoulders
            ctx.save()
            ctx.translate(x + 4 * u, y + 6 * u)
            ctx.rotate(-0.15)
            ctx.scale(30 * u, 21 * u)
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.restore()
            ctx.fill()
            # bony knees jutting toward the fire
            for ky in (-9, 13):
                ctx.save()
                ctx.translate(x - 22 * u, y + ky * u)
                ctx.rotate(0.1 if ky < 0 else -0.1)
                ctx.scale(19 * u, 6.5 * u)
                ctx.arc(0, 0, 1, 0, TAU)
                ctx.restore()
                ctx.fill()
            # head, tipped back to look straight up
            ctx.arc(x - 15 * u, y - 4 * u, 12 * u, 0, TAU)
            ctx.fill()
            # arm folded up, the radio against the side of its head
            ctx.set_line_width(6 * u)
            ctx.move_to(x + 16 * u, y - 12 * u)
            ctx.line_to(x + 26 * u, y - 30 * u)
            ctx.set_line_width(5 * u)
            ctx.line_to(x + 4 * u, y - 18 * u)
            ctx.stroke()
            # the other arm, far too long, laid out on the dirt, fingers spread
            ctx.set_line_width(5.5 * u)
            ctx.move_to(x + 20 * u, y + 20 * u)
            ctx.line_to(x + 62 * u, y + 34 * u)
            ctx.set_line_width(4.5 * u)
            ctx.line_to(x + 102 * u, y + 30 * u)
            ctx.stroke()
            ctx.set_line_width(2.2 * u)
            for j in range(5):
                ang = math.radians(-50 + j * 25)
                ctx.move_to(x + 104 * u, y + 30 * u)
                ctx.line_to(x + 104 * u + math.cos(ang) * 17 * u, y + 30 * u + math.sin(ang) * 17 * u)
            ctx.stroke()

        body("#ff8a36", 0.5 * sa, -2.5)
        body("#050304", sa, 0)
        # its upturned face, faintly lit from the fire
        ctx.set_source(rgrad(sx - 19 * u, sy - 4 * u, 0, 12 * u, [(0, "#3a2012", sa), (1, "#120a06", sa)]))
        ctx.arc(sx - 15 * u, sy - 4 * u, 11 * u, 0, TAU)
        ctx.fill()
        rx, ry = sx - 2 * u, sy - 30 * u
        setc(ctx, "#17181c", sa)
        rrect(ctx, rx, ry, 9 * u, 16 * u, 2 * u)
        ctx.fill()
        ctx.set_line_width(2 * u)
        ctx.move_to(rx + 2.5 * u, ry)
        ctx.line_to(rx + 1 * u, ry - 10 * u)
        ctx.stroke()
        if t >= self.t_radio and math.fmod(t - self.t_radio, 1.0) < 0.55:
            glow(ctx, rx + 6 * u, ry + 3 * u, 6 * u, "#ff2a1a", 0.95 * sa)
            setc(ctx, "#ff6a5a", sa)
            ctx.arc(rx + 6 * u, ry + 3 * u, 1.3 * u, 0, TAU)
            ctx.fill()
        for ex in (-4.5, 4.5):
            glow(ctx, sx - 15 * u + ex * u, sy - 6 * u, 3.4 * u, "#ffd9a8", 0.85 * sa)

    def dynamic(self, ctx, t):
        cx, cy = self.C
        lamp = 1 - ramp(t, self.t_lamp, self.t_lamp + 0.25)
        fire = 1 - ramp(t, self.t_out, self.t_out + 1.0)
        ember = 1 - ramp(t, self.t_out + 0.6, self.t_out + 1.8)
        # firelight on the ground
        if fire > 0.002:
            ctx.set_source(rgrad(cx, cy, 0, 300, [(0, "#ff8a30", 0.35 * fire), (1, "#ff8a30", 0)]))
            ctx.arc(cx, cy, 300, 0, TAU)
            ctx.fill()
        # the sitter, seen from above, face turned up at the tower
        sa = max(fire, 0.0)
        if sa > 0.002:
            self.sitter_above(ctx, t, sa)
        campfire(ctx, cx, cy + 6, 26, t, fire, 2.2, glow_r=170)
        if ember > 0.002 and fire < 1:
            for i, (dx, dy) in enumerate(((-6, 2), (4, 4), (0, -1), (8, 0), (-3, 6))):
                fl = 0.6 + 0.4 * math.sin(t * 3 + i * 1.7)
                glow(ctx, cx + dx, cy + 6 + dy, 6, "#ff4a10", 0.6 * ember * fl)
        # lantern light from the cab, spilling over the top flights
        if lamp > 0.002:
            ctx.set_source(rgrad(cx, cy - 260, 0, 1100, [(0, "#ffcf8a", 0.0), (0.55, "#ffcf8a", 0.05 * lamp),
                                                          (1, "#ffcf8a", 0.13 * lamp)]))
            ctx.rectangle(0, 0, self.W, self.H)
            ctx.fill()
        # once both lights are gone, it is very dark
        dark = 0.45 * (1 - lamp) + 0.35 * (1 - fire)
        if dark > 0.002:
            setc(ctx, "#000000", min(dark, 0.78))
            ctx.rectangle(0, 0, self.W, self.H)
            ctx.fill()


class RadioDark(Scene):
    """Inside the dark cab: the narrator's handheld radio on the sill. It clicks on and
    starts receiving; on the last word, something tall is standing on the catwalk,
    right outside the glass, too tall for the window."""
    has_dynamic = True
    fog = 0.12
    vignette = 0.62
    push = 0.12
    focus = (600 / 1080, 0.47)
    WIN = (60, 250, 960, 800)
    RADIO = (560, 690, 200, 352)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.t_click = self.word_time("clicks", line=0, default=0.6)
        self.t_voice = self.line_start(1)
        self.t_zero = self.word_time("zero", line=1, default=self.line_start(1) + 1.6)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        fill_bg(ctx, W, H, "#020203")
        x, y, w, h = self.WIN
        ctx.set_source(vgrad(ctx, 0, y, 0, y + h, [(0, "#040812", 1), (1, "#0e1628", 1)]))
        ctx.rectangle(x, y, w, h)
        ctx.fill()
        for _ in range(120):
            setc(ctx, "#dfe8f5", rng.uniform(0.12, 0.6))
            ctx.arc(rng.uniform(x, x + w), rng.uniform(y, y + h * 0.7), rng.uniform(0.7, 1.8), 0, TAU)
            ctx.fill()
        profile_path(ctx, lambda xx: y + h - 150 - 50 * math.sin(xx * 0.005 + 1.2) - 18 * math.sin(xx * 0.02), x, x + w, y + h)
        setc(ctx, "#060a12")
        ctx.fill()
        # catwalk railing outside the glass
        setc(ctx, "#05070b")
        ctx.rectangle(x, y + h - 170, w, 12)
        ctx.fill()
        for xx in range(x + 20, x + w, 80):
            ctx.rectangle(xx, y + h - 170, 8, 170)
            ctx.fill()
        self.frames(ctx)
        # sill and wall
        ctx.set_source(vgrad(ctx, 0, y + h, 0, y + h + 70, [(0, "#1a1714", 1), (1, "#0b0a09", 1)]))
        ctx.rectangle(0, y + h, W, 70)
        ctx.fill()
        ctx.set_source(vgrad(ctx, 0, y + h + 70, 0, H, [(0, "#070607", 1), (1, "#020202", 1)]))
        ctx.rectangle(0, y + h + 70, W, H)
        ctx.fill()
        cx, cy = 540, 1560
        for r, al in ((430, 0.10), (380, 0.07), (300, 0.05)):
            setc(ctx, "#8aa0b8", al)
            ctx.set_line_width(3)
            ctx.save()
            ctx.translate(cx, cy)
            ctx.scale(1.0, 0.32)
            ctx.arc(0, 0, r, 0, TAU)
            ctx.restore()
            ctx.stroke()
        for i in range(72):
            a = TAU * i / 72
            r0, r1 = 430, 430 - (26 if i % 6 == 0 else 12)
            setc(ctx, "#8aa0b8", 0.12 if i % 6 == 0 else 0.07)
            ctx.set_line_width(2)
            ctx.move_to(cx + math.cos(a) * r0, cy + math.sin(a) * r0 * 0.32)
            ctx.line_to(cx + math.cos(a) * r1, cy + math.sin(a) * r1 * 0.32)
            ctx.stroke()
        self.radio(ctx)

    def visitor(self, ctx, col, a, dx, rim=None):
        """Too tall for the window: shoulders above the frame, neck bent so its
        head hangs down in front of the glass, long arms at its sides."""
        x, y, w, h = self.WIN
        setc(ctx, col, a)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        bx = 232 + dx
        ctx.move_to(bx - 80, y)
        ctx.curve_to(bx - 76, y + 260, bx - 60, y + 520, bx - 54, y + h)
        ctx.line_to(bx + 58, y + h)
        ctx.curve_to(bx + 64, y + 520, bx + 80, y + 260, bx + 84, y)
        ctx.close_path()
        ctx.fill()
        for s in (-1, 1):
            ctx.set_line_width(22)
            ctx.move_to(bx + s * 114, y - 20)
            ctx.curve_to(bx + s * 128, y + 200, bx + s * 124, y + 420, bx + s * 118, y + 640)
            ctx.stroke()
            hand(ctx, bx + s * 118, y + 680, 62, 180, col, a, spread=0.7)
        if rim is None:
            return
        # the head, hanging forward on a bent neck, moonlight along its crown
        hx, hy = bx + 18, y + 176
        setc(ctx, "#010102", a)
        ctx.set_line_width(40)
        ctx.move_to(bx + 4, y - 10)
        ctx.curve_to(bx + 30, y + 50, bx + 30, y + 100, hx, hy - 50)
        ctx.stroke()
        ctx.save()
        ctx.translate(hx, hy)
        ctx.rotate(math.radians(-10))
        ctx.scale(46, 58)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.fill()
        ctx.save()
        ctx.translate(hx, hy)
        ctx.rotate(math.radians(-10))
        ctx.scale(46, 58)
        ctx.arc(0, 0, 1, math.radians(195), math.radians(320))
        ctx.restore()
        setc(ctx, rim, 0.4 * a)
        ctx.set_line_width(3)
        ctx.stroke()
        self.eyes = (hx, hy + 8)

    def frames(self, ctx):
        x, y, w, h = self.WIN
        setc(ctx, "#08090c")
        ctx.set_line_width(34)
        ctx.rectangle(x, y, w, h)
        ctx.stroke()
        for xx in (x + w / 3, x + 2 * w / 3):
            ctx.rectangle(xx - 12, y, 24, h)
            ctx.fill()

    def radio(self, ctx):
        rx, ry, rw, rh = self.RADIO
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        setc(ctx, "#0c0d10")
        ctx.set_line_width(26)
        ctx.move_to(rx + 50, ry + 10)
        ctx.line_to(rx + 50, ry - 230)
        ctx.stroke()
        setc(ctx, "#2a3242", 0.5)
        ctx.set_line_width(3)
        ctx.move_to(rx + 42, ry)
        ctx.line_to(rx + 42, ry - 228)
        ctx.stroke()
        for kx in (rx + 120, rx + 160):
            setc(ctx, "#0c0d10")
            rrect(ctx, kx - 16, ry - 44, 32, 52, 6)
            ctx.fill()
        rrect(ctx, rx, ry, rw, rh, 26)
        ctx.set_source(vgrad(ctx, rx, 0, rx + rw, 0, [(0, "#20252e", 1), (0.25, "#121418", 1), (1, "#0a0b0d", 1)]))
        ctx.fill()
        setc(ctx, "#3c4658", 0.6)
        ctx.set_line_width(2.5)
        rrect(ctx, rx, ry, rw, rh, 26)
        ctx.stroke()
        rrect(ctx, rx + 26, ry + 46, rw - 52, 86, 10)
        setc(ctx, "#0a120c")
        ctx.fill()
        setc(ctx, "#050505")
        for j in range(6):
            rrect(ctx, rx + 34, ry + 170 + j * 26, rw - 68, 12, 6)
            ctx.fill()
        rrect(ctx, rx - 14, ry + 70, 18, 110, 6)
        setc(ctx, "#0c0d10")
        ctx.fill()

    def dynamic(self, ctx, t):
        rx, ry, rw, rh = self.RADIO
        on = ramp(t, self.t_click, self.t_click + 0.12)
        z = t >= self.t_zero
        # the visitor outside the glass, on the last word
        k = ramp(t, self.t_zero - 0.05, self.t_zero + 0.25)
        if k > 0:
            x, y, w, h = self.WIN
            ctx.save()
            ctx.rectangle(x + 17, y + 17, w - 34, h - 34)
            ctx.clip()
            self.visitor(ctx, "#8ea4c4", 0.3 * k, 4)
            self.visitor(ctx, "#010102", k, 0, rim="#9fb3cc")
            e = 0.9 * ramp(t, self.t_zero + 0.1, self.t_zero + 0.5)
            if e > 0:
                ex0, ey0 = self.eyes
                for ex in (-14, 14):
                    glow(ctx, ex0 + ex, ey0, 9, "#dfe8f5", e)
            ctx.restore()
            self.frames(ctx)
            self.radio(ctx)
        # radio light and screen
        if on > 0:
            lx, ly = rx + 160, ry - 52
            col = "#ff2a1a" if z else "#38e06a"
            glow(ctx, lx, ly, 26, col, 0.8 * on)
            setc(ctx, col, on)
            ctx.arc(lx, ly, 5, 0, TAU)
            ctx.fill()
            sx, sy, sw, sh = rx + 26, ry + 46, rw - 52, 86
            glow(ctx, sx + sw / 2, sy + sh / 2, 230, "#9fe07a", 0.12 * on)
            rrect(ctx, sx, sy, sw, sh, 10)
            setc(ctx, "#9fd77a" if not z else "#e8b0a0", 0.92 * on)
            ctx.fill()
            ctx.select_font_face("Anonymous Pro")
            ctx.set_font_size(30)
            setc(ctx, "#13240f", on)
            ctx.move_to(sx + 14, sy + 38)
            ctx.show_text("CH 4  RX")
            speaking = self.t_voice - 0.3 <= t < self.t_zero + 0.6 or (self.t_click + 0.4 <= t < self.t_voice - 0.6)
            for j in range(5):
                lvl = 0.35 + 0.65 * abs(math.sin(t * (7.1 + j * 1.9) + j)) if speaking else 0.15
                bh = 6 + 26 * lvl * (j + 1) / 5
                ctx.rectangle(sx + 16 + j * 22, sy + sh - 12 - bh, 14, bh)
            ctx.fill()


# ----------------------------------------------------------------- File 012 scenes
def mixc(a, b, k):
    ca, cb = hexc(a), hexc(b)
    k = min(max(k, 0.0), 1.0)
    return "#%02x%02x%02x" % tuple(int(255 * (ca[i] + (cb[i] - ca[i]) * k)) for i in range(3))


def oval(ctx, cx, cy, rx, ry):
    ctx.save()
    ctx.translate(cx, cy)
    ctx.scale(max(rx, 0.01), max(ry, 0.01))
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()


def limb(ctx, pts, w, col="#000000", a=1.0):
    setc(ctx, col, a)
    ctx.set_line_width(w)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.move_to(*pts[0])
    if len(pts) == 4:
        ctx.curve_to(*pts[1], *pts[2], *pts[3])
    else:
        for q in pts[1:]:
            ctx.line_to(*q)
    ctx.stroke()


def grip(ctx, x, y, s, ang_deg, col="#000000", a=1.0):
    """Long thin fingers hooked over an edge, pointing along ang_deg."""
    setc(ctx, col, a)
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(math.radians(ang_deg))
    oval(ctx, 0, 0, s * 0.45, s * 0.3)
    ctx.fill()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_width(s * 0.11)
    for i, off in enumerate((-0.3, -0.1, 0.1, 0.3)):
        ln = s * (1.25 + 0.25 * (1 - abs(off) * 2.5))
        ctx.move_to(s * 0.3, off * s)
        ctx.curve_to(s * 0.3 + ln * 0.6, off * s * 1.2, s * 0.3 + ln * 0.9, off * s * 1.3 + s * 0.2,
                     s * 0.3 + ln, off * s * 1.3 + s * 0.55)
        ctx.stroke()
    ctx.restore()


def roof_rider(ctx, cx, roof_y, span, col="#000000", a=1.0, lift=0.0):
    """Something long lying flat on a car roof, seen from behind: a lumpy back with a
    head raised at the front, spidery arms with the elbows jutting out past the car,
    fingers hooked over the side windows, and thin legs draped down toward the rear
    window. Heavier on the left."""
    setc(ctx, col, a)
    u = span
    # lumpy back, higher at the shoulders (front) and on the left
    ctx.move_to(cx - 0.44 * u, roof_y)
    ctx.curve_to(cx - 0.42 * u, roof_y - 0.12 * u, cx - 0.22 * u, roof_y - 0.2 * u, cx - 0.05 * u, roof_y - 0.17 * u)
    ctx.curve_to(cx + 0.05 * u, roof_y - 0.22 * u, cx + 0.2 * u, roof_y - 0.16 * u, cx + 0.3 * u, roof_y - 0.1 * u)
    ctx.curve_to(cx + 0.38 * u, roof_y - 0.06 * u, cx + 0.4 * u, roof_y - 0.02 * u, cx + 0.38 * u, roof_y)
    ctx.close_path()
    ctx.fill()
    # spine knobs
    for i, (dx, dy, r) in enumerate([(-0.02, -0.19, 0.035), (0.06, -0.205, 0.03), (0.14, -0.18, 0.026)]):
        oval(ctx, cx + dx * u, roof_y + dy * u, r * u, r * u * 0.8)
        ctx.fill()
    # head, raised over the front, tilted
    ctx.save()
    ctx.translate(cx - 0.12 * u, roof_y - 0.27 * u - lift)
    ctx.rotate(math.radians(-12))
    oval(ctx, 0, 0, 0.085 * u, 0.1 * u)
    ctx.fill()
    ctx.restore()
    limb(ctx, [(cx - 0.12 * u, roof_y - 0.2 * u), (cx - 0.12 * u, roof_y - 0.25 * u)], 0.07 * u, col, a)
    # arms: shoulder -> elbow jutting up and out -> forearm down the side of the cabin
    for s, sh in ((-1, 0.3), (1, 0.24)):
        x0, y0 = cx + s * sh * u, roof_y - 0.1 * u
        ex, ey = cx + s * 0.6 * u, roof_y - 0.2 * u
        hx, hy = cx + s * 0.5 * u, roof_y + 0.26 * u
        limb(ctx, [(x0, y0), (ex, ey)], 0.045 * u, col, a)
        limb(ctx, [(ex, ey), (hx, hy)], 0.035 * u, col, a)
        oval(ctx, ex, ey, 0.03 * u, 0.03 * u)
        ctx.fill()
        grip(ctx, hx, hy, 0.075 * u, 90 + s * 18, col, a)
    # thin legs draped toward us, toes hooked over the top of the rear window
    for dx, k in ((-0.1, 1.0), (0.12, 0.9)):
        x0 = cx + dx * u
        limb(ctx, [(x0, roof_y - 0.03 * u), (x0 - 0.02 * u, roof_y + 0.03 * u), (x0 + 0.01 * u, roof_y + 0.08 * u),
                   (x0 + 0.0 * u, roof_y + 0.12 * u * k)], 0.03 * u, col, a)
        grip(ctx, x0, roof_y + 0.12 * u * k, 0.045 * u, 95, col, a)


def sky_and_stars(ctx, W, horizon, rng, n=90, top="#020309", mid="#070b14", low="#141b29"):
    ctx.set_source(vgrad(ctx, 0, 0, 0, horizon, [(0, top, 1), (0.7, mid, 1), (1, low, 1)]))
    ctx.rectangle(0, 0, W, horizon + 2)
    ctx.fill()
    for _ in range(n):
        x, y = rng.uniform(0, W), rng.uniform(0, horizon * 0.85)
        setc(ctx, "#cfd8e6", rng.uniform(0.15, 0.6))
        ctx.arc(x, y, rng.uniform(0.8, 2.2), 0, TAU)
        ctx.fill()


class HighwayRoofrider(Scene):
    """Behind the narrator's car on an empty two-lane highway at night. Something long
    lies flat on the roof, arms hooked down both sides. The car sits low on the left,
    drifts, and jolts on a bump."""
    has_dynamic = True
    fog = 0.22
    push = 0.12
    focus = (0.5, 0.5)
    VP = (540, 690)
    F = 640.0

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        lines = timing["lines"]
        self.t_thump = self.word_time("thumps", default=(lines[-1]["start"] if lines else 99))
        self.t_left = self.word_time("left", default=(lines[1]["start"] if len(lines) > 1 else 99))

    def pr(self, X, Y, Z):
        return (self.VP[0] + self.F * X / Z, self.VP[1] + self.F * Y / Z)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        fill_bg(ctx, W, H, "#050506")
        sky_and_stars(ctx, W, self.VP[1], rng)
        # flat land, a low mesa on the right
        setc(ctx, "#05070a")
        ctx.move_to(0, 700)
        x = 0
        while x <= W:
            yy = 688 + rng.uniform(-4, 4)
            if 700 < x < 980:
                yy -= 40 * smooth(min(1, (x - 700) / 60)) * smooth(min(1, (980 - x) / 80))
            ctx.line_to(x, yy)
            x += 20
        ctx.line_to(W, H)
        ctx.line_to(0, H)
        ctx.close_path()
        ctx.fill()
        # road surface
        a, b = self.pr(-3.4, 1.4, 0.55), self.pr(3.0, 1.4, 0.55)
        c, d = self.pr(3.0, 1.4, 200), self.pr(-3.4, 1.4, 200)
        poly(ctx, [a, b, c, d])
        ctx.set_source(vgrad(ctx, 0, 690, 0, 1920, [(0, "#0d0e10", 1), (1, "#18191c", 1)]))
        ctx.fill()
        # headlight wash on the road ahead of the car
        ctx.save()
        ctx.translate(540, 900)
        ctx.scale(1.0, 0.42)
        glow(ctx, 0, 0, 520, "#cfc7a8", 0.32)
        ctx.restore()
        # solid edge lines
        for X in (-3.2, 2.8):
            p0, p1 = self.pr(X, 1.4, 0.55), self.pr(X, 1.4, 200)
            setc(ctx, "#bdb9a8", 0.35)
            ctx.set_line_width(5)
            ctx.move_to(*p0)
            ctx.line_to(*p1)
            ctx.stroke()

    def dynamic(self, ctx, t):
        # centre dashes (yellow), streaming toward the camera
        for i in range(14):
            z0 = ((i * 0.9 - t * 3.2) % 12.6) + 0.6
            z1 = z0 + 0.45
            p0, p1 = self.pr(-1.0, 1.4, z0), self.pr(-1.0, 1.4, z1)
            q0, q1 = self.pr(-0.85, 1.4, z0), self.pr(-0.85, 1.4, z1)
            poly(ctx, [p0, q0, q1, p1])
            setc(ctx, "#c9a13a", min(0.75, 1.2 / z0 + 0.15))
            ctx.fill()
        # the car: drifting left, sitting low on the left, jolting on the bump
        drift = -26 * ramp(t, self.t_left - 0.4, self.t_left + 1.6) - 6 * math.sin(t * 0.7)
        bump = 0.0
        if t > self.t_thump:
            dt = t - self.t_thump
            bump = -18 * math.exp(-dt * 5) * math.sin(dt * 22)
        cx, base = 540 + drift, 1470
        ctx.save()
        ctx.translate(cx, base)
        ctx.rotate(math.radians(-1.6 + 0.4 * math.sin(t * 1.3)))
        ctx.translate(0, bump)
        # shadow + red light spilling on the road
        ctx.save()
        ctx.scale(1, 0.12)
        glow(ctx, 0, 40, 420, "#000000", 0.9)
        ctx.restore()
        glow(ctx, -210, -150, 300, "#ff1e1e", 0.16)
        glow(ctx, 210, -150, 300, "#ff1e1e", 0.16)
        # tyres
        setc(ctx, "#030303")
        rrect(ctx, -300, -80, 90, 80, 16)
        ctx.fill()
        rrect(ctx, 210, -80, 90, 80, 16)
        ctx.fill()
        # body
        setc(ctx, "#0e0f12")
        rrect(ctx, -315, -290, 630, 230, 46)
        ctx.fill()
        poly(ctx, [(-300, -270), (-262, -350), (262, -350), (300, -270)])
        ctx.fill()
        setc(ctx, "#1c1e23")
        ctx.set_line_width(3)
        ctx.move_to(-300, -272)
        ctx.line_to(300, -272)
        ctx.stroke()
        # rear window with the narrator's head and the dash glow inside
        poly(ctx, [(-215, -352), (-168, -500), (168, -500), (215, -352)])
        ctx.set_source(vgrad(ctx, 0, -500, 0, -352, [(0, "#10141c", 1), (1, "#1a2232", 1)]))
        ctx.fill()
        glow(ctx, -60, -380, 160, "#4f86c9", 0.18)
        setc(ctx, "#050608")
        oval(ctx, -78, -432, 40, 50)
        ctx.fill()
        rrect(ctx, -128, -398, 100, 46, 18)
        ctx.fill()
        # roof
        setc(ctx, "#0b0c0e")
        rrect(ctx, -176, -520, 352, 26, 12)
        ctx.fill()
        # taillights and plate
        for s in (-1, 1):
            rrect(ctx, s * 296 - (150 if s > 0 else 0), -262, 150, 38, 12)
            setc(ctx, "#ff2b25")
            ctx.fill()
            glow(ctx, s * 222, -243, 150, "#ff2b25", 0.45)
        setc(ctx, "#2c2c2a")
        rrect(ctx, -66, -220, 132, 58, 6)
        ctx.fill()
        glow(ctx, 0, -230, 70, "#fff3c8", 0.12)
        # the rider
        roof_rider(ctx, 8, -516, 380, "#000000", 1.0, lift=4 * math.sin(t * 0.9) + (8 if bump < -6 else 0))
        ctx.restore()


class GasCanopy(Scene):
    """A lone gas station at 3 AM: bright canopy, one pump, the narrator's car with the
    thing flat along its roof, the attendant looking up at it. The car wash glows blue
    in the back."""
    has_dynamic = True
    fog = 0.18
    push = 0.10
    focus = (0.52, 0.48)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        lines = timing["lines"]
        self.t_look = self.word_time("looks", default=(lines[1]["start"] if len(lines) > 1 else 99))
        self.t_still = self.word_time("still", default=self.t_look + 1)
        self.t_wash = self.word_time("wash", default=(lines[-1]["start"] if lines else 99))

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        fill_bg(ctx, W, H, "#040405")
        sky_and_stars(ctx, W, 860, rng, n=60)
        setc(ctx, "#040506")
        ctx.rectangle(0, 852, W, 60)
        ctx.fill()
        # store at the left back
        setc(ctx, "#0c0d0f")
        ctx.rectangle(0, 690, 300, 175)
        ctx.fill()
        lit_window(ctx, 30, 735, 110, 90, inner="#e8d9a0", outer="#8a7440", frame="#0c0d0f")
        lit_window(ctx, 160, 735, 110, 90, inner="#e8d9a0", outer="#8a7440", frame="#0c0d0f")
        # car wash building at the right back, tunnel mouth glowing blue
        setc(ctx, "#0b0d10")
        ctx.rectangle(690, 650, 390, 215)
        ctx.fill()
        ctx.set_source(vgrad(ctx, 0, 735, 0, 865, [(0, "#2f7fd6", 1), (1, "#0e3a6e", 1)]))
        ctx.rectangle(780, 735, 190, 130)
        ctx.fill()
        glow(ctx, 875, 800, 230, "#3a8cff", 0.28)
        for i in range(7):
            setc(ctx, "#0a1a30", 0.8)
            ctx.rectangle(792 + i * 26, 740, 12, 95 + 12 * math.sin(i * 1.7))
            ctx.fill()
        ctx.select_font_face("Anton")
        ctx.set_font_size(52)
        txt = "CAR WASH"
        ext = extents(ctx, txt)
        glow(ctx, 875, 690, 200, "#5fb0ff", 0.22)
        setc(ctx, "#bfe2ff")
        ctx.move_to(875 - ext.width / 2 - ext.x_bearing, 712)
        ctx.show_text(txt)
        # floor: concrete pool of light
        ctx.set_source(vgrad(ctx, 0, 860, 0, 1920, [(0, "#1c1d1c", 1), (0.25, "#3a3a36", 1), (1, "#101010", 1)]))
        ctx.rectangle(0, 862, W, H - 862)
        ctx.fill()
        ctx.save()
        ctx.translate(540, 1150)
        ctx.scale(1.0, 0.5)
        glow(ctx, 0, 0, 760, "#e9e6d2", 0.22)
        ctx.restore()
        # oil stains, expansion joints
        setc(ctx, "#000000", 0.25)
        for y in (1300, 1520, 1760):
            ctx.set_line_width(3)
            ctx.move_to(0, y)
            ctx.line_to(W, y + 30)
            ctx.stroke()
        for _ in range(5):
            oval(ctx, rng.uniform(80, 1000), rng.uniform(1250, 1700), rng.uniform(40, 90), rng.uniform(10, 22))
            setc(ctx, "#000000", 0.18)
            ctx.fill()
        # canopy columns
        setc(ctx, "#cfcfc6")
        ctx.rectangle(120, 470, 44, 660)
        ctx.rectangle(1000, 470, 44, 660)
        ctx.fill()
        setc(ctx, "#000000", 0.35)
        ctx.rectangle(146, 470, 18, 660)
        ctx.rectangle(1026, 470, 18, 660)
        ctx.fill()
        # pump island and pump
        setc(ctx, "#5a5a55")
        rrect(ctx, 790, 1090, 240, 50, 8)
        ctx.fill()
        setc(ctx, "#b9b8b0")
        rrect(ctx, 840, 870, 130, 225, 10)
        ctx.fill()
        setc(ctx, "#a31d1d")
        ctx.rectangle(840, 870, 130, 40)
        ctx.fill()
        setc(ctx, "#0d2a1c")
        rrect(ctx, 858, 930, 94, 56, 6)
        ctx.fill()
        setc(ctx, "#1d1d1d")
        ctx.set_line_width(7)
        ctx.move_to(845, 1000)
        ctx.curve_to(790, 1010, 780, 980, 760, 1000)
        ctx.stroke()
        # the car, side-on, nose to the left
        base = 1130
        setc(ctx, "#000000", 0.6)
        oval(ctx, 470, base, 330, 24)
        ctx.fill()
        ctx.move_to(165, base - 40)
        ctx.curve_to(160, base - 110, 190, base - 128, 260, base - 132)
        ctx.line_to(330, base - 140)
        ctx.curve_to(380, base - 215, 420, base - 228, 500, base - 230)
        ctx.line_to(625, base - 228)
        ctx.curve_to(680, base - 220, 710, base - 175, 742, base - 140)
        ctx.curve_to(772, base - 132, 782, base - 100, 778, base - 40)
        ctx.close_path()
        ctx.set_source(vgrad(ctx, 0, base - 230, 0, base - 40, [(0, "#4b5058", 1), (0.45, "#2a2e34", 1), (1, "#131518", 1)]))
        ctx.fill()
        # windows
        poly(ctx, [(352, base - 142), (395, base - 205), (505, base - 212), (505, base - 142)])
        setc(ctx, "#0c1016")
        ctx.fill()
        poly(ctx, [(522, base - 142), (522, base - 212), (618, base - 210), (690, base - 142)])
        ctx.fill()
        setc(ctx, "#ffffff", 0.08)
        poly(ctx, [(400, base - 200), (440, base - 207), (410, base - 150), (375, base - 150)])
        ctx.fill()
        # wheels
        for wx in (285, 660):
            setc(ctx, "#050505")
            ctx.arc(wx, base - 38, 50, 0, TAU)
            ctx.fill()
            setc(ctx, "#5a5c60")
            ctx.arc(wx, base - 38, 22, 0, TAU)
            ctx.fill()
        # headlight / taillight
        setc(ctx, "#ffe7a8")
        rrect(ctx, 166, base - 112, 30, 22, 6)
        ctx.fill()
        setc(ctx, "#ff2b25")
        rrect(ctx, 752, base - 132, 24, 30, 6)
        ctx.fill()
        # the rider, flat along the roof, an arm hooked down over the windshield
        setc(ctx, "#030303")
        ctx.move_to(390, base - 222)
        ctx.curve_to(430, base - 262, 600, base - 262, 660, base - 236)
        ctx.curve_to(690, base - 224, 700, base - 216, 680, base - 214)
        ctx.line_to(400, base - 214)
        ctx.close_path()
        ctx.fill()
        oval(ctx, 408, base - 246, 34, 26)
        ctx.fill()
        limb(ctx, [(420, base - 230), (380, base - 232), (352, base - 205), (346, base - 168)], 13, "#030303")
        grip(ctx, 346, base - 166, 26, 100, "#030303")
        limb(ctx, [(600, base - 228), (640, base - 226), (650, base - 200), (652, base - 172)], 12, "#030303")
        grip(ctx, 652, base - 170, 24, 82, "#030303")

    def dynamic(self, ctx, t):
        W = self.W
        # canopy: fascia + underside light panels (one flickers)
        setc(ctx, "#dedcd2")
        ctx.rectangle(40, 380, 1000, 92)
        ctx.fill()
        setc(ctx, "#a31d1d")
        ctx.rectangle(40, 440, 1000, 18)
        ctx.fill()
        setc(ctx, "#2a2a28")
        ctx.rectangle(40, 472, 1000, 16)
        ctx.fill()
        for i, px in enumerate((150, 400, 650, 900)):
            on = 1.0
            if i == 2:
                ph = (t * 1.7) % 3.1
                on = 0.25 if (0.4 < ph < 0.5 or 0.62 < ph < 0.7) else 1.0
            setc(ctx, "#fffdf0", 0.95 * on)
            rrect(ctx, px - 80, 474, 160, 12, 4)
            ctx.fill()
            glow(ctx, px, 500, 180, "#fffbe6", 0.28 * on)
        # the attendant, between the car and the pump: cap brim tips up as he looks
        look = ramp(t, self.t_look, self.t_look + 0.9)
        sway = 0.0 if t > self.t_still else 1.5 * math.sin(t * 1.1)
        fx, top, h = 805 + sway, 820, 118
        info = figure(ctx, fx, top, h, "#060606", 1.0, thin=1.45, head_dx=-6 * look, tilt=-14 * look,
                      arms=[{"side": -1, "a1": 12, "a2": 8}, {"side": 1, "a1": 10, "a2": 16}])
        hx, hy, hrx, hry = info["head"]
        ctx.save()
        ctx.translate(hx, hy - hry * 0.35)
        ctx.rotate(math.radians(-8 - 32 * look))
        setc(ctx, "#060606")
        rrect(ctx, -hrx * 2.1, -5, hrx * 1.6, 10, 4)
        ctx.fill()
        ctx.restore()
        # legs to the ground
        setc(ctx, "#060606")
        hip = top + h * 1.4
        ctx.move_to(fx - 20, hip - 6)
        ctx.line_to(fx - 26, 1128)
        ctx.line_to(fx - 7, 1128)
        ctx.line_to(fx, hip + 30)
        ctx.line_to(fx + 7, 1128)
        ctx.line_to(fx + 26, 1128)
        ctx.line_to(fx + 20, hip - 6)
        ctx.close_path()
        ctx.fill()
        # pump readout ticks until he looks up, then holds
        tt = min(t, self.t_look)
        ctx.select_font_face("Anonymous Pro")
        ctx.set_font_size(24)
        setc(ctx, "#69f0a6", 0.9)
        ctx.move_to(864, 966)
        ctx.show_text("%6.2f" % (3.0 + tt * 1.37))


class CarwashTunnel(Scene):
    """Driver's seat inside an automatic car wash. Blue lights, foam, cloth strips and
    spinning brushes; then everything stops, the lights go red, the roof bows in, and
    the red light through the sunroof throws a shadow with a head onto the lap. The
    rinse blasts it away."""
    has_dynamic = True
    fog = 0.10
    push = 0.08
    focus = (0.5, 0.5)
    WS = [(120, 300), (960, 300), (1050, 870), (30, 870)]

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        lines = timing["lines"]
        L = lambda i: lines[min(i, len(lines) - 1)]["start"] if lines else 0.0
        self.t_stop = self.word_time("stops", default=L(1))
        self.t_red = self.word_time("red", default=self.t_stop + 1)
        self.t_creak = self.word_time("creaks", default=L(2))
        self.t_flat = self.word_time("flat", default=self.t_creak + 2)
        self.t_shadow = self.word_time("shadow", default=L(3))
        self.t_head = self.word_time("head", line=min(3, len(lines) - 1), default=self.t_shadow + 1)
        self.t_rinse = self.word_time("rinse", default=L(4))
        self.t_drag = self.word_time("drags", default=self.t_rinse + 1.5)
        self.t_gone = self.word_time("gone", default=self.t_rinse + 3)
        self.foam = [(self.rng.uniform(140, 940), self.rng.uniform(300, 820), self.rng.uniform(22, 60),
                      self.rng.uniform(4, 12)) for _ in range(30)]

    def motion_time(self, t):
        # time that only advances while the wash is running
        if t < self.t_stop:
            return t
        if t < self.t_rinse:
            return self.t_stop
        return self.t_stop + (t - self.t_rinse) * 1.4

    def camera(self, t):
        z, fx, fy = super().camera(t)
        k = ramp(t, self.t_rinse - 0.05, self.t_rinse + 0.1) * (1 - ramp(t, self.t_rinse + 1.4, self.t_rinse + 2.6))
        k += 0.5 * ramp(t, self.t_drag, self.t_drag + 0.1) * (1 - ramp(t, self.t_drag + 0.4, self.t_drag + 1.0))
        return z + 0.01 * k, fx + 0.004 * k * math.sin(t * 61), fy + 0.004 * k * math.sin(t * 47 + 1)

    def static(self, ctx):
        W, H = self.W, self.H
        fill_bg(ctx, W, H, "#030304")
        # headliner (car ceiling)
        ctx.set_source(vgrad(ctx, 0, 0, 0, 300, [(0, "#0a0a0c", 1), (1, "#18191c", 1)]))
        ctx.rectangle(0, 0, W, 302)
        ctx.fill()
        # A-pillars
        setc(ctx, "#060607")
        poly(ctx, [(0, 260), (130, 290), (40, 880), (0, 880)])
        ctx.fill()
        poly(ctx, [(W, 260), (950, 290), (1040, 880), (W, 880)])
        ctx.fill()
        # dashboard
        ctx.move_to(0, 870)
        ctx.curve_to(300, 850, 780, 850, W, 870)
        ctx.line_to(W, 1160)
        ctx.line_to(0, 1160)
        ctx.close_path()
        ctx.set_source(vgrad(ctx, 0, 850, 0, 1160, [(0, "#0d0e11", 1), (1, "#050506", 1)]))
        ctx.fill()
        glow(ctx, 300, 960, 120, "#6fb2ff", 0.14)
        setc(ctx, "#0b1420")
        rrect(ctx, 210, 920, 180, 70, 30)
        ctx.fill()
        setc(ctx, "#ff9a3c", 0.7)
        ctx.arc(250, 955, 4, 0, TAU)
        ctx.fill()
        # seat and lap
        setc(ctx, "#060607")
        ctx.rectangle(0, 1160, W, H - 1160)
        ctx.fill()
        for x0, x1, kx in ((250, 545, 430), (565, 860, 660)):
            ctx.move_to(x0, 1920)
            ctx.curve_to(x0 + 10, 1650, kx - 100, 1360, kx - 60, 1310)
            ctx.curve_to(kx - 30, 1285, kx + 40, 1285, kx + 70, 1310)
            ctx.curve_to(kx + 110, 1360, x1 - 10, 1650, x1, 1920)
            ctx.close_path()
            ctx.set_source(vgrad(ctx, 0, 1290, 0, 1920, [(0, "#16171b", 1), (1, "#0c0d10", 1)]))
            ctx.fill()
        # steering wheel (lower arc) and hands at ten and two
        setc(ctx, "#020202")
        ctx.set_line_width(46)
        ctx.arc(540, 1290, 330, math.radians(195), math.radians(345))
        ctx.stroke()
        ctx.rectangle(500, 1080, 80, 150)
        ctx.fill()
        for s in (-1, 1):
            hx, hy = 540 + s * 300, 1150
            oval(ctx, hx, hy, 62, 48)
            ctx.fill()
            ctx.move_to(hx + s * 30, hy + 20)
            ctx.line_to(hx + s * 150, 1500)
            ctx.line_to(hx + s * 40, 1520)
            ctx.line_to(hx - s * 40, hy + 30)
            ctx.close_path()
            ctx.fill()

    def dynamic(self, ctx, t):
        W, H = self.W, self.H
        mt = self.motion_time(t)
        red = ramp(t, self.t_red, self.t_red + 0.5) * (1 - ramp(t, self.t_rinse, self.t_rinse + 0.3))
        rinse = ramp(t, self.t_rinse, self.t_rinse + 0.08) * (1 - ramp(t, self.t_rinse + 1.2, self.t_rinse + 3.2))
        after = ramp(t, self.t_gone - 0.3, self.t_gone + 0.6)
        cover = ramp(t, self.t_creak, self.t_flat + 0.4) * (1 - ramp(t, self.t_drag, self.t_drag + 0.5))
        light = mixc(mixc("#3a8cff", "#ff2a22", red), "#d8ecff", rinse)
        dim = 1.0 if t < self.t_stop else (0.55 + 0.45 * red)
        # ---------------- the tunnel through the windshield
        ctx.save()
        poly(ctx, self.WS)
        ctx.clip()
        ctx.set_source(vgrad(ctx, 0, 300, 0, 870, [(0, mixc("#06162b", "#1d0303", red), 1),
                                                    (0.5, mixc("#0b2747", "#2e0606", red), 1),
                                                    (1, mixc("#04101e", "#140202", red), 1)]))
        ctx.paint()
        VPx, VPy = 540, 560
        # ceiling light bars receding
        for i in range(9):
            z = ((i * 0.7 - mt * 0.35) % 6.3) + 0.35
            y = VPy - 260 / z
            hw = 300 / z
            setc(ctx, light, min(0.95, 0.35 + 0.4 / z) * dim)
            rrect(ctx, VPx - hw, y - 6 / z - 3, hw * 2, 12 / z + 6, 6)
            ctx.fill()
            glow(ctx, VPx, y, 160 / z + 60, light, 0.2 * dim)
        # floor rails
        setc(ctx, "#000000", 0.5)
        poly(ctx, [(VPx - 30, VPy + 10), (VPx + 30, VPy + 10), (900, 880), (180, 880)])
        ctx.fill()
        # side brushes, spinning (stripes slide sideways)
        for side, bx in ((-1, 205), (1, 875)):
            ctx.save()
            rrect(ctx, bx - 125, 320, 250, 560, 90)
            ctx.clip()
            ctx.set_source(vgrad(ctx, bx - 125, 0, bx + 125, 0, [(0, "#000000", 1), (0.5, mixc("#173a63", "#4a0d0d", red), 1),
                                                                  (1, "#000000", 1)]))
            ctx.paint()
            for j in range(26):
                u = ((j / 26.0) + side * mt * 0.9) % 1.0
                xx = bx - 125 + 250 * (0.5 - 0.5 * math.cos(u * math.pi))
                setc(ctx, mixc("#6aa8e6", "#ff6a5a", red), 0.22 * math.sin(u * math.pi) * dim)
                ctx.set_line_width(5)
                ctx.move_to(xx, 320)
                ctx.line_to(xx + 6, 880)
                ctx.stroke()
            ctx.restore()
        # cloth curtain strips (mid distance), swaying while it runs
        amp = 26 if t < self.t_stop else 3
        for i in range(13):
            x = 330 + i * 33
            sw = amp * math.sin(mt * 2.3 + i * 0.8) + (1.5 * math.sin(t * 0.7 + i) if t >= self.t_stop else 0)
            setc(ctx, mixc("#0d2440", "#2a0505", red), 0.92)
            poly(ctx, [(x, 330), (x + 24, 330), (x + 24 + sw, 760), (x + sw, 760)])
            ctx.fill()
        # strips slapping across the glass (near), only while moving
        if t < self.t_stop or t > self.t_rinse:
            for k in range(3):
                ph = (mt * 0.55 + k * 0.33) % 1.0
                y = 260 + ph * 760
                setc(ctx, "#000000", 0.55 * math.sin(ph * math.pi))
                for j in range(6):
                    xx = 150 + j * 140 + 30 * math.sin(mt + j)
                    poly(ctx, [(xx, y - 260), (xx + 90, y - 260), (xx + 110, y), (xx + 20, y)])
                    ctx.fill()
        # foam on the glass: soft smears with drips, sliding down; blasted off by the rinse
        foam_a = 0.5 * (1 - ramp(t, self.t_rinse + 0.1, self.t_rinse + 1.6))
        if foam_a > 0.01:
            fc = mixc(mixc("#e9c3d6", "#ff9a90", red), "#ffffff", rinse * 0.5)
            for (fx, fy, r, sp) in self.foam:
                yy = fy + mt * sp + (t - self.t_stop) * 1.5 * (self.t_stop <= t < self.t_rinse)
                if yy > 900:
                    continue
                al = foam_a * (0.45 + 0.35 * math.sin(fx)) * (0.6 + 0.4 * dim)
                ctx.save()
                ctx.translate(fx, yy)
                ctx.scale(1.0, 0.55)
                ctx.set_source(rgrad(0, 0, 0, r * 1.6, [(0, fc, al), (0.55, fc, al * 0.55), (1, fc, 0)]))
                ctx.arc(0, 0, r * 1.6, 0, TAU)
                ctx.fill()
                ctx.restore()
                setc(ctx, fc, al * 0.5)
                ctx.set_line_width(max(2, r * 0.12))
                ctx.move_to(fx + r * 0.2, yy + r * 0.3)
                ctx.line_to(fx + r * 0.25, yy + r * 0.3 + sp * 9)
                ctx.stroke()
        # rinse: bright spray streaks
        if rinse > 0.01:
            rng = np.random.default_rng(int(t * 30))
            for _ in range(70):
                x0 = rng.uniform(80, 1000)
                y0 = rng.uniform(280, 860)
                setc(ctx, "#eaf6ff", rinse * rng.uniform(0.15, 0.6))
                ctx.set_line_width(rng.uniform(2, 6))
                ctx.move_to(x0, y0)
                ctx.line_to(x0 + rng.uniform(-60, 60), y0 + rng.uniform(60, 180))
                ctx.stroke()
            glow(ctx, 540, 560, 700, "#dff1ff", 0.25 * rinse)
        # after: dripping, dim blue, quiet
        if after > 0:
            setc(ctx, "#000000", 0.25 * after)
            ctx.paint()
        ctx.restore()
        # ---------------- the roof bowing in over the top of the windshield
        bow = 70 * cover
        if bow > 0.5:
            ctx.move_to(60, 300)
            ctx.curve_to(300, 300 + bow * 1.1, 780, 300 + bow * 1.1, 1020, 300)
            ctx.line_to(1020, 0)
            ctx.line_to(60, 0)
            ctx.close_path()
            ctx.set_source(vgrad(ctx, 0, 200, 0, 300 + bow, [(0, "#16171a", 1), (1, "#0b0b0d", 1)]))
            ctx.fill()
            setc(ctx, "#000000", 0.7)
            ctx.set_line_width(4)
            ctx.move_to(120, 302)
            ctx.curve_to(320, 300 + bow * 1.08, 760, 300 + bow * 1.08, 960, 302)
            ctx.stroke()
        # sunroof edge at the top of the frame: light through it, then blocked
        ctx.save()
        rrect(ctx, 290, -40, 500, 140, 20)
        ctx.clip()
        setc(ctx, light, 0.75 * dim)
        ctx.paint()
        glow(ctx, 540, 40, 260, light, 0.5 * dim)
        if cover > 0:
            setc(ctx, "#000000", 0.96 * cover)
            oval(ctx, 540, 30, 230, 90)
            ctx.fill()
            oval(ctx, 470, 92, 70, 40)
            ctx.fill()
        ctx.restore()
        setc(ctx, "#050506")
        ctx.set_line_width(14)
        rrect(ctx, 290, -40, 500, 140, 20)
        ctx.stroke()
        # ---------------- red light patch through the sunroof onto the lap, with its shadow
        patch = red * (1 - ramp(t, self.t_rinse, self.t_rinse + 0.4))
        if patch > 0.01:
            quad = [(360, 1300), (740, 1300), (820, 1700), (300, 1700)]
            for g in range(5):
                gg = 14 * (4 - g)
                poly(ctx, [(quad[0][0] - gg, quad[0][1] - gg), (quad[1][0] + gg, quad[1][1] - gg),
                           (quad[2][0] + gg, quad[2][1] + gg), (quad[3][0] - gg, quad[3][1] + gg)])
                setc(ctx, "#ff2a22", 0.09 * patch)
                ctx.fill()
            sh = ramp(t, self.t_creak + 0.5, self.t_shadow + 0.2)
            turn = ramp(t, self.t_head, self.t_head + 0.9)
            if sh > 0:
                ctx.save()
                poly(ctx, [(330, 1280), (770, 1280), (850, 1720), (270, 1720)])
                ctx.clip()
                sx = 555
                for blur, al in ((10, 0.35), (0, 0.9)):
                    a_ = al * sh
                    setc(ctx, "#060000", a_)
                    # shoulders spilling in from the top of the patch
                    ctx.move_to(395 - blur, 1280)
                    ctx.line_to(715 + blur, 1280)
                    ctx.curve_to(735 + blur, 1330, 715 + blur, 1385 + blur, 650, 1398 + blur)
                    ctx.line_to(460, 1398 + blur)
                    ctx.curve_to(395 - blur, 1385 + blur, 375 - blur, 1330, 395 - blur, 1280)
                    ctx.close_path()
                    ctx.fill()
                    # neck
                    ctx.rectangle(sx - 42 - blur, 1380, 84 + 2 * blur, 70)
                    ctx.fill()
                    # head, turning toward the viewer
                    ctx.save()
                    ctx.translate(sx + 20 * turn, 1500)
                    ctx.rotate(math.radians(-18 * turn))
                    oval(ctx, 0, 0, 74 - 10 * turn + blur, 92 + blur)
                    ctx.fill()
                    ctx.restore()
                    # long fingers reaching down at both edges
                    for s_ in (-1, 1):
                        for j in range(4):
                            x0 = sx + s_ * (225 + j * 24)
                            limb(ctx, [(x0, 1290), (x0 + s_ * 12, 1400 + j * 26 + (10 if j == 1 else 0))],
                                 12 + blur, "#060000", a_)
                ctx.restore()


class MinivanDrift(Scene):
    """Back on the highway, from the driver's seat. In the mirror the car wash shrinks
    away with a minivan pulling in. Later the minivan passes in the left lane, riding
    low on the left with a hump on its roof, kids asleep in the back, and drifts left."""
    has_dynamic = True
    fog = 0.15
    push = 0.10
    focus = (0.5, 0.45)
    WS = [(120, 300), (960, 300), (1050, 870), (30, 870)]
    VP = (560, 585)
    F = 520.0

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        lines = timing["lines"]
        L = lambda i: lines[min(i, len(lines) - 1)]["start"] if lines else 0.0
        self.t_van = self.word_time("minivan", default=L(1))
        self.t_money = self.word_time("money", default=L(2))
        self.t_pass = self.word_time("passes", default=L(3))
        self.t_low = self.word_time("low", default=self.t_pass + 1)
        self.t_drift = self.word_time("drifting", default=L(4))
        self.t_left = self.word_time("left", line=min(4, len(lines) - 1), default=self.t_drift + 1)
        self.stars = [(self.rng.uniform(120, 960), self.rng.uniform(305, 560), self.rng.uniform(0.8, 2.0),
                       self.rng.uniform(0.15, 0.55)) for _ in range(40)]

    def pr(self, X, Y, Z):
        return (self.VP[0] + self.F * X / Z, self.VP[1] + self.F * Y / Z)

    def static(self, ctx):
        W, H = self.W, self.H
        fill_bg(ctx, W, H, "#030304")
        ctx.set_source(vgrad(ctx, 0, 0, 0, 300, [(0, "#0a0a0c", 1), (1, "#17181b", 1)]))
        ctx.rectangle(0, 0, W, 302)
        ctx.fill()
        setc(ctx, "#060607")
        poly(ctx, [(0, 260), (130, 290), (40, 880), (0, 880)])
        ctx.fill()
        poly(ctx, [(W, 260), (950, 290), (1040, 880), (W, 880)])
        ctx.fill()
        ctx.move_to(0, 870)
        ctx.curve_to(300, 850, 780, 850, W, 870)
        ctx.line_to(W, H)
        ctx.line_to(0, H)
        ctx.close_path()
        ctx.set_source(vgrad(ctx, 0, 850, 0, 1300, [(0, "#0d0e11", 1), (1, "#040405", 1)]))
        ctx.fill()
        glow(ctx, 300, 960, 120, "#6fb2ff", 0.14)
        setc(ctx, "#0b1420")
        rrect(ctx, 210, 920, 180, 70, 30)
        ctx.fill()
        # wheel and hands
        setc(ctx, "#020202")
        ctx.set_line_width(46)
        ctx.arc(540, 1290, 330, math.radians(195), math.radians(345))
        ctx.stroke()
        ctx.rectangle(500, 1080, 80, 150)
        ctx.fill()
        for s in (-1, 1):
            hx, hy = 540 + s * 300, 1150
            oval(ctx, hx, hy, 62, 48)
            ctx.fill()
            ctx.move_to(hx + s * 30, hy + 20)
            ctx.line_to(hx + s * 150, 1500)
            ctx.line_to(hx + s * 40, 1520)
            ctx.line_to(hx - s * 40, hy + 30)
            ctx.close_path()
            ctx.fill()
        setc(ctx, "#09090b")
        ctx.rectangle(0, 1560, W, H - 1560)
        ctx.fill()

    def van(self, ctx, X, Z, tilt, t):
        w = self.F * 2.1 / Z
        hgt = self.F * 2.0 / Z
        cx, base = self.pr(X, 1.25, Z)
        ctx.save()
        ctx.translate(cx, base)
        ctx.rotate(math.radians(tilt))
        s = w / 2.1
        glow(ctx, -0.8 * s, -0.75 * s, 0.9 * s, "#ff2018", 0.22)
        glow(ctx, 0.8 * s, -0.75 * s, 0.9 * s, "#ff2018", 0.22)
        setc(ctx, "#0b0c0e")
        rrect(ctx, -w / 2, -hgt * 0.55, w, hgt * 0.5, 0.14 * s)
        ctx.fill()
        poly(ctx, [(-w / 2 + 0.03 * s, -hgt * 0.5), (-w / 2 + 0.16 * s, -hgt * 0.95),
                   (w / 2 - 0.16 * s, -hgt * 0.95), (w / 2 - 0.03 * s, -hgt * 0.5)])
        ctx.fill()
        # rear window with two small sleeping heads
        poly(ctx, [(-w / 2 + 0.16 * s, -hgt * 0.56), (-w / 2 + 0.26 * s, -hgt * 0.88),
                   (w / 2 - 0.26 * s, -hgt * 0.88), (w / 2 - 0.16 * s, -hgt * 0.56)])
        setc(ctx, "#1a1d24")
        ctx.fill()
        glow(ctx, 0, -hgt * 0.7, 0.5 * s, "#5a6b86", 0.18)
        setc(ctx, "#07080a")
        for hx, ang in ((-0.33, 25), (0.3, -20)):
            ctx.save()
            ctx.translate(hx * s, -hgt * 0.6)
            ctx.rotate(math.radians(ang))
            oval(ctx, 0, 0, 0.12 * s, 0.14 * s)
            ctx.fill()
            ctx.restore()
        # tall taillights
        setc(ctx, "#ff2b25")
        for sd in (-1, 1):
            rrect(ctx, sd * (w / 2 - 0.05 * s) - (0.14 * s if sd > 0 else 0), -hgt * 0.62, 0.14 * s, 0.34 * hgt, 0.04 * s)
            ctx.fill()
        setc(ctx, "#2b2b29")
        rrect(ctx, -0.22 * s, -hgt * 0.28, 0.44 * s, 0.12 * hgt, 0.02 * s)
        ctx.fill()
        setc(ctx, "#030303")
        rrect(ctx, -w / 2 + 0.06 * s, -0.1 * s, 0.32 * s, 0.13 * s, 0.03 * s)
        rrect(ctx, w / 2 - 0.38 * s, -0.1 * s, 0.32 * s, 0.13 * s, 0.03 * s)
        ctx.fill()
        # the rider on its roof, against the glow of the van's own headlights ahead
        glow(ctx, 0, -hgt * 1.02, 1.2 * s, "#cfc7a8", 0.14)
        roof_rider(ctx, -0.1 * s, -hgt * 0.95, 1.55 * s, "#000000", 1.0, lift=0.02 * s * math.sin(t))
        ctx.restore()

    def dynamic(self, ctx, t):
        W, H = self.W, self.H
        ctx.save()
        poly(ctx, self.WS)
        ctx.clip()
        ctx.set_source(vgrad(ctx, 0, 300, 0, self.VP[1], [(0, "#02030a", 1), (1, "#101726", 1)]))
        ctx.paint()
        for x, y, r, a in self.stars:
            setc(ctx, "#cfd8e6", a)
            ctx.arc(x, y, r, 0, TAU)
            ctx.fill()
        setc(ctx, "#050608")
        ctx.rectangle(0, self.VP[1] - 4, W, 600)
        ctx.fill()
        # road
        poly(ctx, [self.pr(-4.6, 1.25, 0.6), self.pr(1.8, 1.25, 0.6), self.pr(1.8, 1.25, 300), self.pr(-4.6, 1.25, 300)])
        setc(ctx, "#121316")
        ctx.fill()
        ctx.save()
        ctx.translate(560, 740)
        ctx.scale(1, 0.4)
        glow(ctx, 0, 0, 440, "#cfc7a8", 0.26)
        ctx.restore()
        for X in (-4.3, 1.5):
            p0, p1 = self.pr(X, 1.25, 0.6), self.pr(X, 1.25, 300)
            setc(ctx, "#bdb9a8", 0.4)
            ctx.set_line_width(4)
            ctx.move_to(*p0)
            ctx.line_to(*p1)
            ctx.stroke()
        for i in range(14):
            z0 = ((i * 0.9 - t * 3.0) % 12.6) + 0.6
            p0, p1 = self.pr(-1.42, 1.25, z0), self.pr(-1.42, 1.25, z0 + 0.45)
            q0, q1 = self.pr(-1.3, 1.25, z0), self.pr(-1.3, 1.25, z0 + 0.45)
            poly(ctx, [p0, q0, q1, p1])
            setc(ctx, "#e8e4d4", min(0.8, 1.2 / z0 + 0.15))
            ctx.fill()
        # the minivan: passes in the left lane, settles ahead, then drifts left
        if t > self.t_pass - 0.6:
            u = ramp(t, self.t_pass - 0.6, self.t_pass + 2.6)
            Z = 0.8 + 4.6 * u + 0.6 * ramp(t, self.t_drift, self.t_left + 1.5)
            X = -2.7 - 1.8 * ramp(t, self.t_drift - 0.3, self.t_left + 1.2) + 0.06 * math.sin(t * 0.8)
            tilt = -2.0 - 2.5 * ramp(t, self.t_low - 0.2, self.t_low + 0.8) - 2.0 * ramp(t, self.t_drift, self.t_left)
            self.van(ctx, X, Z, tilt, t)
        ctx.restore()
        # rear-view mirror: the car wash shrinking behind, the minivan pulling in
        mx, my, mw, mh = 290, 312, 500, 190
        setc(ctx, "#050506")
        ctx.rectangle(mx + mw / 2 - 9, 290, 18, 40)
        ctx.fill()
        rrect(ctx, mx - 10, my - 10, mw + 20, mh + 20, 30)
        ctx.fill()
        ctx.save()
        rrect(ctx, mx, my, mw, mh, 24)
        ctx.clip()
        ctx.set_source(vgrad(ctx, 0, my, 0, my + mh, [(0, "#05070d", 1), (0.6, "#0b0f18", 1), (1, "#050506", 1)]))
        ctx.paint()
        recede = 1.0 - 0.55 * ramp(t, 0.0, self.t_pass - 0.5)
        gone = 1 - ramp(t, self.t_pass - 1.8, self.t_pass - 0.9)
        cx, cy = mx + mw * 0.5, my + mh * 0.62
        s = 2.3 * recede
        if gone > 0:
            setc(ctx, "#dedcd2", 0.8 * gone)
            ctx.rectangle(cx - 70 * s, cy - 38 * s, 140 * s, 9 * s)
            ctx.fill()
            glow(ctx, cx, cy - 26 * s, 70 * s, "#fffbe6", 0.25 * gone)
            setc(ctx, "#2f7fd6", 0.9 * gone)
            ctx.rectangle(cx + 30 * s, cy - 20 * s, 34 * s, 26 * s)
            ctx.fill()
            glow(ctx, cx + 47 * s, cy - 8 * s, 50 * s, "#3a8cff", 0.35 * gone)
            if t > self.t_van:
                k = ramp(t, self.t_van, self.t_van + 1.5)
                vx = cx + (-10 + 40 * k) * s
                for dx in (-6, 6):
                    glow(ctx, vx + dx * s, cy + 2 * s, 12 * s, "#fff6d8", 0.95 * gone)
                    setc(ctx, "#fffbe8", 0.9 * gone)
                    ctx.arc(vx + dx * s, cy + 2 * s, 2.2 * s, 0, TAU)
                    ctx.fill()
            if t > self.t_money:
                setc(ctx, "#000000", 0.9 * gone)
                ctx.rectangle(cx + 6 * s, cy - 16 * s, 5 * s, 18 * s)
                ctx.arc(cx + 8.5 * s, cy - 19 * s, 3.5 * s, 0, TAU)
                ctx.fill()
        # headlights coming up fast behind, just before it passes
        hk = ramp(t, self.t_pass - 1.8, self.t_pass - 0.8) * (1 - ramp(t, self.t_pass - 0.3, self.t_pass))
        if hk > 0:
            for dx in (-40, 40):
                glow(ctx, mx + mw * 0.32 + dx, my + mh * 0.6, 60 + 40 * hk, "#fff6d8", 0.7 * hk)
        ctx.restore()
        # passing headlight sweep through the cabin
        sweep = ramp(t, self.t_pass - 0.8, self.t_pass) * (1 - ramp(t, self.t_pass + 0.1, self.t_pass + 1.0))
        if sweep > 0:
            glow(ctx, 120, 1200, 700, "#fff1cc", 0.12 * sweep)



# ----------------------------------------------------------------- File 012 scenes (the birthday door)
STAMP = "#ff8a2a"

PHOTO_SPECS = {
    1: {"wall": "#c9b48c", "door_x": 0.60, "open": 0.06, "stamp": "12 29 '97", "cloth": "#d8c8a4"},
    10: {"wall": "#98ad9e", "door_x": 0.10, "open": 0.32, "stamp": "12 29 '06", "cloth": "#b5463c"},
    20: {"wall": "#b29cae", "door_x": 0.58, "open": 0.50, "stamp": "12 29 '16", "cloth": "#5d6e8a",
         "fingers": True},
    29: {"wall": "#a4abb8", "door_x": 0.27, "open": 1.0, "stamp": "12 29 '25", "cloth": "#d9d3c6",
         "figure": True},
}


def photo_door(ctx, x, y, w, h, k, fingers=False, figure=False, hinge_left=True):
    """A plain white interior door seen in a flash photo, swung open by k (0..1) into a dark room."""
    t = w * 0.085
    setc(ctx, "#e2dccf")
    ctx.rectangle(x - t, y - t, w + 2 * t, h + t * 2)
    ctx.fill()
    setc(ctx, "#b9b2a4", 0.6)
    ctx.set_line_width(max(1.5, w * 0.012))
    ctx.rectangle(x - t * 0.45, y - t * 0.45, w + t * 0.9, h + t * 2)
    ctx.stroke()
    # the room beyond: a little flash spill near the top, black lower down
    if figure:
        stops = [(0, "#6a6157", 1), (0.5, "#3c372f", 1), (1, "#1c1916", 1)]
    else:
        stops = [(0, "#2b2620", 1), (0.45, "#14110e", 1), (1, "#070605", 1)]
    ctx.set_source(vgrad(ctx, 0, y, 0, y + h, stops))
    ctx.rectangle(x, y, w, h)
    ctx.fill()
    if figure:
        thing_in_doorway(ctx, x, y, w, h)
    sw = w * (1 - 0.9 * k)
    persp = h * 0.04 * k
    if hinge_left:
        xh, xf = x, x + sw
    else:
        xh, xf = x + w, x + w - sw
    shade = mixc("#f1ede4", "#a9a397", 0.55 * k)
    setc(ctx, shade)
    ctx.move_to(xh, y)
    ctx.line_to(xf, y + persp)
    ctx.line_to(xf, y + h - persp * 0.5)
    ctx.line_to(xh, y + h)
    ctx.close_path()
    ctx.fill()
    if sw > w * 0.2:
        # two recessed panels
        setc(ctx, "#000000", 0.08)
        ctx.set_line_width(max(1.5, w * 0.014))
        for (a0, a1) in ((0.08, 0.42), (0.52, 0.92)):
            ctx.move_to(xh + (xf - xh) * 0.18, y + h * a0 + persp * 0.3)
            ctx.line_to(xh + (xf - xh) * 0.82, y + h * a0 + persp * 0.8)
            ctx.line_to(xh + (xf - xh) * 0.82, y + h * a1 - persp * 0.4)
            ctx.line_to(xh + (xf - xh) * 0.18, y + h * a1 - persp * 0.1)
            ctx.close_path()
            ctx.stroke()
        # brass knob near the free edge
        kx = xf + (xh - xf) * 0.12
        ky = y + h * 0.52
        kr = w * 0.045
        glow(ctx, kx, ky, kr * 2.2, "#ffd27a", 0.25)
        ctx.set_source(rgrad(kx - kr * 0.3, ky - kr * 0.3, 0, kr * 1.3, [(0, "#ffe7a6", 1), (1, "#9c6a1e", 1)]))
        ctx.arc(kx, ky, kr, 0, TAU)
        ctx.fill()
    if fingers:
        edge_fingers(ctx, xf, y + h * 0.33, w, 1 if hinge_left else -1)


def edge_fingers(ctx, xf, y0, w, d):
    """Four long fingers reaching out of the dark gap and curling around the door's free edge.
    d = +1 when the gap is to the right of the edge."""
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    sp = w * 0.1
    for i in range(4):
        yy = y0 + i * sp + (i == 3) * sp * 0.15
        ln = w * (0.30 + 0.06 * (1.5 - abs(i - 1.5)))
        lw = w * (0.05 if i < 3 else 0.042)
        setc(ctx, "#0b0908")
        ctx.set_line_width(lw)
        # from the gap, over the edge, down the face of the door with two bends
        ctx.move_to(xf + d * w * 0.07, yy - sp * 0.2)
        ctx.curve_to(xf + d * w * 0.01, yy - sp * 0.5, xf - d * ln * 0.25, yy - sp * 0.55, xf - d * ln * 0.5, yy - sp * 0.15)
        ctx.curve_to(xf - d * ln * 0.72, yy + sp * 0.15, xf - d * ln * 0.86, yy + sp * 0.35, xf - d * ln * 0.9, yy + sp * 0.75)
        ctx.stroke()
        # pointed tip
        ctx.set_line_width(lw * 0.55)
        ctx.move_to(xf - d * ln * 0.9, yy + sp * 0.7)
        ctx.line_to(xf - d * ln * 0.88, yy + sp * 1.0)
        ctx.stroke()
        # knuckle shadows on the white paint
        setc(ctx, "#000000", 0.12)
        ctx.arc(xf - d * ln * 0.5, yy - sp * 0.05, lw * 0.9, 0, TAU)
        ctx.fill()


def thing_in_doorway(ctx, x, y, w, h):
    """Something too tall for the frame: shoulders hidden above the header, a long neck bent
    forward and to the left so its head hangs into the doorway, tilted down."""
    col = "#000000"
    setc(ctx, col)
    # narrow torso and long legs on the right side of the doorway
    ctx.move_to(x + w * 0.46, y - 2)
    ctx.line_to(x + w * 0.99, y - 2)
    ctx.curve_to(x + w * 0.95, y + h * 0.25, x + w * 0.90, y + h * 0.40, x + w * 0.88, y + h * 0.56)
    ctx.line_to(x + w * 0.86, y + h * 1.01)
    ctx.line_to(x + w * 0.76, y + h * 1.01)
    ctx.line_to(x + w * 0.73, y + h * 0.62)
    ctx.line_to(x + w * 0.70, y + h * 1.01)
    ctx.line_to(x + w * 0.60, y + h * 1.01)
    ctx.line_to(x + w * 0.58, y + h * 0.56)
    ctx.curve_to(x + w * 0.55, y + h * 0.36, x + w * 0.50, y + h * 0.2, x + w * 0.46, y - 2)
    ctx.close_path()
    ctx.fill()
    # long neck bending forward and left out from under the header
    limb(ctx, [(x + w * 0.62, y - h * 0.02), (x + w * 0.60, y + h * 0.05), (x + w * 0.46, y + h * 0.07),
               (x + w * 0.33, y + h * 0.115)], w * 0.12, col)
    hx, hy = x + w * 0.27, y + h * 0.155
    ctx.save()
    ctx.translate(hx, hy)
    ctx.rotate(math.radians(38))
    oval(ctx, 0, 0, w * 0.125, w * 0.17)
    ctx.restore()
    ctx.fill()
    # near arm hanging far too low, past its own knees
    limb(ctx, [(x + w * 0.52, y + h * 0.04), (x + w * 0.47, y + h * 0.35), (x + w * 0.49, y + h * 0.62),
               (x + w * 0.47, y + h * 0.86)], w * 0.06, col)
    for i in range(3):
        limb(ctx, [(x + w * 0.47, y + h * 0.85), (x + w * (0.44 + i * 0.025), y + h * 0.92),
                   (x + w * (0.45 + i * 0.03), y + h * 0.95)], w * 0.02, col)
    # far arm along the jamb, fingers hooked around it
    limb(ctx, [(x + w * 0.93, y + h * 0.05), (x + w * 0.98, y + h * 0.34), (x + w * 0.96, y + h * 0.58),
               (x + w * 0.99, y + h * 0.80)], w * 0.06, col)
    for i in range(4):
        limb(ctx, [(x + w * 0.99, y + h * (0.78 + i * 0.018)), (x + w * 1.07, y + h * (0.79 + i * 0.02)),
                   (x + w * 1.09, y + h * (0.82 + i * 0.022))], w * 0.022, "#0c0a09")
    # the faintest rim of flash along the crown and the back of the neck
    setc(ctx, "#9b9283", 0.45)
    ctx.set_line_width(max(1.5, w * 0.01))
    ctx.save()
    ctx.translate(hx, hy)
    ctx.rotate(math.radians(38))
    ctx.scale(w * 0.13, w * 0.175)
    ctx.arc(0, 0, 1, math.radians(195), math.radians(330))
    ctx.restore()
    ctx.stroke()


def number_candle(ctx, cx, base, s, digit, col):
    ctx.select_font_face("Anton")
    ctx.set_font_size(s)
    e = extents(ctx, digit)
    x = cx - e.width / 2 - e.x_bearing
    ctx.move_to(x, base)
    ctx.text_path(digit)
    setc(ctx, col)
    ctx.fill_preserve()
    setc(ctx, "#000000", 0.25)
    ctx.set_line_width(max(1.0, s * 0.03))
    ctx.stroke()
    top = base + e.y_bearing
    setc(ctx, "#2a2a2a")
    ctx.rectangle(cx - s * 0.012, top - s * 0.08, s * 0.024, s * 0.08)
    ctx.fill()
    fy = top - s * 0.16
    glow(ctx, cx, fy, s * 0.55, "#ffb347", 0.35)
    setc(ctx, "#ffe2a0")
    ctx.move_to(cx, fy - s * 0.1)
    ctx.curve_to(cx + s * 0.06, fy, cx + s * 0.04, fy + s * 0.07, cx, fy + s * 0.08)
    ctx.curve_to(cx - s * 0.04, fy + s * 0.07, cx - s * 0.06, fy, cx, fy - s * 0.1)
    ctx.fill()


def birthday_photo(ctx, x, y, iw, ih, age, door=True):
    """The picture inside a print: a flash photo of the narrator at a birthday, the door behind."""
    sp = PHOTO_SPECS.get(age, {"wall": "#c7b79a", "door_x": 0.5, "open": 0, "stamp": "12 29 '26",
                                "cloth": "#cfc4ae"})
    wall = sp["wall"]
    ctx.save()
    ctx.rectangle(x, y, iw, ih)
    ctx.clip()
    ctx.set_source(rgrad(x + iw * 0.45, y + ih * 0.5, 0, iw * 1.05,
                         [(0, mixc(wall, "#fff6e6", 0.35), 1), (0.6, wall, 1), (1, mixc(wall, "#000000", 0.55), 1)]))
    ctx.rectangle(x, y, iw, ih)
    ctx.fill()
    # baseboard line
    setc(ctx, "#000000", 0.12)
    ctx.rectangle(x, y + ih * 0.8, iw, ih * 0.02)
    ctx.fill()
    if door:
        dw, dh = iw * (0.34 if age == 29 else 0.30), ih * (0.80 if age == 29 else 0.74)
        dx = x + iw * sp["door_x"]
        dy = y + ih * (0.05 if age == 29 else 0.08)
        photo_door(ctx, dx, dy, dw, dh, sp["open"], sp.get("fingers", False), sp.get("figure", False),
                   hinge_left=(sp["door_x"] > 0.3))
    # the narrator
    cx = x + iw * (0.40 if age != 10 else 0.62)
    if age == 1:
        fh, top = ih * 0.27, ih * 0.44
    elif age == 10:
        fh, top = ih * 0.37, ih * 0.31
    else:
        fh, top = ih * 0.46, ih * 0.24
    info = figure(ctx, cx, y + top, fh, "#0e0c0b", thin=1.0 if age > 1 else 1.15)
    hx, hy, hrx, hry = info["head"]
    if age in (1, 10):
        # paper party hat
        setc(ctx, "#e0457b" if age == 1 else "#3f8fd8")
        ctx.move_to(hx - hrx * 0.75, hy - hry * 0.7)
        ctx.line_to(hx + hrx * 0.1, hy - hry * 2.4)
        ctx.line_to(hx + hrx * 0.85, hy - hry * 0.65)
        ctx.close_path()
        ctx.fill()
        setc(ctx, "#ffe36e")
        ctx.arc(hx + hrx * 0.1, hy - hry * 2.4, hrx * 0.22, 0, TAU)
        ctx.fill()
    # table edge and cake
    ty = y + ih * 0.79
    setc(ctx, sp["cloth"])
    ctx.rectangle(x, ty, iw, ih - (ty - y))
    ctx.fill()
    setc(ctx, "#000000", 0.18)
    ctx.rectangle(x, ty, iw, ih * 0.015)
    ctx.fill()
    if age != 30:
        cw, ch = iw * 0.26, ih * 0.09
        kx = cx
        setc(ctx, "#f4eee6")
        rrect(ctx, kx - cw / 2, ty - ch * 0.75, cw, ch, ch * 0.2)
        ctx.fill()
        setc(ctx, "#e98aa6")
        ctx.rectangle(kx - cw / 2, ty - ch * 0.75 + ch * 0.22, cw, ch * 0.12)
        ctx.fill()
        digits = str(age)
        cs = ih * 0.085
        for j, dg in enumerate(digits):
            off = (j - (len(digits) - 1) / 2) * cs * 0.62
            number_candle(ctx, kx + off, ty - ch * 0.72, cs, dg, "#ffd1dc" if j == 0 else "#bfe3ff")
    # flash falloff and a warm cast
    ctx.set_source(rgrad(x + iw * 0.45, y + ih * 0.48, iw * 0.25, iw * 0.95,
                         [(0, "#000000", 0), (1, "#000000", 0.45)]))
    ctx.rectangle(x, y, iw, ih)
    ctx.fill()
    setc(ctx, "#ffb060", 0.06)
    ctx.rectangle(x, y, iw, ih)
    ctx.fill()
    # date stamp
    ctx.select_font_face("Anonymous Pro", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(ih * 0.05)
    e = extents(ctx, sp["stamp"])
    sx, sy = x + iw * 0.95 - e.x_advance, y + ih * 0.95
    setc(ctx, STAMP, 0.25)
    ctx.set_line_width(ih * 0.008)
    ctx.move_to(sx, sy)
    ctx.text_path(sp["stamp"])
    ctx.stroke()
    setc(ctx, STAMP, 0.92)
    ctx.move_to(sx, sy)
    ctx.show_text(sp["stamp"])
    ctx.restore()


def print_card(ctx, x, y, pw, age, img_h=None, door=True):
    """A whole print: off-white border, thicker at the bottom, with a soft shadow. Returns the image rect."""
    b = pw * 0.045
    iw = pw - 2 * b
    ih = img_h if img_h is not None else iw
    ph = ih + b + b * 3.6
    setc(ctx, "#000000", 0.35)
    rrect(ctx, x + b * 0.5, y + b * 0.7, pw, ph, b * 0.25)
    ctx.fill()
    ctx.set_source(vgrad(ctx, 0, y, 0, y + ph, [(0, "#eee8db", 1), (1, "#d8cfbd", 1)]))
    rrect(ctx, x, y, pw, ph, b * 0.25)
    ctx.fill()
    birthday_photo(ctx, x + b, y + b, iw, ih, age, door)
    setc(ctx, "#000000", 0.25)
    ctx.set_line_width(1.5)
    ctx.rectangle(x + b, y + b, iw, ih)
    ctx.stroke()
    return (x + b, y + b, iw, ih, ph)


def card_surface(pw, age, img_h=None, door=True, scale=1.0):
    b = pw * 0.045
    iw = pw - 2 * b
    ih = img_h if img_h is not None else iw
    ph = ih + b + b * 3.6
    sw, sh = int((pw + b * 2) * scale), int((ph + b * 2) * scale)
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, sw, sh)
    c = cairo.Context(surf)
    c.scale(scale, scale)
    print_card(c, 0, 0, pw, age, img_h, door)
    surf.flush()
    return surf, pw, ph


def wood_table(ctx, W, H, rng, base="#24170e", light=(540, 760), lr=1000):
    fill_bg(ctx, W, H, base)
    for i in range(70):
        yy = rng.uniform(-50, H + 50)
        setc(ctx, "#000000" if rng.random() < 0.6 else "#4a3220", rng.uniform(0.05, 0.16))
        ctx.set_line_width(rng.uniform(1.5, 6))
        ctx.move_to(-20, yy)
        x = -20
        while x < W + 40:
            x += 120
            ctx.line_to(x, yy + rng.uniform(-6, 6) + 14 * math.sin(x * 0.004 + i))
        ctx.stroke()
    glow(ctx, light[0], light[1], lr, "#ffc27a", 0.30)


class AlbumTable(Scene):
    """Overhead at Mom's kitchen table at 3 AM: an open photo album under one hanging lamp.
    Opens tight on a single print (the door behind a small birthday kid), then pulls back."""
    has_dynamic = True
    fog = 0.12
    grain = 1.0
    vignette = 0.85

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        wood_table(ctx, W, H, rng)
        # mug and glasses at the edges of the light
        setc(ctx, "#000000", 0.45)
        ctx.arc(905, 1395, 92, 0, TAU)
        ctx.fill()
        setc(ctx, "#d9d0c0")
        ctx.arc(895, 1385, 84, 0, TAU)
        ctx.fill()
        setc(ctx, "#2a160b")
        ctx.arc(895, 1385, 66, 0, TAU)
        ctx.fill()
        setc(ctx, "#d9d0c0")
        ctx.set_line_width(22)
        ctx.arc(985, 1385, 34, math.radians(-70), math.radians(70))
        ctx.stroke()
        setc(ctx, "#0b0806", 0.9)
        ctx.set_line_width(7)
        for gx in (150, 290):
            ctx.arc(gx, 1420, 56, 0, TAU)
            ctx.stroke()
        ctx.move_to(206, 1418)
        ctx.curve_to(215, 1400, 225, 1400, 234, 1418)
        ctx.stroke()
        # the album
        ctx.save()
        ctx.translate(540, 760)
        ctx.rotate(math.radians(-3))
        setc(ctx, "#000000", 0.5)
        rrect(ctx, -455, -330, 930, 690, 18)
        ctx.fill()
        setc(ctx, "#3b1f1a")
        rrect(ctx, -460, -340, 920, 680, 18)
        ctx.fill()
        for side in (-1, 1):
            px = -440 if side < 0 else 8
            ctx.set_source(vgrad(ctx, px, 0, px + 432, 0,
                                 [(0, "#e6dcc8", 1), (1, "#d4c8b0", 1)] if side < 0 else
                                 [(0, "#d4c8b0", 1), (1, "#e6dcc8", 1)]))
            ctx.rectangle(px, -320, 432, 640)
            ctx.fill()
        ctx.set_source(vgrad(ctx, -40, 0, 40, 0, [(0, "#000000", 0), (0.5, "#000000", 0.35), (1, "#000000", 0)]))
        ctx.rectangle(-40, -320, 80, 640)
        ctx.fill()
        spots = [(-420, -300, 1, -2.0), (-418, 8, 10, 1.5), (30, -300, 20, 1.2), (28, 8, 29, -1.6)]
        self.card_pos = []
        for (px, py, age, rot) in spots:
            ctx.save()
            ctx.translate(px + 190, py + 145)
            ctx.rotate(math.radians(rot))
            print_card(ctx, -180, -140, 360, age, img_h=230)
            ctx.restore()
        # plastic sleeve sheen
        setc(ctx, "#ffffff", 0.05)
        ctx.move_to(-440, -320)
        ctx.line_to(-200, -320)
        ctx.line_to(-440, 120)
        ctx.close_path()
        ctx.fill()
        ctx.restore()

    def dynamic(self, ctx, t):
        # the hanging lamp sways a little
        dx = 18 * math.sin(t * 0.8)
        ctx.set_source(rgrad(540 + dx, 760, 380, 1150, [(0, "#000000", 0), (1, "#000000", 0.55)]))
        ctx.rectangle(0, 0, self.W, self.H)
        ctx.fill()

    def camera(self, t):
        # start tight on the bottom-left print (age 10, door on the left), then pull back
        k = smooth(min(1.0, t / 5.0))
        z = 2.35 + (1.08 - 2.35) * k
        z += 0.06 * smooth(max(0.0, (t - 5.0) / max(self.dur - 5.0, 0.1)))
        fx = 0.31 + (0.5 - 0.31) * k
        fy = 0.47 + (0.42 - 0.47) * k
        return z, fx, fy


class BirthdayPrints(Scene):
    """Close on the table: the prints for 1, 10 and 20 drop in one at a time, the door a little
    wider each year; the last one has fingers curled around its edge."""
    has_dynamic = True
    fog = 0.1
    vignette = 0.8

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        lines = timing["lines"]
        st = [ln["start"] for ln in lines] + [99, 99, 99, 99]
        self.t_in = [max(0.0, self.word_time("first", default=st[0]) - 0.25),
                     max(0.0, self.word_time("ten", default=st[1]) - 0.2),
                     max(0.0, self.word_time("twenty", default=st[2]) - 0.2)]
        self.t_push = self.word_time("fingers", default=st[2] + 1.0)
        self.cards = [card_surface(640, a, scale=1.0) for a in (1, 10, 20)]
        self.place = [(540, 720, -7.0), (540, 730, 5.5), (540, 735, -1.5)]

    def static(self, ctx):
        wood_table(ctx, self.W, self.H, self.rng, base="#21150d", light=(540, 720), lr=1100)

    def dynamic(self, ctx, t):
        for i, (surf, pw, ph) in enumerate(self.cards):
            k = ramp(t, self.t_in[i], self.t_in[i] + 0.4)
            if k <= 0:
                continue
            cx, cy, rot = self.place[i]
            s = 1.0 + 0.12 * (1 - k)
            ctx.save()
            ctx.translate(cx, cy - 60 * (1 - k))
            ctx.rotate(math.radians(rot + 6 * (1 - k)))
            ctx.scale(s, s)
            ctx.set_source_surface(surf, -pw / 2, -ph / 2)
            ctx.paint_with_alpha(k)
            ctx.restore()
            # older prints sink into the dark as the next lands
            nxt = self.t_in[i + 1] if i + 1 < 3 else 999
            d = ramp(t, nxt, nxt + 0.5) * 0.35
            if d > 0:
                ctx.save()
                ctx.translate(cx, cy)
                ctx.rotate(math.radians(rot))
                setc(ctx, "#000000", d)
                ctx.rectangle(-pw / 2, -ph / 2, pw, ph)
                ctx.fill()
                ctx.restore()

    def camera(self, t):
        base = 1.0 + 0.04 * smooth(t / max(self.dur, 0.1))
        k = ramp(t, self.t_push - 0.3, self.t_push + 2.2)
        # push toward the door's edge in the age-20 print (fingers)
        z = base + 0.85 * k
        fx = 0.5 + (0.62 - 0.5) * k
        fy = 0.5 + (0.325 - 0.5) * k
        return z, fx, fy


class DoorwayPhoto(Scene):
    """Last year's print, held close: the door all the way open and something too tall for the
    frame bending its head down toward the back of the narrator's head."""
    has_dynamic = False
    fog = 0.12
    flicker = 0.06
    vignette = 0.9

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        lines = timing["lines"]
        self.t_look = self.word_time("looking", line=min(2, len(lines) - 1),
                                     default=(lines[-1]["start"] if lines else 5))

    def static(self, ctx):
        W, H = self.W, self.H
        wood_table(ctx, W, H, self.rng, base="#1c120b", light=(540, 860), lr=1000)
        ctx.save()
        ctx.translate(540, 900)
        ctx.rotate(math.radians(1.2))
        self.img = print_card(ctx, -440, -610, 880, 29, img_h=1000)
        ctx.restore()

    def camera(self, t):
        k = smooth(t / max(self.dur, 0.1))
        z = 1.0 + 0.32 * k
        # drift from the whole print toward the head hanging in the doorway
        fx = 0.5 + (0.52 - 0.5) * k
        fy = 0.46 + (0.31 - 0.46) * k
        k2 = ramp(t, self.t_look, self.t_look + 2.5)
        z += 0.25 * k2
        fy += (0.38 - fy) * k2 * 0.6
        return z, fx, fy


class PhoneFlash(Scene):
    """Mom's phone, held in both her hands at the kitchen table: the camera, the flash, the photo
    with no door in it, then the zoom onto the narrator's shoulder and the hand resting there."""
    has_dynamic = True
    fog = 0.1
    vignette = 0.85
    PX, PY, PW, PH = 250, 330, 580, 1080   # phone body
    SX, SY, SW, SH = 272, 352, 536, 1036   # screen
    UP = 2.4                                # photo render scale (for the zoom)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        lines = timing["lines"]
        st = [ln["start"] for ln in lines] + [99] * 8
        self.t_flash = self.word_time("flash", default=st[2])
        self.t_zoom = self.word_time("zooms", default=st[5])
        self.t_hand = self.word_time("hand", default=st[6])
        self.t_sq = self.word_time("squeeze", default=st[6] + 3)
        self.live = self._photo(flash=False)
        self.shot = self._photo(flash=True)

    def _photo(self, flash):
        sw, sh, u = self.SW, self.SH, self.UP
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, int(sw * u), int(sh * u))
        c = cairo.Context(surf)
        c.scale(u, u)
        wall = "#c7b79a" if flash else "#4a4236"
        c.set_source(rgrad(sw * 0.5, sh * 0.42, 0, sw * 1.1,
                           [(0, mixc(wall, "#fff4e0", 0.4 if flash else 0.1), 1), (0.65, wall, 1),
                            (1, mixc(wall, "#000000", 0.6), 1)]))
        c.rectangle(0, 0, sw, sh)
        c.fill()
        # cabinet edge, a calendar and a light switch so it reads as Mom's kitchen: no door anywhere
        setc(c, "#000000", 0.18)
        c.rectangle(0, 0, sw * 0.16, sh * 0.62)
        c.fill()
        setc(c, "#efe8da" if flash else "#6b6356")
        c.rectangle(sw * 0.74, sh * 0.16, sw * 0.17, sh * 0.15)
        c.fill()
        setc(c, "#b23a3a" if flash else "#4b2a26")
        c.rectangle(sw * 0.74, sh * 0.16, sw * 0.17, sh * 0.035)
        c.fill()
        setc(c, "#000000", 0.25)
        for r in range(3):
            for q in range(4):
                c.rectangle(sw * (0.755 + q * 0.037), sh * (0.21 + r * 0.03), sw * 0.025, sh * 0.018)
                c.fill()
        setc(c, "#f2ede2" if flash else "#6e675b")
        rrect(c, sw * 0.08, sh * 0.40, sw * 0.06, sh * 0.06, 4)
        c.fill()
        # the narrator, thirty, no hat, no cake
        self.fig = figure(c, sw * 0.5, sh * 0.20, sh * 0.42, "#0e0c0b")
        # table edge
        setc(c, "#3a2a1d" if flash else "#1d150f")
        c.rectangle(0, sh * 0.86, sw, sh * 0.14)
        c.fill()
        if flash:
            c.set_source(rgrad(sw * 0.5, sh * 0.45, sw * 0.3, sw * 1.0, [(0, "#000000", 0), (1, "#000000", 0.4)]))
            c.rectangle(0, 0, sw, sh)
            c.fill()
        surf.flush()
        return surf

    def shoulder(self):
        hx, hy, hrx, hry = self.fig["head"]
        shy = self.fig["shoulder_y"]
        sw_body = 0.17 * self.SH * 0.42
        return self.SW * 0.5 + sw_body * 0.78, shy + 4

    def hand_on_shoulder(self, c, sq, a=1.0):
        """Long fingers coming over the top of the viewer-right shoulder from behind."""
        sx, sy = self.shoulder()
        c.set_line_cap(cairo.LINE_CAP_ROUND)
        c.set_line_join(cairo.LINE_JOIN_ROUND)
        n = 4
        for i in range(n):
            ox = sx - 34 + i * 20
            reach = 1.0 + 0.25 * sq
            pts = [(ox + 12, sy - 6), (ox + 6, sy - 26 - 3 * (i % 2)), (ox - 6, sy - 30 + 6 * sq),
                   (ox - 14 * reach, sy + 10 + 14 * sq)]
            for col, wdt in (("#6b6257", 10.5), ("#000000", 8.0)):
                setc(c, col, (0.55 if col != "#000000" else 1.0) * a)
                c.set_line_width(wdt)
                c.move_to(*pts[0])
                c.curve_to(*pts[1], *pts[2], *pts[3])
                c.stroke()
            # fingertip trailing down the front of the shoulder
            setc(c, "#000000", a)
            c.set_line_width(5.5)
            c.move_to(*pts[3])
            c.line_to(pts[3][0] - 3, pts[3][1] + 22 + 10 * sq)
            c.stroke()
        # back of the hand just visible behind the shoulder line
        setc(c, "#000000", a)
        oval(c, sx - 2, sy - 2, 40, 14)
        c.fill()

    def static(self, ctx):
        W, H = self.W, self.H
        wood_table(ctx, W, H, self.rng, base="#140d08", light=(540, 700), lr=950)
        setc(ctx, "#000000", 0.55)
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        glow(ctx, 540, 860, 760, "#7f8fb0", 0.10)

    def dynamic(self, ctx, t):
        W, H = self.W, self.H
        shake = 1.0 - 0.7 * ramp(t, self.t_flash, self.t_flash + 1.0)
        jx = shake * (3.0 * math.sin(t * 9.1) + 2.0 * math.sin(t * 15.7 + 1.0))
        jy = shake * (2.5 * math.sin(t * 8.3 + 2.0) + 1.5 * math.sin(t * 13.1))
        ctx.save()
        ctx.translate(jx, jy)
        PX, PY, PW, PH = self.PX, self.PY, self.PW, self.PH
        setc(ctx, "#000000", 0.5)
        rrect(ctx, PX + 10, PY + 16, PW, PH, 78)
        ctx.fill()
        setc(ctx, "#1b1c20")
        rrect(ctx, PX, PY, PW, PH, 78)
        ctx.fill()
        SX, SY, SW, SH = self.SX, self.SY, self.SW, self.SH
        ctx.save()
        rrect(ctx, SX, SY, SW, SH, 60)
        ctx.clip()
        shot = t >= self.t_flash + 0.08
        src = self.shot if shot else self.live
        z = 1.0
        fxp, fyp = SW * 0.5, SH * 0.5
        if shot:
            kz = ramp(t, self.t_zoom, self.t_zoom + 1.4)
            sx, sy = self.shoulder()
            z = 1.0 + 2.1 * kz
            fxp = SW * 0.5 + (sx - SW * 0.5) * kz
            fyp = SH * 0.5 + (sy - SH * 0.5) * kz
        ctx.translate(SX + SW / 2, SY + SH / 2)
        ctx.scale(z, z)
        ctx.translate(-fxp, -fyp)
        ctx.save()
        ctx.scale(1 / self.UP, 1 / self.UP)
        ctx.set_source_surface(src, 0, 0)
        ctx.paint()
        ctx.restore()
        if shot:
            ha = ramp(t, self.t_zoom + 0.7, self.t_zoom + 1.9)
            if ha > 0:
                self.hand_on_shoulder(ctx, ramp(t, self.t_sq, self.t_sq + 0.5), ha)
        ctx.restore()
        # camera UI on top of the screen
        if not shot:
            setc(ctx, "#ffffff", 0.9)
            ctx.set_line_width(6)
            ctx.arc(SX + SW / 2, SY + SH - 110, 46, 0, TAU)
            ctx.stroke()
            ctx.arc(SX + SW / 2, SY + SH - 110, 37, 0, TAU)
            ctx.fill()
            ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
            ctx.set_font_size(26)
            setc(ctx, "#f5c242")
            e = extents(ctx, "PHOTO")
            ctx.move_to(SX + SW / 2 - e.x_advance / 2, SY + SH - 190)
            ctx.show_text("PHOTO")
            setc(ctx, "#ffffff", 0.75)
            ctx.set_line_width(2)
            for gx in (1, 2):
                ctx.move_to(SX + SW * gx / 3, SY + 40)
                ctx.line_to(SX + SW * gx / 3, SY + SH - 240)
                ctx.move_to(SX, SY + 40 + (SH - 280) * gx / 3)
                ctx.line_to(SX + SW, SY + 40 + (SH - 280) * gx / 3)
            ctx.stroke()
        else:
            setc(ctx, "#000000", 0.55)
            ctx.rectangle(SX, SY, SW, 70)
            ctx.fill()
            ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
            ctx.set_font_size(26)
            setc(ctx, "#ffffff", 0.9)
            ctx.move_to(SX + 60, SY + 48)
            ctx.show_text("Today  12:07 AM")
        # Mom's hands around the phone
        for side in (-1, 1):
            ex = PX if side < 0 else PX + PW
            col = "#050403"
            # forearm down out of frame, as wide as the hand
            setc(ctx, col)
            ctx.move_to(ex - side * 118, PY + PH * 0.93)
            ctx.line_to(ex + side * 100, PY + PH * 0.91)
            ctx.line_to(ex + side * 150, H + 40)
            ctx.line_to(ex - side * 150, H + 40)
            ctx.close_path()
            ctx.fill()
            # palm cupping the bottom corner
            ctx.save()
            ctx.translate(ex - side * 10, PY + PH * 0.93)
            ctx.rotate(math.radians(side * 14))
            oval(ctx, 0, 0, 112, 120)
            ctx.restore()
            ctx.fill()
            # fingertips curling around the side of the phone from behind
            for j in range(3):
                fy = PY + PH * (0.60 + j * 0.07)
                oval(ctx, ex + side * 6, fy, 30, 27)
                ctx.fill()
            # thumb across the lower bezel
            limb(ctx, [(ex - side * 30, PY + PH * 0.88), (ex - side * 100, PY + PH * 0.86),
                       (ex - side * 150, PY + PH * 0.845)], 54, col)
        ctx.restore()
        # the flash itself
        f = ramp(t, self.t_flash - 0.02, self.t_flash + 0.04) * (1 - ramp(t, self.t_flash + 0.1, self.t_flash + 0.75))
        if f > 0:
            setc(ctx, "#ffffff", f)
            ctx.rectangle(0, 0, W, H)
            ctx.fill()

    def camera(self, t):
        base = 1.0 + 0.03 * smooth(t / max(self.dur, 0.1))
        k = ramp(t, self.t_zoom, self.t_zoom + 2.0)
        k2 = ramp(t, self.t_hand, self.t_hand + 3.0)
        z = base + 0.18 * k + 0.12 * k2
        return z, 0.5, 0.5 - 0.06 * k


# ================================================================ File 012: the ice rink
def rink_proj(cx, yh, f, hc, xcam=0.0, zoff=0.0):
    """Ground-plane projection (vertical lens shift): world X across, Z ahead (m), Y up."""
    def P(X, Z, Y=0.0):
        Z = max(Z - zoff, 0.08)
        return (cx + f * (X - xcam) / Z, yh + f * (hc - Y) / Z)
    return P


def plane_poly(ctx, P, pts):
    poly(ctx, [P(x, z) for x, z in pts])


def ice_hand(ctx, P, X, Z, ang, size, col="#0b141b", a=0.75, joints=3, finger=1.0,
             spread=1.0, halo=True, scale=1.0, bend=8.0):
    """A hand pressed flat against the underside of the ice, drawn on the ice plane.
    ang in degrees (0 = fingers point away from the camera); size = palm length (m)."""
    r = math.radians(ang)
    d = (math.sin(r), math.cos(r))
    n = (math.cos(r), -math.sin(r))

    def Wp(u, v):
        return (X + n[0] * u + d[0] * v, Z + n[1] * u + d[1] * v)

    passes = []
    if halo:
        passes.append((1.45, "#e6f0f6", a * 0.10))
    passes += [(1.16, col, a * 0.20), (1.07, col, a * 0.30), (1.0, col, a * 0.62)]
    fingers = [(-0.40, -0.02, -52, 0.55), (-0.25, 0.42, -11, 0.95), (-0.07, 0.48, -3, 1.06),
               (0.11, 0.45, 5, 1.0), (0.28, 0.36, 15, 0.78)]
    for sc, c, al in passes:
        if al <= 0.003:
            continue
        setc(ctx, c, al)
        s = size * sc * scale
        pts = [Wp(math.cos(TAU * i / 26) * 0.40 * s, math.sin(TAU * i / 26) * 0.50 * s) for i in range(26)]
        plane_poly(ctx, P, pts)
        ctx.fill()
        for k, (fu, fv, fa, fl) in enumerate(fingers):
            u, v = fu * s, fv * s
            th = math.radians(fa * spread)
            seg = fl * finger * s * 0.66 / joints
            wdt = s * (0.17 if k == 0 else 0.13)
            for j in range(joints):
                bj = (bend if j % 2 else -bend) * (1.0 if joints > 3 else 0.35)
                th2 = th + math.radians(bj)
                du, dv = math.sin(th2) * seg, math.cos(th2) * seg
                nu, nv = math.cos(th2) * wdt / 2, -math.sin(th2) * wdt / 2
                q = [Wp(u - nu, v - nv), Wp(u + nu, v + nv),
                     Wp(u + du + nu * 0.88, v + dv + nv * 0.88), Wp(u + du - nu * 0.88, v + dv - nv * 0.88)]
                plane_poly(ctx, P, q)
                ctx.fill()
                kr = wdt * (0.66 if joints > 3 else 0.56)
                plane_poly(ctx, P, [Wp(u + du + math.cos(TAU * m / 10) * kr, v + dv + math.sin(TAU * m / 10) * kr)
                                    for m in range(10)])
                ctx.fill()
                u, v = u + du * 1.05, v + dv * 1.05
                th = th2
                wdt *= 0.92


def ice_foot(ctx, P, X, Z, ang, size, col="#06090c", a=0.8, gloss=0.25):
    """A long wet bare footprint on the ice plane, toes pointing ang (0 = away from camera)."""
    r = math.radians(ang)
    d = (math.sin(r), math.cos(r))
    n = (math.cos(r), -math.sin(r))

    def Wp(u, v):
        return (X + n[0] * u + d[0] * v, Z + n[1] * u + d[1] * v)

    for sc, al in ((1.15, a * 0.2), (1.05, a * 0.32), (1.0, a * 0.6)):
        setc(ctx, col, al)
        s = size * sc
        pts = []
        for i in range(32):
            th = TAU * i / 32
            v = math.sin(th) * 0.40 * s
            k = (v / (0.40 * s) + 1) / 2              # 0 heel .. 1 ball
            w = (0.085 + 0.07 * k) * s
            if math.cos(th) > 0 and 0.3 < k < 0.7:     # arch
                w *= 0.55
            pts.append(Wp(math.cos(th) * w, v))
        plane_poly(ctx, P, pts)
        ctx.fill()
        for k2, (tu, tv, tr) in enumerate(((-0.11, 0.50, 0.050), (-0.04, 0.54, 0.042), (0.025, 0.535, 0.038),
                                           (0.085, 0.51, 0.034), (0.135, 0.47, 0.03))):
            plane_poly(ctx, P, [Wp(tu * s + math.cos(TAU * m / 10) * tr * s, tv * s + math.sin(TAU * m / 10) * tr * s * 1.5)
                                for m in range(10)])
            ctx.fill()
    if gloss > 0:
        setc(ctx, "#cfe2ee", gloss)
        s = size
        plane_poly(ctx, P, [Wp(math.cos(TAU * i / 16) * 0.03 * s - 0.04 * s, math.sin(TAU * i / 16) * 0.16 * s + 0.05 * s)
                            for i in range(16)])
        ctx.fill()


def rink_scratches(rng, n, xr, zr):
    out = []
    for _ in range(n):
        x0, z0 = rng.uniform(*xr), rng.uniform(*zr)
        a0 = rng.uniform(0, TAU)
        rad = rng.uniform(2.0, 9.0)
        span = rng.uniform(0.15, 0.6)
        out.append((x0, z0, a0, rad, span, rng.uniform(0.05, 0.13)))
    return out


def draw_scratches(ctx, P, marks, f, zmin=1.0):
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for x0, z0, a0, rad, span, al in marks:
        pts = []
        for i in range(9):
            th = a0 + span * i / 8
            pts.append((x0 + math.cos(th) * rad - math.cos(a0) * rad, z0 + math.sin(th) * rad - math.sin(a0) * rad))
        if min(p[1] for p in pts) < zmin:
            continue
        setc(ctx, "#eef6fb", al)
        q = [P(x, z) for x, z in pts]
        ctx.set_line_width(max(0.6, 0.02 * f / max(z0, 1)))
        ctx.move_to(*q[0])
        for p in q[1:]:
            ctx.line_to(*p)
        ctx.stroke()


def rink_ice_base(ctx, W, H, y0, top="#5d7283", bot="#aebfcc"):
    ctx.set_source(vgrad(ctx, 0, y0, 0, H, [(0, top, 1), (0.35, mixc(top, bot, 0.6), 1), (1, bot, 1)]))
    ctx.rectangle(0, y0, W, H - y0)
    ctx.fill()


def rink_lines(ctx, P, zs, xl=-12.5, xr=12.5):
    """Painted lines seen through the ice: (z, col, width) bands across the rink."""
    for z, col, wd, al in zs:
        setc(ctx, col, al)
        plane_poly(ctx, P, [(xl, z - wd / 2), (xr, z - wd / 2), (xr, z + wd / 2), (xl, z + wd / 2)])
        ctx.fill()


def rink_circle(ctx, P, X, Z, R, col, al, wd=0.12):
    setc(ctx, col, al)
    outer = [(X + math.cos(TAU * i / 60) * (R + wd), Z + math.sin(TAU * i / 60) * (R + wd)) for i in range(60)]
    inner = [(X + math.cos(-TAU * i / 60) * R, Z + math.sin(-TAU * i / 60) * R) for i in range(60)]
    plane_poly(ctx, P, outer)
    ctx.close_path()
    q = [P(x, z) for x, z in inner]
    ctx.move_to(*q[0])
    for p in q[1:]:
        ctx.line_to(*p)
    ctx.close_path()
    ctx.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
    ctx.fill()
    ctx.set_fill_rule(cairo.FILL_RULE_WINDING)


def rink_boards(ctx, P, zfar, xl, xr, gate=None, warm=0.0):
    """Far boards + glass at depth zfar, side boards running toward the camera."""
    # side boards
    for xb in (xl, xr):
        zs = [zfar - i * (zfar - 1.0) / 30 for i in range(31)]
        bot = [P(xb, z, 0) for z in zs]
        top = [P(xb, z, 1.07) for z in zs]
        gl = [P(xb, z, 2.7) for z in zs]
        ctx.set_source(vgrad(ctx, 0, top[0][1], 0, bot[-1][1], [(0, "#3d4650", 1), (1, "#5a6570", 1)]))
        poly(ctx, bot + top[::-1])
        ctx.fill()
        setc(ctx, "#a88f2c", 0.55)
        kick = [P(xb, z, 0.22) for z in zs]
        poly(ctx, bot + kick[::-1])
        ctx.fill()
        setc(ctx, "#9fb4c4", 0.05)
        poly(ctx, top + gl[::-1])
        ctx.fill()
        setc(ctx, "#cfe0ea", 0.16)
        ctx.set_line_width(2)
        ctx.move_to(*gl[0])
        for p in gl[1:]:
            ctx.line_to(*p)
        ctx.stroke()
    # far wall
    bl, br = P(xl, zfar, 0), P(xr, zfar, 0)
    tl, tr = P(xl, zfar, 1.07), P(xr, zfar, 1.07)
    gtl, gtr = P(xl, zfar, 2.7), P(xr, zfar, 2.7)
    setc(ctx, "#9fb4c4", 0.06)
    poly(ctx, [tl, tr, gtr, gtl])
    ctx.fill()
    ctx.set_source(vgrad(ctx, 0, tl[1], 0, bl[1], [(0, "#56616c", 1), (1, "#6c7883", 1)]))
    poly(ctx, [bl, br, tr, tl])
    ctx.fill()
    setc(ctx, "#a88f2c", 0.6)
    k1, k2 = P(xl, zfar, 0.22), P(xr, zfar, 0.22)
    poly(ctx, [bl, br, k2, k1])
    ctx.fill()
    # glass panel seams
    setc(ctx, "#cfe0ea", 0.14)
    ctx.set_line_width(1.5)
    for i in range(int(xr - xl) // 2 + 1):
        x = xl + i * 2.0
        a, b = P(x, zfar, 1.07), P(x, zfar, 2.7)
        ctx.move_to(*a)
        ctx.line_to(*b)
        ctx.stroke()
    ctx.move_to(*gtl)
    ctx.line_to(*gtr)
    ctx.stroke()
    if gate is not None:
        g0, g1 = gate
        a, b = P(g0, zfar, 0), P(g1, zfar, 0)
        c, d = P(g1, zfar, 1.07), P(g0, zfar, 1.07)
        e, f2 = P(g1, zfar, 2.3), P(g0, zfar, 2.3)
        ctx.set_source(vgrad(ctx, 0, f2[1], 0, a[1], [(0, "#0d0905", 1), (0.6, "#2a1a0c", 1), (1, mixc("#5a3a1a", "#b07a3c", warm), 1)]))
        poly(ctx, [a, b, e, f2])
        ctx.fill()
        # corridor floor and a door frame inside
        setc(ctx, "#000000", 0.55)
        ctx.set_line_width(3)
        ctx.move_to(*P(g0 + 0.35, zfar + 0.01, 0))
        ctx.line_to(*P(g0 + 0.35, zfar + 0.01, 2.0))
        ctx.line_to(*P(g1 - 0.35, zfar + 0.01, 2.0))
        ctx.line_to(*P(g1 - 0.35, zfar + 0.01, 0))
        ctx.stroke()
        glow(ctx, (a[0] + b[0]) / 2, a[1], (b[0] - a[0]) * 1.3, "#ffb45a", 0.07 + 0.18 * warm)
        # door leaves swung open onto the ice
        for gx, s in ((g0, -1), (g1, 1)):
            q = [P(gx, zfar, 0), P(gx + s * 0.75, zfar - 0.95, 0), P(gx + s * 0.75, zfar - 0.95, 1.07), P(gx, zfar, 1.07)]
            ctx.set_source(vgrad(ctx, 0, q[3][1], 0, q[0][1], [(0, "#3f4851", 1), (1, "#59646f", 1)]))
            poly(ctx, q)
            ctx.fill()
            setc(ctx, "#a88f2c", 0.55)
            poly(ctx, [q[0], q[1], P(gx + s * 0.75, zfar - 0.95, 0.22), P(gx, zfar, 0.22)])
            ctx.fill()


class RinkNight(Scene):
    """Driver's seat of an ice resurfacer crossing an empty indoor rink after midnight.
    Dim arena, empty bleachers, painted lines under the ice. A dark handprint under
    the surface slowly comes closer in the headlights."""
    has_dynamic = True
    fog = 0.16
    push = 0.0
    grain = 1.0
    CX, YH, F, HC, XC = 540, 520, 1000, 2.1, -2.0
    SPEED = 0.12
    HX, HZ = -1.75, 5.7

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.t_print = self.word_time("handprint", default=0.6)
        self.t_below = self.word_time("below", default=self.line_start(1) + 2)
        self.marks = rink_scratches(self.rng, 90, (-12, 12), (1.5, 27))
        self.flick = self.rng.uniform(0, 10)

    def P(self, t):
        return rink_proj(self.CX, self.YH, self.F, self.HC, self.XC, self.SPEED * t)

    def print_xy(self, t):
        return self.P(t)(self.HX, self.HZ + 0.25)

    def camera(self, t):
        k = smooth(t / max(self.dur, 0.01))
        px, py = self.print_xy(t)
        a = ramp(t, self.t_print, self.t_print + 3.0)
        z = 1.0 + 0.32 * k
        fx = 0.5 + (px / self.W - 0.5) * 0.8 * a
        fy = 0.5 + (py / self.H - 0.5) * 0.8 * a
        sh = 0.0012 * math.sin(t * 31) + 0.0008 * math.sin(t * 17 + 1)
        return z, fx + sh, fy + sh * 0.7

    def static(self, ctx):
        W, H = self.W, self.H
        fill_bg(ctx, W, H, "#040508")
        P = rink_proj(self.CX, self.YH, self.F, self.HC, self.XC)
        # ceiling and trusses
        ctx.set_source(vgrad(ctx, 0, 0, 0, 520, [(0, "#020305", 1), (1, "#0a0d12", 1)]))
        ctx.rectangle(0, 0, W, 520)
        ctx.fill()
        setc(ctx, "#1a2029", 0.55)
        ctx.set_line_width(3)
        for i in range(7):
            z = 17 + i * 4.0
            a, b = P(-16, z, 11), P(16, z, 11)
            ctx.move_to(*a)
            ctx.line_to(*b)
            ctx.stroke()
        for i in range(6):
            x0 = -15 + i * 6
            a, b = P(x0, 17, 11), P(x0 + 3, 40, 11)
            ctx.move_to(*a)
            ctx.line_to(*b)
            ctx.stroke()
        # bleachers behind the far glass
        top_y, bot_y = 285, 505
        for i in range(14):
            y = top_y + (bot_y - top_y) * i / 13
            setc(ctx, "#141a22", 0.9 - 0.04 * i)
            ctx.rectangle(0, y, W, (bot_y - top_y) / 13 - 4)
            ctx.fill()
            setc(ctx, "#2a333e", 0.35)
            ctx.rectangle(0, y, W, 2)
            ctx.fill()
        # aisle stairs
        setc(ctx, "#07090c", 0.8)
        for ax in (300, 760):
            poly(ctx, [(ax - 14, top_y), (ax + 14, top_y), (ax + 22, bot_y), (ax - 22, bot_y)])
            ctx.fill()
        # exit sign
        glow(ctx, 300, 330, 110, "#ff3b30", 0.16)
        setc(ctx, "#2b0605")
        rrect(ctx, 256, 312, 88, 36, 4)
        ctx.fill()
        setc(ctx, "#ff5a4a", 0.9)
        ctx.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(24)
        e = extents(ctx, "EXIT")
        ctx.move_to(300 - e.width / 2 - e.x_bearing, 339)
        ctx.show_text("EXIT")
        # hanging lights: most switched off for the night
        self.lamps = []
        for (X, Z, on) in ((-8, 20, False), (0, 20, True), (8, 20, False), (-8, 27, True), (0, 27, False),
                           (8, 27, False), (-8, 35, False), (0, 35, True), (8, 35, False)):
            x, y = P(X, Z, 10.4)
            r = 1000 * 0.9 / Z
            setc(ctx, "#0f1318")
            ctx.move_to(x, y)
            ctx.line_to(x, max(0, y - 80))
            ctx.set_line_width(2)
            ctx.stroke()
            if on:
                glow(ctx, x, y + r * 0.2, r * 5.5, "#cfe6ff", 0.22)
            setc(ctx, "#e8f3ff" if on else "#222830", 0.95 if on else 1)
            ctx.save()
            ctx.translate(x, y)
            ctx.scale(r * 1.1, r * 0.35)
            ctx.arc(0, 0, 1, math.pi, TAU)
            ctx.restore()
            ctx.fill()
            if on:
                self.lamps.append((X, Z))

    def dynamic(self, ctx, t):
        W, H = self.W, self.H
        P = self.P(t)
        zf = 28.0
        y_far = P(0, zf)[1]
        rink_ice_base(ctx, W, H, y_far - 2)
        # headlights on the ice
        for s in (-1, 1):
            x, y = P(self.XC + s * 0.9, 5.2 + self.SPEED * t)
            ctx.save()
            ctx.translate(x, y)
            ctx.scale(1.0, 0.42)
            ctx.set_source(rgrad(0, 0, 0, 520, [(0, "#f4f8fb", 0.36), (0.5, "#dfe9f0", 0.13), (1, "#dfe9f0", 0)]))
            ctx.arc(0, 0, 520, 0, TAU)
            ctx.fill()
            ctx.restore()
        # painted lines and circle, softened by the ice
        rink_lines(ctx, P, [(15.5, "#3b6fb8", 0.30, 0.55), (23.5, "#b33a3a", 0.30, 0.5),
                            (27.2, "#b33a3a", 0.05, 0.4)])
        rink_circle(ctx, P, 5.5, 10.5, 4.5, "#b33a3a", 0.35, 0.08)
        draw_scratches(ctx, P, self.marks, self.F, zmin=1.2 + self.SPEED * t)
        # reflections of the lit lamps on the polished ice
        for X, Z in self.lamps:
            x, y = P(X, Z, -10.4)
            if y > H:
                continue
            al = 0.10 if 1080 < y < 1240 else 0.17
            ctx.save()
            ctx.translate(x, y)
            ctx.scale(0.35, 1.6)
            ctx.set_source(rgrad(0, 0, 0, 90, [(0, "#e8f3ff", al), (1, "#e8f3ff", 0)]))
            ctx.arc(0, 0, 90, 0, TAU)
            ctx.fill()
            ctx.restore()
        rink_boards(ctx, P, zf, -11.0, 13.0)
        # the handprint under the ice
        a = ramp(t, self.t_print - 0.2, self.t_print + 1.2)
        a *= 0.8 + 0.2 * ramp(t, self.t_below - 0.3, self.t_below + 0.6)
        if a > 0:
            ice_hand(ctx, P, self.HX, self.HZ, -8, 0.30, a=0.88 * a, joints=3, finger=1.3)
        # hood of the resurfacer
        ctx.move_to(0, 1700)
        ctx.curve_to(260, 1640, 820, 1640, W, 1700)
        ctx.line_to(W, H)
        ctx.line_to(0, H)
        ctx.close_path()
        ctx.set_source(vgrad(ctx, 0, 1640, 0, H, [(0, "#14171b", 1), (0.2, "#08090b", 1), (1, "#030304", 1)]))
        ctx.fill()
        setc(ctx, "#8aa2b4", 0.18)
        ctx.set_line_width(3)
        ctx.move_to(40, 1693)
        ctx.curve_to(270, 1638, 810, 1638, W - 40, 1693)
        ctx.stroke()
        setc(ctx, "#020203")
        ctx.set_line_width(44)
        ctx.arc(540, 2080, 360, math.radians(228), math.radians(312))
        ctx.stroke()


class IceCrawl(Scene):
    """Looking down the rink in the headlights toward the open gate in the far boards.
    Long-fingered handprints appear under the ice in a crawling line toward the gate."""
    has_dynamic = True
    fog = 0.12
    push = 0.0
    CX, YH, F, HC = 540, 250, 1000, 2.1
    ZF = 18.0
    GATE = (-1.3, 1.3)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        L = self.line_start
        self.t_two = self.word_time("two", default=L(1) + 1)
        self.t_four = self.word_time("four", default=self.t_two + 2)
        self.t_row = self.word_time("row", default=self.t_four + 1.5)
        self.t_fing = self.word_time("fingers", line=2, default=L(2))
        self.t_head = self.word_time("heading", default=L(3))
        self.t_gate = self.word_time("gate", line=3, default=self.t_head + 1)
        zs = [3.3, 4.1, 5.0, 6.0, 7.1, 8.3, 9.6, 11.0, 12.5, 14.1, 15.8]
        self.prints = []
        for i, z in enumerate(zs):
            side = -1 if i % 2 == 0 else 1
            x = 0.42 * side + 0.25 * math.sin(z * 0.45) - 0.1
            if i == 0:
                ta = -1.0
            elif i <= 2:
                ta = self.t_two + 0.35 * (i - 1)
            elif i <= 6:
                ta = self.t_four + 0.25 * (i - 3)
            else:
                ta = self.t_row + 0.22 * (i - 7)
            self.prints.append((x, z, side * 6 + self.rng.uniform(-5, 5), ta))
        self.marks = rink_scratches(self.rng, 110, (-12, 12), (1.6, 17.5))

    def camera(self, t):
        P = rink_proj(self.CX, self.YH, self.F, self.HC)
        k_f = ramp(t, self.t_fing - 0.3, self.t_fing + 1.0) * (1 - ramp(t, self.t_head - 0.2, self.t_head + 1.2))
        k_g = ramp(t, self.t_head, self.t_gate + 1.0)
        px, py = P(self.prints[1][0], self.prints[1][1] + 0.3)
        gx, gy = P(0, self.ZF)
        base = 1.0 + 0.04 * smooth(t / max(self.dur, 0.01))
        z = base + 1.25 * k_f + 0.42 * k_g
        fx = 0.5 + (px / self.W - 0.5) * k_f + (gx / self.W - 0.5) * k_g
        fy = 0.5 + (py / self.H - 0.5) * k_f + (gy / self.H - 0.5) * 0.85 * k_g
        return z, fx, fy

    def static(self, ctx):
        W, H = self.W, self.H
        fill_bg(ctx, W, H, "#040508")
        P = rink_proj(self.CX, self.YH, self.F, self.HC)
        # dark arena above the far glass
        ctx.set_source(vgrad(ctx, 0, 0, 0, 260, [(0, "#020304", 1), (1, "#0b0f14", 1)]))
        ctx.rectangle(0, 0, W, 262)
        ctx.fill()
        for i in range(9):
            y = 40 + i * 24
            setc(ctx, "#151b23", 0.7)
            ctx.rectangle(0, y, W, 18)
            ctx.fill()
        y_far = P(0, self.ZF)[1]
        rink_ice_base(ctx, W, H, y_far - 2, top="#62788a", bot="#9fb2c0")
        for s in (-1, 1):
            x, y = P(s * 1.0, 4.6)
            ctx.save()
            ctx.translate(x, y)
            ctx.scale(1.0, 0.75)
            ctx.set_source(rgrad(0, 0, 0, 560, [(0, "#f6fafc", 0.55), (0.5, "#e3ecf2", 0.2), (1, "#e3ecf2", 0)]))
            ctx.arc(0, 0, 560, 0, TAU)
            ctx.fill()
            ctx.restore()
        rink_lines(ctx, P, [(9.0, "#3b6fb8", 0.30, 0.5)])
        rink_circle(ctx, P, -5.0, 13.0, 4.5, "#b33a3a", 0.3, 0.08)
        draw_scratches(ctx, P, self.marks, self.F)
        # glossy band of fresh water from the last lap
        ctx.save()
        plane_poly(ctx, P, [(2.0, 1.5), (4.2, 1.5), (4.2, self.ZF), (2.0, self.ZF)])
        ctx.clip()
        ctx.set_source(vgrad(ctx, 0, y_far, 0, H, [(0, "#dfeaf1", 0.05), (1, "#ffffff", 0.16)]))
        ctx.paint()
        ctx.restore()
        rink_boards(ctx, P, self.ZF, -12.0, 12.0, gate=self.GATE, warm=0.0)

    def dynamic(self, ctx, t):
        P = rink_proj(self.CX, self.YH, self.F, self.HC)
        warm = ramp(t, self.t_head, self.t_gate + 0.8)
        if warm > 0:
            a, b = P(self.GATE[0], self.ZF, 0), P(self.GATE[1], self.ZF, 0)
            glow(ctx, (a[0] + b[0]) / 2, a[1] - 6, (b[0] - a[0]) * 2.2, "#ffb45a", 0.18 * warm)
            e, f2 = P(self.GATE[1], self.ZF, 2.3), P(self.GATE[0], self.ZF, 2.3)
            setc(ctx, "#e0a050", 0.10 * warm)
            poly(ctx, [a, b, e, f2])
            ctx.fill()
        for x, z, ang, ta in self.prints:
            a = 1.0 if ta < 0 else ramp(t, ta, ta + 0.7)
            if a <= 0:
                continue
            ice_hand(ctx, P, x, z, ang, 0.25, a=0.84 * a, joints=5, finger=1.5, bend=15)


class IceShadow(Scene):
    """Straight down over the side of the stopped resurfacer at the ice. Fingertips tap
    from underneath; then something far longer than the machine slides past below."""
    has_dynamic = True
    fog = 0.06
    push = 0.05
    focus = (0.55, 0.45)
    TX, TY = 650, 800

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        L = self.line_start
        self.t_off = self.word_time("shut", default=0.3)
        self.t_tap = self.word_time("tapping", default=L(1))
        self.t_below = self.word_time("below", default=self.t_tap + 1.5)
        self.t_shadow = self.word_time("shadow", default=L(2) + 0.5)
        self.t_stop = self.word_time("stops", default=self.t_shadow + 3)
        self.taps = [self.t_tap + 0.2 * i for i in range(3)] + [self.t_below + 0.2 * i for i in range(3)] + \
                    [self.t_below + 1.1 + 0.22 * i for i in range(3)] + [self.t_shadow - 0.6]
        self.scr = []
        for _ in range(120):
            x0, y0 = self.rng.uniform(-100, 1180), self.rng.uniform(-100, 2020)
            r = self.rng.uniform(300, 1400)
            a0 = self.rng.uniform(0, TAU)
            self.scr.append((x0, y0, r, a0, self.rng.uniform(0.08, 0.3), self.rng.uniform(0.05, 0.14),
                             self.rng.uniform(0.8, 2.2)))
        self.limbs = [(self.rng.uniform(0.12, 0.88), self.rng.choice([-1, 1]), self.rng.uniform(0.7, 1.3))
                      for _ in range(10)]

    def camera(self, t):
        z, fx, fy = super().camera(t)
        k = sum(math.exp(-max(0.0, t - tp) * 18) * (1 if t >= tp else 0) for tp in self.taps)
        return z + 0.004 * k, fx, fy + 0.0015 * k

    def static(self, ctx):
        W, H = self.W, self.H
        ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#a9bccb", 1), (0.5, "#8fa3b3", 1), (1, "#73879a", 1)]))
        ctx.paint()
        # red line painted under the ice, crossing the frame
        ctx.save()
        ctx.translate(640, 1480)
        ctx.rotate(math.radians(-6))
        setc(ctx, "#a53a3c", 0.32)
        ctx.rectangle(-900, -40, 1800, 80)
        ctx.fill()
        setc(ctx, "#a53a3c", 0.12)
        ctx.rectangle(-900, -56, 1800, 112)
        ctx.fill()
        ctx.restore()
        # hairline cracks
        setc(ctx, "#eef6fb", 0.22)
        ctx.set_line_width(1.2)
        for _ in range(9):
            x, y = self.rng.uniform(280, 1040), self.rng.uniform(200, 1800)
            ctx.move_to(x, y)
            for _k in range(5):
                x += self.rng.uniform(-40, 40)
                y += self.rng.uniform(-40, 40)
                ctx.line_to(x, y)
            ctx.stroke()
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for x0, y0, r, a0, span, al, w in self.scr:
            setc(ctx, "#f2f8fc", al)
            ctx.set_line_width(w)
            ctx.arc(x0, y0, r, a0, a0 + span)
            ctx.stroke()
        # a few frozen-in air bubbles
        for _ in range(40):
            x, y = self.rng.uniform(220, 1060), self.rng.uniform(80, 1880)
            rr = self.rng.uniform(1.5, 4)
            setc(ctx, "#e8f2f8", 0.25)
            ctx.arc(x, y, rr, 0, TAU)
            ctx.fill()
        # the side of the machine and its front tire
        ctx.set_source(vgrad(ctx, 0, 0, 230, 0, [(0, "#030304", 1), (0.85, "#0d0f12", 1), (1, "#1b1f24", 1)]))
        ctx.rectangle(0, 0, 230, H)
        ctx.fill()
        setc(ctx, "#050506")
        rrect(ctx, 150, 1180, 150, 380, 40)
        ctx.fill()
        setc(ctx, "#1c2026", 0.9)
        for i in range(12):
            y = 1200 + i * 30
            ctx.rectangle(268, y, 30, 12)
            ctx.fill()
        setc(ctx, "#9ab0c0", 0.12)
        ctx.rectangle(226, 0, 4, H)
        ctx.fill()
        # shadow of the tire on the ice
        setc(ctx, "#000000", 0.18)
        rrect(ctx, 296, 1200, 50, 360, 25)
        ctx.fill()

    def dynamic(self, ctx, t):
        W, H = self.W, self.H
        on = 1 - ramp(t, self.t_off, self.t_off + 0.5)
        # headlight spill ahead while the engine runs; dimmer arena light after
        if on > 0:
            ctx.set_source(rgrad(700, 120, 0, 1100, [(0, "#ffffff", 0.35 * on), (1, "#ffffff", 0)]))
            ctx.paint()
        setc(ctx, "#02060c", 0.42 * (1 - on))
        ctx.paint()
        # fingertip taps from below
        for tp in self.taps:
            if t < tp or t > self.t_stop + 0.2:
                continue
            age = t - tp
            if age > 1.4:
                continue
            k = math.exp(-age * 2.6)
            rr = 30 + age * 170
            setc(ctx, "#f4fafe", 0.42 * k)
            ctx.set_line_width(4)
            ctx.arc(self.TX, self.TY, rr, 0, TAU)
            ctx.stroke()
        tip_a = 0.0
        if self.t_tap <= t < self.t_stop:
            tip_a = 0.55 + 0.25 * max([math.exp(-(t - tp) * 6) for tp in self.taps if tp <= t] or [0])
        if tip_a > 0:
            for dx, dy, r, rot, ln in ((-78, 40, 15, -16, 150), (-28, -6, 17, -6, 190), (24, -10, 17, 4, 200),
                                       (74, 26, 14, 14, 160)):
                for m in range(7):
                    f = m / 6.0                                  # 0 = tip, 1 = deep knuckle
                    cx = self.TX + dx - math.sin(math.radians(rot)) * ln * f
                    cy = self.TY + dy + math.cos(math.radians(rot)) * ln * f
                    for sc, al in ((1.6, 0.10), (1.0, 0.5)):
                        setc(ctx, "#0a1218", al * tip_a * (1 - 0.82 * f))
                        oval(ctx, cx, cy, r * sc * (1 + 0.1 * f), r * sc * 1.25)
                        ctx.fill()
        # the long shadow sliding underneath (drawn small, blurred, scaled up)
        k = (t - self.t_shadow) / 4.2
        if -0.05 < k < 1.05:
            kk = min(max(k, 0), 1)
            yc = 2700 - 4500 * (0.6 * smooth(kk) + 0.4 * kk)
            dim = math.sin(math.pi * kk)
            setc(ctx, "#01040a", 0.30 * dim)
            ctx.paint()
            sw, sh = 270, 480
            small = cairo.ImageSurface(cairo.FORMAT_ARGB32, sw, sh)
            c2 = cairo.Context(small)
            c2.scale(sw / W, sh / H)
            c2.translate(620, yc)
            c2.rotate(math.radians(-8))
            L, Wd = 2000, 330
            setc(c2, "#000000", 1.0)
            c2.save()
            c2.scale(Wd / 2, L / 2)
            c2.arc(0, 0, 1, 0, TAU)
            c2.restore()
            c2.fill()
            c2.set_line_cap(cairo.LINE_CAP_ROUND)
            c2.set_line_join(cairo.LINE_JOIN_ROUND)
            for (u, side, lk) in self.limbs:
                y0 = -L / 2 + u * L
                sw2 = math.sin(t * 2.6 + u * 9) * 0.3
                pts = [(side * Wd * 0.3, y0)]
                ang = math.radians(70 + 25 * sw2)
                x, y = pts[0]
                seg = 170 * lk
                for j in range(4):
                    x += side * math.sin(ang) * seg
                    y += -math.cos(ang) * seg
                    pts.append((x, y))
                    ang += math.radians(38 + 10 * sw2)
                    seg *= 0.8
                for j in range(len(pts) - 1):
                    c2.set_line_width(60 * (1 - j * 0.2))
                    c2.move_to(*pts[j])
                    c2.line_to(*pts[j + 1])
                    c2.stroke()
            small.flush()
            arr = np.ndarray((sh, sw, 4), np.uint8, small.get_data()).copy()
            arr = cv2.GaussianBlur(arr, (0, 0), 6)
            sm2 = cairo.ImageSurface.create_for_data(memoryview(arr.reshape(-1)), cairo.FORMAT_ARGB32, sw, sh)
            ctx.save()
            ctx.scale(W / sw, H / sh)
            ctx.set_source_surface(sm2, 0, 0)
            ctx.get_source().set_filter(cairo.FILTER_BILINEAR)
            ctx.paint_with_alpha(0.82)
            ctx.restore()
            del sm2, arr


class GateLookback(Scene):
    """From the resurfacer's seat at the gate, looking back over the shoulder at the rink:
    a hole broken up through the ice near the far boards, long wet footprints running
    to the machine, wet prints on the rear step, a drip forming on the canopy edge,
    and finally long fingers curling over the canopy from above."""
    has_dynamic = True
    fog = 0.14
    push = 0.0
    CX, YH, F, HC = 540, 380, 1000, 3.0
    ZF = 16.0
    HOLE = (3.2, 11.0)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        L = self.line_start
        self.t_back = self.word_time("back", line=1, default=L(1) + 1.5)
        self.t_brake = self.word_time("brake", default=L(1) + 0.8)
        self.t_hole = self.word_time("hole", default=L(2) + 1.5)
        self.t_foot = self.word_time("footprints", default=L(3))
        self.t_step = self.word_time("step", default=L(4) + 1.2)
        self.t_seat = self.word_time("seat", default=L(4) + 2.5)
        self.t_drip = self.word_time("drips", default=L(5) + 1)
        self.t_neck = self.word_time("neck", default=L(5) + 1.8)
        self.marks = rink_scratches(self.rng, 90, (-12, 12), (2.5, 15.5))
        hx, hz = self.HOLE
        self.feet = []
        z = hz - 1.1
        i = 0
        while z > 2.4:
            side = -1 if i % 2 == 0 else 1
            x = hx + (0.3 - hx) * (hz - 1.1 - z) / (hz - 2.1) + side * 0.26
            ang = math.degrees(math.atan2(hx - 0.3, hz - 2.1)) + 180
            self.feet.append((x, z, ang, self.t_foot + 0.3 * i))
            z -= 1.75
            i += 1
        rim = []
        for k in range(22):
            th = TAU * k / 22
            rr = 1.15 + self.rng.uniform(-0.2, 0.25)
            rim.append((hx + math.cos(th) * rr * 1.0, hz + math.sin(th) * rr * 0.75))
        self.rim = rim
        self.shards = [(TAU * k / 7 + self.rng.uniform(-0.3, 0.3), self.rng.uniform(0.5, 0.85),
                        self.rng.uniform(0.06, 0.22), self.rng.uniform(0.2, 0.5), self.rng.uniform(0, 1))
                       for k in range(7) if k != 3]
        self.cracks = []
        for k in range(11):
            th = self.rng.uniform(0, TAU)
            pts = []
            rr = 1.2
            x, z = hx + math.cos(th) * rr, hz + math.sin(th) * rr * 0.8
            pts.append((x, z))
            for _k in range(4):
                th += self.rng.uniform(-0.4, 0.4)
                st = self.rng.uniform(0.4, 0.9)
                x, z = x + math.cos(th) * st, z + math.sin(th) * st
                pts.append((x, z))
            self.cracks.append(pts)

    def zoff(self, t):
        # the machine creeps away from the rink until she brakes
        return -0.25 * min(t, self.t_brake) - 0.15 * smooth(min(max((t - self.t_brake) / 0.6, 0), 1))

    def camera(self, t):
        P = rink_proj(self.CX, self.YH, self.F, self.HC, 0.0, self.zoff(t))
        hx, hy = P(*self.HOLE)
        k_h = ramp(t, self.t_hole - 0.4, self.t_hole + 0.9) * (1 - ramp(t, self.t_foot, self.t_foot + 2.2))
        k_n = ramp(t, self.t_drip - 0.2, self.t_neck + 0.5)
        z = 1.0 + 0.55 * k_h + 0.06 * k_n
        fx = 0.5 + (hx / self.W - 0.5) * k_h
        fy = 0.5 + (hy / self.H - 0.5) * k_h - 0.06 * k_n
        sh = 0.0015 * math.sin(t * 29) * (1 - ramp(t, self.t_brake, self.t_brake + 0.3))
        jolt = 0.006 * math.exp(-max(0.0, t - self.t_brake) * 7) * (1 if t > self.t_brake else 0)
        return z, fx + sh, fy + sh + jolt

    def static(self, ctx):
        W, H = self.W, self.H
        fill_bg(ctx, W, H, "#030406")
        for i in range(10):
            y = 150 + i * 26
            setc(ctx, "#131920", 0.75)
            ctx.rectangle(0, y, W, 20)
            ctx.fill()
        glow(ctx, 610, 430, 300, "#b9d4ea", 0.16)

    def dynamic(self, ctx, t):
        W, H = self.W, self.H
        P = rink_proj(self.CX, self.YH, self.F, self.HC, 0.0, self.zoff(t))
        y_far = P(0, self.ZF)[1]
        rink_ice_base(ctx, W, H, y_far - 2, top="#475968", bot="#7f909d")
        # warm light spilling from the corridor behind the machine
        ctx.save()
        ctx.translate(540, 1500)
        ctx.scale(1.4, 0.55)
        ctx.set_source(rgrad(0, 0, 0, 700, [(0, "#ffc27a", 0.22), (1, "#ffc27a", 0)]))
        ctx.arc(0, 0, 700, 0, TAU)
        ctx.fill()
        ctx.restore()
        rink_lines(ctx, P, [(6.5, "#3b6fb8", 0.30, 0.5)])
        rink_circle(ctx, P, -4.5, 11.0, 4.5, "#b33a3a", 0.3, 0.08)
        draw_scratches(ctx, P, self.marks, self.F, zmin=2.0)
        rink_boards(ctx, P, self.ZF, -12.0, 12.0)
        # the hole, broken up from below
        ha = ramp(t, self.t_back - 0.2, self.t_back + 1.0)
        if ha > 0:
            setc(ctx, "#e8f2f8", 0.16 * ha)
            plane_poly(ctx, P, [(self.HOLE[0] + (x - self.HOLE[0]) * 1.5, self.HOLE[1] + (z - self.HOLE[1]) * 1.5)
                                for x, z in self.rim])
            ctx.fill()
            setc(ctx, "#020608", 0.95 * ha)
            plane_poly(ctx, P, self.rim)
            ctx.fill()
            setc(ctx, "#2a4152", 0.35 * ha)
            plane_poly(ctx, P, [(self.HOLE[0] + (x - self.HOLE[0]) * 0.55, self.HOLE[1] + (z - self.HOLE[1]) * 0.55 - 0.1)
                                for x, z in self.rim])
            ctx.fill()
            hx, hz = self.HOLE
            setc(ctx, "#eef6fb", 0.35 * ha)
            ctx.set_line_width(1.6)
            for pts in self.cracks:
                q = [P(x, z) for x, z in pts]
                ctx.move_to(*q[0])
                for pp in q[1:]:
                    ctx.line_to(*pp)
                ctx.stroke()
            for th, wd, ht, ln, tone in sorted(self.shards, key=lambda s_: -math.sin(s_[0])):
                ux, uz = math.cos(th), math.sin(th) * 0.8
                tx, tz = -math.sin(th), math.cos(th)
                bx, bz = hx + ux * 1.0, hz + uz * 1.0
                q = [P(bx - tx * wd / 2, bz - tz * wd / 2, 0), P(bx + tx * wd / 2, bz + tz * wd / 2, 0),
                     P(bx + tx * wd * 0.4 - ux * ln * 0.5, bz + tz * wd * 0.4 - uz * ln * 0.5, ht),
                     P(bx - tx * wd * 0.45 - ux * ln * 0.5, bz - tz * wd * 0.45 - uz * ln * 0.5, ht * 0.8)]
                setc(ctx, mixc("#7f95a6", "#c3d2dc", tone), 0.92 * ha)
                poly(ctx, q)
                ctx.fill()
                setc(ctx, "#e4eef4", 0.5 * ha)
                ctx.set_line_width(1.5)
                ctx.move_to(*q[2])
                ctx.line_to(*q[3])
                ctx.stroke()
            # dark water trail leaving the hole
            setc(ctx, "#0b1218", 0.35 * ha)
            plane_poly(ctx, P, [(hx - 0.5, hz - 0.7), (hx + 0.2, hz - 0.7), (hx - 0.1, hz - 1.6), (hx - 0.4, hz - 1.6)])
            ctx.fill()
        # long footprints, far apart, running at the machine
        for x, z, ang, ta in self.feet:
            a = ramp(t, ta, ta + 0.35)
            if a > 0:
                ice_foot(ctx, P, x, z, ang, 0.72, a=0.78 * a, gloss=0.25 * a)
        # rear deck of the machine, the step, and the canopy above
        ctx.set_source(vgrad(ctx, 0, 1470, 0, H, [(0, "#16191d", 1), (0.08, "#0b0c0e", 1), (1, "#030304", 1)]))
        poly(ctx, [(0, 1560), (210, 1470), (870, 1470), (W, 1560), (W, H), (0, H)])
        ctx.fill()
        setc(ctx, "#2a2f35")
        poly(ctx, [(230, 1440), (850, 1440), (880, 1478), (200, 1478)])
        ctx.fill()
        setc(ctx, "#8899a6", 0.25)
        ctx.set_line_width(2)
        for i in range(9):
            x = 260 + i * 70
            ctx.move_to(x, 1446)
            ctx.line_to(x - 6, 1474)
            ctx.stroke()
        sa = ramp(t, self.t_step - 0.1, self.t_step + 0.5)
        if sa > 0:
            for x0, ang in ((462, -5), (618, 7)):
                for sc, al in ((1.25, 0.25), (1.0, 0.8)):
                    setc(ctx, "#030405", al * sa)
                    ctx.save()
                    ctx.translate(x0, 1462)
                    ctx.rotate(math.radians(ang))
                    ctx.scale(sc, sc)
                    oval(ctx, 0, 2, 52, 12)
                    ctx.fill()
                    for k in range(4):
                        oval(ctx, -36 + k * 22, -16, 6, 11)
                        ctx.fill()
                    ctx.restore()
                setc(ctx, "#d6e6f0", 0.22 * sa)
                oval(ctx, x0 - 10, 1458, 18, 3)
                ctx.fill()
            # water running off the step
            setc(ctx, "#cfe2ee", 0.25 * sa)
            ctx.rectangle(500, 1478, 3, 40 * sa)
            ctx.fill()
        # seat back at the bottom corner (she is turned around in it)
        setc(ctx, "#020203")
        rrect(ctx, -60, 1640, 420, 400, 60)
        ctx.fill()
        # canopy edge and posts
        setc(ctx, "#050607")
        ctx.rectangle(0, 0, W, 330)
        ctx.fill()
        ctx.set_source(vgrad(ctx, 0, 300, 0, 372, [(0, "#0b0d10", 1), (1, "#1a1e23", 1)]))
        ctx.rectangle(0, 300, W, 72)
        ctx.fill()
        setc(ctx, "#a7b8c6", 0.15)
        ctx.rectangle(0, 368, W, 3)
        ctx.fill()
        setc(ctx, "#040506")
        poly(ctx, [(0, 330), (70, 330), (38, 1500), (0, 1500)])
        ctx.fill()
        poly(ctx, [(W, 330), (W - 70, 330), (W - 38, 1500), (W, 1500)])
        ctx.fill()
        # drip forming on the canopy edge, then falling
        dx = 612
        if t >= self.t_seat - 0.3:
            if t < self.t_drip:
                r = 5 + 11 * ramp(t, self.t_seat - 0.3, self.t_drip)
                glow(ctx, dx, 372 + r, r * 4, "#cfe3f0", 0.10)
                setc(ctx, "#cfe3f0", 0.85)
                ctx.save()
                ctx.translate(dx, 372 + r * 0.9)
                ctx.scale(r * 0.8, r * 1.15)
                ctx.arc(0, 0, 1, 0, TAU)
                ctx.restore()
                ctx.fill()
            else:
                age = t - self.t_drip
                y = 380 + 2600 * age * age + 300 * age
                if y < H + 60:
                    setc(ctx, "#dcecf6", 0.8)
                    ctx.save()
                    ctx.translate(dx, y)
                    ctx.scale(12, 22)
                    ctx.arc(0, 0, 1, 0, TAU)
                    ctx.restore()
                    ctx.fill()
                    setc(ctx, "#dcecf6", 0.22)
                    ctx.rectangle(dx - 2, y - min(220, 2600 * age * age), 4, min(220, 2600 * age * age))
                    ctx.fill()
                r2 = 3 + 4 * ramp(t, self.t_drip + 0.4, self.t_drip + 2.5)
                setc(ctx, "#cfe3f0", 0.6)
                oval(ctx, dx, 372 + r2, r2 * 0.8, r2 * 1.1)
                ctx.fill()
        # fingers curling over the canopy edge, from above
        fa = ramp(t, self.t_neck - 0.15, self.t_neck + 0.9)
        if fa > 0:
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.set_line_join(cairo.LINE_JOIN_ROUND)
            for k, (fx0, sc) in enumerate(((536, 0.85), (580, 1.0), (626, 1.04), (672, 0.9))):
                segs = [(64 * sc, -4 + k * 2), (52 * sc, 16 - k * 6), (40 * sc, 34 - k * 14)]
                x, y = fx0, 290.0
                pts = [(x, y)]
                for ln, bd in segs:
                    ang = math.radians(bd)
                    x += math.sin(ang) * ln * fa
                    y += math.cos(ang) * ln * fa
                    pts.append((x, y))
                ws = (34, 28, 22)
                for j in range(3):
                    setc(ctx, "#000000", 0.98)
                    ctx.set_line_width(ws[j] * sc)
                    ctx.move_to(*pts[j])
                    ctx.line_to(*pts[j + 1])
                    ctx.stroke()
                    ctx.arc(pts[j + 1][0], pts[j + 1][1], ws[j] * sc * 0.56, 0, TAU)
                    ctx.fill()
                # pale nail at the tip
                tx, ty = pts[-1]
                setc(ctx, "#4a4540", 0.85 * fa)
                ctx.save()
                ctx.translate(tx, ty - 4)
                ctx.rotate(math.radians(-segs[-1][1]))
                oval(ctx, 0, 0, 7 * sc, 11 * sc)
                ctx.fill()
                ctx.restore()
                setc(ctx, "#ffc27a", 0.18 * fa)
                ctx.set_line_width(2.5)
                ctx.move_to(pts[1][0] + 14 * sc, pts[1][1] - 20)
                ctx.line_to(pts[2][0] + 12 * sc, pts[2][1])
                ctx.stroke()


# ----------------------------------------------------------------- File 012 (elevator / B2) scenes
def ui_font(ctx, size, bold=False, family="Inter"):
    ctx.select_font_face(family, cairo.FONT_SLANT_NORMAL,
                         cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)


def text_at(ctx, x, y, s, col, a=1.0, align="left"):
    e = extents(ctx, s)
    if align == "center":
        x = x - e.width / 2 - e.x_bearing
    elif align == "right":
        x = x - e.x_advance
    setc(ctx, col, a)
    ctx.move_to(x, y)
    ctx.show_text(s)
    return e


def elevator_glyph(ctx, x, y, s, col, a=1.0):
    """Small elevator icon: a box with an up and a down triangle."""
    setc(ctx, col, a)
    ctx.set_line_width(max(2, s * 0.09))
    rrect(ctx, x, y, s, s, s * 0.18)
    ctx.stroke()
    poly(ctx, [(x + s * 0.5, y + s * 0.16), (x + s * 0.74, y + s * 0.42), (x + s * 0.26, y + s * 0.42)])
    ctx.fill()
    poly(ctx, [(x + s * 0.5, y + s * 0.84), (x + s * 0.74, y + s * 0.58), (x + s * 0.26, y + s * 0.58)])
    ctx.fill()


FLOORS_DOWN = ["11", "10", "9", "8", "7", "6", "5", "4", "3", "2", "L", "B1", "B2"]


class FobLog(Scene):
    """Dark entry hall at 3 AM. A hand holds a phone open on the building's resident app:
    the key-fob log, every night Floor 11 to B2 at 3:12 and back at 3:52. Behind it, on the
    wall by the door, the keys and the fob hang on their hook."""
    has_dynamic = True
    fog = 0.2
    push = 0.05
    vignette = 0.8
    PX, PY, PW, PH = 250, 560, 580, 1180
    RACK = (650, 360)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#07090d", 1), (0.5, "#0b0e14", 1), (1, "#050608", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        # the front door at the left, a thin line of hallway light under it
        setc(ctx, "#0e1219")
        ctx.rectangle(0, 120, 230, 1700)
        ctx.fill()
        setc(ctx, "#151a23")
        ctx.rectangle(230, 120, 18, 1700)
        ctx.fill()
        setc(ctx, "#1b212b")
        oval(ctx, 196, 900, 14, 14)
        ctx.fill()
        setc(ctx, "#d9b56a", 0.5)
        ctx.rectangle(0, 1812, 230, 5)
        ctx.fill()
        # peephole glint
        glow(ctx, 118, 620, 30, "#d9c08a", 0.25)
        setc(ctx, "#2a2f38")
        oval(ctx, 118, 620, 7, 7)
        ctx.fill()
        # light switch plate
        setc(ctx, "#161b24")
        rrect(ctx, 300, 560, 54, 86, 6)
        ctx.fill()
        # the key rack: a small board with three hooks
        rx, ry = self.RACK
        glow(ctx, rx + 120, ry + 80, 260, "#3b5a86", 0.10)
        setc(ctx, "#1d1712")
        rrect(ctx, rx, ry, 250, 54, 8)
        ctx.fill()
        setc(ctx, "#2b231b")
        rrect(ctx, rx + 6, ry + 6, 238, 10, 4)
        ctx.fill()
        for i, hx in enumerate((rx + 50, rx + 125, rx + 200)):
            setc(ctx, "#3a3f47")
            ctx.set_line_width(7)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.move_to(hx, ry + 44)
            ctx.line_to(hx, ry + 78)
            ctx.arc_negative(hx + 12, ry + 78, 12, math.pi, 0)
            ctx.stroke()
        # keys on the middle hook: ring, two keys, the fob
        kx, ky = rx + 125, ry + 96
        setc(ctx, "#59606b")
        ctx.set_line_width(5)
        oval(ctx, kx + 4, ky + 6, 22, 22)
        ctx.stroke()
        for ang, ln in ((-20, 92), (12, 80)):
            ctx.save()
            ctx.translate(kx + 4, ky + 26)
            ctx.rotate(math.radians(ang))
            setc(ctx, "#6a707a")
            rrect(ctx, -13, 0, 26, 30, 8)
            ctx.fill()
            ctx.rectangle(-5, 28, 10, ln - 28)
            ctx.fill()
            for j in range(3):
                ctx.rectangle(5, 44 + j * 12, 7, 6)
                ctx.fill()
            ctx.restore()
        ctx.save()
        ctx.translate(kx - 6, ky + 30)
        ctx.rotate(math.radians(-6))
        setc(ctx, "#121418")
        ctx.move_to(0, 0)
        ctx.curve_to(30, 0, 34, 20, 30, 70)
        ctx.curve_to(26, 104, -26, 104, -30, 70)
        ctx.curve_to(-34, 20, -30, 0, 0, 0)
        ctx.close_path()
        ctx.fill()
        setc(ctx, "#262a31")
        ctx.set_line_width(3)
        ctx.move_to(0, 0)
        ctx.curve_to(30, 0, 34, 20, 30, 70)
        ctx.curve_to(26, 104, -26, 104, -30, 70)
        ctx.curve_to(-34, 20, -30, 0, 0, 0)
        ctx.stroke()
        self.fob_led = (kx - 6 + 0, ky + 30 + 56)
        ctx.restore()
        # the phone, held low in a silhouetted hand
        self.phone(ctx)

    def phone(self, ctx):
        PX, PY, PW, PH = self.PX, self.PY, self.PW, self.PH
        glow(ctx, PX + PW / 2, PY + 380, 760, "#6f8fc4", 0.16)
        setc(ctx, "#0a0b0d")
        rrect(ctx, PX - 14, PY - 14, PW + 28, PH + 28, 78)
        ctx.fill()
        setc(ctx, "#1b1d21")
        ctx.set_line_width(3)
        rrect(ctx, PX - 14, PY - 14, PW + 28, PH + 28, 78)
        ctx.stroke()
        sx, sy, sw, sh = PX + 8, PY + 8, PW - 16, PH - 16
        self.screen = (sx, sy, sw, sh)
        ctx.save()
        rrect(ctx, sx, sy, sw, sh, 64)
        ctx.clip()
        ctx.set_source(vgrad(ctx, 0, sy, 0, sy + sh, [(0, "#10141c", 1), (1, "#0b0e14", 1)]))
        ctx.paint()
        # status bar
        ui_font(ctx, 26, True)
        text_at(ctx, sx + 56, sy + 58, "3:12", "#e8ebf0")
        setc(ctx, "#e8ebf0")
        rrect(ctx, sx + sw - 108, sy + 38, 46, 22, 5)
        ctx.set_line_width(2.5)
        ctx.stroke()
        rrect(ctx, sx + sw - 104, sy + 42, 20, 14, 3)
        ctx.fill()
        setc(ctx, "#0a0a0c")
        rrect(ctx, sx + sw / 2 - 70, sy + 22, 140, 38, 19)
        ctx.fill()
        # app header
        ui_font(ctx, 24, True)
        text_at(ctx, sx + 48, sy + 140, "RESIDENT ACCESS", "#7f8a9c")
        ui_font(ctx, 64, True)
        text_at(ctx, sx + 46, sy + 214, "Unit 11F", "#f1f3f6")
        ui_font(ctx, 26)
        text_at(ctx, sx + 48, sy + 262, "Key fob activity", "#9aa4b4")
        setc(ctx, "#232a36")
        ctx.rectangle(sx + 40, sy + 292, sw - 80, 2)
        ctx.fill()
        ctx.restore()
        # thumb and fingers wrapping the phone edges
        setc(ctx, "#020203")
        ctx.move_to(PX - 40, PY + PH - 80)
        ctx.curve_to(PX - 30, PY + 700, PX - 10, PY + 660, PX + 22, PY + 690)
        ctx.curve_to(PX + 44, PY + 720, PX + 30, PY + 860, PX + 10, PY + 960)
        ctx.line_to(PX + 120, PY + PH + 60)
        ctx.line_to(PX - 80, PY + PH + 200)
        ctx.close_path()
        ctx.fill()
        for i, fy in enumerate((PY + 600, PY + 720, PY + 840)):
            ctx.save()
            ctx.translate(PX + PW + 6, fy)
            ctx.rotate(math.radians(-8 + i * 4))
            oval(ctx, 0, 0, 34, 50)
            ctx.fill()
            ctx.restore()
        ctx.rectangle(PX + PW - 10, PY + 560, 80, 700)
        ctx.fill()

    ROWS = [("Dec 29", "11", "B2", "3:12 AM"), ("Dec 29", "B2", "11", "3:52 AM"),
            ("Dec 28", "11", "B2", "3:12 AM"), ("Dec 28", "B2", "11", "3:52 AM"),
            ("Dec 27", "11", "B2", "3:12 AM"), ("Dec 27", "B2", "11", "3:52 AM"),
            ("Dec 26", "11", "B2", "3:12 AM"), ("Dec 26", "B2", "11", "3:52 AM")]

    def dynamic(self, ctx, t):
        sx, sy, sw, sh = self.screen
        ctx.save()
        rrect(ctx, sx, sy, sw, sh, 64)
        ctx.clip()
        y0 = sy + 320
        rh = 112
        for i, (day, a, b, tm) in enumerate(self.ROWS):
            k = ramp(t, 0.25 + i * 0.16, 0.5 + i * 0.16)
            if k <= 0:
                continue
            y = y0 + i * rh + (1 - k) * 24
            if i % 2 == 0:
                setc(ctx, "#ff3b30", 0.07 * k)
                ctx.rectangle(sx + 24, y - 6, sw - 48, rh - 10)
                ctx.fill()
            elevator_glyph(ctx, sx + 48, y + 18, 54, "#9fb0c8", 0.9 * k)
            ui_font(ctx, 30, True)
            text_at(ctx, sx + 128, y + 42, "Elevator A", "#eef1f5", k)
            ui_font(ctx, 26)
            text_at(ctx, sx + 128, y + 82, f"Floor {a}  \u2192  {b}", "#a7b0be", k)
            ui_font(ctx, 30, True)
            red = i % 2 == 0
            pulse = 0.75 + 0.25 * math.sin(t * 4.0 + i)
            text_at(ctx, sx + sw - 44, y + 42, tm, "#ff5a4f" if red else "#eef1f5", k * (pulse if red else 1.0), "right")
            ui_font(ctx, 24)
            text_at(ctx, sx + sw - 44, y + 80, day, "#7f8a9c", k, "right")
            setc(ctx, "#1d232d", k)
            ctx.rectangle(sx + 40, y + rh - 14, sw - 80, 2)
            ctx.fill()
        ctx.restore()
        # the fob's little LED, blinking as if it were just used
        lx, ly = self.fob_led
        k = 0.5 + 0.5 * math.sin(t * 2.6)
        if (t % 2.2) < 0.18:
            k = 1.0
        glow(ctx, lx, ly, 26, "#4f9dff", 0.35 * k)
        setc(ctx, "#7cb6ff", 0.6 + 0.4 * k)
        oval(ctx, lx, ly, 4, 4)
        ctx.fill()

    def camera(self, t):
        # drift toward the key rack while the line about the hook plays, then settle back
        a = self.line_start(2)
        b = self.line_start(3)
        k = ramp(t, a - 0.2, a + 1.4) * (1 - ramp(t, b + 0.4, b + 2.4))
        base = 1.0 + self.push * smooth(t / max(self.dur, 0.01))
        z = base + 0.22 * k
        fx = 0.5 + (0.6 - 0.5) * k
        fy = 0.52 + (0.42 - 0.52) * k
        return z, fx, fy


class ElevatorCCTV(Scene):
    """The night doorman's monitor: the elevator camera, high in the corner, looking down
    into the car. Timestamps, a floor readout, and a barefoot figure in a hoodie."""
    has_dynamic = True
    fog = 0.12
    push = 0.12
    focus = (0.5, 0.47)
    vignette = 0.8
    SX, SY, SW, SH = 110, 400, 860, 645
    INK = "#c9d3c6"

    # ------------------------------------------------ CCTV projection
    CAM = (0.92, -2.25, 0.04)
    YAW = -0.5
    PITCH = 0.66
    FOC = 380.0

    def pj(self, X, Y, Z):
        x, y, z = X - self.CAM[0], Y - self.CAM[1], Z - self.CAM[2]
        ca, sa = math.cos(self.YAW), math.sin(self.YAW)
        x, z = ca * x - sa * z, sa * x + ca * z
        cp, sp = math.cos(self.PITCH), math.sin(self.PITCH)
        y, z = cp * y - sp * z, sp * y + cp * z
        z = max(z, 0.05)
        return (self.SX + self.SW * 0.5 + self.FOC * x / z, self.SY + self.SH * 0.42 + self.FOC * y / z)

    def q(self, ctx, pts):
        poly(ctx, [self.pj(*p) for p in pts])

    def feed_static(self, ctx):
        """The elevator car as the camera sees it (drawn inside the screen clip)."""
        SX, SY, SW, SH = self.SX, self.SY, self.SW, self.SH
        setc(ctx, "#1a1f1b")
        ctx.rectangle(SX, SY, SW, SH)
        ctx.fill()
        XL, XR, ZB, ZF, YC = -1.0, 1.0, 0.0, 1.5, -2.3
        # floor
        self.q(ctx, [(XL, 0, ZB), (XR, 0, ZB), (XR, 0, ZF), (XL, 0, ZF)])
        setc(ctx, "#3a423c")
        ctx.fill()
        # floor tiles
        setc(ctx, "#2c332e", 0.9)
        ctx.set_line_width(2)
        for i in range(1, 6):
            x = XL + i * (XR - XL) / 6
            ctx.move_to(*self.pj(x, 0, ZB))
            ctx.line_to(*self.pj(x, 0, ZF))
            ctx.stroke()
        for i in range(1, 5):
            z = ZB + i * (ZF - ZB) / 5
            ctx.move_to(*self.pj(XL, 0, z))
            ctx.line_to(*self.pj(XR, 0, z))
            ctx.stroke()
        # left side wall
        self.q(ctx, [(XL, YC, ZB), (XL, YC, ZF), (XL, 0, ZF), (XL, 0, ZB)])
        setc(ctx, "#59625a")
        ctx.fill()
        for i in range(1, 4):
            z = ZB + i * (ZF - ZB) / 4
            setc(ctx, "#454d46")
            ctx.set_line_width(2.5)
            ctx.move_to(*self.pj(XL, YC, z))
            ctx.line_to(*self.pj(XL, 0, z))
            ctx.stroke()
        # handrail on the left wall
        a, b = self.pj(XL + 0.06, -0.95, ZB + 0.1), self.pj(XL + 0.06, -0.95, ZF - 0.12)
        setc(ctx, "#8d978c")
        ctx.set_line_width(9)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(*a)
        ctx.line_to(*b)
        ctx.stroke()
        # front wall with the doors
        self.q(ctx, [(XL, YC, ZF), (XR, YC, ZF), (XR, 0, ZF), (XL, 0, ZF)])
        setc(ctx, "#4c554e")
        ctx.fill()
        self.q(ctx, [(-0.62, -2.05, ZF), (0.62, -2.05, ZF), (0.62, 0, ZF), (-0.62, 0, ZF)])
        setc(ctx, "#7c867b")
        ctx.fill()
        setc(ctx, "#5a6359")
        ctx.set_line_width(3)
        ctx.move_to(*self.pj(0, -2.05, ZF))
        ctx.line_to(*self.pj(0, 0, ZF))
        ctx.stroke()
        # brushed streaks on the doors
        for i in range(14):
            x = -0.58 + i * 0.085
            setc(ctx, "#8e988c", 0.25)
            ctx.set_line_width(1.5)
            ctx.move_to(*self.pj(x, -2.0, ZF))
            ctx.line_to(*self.pj(x, -0.05, ZF))
            ctx.stroke()
        # button panel beside the doors
        self.q(ctx, [(0.72, -1.45, ZF), (0.9, -1.45, ZF), (0.9, -0.75, ZF), (0.72, -0.75, ZF)])
        setc(ctx, "#2f3630")
        ctx.fill()
        for j in range(6):
            bx, by = self.pj(0.81, -1.37 + j * 0.11, ZF)
            setc(ctx, "#a7b1a5", 0.8)
            oval(ctx, bx, by, 4, 3)
            ctx.fill()
        # right wall (only the part in view)
        self.q(ctx, [(XR, YC, 0.55), (XR, YC, ZF), (XR, 0, ZF), (XR, 0, 0.55)])
        setc(ctx, "#4f5851")
        ctx.fill()
        # ceiling light falloff
        lx, ly = self.pj(0, -0.3, 0.75)
        glow(ctx, lx, ly, 420, "#dfe8dc", 0.16)
        # scanlines and lens vignette
        for y in range(int(SY), int(SY + SH), 4):
            setc(ctx, "#000000", 0.16)
            ctx.rectangle(SX, y, SW, 1.6)
            ctx.fill()
        ctx.set_source(rgrad(SX + SW / 2, SY + SH / 2, SW * 0.25, SW * 0.72,
                             [(0, "#000000", 0), (1, "#000000", 0.75)]))
        ctx.rectangle(SX, SY, SW, SH)
        ctx.fill()

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#050607", 1), (0.6, "#0a0b0c", 1), (1, "#060504", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        # lobby wall: marble-ish panels in the dark
        for i in range(5):
            setc(ctx, "#0e1012" if i % 2 else "#0c0d0f")
            ctx.rectangle(i * 216, 0, 216, 1180)
            ctx.fill()
        # monitor
        SX, SY, SW, SH = self.SX, self.SY, self.SW, self.SH
        glow(ctx, SX + SW / 2, SY + SH / 2, 760, "#9fb8a2", 0.15)
        setc(ctx, "#121314")
        rrect(ctx, SX - 46, SY - 46, SW + 92, SH + 110, 24)
        ctx.fill()
        setc(ctx, "#1f2123")
        ctx.set_line_width(3)
        rrect(ctx, SX - 46, SY - 46, SW + 92, SH + 110, 24)
        ctx.stroke()
        ui_font(ctx, 20, True)
        text_at(ctx, SX + SW / 2, SY + SH + 44, "SECURITY", "#3a3d40", 1, "center")
        setc(ctx, "#4fd16b", 0.8)
        oval(ctx, SX + SW + 10, SY + SH + 38, 5, 5)
        ctx.fill()
        # stand and desk
        setc(ctx, "#0f1011")
        poly(ctx, [(SX + SW / 2 - 60, SY + SH + 64), (SX + SW / 2 + 60, SY + SH + 64),
                   (SX + SW / 2 + 110, 1192), (SX + SW / 2 - 110, 1192)])
        ctx.fill()
        ctx.set_source(vgrad(ctx, 0, 1180, 0, H, [(0, "#2a2119", 1), (0.08, "#1a140f", 1), (1, "#0a0806", 1)]))
        ctx.rectangle(0, 1180, W, H - 1180)
        ctx.fill()
        setc(ctx, "#3a2e22")
        ctx.rectangle(0, 1176, W, 6)
        ctx.fill()
        # paper cup and a logbook on the desk
        setc(ctx, "#0b0907")
        poly(ctx, [(150, 1250), (232, 1250), (222, 1390), (160, 1390)])
        ctx.fill()
        setc(ctx, "#15110d")
        rrect(ctx, 140, 1238, 102, 18, 4)
        ctx.fill()
        ctx.save()
        ctx.translate(330, 1420)
        ctx.rotate(math.radians(-6))
        setc(ctx, "#0d0b09")
        ctx.rectangle(0, 0, 300, 200)
        ctx.fill()
        setc(ctx, "#1a1510")
        for j in range(6):
            ctx.rectangle(20, 30 + j * 26, 240, 3)
            ctx.fill()
        ctx.restore()
        # the doorman's hand on the mouse
        setc(ctx, "#020202")
        oval(ctx, 820, 1330, 54, 36)
        ctx.fill()
        ctx.move_to(770, 1340)
        ctx.curve_to(780, 1300, 860, 1290, 880, 1320)
        ctx.line_to(1100, 1460)
        ctx.line_to(1100, 1620)
        ctx.line_to(820, 1420)
        ctx.close_path()
        ctx.fill()
        for i in range(4):
            ctx.save()
            ctx.translate(782 + i * 22, 1300 - (i % 3) * 4)
            ctx.rotate(math.radians(-18))
            oval(ctx, 0, 0, 10, 26)
            ctx.fill()
            ctx.restore()
        # feed
        ctx.save()
        ctx.rectangle(SX, SY, SW, SH)
        ctx.clip()
        self.feed_static(ctx)
        ctx.restore()

    def person(self, ctx, X, Z, col, a=1.0, dusty=0.0, head_up=0.0):
        """Silhouette standing in the car, seen from the high corner camera."""
        P = self.pj
        sh = P(X, 0, Z)
        ctx.save()
        ctx.translate(sh[0], sh[1])
        ctx.scale(1.0, 0.35)
        glow(ctx, 0, 0, 70, "#000000", 0.55 * a)
        ctx.restore()
        hips = [P(X - 0.15, -0.9, Z), P(X + 0.15, -0.9, Z)]
        knees = [P(X - 0.11, -0.47, Z + 0.02), P(X + 0.11, -0.47, Z + 0.02)]
        feet = [P(X - 0.1, -0.04, Z + 0.05), P(X + 0.1, -0.04, Z + 0.05)]
        for h, k, f in zip(hips, knees, feet):
            limb(ctx, [h, k, f], 20, col, a)
        # bare feet, pale in the camera
        for f in feet:
            setc(ctx, "#b8c2b5", 0.85 * a)
            oval(ctx, f[0] - 2, f[1] + 3, 11, 6)
            ctx.fill()
            if dusty > 0:
                setc(ctx, "#8f978d", 0.9 * a * dusty)
                oval(ctx, f[0], f[1] - 4, 16, 11)
                ctx.fill()
                for j in range(5):
                    setc(ctx, "#a3ab9f", 0.6 * a * dusty)
                    oval(ctx, f[0] + (j - 2) * 6, f[1] - 14 - (j % 2) * 5, 3, 3)
                    ctx.fill()
        # hoodie torso
        s = [P(X - 0.24, -1.42, Z), P(X + 0.24, -1.42, Z)]
        setc(ctx, col, a)
        poly(ctx, [s[0], s[1], P(X + 0.2, -0.82, Z), P(X - 0.2, -0.82, Z)])
        ctx.fill()
        for side, sp in ((-1, s[0]), (1, s[1])):
            limb(ctx, [sp, P(X + side * 0.28, -1.05, Z + 0.03), P(X + side * 0.25, -0.72, Z + 0.06)], 17, col, a)
        # head with the hood up
        hc = P(X, -1.6, Z - 0.02 * head_up)
        hl, hr = P(X - 0.12, -1.6, Z), P(X + 0.12, -1.6, Z)
        r = max(10.0, math.hypot(hr[0] - hl[0], hr[1] - hl[1]) / 2)
        setc(ctx, col, a)
        oval(ctx, hc[0], hc[1], r * 0.95, r)
        ctx.fill()
        poly(ctx, [(hc[0] - r * 0.95, hc[1]), (hc[0] + r * 0.95, hc[1]), s[1], s[0]])
        ctx.fill()

    def dynamic(self, ctx, t):
        SX, SY, SW, SH = self.SX, self.SY, self.SW, self.SH
        tl = self.tm["lines"]
        t_load = self.word_time("loaded", 1, self.line_start(1) + 1.0)
        t_me = self.word_time("me", 2, self.line_start(2) + 0.3)
        t_down = self.line_start(3)
        t_forty = self.line_start(4)
        t_week = self.line_start(5)
        rng = np.random.default_rng(int(t * 30) + 7)
        ctx.save()
        ctx.rectangle(SX, SY, SW, SH)
        ctx.clip()
        mono = "Anonymous Pro"
        if t < t_load:
            # frozen first frame, dimmed, with a loading bar
            setc(ctx, "#000000", 0.55)
            ctx.rectangle(SX, SY, SW, SH)
            ctx.fill()
            k = ramp(t, 0.3, t_load)
            setc(ctx, "#2b322c")
            ctx.rectangle(SX + 230, SY + SH / 2 - 8, 400, 16)
            ctx.fill()
            setc(ctx, self.INK)
            ctx.rectangle(SX + 230, SY + SH / 2 - 8, 400 * k, 16)
            ctx.fill()
            ui_font(ctx, 26, True, mono)
            text_at(ctx, SX + SW / 2, SY + SH / 2 - 30, "LOADING  CAM 02  12-29", self.INK, 0.9, "center")
            ctx.restore()
            return
        # which night / which clip are we looking at
        day, hh, mm = 29, 3, 12
        seconds = t - t_load
        present, dusty, X, Z = False, 0.0, 0.0, 1.12
        floor = "11"
        if t >= t_me:
            present = True
            k = ramp(t, t_me - 0.1, t_me + 1.2)
            Z = 1.42 - 0.3 * k
            X = 0.0
        if t >= t_down:
            idx = int(min(len(FLOORS_DOWN) - 1, (t - t_down) / max(t_forty - t_down, 0.1) * len(FLOORS_DOWN)))
            floor = FLOORS_DOWN[idx]
        if t >= t_forty:
            mm = 52
            seconds = t - t_forty
            dusty = ramp(t, t_forty + 0.6, t_forty + 1.6)
            X, Z = 0.0, 1.12
            k = (t - t_forty) / max(t_week - t_forty, 0.1)
            floor = list(reversed(FLOORS_DOWN))[int(min(12, k * 13))]
        if t >= t_week:
            # flick back through the week, one night per beat
            span = max(self.dur - t_week - 0.4, 0.5)
            n = int(min(13, (t - t_week) / span * 14))
            day = 29 - n // 2
            down = n % 2 == 0
            mm = 12 if down else 52
            dusty = 0.0 if down else 1.0
            floor = "11" if down else "B2"
            seconds = ((t - t_week) % (span / 14)) * 6
        if present:
            self.person(ctx, X, Z, "#050605", 0.96, dusty)
        # video noise: a rolling band and sparse speckle
        band = (t * 140) % (SH + 200) - 100
        setc(ctx, "#dfe8dc", 0.05)
        ctx.rectangle(SX, SY + band, SW, 60)
        ctx.fill()
        for _ in range(40):
            setc(ctx, "#dfe8dc", rng.uniform(0.05, 0.22))
            ctx.rectangle(SX + rng.uniform(0, SW), SY + rng.uniform(0, SH), rng.uniform(2, 9), 1.5)
            ctx.fill()
        # static bursts on the cuts
        for tc in (t_load, t_forty):
            if tc <= t < tc + 0.35:
                for _ in range(320):
                    setc(ctx, "#dfe8dc", rng.uniform(0.1, 0.6))
                    ctx.rectangle(SX + rng.uniform(0, SW), SY + rng.uniform(0, SH), rng.uniform(4, 40), 2)
                    ctx.fill()
        # overlays
        ui_font(ctx, 30, True, mono)
        text_at(ctx, SX + 26, SY + 48, "CAM 02  ELEV A", self.INK, 0.95)
        if int(t * 2) % 2 == 0:
            setc(ctx, "#ff3b30", 0.9)
            oval(ctx, SX + SW - 120, SY + 38, 9, 9)
            ctx.fill()
        text_at(ctx, SX + SW - 26, SY + 48, "REC", self.INK, 0.95, "right")
        ss = int(seconds) % 60
        text_at(ctx, SX + 26, SY + SH - 30, f"12-{day:02d}-2026  {hh:02d}:{mm:02d}:{ss:02d}", self.INK, 0.95)
        ui_font(ctx, 44, True, mono)
        text_at(ctx, SX + SW - 26, SY + SH - 30, f"FLR {floor}", "#ffd26a", 0.95, "right")
        ctx.restore()
        # monitor glass reflection
        setc(ctx, "#ffffff", 0.025)
        poly(ctx, [(SX, SY), (SX + 260, SY), (SX + 60, SY + SH), (SX, SY + SH)])
        ctx.fill()


class ElevatorDown(Scene):
    """Inside the car, facing the doors. The floor readout falls 11 to B2; then the doors
    slide apart on a dark concrete level of chain-link cages."""
    has_dynamic = True
    fog = 0.12
    push = 0.1
    focus = (0.5, 0.5)
    vignette = 0.85
    DX0, DX1, DY0, DY1 = 280, 800, 560, 1620

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        fill_bg(ctx, W, H, "#0b0c0d")
        DX0, DX1, DY0, DY1 = self.DX0, self.DX1, self.DY0, self.DY1
        # ceiling and light panel
        poly(ctx, [(0, 0), (W, 0), (DX1 + 60, 300), (DX0 - 60, 300)])
        ctx.set_source(vgrad(ctx, 0, 0, 0, 300, [(0, "#d9dcd6", 1), (1, "#6f726d", 1)]))
        ctx.fill()
        # side walls, brushed steel, converging to the door wall
        for side in (-1, 1):
            if side < 0:
                pts = [(0, 0), (DX0 - 60, 300), (DX0 - 60, DY1 + 60), (0, H)]
                gx0, gx1 = 0, DX0 - 60
            else:
                pts = [(W, 0), (DX1 + 60, 300), (DX1 + 60, DY1 + 60), (W, H)]
                gx0, gx1 = W, DX1 + 60
            poly(ctx, pts)
            g = cairo.LinearGradient(gx0, 0, gx1, 0)
            g.add_color_stop_rgba(0, *hexc("#3d403f")[:3], 1)
            g.add_color_stop_rgba(1, *hexc("#73767a")[:3], 1)
            ctx.set_source(g)
            ctx.fill()
            # brushing
            ctx.save()
            poly(ctx, pts)
            ctx.clip()
            for i in range(80):
                y = rng.uniform(0, H)
                setc(ctx, "#a7aaae" if rng.random() < 0.5 else "#2a2c2e", rng.uniform(0.05, 0.14))
                ctx.set_line_width(rng.uniform(1, 3))
                x0 = 0 if side < 0 else W
                x1 = DX0 - 60 if side < 0 else DX1 + 60
                yy = 300 + (y - 300) * 1.0
                ctx.move_to(x0, y)
                ctx.line_to(x1, 300 + (y - 0) * (DY1 + 60 - 300) / H)
                ctx.stroke()
            ctx.restore()
            # handrail
            setc(ctx, "#b8bbbe")
            ctx.set_line_width(22)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            if side < 0:
                ctx.move_to(-20, 1420)
                ctx.line_to(DX0 - 70, 1150)
            else:
                ctx.move_to(W + 20, 1420)
                ctx.line_to(DX1 + 70, 1150)
            ctx.stroke()
            setc(ctx, "#5e6164")
            ctx.set_line_width(6)
            if side < 0:
                ctx.move_to(-20, 1434)
                ctx.line_to(DX0 - 70, 1160)
            else:
                ctx.move_to(W + 20, 1434)
                ctx.line_to(DX1 + 70, 1160)
            ctx.stroke()
        # front wall around the doors
        setc(ctx, "#565a5c")
        ctx.rectangle(DX0 - 60, 300, DX1 - DX0 + 120, DY1 - 240)
        ctx.fill()
        # floor
        poly(ctx, [(0, H), (DX0 - 60, DY1 + 60), (DX1 + 60, DY1 + 60), (W, H)])
        setc(ctx, "#1b1c1d")
        ctx.fill()
        # button panel on the right of the doors
        px, py = DX1 + 6, 860
        setc(ctx, "#2b2e30")
        rrect(ctx, px, py, 46, 300, 6)
        ctx.fill()
        for j in range(8):
            setc(ctx, "#8a8e92")
            oval(ctx, px + 23, py + 26 + j * 36, 11, 11)
            ctx.fill()
        self.b2_button = (px + 23, py + 26 + 7 * 36)
        # floor readout above the doors
        setc(ctx, "#050505")
        rrect(ctx, 400, 360, 280, 150, 14)
        ctx.fill()
        setc(ctx, "#2a2c2e")
        ctx.set_line_width(4)
        rrect(ctx, 400, 360, 280, 150, 14)
        ctx.stroke()
        # door frame
        setc(ctx, "#2d3032")
        ctx.rectangle(DX0 - 18, DY0 - 18, DX1 - DX0 + 36, DY1 - DY0 + 18)
        ctx.fill()

    def beyond(self, ctx, gap):
        """What the doors open on: B2, cold and dark, chain-link and one bulb."""
        DX0, DX1, DY0, DY1 = self.DX0, self.DX1, self.DY0, self.DY1
        cx = (DX0 + DX1) / 2
        ctx.save()
        ctx.rectangle(cx - gap / 2, DY0, gap, DY1 - DY0)
        ctx.clip()
        ctx.set_source(vgrad(ctx, 0, DY0, 0, DY1, [(0, "#030405", 1), (0.6, "#080a0c", 1), (1, "#14161a", 1)]))
        ctx.paint()
        vx, vy = cx, 1000
        glow(ctx, vx + 30, vy - 150, 220, "#c9a66a", 0.14)
        setc(ctx, "#e8cf96", 0.7)
        oval(ctx, vx + 30, vy - 150, 6, 8)
        ctx.fill()
        # aisle floor and cage fronts in perspective
        poly(ctx, [(DX0, DY1), (DX1, DY1), (vx + 40, vy + 40), (vx - 40, vy + 40)])
        setc(ctx, "#1d2024")
        ctx.fill()
        setc(ctx, "#566069", 0.35)
        ctx.set_line_width(1.2)
        for side in (-1, 1):
            xe = DX0 if side < 0 else DX1
            for i in range(26):
                f = i / 25
                x = xe + (vx + side * 40 - xe) * f
                ctx.move_to(x, DY0 + (vy - 60 - DY0) * f)
                ctx.line_to(x, DY1 + (vy + 40 - DY1) * f)
                ctx.stroke()
            for i in range(-12, 22):
                y0 = DY0 + i * 46
                ctx.move_to(xe, y0)
                ctx.line_to(vx + side * 40, vy - 10 + i * 3)
                ctx.stroke()
            # posts
            for f in (0.0, 0.35, 0.6, 0.78):
                x = xe + (vx + side * 40 - xe) * f
                setc(ctx, "#0b0c0e")
                ctx.rectangle(x - 6 * (1 - f) - 1, DY0 + (vy - 60 - DY0) * f, 12 * (1 - f) + 2,
                              (DY1 + (vy + 40 - DY1) * f) - (DY0 + (vy - 60 - DY0) * f))
                ctx.fill()
        # a still shape inside the nearest cage on each side
        for side, f in ((-1, 0.2), (1, 0.5)):
            xe = DX0 if side < 0 else DX1
            x = xe + (vx + side * 40 - xe) * f - side * 30
            top = DY0 + (vy - 60 - DY0) * f + 120 * (1 - f)
            figure(ctx, x, top, 300 * (1 - f) + 60, "#000000", 0.92)
        ctx.restore()

    def dynamic(self, ctx, t):
        DX0, DX1, DY0, DY1 = self.DX0, self.DX1, self.DY0, self.DY1
        cx = (DX0 + DX1) / 2
        t_blink = self.word_time("blinked", 1, self.line_start(1) + 1.0)
        t_watch = self.word_time("watching", 1, t_blink + 1.0)
        t_open = self.word_time("opened", 2, self.line_start(2) + 0.5)
        # doors
        gap = 0.0
        if t >= t_open:
            gap = (DX1 - DX0) * smooth((t - t_open) / 1.6)
        if gap > 1:
            self.beyond(ctx, gap)
        for side in (-1, 1):
            w = (DX1 - DX0) / 2 - gap / 2
            if w <= 0:
                continue
            x = DX0 if side < 0 else cx + gap / 2
            if side < 0:
                x = DX0
                xr = DX0 + w
            else:
                x = cx + gap / 2
                xr = x + w
            g = cairo.LinearGradient(x, 0, xr, 0)
            g.add_color_stop_rgba(0, *hexc("#7d8185")[:3], 1)
            g.add_color_stop_rgba(0.5, *hexc("#a3a7ab")[:3], 1)
            g.add_color_stop_rgba(1, *hexc("#73777b")[:3], 1)
            ctx.set_source(g)
            ctx.rectangle(x, DY0, w, DY1 - DY0)
            ctx.fill()
            for i in range(int(w / 14)):
                setc(ctx, "#c4c8cc" if i % 3 else "#55595c", 0.12)
                ctx.set_line_width(1.5)
                ctx.move_to(x + 7 + i * 14, DY0)
                ctx.line_to(x + 7 + i * 14, DY1)
                ctx.stroke()
        # the narrator's faint reflection in the steel, split by the opening doors
        ctx.save()
        ctx.rectangle(DX0, DY0, (DX1 - DX0) / 2 - gap / 2, DY1 - DY0)
        ctx.rectangle(cx + gap / 2, DY0, (DX1 - DX0) / 2 - gap / 2, DY1 - DY0)
        ctx.clip()
        for side in (-1, 1):
            ctx.save()
            ctx.translate(side * gap / 2, 0)
            figure(ctx, cx, 760, 380, "#1e2022", 0.42)
            ctx.restore()
        ctx.restore()
        setc(ctx, "#3a3d40")
        ctx.set_line_width(3)
        if gap < 1:
            ctx.move_to(cx, DY0)
            ctx.line_to(cx, DY1)
            ctx.stroke()
        # floor readout
        if t < t_watch:
            fl, arrow = "11", ""
        else:
            span = max(t_open - t_watch - 0.2, 0.5)
            i = int(min(len(FLOORS_DOWN) - 1, (t - t_watch) / span * len(FLOORS_DOWN)))
            fl, arrow = FLOORS_DOWN[i], "\u25bc"
        lit = 0.35 if t < t_blink else 1.0
        ctx.select_font_face("Anton")
        ctx.set_font_size(112)
        glow(ctx, 540, 435, 150, "#ff8a2a", 0.18 * lit)
        e = extents(ctx, fl)
        setc(ctx, "#ffae3d", 0.95 * lit)
        ctx.move_to(560 - e.width / 2 - e.x_bearing, 490)
        ctx.show_text(fl)
        if arrow:
            ctx.select_font_face("DejaVu Sans")
            ctx.set_font_size(48)
            setc(ctx, "#ffae3d", 0.9 * lit * (0.6 + 0.4 * math.sin(t * 8)))
            ctx.move_to(424, 458)
            ctx.show_text(arrow)
        # the lit B2 button
        if t >= t_blink:
            bx, by = self.b2_button
            glow(ctx, bx, by, 34, "#ffb347", 0.45)
            setc(ctx, "#ffcf7a")
            oval(ctx, bx, by, 11, 11)
            ctx.fill()
        # before the blink the car is nearly dark; the blink itself is a black frame
        if t < t_blink:
            setc(ctx, "#000000", 0.62)
            ctx.rectangle(0, 0, self.W, self.H)
            ctx.fill()
        bk = 1 - abs((t - t_blink) / 0.18) if abs(t - t_blink) < 0.18 else 0.0
        if bk > 0:
            setc(ctx, "#000000", bk)
            ctx.rectangle(0, 0, self.W, self.H)
            ctx.fill()


class B2Cages(Scene):
    """B2: a low concrete aisle between chain-link storage cages, each with an apartment
    number and a barefoot neighbor standing inside, perfectly still. Near right, cage 11F
    stands open and swept clean. The elevator's light behind us narrows to nothing."""
    has_dynamic = True
    fog = 0.4
    push = 0.12
    focus = (0.55, 0.47)
    vignette = 0.85
    VP = (540, 790)
    F = 640.0
    XF, YF, YC = 1.3, 1.3, -1.25
    BAYS = [2.2, 4.0, 5.8, 7.6, 9.4, 11.2, 13.0, 14.8]
    LEFT = ["10C", "9A", "12B", "8D", "14A", "7C", "6B"]
    RIGHT = ["11F", "11E", "13B", "6A", "10F", "9D", "5C"]

    def pr(self, X, Y, Z):
        return (self.VP[0] + self.F * X / Z, self.VP[1] + self.F * Y / Z)

    def quad(self, ctx, pts):
        poly(ctx, [self.pr(*p) for p in pts])

    def mesh(self, ctx, X, z0, z1, a=0.5, col="#8a96a3", step=0.16):
        """Chain-link on the plane x = X between z0 and z1."""
        YF, YC = self.YF, self.YC
        ctx.save()
        self.quad(ctx, [(X, YC + 0.05, z0), (X, YC + 0.05, z1), (X, YF, z1), (X, YF, z0)])
        ctx.clip()
        setc(ctx, col, a)
        ctx.set_line_width(1.1)
        n = int((z1 - z0 + (YF - YC)) / step) + 2
        for i in range(-n, n):
            c = z0 + i * step
            for sgn in (1, -1):
                za, zb = c, c + sgn * (YF - YC)
                ya, yb = YC, YF
                zmin = 0.6
                if za < zmin and zb < zmin:
                    continue
                if za < zmin or zb < zmin:
                    f = (zmin - za) / (zb - za)
                    zc_, yc_ = za + (zb - za) * f, ya + (yb - ya) * f
                    if za < zmin:
                        za, ya = zc_, yc_
                    else:
                        zb, yb = zc_, yc_
                ctx.move_to(*self.pr(X, ya, za))
                ctx.line_to(*self.pr(X, yb, zb))
                ctx.stroke()
        ctx.restore()

    def plate(self, ctx, X, Z, label, big=False):
        x, y = self.pr(X, -0.15, Z)
        s = self.F / Z
        w, h = 0.36 * s, 0.17 * s
        setc(ctx, "#d8d2c2", 0.85)
        ctx.rectangle(x - w / 2, y - h / 2, w, h)
        ctx.fill()
        setc(ctx, "#111111", 0.9)
        ctx.set_line_width(max(1, s * 0.008))
        ctx.rectangle(x - w / 2, y - h / 2, w, h)
        ctx.stroke()
        ctx.select_font_face("Anton")
        ctx.set_font_size(h * 0.78)
        e = extents(ctx, label)
        setc(ctx, "#121212")
        ctx.move_to(x - e.width / 2 - e.x_bearing, y + e.height / 2)
        ctx.show_text(label)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        XF, YF, YC = self.XF, self.YF, self.YC
        fill_bg(ctx, W, H, "#040506")
        ZN, ZB = 0.9, 16.5
        # floor of the aisle and beyond the cage fronts
        self.quad(ctx, [(-5, YF, ZN), (5, YF, ZN), (5, YF, ZB), (-5, YF, ZB)])
        ctx.set_source(vgrad(ctx, 0, 830, 0, H, [(0, "#0e1012", 1), (1, "#25272a", 1)]))
        ctx.fill()
        # dust on the floor
        for _ in range(900):
            X = rng.uniform(-1.5, 1.5)
            Z = rng.uniform(1.0, 14)
            x, y = self.pr(X, YF, Z)
            setc(ctx, "#5c5e60", rng.uniform(0.05, 0.25))
            ctx.rectangle(x, y, max(1, 4 / Z), max(1, 3 / Z))
            ctx.fill()
        # ceiling with a pipe run
        self.quad(ctx, [(-5, YC, ZN), (5, YC, ZN), (5, YC, ZB), (-5, YC, ZB)])
        setc(ctx, "#0a0b0c")
        ctx.fill()
        for X, r in ((-0.6, 0.09), (0.35, 0.06)):
            self.quad(ctx, [(X - r, YC + 0.12, 1.0), (X + r, YC + 0.12, 1.0), (X + r, YC + 0.12, ZB), (X - r, YC + 0.12, ZB)])
            setc(ctx, "#101113")
            ctx.fill()
            for z in (2.0, 4.5, 7.0, 9.5):
                a, b = self.pr(X, YC, z), self.pr(X, YC + 0.12 + r, z)
                setc(ctx, "#101113")
                ctx.set_line_width(max(1.5, 0.04 * self.F / z))
                ctx.move_to(*a)
                ctx.line_to(*b)
                ctx.stroke()
        # end wall far away
        self.quad(ctx, [(-5, YC, ZB), (5, YC, ZB), (5, YF, ZB), (-5, YF, ZB)])
        setc(ctx, "#0c0d0e")
        ctx.fill()
        # cage interiors (dark) behind both fronts, then the occupants, then the mesh
        for side, labels in ((-1, self.LEFT), (1, self.RIGHT)):
            X = side * XF
            for i in reversed(range(len(self.BAYS) - 1)):
                z0, z1 = self.BAYS[i], self.BAYS[i + 1]
                if side > 0 and i == 0:
                    continue          # 11F is drawn separately (open)
                # back wall of the cage
                self.quad(ctx, [(side * 2.7, YC, z0), (side * 2.7, YC, z1), (side * 2.7, YF, z1), (side * 2.7, YF, z0)])
                bxm, bym = self.pr(side * 2.7, -0.2, (z0 + z1) / 2)
                ctx.set_source(rgrad(bxm, bym, 0, 2.2 * self.F / z0,
                                     [(0, "#2a2d31", 1), (1, "#0d0e10", 1)]))
                ctx.fill()
                # floor inside the cage
                self.quad(ctx, [(X, YF, z0), (side * 2.7, YF, z0), (side * 2.7, YF, z1), (X, YF, z1)])
                setc(ctx, "#1c1e21")
                ctx.fill()
                # occupant: barefoot, perfectly still, facing the aisle
                zc = (z0 + z1) / 2 + rng.uniform(-0.25, 0.25)
                xin = side * rng.uniform(1.85, 2.15)
                fx, fy_feet = self.pr(xin, YF, zc)
                _, fy_head = self.pr(xin, YF - 1.72, zc)
                hgt = fy_feet - fy_head
                hide = side > 0 and i == 1   # 11E sits right behind 11F's open door: keep 11F reading empty
                glow(ctx, fx, fy_head + hgt * 0.45, hgt * 0.75, "#4a4f56", 0.0 if hide else 0.30)
                figure(ctx, fx, fy_head, hgt / 1.85, "#000000", 0.0 if hide else 0.97, thin=rng.uniform(0.9, 1.1),
                       legs=False)
                # legs down to the floor
                for lx in (-0.1, 0.1):
                    a = self.pr(xin + lx, YF - 0.95, zc)
                    b = self.pr(xin + lx * 1.1, YF - 0.04, zc)
                    limb(ctx, [a, b], max(2.0, 0.11 * self.F / zc), "#000000", 0.0 if hide else 0.97)
                    setc(ctx, "#6d6a64", 0.0 if hide else 0.55)
                    oval(ctx, b[0], b[1], max(1.5, 0.07 * self.F / zc), max(1.0, 0.03 * self.F / zc))
                    ctx.fill()
                # partition between bays
                self.mesh(ctx, X, z0, z1, a=max(0.18, 0.55 - z0 * 0.03))
                self.plate(ctx, X, (z0 + z1) / 2, labels[i])
            # posts
            for z in self.BAYS:
                a, b = self.pr(X, YC, z), self.pr(X, YF, z)
                setc(ctx, "#1b1d20")
                ctx.set_line_width(max(2.5, 0.07 * self.F / z))
                ctx.move_to(*a)
                ctx.line_to(*b)
                ctx.stroke()
            # top rail
            a, b = self.pr(X, YC + 0.05, self.BAYS[0]), self.pr(X, YC + 0.05, self.BAYS[-1])
            setc(ctx, "#1b1d20")
            ctx.set_line_width(5)
            ctx.move_to(*a)
            ctx.line_to(*b)
            ctx.stroke()
        # 11F: open, empty, swept
        z0, z1 = self.BAYS[0], self.BAYS[1]
        self.quad(ctx, [(2.7, YC, z0), (2.7, YC, z1), (2.7, YF, z1), (2.7, YF, z0)])
        bxm, bym = self.pr(2.7, -0.2, (z0 + z1) / 2)
        ctx.set_source(rgrad(bxm, bym, 0, 260, [(0, "#34373b", 1), (1, "#121315", 1)]))
        ctx.fill()
        self.quad(ctx, [(XF, YF, z0 + 0.05), (2.7, YF, z0 + 0.05), (2.7, YF, z1 - 0.05), (XF, YF, z1 - 0.05)])
        setc(ctx, "#4a4b4c")
        ctx.fill()
        # broom leaning in the back corner
        a, b = self.pr(2.62, YF - 1.45, z1 - 0.25), self.pr(2.35, YF - 0.12, z1 - 0.45)
        limb(ctx, [a, b], 6, "#0a0a0a", 1)
        bx, by = b
        poly(ctx, [(bx - 26, by - 6), (bx + 24, by - 6), (bx + 34, by + 22), (bx - 34, by + 22)])
        setc(ctx, "#0a0a0a")
        ctx.fill()
        # the open door swung into the aisle, hinged at the far post
        hz = z1
        ang = math.radians(26)
        ex = XF - math.sin(ang) * (z1 - z0)
        ez = hz - math.cos(ang) * (z1 - z0)
        ctx.save()
        self.quad(ctx, [(XF, YC + 0.05, hz), (ex, YC + 0.05, ez), (ex, YF - 0.02, ez), (XF, YF - 0.02, hz)])
        ctx.clip()
        setc(ctx, "#8a96a3", 0.42)
        ctx.set_line_width(1.2)
        for i in range(-30, 30):
            f0 = i * 0.06
            for sgn in (1, -1):
                ctx.move_to(*self.pr(XF + (ex - XF) * f0, YC, hz + (ez - hz) * f0))
                f1 = f0 + sgn * 1.2
                ctx.line_to(*self.pr(XF + (ex - XF) * f1, YF, hz + (ez - hz) * f1))
                ctx.stroke()
        ctx.restore()
        setc(ctx, "#1b1d20")
        ctx.set_line_width(6)
        self.quad(ctx, [(XF, YC + 0.05, hz), (ex, YC + 0.05, ez), (ex, YF - 0.02, ez), (XF, YF - 0.02, hz)])
        ctx.stroke()
        for z in (z0, z1):
            a, b = self.pr(XF, YC, z), self.pr(XF, YF, z)
            ctx.set_line_width(0.08 * self.F / z)
            ctx.move_to(*a)
            ctx.line_to(*b)
            ctx.stroke()
        # partition mesh between 11F and 11E
        ctx.save()
        poly(ctx, [self.pr(XF, YC + 0.05, z1), self.pr(2.7, YC + 0.05, z1), self.pr(2.7, YF, z1), self.pr(XF, YF, z1)])
        ctx.clip()
        setc(ctx, "#0b0c0e", 0.55)
        ctx.paint()
        x0p, _ = self.pr(XF, 0, z1)
        x1p, _ = self.pr(2.7, 0, z1)
        _, y0p = self.pr(0, YC, z1)
        _, y1p = self.pr(0, YF, z1)
        setc(ctx, "#8a96a3", 0.35)
        ctx.set_line_width(1.1)
        st = 0.16 * self.F / z1
        k = 0
        while k * st < (x1p - x0p) + (y1p - y0p):
            ctx.move_to(x0p + k * st, y0p)
            ctx.line_to(x0p + k * st - (y1p - y0p), y1p)
            ctx.move_to(x0p + k * st - (y1p - y0p), y0p)
            ctx.line_to(x0p + k * st, y1p)
            ctx.stroke()
            k += 1
        ctx.restore()
        # the 11F plate on the near post
        x, y = self.pr(XF, -0.15, z0 + 0.12)
        setc(ctx, "#ddd6c4", 0.95)
        ctx.rectangle(x - 62, y - 30, 124, 60)
        ctx.fill()
        setc(ctx, "#121212")
        ctx.set_line_width(2)
        ctx.rectangle(x - 62, y - 30, 124, 60)
        ctx.stroke()
        ctx.select_font_face("Anton")
        ctx.set_font_size(46)
        e = extents(ctx, "11F")
        ctx.move_to(x - e.width / 2 - e.x_bearing, y + e.height / 2)
        ctx.show_text("11F")
        self.plate11 = (x, y)
        # one caged bulb hanging mid-aisle
        bx, by = self.pr(0.1, YC + 0.55, 6.5)
        setc(ctx, "#121314")
        ctx.set_line_width(2)
        ctx.move_to(*self.pr(0.1, YC, 6.5))
        ctx.line_to(bx, by)
        ctx.stroke()
        self.bulb = (bx, by)

    def dynamic(self, ctx, t):
        W, H = self.W, self.H
        t_closed = self.word_time("closed", 2, self.line_start(2) + 0.8)
        t_buzz = self.word_time("buzzed", 2, t_closed + 1.0)
        # weak bulb, unsteady
        bx, by = self.bulb
        fl = 0.8 + 0.2 * math.sin(t * 9.1) * math.sin(t * 3.3 + 1)
        glow(ctx, bx, by + 60, 760, "#c9a66a", 0.20 * fl)
        setc(ctx, "#f0d9a4", 0.85 * fl)
        oval(ctx, bx, by + 6, 5, 7)
        ctx.fill()
        # the elevator's light spilling past us onto the floor, and our long shadow in it
        k = 1.0 - smooth((t - t_closed) / 1.1) if t >= t_closed else 1.0
        if k > 0.01:
            hw = 0.9 * k
            ctx.save()
            self.quad(ctx, [(-hw, self.YF, 0.75), (hw, self.YF, 0.75), (hw * 1.25, self.YF, 5.2), (-hw * 1.25, self.YF, 5.2)])
            ctx.clip()
            ctx.set_source(vgrad(ctx, 0, H, 0, 880, [(0, "#d8c59a", 0.20), (0.7, "#d8c59a", 0.06), (1, "#d8c59a", 0.0)]))
            ctx.paint()
            # shadow of the narrator stretching up the aisle
            setc(ctx, "#000000", 0.5)
            poly(ctx, [self.pr(-0.16, self.YF, 0.8), self.pr(0.16, self.YF, 0.8),
                       self.pr(0.2, self.YF, 2.2), self.pr(0.13, self.YF, 3.6),
                       self.pr(-0.13, self.YF, 3.6), self.pr(-0.2, self.YF, 2.2)])
            ctx.fill()
            hx, hy = self.pr(0, self.YF, 3.85)
            oval(ctx, hx, hy, 0.12 * self.F / 3.85, 0.05 * self.F / 3.85)
            ctx.fill()
            ctx.restore()
        # the phone notification
        if t >= t_buzz:
            kk = ramp(t, t_buzz, t_buzz + 0.35)
            jig = 6 * math.sin((t - t_buzz) * 70) * max(0.0, 1 - (t - t_buzz) / 0.6)
            x0, y0, bw, bh = 90 + jig, 300 - 40 * (1 - kk), 900, 150
            glow(ctx, x0 + bw / 2, y0 + bh / 2, 520, "#7fa6e0", 0.18 * kk)
            setc(ctx, "#141820", 0.92 * kk)
            rrect(ctx, x0, y0, bw, bh, 34)
            ctx.fill()
            setc(ctx, "#2a3240", kk)
            ctx.set_line_width(2)
            rrect(ctx, x0, y0, bw, bh, 34)
            ctx.stroke()
            setc(ctx, "#3d6fd1", kk)
            rrect(ctx, x0 + 28, y0 + 33, 84, 84, 20)
            ctx.fill()
            elevator_glyph(ctx, x0 + 46, y0 + 51, 48, "#ffffff", kk)
            ui_font(ctx, 26, True)
            text_at(ctx, x0 + 136, y0 + 58, "RESIDENT ACCESS", "#9aa6b8", kk)
            text_at(ctx, x0 + bw - 32, y0 + 58, "now", "#9aa6b8", kk, "right")
            ui_font(ctx, 38, True)
            text_at(ctx, x0 + 136, y0 + 112, "Fob 11F  \u00b7  Elevator A  \u00b7  B2 \u2192 11", "#f2f4f7", kk)



# ============================================================ File 012: the third plate
def place_setting(ctx, cx, cy, s, food=0.0, scraped=0.0, cutlery="v", napkin=False, glass=False):
    """A plate seen from a low angle (ellipse rx=s, ry=0.36s) with fork and knife beside it."""
    rx, ry = s, s * 0.36
    setc(ctx, "#000000", 0.4)
    oval(ctx, cx + 3, cy + 7, rx * 1.03, ry * 1.08)
    ctx.fill()
    ctx.set_source(rgrad(cx, cy - ry * 0.5, 0, rx * 1.15, [(0, "#efe5d1", 1), (1, "#9c907b", 1)]))
    oval(ctx, cx, cy, rx, ry)
    ctx.fill()
    setc(ctx, "#d6cab3")
    oval(ctx, cx, cy + ry * 0.05, rx * 0.66, ry * 0.64)
    ctx.fill()
    setc(ctx, "#7d725f", 0.55)
    ctx.set_line_width(1.6)
    oval(ctx, cx, cy + ry * 0.05, rx * 0.66, ry * 0.64)
    ctx.stroke()
    if food > 0.01:
        a = food
        setc(ctx, "#3a2414", a)
        oval(ctx, cx - rx * 0.08, cy - ry * 0.05, rx * 0.42, ry * 0.42)
        ctx.fill()
        ctx.set_source(rgrad(cx - rx * 0.15, cy - ry * 0.25, 0, rx * 0.4,
                             [(0, "#8a5a32", a), (1, "#4a2e18", a)]))
        oval(ctx, cx - rx * 0.1, cy - ry * 0.16, rx * 0.34, ry * 0.42)
        ctx.fill()
        for dx, dy, r in ((0.26, 0.05, 0.12), (0.34, -0.12, 0.09), (0.18, 0.18, 0.08)):
            setc(ctx, "#3d5a26", a)
            oval(ctx, cx + dx * rx, cy + dy * ry, r * rx, r * rx * 0.45)
            ctx.fill()
        setc(ctx, "#f3d9a6", 0.35 * a)
        oval(ctx, cx - rx * 0.2, cy - ry * 0.34, rx * 0.09, ry * 0.08)
        ctx.fill()
    if scraped > 0.01:
        setc(ctx, "#8a7458", 0.45 * scraped)
        ctx.set_line_width(2.2)
        for k, (dx, dy, l) in enumerate(((-0.3, -0.1, 0.4), (-0.15, 0.08, 0.5), (0.0, -0.18, 0.35), (0.1, 0.12, 0.3))):
            ctx.move_to(cx + dx * rx, cy + dy * ry)
            ctx.curve_to(cx + (dx + l * 0.3) * rx, cy + (dy - 0.15) * ry,
                         cx + (dx + l * 0.7) * rx, cy + (dy - 0.15) * ry, cx + (dx + l) * rx, cy + dy * ry)
            ctx.stroke()
    setc(ctx, "#c9c3b6")
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    if cutlery == "v":
        fx, kx = cx - rx * 1.22, cx + rx * 1.22
        ctx.set_line_width(max(2.0, s * 0.045))
        ctx.move_to(fx, cy + ry * 0.9)
        ctx.line_to(fx, cy - ry * 0.25)
        ctx.stroke()
        ctx.set_line_width(max(1.2, s * 0.02))
        for d in (-1.5, -0.5, 0.5, 1.5):
            ctx.move_to(fx + d * s * 0.03, cy - ry * 0.25)
            ctx.line_to(fx + d * s * 0.03, cy - ry * 0.85)
            ctx.stroke()
        ctx.set_line_width(max(2.0, s * 0.05))
        ctx.move_to(kx, cy + ry * 0.9)
        ctx.line_to(kx, cy - ry * 0.9)
        ctx.stroke()
    else:
        ctx.set_line_width(max(2.0, s * 0.045))
        for yy in (cy - ry * 1.25, cy + ry * 1.3):
            ctx.move_to(cx - rx * 0.7, yy)
            ctx.line_to(cx + rx * 0.7, yy)
            ctx.stroke()
    if napkin:
        nx, ny = cx - rx * 1.75, cy
        poly(ctx, [(nx - s * 0.22, ny - ry * 0.7), (nx + s * 0.2, ny - ry * 0.75),
                   (nx + s * 0.26, ny + ry * 0.75), (nx - s * 0.18, ny + ry * 0.8)])
        ctx.set_source(vgrad(ctx, 0, ny - ry, 0, ny + ry, [(0, "#b9a98e", 1), (1, "#7c6d58", 1)]))
        ctx.fill()
        setc(ctx, "#5a4d3c", 0.8)
        ctx.set_line_width(1.5)
        ctx.move_to(nx - s * 0.2, ny - ry * 0.05)
        ctx.line_to(nx + s * 0.23, ny - ry * 0.02)
        ctx.stroke()
    if glass:
        gx, gy, gw, gh = cx + rx * 1.65, cy - ry * 1.9, s * 0.34, s * 0.7
        setc(ctx, "#000000", 0.3)
        oval(ctx, gx + 3, gy + gh + 4, gw * 0.55, gw * 0.18)
        ctx.fill()
        ctx.set_source(vgrad(ctx, gx - gw / 2, 0, gx + gw / 2, 0,
                             [(0, "#9fb0b8", 0.35), (0.3, "#e8eef0", 0.55), (0.6, "#7d8d95", 0.25), (1, "#c9d4d8", 0.45)]))
        ctx.rectangle(gx - gw / 2, gy, gw, gh)
        ctx.fill()
        setc(ctx, "#dfe8ea", 0.5)
        oval(ctx, gx, gy + gh * 0.35, gw / 2, gw * 0.16)
        ctx.fill()
        setc(ctx, "#eef4f5", 0.7)
        ctx.set_line_width(1.5)
        oval(ctx, gx, gy, gw / 2, gw * 0.16)
        ctx.stroke()


class ThirdPlate(Scene):
    """From the dark hallway into the kitchen: a table under a low pendant lamp, set for
    three. The third plate sits at the far end, in front of the chair that faces the
    hallway, full and untouched; by morning it is scraped clean. On the wall behind the
    empty chair, its lamp shadow slowly stops being empty."""
    has_dynamic = True
    fog = 0.22
    flicker = 0.025
    push = 0.12
    focus = (0.5, 0.46)
    vignette = 0.85
    OX0, OX1, OY0, OY1 = 150, 930, 290, 1640
    WALL_Y = 1010
    LAMP = (540, 455)
    FAR = (320, 760, 870)          # far edge of the table: x0, x1, y
    NEAR = (215, 865, 1065)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.t_clean = self.word_time("clean", 2, default=self.line_start(2) + 1.0)
        self.t_ghost = self.word_time("whoever", 3, default=self.line_start(3) + 1.5)

    def chair_side(self, ctx, xb, flip):
        """Side chair in profile at the table side; xb = x of the back posts."""
        s = 1 if flip else -1
        setc(ctx, "#0f0b08")
        ctx.rectangle(xb - 12, 760, 24, 300)
        ctx.fill()
        ctx.rectangle(xb - 12 + s * 26, 790, 18, 270)
        ctx.fill()
        for yy in (780, 850, 920):
            ctx.rectangle(min(xb, xb + s * 40) - 4, yy, 50, 12)
            ctx.fill()
        poly(ctx, [(xb - 14, 1040), (xb + s * 130, 1046), (xb + s * 130, 1070), (xb - 14, 1072)])
        ctx.fill()
        for lx in (xb - 6, xb + s * 118):
            ctx.rectangle(lx - 9, 1070, 18, 360 if lx == xb - 6 else 330)
            ctx.fill()
        setc(ctx, "#6b4a2c", 0.5)
        ctx.rectangle(xb + (8 if flip else -12), 760, 4, 300)
        ctx.fill()

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        fill_bg(ctx, W, H, "#060505")
        x0, x1, y0, y1 = self.OX0, self.OX1, self.OY0, self.OY1
        lx, ly = self.LAMP
        WY = self.WALL_Y
        ctx.save()
        ctx.rectangle(x0, y0, x1 - x0, y1 - y0)
        ctx.clip()
        ctx.set_source(rgrad(lx, ly + 230, 40, 640, [(0, "#4d3927", 1), (0.5, "#2b2017", 1), (1, "#110d0a", 1)]))
        ctx.rectangle(x0, y0, x1 - x0, WY - y0)
        ctx.fill()
        ctx.set_source(rgrad(lx, 1130, 40, 700, [(0, "#2e2117", 1), (1, "#0b0806", 1)]))
        ctx.rectangle(x0, WY, x1 - x0, y1 - WY)
        ctx.fill()
        setc(ctx, "#000000", 0.28)
        ctx.set_line_width(2)
        for i in range(-9, 10):
            ctx.move_to(540 + i * 30, WY)
            ctx.line_to(540 + i * 175, y1)
            ctx.stroke()
        # window with blinds, left
        wx, wy, ww, wh = 190, 450, 190, 260
        ctx.set_source(vgrad(ctx, 0, wy, 0, wy + wh, [(0, "#1a2535", 1), (1, "#0b1018", 1)]))
        ctx.rectangle(wx, wy, ww, wh)
        ctx.fill()
        for k in range(17):
            setc(ctx, "#3e4a5a", 0.5)
            ctx.rectangle(wx + 6, wy + 10 + k * 14.6, ww - 12, 6)
            ctx.fill()
        setc(ctx, "#1d150e")
        ctx.set_line_width(12)
        ctx.rectangle(wx, wy, ww, wh)
        ctx.stroke()
        # counter and sink under the window, cabinets on the right
        cy0 = 800
        for xa, xb_ in ((x0, 420), (680, x1)):
            setc(ctx, "#18110c")
            ctx.rectangle(xa, cy0 + 24, xb_ - xa, WY - 20 - cy0 - 24)
            ctx.fill()
            ctx.set_source(vgrad(ctx, 0, cy0, 0, cy0 + 24, [(0, "#6a5541", 1), (1, "#33271c", 1)]))
            ctx.rectangle(xa, cy0, xb_ - xa, 24)
            ctx.fill()
            setc(ctx, "#000000", 0.4)
            ctx.set_line_width(2)
            for xx in np.arange(xa + 105, xb_, 105):
                ctx.move_to(xx, cy0 + 30)
                ctx.line_to(xx, WY - 26)
                ctx.stroke()
        setc(ctx, "#8f9396", 0.6)
        ctx.set_line_width(5)
        ctx.move_to(285, cy0)
        ctx.curve_to(285, cy0 - 50, 320, cy0 - 60, 330, cy0 - 30)
        ctx.stroke()
        for i in range(2):
            cx_ = 700 + i * 118
            ctx.set_source(vgrad(ctx, 0, 370, 0, 610, [(0, "#22190f", 1), (1, "#2e2216", 1)]))
            ctx.rectangle(cx_, 370, 110, 240)
            ctx.fill()
            setc(ctx, "#000000", 0.45)
            ctx.set_line_width(3)
            ctx.rectangle(cx_ + 10, 382, 90, 216)
            ctx.stroke()
            setc(ctx, "#9a8a72", 0.5)
            ctx.rectangle(cx_ + (92 if i == 0 else 10), 560, 6, 30)
            ctx.fill()
        setc(ctx, "#1b140e")
        ctx.rectangle(x0, WY - 22, x1 - x0, 22)
        ctx.fill()
        # light cone from the lamp
        poly(ctx, [(lx - 70, ly + 40), (lx + 70, ly + 40), (lx + 420, 1080), (lx - 420, 1080)])
        ctx.set_source(vgrad(ctx, 0, ly + 40, 0, 1080, [(0, "#ffcc80", 0.12), (1, "#ffcc80", 0.0)]))
        ctx.fill()
        # side chairs, table, legs
        self.chair_side(ctx, 228, True)
        self.chair_side(ctx, 852, False)
        fx0, fx1, fy = self.FAR
        nx0, nx1, ny = self.NEAR
        setc(ctx, "#120d09")
        for xx, top, bot in ((345, 1090, 1190), (735, 1090, 1190), (238, 1095, 1430), (842, 1095, 1430)):
            ctx.rectangle(xx - 12, top, 24, bot - top)
            ctx.fill()
        poly(ctx, [(nx0, ny), (nx1, ny), (nx1 - 4, ny + 34), (nx0 + 4, ny + 34)])
        setc(ctx, "#1a120b")
        ctx.fill()
        poly(ctx, [(fx0, fy), (fx1, fy), (nx1, ny), (nx0, ny)])
        ctx.set_source(rgrad(540, 950, 30, 420, [(0, "#6a4b30", 1), (0.6, "#3d2b1b", 1), (1, "#1c140d", 1)]))
        ctx.fill()
        setc(ctx, "#000000", 0.18)
        ctx.set_line_width(1.5)
        for k in range(1, 9):
            f = k / 9
            ctx.move_to(fx0 + (nx0 - fx0) * 0 + (fx1 - fx0) * f, fy)
            ctx.line_to(nx0 + (nx1 - nx0) * f, ny)
            ctx.stroke()
        setc(ctx, "#a0784c", 0.35)
        ctx.set_line_width(2)
        ctx.move_to(nx0, ny)
        ctx.line_to(nx1, ny)
        ctx.stroke()
        place_setting(ctx, 400, 975, 74, food=0.0, scraped=0.6, cutlery="h")
        place_setting(ctx, 680, 975, 74, food=0.0, scraped=0.6, cutlery="h")
        # pendant lamp
        setc(ctx, "#050403")
        ctx.set_line_width(4)
        ctx.move_to(lx, y0)
        ctx.line_to(lx, ly - 40)
        ctx.stroke()
        glow(ctx, lx, ly + 40, 520, "#ffb35c", 0.22)
        ctx.move_to(lx - 20, ly - 44)
        ctx.curve_to(lx - 90, ly - 30, lx - 95, ly + 20, lx - 98, ly + 40)
        ctx.line_to(lx + 98, ly + 40)
        ctx.curve_to(lx + 95, ly + 20, lx + 90, ly - 30, lx + 20, ly - 44)
        ctx.close_path()
        setc(ctx, "#0d120e")
        ctx.fill()
        setc(ctx, "#ffe2a8", 0.9)
        oval(ctx, lx, ly + 40, 92, 12)
        ctx.fill()
        glow(ctx, lx, ly + 46, 120, "#fff0c8", 0.5)
        ctx.restore()
        # hallway around the doorway: dark walls, frame with a warm inner edge
        setc(ctx, "#0b0908")
        ctx.rectangle(0, 0, W, y0)
        ctx.fill()
        ctx.rectangle(0, 0, x0, H)
        ctx.fill()
        ctx.rectangle(x1, 0, W - x1, H)
        ctx.fill()
        setc(ctx, "#171210")
        ctx.rectangle(x0 - 34, y0 - 34, 34, y1 - y0 + 34)
        ctx.fill()
        ctx.rectangle(x1, y0 - 34, 34, y1 - y0 + 34)
        ctx.fill()
        ctx.rectangle(x0 - 34, y0 - 34, x1 - x0 + 68, 34)
        ctx.fill()
        setc(ctx, "#7a5a3a", 0.45)
        ctx.rectangle(x0 - 4, y0, 4, y1 - y0)
        ctx.fill()
        ctx.rectangle(x1, y0, 4, y1 - y0)
        ctx.fill()
        # hallway floor runner
        ctx.set_source(vgrad(ctx, 0, y1, 0, H, [(0, "#120d0a", 1), (1, "#050404", 1)]))
        ctx.rectangle(0, y1, W, H - y1)
        ctx.fill()
        poly(ctx, [(300, y1), (780, y1), (900, H), (180, H)])
        setc(ctx, "#1c0f0c", 0.9)
        ctx.fill()

    def dynamic(self, ctx, t):
        lx, ly = self.LAMP
        fx0, fx1, fy = self.FAR
        # the empty chair's shadow on the back wall, with someone sitting in it
        g = 0.62 * ramp(t, self.t_ghost - 0.2, self.t_ghost + 2.4)
        cxs = 548
        setc(ctx, "#0a0705", 0.38)
        ctx.move_to(cxs - 116, 672)
        ctx.curve_to(cxs - 40, 650, cxs + 40, 650, cxs + 116, 672)
        ctx.line_to(cxs + 116, fy)
        ctx.line_to(cxs - 116, fy)
        ctx.close_path()
        ctx.fill()
        if g > 0.005:
            setc(ctx, "#070504", g)
            oval(ctx, cxs + 6, 588, 46, 58)
            ctx.fill()
            ctx.move_to(cxs - 30, 630)
            ctx.line_to(cxs - 150, 680)
            ctx.curve_to(cxs - 175, 700, cxs - 175, 760, cxs - 168, fy)
            ctx.line_to(cxs + 172, fy)
            ctx.curve_to(cxs + 180, 760, cxs + 178, 700, cxs + 152, 680)
            ctx.line_to(cxs + 36, 630)
            ctx.close_path()
            ctx.fill()
        # the far chair, facing the hallway
        cx = 540
        setc(ctx, "#140e09")
        ctx.rectangle(cx - 96, 680, 22, fy - 680)
        ctx.fill()
        ctx.rectangle(cx + 74, 680, 22, fy - 680)
        ctx.fill()
        ctx.move_to(cx - 104, 676)
        ctx.curve_to(cx - 40, 660, cx + 40, 660, cx + 104, 676)
        ctx.line_to(cx + 104, 712)
        ctx.curve_to(cx + 40, 698, cx - 40, 698, cx - 104, 712)
        ctx.close_path()
        ctx.fill()
        for dx in (-38, 0, 38):
            ctx.rectangle(cx + dx - 7, 705, 14, fy - 705)
            ctx.fill()
        setc(ctx, "#8a6440", 0.4)
        ctx.move_to(cx - 100, 678)
        ctx.curve_to(cx - 40, 663, cx + 40, 663, cx + 100, 678)
        ctx.set_line_width(3)
        ctx.stroke()
        # the third place setting
        food = 1.0 - ramp(t, self.t_clean - 0.1, self.t_clean + 0.7)
        place_setting(ctx, 540, 906, 66, food=food, scraped=1.0 - food, cutlery="v", napkin=True, glass=True)


def cardboard_box(ctx, x, y, w, h, d, label=None, rot=0.0, lit=1.0):
    """Moving box nearly front-on: front face w x h with its top-left at (x, y), top face skewed up-right."""
    ctx.save()
    ctx.translate(x + w / 2, y + h / 2)
    ctx.rotate(rot)
    ctx.translate(-w / 2, -h / 2)
    dk = lambda c: mixc("#040404", c, lit)
    poly(ctx, [(0, 0), (w, 0), (w + d * 0.6, -d * 0.45), (d * 0.6, -d * 0.45)])
    setc(ctx, dk("#9a7748"))
    ctx.fill()
    poly(ctx, [(w, 0), (w + d * 0.6, -d * 0.45), (w + d * 0.6, h - d * 0.45), (w, h)])
    setc(ctx, dk("#3e2d1b"))
    ctx.fill()
    ctx.set_source(vgrad(ctx, 0, 0, 0, h, [(0, dk("#7d5e39"), 1), (1, dk("#523c23"), 1)]))
    ctx.rectangle(0, 0, w, h)
    ctx.fill()
    setc(ctx, dk("#b49c6c"), 0.85)
    poly(ctx, [(w * 0.44, 0), (w * 0.56, 0), (w * 0.56 + d * 0.6, -d * 0.45), (w * 0.44 + d * 0.6, -d * 0.45)])
    ctx.fill()
    ctx.rectangle(w * 0.44, 0, w * 0.12, h * 0.22)
    ctx.fill()
    setc(ctx, "#000000", 0.35)
    ctx.set_line_width(1.5)
    ctx.move_to(0, 0)
    ctx.line_to(w, 0)
    ctx.stroke()
    if label:
        ctx.select_font_face("Anton")
        ctx.set_font_size(h * 0.2)
        e = extents(ctx, label)
        ctx.save()
        ctx.translate(w * 0.5, h * 0.62)
        ctx.rotate(-0.05)
        setc(ctx, "#120d08", 0.8 * lit + 0.1)
        ctx.move_to(-e.width / 2 - e.x_bearing, e.height / 2)
        ctx.show_text(label)
        ctx.restore()
    ctx.restore()


class BoxStairs(Scene):
    """A narrow staircase seen side-on, moving boxes still stacked at the bottom. One box is
    halfway up the stairs, rising a step at a time with nobody carrying it. On the wall,
    in the streetlight from the front door, its shadow is being carried."""
    has_dynamic = True
    fog = 0.3
    push = 0.1
    focus = (0.5, 0.42)
    vignette = 0.85
    N, X0, Y0, RUN, RISE = 10, 110, 1500, 86, 96
    LIGHT = (1100, 1300)
    K = 1.2
    PATCH = [(250, 285), (800, 250), (822, 1000), (270, 1062)]
    BW, BH, BD = 170, 128, 70

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.t_carry = self.word_time("carry", 1, default=self.line_start(1) + 3.0)
        pts = [(self.X0, self.Y0)]
        for i in range(self.N):
            xa = self.X0 + i * self.RUN
            pts.append((xa, self.Y0 - (i + 1) * self.RISE))
            pts.append((xa + self.RUN, self.Y0 - (i + 1) * self.RISE))
        self.profile = pts

    def stair_y(self, x):
        i = int((x - self.X0) // self.RUN)
        i = max(0, min(self.N - 1, i))
        return self.Y0 - (i + 1) * self.RISE

    def box_pos(self, t):
        u = 5.25 + 1.15 * smooth(t / max(self.dur, 0.01))
        step = math.floor(u)
        frac = u - step
        lift = math.sin(min(frac / 0.35, 1.0) * math.pi) * 10 if frac < 0.35 else 0.0
        x = self.X0 + u * self.RUN - self.BW * 0.55
        ybase = self.Y0 - (step + 1) * self.RISE - frac * self.RISE * 0.25
        return x, ybase - 150 - self.BH - lift

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#0c0d10", 1), (0.6, "#14161a", 1), (1, "#0a0a0b", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        # streetlight through the front door glass, thrown up the wall
        patch = self.PATCH
        poly(ctx, patch)
        ctx.set_source(rgrad(560, 650, 60, 560, [(0, "#9fb2c6", 0.24), (1, "#9fb2c6", 0.1)]))
        ctx.fill()
        setc(ctx, "#0c0d10", 0.85)
        poly(ctx, [(516, 270), (538, 268), (556, 1032), (534, 1034)])
        ctx.fill()
        poly(ctx, [(258, 690), (808, 640), (809, 662), (259, 712)])
        ctx.fill()
        # picture hook and a pale square where a frame used to hang
        setc(ctx, "#20232a", 0.8)
        ctx.rectangle(820, 300, 120, 150)
        ctx.fill()
        # landing doorway at the top right
        setc(ctx, "#050506")
        ctx.rectangle(985, 230, 95, self.Y0 - self.N * self.RISE - 230)
        ctx.fill()
        self.draw_stairs(ctx)
        # boxes waiting at the bottom
        for (bx, by, bw, bh, lab, rot) in ((40, 1388, 210, 112, "KITCHEN", 0.0), (60, 1262, 180, 118, "BOOKS", 0.03),
                                            (640, 1366, 220, 134, "BEDROOM", -0.01), (880, 1390, 170, 110, "FRAGILE", 0.0)):
            cardboard_box(ctx, bx, by, bw, bh, 60, lab, rot, lit=0.55)
        setc(ctx, "#060606")
        ctx.rectangle(0, self.Y0, W, H - self.Y0)
        ctx.fill()
        ctx.set_source(vgrad(ctx, 0, self.Y0, 0, self.Y0 + 60, [(0, "#1d1b19", 1), (1, "#060606", 1)]))
        ctx.rectangle(0, self.Y0, W, 60)
        ctx.fill()

    def draw_stairs(self, ctx):
        N, X0, Y0, RUN, RISE = self.N, self.X0, self.Y0, self.RUN, self.RISE
        top = Y0 - N * RISE
        # closed staircase: solid body down to the floor
        poly(ctx, self.profile + [(1080, top), (1080, Y0)])
        setc(ctx, "#0c0a09")
        ctx.fill()
        # stringer board along the inner corners
        poly(ctx, [(X0, Y0), (X0 + N * RUN, top), (1080, top), (1080, top + 70), (X0 + N * RUN, top + 70), (X0, Y0 + 70)])
        setc(ctx, "#16110d")
        ctx.fill()
        limb(ctx, [(X0, Y0 + 70), (X0 + N * RUN, top + 70)], 3, "#2c221a", 0.8)
        for i in range(N):
            xa = X0 + i * RUN
            ty = Y0 - (i + 1) * RISE
            poly(ctx, [(xa, Y0 - i * RISE), (xa, ty), (xa + RUN, ty)])
            setc(ctx, "#1f1812")
            ctx.fill()
            setc(ctx, "#2a2119")
            ctx.rectangle(xa, ty, 5, RISE)
            ctx.fill()
            ctx.set_source(vgrad(ctx, 0, ty - 8, 0, ty + 6, [(0, "#5f4934", 1), (1, "#2a2018", 1)]))
            ctx.rectangle(xa - 6, ty - 6, RUN + 8, 12)
            ctx.fill()
        setc(ctx, "#1d1611")
        ctx.rectangle(X0 + N * RUN, top, 1080, 40)
        ctx.fill()
        ctx.set_source(vgrad(ctx, 0, top - 8, 0, top + 6, [(0, "#5f4934", 1), (1, "#2a2018", 1)]))
        ctx.rectangle(X0 + N * RUN - 6, top - 6, 1080, 12)
        ctx.fill()

    def carrier_shadow(self, ctx, cx, cy, k, a):
        """The shadow of something tall and thin carrying the box up the stairs, around (cx, cy)."""
        bw, bh = self.BW * k, self.BH * k
        L, R, T, B = cx - bw / 2, cx + bw / 2, cy - bh / 2, cy + bh / 2
        col = "#020203"
        setc(ctx, col, a)
        ctx.rectangle(L, T, bw, bh)
        ctx.fill()
        tx, sh_y, hip_y = L - 6, T - 46, B + 70
        ctx.move_to(tx - 40, hip_y)
        ctx.curve_to(tx - 54, cy, tx - 48, sh_y + 30, tx - 18, sh_y)
        ctx.curve_to(tx + 10, sh_y - 16, tx + 50, sh_y - 10, tx + 66, sh_y + 14)
        ctx.line_to(tx + 60, hip_y)
        ctx.close_path()
        ctx.fill()
        limb(ctx, [(tx + 18, sh_y + 6), (tx + 34, sh_y - 40), (tx + 66, sh_y - 66), (tx + 94, sh_y - 58)], 22, col, a)
        ctx.save()
        ctx.translate(tx + 108, sh_y - 52)
        ctx.rotate(math.radians(38))
        oval(ctx, 0, 0, 29, 41)
        ctx.restore()
        setc(ctx, col, a)
        ctx.fill()
        # near arm: down the near side and under the box, long fingers curling up the far corner
        limb(ctx, [(tx + 36, sh_y + 20), (tx + 6, cy), (tx - 2, B + 4), (tx + 40, B + 16)], 18, col, a)
        limb(ctx, [(tx + 30, B + 14), (R - 24, B + 18)], 13, col, a)
        for i in range(4):
            limb(ctx, [(R - 30 + i * 6, B + 16), (R + 6 + i * 3, B + 4 - i * 4), (R + 12 + i, B - 34 - i * 12)], 6, col, a)
        # far arm: over the top, fingers hooked over the far top corner
        limb(ctx, [(tx + 58, sh_y + 8), (cx - 20, T - 30), (R - 34, T - 12)], 13, col, a)
        for i in range(4):
            limb(ctx, [(R - 40 + i * 9, T - 10), (R + 6 + i * 3, T - 4 + i * 5), (R + 14, T + 34 + i * 14)], 6, col, a)
        # legs, climbing: front knee lifted onto the next step
        limb(ctx, [(tx + 24, hip_y - 12), (tx + 120, hip_y + 18)], 28, col, a)
        limb(ctx, [(tx + 120, hip_y + 18), (tx + 128, hip_y + 170)], 20, col, a)
        limb(ctx, [(tx - 6, hip_y - 12), (tx - 34, hip_y + 150), (tx - 72, hip_y + 300)], 24, col, a)

    def dynamic(self, ctx, t):
        bx, by = self.box_pos(t)
        Lx, Ly = self.LIGHT
        k = self.K
        pcx, pcy = bx + self.BW / 2, by + self.BH / 2
        scx, scy = Lx + (pcx - Lx) * k, Ly + (pcy - Ly) * k
        a = 0.4 + 0.5 * ramp(t, self.t_carry - 1.2, self.t_carry + 0.6)
        ctx.save()
        poly(ctx, [(0, 0), (1080, 0), (1080, self.Y0 - self.N * self.RISE - 6)] +
             [(x, y - 6) for (x, y) in reversed(self.profile)] + [(0, self.Y0)])
        ctx.clip()
        poly(ctx, self.PATCH)
        ctx.clip()
        ctx.push_group()
        self.carrier_shadow(ctx, scx, scy, k, 1.0)
        ctx.pop_group_to_source()
        ctx.paint_with_alpha(a)
        ctx.restore()
        # the box itself, with nobody holding it
        setc(ctx, "#000000", 0.25)
        oval(ctx, pcx, self.stair_y(pcx) - 2, self.BW * 0.5, 7)
        ctx.fill()
        cardboard_box(ctx, bx, by, self.BW, self.BH, self.BD, "MY ROOM", rot=-0.06, lit=0.8)
        # banister in front
        rail = [(x - 30, y - 230) for (x, y) in ((self.X0, self.Y0), (self.X0 + self.N * self.RUN, self.Y0 - self.N * self.RISE))]
        for i in range(self.N):
            xa = self.X0 + i * self.RUN + self.RUN * 0.5
            ty = self.Y0 - (i + 1) * self.RISE
            f = (xa - rail[0][0]) / (rail[1][0] - rail[0][0])
            ry = rail[0][1] + (rail[1][1] - rail[0][1]) * f
            setc(ctx, "#0a0807")
            ctx.rectangle(xa - 6, ry, 12, ty - ry)
            ctx.fill()
        limb(ctx, rail, 22, "#0d0a08")
        limb(ctx, [(rail[0][0], rail[0][1] - 9), (rail[1][0], rail[1][1] - 9)], 4, "#5d4733", 0.6)
        setc(ctx, "#0d0a08")
        ctx.rectangle(rail[0][0] - 18, rail[0][1] - 30, 36, self.Y0 - rail[0][1] + 30)
        ctx.fill()


class PlateTexts(Scene):
    """Close on the narrator's phone in a dark bedroom: the thread with Priya. Old texts
    about the plate, then at 2:40 AM: 'Did you set the plate?', and after a long typing
    bubble: 'Set it now.' / 'Then lock your door...'"""
    has_dynamic = True
    fog = 0.12
    push = 0.05
    focus = (0.5, 0.5)
    vignette = 0.8
    PX, PY, PW, PH = 215, 270, 650, 1330

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        t1 = max(0.2, self.line_start(1) - 0.15)
        t2 = self.line_start(3) - 0.1
        t3 = self.word_time("then", 3, default=t2 + 1.1) - 0.1
        self.typing = (self.line_start(2) + 0.5, t2)
        self.msgs = [
            ("stamp", "Sunday 6:14 PM", -9),
            ("in", "Don't forget the plate tonight.", -9),
            ("out", "lol ok", -9),
            ("in", "I mean it.", -9),
            ("stamp", "Today 2:40 AM", t1),
            ("in", "Did you set the plate?", t1),
            ("in", "Set it now.", t2),
            ("in", "Then lock your door and don't come out until it's light.", t3),
        ]

    def static(self, ctx):
        W, H = self.W, self.H
        ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#05060a", 1), (1, "#020203", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        # blanket folds lit by the screen
        for (ax, ay, bx, by, cx, cy) in ((-50, 1500, 400, 1350, 1150, 1560), (-50, 1720, 500, 1580, 1150, 1800),
                                         (-50, 380, 300, 520, 1150, 300)):
            ctx.move_to(ax, ay)
            ctx.curve_to(bx, by, bx + 300, by + 60, cx, cy)
            setc(ctx, "#1b2333", 0.35)
            ctx.set_line_width(26)
            ctx.stroke()
        x, y, w, h = self.PX, self.PY, self.PW, self.PH
        glow(ctx, x + w / 2, y + h * 0.4, 950, "#7f9fdc", 0.14)
        rrect(ctx, x - 14, y - 14, w + 28, h + 28, 86)
        setc(ctx, "#16181c")
        ctx.fill()
        rrect(ctx, x, y, w, h, 72)
        setc(ctx, "#08080a")
        ctx.fill()
        ui_font(ctx, 30, True)
        text_at(ctx, x + 70, y + 74, "2:40", "#f2f2f2")
        rrect(ctx, x + w / 2 - 80, y + 30, 160, 46, 23)
        setc(ctx, "#000000")
        ctx.fill()
        setc(ctx, "#f2f2f2", 0.9)
        rrect(ctx, x + w - 120, y + 52, 50, 24, 6)
        ctx.set_line_width(2.5)
        ctx.stroke()
        ctx.rectangle(x + w - 116, y + 56, 14, 16)
        ctx.fill()
        # thread header
        setc(ctx, "#4f8ef7")
        ctx.set_line_width(5)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(x + 58, y + 140)
        ctx.line_to(x + 40, y + 160)
        ctx.line_to(x + 58, y + 180)
        ctx.stroke()
        ctx.set_source(vgrad(ctx, 0, y + 110, 0, y + 200, [(0, "#a7a9b0", 1), (1, "#6e7078", 1)]))
        ctx.arc(x + w / 2, y + 150, 42, 0, TAU)
        ctx.fill()
        ui_font(ctx, 40, True)
        text_at(ctx, x + w / 2, y + 165, "P", "#ffffff", align="center")
        ui_font(ctx, 26)
        text_at(ctx, x + w / 2, y + 226, "Priya", "#f2f2f2", align="center")
        setc(ctx, "#2a2a2e")
        ctx.rectangle(x, y + 250, w, 2)
        ctx.fill()
        # message field at the bottom
        rrect(ctx, x + 40, y + h - 150, w - 80, 66, 33)
        setc(ctx, "#3a3a3e")
        ctx.set_line_width(2.5)
        ctx.stroke()
        ui_font(ctx, 28)
        text_at(ctx, x + 72, y + h - 107, "Text message", "#6d6d72")
        # hand: thumb on the right edge, fingertips on the left
        setc(ctx, "#000000", 0.97)
        for i in range(4):
            oval(ctx, x + 2, y + 900 + i * 110, 32, 46)
            ctx.fill()
        ctx.save()
        ctx.translate(x + w + 20, y + 980)
        ctx.rotate(math.radians(28))
        ctx.move_to(-40, 0)
        ctx.curve_to(-40, -60, 40, -60, 40, 0)
        ctx.line_to(60, 520)
        ctx.line_to(-90, 540)
        ctx.close_path()
        ctx.fill()
        ctx.restore()
        oval(ctx, x + w * 0.62, y + h + 180, 420, 260)
        ctx.fill()

    def wrap(self, ctx, text, maxw):
        lines, cur = [], ""
        for wd in text.split():
            trial = (cur + " " + wd).strip()
            if extents(ctx, trial).x_advance > maxw and cur:
                lines.append(cur)
                cur = wd
            else:
                cur = trial
        lines.append(cur)
        return lines

    def layout(self, ctx, t):
        FS, LH, PADX, PADY, MAXW = 33, 44, 26, 16, 420
        out, cy = [], 0.0
        for kind, text, t0 in self.msgs:
            if t0 > t:
                continue
            if kind == "stamp":
                out.append((kind, [text], 0, 52, t0, cy))
                cy += 52
                continue
            ui_font(ctx, FS)
            lines = self.wrap(ctx, text, MAXW)
            bw = max(extents(ctx, ln).x_advance for ln in lines) + PADX * 2
            bh = LH * len(lines) + PADY * 2 - 6
            out.append((kind, lines, bw, bh, t0, cy))
            cy += bh + 12
        if self.typing[0] <= t < self.typing[1]:
            out.append(("typing", [], 112, 62, self.typing[0], cy))
            cy += 74
        return out, cy

    def dynamic(self, ctx, t):
        x, y, w = self.PX, self.PY, self.PW
        top, limit = y + 280, 1045
        items, total = self.layout(ctx, t)
        shift = max(0.0, top + total - limit)
        newest = max([it[4] for it in items if it[4] > 0] or [-9])
        age_new = t - newest
        if 0 <= age_new < 0.3:
            _, prev_total = self.layout(ctx, newest - 0.001)
            prev = max(0.0, top + prev_total - limit)
            shift = prev + (shift - prev) * smooth(age_new / 0.3)
        ctx.save()
        ctx.rectangle(x, y + 254, w, limit + 40 - (y + 254))
        ctx.clip()
        LH, PADX, PADY = 44, 26, 16
        for kind, lines, bw, bh, t0, oy in items:
            cy = top + oy - shift
            age = t - t0
            a = min(1.0, age / 0.18) if t0 > 0 else 1.0
            if kind == "stamp":
                ui_font(ctx, 22, True)
                text_at(ctx, x + w / 2, cy + 26, lines[0], "#8a8a8f", a, align="center")
                continue
            if kind == "typing":
                rrect(ctx, x + 30, cy, bw, bh, 31)
                setc(ctx, "#2c2c30")
                ctx.fill()
                for i in range(3):
                    ph = 0.5 + 0.5 * math.sin(t * 7.0 - i * 0.9)
                    setc(ctx, "#8e8e93", 0.45 + 0.5 * ph)
                    ctx.arc(x + 58 + i * 28, cy + 31 - 4 * ph, 8, 0, TAU)
                    ctx.fill()
                continue
            ui_font(ctx, 33)
            bx = x + 30 if kind == "in" else x + w - 30 - bw
            pop = 0.92 + 0.08 * min(1.0, age / 0.12) if t0 > 0 else 1.0
            ax = bx if kind == "in" else bx + bw
            ctx.save()
            ctx.translate(ax, cy + bh / 2)
            ctx.scale(pop, pop)
            ctx.translate(-ax, -(cy + bh / 2))
            rrect(ctx, bx, cy, bw, bh, 30)
            setc(ctx, "#2c2c30" if kind == "in" else "#3478f0", a)
            ctx.fill()
            for i, ln in enumerate(lines):
                text_at(ctx, bx + PADX, cy + PADY + 32 + i * LH, ln, "#f4f4f6", a)
            ctx.restore()
        ctx.restore()


class DoorGap(Scene):
    """Lying in bed in the dark, looking at the bedroom door. The kitchen light down the
    hall clicks on and lays a thin line of light under the door. Shadows pass through it
    while something sets the table, then two feet stop right outside. Three soft knocks.
    At the end the light is blocked low and wide, and then it goes out."""
    has_dynamic = True
    fog = 0.28
    push = 0.12
    focus = (0.5, 0.55)
    vignette = 0.9
    DX0, DX1, DY0, DY1 = 330, 750, 360, 1424
    FLOOR = 1440

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        ls = self.line_start
        self.t_on = self.word_time("clicks", 0, default=ls(0) + 1.5)
        self.t_scrape = self.word_time("scrapes", 1, default=ls(1) + 0.4)
        self.t_lock = self.word_time("lock", 2, default=ls(2) + 0.2)
        self.t_pass = [self.word_time(wd, 2, default=ls(2) + 2 + i) for i, wd in enumerate(("setting", "plate", "fork", "knife"))]
        self.t_knock = self.word_time("knocks", 3, default=ls(3) + 0.6)
        self.t_dinner = self.word_time("dinner", 4, default=ls(4) + 0.5)
        self.t_name = self.word_time("name", 5, default=ls(5) + 3.0)
        self.t_feet = self.t_knock - 1.1

    def camera(self, t):
        z, fx, fy = super().camera(t)
        for i in range(3):
            tk = self.t_knock + i * 0.26
            if tk <= t < tk + 0.09:
                fy += 0.0016 * (1 - (t - tk) / 0.09)
        return z, fx, fy

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#090a0d", 1), (1, "#06070a", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        # moonlight across the left wall, blinds-striped
        for k in range(9):
            yy = 470 + k * 58
            poly(ctx, [(0, yy + 40), (250, yy), (250, yy + 26), (0, yy + 72)])
            setc(ctx, "#7f93ad", 0.07)
            ctx.fill()
        # floor
        ctx.set_source(vgrad(ctx, 0, self.FLOOR, 0, H, [(0, "#0d0d0f", 1), (1, "#141416", 1)]))
        ctx.rectangle(0, self.FLOOR, W, H - self.FLOOR)
        ctx.fill()
        setc(ctx, "#000000", 0.5)
        ctx.set_line_width(2)
        for i in range(-10, 11):
            ctx.move_to(540 + i * 60, self.FLOOR)
            ctx.line_to(540 + i * 260, H)
            ctx.stroke()
        setc(ctx, "#121317")
        ctx.rectangle(0, self.FLOOR - 26, W, 26)
        ctx.fill()
        # door frame and slab
        x0, x1, y0, y1 = self.DX0, self.DX1, self.DY0, self.DY1
        setc(ctx, "#15171b")
        ctx.rectangle(x0 - 38, y0 - 38, x1 - x0 + 76, y1 - y0 + 52)
        ctx.fill()
        setc(ctx, "#040405")
        ctx.rectangle(x0 - 4, y0 - 4, x1 - x0 + 8, y1 - y0 + 22)
        ctx.fill()
        ctx.set_source(vgrad(ctx, x0, 0, x1, 0, [(0, "#1d2026", 1), (1, "#16181d", 1)]))
        ctx.rectangle(x0, y0, x1 - x0, y1 - y0)
        ctx.fill()
        for (px, py, pw, ph) in ((x0 + 46, y0 + 50, 140, 300), (x1 - 186, y0 + 50, 140, 300),
                                 (x0 + 46, y0 + 400, 140, 260), (x1 - 186, y0 + 400, 140, 260),
                                 (x0 + 46, y0 + 710, 140, 300), (x1 - 186, y0 + 710, 140, 300)):
            setc(ctx, "#0e1013")
            ctx.rectangle(px, py, pw, ph)
            ctx.fill()
            setc(ctx, "#262a31", 0.9)
            ctx.rectangle(px + 10, py + 10, pw - 20, ph - 20)
            ctx.fill()
            setc(ctx, "#6f7f95", 0.12)
            ctx.rectangle(px, py, 3, ph)
            ctx.fill()
        # knob and lock plate
        kx = x1 - 52
        setc(ctx, "#2b2e33")
        rrect(ctx, kx - 18, 860, 36, 150, 10)
        ctx.fill()
        ctx.set_source(rgrad(kx - 8, 965, 2, 30, [(0, "#8d96a3", 1), (1, "#2b3038", 1)]))
        ctx.arc(kx, 975, 26, 0, TAU)
        ctx.fill()
        setc(ctx, "#3a3e45")
        ctx.arc(kx, 895, 20, 0, TAU)
        ctx.fill()
        # dresser on the left, bed footboard in the foreground
        setc(ctx, "#050506")
        ctx.rectangle(20, 1040, 230, 400)
        ctx.fill()
        setc(ctx, "#2a2e36", 0.5)
        for yy in (1110, 1210, 1310):
            ctx.rectangle(110, yy, 50, 6)
            ctx.fill()
        setc(ctx, "#020203")
        ctx.move_to(-20, 1700)
        ctx.curve_to(300, 1640, 780, 1640, 1100, 1700)
        ctx.line_to(1100, H)
        ctx.line_to(-20, H)
        ctx.close_path()
        ctx.fill()
        ctx.rectangle(60, 1600, 46, 400)
        ctx.fill()
        ctx.rectangle(974, 1600, 46, 400)
        ctx.fill()

    def occluders(self, t):
        """Dark spans along the gap under the door, as (x_center, half_width, strength)."""
        cx = (self.DX0 + self.DX1) / 2
        out = []
        for tp in self.t_pass:
            k = (t - tp) / 0.7
            if 0 <= k <= 1:
                out.append((self.DX0 - 60 + (self.DX1 - self.DX0 + 120) * k, 70, 0.55 * math.sin(k * math.pi)))
        if t >= self.t_feet:
            arrive = ramp(t, self.t_feet, self.t_feet + 0.9)
            leave = ramp(t, self.t_dinner + 0.9, self.t_dinner + 1.8)
            off = (1 - arrive) * 260
            for d in (-48, 48):
                out.append((cx + off + d, 26, 0.95 * (1 - leave)))
            low = ramp(t, self.t_dinner + 1.0, self.t_dinner + 2.4)
            if low > 0:
                out.append((cx, 150 * low, 0.92 * low))
        return out

    def dynamic(self, ctx, t):
        x0, x1, y1 = self.DX0, self.DX1, self.DY1
        on = ramp(t, self.t_on, self.t_on + 0.05) * (1 - ramp(t, self.t_name + 0.25, self.t_name + 0.3))
        if t > self.t_on and t < self.t_on + 0.5:
            on *= 0.75 + 0.25 * (math.sin(t * 90) > -0.3)
        if self.t_scrape <= t < self.t_scrape + 0.6:
            on *= 0.85 + 0.15 * math.sin((t - self.t_scrape) * 40)
        # the lock: thumb-turn swings from vertical to horizontal
        lk = ramp(t, self.t_lock, self.t_lock + 0.15)
        kx = x1 - 52
        ctx.save()
        ctx.translate(kx, 895)
        ctx.rotate(lk * math.pi / 2)
        setc(ctx, "#8a929d")
        rrect(ctx, -6, -18, 12, 36, 5)
        ctx.fill()
        ctx.restore()
        if on <= 0.002:
            return
        occ = self.occluders(t)
        # light spilling into the room from under the door
        n = 48
        for i in range(n):
            xa = x0 + 6 + (x1 - x0 - 12) * i / n
            xb = x0 + 6 + (x1 - x0 - 12) * (i + 1) / n
            xm = (xa + xb) / 2
            dark = 0.0
            for (ox, hw, s) in occ:
                if abs(xm - ox) < hw:
                    dark = max(dark, s)
            lv = on * (1 - dark)
            if lv <= 0.01:
                continue
            fa = (xa - 540) * 0.55
            fb = (xb - 540) * 0.55
            poly(ctx, [(xa, self.FLOOR), (xb, self.FLOOR), (xb + fb, self.FLOOR + 230), (xa + fa, self.FLOOR + 230)])
            ctx.set_source(vgrad(ctx, 0, self.FLOOR, 0, self.FLOOR + 230,
                                 [(0, "#ffc47a", 0.32 * lv), (1, "#ffc47a", 0.0)]))
            ctx.fill()
            setc(ctx, "#ffd9a0", 0.95 * lv)
            ctx.rectangle(xa, y1 + 2, xb - xa + 0.5, 12)
            ctx.fill()
        # faint leak along the latch-side edge of the door
        setc(ctx, "#ffcf8f", 0.12 * on)
        ctx.rectangle(x1 + 1, self.DY0 + 10, 2, y1 - self.DY0 - 10)
        ctx.fill()



# ----------------------------------------------------------------- File 012 (New Year's roof) scenes
FW_COLS = ["#ffd27a", "#ff5a4f", "#f4f1ff", "#6fe0d0", "#ffb347", "#c38bff", "#ff8fc8"]
CONF_COLS = ["#e8c25a", "#d9dde6", "#e0483e", "#56c7b8", "#f0a43a", "#b9a2ff"]
FROST = "#a9c3e0"
WARM_RIM = "#ffcf9a"


def fireworks_plan(rng, dur, xr, yr, every=(0.65, 1.25), rr=(140, 230)):
    out, t = [], -1.6
    while t < dur + 1.0:
        t += rng.uniform(*every)
        out.append({"t": t, "x": rng.uniform(*xr), "y": rng.uniform(*yr), "r": rng.uniform(*rr),
                    "col": FW_COLS[int(rng.integers(len(FW_COLS)))], "n": int(rng.integers(26, 38)),
                    "rot": rng.uniform(0, TAU), "ring": bool(rng.random() < 0.3)})
    return out


def draw_fireworks(ctx, plan, t, sky_glow=True, alpha=1.0):
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for b in plan:
        age = t - b["t"]
        if age < -0.55 or age > 2.6:
            continue
        bx, by = b["x"], b["y"]
        if age < 0:
            k = (age + 0.55) / 0.55
            y = by + (1 - k) * 420
            setc(ctx, "#ffe4b0", 0.75 * alpha)
            ctx.arc(bx, y, 3.2, 0, TAU)
            ctx.fill()
            setc(ctx, "#ffd59a", 0.25 * alpha)
            ctx.set_line_width(2)
            ctx.move_to(bx, y)
            ctx.line_to(bx + math.sin(y * 0.05) * 2, y + 70)
            ctx.stroke()
            continue
        flash = max(0.0, 1 - age / 0.45)
        if sky_glow and flash > 0:
            glow(ctx, bx, by, b["r"] * 3.2, b["col"], 0.16 * flash * alpha)
            glow(ctx, bx, by, b["r"] * 0.8, "#ffffff", 0.3 * flash * alpha)
        if fade_glow := max(0.0, 1 - age / 1.6):
            glow(ctx, bx, by + 30, b["r"] * 1.4, b["col"], 0.09 * fade_glow * alpha)
        fade = max(0.0, 1 - age / 2.4) ** 1.4
        R = b["r"] * (1 - math.exp(-age * 3.4))
        drop = 46 * age * age
        n = b["n"]
        for i in range(n):
            a = b["rot"] + TAU * i / n
            rr = R * (1.0 if b["ring"] else (0.86 + 0.14 * math.sin(i * 7.7)))
            x1, y1 = bx + math.cos(a) * rr, by + math.sin(a) * rr + drop
            r0 = rr * max(0.0, 0.74 - 0.1 * age)
            x0, y0 = bx + math.cos(a) * r0, by + math.sin(a) * r0 + drop * 0.7
            setc(ctx, b["col"], 0.9 * fade * alpha)
            ctx.set_line_width(3.6)
            ctx.move_to(x0, y0)
            ctx.line_to(x1, y1)
            ctx.stroke()
            tw = 0.75 + 0.25 * math.sin(age * 40 + i * 2.1)
            setc(ctx, "#fff6e6", 0.9 * fade * tw * alpha)
            ctx.arc(x1, y1, 3.8, 0, TAU)
            ctx.fill()


def reflect_fireworks(ctx, plan, t, y0, y1, W, alpha=1.0):
    """Wavy coloured streaks on the river under each young burst."""
    for b in plan:
        age = t - b["t"]
        if age < 0 or age > 2.0:
            continue
        k = max(0.0, 1 - age / 2.0) ** 1.5
        for j in range(9):
            yy = y0 + 6 + (y1 - y0 - 12) * j / 8
            wob = math.sin(t * 3 + j * 1.7) * 10
            ww = b["r"] * (0.25 + 0.35 * (j / 8))
            setc(ctx, b["col"], 0.16 * k * alpha * (1 - 0.6 * j / 8))
            ctx.rectangle(b["x"] - ww / 2 + wob, yy, ww, 3)
            ctx.fill()


def skyline(ctx, rng, W, base, hmin, hmax, wmin=50, wmax=130, col="#06070c", win=0.32):
    x, out = -20, []
    while x < W + 20:
        w = rng.uniform(wmin, wmax)
        h = rng.uniform(hmin, hmax) * (1.6 if rng.random() < 0.12 else 1.0)
        out.append((x, base - h, w, h))
        x += w + rng.uniform(-6, 4)
    for (bx, by, bw, bh) in out:
        setc(ctx, mixc(col, "#141826", rng.uniform(0, 0.5)))
        ctx.rectangle(bx, by, bw, bh + 2)
        ctx.fill()
        if rng.random() < 0.2:
            ctx.rectangle(bx + bw * 0.45, by - bh * 0.18, 4, bh * 0.18)
            ctx.fill()
            setc(ctx, "#ff3b30", 0.8)
            ctx.arc(bx + bw * 0.45 + 2, by - bh * 0.18, 3, 0, TAU)
            ctx.fill()
        cols = max(1, int(bw // 16))
        rows = max(1, int(bh // 22))
        for r in range(rows):
            for c in range(cols):
                if rng.random() < win:
                    setc(ctx, "#ffd894" if rng.random() < 0.75 else "#cfe0ff", rng.uniform(0.25, 0.7))
                    ctx.rectangle(bx + 6 + c * 16, by + 10 + r * 22, 7, 9)
                    ctx.fill()
    return out


def roof_base(ctx, rng, W, H, horizon, river_h, parapet_y, sky_low="#2b1c38", hmin=70, hmax=240):
    ctx.set_source(vgrad(ctx, 0, 0, 0, horizon, [(0, "#020309", 1), (0.55, "#0a0d20", 1), (1, sky_low, 1)]))
    ctx.rectangle(0, 0, W, horizon + 2)
    ctx.fill()
    glow(ctx, W * 0.5, horizon, 900, "#4a2a3a", 0.25)
    for _ in range(70):
        setc(ctx, "#cfd8e6", rng.uniform(0.1, 0.45))
        ctx.arc(rng.uniform(0, W), rng.uniform(0, horizon * 0.55), rng.uniform(0.7, 1.8), 0, TAU)
        ctx.fill()
    bl = skyline(ctx, rng, W, horizon, hmin, hmax)
    # river
    ctx.set_source(vgrad(ctx, 0, horizon, 0, horizon + river_h,
                         [(0, "#1d1630", 1), (1, "#0a0b14", 1)]))
    ctx.rectangle(0, horizon, W, river_h)
    ctx.fill()
    for (bx, by, bw, bh) in bl:
        if rng.random() < 0.6:
            for j in range(4):
                setc(ctx, "#ffd894", rng.uniform(0.06, 0.16))
                ctx.rectangle(bx + rng.uniform(0, bw * 0.6), horizon + 8 + j * river_h / 5, rng.uniform(10, 34), 2)
                ctx.fill()
    # parapet and roof deck
    setc(ctx, "#0e0f15")
    ctx.rectangle(0, parapet_y, W, 70)
    ctx.fill()
    setc(ctx, "#2a2c36", 0.9)
    ctx.rectangle(0, parapet_y, W, 6)
    ctx.fill()
    ctx.set_source(vgrad(ctx, 0, parapet_y + 70, 0, H, [(0, "#0b0b0f", 1), (1, "#030304", 1)]))
    ctx.rectangle(0, parapet_y + 70, W, H - parapet_y - 70)
    ctx.fill()
    return bl


def string_lights(ctx, W, y_top, sag, n_strands=2, t=0.0, bulbs=15, dim=1.0, spread=70):
    for s in range(n_strands):
        ya = y_top + s * spread
        setc(ctx, "#000000", 0.85)
        ctx.set_line_width(2)
        pts = []
        for i in range(41):
            u = i / 40
            pts.append((-10 + (W + 20) * u, ya + sag * 4 * u * (1 - u) + (s * 25) * u))
        ctx.move_to(*pts[0])
        for q in pts[1:]:
            ctx.line_to(*q)
        ctx.stroke()
        for i in range(bulbs):
            u = (i + 0.5) / bulbs
            x = -10 + (W + 20) * u
            y = ya + sag * 4 * u * (1 - u) + (s * 25) * u + 10
            tw = dim * (0.85 + 0.15 * math.sin(t * 2.3 + i * 1.9 + s))
            glow(ctx, x, y, 34, "#ffb867", 0.22 * tw)
            setc(ctx, "#ffe2a6", 0.95 * tw)
            oval(ctx, x, y, 5, 7)
            ctx.fill()


def number_balloons(ctx, x, y, size, txt, t, tie_y, still=False):
    ctx.select_font_face("Anton")
    ctx.set_font_size(size)
    for i, ch in enumerate(txt):
        cx = x + i * size * 0.5
        bob = 0.0 if still else math.sin(t * 1.3 + i * 1.1) * 8
        rot = 0.0 if still else math.sin(t * 0.9 + i * 0.7) * 0.05
        e = extents(ctx, ch)
        # string
        setc(ctx, "#c9b88a", 0.55)
        ctx.set_line_width(1.6)
        ctx.move_to(cx, y + bob + 6)
        ctx.curve_to(cx + 12, y + (tie_y - y) * 0.4, cx - 10, y + (tie_y - y) * 0.7, cx + 4 - i * 6, tie_y)
        ctx.stroke()
        ctx.save()
        ctx.translate(cx, y + bob)
        ctx.rotate(rot)
        ctx.move_to(-e.width / 2 - e.x_bearing, 0)
        ctx.text_path(ch)
        ctx.set_source(vgrad(ctx, 0, -e.height, 0, 0, [(0, "#fff0b8", 1), (0.35, "#e6b94a", 1), (1, "#8a5d17", 1)]))
        ctx.fill_preserve()
        setc(ctx, "#5c3a0c", 0.9)
        ctx.set_line_width(3)
        ctx.stroke()
        ctx.restore()


def paper_crown(ctx, cx, base_y, w, h, turn=1.0, a=1.0):
    """Gold paper party crown; turn 0 = seen side-on (narrow), 1 = facing us."""
    ww = w * (0.42 + 0.58 * turn)
    off = (1 - turn) * w * 0.18
    x0 = cx - ww / 2 + off
    n = 5
    pts = [(x0, base_y), (x0 + ww, base_y), (x0 + ww, base_y - h * 0.42)]
    for i in range(2 * n, -1, -1):
        px = x0 + ww * i / (2 * n)
        py = base_y - (h if i % 2 == 1 else h * 0.42)
        pts.append((px, py))
    poly(ctx, pts)
    ctx.set_source(vgrad(ctx, 0, base_y - h, 0, base_y,
                         [(0, "#fff1b0", a), (0.45, "#e3b347", a), (1, "#8f6418", a)]))
    ctx.fill()
    setc(ctx, "#6b470c", 0.8 * a)
    ctx.set_line_width(2)
    ctx.move_to(x0 + 2, base_y - h * 0.2)
    ctx.line_to(x0 + ww - 2, base_y - h * 0.2)
    ctx.stroke()
    for i in range(1, 2 * n, 2):
        px = x0 + ww * i / (2 * n)
        setc(ctx, "#fff7d0", 0.9 * a)
        ctx.arc(px, base_y - h + 3, 3.2, 0, TAU)
        ctx.fill()
    glow(ctx, x0 + ww / 2, base_y - h * 0.5, ww * 1.2, "#ffcf6a", 0.12 * a)


def partier_pose(p, t):
    """Arms and offsets for a dancing silhouette at time t."""
    f, ph = p.get("f", 1.0), p.get("ph", 0.0)
    bounce = abs(math.sin(math.pi * f * t + ph))
    sway = math.sin(math.pi * f * 0.5 * t + ph * 1.3)
    amp = p.get("amp", 0.035) * p["h"]
    dy = -bounce * amp
    pose = p["pose"]
    s8 = 8 * sway
    if pose == "cheer":
        arms = [{"side": -1, "a1": 150 + s8, "a2": 165 + s8}, {"side": 1, "a1": 150 - s8, "a2": 165 - s8}]
    elif pose == "one_up":
        arms = [{"side": -1, "a1": 10, "a2": 6}, {"side": 1, "a1": 158 + 10 * sway, "a2": 172 + 8 * sway}]
    elif pose == "cup":
        arms = [{"side": -1, "a1": 14, "a2": 30}, {"side": 1, "a1": 142 + 5 * sway, "a2": 172, "hand": False}]
    elif pose == "horn":
        arms = [{"side": -1, "a1": 12, "a2": 10}, {"side": 1, "a1": 38, "a2": 176, "hand": False}]
    elif pose == "phone":
        arms = [{"side": -1, "a1": 10, "a2": 8}, {"side": 1, "a1": 128, "a2": 178, "hand": False}]
    elif pose == "still":
        arms = [{"side": -1, "a1": 4, "a2": 2}, {"side": 1, "a1": 4, "a2": 2}]
        dy, sway = 0.0, 0.0
    else:
        arms = [{"side": -1, "a1": 14 + 6 * sway, "a2": 10}, {"side": 1, "a1": 14 - 6 * sway, "a2": 10}]
    tilt = p.get("tilt", 0.0) + 5 * sway
    return arms, dy, sway, tilt


def person(ctx, cx, top, Hf, col="#000000", a=1.0, arms=(), head_dx=0.0, head_dy=0.0, tilt=0.0, shoulders=1.0):
    """Ordinary-proportioned standing silhouette; Hf = full height, head top at `top`.
    arms like figure(): {side, a1, a2, l1, l2, hand} with angles from straight down."""
    setc(ctx, col, a)
    hrx, hry = 0.06 * Hf, 0.073 * Hf
    hx, hy = cx + head_dx, top + hry + head_dy
    ctx.save()
    ctx.translate(hx, hy)
    ctx.rotate(math.radians(tilt))
    ctx.scale(hrx, hry)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    ctx.fill()
    sy = top + 0.185 * Hf
    sw = 0.125 * Hf * shoulders
    poly(ctx, [(hx - 0.03 * Hf, hy + hry * 0.5), (hx + 0.03 * Hf, hy + hry * 0.5),
               (cx + 0.035 * Hf, sy + 3), (cx - 0.035 * Hf, sy + 3)])
    ctx.fill()
    wy, hipy = top + 0.45 * Hf, top + 0.53 * Hf
    ctx.move_to(cx - 0.035 * Hf, sy - 2)
    ctx.curve_to(cx - sw * 0.8, sy - 2, cx - sw, sy + 0.01 * Hf, cx - sw, sy + 0.05 * Hf)
    ctx.curve_to(cx - sw * 0.95, sy + 0.16 * Hf, cx - 0.09 * Hf, wy - 0.05 * Hf, cx - 0.09 * Hf, wy)
    ctx.line_to(cx - 0.105 * Hf, hipy)
    ctx.line_to(cx + 0.105 * Hf, hipy)
    ctx.line_to(cx + 0.09 * Hf, wy)
    ctx.curve_to(cx + 0.09 * Hf, wy - 0.05 * Hf, cx + sw * 0.95, sy + 0.16 * Hf, cx + sw, sy + 0.05 * Hf)
    ctx.curve_to(cx + sw, sy + 0.01 * Hf, cx + sw * 0.8, sy - 2, cx + 0.035 * Hf, sy - 2)
    ctx.close_path()
    ctx.fill()
    for sd in (-1, 1):
        limb(ctx, [(cx + sd * 0.055 * Hf, hipy - 0.02 * Hf), (cx + sd * 0.062 * Hf, top + 0.75 * Hf),
                   (cx + sd * 0.07 * Hf, top + 0.985 * Hf)], 0.075 * Hf, col, a)
    ends = []
    for arm in arms:
        sd = arm["side"]
        x0, y0 = cx + sd * sw * 0.86, sy + 0.025 * Hf
        a1, a2 = math.radians(arm["a1"]), math.radians(arm["a2"])
        l1, l2 = arm.get("l1", 0.175) * Hf, arm.get("l2", 0.165) * Hf
        x1, y1 = x0 + sd * math.sin(a1) * l1, y0 + math.cos(a1) * l1
        x2, y2 = x1 + sd * math.sin(a2) * l2, y1 + math.cos(a2) * l2
        limb(ctx, [(x0, y0), (x1, y1)], 0.052 * Hf, col, a)
        limb(ctx, [(x1, y1), (x2, y2)], 0.044 * Hf, col, a)
        if arm.get("hand", True):
            hand(ctx, x2, y2, 0.06 * Hf, math.degrees(math.atan2(y2 - y1, x2 - x1)) + 90, col, a)
        ends.append((x2, y2))
    return {"head": (hx, hy, hrx, hry), "shoulder_y": sy, "hands": ends}


def partier(ctx, p, t, rim=None, rim_a=0.0, col="#000000"):
    """Party guest silhouette (front-on, ordinary proportions, with a prop)."""
    arms, dy, sway, tilt = partier_pose(p, t)
    x, top, h = p["x"], p["top"] + dy, p["h"]
    Hf = 1.6 * h

    def body(c, a, ox, oy):
        info = person(ctx, x + ox, top + oy, Hf, c, a, arms=arms, head_dx=sway * h * 0.025, tilt=tilt,
                      shoulders=p.get("shoulders", 1.0))
        hx, hy, hrx, hry = info["head"]
        hands = info["hands"]
        if p.get("hat"):
            setc(ctx, c, a)
            poly(ctx, [(hx - hrx * 0.7, hy - hry * 0.6), (hx + hrx * 0.7, hy - hry * 0.6), (hx + hrx * 0.25, hy - hry * 2.3)])
            ctx.fill()
        if p["pose"] == "cup" and hands:
            hx2, hy2 = hands[-1]
            setc(ctx, c, a)
            poly(ctx, [(hx2 - 0.05 * h, hy2 - 0.13 * h), (hx2 + 0.05 * h, hy2 - 0.13 * h),
                       (hx2 + 0.035 * h, hy2 + 0.02 * h), (hx2 - 0.035 * h, hy2 + 0.02 * h)])
            ctx.fill()
        if p["pose"] == "phone" and hands:
            hx2, hy2 = hands[-1]
            setc(ctx, c, a)
            rrect(ctx, hx2 - 0.04 * h, hy2 - 0.14 * h, 0.08 * h, 0.14 * h, 4)
            ctx.fill()
        return info

    if rim and rim_a > 0:
        body(rim, rim_a, 0, -4)
        body(rim, rim_a * 0.6, -3, 0)
        body(rim, rim_a * 0.6, 3, 0)
    info = body(col if rim != FROST else "#06080c", 1.0, 0, 0)
    if p["pose"] == "horn":
        hx, hy, hrx, hry = info["head"]
        blow = p.get("blow_override")
        e = blow if blow is not None else 0.5 + 0.5 * math.sin(t * 4.0 + p.get("ph", 0))
        L = 0.42 * h
        mx, my = hx + hrx * 0.55, hy + hry * 0.38
        ex, ey = mx + L * (0.25 + 0.75 * e), my - 0.03 * h * e
        ctx.set_line_cap(cairo.LINE_CAP_BUTT)
        ctx.set_source(vgrad(ctx, mx, 0, ex, 0, [(0, "#b8322b", 1), (1, "#e6b94a", 1)]))
        ctx.set_line_width(0.05 * h)
        ctx.move_to(mx, my)
        ctx.line_to(ex, ey)
        ctx.stroke()
        cr = 0.055 * h * (1 - e) + 0.012 * h
        setc(ctx, "#e6b94a")
        ctx.set_line_width(0.035 * h)
        ctx.arc(ex, ey - cr, cr, math.pi / 2, math.pi / 2 + TAU * 0.85)
        ctx.stroke()
        if e > 0.6:
            setc(ctx, "#f3d27a", 0.8)
            for k in range(4):
                ang = -0.6 + k * 0.4
                ctx.set_line_width(2)
                ctx.move_to(ex, ey)
                ctx.line_to(ex + math.cos(ang) * 0.06 * h, ey + math.sin(ang) * 0.06 * h)
                ctx.stroke()
    if p["pose"] == "phone":
        hx2, hy2 = info["hands"][-1]
        setc(ctx, "#cfe3ff", 0.85)
        rrect(ctx, hx2 - 0.032 * h, hy2 - 0.132 * h, 0.064 * h, 0.12 * h, 3)
        ctx.fill()
        glow(ctx, hx2, hy2 - 0.07 * h, 0.25 * h, "#9fc4ff", 0.18)
    return info


def make_confetti(rng, n, x0, x1, ytop, ybot):
    out = []
    for _ in range(n):
        out.append({"x": rng.uniform(x0, x1), "y0": rng.uniform(ytop, ybot), "v": rng.uniform(45, 95),
                    "sw": rng.uniform(6, 20), "w": rng.uniform(1.2, 2.6), "ph": rng.uniform(0, TAU),
                    "spin": rng.uniform(3, 7), "col": CONF_COLS[int(rng.integers(len(CONF_COLS)))],
                    "s": rng.uniform(9, 15)})
    return out


def confetti_pos(c, t, ytop, span):
    y = ytop + (c["y0"] - ytop + c["v"] * t) % span
    x = c["x"] + c["sw"] * math.sin(c["w"] * t + c["ph"])
    return x, y, c["spin"] * t + c["ph"]


def draw_confetti(ctx, pieces, t, ytop, ybot, freezes=(), freeze_all=None, alpha=1.0):
    span = ybot - ytop
    for c in pieces:
        te = t
        if freeze_all is not None:
            te = min(t, freeze_all)
        else:
            for (fx, fy, rx, ry, tf) in freezes:
                if t >= tf:
                    x, y, _ = confetti_pos(c, tf, ytop, span)
                    if ((x - fx) / rx) ** 2 + ((y - fy) / ry) ** 2 <= 1:
                        te = tf
                        break
        x, y, sp = confetti_pos(c, te, ytop, span)
        edge = min(1.0, (y - ytop) / 40, (ybot - y) / 40)
        if edge <= 0:
            continue
        ctx.save()
        ctx.translate(x, y)
        ctx.rotate(sp * 0.4)
        sx = max(0.15, abs(math.cos(sp)))
        setc(ctx, c["col"], 0.85 * edge * alpha * (0.55 + 0.45 * sx))
        ctx.rectangle(-c["s"] * sx / 2, -c["s"] * 0.22, c["s"] * sx, c["s"] * 0.44)
        ctx.fill()
        ctx.restore()


def crown_guest_fig(ctx, cx, top, h, nod=0.0, turn=1.0, rim=None, rim_a=0.0):
    """The uninvited guest: an ordinary, perfectly upright silhouette with its arms at its
    sides and a gold paper crown. nod 0..1 dips the head; turn 0 = side-on, 1 = facing us."""
    Hf = 1.6 * h
    arms = [{"side": -1, "a1": 3, "a2": 1}, {"side": 1, "a1": 3, "a2": 1}]
    hdx = (1 - turn) * 0.01 * Hf
    if rim and rim_a > 0:
        person(ctx, cx, top - 4, Hf, rim, rim_a, arms=arms, head_dx=hdx, head_dy=nod * 0.03 * Hf)
        person(ctx, cx + 3, top, Hf, rim, rim_a * 0.6, arms=arms, head_dx=hdx, head_dy=nod * 0.03 * Hf)
        person(ctx, cx - 3, top, Hf, rim, rim_a * 0.6, arms=arms, head_dx=hdx, head_dy=nod * 0.03 * Hf)
    info = person(ctx, cx, top, Hf, "#000000", 1.0, arms=arms, head_dx=hdx, head_dy=nod * 0.03 * Hf)
    hx, hy, hrx, hry = info["head"]
    paper_crown(ctx, hx, hy - hry * 0.5, hrx * 2.4, 0.085 * Hf, turn)


class RooftopCountdown(Scene):
    """Wide shot of a crowded New Year's rooftop: skyline across the river, fireworks, string
    lights, gold 2027 balloons, everyone cheering. On the spoken "Minus one" the guy by the
    speakers on the left stops dead, cup raised, and the confetti over his head stops falling."""
    has_dynamic = True
    fog = 0.18
    grain = 0.9
    push = 0.07
    focus = (0.5, 0.52)
    vignette = 0.8
    HOR, RIV, PAR = 790, 120, 930

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        rng = np.random.default_rng(self.p.get("seed", 71) + 5)
        self.fw = fireworks_plan(rng, self.dur, (140, 940), (290, 500), rr=(180, 290))
        self.t_m1 = self.word_time("minus", 2, default=self.line_start(2) + 4.0)
        self.conf = make_confetti(rng, 150, 0, W, 520, 1500)
        P = []
        for x, top, h, pose in ((110, 840, 150, "cheer"), (330, 832, 156, "one_up"), (470, 848, 150, "cheer"),
                                (640, 836, 160, "phone"), (790, 846, 152, "cheer"), (930, 838, 158, "one_up"),
                                (1040, 850, 150, "cheer")):
            P.append({"x": x, "top": top, "h": h, "pose": pose})
        for x, top, h, pose in ((420, 905, 215, "cheer"), (620, 900, 222, "sway"), (840, 908, 214, "cheer"),
                                (980, 912, 220, "one_up")):
            P.append({"x": x, "top": top, "h": h, "pose": pose})
        self.guy = {"x": 240, "top": 900, "h": 225, "pose": "cup", "tilt": -6, "freeze": self.t_m1}
        P.append(self.guy)
        for x, top, h, pose in ((120, 1010, 300, "one_up"), (560, 1000, 310, "cheer"), (930, 1015, 300, "cheer")):
            P.append({"x": x, "top": top, "h": h, "pose": pose})
        for x, top, h, pose in ((340, 1240, 430, "sway"), (790, 1230, 440, "sway")):
            P.append({"x": x, "top": top, "h": h, "pose": pose, "amp": 0.015})
        for q in P:
            q.setdefault("f", rng.uniform(1.7, 2.3))
            q.setdefault("ph", rng.uniform(0, TAU))
            q.setdefault("hat", rng.random() < 0.25)
        self.people = sorted(P, key=lambda q: q["h"])

    def static(self, ctx):
        roof_base(ctx, self.rng, self.W, self.H, self.HOR, self.RIV, self.PAR)
        # speaker stack on the left
        setc(ctx, "#050507")
        ctx.rectangle(20, 960, 150, 330)
        ctx.fill()
        for cy, r in ((1030, 40), (1130, 52), (1235, 40)):
            setc(ctx, "#15161c")
            ctx.arc(95, cy, r, 0, TAU)
            ctx.fill()
            setc(ctx, "#050507")
            ctx.arc(95, cy, r * 0.45, 0, TAU)
            ctx.fill()

    def dynamic(self, ctx, t):
        W = self.W
        ctx.save()
        ctx.rectangle(0, 0, W, self.HOR - 60)
        ctx.clip()
        draw_fireworks(ctx, self.fw, t)
        ctx.restore()
        ctx.save()
        ctx.rectangle(0, self.HOR, W, self.RIV)
        ctx.clip()
        reflect_fireworks(ctx, self.fw, t, self.HOR, self.HOR + self.RIV, W)
        ctx.restore()
        string_lights(ctx, W, 600, 120, t=t, bulbs=14)
        number_balloons(ctx, 760, 760, 120, "2027", t, self.PAR + 4)
        fz = self.guy["freeze"]
        draw_confetti(ctx, self.conf, t, 520, 1500, freezes=[(self.guy["x"], 760, 120, 110, fz)])
        for q in self.people:
            te = min(t, q["freeze"]) if q.get("freeze") is not None else t
            frozen = q.get("freeze") is not None and t >= q["freeze"]
            if frozen:
                partier(ctx, q, te, FROST, 0.5 * ramp(t, q["freeze"], q["freeze"] + 0.4))
            else:
                partier(ctx, q, te, WARM_RIM, 0.22)


class StillParty(Scene):
    """Closer on the crowd. The guy by the speakers is stopped mid-laugh with his cup up and a
    cloud of confetti hanging motionless over him. The girl with the noisemaker freezes with it
    half unrolled on "Minus two", then two more dancers stop while the rest dance around them."""
    has_dynamic = True
    fog = 0.16
    grain = 0.9
    push = 0.08
    focus = (0.45, 0.48)
    vignette = 0.82
    HOR, RIV, PAR = 860, 100, 960

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        rng = np.random.default_rng(self.p.get("seed", 72) + 5)
        self.fw = fireworks_plan(rng, self.dur, (150, 930), (280, 480), rr=(160, 250))
        ls = self.line_start
        self.t_m2 = self.word_time("minus", 2, default=ls(2) + 0.2)
        self.t_num = self.word_time("number", 3, default=ls(3) + 0.6)
        self.t_stop = self.word_time("stops", 3, default=ls(3) + 1.8)
        self.conf = make_confetti(rng, 190, 0, W, 380, 1560)
        self.guy = {"x": 330, "top": 770, "h": 330, "pose": "cup", "tilt": -8, "freeze": -1.0, "ph": 0.9}
        self.girl = {"x": 720, "top": 830, "h": 300, "pose": "horn", "freeze": self.t_m2, "ph": 0.3, "f": 1.0}
        P = [self.guy, self.girl]
        for x, top, h, pose in ((150, 880, 170, "cheer"), (500, 870, 180, "one_up"), (620, 885, 172, "cheer"),
                                (900, 875, 176, "cheer"), (1050, 890, 170, "one_up")):
            P.append({"x": x, "top": top, "h": h, "pose": pose})
        self.d1 = {"x": 540, "top": 930, "h": 290, "pose": "cheer", "freeze": self.t_num}
        self.d2 = {"x": 940, "top": 900, "h": 300, "pose": "one_up", "freeze": self.t_stop}
        P += [self.d1, self.d2]
        P.append({"x": 120, "top": 1060, "h": 360, "pose": "sway"})
        P.append({"x": 1000, "top": 1080, "h": 370, "pose": "cheer"})
        P.append({"x": 700, "top": 1300, "h": 470, "pose": "sway", "amp": 0.012})
        for q in P:
            q.setdefault("f", rng.uniform(1.7, 2.3))
            q.setdefault("ph", rng.uniform(0, TAU))
            q.setdefault("hat", rng.random() < 0.2)
        self.girl["hat"] = True
        self.people = sorted(P, key=lambda q: q["h"])

    def static(self, ctx):
        roof_base(ctx, self.rng, self.W, self.H, self.HOR, self.RIV, self.PAR, hmin=60, hmax=200)
        setc(ctx, "#050507")
        ctx.rectangle(-10, 900, 190, 560)
        ctx.fill()
        for cy, r in ((1000, 55), (1150, 72), (1310, 55)):
            setc(ctx, "#16171d")
            ctx.arc(85, cy, r, 0, TAU)
            ctx.fill()
            setc(ctx, "#050507")
            ctx.arc(85, cy, r * 0.45, 0, TAU)
            ctx.fill()

    def dynamic(self, ctx, t):
        W = self.W
        ctx.save()
        ctx.rectangle(0, 0, W, self.HOR - 70)
        ctx.clip()
        draw_fireworks(ctx, self.fw, t)
        ctx.restore()
        ctx.save()
        ctx.rectangle(0, self.HOR, W, self.RIV)
        ctx.clip()
        reflect_fireworks(ctx, self.fw, t, self.HOR, self.HOR + self.RIV, W)
        ctx.restore()
        string_lights(ctx, W, 470, 130, t=t, bulbs=12, spread=80)
        freezes = [(self.guy["x"] - 10, 600, 190, 190, -1.0), (self.girl["x"], 690, 150, 150, self.t_m2),
                   (self.d1["x"], 730, 140, 150, self.t_num), (self.d2["x"], 700, 140, 150, self.t_stop)]
        draw_confetti(ctx, self.conf, t, 380, 1560, freezes=freezes)
        for q in self.people:
            fz = q.get("freeze")
            frozen = fz is not None and t >= fz
            te = min(t, fz) if fz is not None and fz >= 0 else (0.62 if fz is not None else t)
            if q is self.girl:
                q["blow_override"] = 0.5 if frozen else None
            if frozen:
                partier(ctx, q, te, FROST, 0.55 * (ramp(t, fz, fz + 0.4) if fz >= 0 else 1.0))
            else:
                partier(ctx, q, te, WARM_RIM, 0.22)


class CrownGuest(Scene):
    """At the parapet, backlit by the fireworks, one guest stands perfectly still facing the
    crowd instead of the sky: a plain silhouette in a gold paper crown. It gives a small nod at
    each number. Frozen guests fill the foreground, one of them still reaching for the sky."""
    has_dynamic = True
    fog = 0.2
    grain = 0.9
    push = 0.1
    focus = (0.5, 0.45)
    vignette = 0.88
    HOR, RIV, PAR = 900, 110, 1010

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        rng = np.random.default_rng(self.p.get("seed", 73) + 5)
        self.fw = fireworks_plan(rng, self.dur, (180, 900), (300, 560), every=(0.8, 1.4), rr=(170, 260))
        ls = self.line_start
        self.t_find = self.word_time("find", 0, default=ls(0) + 0.5)
        self.t_grab = self.word_time("grab", 2, default=ls(2) + 0.3)
        self.t_cold = self.word_time("cold", 2, default=ls(2) + 2.0)
        nods = [self.word_time(w, 1, default=ls(1) + 1.0 + i) for i, w in enumerate(("number", "nods", "checking", "list"))]
        k = nods[-1] + 1.5
        while k < self.dur:
            nods.append(k)
            k += 1.45
        self.nods = nods
        self.conf = make_confetti(rng, 120, 0, W, 300, 1650)
        self.fg = [{"x": 120, "top": 960, "h": 520, "pose": "still", "f": 1.0, "ph": 0.0},
                   {"x": 970, "top": 900, "h": 540, "pose": "one_up", "f": 1.0, "ph": 0.4, "tilt": 6}]

    def nod(self, t):
        v = 0.0
        for tn in self.nods:
            d = t - tn
            if 0 <= d < 0.7:
                v = max(v, math.sin(math.pi * d / 0.7))
        return v

    def camera(self, t):
        z, fx, fy = super().camera(t)
        if self.t_grab <= t < self.t_grab + 0.25:
            fx += 0.004 * math.sin((t - self.t_grab) * 60)
        return z, fx, fy

    def static(self, ctx):
        roof_base(ctx, self.rng, self.W, self.H, self.HOR, self.RIV, self.PAR, hmin=60, hmax=220)
        string_lights(ctx, self.W, 420, 110, bulbs=12, n_strands=1)

    def dynamic(self, ctx, t):
        W = self.W
        ctx.save()
        ctx.rectangle(0, 0, W, self.HOR - 70)
        ctx.clip()
        draw_fireworks(ctx, self.fw, t)
        ctx.restore()
        ctx.save()
        ctx.rectangle(0, self.HOR, W, self.RIV)
        ctx.clip()
        reflect_fireworks(ctx, self.fw, t, self.HOR, self.HOR + self.RIV, W)
        ctx.restore()
        # light falling on the parapet from behind it
        glow(ctx, 540, self.PAR, 360, "#ffcf9a", 0.07)
        draw_confetti(ctx, self.conf, t, 300, 1650, freeze_all=0.0, alpha=0.9)
        crown_guest_fig(ctx, 540, 690, 340, nod=self.nod(t), rim=WARM_RIM, rim_a=0.35)
        for q in self.fg:
            partier(ctx, q, 0.4, FROST, 0.45)
        # her hand in mine
        g = ramp(t, self.t_grab, self.t_grab + 0.35)
        if g > 0:
            hx, hy = 848 + (1 - g) * 160, 1392 + (1 - g) * 300
            for (ox, oy, c, a) in ((0, -4, WARM_RIM, 0.45), (-3, 0, WARM_RIM, 0.3), (0, 0, "#000000", 1.0)):
                limb(ctx, [(1130 + ox, 1960 + oy), (1010 + ox, 1650 + oy), (hx + 30 + ox, hy + 40 + oy)], 74, c, a)
                hand(ctx, hx + ox, hy + oy, 92, -55, c, a)
            setc(ctx, FROST, 0.6 * ramp(t, self.t_cold, self.t_cold + 0.5))
            ctx.set_line_width(3)
            ctx.arc(hx - 4, hy - 6, 52, math.pi * 1.05, math.pi * 1.75)
            ctx.stroke()


class LastOne(Scene):
    """The whole roof, everyone frozen and frost-rimmed, confetti hanging in the air, only the
    fireworks still going. The crowned guest stands among them, side-on, and nods at each
    number. On "turns" its crown swings round to face us; on "breath" the fireworks stop too."""
    has_dynamic = True
    fog = 0.18
    grain = 0.95
    push = 0.2
    focus = (0.52, 0.47)
    vignette = 0.9
    HOR, RIV, PAR = 800, 120, 940

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        rng = np.random.default_rng(self.p.get("seed", 74) + 5)
        self.fw = fireworks_plan(rng, self.dur, (130, 950), (290, 500), rr=(160, 250))
        ls = self.line_start
        self.t_turn = self.word_time("turns", 4, default=ls(4) + 1.0)
        self.t_breath = self.word_time("breath", 4, default=ls(4) + 3.0)
        self.nods = [self.word_time("minus", 1, default=ls(1)), self.word_time("minus", 2, default=ls(2))]
        self.conf = make_confetti(rng, 220, 0, W, 420, 1560)
        P = []
        for x, top, h, pose in ((100, 846, 150, "cheer"), (300, 838, 156, "one_up"), (450, 850, 150, "cheer"),
                                (690, 840, 160, "phone"), (830, 848, 152, "cheer"), (980, 842, 158, "one_up")):
            P.append({"x": x, "top": top, "h": h, "pose": pose})
        for x, top, h, pose in ((250, 905, 215, "cup"), (420, 915, 222, "sway"), (760, 908, 214, "cheer"),
                                (930, 912, 220, "horn")):
            P.append({"x": x, "top": top, "h": h, "pose": pose})
        for x, top, h, pose in ((110, 1020, 300, "one_up"), (360, 1040, 300, "cheer"), (850, 1030, 305, "cheer")):
            P.append({"x": x, "top": top, "h": h, "pose": pose})
        for x, top, h, pose in ((180, 1290, 440, "still"), (930, 1270, 450, "cheer")):
            P.append({"x": x, "top": top, "h": h, "pose": pose})
        for q in P:
            q["f"] = rng.uniform(1.7, 2.3)
            q["ph"] = rng.uniform(0, TAU)
            q["hat"] = rng.random() < 0.25
            q["te"] = rng.uniform(0, 2)
            if q["pose"] == "horn":
                q["blow_override"] = 0.5
        self.people = sorted(P, key=lambda q: q["h"])
        self.guest_h = 232

    def nod(self, t):
        v = 0.0
        for tn in self.nods:
            d = t - tn
            if 0 <= d < 0.7:
                v = max(v, math.sin(math.pi * d / 0.7))
        return v

    def camera(self, t):
        return super().camera(min(t, self.t_breath + 0.1))

    def static(self, ctx):
        roof_base(ctx, self.rng, self.W, self.H, self.HOR, self.RIV, self.PAR)

    def dynamic(self, ctx, t):
        W = self.W
        tf = min(t, self.t_breath + 0.12)
        ctx.save()
        ctx.rectangle(0, 0, W, self.HOR - 60)
        ctx.clip()
        draw_fireworks(ctx, self.fw, tf, sky_glow=t < self.t_breath + 0.12)
        ctx.restore()
        ctx.save()
        ctx.rectangle(0, self.HOR, W, self.RIV)
        ctx.clip()
        reflect_fireworks(ctx, self.fw, tf, self.HOR, self.HOR + self.RIV, W)
        ctx.restore()
        string_lights(ctx, W, 600, 120, t=0.0, bulbs=14)
        number_balloons(ctx, 780, 770, 110, "2027", 0.0, self.PAR + 4, still=True)
        draw_confetti(ctx, self.conf, t, 420, 1560, freeze_all=0.0)
        guest_drawn = False
        turn = ramp(t, self.t_turn, self.t_turn + 1.1)
        for q in self.people:
            if not guest_drawn and q["h"] > 215:
                crown_guest_fig(ctx, 590, 892, self.guest_h, nod=self.nod(t), turn=turn, rim=WARM_RIM, rim_a=0.28)
                guest_drawn = True
            partier(ctx, q, q["te"], FROST, 0.5)


SCENES = {
    "rooftop_countdown": RooftopCountdown,
    "still_party": StillParty,
    "crown_guest": CrownGuest,
    "last_one": LastOne,
    "third_plate": ThirdPlate,
    "box_stairs": BoxStairs,
    "plate_texts": PlateTexts,
    "door_gap": DoorGap,
    "fob_log": FobLog,
    "elevator_cctv": ElevatorCCTV,
    "elevator_down": ElevatorDown,
    "b2_cages": B2Cages,
    "rink_night": RinkNight,
    "ice_crawl": IceCrawl,
    "ice_shadow": IceShadow,
    "gate_lookback": GateLookback,
    "album_table": AlbumTable,
    "birthday_prints": BirthdayPrints,
    "doorway_photo": DoorwayPhoto,
    "phone_flash": PhoneFlash,
    "highway_roofrider": HighwayRoofrider,
    "gas_canopy": GasCanopy,
    "carwash_tunnel": CarwashTunnel,
    "minivan_drift": MinivanDrift,
    "window_across": WindowAcross,
    "glass_hands": GlassHands,
    "binoculars": Binoculars,
    "garage_level4": GarageLevel4,
    "phone_suggest": PhoneSuggest,
    "rideshare_mirror": RideshareMirror,
    "porch_two_shadows": PorchTwoShadows,
    "tower_ridge": TowerRidge,
    "fire_binoculars": FireBinoculars,
    "tower_stairs_down": TowerStairsDown,
    "radio_dark": RadioDark,
    "end_card": EndCard,
}


# ================================================================ File 012: wet shoes on the dock
def cam_keys(t, keys, W=1080, H=1920):
    """Smoothly interpolated camera through keyframes [(time, zoom, fx, fy)], kept in frame."""
    if t <= keys[0][0]:
        z, fx, fy = keys[0][1:]
    elif t >= keys[-1][0]:
        z, fx, fy = keys[-1][1:]
    else:
        for (t0, z0, x0, y0), (t1, z1, x1, y1) in zip(keys, keys[1:]):
            if t0 <= t <= t1:
                k = smooth((t - t0) / max(t1 - t0, 1e-3))
                z, fx, fy = z0 + (z1 - z0) * k, x0 + (x1 - x0) * k, y0 + (y1 - y0) * k
                break
    m = 0.5 / max(z, 1.0)
    return z, min(max(fx, m), 1 - m), min(max(fy, m), 1 - m)


def mist_band(ctx, W, y, h, a, col="#c9d3dc"):
    ctx.set_source(vgrad(ctx, 0, y - h, 0, y + h, [(0, col, 0), (0.5, col, a), (1, col, 0)]))
    ctx.rectangle(0, y - h, W, 2 * h)
    ctx.fill()


SHOE_PAL = {"work": ("#3d2b19", "#634528", "#140d07", "#c9b48a"),
            "slipper": ("#5e5953", "#8b857c", "#221f1c", None),
            "hiker": ("#2c322d", "#4d564d", "#0f120f", "#b8352c"),
            "rubber": ("#18261e", "#2f4838", "#070b09", None),
            "mine": ("#6a4a26", "#94693a", "#21150a", "#e0d2aa")}


def shoe_top(ctx, x, y, L, kind="work", split=0.0, side=1, sy=1.0, a=1.0, wet=0.6, rot=0.0):
    """One shoe seen from above, toe toward +y (the viewer / the house)."""
    base, hi, dark, lace = SHOE_PAL[kind]
    w = L * (0.44 if kind != "slipper" else 0.48) * (1 + 0.28 * split)
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(1.0, sy)
    ctx.rotate(math.radians(side * 7 + rot))
    setc(ctx, "#000000", 0.5 * a)
    oval(ctx, L * 0.03, L * 0.05, w * 0.62, L * 0.56)
    ctx.fill()

    def outline(sc=1.0):
        ctx.move_to(0, -L / 2 * sc)
        ctx.curve_to(w * 0.42 * sc, -L / 2 * sc, w * 0.46 * sc, -L * 0.15 * sc, w * 0.5 * sc, L * 0.1 * sc)
        ctx.curve_to(w * 0.56 * sc, L * 0.38 * sc, w * 0.3 * sc, L / 2 * sc, 0, L / 2 * sc)
        ctx.curve_to(-w * 0.3 * sc, L / 2 * sc, -w * 0.56 * sc, L * 0.38 * sc, -w * 0.5 * sc, L * 0.1 * sc)
        ctx.curve_to(-w * 0.46 * sc, -L * 0.15 * sc, -w * 0.42 * sc, -L / 2 * sc, 0, -L / 2 * sc)
        ctx.close_path()
    # sole rim
    outline(1.06)
    setc(ctx, dark, a)
    ctx.fill()
    outline()
    ctx.set_source(rgrad(-w * 0.15, L * 0.12, 0, L * 0.62, [(0, hi, a), (1, base, a)]))
    ctx.fill()
    if kind == "slipper":
        rng = np.random.default_rng(int(abs(x) * 7 + abs(y)))
        setc(ctx, hi, a * 0.55)
        ctx.set_line_width(max(L * 0.012, 0.8))
        for _ in range(90):
            ang = rng.uniform(0, TAU)
            rr = rng.uniform(0.2, 0.95)
            px, py = math.cos(ang) * w * 0.48 * rr, math.sin(ang) * L * 0.48 * rr
            ctx.move_to(px, py)
            ctx.line_to(px + rng.uniform(-1, 1) * L * 0.03, py + rng.uniform(-1, 1) * L * 0.03)
            ctx.stroke()
        setc(ctx, dark, a)
        oval(ctx, 0, -L * 0.18, w * 0.34, L * 0.24)
        ctx.fill()
    else:
        setc(ctx, dark, a)
        oval(ctx, 0, -L * 0.25, w * 0.3, L * 0.17)
        ctx.fill()
        if lace:
            setc(ctx, hi, a * 0.9)
            oval(ctx, 0, -L * 0.03, w * 0.17, L * 0.17)
            ctx.fill()
            setc(ctx, lace, a * 0.9)
            ctx.set_line_width(max(L * 0.022, 1.0))
            for i in range(4):
                yy = -L * 0.14 + i * L * 0.075
                ctx.move_to(-w * 0.21, yy)
                ctx.line_to(w * 0.21, yy + L * 0.03)
                ctx.stroke()
            setc(ctx, dark, a * 0.8)
            ctx.set_line_width(max(L * 0.025, 1.0))
            ctx.arc(0, L * 0.27, w * 0.4, 0.12 * math.pi, 0.88 * math.pi)
            ctx.stroke()
        else:  # rubber boot: tall shaft seen from above, glossy
            setc(ctx, "#9fb7aa", a * 0.25)
            ctx.set_line_width(max(L * 0.035, 1.0))
            ctx.arc(0, -L * 0.25, w * 0.36, math.pi * 1.1, math.pi * 1.7)
            ctx.stroke()
    # wet sheen
    setc(ctx, "#d2e2ec", 0.16 * wet * a)
    oval(ctx, -w * 0.16, L * 0.18, w * 0.1, L * 0.2)
    ctx.fill()
    if split > 0:
        setc(ctx, "#030202", a)
        for sgn in (-1, 1):
            x0, y0 = sgn * w * 0.5, -L * 0.02
            ln = L * 0.42 * split
            ctx.move_to(x0, y0)
            n = 6
            for i in range(1, n + 1):
                f = i / n
                jag = (L * 0.035 if i % 2 else -L * 0.01) * split
                ctx.line_to(x0 - sgn * (jag + f * w * 0.06), y0 + f * ln)
            for i in range(n, -1, -1):
                f = i / n
                ctx.line_to(x0 + sgn * L * 0.025 * split * (1 - f * 0.6), y0 + f * ln * 0.96)
            ctx.close_path()
            ctx.fill()
        # stretched seams: pale strain marks
        setc(ctx, "#cdbfa8", 0.25 * a * split)
        ctx.set_line_width(max(L * 0.01, 0.7))
        for i in range(5):
            yy = L * (0.02 + i * 0.07)
            ctx.move_to(-w * 0.44, yy)
            ctx.line_to(-w * 0.3, yy + L * 0.02)
            ctx.move_to(w * 0.44, yy)
            ctx.line_to(w * 0.3, yy + L * 0.02)
            ctx.stroke()
    ctx.restore()


def shoe_pair(ctx, cx, y, L, kind, split=0.0, sy=1.0, a=1.0, gap=0.3):
    for side in (-1, 1):
        shoe_top(ctx, cx + side * L * gap, y, L, kind, split, side, sy, a)


def web_foot(ctx, x, y, s, ang_deg=0.0, col="#0a0d10", a=0.8, gloss=0.3, sy=1.0, mirror=1):
    """Wet bare footprint, wide and flat, webbed between long toes. Toes point up at ang 0."""
    if a <= 0.002:
        return
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(1.0, sy)
    ctx.rotate(math.radians(ang_deg))
    if mirror < 0:
        ctx.scale(-1, 1)
    setc(ctx, col, a)
    oval(ctx, 0, s * 0.33, s * 0.19, s * 0.2)
    ctx.fill()
    ctx.move_to(-s * 0.17, s * 0.33)
    ctx.curve_to(-s * 0.3, s * 0.05, -s * 0.37, -s * 0.18, -s * 0.33, -s * 0.31)
    ctx.line_to(s * 0.35, -s * 0.33)
    ctx.curve_to(s * 0.37, -s * 0.12, s * 0.27, s * 0.08, s * 0.18, s * 0.33)
    ctx.close_path()
    ctx.fill()
    tips = []
    for i, ta in enumerate([-30, -10, 9, 28]):
        r = math.radians(ta) - math.pi / 2
        bx, by = -s * 0.25 + i * s * 0.165, -s * 0.29
        ln = s * (0.44 if i in (1, 2) else 0.37)
        tips.append((bx, by, bx + math.cos(r) * ln, by + math.sin(r) * ln))
    setc(ctx, col, a * 0.62)
    ctx.move_to(tips[0][0] - s * 0.07, tips[0][1])
    for i, (bx, by, tx, ty) in enumerate(tips):
        ctx.line_to(tx, ty)
        if i < 3:
            nx, ny = tips[i + 1][2], tips[i + 1][3]
            mx, my = (tx + nx) / 2, (ty + ny) / 2
            ctx.curve_to(mx, my + s * 0.13, mx, my + s * 0.13, nx, ny)
    ctx.line_to(tips[3][0] + s * 0.07, tips[3][1])
    ctx.close_path()
    ctx.fill()
    setc(ctx, col, a)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for bx, by, tx, ty in tips:
        ctx.set_line_width(s * 0.08)
        ctx.move_to(bx, by)
        ctx.line_to(tx, ty)
        ctx.stroke()
        oval(ctx, tx, ty, s * 0.05, s * 0.05)
        ctx.fill()
    if gloss > 0:
        setc(ctx, "#bcd2de", gloss * a * 0.4)
        oval(ctx, -s * 0.08, -s * 0.06, s * 0.07, s * 0.15)
        ctx.fill()
        oval(ctx, s * 0.02, s * 0.32, s * 0.06, s * 0.05)
        ctx.fill()
    ctx.restore()


def dock_P(X, Z, yh=620.0, F=900.0, hc=1.6, cx=540.0):
    return cx + F * X / Z, yh + F * hc / Z


def lake_water(ctx, W, y0, y1, top, bot, rng, streak_col, n=140, a=0.25):
    ctx.set_source(vgrad(ctx, 0, y0, 0, y1, [(0, top, 1), (1, bot, 1)]))
    ctx.rectangle(0, y0, W, y1 - y0)
    ctx.fill()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for _ in range(n):
        f = rng.uniform(0, 1) ** 1.7
        y = y0 + 4 + f * (y1 - y0)
        ln = 10 + f * 110 * rng.uniform(0.4, 1.0)
        x = rng.uniform(-40, W)
        setc(ctx, streak_col, a * rng.uniform(0.3, 1.0) * (1 - 0.5 * f))
        ctx.set_line_width(1 + f * 3)
        ctx.move_to(x, y)
        ctx.line_to(x + ln, y)
        ctx.stroke()


class DockShoes(Scene):
    """Pre-dawn on my dock, looking along it at the lake. A pair of wet shoes sits at the
    far end, toes toward the house. The pair changes as each one is named."""
    has_dynamic = True
    fog = 0.35
    grain = 1.0
    vignette = 0.8
    YH = 560.0
    HC = 1.2
    ZEND = 3.3
    ZSHOE = 3.0

    def P(self, X, Z):
        return dock_P(X, Z, self.YH, 900.0, self.HC)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        n = len(self.tm["lines"])
        self.t_slip = self.word_time("slippers", default=1e9) if n > 2 else 1e9
        self.t_hike = self.word_time("hiking", default=1e9) if n > 2 else 1e9
        self.t_split = self.line_start(3) if n > 3 else 1e9
        self.ripples = [(self.rng.uniform(0, 1080), self.rng.uniform(590, 800), self.rng.uniform(0, 6))
                        for _ in range(10)]
        sx, sy = self.P(0, self.ZSHOE)
        self.shoe_xy = (sx, sy)

    def camera(self, t):
        sx, sy = self.shoe_xy
        ts = self.t_split
        keys = [(0.0, 1.0, 0.5, 0.5), (min(ts, self.dur) - 0.4, 1.22, sx / 1080, (sy - 40) / 1920),
                (min(ts + 2.2, self.dur), 1.6, sx / 1080, sy / 1920), (self.dur, 1.68, sx / 1080, sy / 1920)]
        return cam_keys(t, keys)

    def static(self, ctx):
        W, H, rng, yh = self.W, self.H, self.rng, self.YH
        ctx.set_source(vgrad(ctx, 0, 0, 0, yh, [(0, "#121a26", 1), (0.55, "#3a4656", 1),
                                                (0.86, "#7a7f86", 1), (1, "#a39484", 1)]))
        ctx.rectangle(0, 0, W, yh + 2)
        ctx.fill()
        glow(ctx, 760, yh - 10, 420, "#c9a98a", 0.18)
        # far shore
        treeline(ctx, yh - 78, 70, "#39424c", rng, W, step=14)
        setc(ctx, "#2c343d")
        for i in range(14):
            x = rng.uniform(0, W)
            conifer(ctx, x, yh - 4, rng.uniform(40, 95), "#2c343d")
        lake_water(ctx, W, yh, H, "#6c747b", "#1b2229", rng, "#b9c2c8", n=170, a=0.22)
        mist_band(ctx, W, yh + 6, 40, 0.5, "#a9b1b8")
        # dock deck
        xl, xr = -1.25, 1.25
        zs = [0.6]
        while zs[-1] < self.ZEND:
            zs.append(min(self.ZEND, zs[-1] + 0.2 * (zs[-1] ** 0.35)))
        for z0, z1 in zip(zs, zs[1:]):
            tone = mixc("#3d3c38", "#5b5d5b", max(0.0, (z0 - 1) / (self.ZEND - 1)))
            tone = mixc(tone, "#2a2926", rng.uniform(0, 0.35))
            a0, b0 = self.P(xl, z0), self.P(xr, z0)
            a1, b1 = self.P(xl, z1), self.P(xr, z1)
            setc(ctx, tone)
            poly(ctx, [a0, b0, b1, a1])
            ctx.fill()
            setc(ctx, "#141311", 0.9)
            ctx.set_line_width(max(1.0, 7.0 / z1))
            ctx.move_to(*a1)
            ctx.line_to(*b1)
            ctx.stroke()
            # wood grain
            setc(ctx, "#77756e", 0.08)
            ctx.set_line_width(max(0.6, 2.0 / z0))
            for _ in range(3):
                xx = rng.uniform(xl, xr)
                p0 = self.P(xx, z0 + 0.03)
                p1 = self.P(xx + rng.uniform(0.1, 0.5), z0 + 0.03)
                ctx.move_to(*p0)
                ctx.line_to(*p1)
                ctx.stroke()
        # end face (edge thickness) and stringers
        e0, e1 = self.P(xl, self.ZEND), self.P(xr, self.ZEND)
        setc(ctx, "#8f979d", 0.25)
        ctx.set_line_width(2)
        ctx.move_to(*e0)
        ctx.line_to(*e1)
        ctx.stroke()
        # wet darkening near the end
        sx, sy = self.shoe_xy
        ctx.save()
        ctx.translate(sx, sy)
        ctx.scale(1.0, 0.28)
        glow(ctx, 0, 0, 260, "#0b0c0d", 0.55)
        ctx.restore()
        # pilings
        for X in (xl - 0.05, xr + 0.05):
            for Z in (1.9, self.ZEND):
                bx, by = self.P(X, Z)
                top = by - 900 * 0.75 / Z
                ww = 900 * 0.16 / Z
                ctx.set_source(vgrad(ctx, bx - ww, 0, bx + ww, 0, [(0, "#1a1918", 1), (0.6, "#3b3936", 1), (1, "#121110", 1)]))
                ctx.rectangle(bx - ww / 2, top, ww, by - top + 900 * 0.3 / Z)
                ctx.fill()
                setc(ctx, "#4a4844")
                oval(ctx, bx, top, ww / 2, ww * 0.15)
                ctx.fill()
        # swim ladder rails over the end, right of centre
        for X in (0.55, 0.95):
            bx, by = self.P(X, self.ZEND - 0.05)
            s = 900 / self.ZEND
            limb(ctx, [(bx, by), (bx, by - s * 0.55), (bx + s * 0.04, by - s * 0.78), (bx + s * 0.06, by - s * 0.32)],
                 s * 0.045, "#7d878e")
            limb(ctx, [(bx - s * 0.01, by - s * 0.02), (bx - s * 0.01, by - s * 0.55), (bx + s * 0.03, by - s * 0.76), (bx + s * 0.05, by - s * 0.3)],
                 s * 0.015, "#c2ccd2", 0.6)
        # wet prints from the ladder to the shoes
        s = 900 / self.ZSHOE
        for i, (X, Z) in enumerate([(0.72, 3.25), (0.52, 3.17), (0.34, 3.09)]):
            px, py = self.P(X, Z)
            ctx.save()
            ctx.translate(px, py)
            ctx.scale(1.0, 0.3)
            setc(ctx, "#101112", 0.55)
            ctx.arc(0, 0, s * 0.11, 0, TAU)
            ctx.fill()
            setc(ctx, "#a8b4bc", 0.18)
            ctx.arc(-s * 0.03, -s * 0.03, s * 0.04, 0, TAU)
            ctx.fill()
            ctx.restore()
        mist_band(ctx, W, 1700, 260, 0.08, "#9aa4ad")

    def dynamic(self, ctx, t):
        sx, sy = self.shoe_xy
        L = 900 / self.ZSHOE * 0.36
        kind = "work"
        if t >= self.t_slip - 0.05:
            kind = "slipper"
        if t >= self.t_hike - 0.05:
            kind = "hiker"
        split = ramp(t, self.t_split + 0.3, self.t_split + 2.6) if kind == "hiker" else 0.0
        # quick dissolve on a change
        tc = max([tt for tt in (0.0, self.t_slip - 0.05, self.t_hike - 0.05) if tt <= t] or [0.0])
        a = ramp(t, tc, tc + 0.35) if tc > 0 else 1.0
        shoe_pair(ctx, sx, sy, L, kind, split, sy=0.52, a=a, gap=0.33)
        # ripples on the water, a drip under the dock end
        for x, y, ph in self.ripples:
            k = ((t * 0.35 + ph) % 3.0) / 3.0
            ctx.save()
            ctx.translate(x, y)
            ctx.scale(1.0, 0.16)
            setc(ctx, "#cfd6db", 0.18 * (1 - k))
            ctx.set_line_width(2.5)
            ctx.arc(0, 0, 20 + k * 120, 0, TAU)
            ctx.stroke()
            ctx.restore()
        drift = (t * 22) % 1080
        mist_band(ctx, 1080, 600 + 8 * math.sin(t * 0.4), 30, 0.12, "#b6bec4")
        glow(ctx, drift, 620, 260, "#aeb6bd", 0.06)


class DockPrints(Scene):
    """Close, looking straight down at the wet planks: webbed footprints come up over the
    end of the dock between the ladder rails and stop at a pair of split hiking boots."""
    has_dynamic = True
    fog = 0.3
    vignette = 0.85
    EDGE = 360
    PRINTS = [(470, 470, 8, -1), (600, 615, -6, 1), (478, 770, 5, -1), (602, 925, -4, 1),
              (482, 1075, 3, -1), (598, 1218, -2, 1)]
    SHOES = (540, 1385)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        n = len(self.tm["lines"])
        self.t1 = self.line_start(1) if n > 1 else 1e9
        self.t2 = self.line_start(2) if n > 2 else 1e9
        self.t3 = self.line_start(3) if n > 3 else 1e9
        self.drips = [(self.rng.uniform(380, 700), self.rng.uniform(380, 470), self.rng.uniform(0, 2)) for _ in range(5)]

    def camera(self, t):
        px, py = self.PRINTS[2][0], self.PRINTS[2][1]
        keys = [(0.0, 1.04, 0.5, 0.45), (self.t1 - 0.2, 1.1, 0.5, 0.42),
                (self.t1 + 1.6, 1.75, px / 1080, py / 1920), (self.t2, 1.75, px / 1080, (py + 20) / 1920),
                (self.t2 + 1.6, 1.12, 0.5, 0.5), (self.t3 + 0.4, 1.12, 0.5, 0.52),
                (self.dur, 1.4, self.SHOES[0] / 1080, (self.SHOES[1] - 40) / 1920)]
        return cam_keys(t, keys)

    def static(self, ctx):
        W, H, rng, E = self.W, self.H, self.rng, self.EDGE
        # water beyond the end of the dock
        lake_water(ctx, W, 0, E, "#10171d", "#1d262e", rng, "#8f9ba5", n=60, a=0.2)
        # planks running across, top-down
        y = E
        while y < H + 10:
            hgt = rng.uniform(128, 150)
            tone = mixc("#3e3a34", "#24211d", rng.uniform(0, 0.6))
            ctx.set_source(vgrad(ctx, 0, y, 0, y + hgt, [(0, mixc(tone, "#5a554d", 0.25), 1), (1, tone, 1)]))
            ctx.rectangle(0, y, W, hgt)
            ctx.fill()
            setc(ctx, "#7a7368", 0.08)
            ctx.set_line_width(1.6)
            for _ in range(9):
                gy = y + rng.uniform(8, hgt - 8)
                gx = rng.uniform(-200, W)
                ctx.move_to(gx, gy)
                ctx.curve_to(gx + 150, gy + rng.uniform(-4, 4), gx + 300, gy + rng.uniform(-5, 5), gx + rng.uniform(380, 700), gy)
                ctx.stroke()
            for nx in (60, 1020):
                setc(ctx, "#15120f", 0.9)
                oval(ctx, nx, y + hgt / 2 - 26, 6, 6)
                ctx.fill()
                oval(ctx, nx, y + hgt / 2 + 26, 6, 6)
                ctx.fill()
            setc(ctx, "#0a0908")
            ctx.rectangle(0, y + hgt - 5, W, 7)
            ctx.fill()
            y += hgt
        setc(ctx, "#070809")
        ctx.rectangle(0, E - 8, W, 14)
        ctx.fill()
        # darker wet trail where the water ran off it
        ctx.save()
        ctx.translate(540, 820)
        ctx.scale(0.42, 1.0)
        glow(ctx, 0, 0, 640, "#090a0b", 0.55)
        ctx.restore()
        # puddle at the top of the ladder
        ctx.save()
        ctx.translate(540, E + 60)
        ctx.scale(1.0, 0.35)
        setc(ctx, "#0b1014", 0.85)
        ctx.arc(0, 0, 190, 0, TAU)
        ctx.fill()
        setc(ctx, "#9fb2bf", 0.12)
        ctx.arc(-40, -40, 70, 0, TAU)
        ctx.fill()
        ctx.restore()
        # ladder rails curling over the edge, seen from above
        for x0 in (372, 708):
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            for wdt, col, a in ((44, "#2b3034", 1.0), (30, "#7f8a92", 1.0), (8, "#d3dce1", 0.7)):
                setc(ctx, col, a)
                ctx.set_line_width(wdt)
                ctx.move_to(x0, E - 160)
                ctx.curve_to(x0, E - 40, x0 + (14 if x0 < 540 else -14), E + 40, x0, E + 112)
                ctx.stroke()
            setc(ctx, "#1d2226")
            rrect(ctx, x0 - 38, E + 98, 76, 40, 8)
            ctx.fill()
            setc(ctx, "#5e676d")
            for bx in (-20, 20):
                oval(ctx, x0 + bx, E + 118, 6, 6)
                ctx.fill()
        # the boots the prints stop at
        shoe_pair(ctx, self.SHOES[0], self.SHOES[1], 230, "hiker", split=1.0, sy=1.0, gap=0.34)

    def dynamic(self, ctx, t):
        reveal_end = max(min(self.t1 - 0.3, 3.8), 1.2)
        for i, (x, y, ang, m) in enumerate(self.PRINTS):
            k = ramp(t, 0.2 + i * reveal_end / len(self.PRINTS), 0.6 + i * reveal_end / len(self.PRINTS))
            if k <= 0:
                continue
            web_foot(ctx, x, y, 150, ang, "#07090b", 0.82 * k, 0.45, mirror=m)
        for x, y, ph in self.drips:
            k = ((t * 0.6 + ph) % 2.0) / 2.0
            ctx.save()
            ctx.translate(x, y)
            ctx.scale(1.0, 0.4)
            setc(ctx, "#a9bcc8", 0.25 * (1 - k))
            ctx.set_line_width(2)
            ctx.arc(0, 0, 6 + k * 46, 0, TAU)
            ctx.stroke()
            ctx.restore()


def pale_thing(ctx, x, y, s, pose="sit", k=1.0, pull=0.0, turn=0.0, a=1.0, lit="#d9ddd6", shade="#7f877f"):
    """Pale hunched thing in profile, facing right. (x, y) is where it sits on the dock;
    s is pixels per metre. pose 'climb' rises out of the water with k 0..1."""
    ctx.save()
    ctx.translate(x, y)
    col = mixc(shade, lit, 0.55)
    if pose == "climb":
        rise = (1 - k) * 1.25 * s
        ctx.translate(0, rise)
        # body: hunched, arms reaching forward onto the dock
        limb(ctx, [(0, 0), (-0.05 * s, -0.4 * s), (0.05 * s, -0.95 * s), (0.25 * s, -1.05 * s)], 0.26 * s, col, a)
        setc(ctx, col, a)
        oval(ctx, 0.36 * s, -1.02 * s, 0.13 * s, 0.11 * s)
        ctx.fill()
        for dx in (0.0, 0.12):
            limb(ctx, [(0.15 * s + dx * s, -0.9 * s), (0.5 * s + dx * s, -0.7 * s), (0.62 * s + dx * s, -0.25 * s - rise * 0.8)],
                 0.07 * s, col, a)
        ctx.restore()
        return
    # seated: hips at origin, knees up, hunched far over its feet
    limb(ctx, [(0, -0.05 * s), (0.25 * s, -0.42 * s), (0.5 * s, -0.4 * s)], 0.13 * s, shade, a)   # far leg
    limb(ctx, [(0.5 * s, -0.4 * s), (0.62 * s, -0.02 * s)], 0.1 * s, shade, a)
    limb(ctx, [(0, -0.1 * s), (-0.06 * s, -0.5 * s), (0.08 * s, -0.86 * s), (0.36 * s, -0.84 * s)], 0.27 * s, col, a)  # spine
    # near leg
    limb(ctx, [(0.04 * s, -0.04 * s), (0.32 * s, -0.48 * s), (0.56 * s, -0.46 * s)], 0.14 * s, col, a)
    limb(ctx, [(0.56 * s, -0.46 * s), (0.7 * s, -0.02 * s)], 0.11 * s, col, a)
    # long feet, webbed, flat on the boards
    setc(ctx, col, a)
    for fx in (0.62, 0.72):
        ctx.move_to(fx * s - 0.05 * s, -0.02 * s)
        ctx.line_to(fx * s + 0.3 * s, 0.0)
        ctx.line_to(fx * s + 0.28 * s, 0.04 * s)
        ctx.line_to(fx * s - 0.06 * s, 0.03 * s)
        ctx.close_path()
        ctx.fill()
    # arms working at the feet
    ph = math.sin(pull * TAU) * 0.06 * s
    for i, dx in enumerate((0.0, 0.08)):
        limb(ctx, [(0.28 * s, -0.78 * s), (0.5 * s + dx * s, -0.58 * s + ph * (1 if i else -1)),
                   (0.66 * s + dx * s, -0.12 * s + ph * (1 if i else -1))], 0.065 * s, col, a)
    # head, low and forward; turns toward the window with turn 0..1
    hx, hy = 0.46 * s - 0.08 * s * turn, -0.86 * s - 0.06 * s * turn
    setc(ctx, col, a)
    oval(ctx, hx, hy, 0.12 * s * (1 - 0.15 * turn), 0.11 * s)
    ctx.fill()
    setc(ctx, lit, a * 0.6)
    oval(ctx, hx + 0.03 * s, hy - 0.03 * s, 0.06 * s, 0.05 * s)
    ctx.fill()
    if turn > 0.02:
        for ex in (-0.045, 0.035):
            glow(ctx, hx + ex * s, hy + 0.0 * s, 0.07 * s, "#f3f0d0", 0.65 * turn * a)
            setc(ctx, "#fbf8e6", turn * a)
            oval(ctx, hx + ex * s, hy, 0.016 * s, 0.013 * s)
            ctx.fill()
    ctx.restore()


class WindowDock(Scene):
    """Night, from my dark upstairs window: the lawn, the dock, the lake under the moon.
    Something pale climbs the ladder, sits at the end trying on boots, then looks at me."""
    has_dynamic = True
    fog = 0.5
    push = 0.0
    YH = 650.0
    HC = 4.0
    ZEND = 9.5
    XC = 0.9
    WIN = (150, 380, 780, 1100)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        n = len(self.tm["lines"])
        self.t1 = self.line_start(1) if n > 1 else 1e9
        self.t2 = self.line_start(2) if n > 2 else 1e9
        self.t3 = self.line_start(3) if n > 3 else 1e9
        self.t4 = self.line_start(4) if n > 4 else 1e9
        self.t_win = self.word_time("window", line=4 if n > 4 else None, default=self.t4 + 2.0)
        self.end = self.P(self.XC, self.ZEND)
        self.s_end = 900.0 / self.ZEND

    def P(self, X, Z):
        return dock_P(X, Z, self.YH, 900.0, self.HC)

    def camera(self, t):
        ex, ey = self.end
        keys = [(0.0, 1.0, 0.5, 0.5), (self.t1, 1.12, 0.52, 0.52), (self.t1 + 2.5, 1.45, ex / 1080, (ey - 50) / 1920),
                (self.t4, 1.55, ex / 1080, (ey - 50) / 1920), (self.t_win + 0.2, 1.95, (ex + 10) / 1080, (ey - 60) / 1920),
                (self.dur, 2.0, (ex + 10) / 1080, (ey - 60) / 1920)]
        return cam_keys(t, keys)

    def static(self, ctx):
        W, H, rng, yh = self.W, self.H, self.rng, self.YH
        ctx.set_source(vgrad(ctx, 0, 300, 0, yh, [(0, "#060a12", 1), (0.7, "#101a28", 1), (1, "#1c2838", 1)]))
        ctx.rectangle(0, 0, W, yh + 2)
        ctx.fill()
        for _ in range(70):
            setc(ctx, "#cfd8e6", rng.uniform(0.15, 0.6))
            ctx.arc(rng.uniform(0, W), rng.uniform(380, yh - 70), rng.uniform(0.8, 1.8), 0, TAU)
            ctx.fill()
        moon(ctx, 800, 470, 34)
        treeline(ctx, yh - 70, 64, "#070b10", rng, W, step=13)
        for _ in range(16):
            conifer(ctx, rng.uniform(0, W), yh - 2, rng.uniform(40, 110), "#070b10")
        lake_water(ctx, W, yh, 1500, "#18222f", "#0b1119", rng, "#7f90a6", n=120, a=0.18)
        # moon glitter
        for i in range(70):
            f = rng.uniform(0, 1)
            yy = yh + 6 + f ** 1.4 * 520
            ww = rng.uniform(8, 40) * (1 + f)
            setc(ctx, "#dfe8f2", rng.uniform(0.15, 0.55) * (1 - f * 0.6))
            ctx.rectangle(800 + rng.normal(0, 18 + f * 50) - ww / 2, yy, ww, 2 + f * 2)
            ctx.fill()
        # lawn sloping down to the shore
        shore = self.P(0, 5.6)[1]
        setc(ctx, "#05080a")
        ctx.move_to(0, shore - 40)
        ctx.curve_to(300, shore - 10, 700, shore + 10, W, shore - 30)
        ctx.line_to(W, H)
        ctx.line_to(0, H)
        ctx.close_path()
        ctx.fill()
        # dock in perspective
        xl, xr = self.XC - 1.1, self.XC + 1.1
        a0, b0 = self.P(xl, 5.0), self.P(xr, 5.0)
        a1, b1 = self.P(xl, self.ZEND), self.P(xr, self.ZEND)
        setc(ctx, "#2a2f35")
        poly(ctx, [a0, b0, b1, a1])
        ctx.fill()
        z = 5.0
        while z < self.ZEND:
            p, q = self.P(xl, z), self.P(xr, z)
            setc(ctx, "#12161a", 0.8)
            ctx.set_line_width(max(0.8, 5.0 / z))
            ctx.move_to(*p)
            ctx.line_to(*q)
            ctx.stroke()
            z += 0.35
        setc(ctx, "#8fa0b2", 0.18)
        ctx.set_line_width(2)
        ctx.move_to(*b0)
        ctx.line_to(*b1)
        ctx.stroke()
        setc(ctx, "#05070a")
        ctx.rectangle(a1[0], a1[1], b1[0] - a1[0], 900 * 0.25 / self.ZEND)
        ctx.fill()
        for X in (xl - 0.05, xr + 0.05):
            for Z in (6.5, 9.0, self.ZEND):
                bx, by = self.P(X, Z)
                hh = 900 * 0.6 / Z
                setc(ctx, "#0b0e12")
                ctx.rectangle(bx - 900 * 0.07 / Z, by - hh, 900 * 0.14 / Z, hh + 900 * 0.4 / Z)
                ctx.fill()
        # ladder rails at the far end
        s = self.s_end
        for X in (self.XC + 0.35, self.XC + 0.7):
            bx, by = self.P(X, self.ZEND - 0.05)
            limb(ctx, [(bx, by), (bx, by - s * 0.5), (bx + s * 0.02, by - s * 0.66), (bx + s * 0.03, by - s * 0.2)],
                 max(2.0, s * 0.045), "#7a8796", 0.8)
        # the dark room around the window
        x, y, w, h = self.WIN
        ctx.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
        ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#05060a", 1), (0.5, "#090b10", 1), (1, "#030405", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.rectangle(x, y, w, h)
        ctx.fill()
        ctx.set_fill_rule(cairo.FILL_RULE_WINDING)
        setc(ctx, "#0b0d11")
        ctx.rectangle(x, y, w, 28)
        ctx.rectangle(x, y + h - 28, w, 28)
        ctx.rectangle(x, y, 28, h)
        ctx.rectangle(x + w - 28, y, 28, h)
        ctx.rectangle(x, 540, w, 20)
        ctx.rectangle(300, y, 20, h)
        ctx.fill()
        setc(ctx, "#6d7c90", 0.12)
        ctx.set_line_width(3)
        ctx.rectangle(x + 28, y + 28, w - 56, h - 56)
        ctx.stroke()
        ctx.set_source(vgrad(ctx, 0, y + h, 0, y + h + 60, [(0, "#232b38", 1), (1, "#06070a", 1)]))
        ctx.rectangle(x - 30, y + h, w + 60, 60)
        ctx.fill()
        for side in (-1, 1):
            x0 = x if side < 0 else x + w
            setc(ctx, "#020203")
            ctx.move_to(x0 - side * 50, y - 40)
            ctx.curve_to(x0 + side * 60, y + 300, x0 + side * 30, y + 700, x0 + side * 80, y + h + 40)
            ctx.line_to(x0 - side * 160, y + h + 40)
            ctx.line_to(x0 - side * 160, y - 40)
            ctx.close_path()
            ctx.fill()

    def dynamic(self, ctx, t):
        x, y, w, h = self.WIN
        ctx.save()
        ctx.rectangle(x + 28, y + 28, w - 56, h - 56)
        ctx.clip()
        s = self.s_end
        ex, ey = self.end
        seat_x, seat_y = ex - 0.2 * s, ey - 0.02 * s
        # water line just beyond the end, where it climbs out
        wl = self.P(self.XC + 0.5, self.ZEND + 0.25)
        if self.t1 <= t < self.t2:
            k = ramp(t, self.t1 + 0.6, self.t1 + 3.2)
            ctx.save()
            ctx.rectangle(0, 0, 1080, wl[1])
            ctx.clip()
            pale_thing(ctx, wl[0] - 0.3 * s, wl[1], s, "climb", k=k, a=0.95)
            ctx.restore()
            rk = (t * 0.8) % 1.0
            ctx.save()
            ctx.translate(wl[0], wl[1])
            ctx.scale(1.0, 0.2)
            setc(ctx, "#cfd9e6", 0.35 * (1 - rk))
            ctx.set_line_width(2)
            ctx.arc(0, 0, 0.3 * s + rk * 1.2 * s, 0, TAU)
            ctx.stroke()
            ctx.restore()
        elif t >= self.t2:
            pull = (t - self.t2) * 0.9 if t < self.t3 + 0.8 else 0.0
            turn = ramp(t, self.t4 + 0.6, self.t_win)
            pale_thing(ctx, seat_x, seat_y, s, "sit", pull=pull, turn=turn, a=0.95)
            Lb = 0.42 * s
            if t < self.t3 + 0.8:
                for dx in (0.72, 0.84):
                    shoe_top(ctx, seat_x + dx * s, seat_y - 0.05 * s, Lb, "rubber", 0.0, 1, sy=0.45, a=0.95, rot=-80)
            else:
                k = ramp(t, self.t3 + 0.8, self.t3 + 1.6)
                for i, dx in enumerate((-0.55, -0.35)):
                    shoe_top(ctx, seat_x + dx * s, seat_y + 0.06 * s, Lb, "rubber", 0.6, 1 if i else -1, sy=0.45, a=0.95 * k)
        ctx.restore()


class WetStairs(Scene):
    """Grey morning at the bottom of my stairs: the empty spot on the boot mat, a trail of
    lake water across the floor and up every step. Something walks the landing above."""
    has_dynamic = True
    fog = 0.3
    vignette = 0.85
    flicker = 0.0
    N = 10

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        n = len(self.tm["lines"])
        self.t1 = self.line_start(1) if n > 1 else 1e9
        self.t2 = self.line_start(2) if n > 2 else 1e9
        self.t3 = self.line_start(3) if n > 3 else 1e9
        self.t4 = self.line_start(4) if n > 4 else 1e9
        self.t_walk = self.word_time("walking", line=3 if n > 3 else None, default=self.t3 + 2.0)
        self.t_fit = self.word_time("fit", line=4 if n > 4 else None, default=self.t4 + 0.4)
        # stairs geometry: list of (y_bottom, height, half_width, tread)
        self.steps = []
        yb, hgt, hw = 1290.0, 80.0, 300.0
        for i in range(self.N):
            tread = max(0.0, hgt * (0.42 - i * 0.05))
            self.steps.append((yb, hgt, hw, tread))
            yb -= hgt + tread
            hgt *= 0.95
            hw *= 0.965
        self.top_y = yb

    def camera(self, t):
        keys = [(0.0, 1.04, 0.5, 0.52), (self.t1 - 0.3, 1.08, 0.48, 0.55), (self.t1 + 1.2, 1.75, 270 / 1080, 1345 / 1920),
                (self.t2, 1.75, 300 / 1080, 1335 / 1920), (self.t2 + 2.0, 1.12, 0.5, 0.47),
                (self.t3 + 0.5, 1.2, 0.5, (self.top_y + 260) / 1920), (self.t_fit, 1.5, 0.5, (self.top_y + 120) / 1920),
                (self.dur, 1.62, 0.5, (self.top_y + 110) / 1920)]
        return cam_keys(t, keys)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        fill_bg(ctx, W, H, "#0d0f12")
        # walls of the stairwell
        top = self.top_y
        ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#14171b", 1), (0.5, "#262a2f", 1), (1, "#16181b", 1)]))
        poly(ctx, [(0, 0), (W, 0), (W, H), (0, H)])
        ctx.fill()
        # morning light from the front door at left
        glow(ctx, -60, 1150, 700, "#8d99a5", 0.22)
        # floor
        ctx.set_source(vgrad(ctx, 0, 1290, 0, H, [(0, "#2a241e", 1), (1, "#17130f", 1)]))
        ctx.rectangle(0, 1290, W, H - 1290)
        ctx.fill()
        setc(ctx, "#0c0a08", 0.8)
        ctx.set_line_width(2)
        for i in range(-8, 12):
            ctx.move_to(540 + i * 40, 1290)
            ctx.line_to(540 + i * 200, H)
            ctx.stroke()
        # landing at the top, faint window light
        st = self.steps[-1]
        lx0, lx1 = 540 - st[2] - 30, 540 + st[2] + 30
        setc(ctx, "#08090b")
        ctx.rectangle(lx0, 300, lx1 - lx0, top - 300 + 4)
        ctx.fill()
        glow(ctx, 640, top - 130, 300, "#8794a0", 0.5)
        setc(ctx, "#03040a")
        ctx.rectangle(470, 330, 140, top - 330)
        ctx.fill()
        # side walls converging up the stair
        for side in (-1, 1):
            pts = [(540 + side * (self.steps[0][2] + 40), 1295)]
            for yb, hgt, hw, tread in self.steps:
                pts.append((540 + side * (hw + 40), yb - hgt - tread))
            pts += [(540 + side * 620, pts[-1][1]), (540 + side * 620, 1295)]
            setc(ctx, "#1d2025")
            poly(ctx, pts)
            ctx.fill()
            # banister / handrail on the right
        setc(ctx, "#0e0f11")
        ctx.set_line_width(14)
        ctx.move_to(540 + self.steps[0][2] + 10, 1180)
        ctx.line_to(540 + self.steps[-1][2] + 10, self.top_y - 70)
        ctx.stroke()
        for yb, hgt, hw, tread in self.steps[::2]:
            ctx.set_line_width(6)
            ctx.move_to(540 + hw + 10, yb - hgt)
            ctx.line_to(540 + hw + 10, yb - hgt - 105)
            ctx.stroke()
        # the steps
        for i, (yb, hgt, hw, tread) in enumerate(self.steps):
            lightk = 0.55 - i * 0.035
            ctx.set_source(vgrad(ctx, 0, yb - hgt, 0, yb, [(0, mixc("#2c2620", "#4d4338", lightk), 1), (1, "#1f1a15", 1)]))
            ctx.rectangle(540 - hw, yb - hgt, 2 * hw, hgt)
            ctx.fill()
            if tread > 0:
                setc(ctx, mixc("#3a322a", "#5d5244", lightk))
                ctx.rectangle(540 - hw * 1.01, yb - hgt - tread, 2 * hw * 1.01, tread)
                ctx.fill()
            setc(ctx, "#6b5f50", 0.35)
            ctx.rectangle(540 - hw * 1.02, yb - hgt - 3, 2 * hw * 1.02, 4)
            ctx.fill()
        # the boot mat by the door, two clean shapes where my boots stood
        setc(ctx, "#2f261b")
        ctx.save()
        ctx.translate(250, 1345)
        ctx.scale(1.0, 0.42)
        rrect(ctx, -170, -120, 340, 240, 18)
        ctx.restore()
        ctx.fill()
        for i in range(500):
            setc(ctx, "#5a4a35", rng.uniform(0.1, 0.4))
            px, py = rng.uniform(85, 415), rng.uniform(1297, 1393)
            ctx.rectangle(px, py, 3, 1.5)
            ctx.fill()
        for dx in (-48, 48):
            setc(ctx, "#5a4a34", 0.95)
            bx, by = 250 + dx, 1345
            ctx.move_to(bx - 22, by + 36)
            ctx.curve_to(bx - 34, by + 8, bx - 30, by - 30, bx - 4, by - 38)
            ctx.curve_to(bx + 24, by - 40, bx + 34, by - 12, bx + 26, by + 10)
            ctx.curve_to(bx + 20, by + 30, bx + 14, by + 40, bx - 22, by + 36)
            ctx.close_path()
            ctx.fill()
            setc(ctx, "#1d160e", 0.6)
            ctx.set_line_width(2)
            ctx.move_to(bx - 22, by + 36)
            ctx.curve_to(bx - 34, by + 8, bx - 30, by - 30, bx - 4, by - 38)
            ctx.stroke()
        # lake water: trail across the floor and up the steps
        for i, (x, y, ang, m) in enumerate([(150, 1520, 60, -1), (260, 1470, 50, 1), (360, 1410, 35, -1), (450, 1360, 20, 1)]):
            web_foot(ctx, x, y, 120, ang, "#0a0c0e", 0.75, 0.5, sy=0.45, mirror=m)
        for i, (yb, hgt, hw, tread) in enumerate(self.steps):
            if tread > 3:
                fx = 540 + (-1 if i % 2 else 1) * hw * 0.2
                ctx.save()
                ctx.translate(fx, yb - hgt - tread * 0.5)
                ctx.scale(1.0, max(tread, 4) / (hw * 0.34))
                setc(ctx, "#0b0d0f", 0.75)
                ctx.arc(0, 0, hw * 0.17, 0, TAU)
                ctx.fill()
                setc(ctx, "#a9bcc8", 0.22)
                ctx.arc(-hw * 0.05, -hw * 0.06, hw * 0.06, 0, TAU)
                ctx.fill()
                ctx.restore()
                setc(ctx, "#0b0d0f", 0.6)
                ctx.set_line_width(3)
                ctx.move_to(fx, yb - hgt)
                ctx.line_to(fx + rng.uniform(-3, 3), yb - hgt * 0.35)
                ctx.stroke()
            # drips running down each riser
            for _ in range(2):
                dx = 540 + rng.uniform(-0.4, 0.4) * hw
                setc(ctx, "#a7b6c0", 0.18)
                ctx.set_line_width(2.2)
                ctx.move_to(dx, yb - hgt + 2)
                ctx.line_to(dx + rng.uniform(-2, 2), yb - hgt + hgt * rng.uniform(0.3, 0.8))
                ctx.stroke()
        # puddle at the bottom step
        ctx.save()
        ctx.translate(540, 1330)
        ctx.scale(1.0, 0.18)
        setc(ctx, "#0a0d10", 0.8)
        ctx.arc(0, 0, 220, 0, TAU)
        ctx.fill()
        setc(ctx, "#93a6b3", 0.12)
        ctx.arc(-50, -30, 90, 0, TAU)
        ctx.fill()
        ctx.restore()

    def dynamic(self, ctx, t):
        top = self.top_y
        st = self.steps[-1]
        # something crossing the landing: blocks the window light, back and forth
        if t >= self.t_walk - 0.2:
            ph = (t - self.t_walk + 0.2) * 0.55
            xpos = 540 + 210 * math.sin(ph * math.pi)
            ctx.save()
            ctx.rectangle(540 - st[2] - 30, 300, 2 * st[2] + 60, top - 300 + 2)
            ctx.clip()
            ctx.save()
            ctx.translate(xpos, top - 150)
            ctx.scale(0.55, 1.0)
            glow(ctx, 0, 0, 230, "#000000", 0.85)
            ctx.restore()
            ctx.restore()
        # my boots step onto the top stair, pale thin ankles rising out of them
        if t >= self.t_fit - 0.15:
            k = ramp(t, self.t_fit - 0.15, self.t_fit + 0.35)
            yb, hgt, hw, tread = st
            by = yb - hgt - tread * 0.4 - 4
            for dx, lift in ((-46, 0.0), (46, 1.0)):
                lk = lift * (1 - k) * 18
                bx = 540 + dx
                ctx.set_source(vgrad(ctx, 0, by - 150, 0, by, [(0, "#a7aca6", 0.0), (0.45, "#a7aca6", 0.9 * k), (1, "#c7ccc5", k)]))
                ctx.rectangle(bx - 9, by - 150 - lk, 18, 110)
                ctx.fill()
                # boot: front view, laces, toe toward me
                setc(ctx, "#1c130a", k)
                rrect(ctx, bx - 30, by - 60 - lk, 60, 62, 16)
                ctx.fill()
                ctx.set_source(vgrad(ctx, bx - 30, 0, bx + 30, 0, [(0, "#5a3f20", k), (0.5, "#93693a", k), (1, "#4c351b", k)]))
                rrect(ctx, bx - 26, by - 58 - lk, 52, 56, 14)
                ctx.fill()
                setc(ctx, "#e0d2aa", 0.8 * k)
                ctx.set_line_width(2.5)
                for j in range(3):
                    yy = by - 50 + j * 11 - lk
                    ctx.move_to(bx - 11, yy)
                    ctx.line_to(bx + 11, yy + 4)
                    ctx.stroke()
                setc(ctx, "#2a1b0d", k)
                oval(ctx, bx, by - 6 - lk, 30, 9)
                ctx.fill()


SCENES.update({
    "dock_shoes": DockShoes,
    "dock_prints": DockPrints,
    "window_dock": WindowDock,
    "wet_stairs": WetStairs,
})


# ================================================================ File 012: the snow shoveler
def snowy_conifer(ctx, x, base, h, col, snow, a=1.0, snow_a=0.8):
    """Conifer with a layer of snow resting on each tier."""
    w = h * 0.3
    for i in range(4):
        ty = base - h * 0.22 * i
        tw = w * (1 - i * 0.2)
        setc(ctx, col, a)
        ctx.move_to(x - tw, ty)
        ctx.line_to(x, ty - h * 0.42)
        ctx.line_to(x + tw, ty)
        ctx.close_path()
        ctx.fill()
        setc(ctx, snow, a * snow_a)
        ctx.move_to(x - tw * 0.86, ty - h * 0.05)
        ctx.line_to(x, ty - h * 0.42)
        ctx.line_to(x + tw * 0.55, ty - h * 0.16)
        ctx.curve_to(x + tw * 0.2, ty - h * 0.12, x - tw * 0.3, ty - h * 0.02, x - tw * 0.86, ty - h * 0.05)
        ctx.close_path()
        ctx.fill()
    setc(ctx, col, a)
    ctx.rectangle(x - h * 0.025, base - 2, h * 0.05, h * 0.07)
    ctx.fill()


def long_fingers(ctx, x, y, L, ang_deg, spread=14.0, w=None, col="#000000", a=1.0, curl=0.25):
    setc(ctx, col, a)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_width(w or max(1.2, L * 0.09))
    for i, off in enumerate((-1.5, -0.5, 0.5, 1.5)):
        an = math.radians(ang_deg + off * spread)
        ln = L * (0.85 + 0.15 * (1 - abs(off) / 1.5))
        mx, my = x + math.cos(an) * ln * 0.6, y + math.sin(an) * ln * 0.6
        an2 = an + curl
        ctx.move_to(x, y)
        ctx.curve_to(mx, my, mx + math.cos(an2) * ln * 0.2, my + math.sin(an2) * ln * 0.2,
                     mx + math.cos(an2) * ln * 0.4, my + math.sin(an2) * ln * 0.4)
        ctx.stroke()


def hooked_hand(ctx, x, y, L, wrist, col="#020203", a=1.0, lean=0.0, fw=None):
    """Forearm coming from `wrist` to knuckles at (x, y) on an edge; four long fingers hook over
    the edge and hang down its face (lean tilts them sideways)."""
    limb(ctx, [wrist, (x + (wrist[0] - x) * 0.4, y + (wrist[1] - y) * 0.45), (x, y - 2)], L * 0.2, col, a)
    setc(ctx, col, a)
    oval(ctx, x, y, L * 0.2, L * 0.085)
    ctx.fill()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.set_line_width(fw or max(2.0, L * 0.075))
    for i, off in enumerate((-1.5, -0.5, 0.5, 1.5)):
        bx = x + off * L * 0.09
        ln = L * (0.8 + 0.2 * (1 - abs(off) / 1.5))
        ctx.move_to(bx, y)
        ctx.curve_to(bx + off * L * 0.03, y + ln * 0.15, bx + lean * ln * 0.2, y + ln * 0.5,
                     bx + lean * ln * 0.35 + off * L * 0.02, y + ln * 0.78)
        ctx.line_to(bx + lean * ln * 0.3 + off * L * 0.01 - 0.06 * L * (1 if off > 0 else -1) * 0, y + ln)
        ctx.stroke()


def shoveler(ctx, x, gy, h, pose, t=0.0, face=1, col="#040405", a=1.0, eyes=0.0, reach=None, scrape=1.0):
    """The tall thing that uses my shovel. (x, gy) = feet (or knees) on the ground, h = standing height.
    pose: 'stand' (front-on, shovel at its side), 'fold' (profile, bent double, scraping),
    'kneel' (profile, kneeling with its face to a window; reach = [(hx, hy), ...] hand targets)."""
    f = face
    if pose == "stand":
        hip = gy - 0.5 * h
        sh = gy - 0.82 * h
        for s in (-1, 1):
            limb(ctx, [(x + s * 0.025 * h, hip), (x + s * 0.033 * h, gy - 0.25 * h), (x + s * 0.038 * h, gy - 0.01 * h)], 0.045 * h, col, a)
            setc(ctx, col, a)
            oval(ctx, x + s * 0.05 * h, gy - 0.005 * h, 0.035 * h, 0.012 * h)
            ctx.fill()
        ctx.set_source_rgba(*hexc(col, a))
        ctx.move_to(x - 0.05 * h, hip + 0.02 * h)
        ctx.curve_to(x - 0.06 * h, gy - 0.66 * h, x - 0.1 * h, sh + 0.03 * h, x - 0.09 * h, sh)
        ctx.line_to(x + 0.09 * h, sh)
        ctx.curve_to(x + 0.1 * h, sh + 0.03 * h, x + 0.06 * h, gy - 0.66 * h, x + 0.05 * h, hip + 0.02 * h)
        ctx.close_path()
        ctx.fill()
        limb(ctx, [(x, sh), (x + 0.004 * h, gy - 0.885 * h)], 0.03 * h, col, a)
        setc(ctx, col, a)
        oval(ctx, x + 0.005 * h, gy - 0.925 * h, 0.043 * h, 0.056 * h)
        ctx.fill()
        # left arm hangs past the knee, long fingers
        limb(ctx, [(x - 0.085 * h, sh + 0.01 * h), (x - 0.115 * h, gy - 0.6 * h), (x - 0.12 * h, gy - 0.37 * h)], 0.032 * h, col, a)
        long_fingers(ctx, x - 0.12 * h, gy - 0.37 * h, 0.1 * h, 95, 7, col=col, a=a, curl=0.1)
        # right arm holds the shovel upright
        limb(ctx, [(x + 0.085 * h, sh + 0.01 * h), (x + 0.118 * h, gy - 0.6 * h), (x + 0.135 * h, gy - 0.43 * h)], 0.032 * h, col, a)
        hx = x + 0.15 * h
        limb(ctx, [(hx - 0.004 * h, gy - 0.64 * h), (hx + 0.006 * h, gy - 0.13 * h)], 0.017 * h, col, a)
        ctx.set_line_width(0.012 * h)
        ctx.arc(hx - 0.004 * h, gy - 0.665 * h, 0.022 * h, 0, TAU)
        ctx.stroke()
        long_fingers(ctx, x + 0.135 * h, gy - 0.43 * h, 0.05 * h, 10, 18, col=col, a=a, curl=0.9)
        setc(ctx, col, a)
        poly(ctx, [(hx - 0.07 * h, gy - 0.14 * h), (hx + 0.08 * h, gy - 0.14 * h), (hx + 0.095 * h, gy), (hx - 0.085 * h, gy)])
        ctx.fill()
        head = (x + 0.005 * h, gy - 0.925 * h)
        if eyes > 0:
            for ex in (-0.016, 0.02):
                glow(ctx, head[0] + ex * h, head[1] - 0.004 * h, 0.03 * h, "#ffffff", 0.5 * eyes * a)
                setc(ctx, "#ffffff", eyes * a)
                ctx.arc(head[0] + ex * h, head[1] - 0.004 * h, max(1.5, 0.007 * h), 0, TAU)
                ctx.fill()
        return
    if pose == "fold":
        sc = math.sin(t * TAU / 1.25) * 0.035 * h * scrape
        bob = abs(math.sin(t * TAU / 1.25)) * 0.01 * h * scrape
        limb(ctx, [(x - 0.05 * f * h, gy), (x - 0.03 * f * h, gy - 0.26 * h), (x - 0.005 * f * h, gy - 0.51 * h)], 0.042 * h, col, a)
        limb(ctx, [(x + 0.03 * f * h, gy), (x + 0.025 * f * h, gy - 0.26 * h), (x + 0.02 * f * h, gy - 0.52 * h)], 0.045 * h, col, a)
        for dx in (-0.05, 0.03):
            setc(ctx, col, a)
            oval(ctx, x + (dx + 0.03) * f * h, gy - 0.004 * h, 0.04 * h, 0.011 * h)
            ctx.fill()
        # the back arches over and hangs straight down, head almost on the ground
        limb(ctx, [(x + 0.005 * f * h, gy - 0.5 * h), (x + 0.12 * f * h, gy - 0.66 * h + bob),
                   (x + 0.27 * f * h, gy - 0.55 * h + bob), (x + 0.275 * f * h, gy - 0.3 * h + bob)], 0.105 * h, col, a)
        limb(ctx, [(x + 0.275 * f * h, gy - 0.3 * h + bob), (x + 0.28 * f * h, gy - 0.2 * h + bob)], 0.035 * h, col, a)
        head = (x + 0.285 * f * h, gy - 0.16 * h + bob)
        ctx.save()
        ctx.translate(*head)
        ctx.rotate(math.radians(70 * f))
        setc(ctx, col, a)
        oval(ctx, 0, 0, 0.056 * h, 0.043 * h)
        ctx.fill()
        ctx.restore()
        # both arms down to the shovel handle, which scrapes back and forth
        hand1 = (x + 0.36 * f * h + sc, gy - 0.12 * h)
        hand2 = (x + 0.45 * f * h + sc, gy - 0.075 * h)
        limb(ctx, [(x + 0.25 * f * h, gy - 0.4 * h + bob), (x + 0.31 * f * h + sc * 0.5, gy - 0.24 * h), hand1], 0.03 * h, col, a)
        limb(ctx, [(x + 0.29 * f * h, gy - 0.38 * h + bob), (x + 0.39 * f * h + sc * 0.6, gy - 0.2 * h), hand2], 0.03 * h, col, a)
        limb(ctx, [(x + 0.3 * f * h + sc, gy - 0.16 * h), (x + 0.58 * f * h + sc, gy - 0.03 * h)], 0.016 * h, col, a)
        setc(ctx, col, a)
        bx = x + 0.58 * f * h + sc
        poly(ctx, [(bx - 0.01 * f * h, gy - 0.085 * h), (bx + 0.02 * f * h, gy - 0.09 * h), (bx + 0.09 * f * h, gy), (bx + 0.0 * f * h, gy + 0.004 * h)])
        ctx.fill()
        for hd in (hand1, hand2):
            long_fingers(ctx, hd[0], hd[1], 0.045 * h, 90 - 50 * f, 16, col=col, a=a, curl=0.8 * f)
        if eyes > 0:
            for ey in (-0.018, 0.018):
                px, py = head[0] + 0.012 * f * h, head[1] + ey * h
                glow(ctx, px, py, 0.028 * h, "#ffffff", 0.5 * eyes * a)
                setc(ctx, "#ffffff", eyes * a)
                ctx.arc(px, py, max(1.5, 0.0065 * h), 0, TAU)
                ctx.fill()
        return
    # kneel
    limb(ctx, [(x, gy - 0.02 * h), (x - 0.13 * f * h, gy - 0.015 * h), (x - 0.25 * f * h, gy - 0.01 * h)], 0.042 * h, col, a)
    limb(ctx, [(x, gy - 0.025 * h), (x - 0.005 * f * h, gy - 0.29 * h)], 0.058 * h, col, a)
    limb(ctx, [(x - 0.01 * f * h, gy - 0.29 * h), (x - 0.025 * f * h, gy - 0.45 * h),
               (x + 0.02 * f * h, gy - 0.56 * h), (x + 0.065 * f * h, gy - 0.6 * h)], 0.1 * h, col, a)
    limb(ctx, [(x + 0.06 * f * h, gy - 0.6 * h), (x + 0.085 * f * h, gy - 0.625 * h)], 0.034 * h, col, a)
    setc(ctx, col, a)
    oval(ctx, x + 0.11 * f * h, gy - 0.655 * h, 0.044 * h, 0.056 * h)
    ctx.fill()
    sh = (x + 0.055 * f * h, gy - 0.575 * h)
    reach = reach or [(x + 0.17 * f * h, gy - 0.5 * h), (x + 0.2 * f * h, gy - 0.48 * h)]
    for i, (hx, hy) in enumerate(reach):
        ex = sh[0] + (hx - sh[0]) * 0.35 - 0.03 * f * h
        ey = max(sh[1], hy) + 0.09 * h
        limb(ctx, [(sh[0] - 0.01 * f * h * i, sh[1]), (ex, ey), (hx, hy)], 0.03 * h, col, a)
        long_fingers(ctx, hx, hy, 0.075 * h, -90 + 30 * f, 12, col=col, a=a, curl=0.15 * f)


class SnowDrive(Scene):
    """Blue pre-dawn after a snowfall, from the end of the driveway: the drive cut clean up to the
    porch, the path running along the front of the dark house, scraped to dirt under each window.
    The camera closes in on the knee marks under the left window."""
    has_dynamic = True
    fog = 0.25
    push = 0.0
    vignette = 0.8

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        n = len(self.tm["lines"])
        self.t2 = self.line_start(2) if n > 2 else 6.0
        self.t3 = self.line_start(3) if n > 3 else 9.0
        self.t4 = self.line_start(4) if n > 4 else 12.0
        self.t_knee = self.word_time("knees", line=4 if n > 4 else None, default=self.t4 + 3.0)
        r = self.rng
        self.flakes = [(r.uniform(-100, 1180), r.uniform(0, 1920), r.uniform(1.2, 5.5), r.uniform(50, 160),
                        r.uniform(-30, 10), r.uniform(0, TAU)) for _ in range(170)]

    def camera(self, t):
        keys = [(0.0, 1.0, 0.5, 0.5), (self.t2, 1.05, 0.5, 0.51), (self.t3, 1.08, 0.5, 0.5),
                (self.t3 + 2.6, 1.32, 0.5, 0.47), (self.t4, 1.36, 0.5, 0.475),
                (self.t4 + 2.6, 1.95, 360 / 1080, 948 / 1920), (self.dur, 2.1, 360 / 1080, 950 / 1920)]
        return cam_keys(t, keys)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 0, 0, 720, [(0, "#060a12", 1), (0.6, "#0f1724", 1), (1, "#25324a", 1)]))
        ctx.rectangle(0, 0, W, 722)
        ctx.fill()
        for _ in range(9):
            ctx.save()
            ctx.translate(rng.uniform(0, W), rng.uniform(250, 600))
            ctx.scale(rng.uniform(160, 320), rng.uniform(30, 60))
            ctx.set_source(rgrad(0, 0, 0, 1, [(0, "#2a374d", 0.25), (1, "#2a374d", 0)]))
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.fill()
            ctx.restore()
        # far tree line behind the house
        xs = sorted(rng.uniform(-40, W + 40, 34))
        for x in xs:
            snowy_conifer(ctx, x, 712, rng.uniform(110, 260), "#080c14", "#56657c", 1.0, 0.55)
        setc(ctx, "#080c14")
        ctx.rectangle(0, 700, W, 14)
        ctx.fill()
        # snowfield
        ctx.set_source(vgrad(ctx, 0, 705, 0, H, [(0, "#4b596e", 1), (0.35, "#64738a", 1), (1, "#8898b0", 1)]))
        ctx.rectangle(0, 706, W, H - 706)
        ctx.fill()
        for _ in range(26):
            yy = rng.uniform(760, 1900)
            ctx.save()
            ctx.translate(rng.uniform(0, W), yy)
            ctx.scale(rng.uniform(120, 380) * (yy / 1000), rng.uniform(8, 22) * (yy / 1000))
            ctx.set_source(rgrad(0, 0, 0, 1, [(0, "#a7b6cb", 0.22), (1, "#a7b6cb", 0)]))
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.fill()
            ctx.restore()
        # ---- the house
        base, x0, x1 = 930, 240, 840
        setc(ctx, "#121823")
        ctx.rectangle(x0, 700, x1 - x0, base - 700)
        ctx.fill()
        setc(ctx, "#1b2230", 0.9)
        ctx.set_line_width(2)
        for yy in range(712, base, 17):
            ctx.move_to(x0, yy)
            ctx.line_to(x1, yy)
            ctx.stroke()
        # roof under snow
        setc(ctx, "#0b0f16")
        poly(ctx, [(x0 - 34, 706), (540, 540), (x1 + 34, 706)])
        ctx.fill()
        ctx.set_source(vgrad(ctx, 0, 540, 0, 700, [(0, "#9aa9bf", 1), (1, "#73839b", 1)]))
        poly(ctx, [(x0 - 30, 694), (540, 532), (x1 + 30, 694), (x1 + 30, 700), (540, 548), (x0 - 30, 700)])
        ctx.fill()
        ctx.set_source(vgrad(ctx, 0, 548, 0, 700, [(0, "#8191a8", 1), (1, "#5d6b82", 1)]))
        poly(ctx, [(x0 - 24, 694), (540, 546), (x1 + 24, 694)])
        ctx.fill()
        setc(ctx, "#a9b8cc", 0.9)
        rrect(ctx, x0 - 40, 688, x1 - x0 + 80, 18, 9)
        ctx.fill()
        setc(ctx, "#05070b", 0.9)
        ctx.rectangle(x0 - 30, 705, x1 - x0 + 60, 6)
        ctx.fill()
        setc(ctx, "#141a24")
        ctx.rectangle(700, 548, 44, 80)
        ctx.fill()
        setc(ctx, "#a9b8cc")
        rrect(ctx, 694, 538, 56, 16, 7)
        ctx.fill()
        # windows
        for wx in (300, 660):
            setc(ctx, "#2b3444")
            ctx.rectangle(wx - 8, 752, 136, 116)
            ctx.fill()
            ctx.set_source(vgrad(ctx, 0, 760, 0, 860, [(0, "#1b2433", 1), (1, "#070a10", 1)]))
            ctx.rectangle(wx, 760, 120, 100)
            ctx.fill()
            setc(ctx, "#2b3444")
            ctx.rectangle(wx + 57, 760, 6, 100)
            ctx.rectangle(wx, 806, 120, 6)
            ctx.fill()
            setc(ctx, "#a9b8cc", 0.85)
            rrect(ctx, wx - 12, 746, 144, 10, 5)
            ctx.fill()
            setc(ctx, "#93a3ba", 0.7)
            rrect(ctx, wx - 10, 864, 140, 7, 3)
            ctx.fill()
        # door and porch
        setc(ctx, "#0c1017")
        ctx.rectangle(505, 776, 70, 154)
        ctx.fill()
        setc(ctx, "#1a2230")
        ctx.rectangle(520, 790, 40, 34)
        ctx.fill()
        setc(ctx, "#0b0f16")
        poly(ctx, [(484, 772), (540, 738), (596, 772)])
        ctx.fill()
        setc(ctx, "#a2b1c6", 0.9)
        poly(ctx, [(480, 768), (540, 732), (600, 768), (600, 774), (540, 742), (480, 774)])
        ctx.fill()
        for i, (sw, sy) in enumerate(((96, 930), (112, 946), (128, 962))):
            setc(ctx, ["#343d4c", "#3a4453", "#404a5a"][i])
            ctx.rectangle(540 - sw / 2, sy, sw, 16)
            ctx.fill()
            setc(ctx, "#596579", 0.8)
            ctx.rectangle(540 - sw / 2, sy, sw, 2)
            ctx.fill()
        # drifts against the wall
        for sx in (245, 450, 630, 835):
            ctx.save()
            ctx.translate(sx, 930)
            ctx.scale(70, 14)
            setc(ctx, "#7c8ba2")
            ctx.arc(0, 0, 1, math.pi, TAU)
            ctx.fill()
            ctx.restore()
        # ---- the path along the front, around both corners
        setc(ctx, "#2f3746")
        poly(ctx, [(200, 928), (880, 928), (880, 976), (200, 976)])
        ctx.fill()
        # ...and on around both corners, out of sight
        for s in (-1, 1):
            cxr = 540 + s * 330
            setc(ctx, "#2a3240")
            poly(ctx, [(cxr - 10 * s, 976), (cxr + 40 * s, 976), (cxr + 12 * s, 918), (cxr - 8 * s, 918)])
            ctx.fill()
        # bank on the yard side of the path: a clean cut face
        setc(ctx, "#4f5d72")
        poly(ctx, [(200, 976), (880, 976), (880, 964), (200, 964)])
        ctx.fill()
        ctx.set_source(vgrad(ctx, 0, 952, 0, 966, [(0, "#8d9cb2", 1), (1, "#a9b7ca", 1)]))
        rrect(ctx, 170, 952, 740, 14, 6)
        ctx.fill()
        # scraped patches of frozen dirt under each window, with the knee dents
        for cx in (360, 720):
            ctx.save()
            rrect(ctx, cx - 82, 931, 164, 24, 8)
            ctx.clip()
            ctx.set_source(vgrad(ctx, 0, 931, 0, 955, [(0, "#1a1410", 1), (1, "#2a211a", 1)]))
            ctx.paint()
            for _ in range(70):
                setc(ctx, rng.choice(["#3b3027", "#120e0b", "#4a3d31"]), rng.uniform(0.4, 0.9))
                ctx.arc(cx + rng.uniform(-80, 80), rng.uniform(932, 954), rng.uniform(0.8, 2.2), 0, TAU)
                ctx.fill()
            setc(ctx, "#5a4b3d", 0.35)
            ctx.set_line_width(1.2)
            for _ in range(9):
                yy = rng.uniform(934, 952)
                xa = cx + rng.uniform(-80, 20)
                ctx.move_to(xa, yy)
                ctx.line_to(xa + rng.uniform(40, 70), yy + rng.uniform(-1, 1))
                ctx.stroke()
            for dx in (-24, 24):
                ctx.set_source(rgrad(cx + dx, 944, 0, 17, [(0, "#060403", 1), (0.7, "#0d0a08", 0.95), (1, "#0d0a08", 0)]))
                oval(ctx, cx + dx, 944, 17, 7)
                ctx.fill()
                setc(ctx, "#4d3f33", 0.5)
                ctx.set_line_width(1.3)
                ctx.save()
                ctx.translate(cx + dx, 945)
                ctx.scale(17, 7)
                ctx.arc(0, 0, 1, 0.15 * math.pi, 0.85 * math.pi)
                ctx.restore()
                ctx.stroke()
            ctx.restore()
        # ---- the driveway, cut clean down to packed snow
        ctx.set_source(vgrad(ctx, 0, 976, 0, H, [(0, "#343d4c", 1), (1, "#4a5568", 1)]))
        poly(ctx, [(486, 976), (594, 976), (850, H), (230, H)])
        ctx.fill()
        for k in range(1, 30):
            f = (k / 30) ** 1.5
            yy = 980 + f * (H - 980)
            half = 54 + (yy - 976) / (H - 976) * (310 - 54)
            setc(ctx, "#5a6679" if k % 2 else "#2c3442", 0.35)
            ctx.set_line_width(1 + f * 2.5)
            ctx.move_to(540 - half + 4, yy)
            ctx.line_to(540 + half - 4, yy + rng.uniform(-2, 2))
            ctx.stroke()
        for s in (-1, 1):
            ex0, ex1 = 540 + s * 54, 540 + s * 310
            hx0, hx1 = ex0 + s * 4, ex1 + s * 40
            face = [(ex0, 976), (ex1, H), (hx1, H - 70), (hx0, 969)]
            setc(ctx, "#4c5a6f")
            poly(ctx, face)
            ctx.fill()
            top = [(hx0, 969), (hx1, H - 70), (hx1 + s * 60, H - 52), (hx0 + s * 10, 972)]
            ctx.set_source(vgrad(ctx, 0, 968, 0, H, [(0, "#73839b", 1), (1, "#95a4ba", 1)]))
            poly(ctx, top)
            ctx.fill()
            setc(ctx, "#b6c3d4", 0.45)
            ctx.set_line_width(2.0)
            ctx.move_to(hx0, 968)
            ctx.line_to(hx1, H - 80)
            ctx.stroke()
        # mailbox at the road
        setc(ctx, "#0a0d12")
        ctx.rectangle(150, 1330, 16, 330)
        ctx.fill()
        rrect(ctx, 96, 1262, 124, 74, 30)
        ctx.fill()
        setc(ctx, "#a9b8cc")
        rrect(ctx, 92, 1250, 132, 22, 10)
        ctx.fill()
        setc(ctx, "#6b1d1a", 0.9)
        ctx.rectangle(206, 1270, 8, 40)
        ctx.fill()

    def dynamic(self, ctx, t):
        for (x0, y0, r, v, dx, ph) in self.flakes:
            y = (y0 + v * t) % 2000 - 40
            x = x0 + dx * t + 14 * math.sin(t * 0.9 + ph)
            setc(ctx, "#dfe7f2", min(0.85, 0.25 + r / 7))
            ctx.arc(x, y, r, 0, TAU)
            ctx.fill()


class TrailCam(Scene):
    """Infrared trail-camera footage from the porch post, looking along the front wall of the house
    to the yard and the tree line. One clip per trigger: the empty yard, the tall thing stepping
    out of the trees with my shovel, bent double scraping, kneeling at the far window, then at
    mine, until the battery dies."""
    has_dynamic = True
    fog = 0.0
    push = 0.0
    grain = 1.6
    vignette = 0.95
    VP = (522.0, 779.0)
    SHOTS = ["21:46:10", "03:10:07", "03:14:52", "03:31:16", "03:38:40"]

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        n = len(self.tm["lines"])
        self.ts = [self.line_start(i) if i < n else 1e9 for i in range(5)]
        self.t_dies = self.word_time("dies", line=4 if n > 4 else None, default=self.ts[4] + 3.0) + 0.1
        r = self.rng
        self.small = [(r.uniform(0, 1080), r.uniform(0, 1920), r.uniform(1.5, 4.5), r.uniform(90, 260),
                       r.uniform(-40, 20), r.uniform(0, TAU)) for _ in range(120)]
        self.orbs = [(r.uniform(0, 1080), r.uniform(0, 1920), r.uniform(12, 46), r.uniform(25, 70),
                      r.uniform(-20, 20), r.uniform(0.06, 0.2)) for _ in range(26)]
        self.bands = [(r.uniform(300, 1500), r.uniform(6, 40), r.uniform(0.2, 0.7)) for _ in range(12)]

    def camera(self, t):
        return 1.0, 0.5, 0.5

    @staticmethod
    def top(x):
        return 330 + 0.86 * x

    @staticmethod
    def bot(x):
        return 1350 - 1.093 * x

    def wp(self, x, v):
        return (x, self.top(x) + v * (self.bot(x) - self.top(x)))

    def outer(self, y):
        return self.VP[0] + (y - self.VP[1]) * (-622.0 / 1141.0)

    def wallbase_x(self, y):
        return (1350 - y) / 1.093

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        setc(ctx, "#0a0a0a")
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        # tree line and shed, barely reached by the IR
        for _ in range(30):
            x = rng.uniform(420, 1100)
            snowy_conifer(ctx, x, 800, rng.uniform(150, 330), "#1c1c1c", "#5a5a5a", 1.0, 0.5)
        setc(ctx, "#2a2a2a")
        ctx.rectangle(846, 712, 120, 86)
        ctx.fill()
        setc(ctx, "#1a1a1a")
        poly(ctx, [(836, 716), (906, 672), (976, 716)])
        ctx.fill()
        setc(ctx, "#8a8a8a")
        poly(ctx, [(834, 712), (906, 666), (978, 712), (978, 718), (906, 676), (834, 718)])
        ctx.fill()
        setc(ctx, "#141414")
        ctx.rectangle(890, 740, 30, 58)
        ctx.fill()
        # snow, lit by the IR flash from the camera
        ctx.set_source(vgrad(ctx, 0, 790, 0, H, [(0, "#5c5c5c", 1), (0.35, "#b4b4b4", 1), (0.7, "#e2e2e2", 1), (1, "#f2f2f2", 1)]))
        ctx.rectangle(0, 792, W, H - 792)
        ctx.fill()
        ctx.set_source(rgrad(560, 1950, 0, 1250, [(0, "#ffffff", 0.35), (1, "#ffffff", 0)]))
        ctx.rectangle(0, 792, W, H - 792)
        ctx.fill()
        for _ in range(30):
            yy = rng.uniform(820, 1900)
            k = (yy - 780) / 1140
            ctx.save()
            ctx.translate(rng.uniform(300, W), yy)
            ctx.scale(rng.uniform(80, 300) * k, rng.uniform(6, 20) * k)
            ctx.set_source(rgrad(0, 0, 0, 1, [(0, "#000000", 0.08), (1, "#000000", 0)]))
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.fill()
            ctx.restore()
        # the shoveled path along the wall, and its bank
        pts = [(self.wallbase_x(y), y) for y in (880, 1960)]
        path = [pts[0], (self.outer(880), 880), (self.outer(1960), 1960), pts[1]]
        ctx.set_source(vgrad(ctx, 0, 880, 0, H, [(0, "#4a4a4a", 1), (0.5, "#8e8e8e", 1), (1, "#a8a8a8", 1)]))
        poly(ctx, path)
        ctx.fill()
        for y in range(890, 1920, 14):
            k = (y - 780) / 1140
            setc(ctx, "#6a6a6a" if (y // 14) % 2 else "#b0b0b0", 0.25)
            ctx.set_line_width(0.6 + 2 * k)
            ctx.move_to(self.wallbase_x(y), y)
            ctx.line_to(self.outer(y), y + 3 * k)
            ctx.stroke()
        for y0, y1 in ((880, 1960),):
            a0, a1 = (self.outer(y0), y0), (self.outer(y1), y1)
            setc(ctx, "#7a7a7a")
            poly(ctx, [a0, a1, (a1[0] + 8, y1 - 70), (a0[0] + 1, y0 - 5)])
            ctx.fill()
            ctx.set_source(vgrad(ctx, a0[0], 0, a1[0] + 160, 0, [(0, "#d0d0d0", 1), (1, "#e0e0e0", 0.0)]))
            poly(ctx, [(a0[0] + 1, y0 - 5), (a1[0] + 8, y1 - 70), (a1[0] + 120, y1 - 50), (a0[0] + 8, y0 - 3)])
            ctx.fill()
        # patches of dirt under both windows, knee dents
        for (xa, xb) in ((80, 222), (306, 362)):
            ym = (self.bot(xa) + self.bot(xb)) / 2
            wd = self.outer(ym) - self.wallbase_x(ym)
            quad = [(xa + 4, self.bot(xa) + 6), (xb - 2, self.bot(xb) + 6),
                    (xb - 2 + wd * 0.55, self.bot(xb) + wd * 0.55 * 0.35 + 6), (xa + 4 + wd * 0.55, self.bot(xa) + wd * 0.55 * 0.35 + 6)]
            setc(ctx, "#2e2e2e")
            poly(ctx, quad)
            ctx.fill()
            cxp = sum(p[0] for p in quad) / 4
            cyp = sum(p[1] for p in quad) / 4
            s = (xb - xa) / 140
            for dx in (-22, 22):
                setc(ctx, "#121212")
                oval(ctx, cxp + dx * s, cyp + dx * s * -0.4, 13 * s, 6 * s)
                ctx.fill()
        # the front wall, lit near the camera
        wall = [(0, self.top(0)), (430, self.top(430)), (430, self.bot(430)), (0, self.bot(0))]
        ctx.set_source(vgrad(ctx, 0, 0, 430, 0, [(0, "#9c9c9c", 1), (0.6, "#6a6a6a", 1), (1, "#4a4a4a", 1)]))
        poly(ctx, wall)
        ctx.fill()
        ctx.save()
        poly(ctx, wall)
        ctx.clip()
        for i in range(1, 26):
            v = i / 26
            setc(ctx, "#2c2c2c", 0.5)
            ctx.set_line_width(2.2 * (1 - v * 0.2))
            a, b = self.wp(0, v), self.wp(430, v)
            ctx.move_to(*a)
            ctx.line_to(*b)
            ctx.stroke()
        ctx.restore()
        setc(ctx, "#c4c4c4")
        poly(ctx, [(422, self.top(422)), (436, self.top(436)), (436, self.bot(436)), (422, self.bot(422))])
        ctx.fill()
        setc(ctx, "#151515")
        poly(ctx, [(0, self.top(0) - 70), (440, self.top(440) - 22), (440, self.top(440) + 4), (0, self.top(0) + 6)])
        ctx.fill()
        # windows: trim, glass catching the flash, muntins
        for (xa, xb) in ((70, 232), (302, 366)):
            tr = (xb - xa) * 0.09
            trim = [self.wp(xa - tr, 0.27), self.wp(xb + tr, 0.27), self.wp(xb + tr, 0.64), self.wp(xa - tr, 0.64)]
            setc(ctx, "#cfcfcf")
            poly(ctx, trim)
            ctx.fill()
            glass = [self.wp(xa, 0.3), self.wp(xb, 0.3), self.wp(xb, 0.6), self.wp(xa, 0.6)]
            ctx.set_source(vgrad(ctx, xa, 0, xb, 0, [(0, "#4a4a4a", 1), (1, "#2a2a2a", 1)]))
            poly(ctx, glass)
            ctx.fill()
            gx, gy = self.wp(xa + (xb - xa) * 0.3, 0.38)
            glow(ctx, gx, gy, (xb - xa) * 0.35, "#ffffff", 0.35)
            setc(ctx, "#bdbdbd")
            ctx.set_line_width(max(2, (xb - xa) * 0.04))
            ctx.move_to(*self.wp((xa + xb) / 2, 0.3))
            ctx.line_to(*self.wp((xa + xb) / 2, 0.6))
            ctx.move_to(*self.wp(xa, 0.45))
            ctx.line_to(*self.wp(xb, 0.45))
            ctx.stroke()
            sill = [self.wp(xa - tr * 1.6, 0.635), self.wp(xb + tr * 1.6, 0.635), self.wp(xb + tr * 1.6, 0.665), self.wp(xa - tr * 1.6, 0.665)]
            setc(ctx, "#e6e6e6")
            poly(ctx, sill)
            ctx.fill()

    def shot(self, t):
        k = 0
        for i in range(1, 5):
            if t >= self.ts[i] - 0.05:
                k = i
        return k

    def dynamic(self, ctx, t):
        W, H = self.W, self.H
        tf = min(t, self.t_dies)
        k = self.shot(t)
        lt = tf - (self.ts[k] if k else 0.0)
        col = "#060606"
        if k == 1:
            x = 800 - 40 * smooth(lt / 3.5)
            shoveler(ctx, x, 802, 300, "stand", lt, col=col, a=0.5 + 0.5 * smooth(lt / 1.5), eyes=1.0)
        elif k == 2:
            shoveler(ctx, 668, 1032, 540, "fold", lt, face=-1, col=col, eyes=0.9)
        elif k == 3:
            sill = self.wp(322, 0.64)
            shoveler(ctx, 386, 956, 255, "kneel", lt, face=-1, col=col,
                     reach=[(sill[0] + 10, sill[1] + 2), (sill[0] - 6, sill[1] + 4)])
        elif k == 4:
            breath = 0.004 * math.sin(lt * 1.3) if t < self.t_dies else 0.0
            s1, s2 = self.wp(196, 0.64), self.wp(140, 0.64)
            shoveler(ctx, 236, 1240 - 690 * breath, 690, "kneel", lt, face=-1, col=col,
                     reach=[(s1[0], s1[1] + 4), (s2[0], s2[1] + 6)])
        # snow in the IR: bright flakes and out-of-focus orbs near the lens
        for (x0, y0, r, v, dx, ph) in self.small:
            y = (y0 + v * tf) % 1990 - 35
            x = x0 + dx * tf + 10 * math.sin(tf * 1.1 + ph)
            setc(ctx, "#ffffff", 0.75)
            ctx.arc(x, y, r, 0, TAU)
            ctx.fill()
        for (x0, y0, r, v, dx, al) in self.orbs:
            y = (y0 + v * tf) % 2000 - 40
            x = x0 + dx * tf
            ctx.set_source(rgrad(x, y, 0, r, [(0, "#ffffff", al), (0.7, "#ffffff", al * 0.6), (1, "#ffffff", 0)]))
            ctx.arc(x, y, r, 0, TAU)
            ctx.fill()
        # camera overlay: IR badge and the info bar
        ui_font(ctx, 30, True, "DejaVu Sans Mono")
        text_at(ctx, 64, 312, "IR", "#ffffff", 0.85)
        setc(ctx, "#ffffff", 0.85)
        ctx.set_line_width(2)
        rrect(ctx, 52, 282, 62, 42, 6)
        ctx.stroke()
        if 0 < k and t - self.ts[k] < 1.6 and t < self.t_dies:
            text_at(ctx, 1020, 312, "MOTION", "#ffffff", 0.9 if int(t * 4) % 2 == 0 else 0.5, align="right")
        setc(ctx, "#000000", 0.72)
        ctx.rectangle(0, 1432, W, 64)
        ctx.fill()
        ui_font(ctx, 29, True, "DejaVu Sans Mono")
        base = self.SHOTS[k]
        hh, mm, ss = (int(v) for v in base.split(":"))
        secs = hh * 3600 + mm * 60 + ss + int(lt)
        stamp = "%02d:%02d:%02d" % ((secs // 3600) % 24, (secs // 60) % 60, secs % 60)
        text_at(ctx, 36, 1475, "PORCH CAM", "#ffffff", 0.92)
        text_at(ctx, 560, 1475, "14°F", "#ffffff", 0.92, align="center")
        text_at(ctx, 1044, 1475, stamp, "#ffffff", 0.92, align="right")
        setc(ctx, "#ffffff", 0.9)
        ctx.arc(468, 1464, 11, 0, TAU)
        ctx.fill()
        setc(ctx, "#000000", 1.0)
        ctx.arc(474, 1461, 10, 0, TAU)
        ctx.fill()
        # trigger flash between clips
        for i in range(1, 5):
            dt = t - self.ts[i] + 0.05
            if 0 <= dt < 0.3:
                setc(ctx, "#ffffff", 0.75 * (1 - dt / 0.3))
                ctx.rectangle(0, 0, W, H)
                ctx.fill()
                for (y, hgt, al) in self.bands[:6]:
                    setc(ctx, "#000000" if int(y) % 2 else "#ffffff", al * (1 - dt / 0.3))
                    ctx.rectangle(0, y, W, hgt)
                    ctx.fill()
        # battery dies: tearing, then black
        if t >= self.t_dies:
            dt = t - self.t_dies
            if dt < 0.45:
                for j, (y, hgt, al) in enumerate(self.bands):
                    yy = (y + dt * 900 * (1 + j % 3)) % 1920
                    setc(ctx, "#000000" if j % 2 else "#d8d8d8", min(1.0, al + dt * 1.5))
                    ctx.rectangle(0, yy, W, hgt * (1 + dt * 4))
                    ctx.fill()
                setc(ctx, "#000000", smooth(dt / 0.45))
                ctx.rectangle(0, 0, W, H)
                ctx.fill()
            else:
                setc(ctx, "#000000")
                ctx.rectangle(0, 0, W, H)
                ctx.fill()
                on = int(dt * 2.5) % 2 == 0
                setc(ctx, "#e8e8e8", 0.9 if on else 0.35)
                ctx.set_line_width(6)
                rrect(ctx, 440, 780, 180, 86, 10)
                ctx.stroke()
                ctx.rectangle(620, 806, 16, 34)
                ctx.fill()
                setc(ctx, "#ff3b30", 0.9 if on else 0.35)
                ctx.rectangle(452, 792, 16, 62)
                ctx.fill()
                ui_font(ctx, 30, True, "DejaVu Sans Mono")
                text_at(ctx, 540, 930, "BATTERY 0%", "#e8e8e8", 0.9 if on else 0.35, align="center")


class BedClearing(Scene):
    """Grey daylight in the woods behind the house. The new path, cut clean through the snow with my
    boot prints down the middle, ends in a clearing at a bed-sized rectangle scraped to bare dirt,
    a deep hole at each corner."""
    has_dynamic = True
    fog = 0.2
    push = 0.0
    vignette = 0.85
    RECT = [(392, 836), (688, 836), (716, 946), (364, 946)]

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        n = len(self.tm["lines"])
        self.t1 = self.line_start(1) if n > 1 else 4.0
        self.t2 = self.line_start(2) if n > 2 else 8.0
        self.t_holes = self.word_time("holes", line=2 if n > 2 else None, default=self.t2 + 2.5)
        r = self.rng
        self.flakes = [(r.uniform(0, 1080), r.uniform(0, 1920), r.uniform(1.5, 4.0), r.uniform(30, 80),
                        r.uniform(-25, 25), r.uniform(0, TAU)) for _ in range(60)]

    def camera(self, t):
        keys = [(0.0, 1.0, 0.5, 0.5), (self.t1, 1.12, 0.5, 0.49), (self.t2, 1.45, 0.5, 892 / 1920),
                (self.t_holes, 1.72, 0.5, 892 / 1920), (self.dur, 1.82, 0.5, 894 / 1920)]
        return cam_keys(t, keys)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 0, 0, 860, [(0, "#a9b2bc", 1), (1, "#d9dfe5", 1)]))
        ctx.rectangle(0, 0, W, 862)
        ctx.fill()
        # far trees fading into the grey
        for _ in range(60):
            x = rng.uniform(-20, W + 20)
            b = rng.uniform(800, 840)
            wd = rng.uniform(3, 9)
            setc(ctx, "#8d96a0", rng.uniform(0.35, 0.7))
            ctx.rectangle(x, 0, wd, b)
            ctx.fill()
        for _ in range(16):
            snowy_conifer(ctx, rng.uniform(0, W), rng.uniform(810, 840), rng.uniform(160, 320), "#7d8893", "#e8edf1", 0.6, 0.9)
        ctx.set_source(vgrad(ctx, 0, 600, 0, 860, [(0, "#d9dfe5", 0), (1, "#d9dfe5", 0.75)]))
        ctx.rectangle(0, 600, W, 262)
        ctx.fill()
        # snow ground
        ctx.set_source(vgrad(ctx, 0, 820, 0, H, [(0, "#d3dbe2", 1), (0.4, "#e4e9ee", 1), (1, "#f0f3f6", 1)]))
        ctx.rectangle(0, 822, W, H - 822)
        ctx.fill()
        # mid trunks around the clearing
        for x, b, wd in ((150, 880, 26), (262, 846, 14), (818, 850, 16), (930, 890, 30), (610, 812, 8), (470, 810, 7), (720, 818, 9)):
            setc(ctx, "#4e555e")
            ctx.rectangle(x - wd / 2, 0, wd, b)
            ctx.fill()
            setc(ctx, "#f4f7f9", 0.8)
            ctx.rectangle(x - wd / 2, 0, wd * 0.3, b)
            ctx.fill()
            ctx.save()
            ctx.translate(x + wd * 1.5, b + 4)
            ctx.scale(wd * 5, wd * 0.5)
            ctx.set_source(rgrad(0, 0, 0, 1, [(0, "#9fb0c3", 0.5), (1, "#9fb0c3", 0)]))
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.fill()
            ctx.restore()
            for j in range(4):
                by = rng.uniform(120, b - 200)
                s = rng.choice([-1, 1])
                ln = rng.uniform(40, 120) * (wd / 20)
                setc(ctx, "#4e555e")
                ctx.set_line_width(max(2, wd * 0.18))
                ctx.move_to(x, by)
                ctx.line_to(x + s * ln, by - ln * 0.4)
                ctx.stroke()
                setc(ctx, "#f4f7f9", 0.9)
                ctx.set_line_width(max(1.5, wd * 0.12))
                ctx.move_to(x + s * wd * 0.3, by - wd * 0.15)
                ctx.line_to(x + s * ln, by - ln * 0.4 - wd * 0.12)
                ctx.stroke()
        # near trunks framing the view
        for x, wd in ((40, 130), (1050, 150)):
            ctx.set_source(vgrad(ctx, x - wd / 2, 0, x + wd / 2, 0, [(0, "#15181c", 1), (0.6, "#2a2f35", 1), (1, "#121417", 1)]))
            ctx.rectangle(x - wd / 2, 0, wd, H)
            ctx.fill()
            setc(ctx, "#0c0e10", 0.7)
            ctx.set_line_width(3)
            for _ in range(18):
                yy = rng.uniform(0, H)
                xx = x + rng.uniform(-wd / 2, wd / 2)
                ctx.move_to(xx, yy)
                ctx.line_to(xx + rng.uniform(-4, 4), yy + rng.uniform(60, 180))
                ctx.stroke()
            ex = x + wd / 2 - 10 if x < 500 else x - wd / 2
            ctx.set_source(vgrad(ctx, ex, 0, ex + 10, 0, [(0, "#d8dee4", 0.0), (1, "#d8dee4", 0.35)] if x < 500 else [(0, "#d8dee4", 0.35), (1, "#d8dee4", 0.0)]))
            ctx.rectangle(ex, 0, 10, H)
            ctx.fill()
        # bank around the rectangle
        R = self.RECT
        setc(ctx, "#f7f9fb")
        poly(ctx, [(R[0][0] - 26, R[0][1] - 10), (R[1][0] + 26, R[1][1] - 10), (R[2][0] + 34, R[2][1] + 12), (R[3][0] - 34, R[3][1] + 12)])
        ctx.fill()
        setc(ctx, "#a5b5c6", 0.8)
        ctx.set_line_width(5)
        poly(ctx, [(R[0][0] - 24, R[0][1] - 8), (R[1][0] + 24, R[1][1] - 8), (R[2][0] + 32, R[2][1] + 10), (R[3][0] - 32, R[3][1] + 10)])
        ctx.stroke()
        # the rectangle: bare frozen dirt
        ctx.save()
        poly(ctx, R)
        ctx.clip()
        ctx.set_source(vgrad(ctx, 0, R[0][1], 0, R[2][1], [(0, "#251d17", 1), (1, "#33291f", 1)]))
        ctx.paint()
        for _ in range(260):
            setc(ctx, rng.choice(["#46382b", "#17120e", "#5a4632", "#2a2118"]), rng.uniform(0.4, 0.9))
            oval(ctx, rng.uniform(R[3][0], R[2][0]), rng.uniform(R[0][1], R[2][1]), rng.uniform(1, 4), rng.uniform(0.6, 2))
            ctx.fill()
        setc(ctx, "#5c4b3a", 0.16)
        ctx.set_line_width(1.2)
        for i in range(7):
            fx = (i + 0.5 + rng.uniform(-0.3, 0.3)) / 7
            xa = R[0][0] + fx * (R[1][0] - R[0][0])
            xb = R[3][0] + fx * (R[2][0] - R[3][0])
            ctx.move_to(xa, R[0][1] + 4)
            ctx.line_to(xb, R[2][1] - 4)
            ctx.stroke()
        ctx.restore()
        # far cut face (the inside of the bank)
        setc(ctx, "#8e9fb2")
        poly(ctx, [(R[0][0] - 4, R[0][1] - 9), (R[1][0] + 4, R[1][1] - 9), R[1], R[0]])
        ctx.fill()
        for (x, y, rx, ry) in ((408, 844, 15, 6), (672, 844, 15, 6), (388, 934, 19, 8), (692, 934, 19, 8)):
            setc(ctx, "#4a3b2d", 0.8)
            oval(ctx, x, y + 1, rx * 1.5, ry * 1.6)
            ctx.fill()
            ctx.set_source(rgrad(x, y, 0, rx, [(0, "#000000", 1), (0.75, "#050302", 1), (1, "#140f0b", 1)]))
            oval(ctx, x, y, rx, ry)
            ctx.fill()
        # the path, from my feet to the rectangle
        ctx.set_source(vgrad(ctx, 0, 946, 0, H, [(0, "#8d8a83", 1), (1, "#a9a69f", 1)]))
        poly(ctx, [(508, 946), (572, 946), (700, H), (380, H)])
        ctx.fill()
        for s in (-1, 1):
            e0, e1 = (540 + s * 32, 946), (540 + s * 160, H)
            setc(ctx, "#a9b8c8")
            poly(ctx, [e0, e1, (e1[0] + s * 14, H - 60), (e0[0] + s * 2, 942)])
            ctx.fill()
            ctx.set_source(vgrad(ctx, 0, 940, 0, H, [(0, "#eef2f5", 1), (1, "#f4f7f9", 1)]))
            poly(ctx, [(e0[0] + s * 2, 942), (e1[0] + s * 14, H - 60), (e1[0] + s * 70, H - 48), (e0[0] + s * 8, 944)])
            ctx.fill()
        # my boot prints down the middle
        for i in range(12):
            f = (i / 12) ** 1.3
            yy = 960 + f * (H - 1000)
            sc_ = 0.15 + f * 0.9
            xx = 540 + (10 if i % 2 else -10) * sc_ * 3
            setc(ctx, "#6e6b65", 0.8)
            oval(ctx, xx, yy, 14 * sc_, 30 * sc_ * 0.5)
            ctx.fill()

    def dynamic(self, ctx, t):
        for (x0, y0, r, v, dx, ph) in self.flakes:
            y = (y0 + v * t) % 1990 - 35
            x = x0 + dx * t + 18 * math.sin(t * 0.7 + ph)
            setc(ctx, "#ffffff", 0.8)
            ctx.arc(x, y, r, 0, TAU)
            ctx.fill()
            setc(ctx, "#8593a3", 0.25)
            ctx.set_line_width(0.8)
            ctx.arc(x, y, r, 0, TAU)
            ctx.stroke()


class BedLift(Scene):
    """Lying in bed in the dark, looking past the footboard at the window. Outside, snow falls on
    the wide path to the woods, and the bent thing scrapes its way closer. The scraping stops; the
    lower sash slides up; long fingers hook the sill, then the footboard posts, and the room drops
    away as the bed lifts."""
    has_dynamic = True
    fog = 0.15
    push = 0.0
    vignette = 0.9
    WIN = (300, 400, 780, 940)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        n = len(self.tm["lines"])
        self.ts = [self.line_start(i) if i < n else 1e9 for i in range(5)]
        self.t_open = self.word_time("open", line=3 if n > 3 else None, default=self.ts[3] + 1.5)
        self.t_lift = self.word_time("lift", line=4 if n > 4 else None, default=self.ts[4] + 2.0)
        r = self.rng
        self.flakes = [(r.uniform(300, 780), r.uniform(380, 980), r.uniform(1.0, 3.2), r.uniform(40, 110),
                        r.uniform(-20, 10), r.uniform(0, TAU)) for _ in range(90)]
        self.inside = [(r.uniform(0, 1), r.uniform(0, 1), r.uniform(1.5, 4), r.uniform(0.6, 1.4)) for _ in range(40)]
        self.room = None
        self.bed = None
        self.out = None

    def camera(self, t):
        z = 1.0 + 0.05 * smooth(t / max(self.ts[3], 1.0))
        return z, 0.5, 0.5

    def _surf(self):
        s = cairo.ImageSurface(cairo.FORMAT_ARGB32, self.W, self.H)
        return s, cairo.Context(s)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        x0, y0, x1, y1 = self.WIN
        # outside view
        so, c = self._surf()
        c.set_source(vgrad(c, 0, y0, 0, 708, [(0, "#0c1320", 1), (1, "#1f2a3c", 1)]))
        c.rectangle(x0 - 40, y0 - 40, x1 - x0 + 80, 720 - y0 + 40)
        c.fill()
        for _ in range(14):
            snowy_conifer(c, rng.uniform(x0 - 30, x1 + 30), 712, rng.uniform(50, 130), "#070a10", "#4a586e", 1.0, 0.5)
        c.set_source(vgrad(c, 0, 706, 0, y1 + 40, [(0, "#435066", 1), (1, "#73839c", 1)]))
        c.rectangle(x0 - 40, 708, x1 - x0 + 80, y1 + 40 - 708)
        c.fill()
        # the path from my window to the woods, wide enough for a bed
        setc(c, "#262d3a")
        poly(c, [(531, 712), (549, 712), (730, y1 + 40), (350, y1 + 40)])
        c.fill()
        for s in (-1, 1):
            setc(c, "#9aa9bf", 0.8)
            c.set_line_width(3)
            c.move_to(540 + s * 9, 712)
            c.line_to(540 + s * 190, y1 + 40)
            c.stroke()
        self.out = so
        # the room, with a hole for the window
        sr, c = self._surf()
        c.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
        c.set_source(vgrad(c, 0, 0, 0, 1300, [(0, "#06080c", 1), (0.6, "#0c1017", 1), (1, "#0a0d12", 1)]))
        c.rectangle(-200, -300, W + 400, 1620)
        c.rectangle(x0, y0, x1 - x0, y1 - y0)
        c.fill()
        c.set_fill_rule(cairo.FILL_RULE_WINDING)
        c.set_source(rgrad(540, 680, 0, 700, [(0, "#2b3a52", 0.35), (1, "#2b3a52", 0)]))
        c.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
        c.rectangle(-200, -300, W + 400, 1620)
        c.rectangle(x0, y0, x1 - x0, y1 - y0)
        c.fill()
        c.set_fill_rule(cairo.FILL_RULE_WINDING)
        setc(c, "#1a202b")
        for (rx, ry, rw, rh) in ((x0 - 34, y0 - 34, x1 - x0 + 68, 34), (x0 - 34, y0, 34, y1 - y0), (x1, y0, 34, y1 - y0)):
            c.rectangle(rx, ry, rw, rh)
        c.fill()
        setc(c, "#2a3342")
        c.rectangle(x0 - 50, y1, x1 - x0 + 100, 26)
        c.fill()
        setc(c, "#3c4a60", 0.6)
        c.rectangle(x0 - 50, y1, x1 - x0 + 100, 3)
        c.fill()
        # floor and the patch of window light on it
        c.set_source(vgrad(c, 0, 1240, 0, 1700, [(0, "#0d1016", 1), (1, "#07080b", 1)]))
        c.rectangle(-200, 1240, W + 400, 700)
        c.fill()
        setc(c, "#03040a", 0.9)
        c.rectangle(-200, 1236, W + 400, 8)
        c.fill()
        c.set_source(vgrad(c, 0, 1250, 0, 1420, [(0, "#3a4a64", 0.35), (1, "#3a4a64", 0.05)]))
        poly(c, [(400, 1250), (680, 1250), (760, 1420), (330, 1420)])
        c.fill()
        setc(c, "#05070a")
        c.rectangle(-200, 380, 140, 900)
        c.fill()
        self.room = sr
        # the bed: footboard posts, board, the blanket over my legs
        sb, c = self._surf()
        for px in (96, 934):
            c.set_source(vgrad(c, px, 0, px + 50, 0, [(0, "#22190f", 1), (0.5, "#5e4934", 1), (1, "#1d150e", 1)]))
            c.rectangle(px, 1296, 50, 330)
            c.fill()
            c.set_source(rgrad(px + 25, 1290, 0, 34, [(0, "#85694f", 1), (1, "#33261a", 1)]))
            oval(c, px + 25, 1290, 30, 14)
            c.fill()
        c.set_source(vgrad(c, 0, 1340, 0, 1500, [(0, "#3a2c20", 1), (1, "#1a130d", 1)]))
        c.rectangle(146, 1340, 788, 150)
        c.fill()
        setc(c, "#6a5541", 0.6)
        c.rectangle(146, 1340, 788, 4)
        c.fill()
        c.set_source(vgrad(c, 0, 1440, 0, H, [(0, "#1b2230", 1), (1, "#0b0e14", 1)]))
        c.move_to(-20, H)
        c.line_to(-20, 1520)
        c.curve_to(200, 1440, 380, 1470, 470, 1500)
        c.curve_to(560, 1450, 700, 1430, 820, 1470)
        c.curve_to(920, 1500, 1040, 1460, 1100, 1480)
        c.line_to(1100, H)
        c.close_path()
        c.fill()
        setc(c, "#33405a", 0.45)
        c.set_line_width(3)
        for (a, b, cc, d) in (((300, 1600), (380, 1530), (450, 1560), (520, 1520)), ((620, 1640), (700, 1560), (780, 1580), (860, 1520)),
                              ((120, 1700), (260, 1640), (340, 1700), (420, 1650))):
            c.move_to(*a)
            c.curve_to(*b, *cc, *d)
            c.stroke()
        self.bed = sb
        setc(ctx, "#000000")
        ctx.rectangle(0, 0, W, H)
        ctx.fill()

    def fig_state(self, t):
        ts = self.ts
        if t < ts[1]:
            k = ramp(t, 0, ts[1])
            return 0.0 + 0.2 * k, True
        if t < ts[2]:
            return 0.2 + 0.4 * ramp(t, ts[1], ts[2]), True
        if t < ts[3]:
            return 0.6 + 0.4 * ramp(t, ts[2], ts[3] - 0.2), True
        return 1.0, False

    def dynamic(self, ctx, t):
        W, H = self.W, self.H
        x0, y0, x1, y1 = self.WIN
        lift = ramp(t, self.t_lift - 0.1, self.t_lift + 1.8)
        shake = (math.sin(t * 37) * 3 + math.sin(t * 23 + 1) * 2) * lift * (1 - 0.6 * lift)
        ctx.save()
        ctx.translate(540, 900)
        ctx.rotate(math.radians(-2.2 * lift))
        ctx.translate(-540 + shake, -900 + 150 * lift)
        setc(ctx, "#06080c")
        ctx.rectangle(-400, -500, W + 800, H + 900)
        ctx.fill()
        # outside
        ctx.save()
        ctx.rectangle(x0, y0, x1 - x0, y1 - y0)
        ctx.clip()
        ctx.set_source_surface(self.out, 0, 0)
        ctx.paint()
        d, scraping = self.fig_state(t)
        if t < self.ts[3] + 1.2:
            hh = 60 + d ** 1.6 * 420
            gy = 716 + d ** 1.3 * 250
            sink = ramp(t, self.ts[3] + 0.1, self.ts[3] + 1.2) * 260
            shoveler(ctx, 512 + 40 * d, gy + sink, hh, "fold", t, face=1, col="#030406", scrape=1.0 if scraping else 0.0)
        for (fx, fy, r, v, dx, ph) in self.flakes:
            y = (fy + v * t) % 620 + 360
            x = fx + dx * t + 8 * math.sin(t + ph)
            setc(ctx, "#cfd9e8", 0.75)
            ctx.arc(x, y, r, 0, TAU)
            ctx.fill()
        op = ramp(t, self.t_open - 0.2, self.t_open + 1.0)
        ctx.restore()
        # sashes: upper fixed, lower slides up in front of it
        mid = (y0 + y1) / 2
        ly = mid + (y0 - mid) * op
        for (sy, glass) in ((y0, True), (ly, True)):
            ctx.save()
            ctx.rectangle(x0, sy, x1 - x0, mid - y0)
            setc(ctx, "#18202c")
            ctx.set_line_width(22)
            ctx.stroke()
            setc(ctx, "#1e2633")
            ctx.rectangle(x0 + (x1 - x0) / 2 - 5, sy, 10, mid - y0)
            ctx.fill()
            ctx.set_source(vgrad(ctx, x0, sy, x1, sy + 200, [(0, "#8fa3c0", 0.10), (0.5, "#8fa3c0", 0.02), (1, "#8fa3c0", 0.08)]))
            ctx.rectangle(x0 + 11, sy + 11, x1 - x0 - 22, mid - y0 - 22)
            ctx.fill()
            ctx.restore()
        ctx.set_source_surface(self.room, 0, 0)
        ctx.paint()
        # hands hooked over the sill once it's open
        if op > 0.6:
            k = ramp(t, self.t_open + 0.5, self.t_open + 1.4)
            for hx, lean in ((452, -0.15), (628, 0.15)):
                yy = y1 + 2
                ctx.save()
                ctx.rectangle(0, 0, W, yy + 150 * k)
                ctx.clip()
                hooked_hand(ctx, hx, yy, 120, (hx - lean * 200, yy - 190), a=1.0, lean=lean)
                ctx.restore()
        # curtains, billowing once the window's open
        for s in (-1, 1):
            inner = x0 - 6 if s < 0 else x1 + 6
            outer = inner + s * 190
            sway = op * (55 + 30 * math.sin(t * 2.3 + s)) * (-s)
            setc(ctx, "#0f131b")
            ctx.move_to(outer, 372)
            ctx.line_to(inner, 372)
            ctx.curve_to(inner + sway * 0.3, 650, inner + sway, 880, inner + sway * 1.2 - s * 10, 1180)
            ctx.line_to(outer + s * 30, 1180)
            ctx.close_path()
            ctx.fill()
            setc(ctx, "#2d3a50", 0.4)
            ctx.set_line_width(3)
            ctx.move_to(inner, 372)
            ctx.curve_to(inner + sway * 0.3, 650, inner + sway, 880, inner + sway * 1.2 - s * 10, 1180)
            ctx.stroke()
            setc(ctx, "#05070a", 0.6)
            ctx.set_line_width(4)
            for j in (0.35, 0.65):
                xx = inner + (outer - inner) * j
                ctx.move_to(xx, 380)
                ctx.line_to(xx + s * 14 + sway * 0.4 * (1 - j), 1170)
                ctx.stroke()
        setc(ctx, "#141a24")
        ctx.rectangle(x0 - 220, 364, x1 - x0 + 440, 10)
        ctx.fill()
        if op > 0.3:
            for (u, v, r, sp) in self.inside:
                ph = (t * 0.35 * sp + u) % 1.0
                xx = 540 + (u - 0.5) * 420 + (u - 0.5) * ph * 700
                yy = mid + 100 + v * 120 + ph * 520
                setc(ctx, "#d9e2ee", 0.7 * (1 - ph) * (op - 0.3) / 0.7)
                ctx.arc(xx, yy, r * (1 + ph), 0, TAU)
                ctx.fill()
        ctx.restore()
        # the bed stays with me
        ctx.set_source_surface(self.bed, 0, 0)
        ctx.paint()
        g = ramp(t, self.ts[4] + 0.2, self.ts[4] + 1.4)
        if g > 0:
            for (px, side) in ((121, -1), (959, 1)):
                yy = 1286
                ctx.save()
                ctx.rectangle(0, 0, W, yy + 130 * g)
                ctx.clip()
                hooked_hand(ctx, px, yy, 96, (px + side * 150, 1200), col="#010101", a=1.0, lean=-0.25 * side)
                ctx.restore()


SCENES.update({
    "snow_drive": SnowDrive,
    "trail_cam": TrailCam,
    "bed_clearing": BedClearing,
    "bed_lift": BedLift,
})


# ================================================================ File 012: the trail logbook (desert canyon camping)
HAND = "TeX Gyre Chorus"


def hand_text(ctx, x, y, s, size, jitter=0.0, seed=0, col="#2b2a2e", a=1.0, family=HAND,
              italic=False, reveal=1.0, slant=0.0):
    """Handwriting-ish text drawn glyph by glyph. jitter 0 = neat, 1.5 = shaky copy.
    reveal 0..1 writes it left to right. Returns (width, x of the pen)."""
    rng = np.random.default_rng(seed)
    ctx.select_font_face(family, cairo.FONT_SLANT_ITALIC if italic else cairo.FONT_SLANT_NORMAL,
                         cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)
    shown = reveal * len(s)
    cx, pen = x, x
    for i, ch in enumerate(s):
        adv = extents(ctx, ch).x_advance
        dx, dy = rng.normal(0, jitter * size * 0.035), rng.normal(0, jitter * size * 0.07)
        rot = rng.normal(0, jitter * 0.11) + slant
        sc = 1 + rng.normal(0, jitter * 0.07)
        step = adv * (1 + rng.normal(0, jitter * 0.05))
        k = min(max(shown - i, 0.0), 1.0)
        if k > 0:
            ctx.save()
            if k < 1:
                ctx.rectangle(cx - 4, y - size * 1.4, step * k + 4, size * 2.2)
                ctx.clip()
            ctx.translate(cx + dx, y + dy)
            ctx.rotate(rot)
            ctx.scale(sc, sc)
            setc(ctx, col, a)
            ctx.move_to(0, 0)
            ctx.show_text(ch)
            ctx.restore()
            pen = cx + step * k
        cx += step
    return cx - x, pen


def blur_sprite(w, h, draw, sigma):
    """Draw with draw(ctx) on a w x h surface, gaussian-blur it, return a cairo surface."""
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    draw(cairo.Context(s))
    s.flush()
    arr = np.ndarray((h, s.get_stride() // 4, 4), np.uint8, s.get_data())[:, :w].copy()
    if sigma > 0:
        arr = cv2.GaussianBlur(arr, (0, 0), sigma)
    o = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    oa = np.ndarray((h, o.get_stride() // 4, 4), np.uint8, o.get_data())
    oa[:, :w] = arr
    o.mark_dirty()
    return o


def sandstone(ctx, pts, rng, top="#5c2f22", bot="#24120d", band_a=0.32, rim=None, y0=0, y1=1500):
    """Canyon wall: polygon filled with a dusk gradient, strata bands and varnish streaks."""
    ctx.save()
    poly(ctx, pts)
    ctx.clip()
    ctx.set_source(vgrad(ctx, 0, y0, 0, y1, [(0, top, 1), (1, bot, 1)]))
    ctx.paint()
    y = y0 + rng.uniform(0, 30)
    while y < y1:
        hband = rng.uniform(14, 60)
        col = "#7a4330" if rng.random() < 0.5 else "#1c0c08"
        ctx.move_to(-50, y)
        for x in range(-50, 1200, 60):
            ctx.line_to(x, y + math.sin(x * 0.011 + y) * 5 + rng.uniform(-3, 3))
        ctx.line_to(1200, y + hband)
        for x in range(1200, -60, -60):
            ctx.line_to(x, y + hband + math.sin(x * 0.013 + y * 0.7) * 5)
        ctx.close_path()
        setc(ctx, col, band_a * rng.uniform(0.35, 1.0))
        ctx.fill()
        y += hband + rng.uniform(4, 40)
    for _ in range(40):
        x = rng.uniform(-20, 1100)
        ys = rng.uniform(y0, y1 - 200)
        setc(ctx, "#0d0605", rng.uniform(0.08, 0.22))
        ctx.set_line_width(rng.uniform(3, 14))
        ctx.move_to(x, ys)
        ctx.curve_to(x + rng.uniform(-8, 8), ys + 80, x + rng.uniform(-8, 8), ys + 160, x + rng.uniform(-6, 6),
                     ys + rng.uniform(150, 420))
        ctx.stroke()
    ctx.restore()
    if rim:
        setc(ctx, rim[0], rim[1])
        ctx.set_line_width(rim[2])
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        ctx.move_to(*rim[3][0])
        for q in rim[3][1:]:
            ctx.line_to(*q)
        ctx.stroke()


def desert_shrub(ctx, x, y, s, col="#140d0a", a=1.0, rng=None):
    setc(ctx, col, a)
    for i in range(9):
        ang = math.pi + (i + 0.5) / 9 * math.pi
        rr = s * (0.6 + 0.4 * (rng.random() if rng is not None else 0.5))
        oval(ctx, x + math.cos(ang) * s * 0.55, y + math.sin(ang) * s * 0.45, rr * 0.42, rr * 0.32)
        ctx.fill()
    oval(ctx, x, y - s * 0.12, s * 0.7, s * 0.32)
    ctx.fill()


def dome_tent(ctx, cx, base, w, h, body="#24383a", fly="#1a2a2c", glow_a=0.0):
    if glow_a > 0:
        glow(ctx, cx, base - h * 0.4, w * 0.9, "#ffb766", glow_a * 0.35)
    ctx.move_to(cx - w / 2, base)
    ctx.curve_to(cx - w * 0.45, base - h * 0.9, cx - w * 0.15, base - h * 1.05, cx, base - h)
    ctx.curve_to(cx + w * 0.15, base - h * 1.05, cx + w * 0.45, base - h * 0.9, cx + w / 2, base)
    ctx.close_path()
    setc(ctx, body)
    ctx.fill()
    if glow_a > 0:
        ctx.save()
        ctx.move_to(cx - w / 2, base)
        ctx.curve_to(cx - w * 0.45, base - h * 0.9, cx - w * 0.15, base - h * 1.05, cx, base - h)
        ctx.curve_to(cx + w * 0.15, base - h * 1.05, cx + w * 0.45, base - h * 0.9, cx + w / 2, base)
        ctx.close_path()
        ctx.clip()
        ctx.set_source(rgrad(cx, base - h * 0.3, 0, w * 0.6, [(0, "#f0a95c", glow_a), (1, "#f0a95c", 0)]))
        ctx.paint()
        ctx.restore()
    setc(ctx, fly)
    ctx.set_line_width(5)
    for k in (-0.22, 0.22):
        ctx.move_to(cx - w / 2 + 6, base)
        ctx.curve_to(cx + k * w * 0.2, base - h * 1.2, cx + k * w, base - h * 0.9, cx + w / 2 - 6, base)
        ctx.stroke()
    # door seam
    setc(ctx, "#0a1112", 0.8)
    ctx.set_line_width(3)
    ctx.move_to(cx - w * 0.14, base)
    ctx.curve_to(cx - w * 0.12, base - h * 0.6, cx + w * 0.12, base - h * 0.6, cx + w * 0.14, base)
    ctx.stroke()
    for sx in (-1, 1):
        ctx.move_to(cx + sx * w / 2, base)
        ctx.line_to(cx + sx * (w / 2 + 26), base + 8)
        ctx.stroke()


def register_box(ctx, x, y, w, h, lit=1.0):
    """Steel trail-register box on a wooden post, lid open, logbook inside. (x, y) = top-left of box."""
    # post
    ctx.set_source(vgrad(ctx, x + w / 2 - 20, 0, x + w / 2 + 20, 0, [(0, "#2a1c13", 1), (0.5, "#3b291c", 1), (1, "#160e09", 1)]))
    ctx.rectangle(x + w / 2 - 20, y + h - 6, 40, 560)
    ctx.fill()
    # open lid, tilted back
    poly(ctx, [(x, y), (x + w, y), (x + w + 18, y - h * 0.78), (x + 14, y - h * 0.82)])
    ctx.set_source(vgrad(ctx, 0, y - h * 0.8, 0, y, [(0, "#4c544f", 1), (1, "#262b28", 1)]))
    ctx.fill()
    setc(ctx, "#8a948c", 0.35 * lit)
    ctx.set_line_width(3)
    ctx.move_to(x + 14, y - h * 0.82)
    ctx.line_to(x + w + 18, y - h * 0.78)
    ctx.stroke()
    # inside: the logbook
    poly(ctx, [(x + 10, y + 2), (x + w - 10, y + 2), (x + w - 22, y + 26), (x + 22, y + 26)])
    setc(ctx, "#0c0e0d")
    ctx.fill()
    poly(ctx, [(x + 26, y + 4), (x + w - 26, y + 4), (x + w - 34, y + 22), (x + 34, y + 22)])
    setc(ctx, "#cdbf9d", 0.85 * lit)
    ctx.fill()
    setc(ctx, "#6d624c", 0.6)
    ctx.set_line_width(1.5)
    ctx.move_to(x + w / 2, y + 4)
    ctx.line_to(x + w / 2, y + 22)
    ctx.stroke()
    # box body
    ctx.set_source(vgrad(ctx, 0, y, 0, y + h, [(0, "#3e4641", 1), (1, "#1b1f1c", 1)]))
    ctx.rectangle(x, y + 22, w, h - 22)
    ctx.fill()
    setc(ctx, "#a7b0a6", 0.25 * lit)
    ctx.rectangle(x, y + 22, w, 3)
    ctx.fill()
    ui_font(ctx, h * 0.15, True)
    text_at(ctx, x + w / 2, y + h * 0.55, "TRAIL REGISTER", "#d9d3c2", 0.55 * lit, align="center")
    ui_font(ctx, h * 0.11)
    text_at(ctx, x + w / 2, y + h * 0.78, "PLEASE SIGN IN", "#d9d3c2", 0.4 * lit, align="center")
    # pencil on its string
    setc(ctx, "#cfc7b0", 0.5)
    ctx.set_line_width(1.5)
    ctx.move_to(x + w - 12, y + 30)
    ctx.curve_to(x + w + 10, y + h * 0.7, x + w - 4, y + h * 1.1, x + w + 6, y + h * 1.25)
    ctx.stroke()
    setc(ctx, "#c99a2e", 0.8)
    ctx.set_line_width(6)
    ctx.move_to(x + w + 6, y + h * 1.25)
    ctx.line_to(x + w + 2, y + h * 1.25 + 44)
    ctx.stroke()


class CanyonCamp(Scene):
    """Dusk at camp one, deep in a red-rock canyon: layered walls, the last light on the rims,
    first stars, my tent, and the steel trail-register box on its post beside the trail."""
    has_dynamic = True
    fog = 0.2
    grain = 0.9
    vignette = 0.8
    BOX = (590, 930, 250, 160)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        r = self.rng
        self.stars = [(r.uniform(150, 950), r.uniform(20, 760), r.uniform(0.8, 2.4), r.uniform(0, TAU),
                       r.uniform(0.6, 2.2)) for _ in range(120)]
        self.dust = [(r.uniform(0, 1080), r.uniform(900, 1700), r.uniform(1, 2.6), r.uniform(8, 30), r.uniform(0, TAU))
                     for _ in range(50)]
        self.mask = None

    def camera(self, t):
        bx, by, bw, bh = self.BOX
        return cam_keys(t, [(0.0, 1.0, 0.5, 0.5), (self.dur, 1.2, (bx + bw / 2) / 1080, 0.52)])

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 0, 0, 1000, [(0, "#0c0b1c", 1), (0.45, "#2a1b36", 1), (0.75, "#6a3346", 1),
                                                  (0.92, "#c2643c", 1), (1, "#e08a4c", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        # far canyon through the gap
        far = [(300, 1000), (330, 830), (420, 800), (440, 760), (520, 770), (560, 720), (640, 730), (660, 790),
               (760, 800), (790, 860), (820, 1000)]
        setc(ctx, "#5b3247")
        poly(ctx, far + [(820, 1200), (300, 1200)])
        ctx.fill()
        setc(ctx, "#f0a062", 0.5)
        ctx.set_line_width(3)
        ctx.move_to(*far[0])
        for q in far[1:]:
            ctx.line_to(*q)
        ctx.stroke()
        ctx.set_source(vgrad(ctx, 0, 850, 0, 1150, [(0, "#d98a5a", 0.0), (1, "#c97a52", 0.45)]))
        ctx.rectangle(0, 850, W, 300)
        ctx.fill()
        setc(ctx, "#3d2232")
        poly(ctx, [(330, 1130), (380, 980), (470, 950), (520, 990), (600, 960), (700, 985), (760, 940), (820, 1130)])
        ctx.fill()
        # canyon walls
        left = [(-20, 1520), (-20, 190), (110, 205), (160, 300), (250, 318), (280, 430), (335, 455), (350, 610),
                (405, 650), (420, 820), (470, 870), (480, 1010), (455, 1150)]
        right = [(1100, 1500), (1100, 150), (975, 165), (940, 290), (880, 305), (850, 470), (780, 505), (765, 690),
                 (720, 735), (705, 920), (660, 965), (655, 1080), (690, 1150)]
        sandstone(ctx, left, rng, top="#6a3426", bot="#1e0e0a", y0=150, y1=1500,
                  rim=("#f2a05c", 0.75, 4, left[1:8]))
        sandstone(ctx, right, rng, top="#5e2e22", bot="#1a0c08", y0=130, y1=1500,
                  rim=("#f2a05c", 0.6, 4, right[1:8]))
        # canyon floor
        ctx.set_source(vgrad(ctx, 0, 1120, 0, H, [(0, "#4a2f24", 1), (0.35, "#34211a", 1), (1, "#140c09", 1)]))
        poly(ctx, [(455, 1150), (690, 1150), (1100, 1500), (1100, H), (-20, H), (-20, 1520)])
        ctx.fill()
        # wash / trail
        ctx.move_to(560, 1150)
        ctx.curve_to(600, 1250, 460, 1330, 520, 1450)
        ctx.curve_to(590, 1600, 400, 1760, 470, H + 20)
        ctx.line_to(760, H + 20)
        ctx.curve_to(700, 1760, 820, 1600, 700, 1450)
        ctx.curve_to(640, 1340, 650, 1250, 600, 1150)
        ctx.close_path()
        setc(ctx, "#6f4b37", 0.55)
        ctx.fill()
        for _ in range(160):
            x, y = rng.uniform(-20, 1100), rng.uniform(1170, H)
            k = (y - 1150) / 770
            setc(ctx, "#0e0806", rng.uniform(0.3, 0.8))
            oval(ctx, x, y, rng.uniform(2, 9) * (0.5 + k * 2), rng.uniform(1, 4) * (0.5 + k * 2))
            ctx.fill()
        for (x, y, s) in ((120, 1560, 70), (930, 1620, 90), (380, 1290, 30), (770, 1270, 34), (60, 1800, 120),
                          (1020, 1860, 130), (300, 1700, 60), (860, 1390, 44)):
            desert_shrub(ctx, x, y, s, rng=rng)
        for (x, y, s) in ((200, 1420, 60), (980, 1440, 80), (640, 1860, 110)):
            setc(ctx, "#120a07")
            poly(ctx, [(x - s, y), (x - s * 0.6, y - s * 0.55), (x + s * 0.2, y - s * 0.7), (x + s, y - s * 0.2), (x + s * 0.9, y)])
            ctx.fill()
        dome_tent(ctx, 250, 1345, 300, 175, glow_a=0.55)
        bx, by, bw, bh = self.BOX
        register_box(ctx, bx, by, bw, bh)
        setc(ctx, "#000000", 0.45)
        oval(ctx, bx + bw / 2 + 30, by + bh + 548, 90, 14)
        ctx.fill()

    def dynamic(self, ctx, t):
        for (x, y, r, ph, sp) in self.stars:
            if 160 < x < 940 and y < 700 and not (x < 250 and y > 200) and not (x > 880 and y > 150):
                a = 0.35 + 0.35 * math.sin(t * sp + ph)
                if y > 500:
                    a *= 0.4
                setc(ctx, "#f4efe6", max(a, 0.05))
                ctx.arc(x, y, r, 0, TAU)
                ctx.fill()
        for (x, y, r, sp, ph) in self.dust:
            xx = (x + t * sp) % 1100
            setc(ctx, "#e7b98c", 0.12 + 0.08 * math.sin(t + ph))
            ctx.arc(xx, y + 6 * math.sin(t * 0.7 + ph), r, 0, TAU)
            ctx.fill()


class TrailLogbook(Scene):
    """Close on the open trail-register logbook. mode 'first': night, headlamp on the page,
    old entries from other hikers, then an entry signed with my name dated yesterday in a shaky
    copy of my handwriting; I write my own entry under it. mode 'last': grey dawn at the last
    camp, practice signatures getting better along the bottom, the perfect fresh entry; then I
    climb to the rim and hold up my phone: one bar, a text from Mom."""
    has_dynamic = True
    fog = 0.08
    grain = 0.8
    vignette = 0.85
    ANG = -3.0
    PAGE = (150, 280, 900, 1500)
    ROW0, ROWH = 440, 74

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.mode = self.p.get("mode", "first")
        n = len(self.tm["lines"])
        self.ts = [self.line_start(i) if i < n else 1e9 for i in range(7)]
        self.te = [self.tm["lines"][i]["end"] if i < n else 1e9 for i in range(7)]
        self.page = None
        self.rim = None
        if self.mode == "first":
            self.entries = [
                ("9/27", "R. & T. Alvarez", "Camp 1", ["Gorgeous stars. Coyotes at 2 am."], 0.7, "#2f3550", "Gelasio", True, -9),
                ("10/04", "Sam K.", "Camp 1", ["Windy! Bring extra stakes."], 0.9, "#34312d", "Comic Relief", False, -9),
                ("10/13", "Leah C.", "Camp 1", ["Cold night, footsteps circling", "my tent until dawn."], 0.95, "#3b3834", HAND, False, -9),
                ("10/14", "Leah C.", "Camp 1", ["Day one! Starting the loop."], 0.22, "#27252a", HAND, False, self.ts[1] + 0.1),
            ]
        else:
            self.entries = [
                ("10/11", "M. Osei", "Camp 5", ["Last night out. Sad to leave!"], 0.8, "#2f3550", "Gelasio", True, -9),
                ("10/18", "Leah C.", "Camp 5", ["Lay down next to her tent.", "Same shape as her."], 0.35, "#34312e", HAND, False, -9),
                ("10/19", "Leah C.", "Camp 5", ["Hiking out ahead of her.", "Her car keys are in the left pocket."], 0.0, "#151417", HAND, False, -9),
            ]

    # -- page drawing
    def row_y(self, i):
        return self.ROW0 + i * self.ROWH

    def draw_page(self, c, dawn):
        x0, y0, x1, y1 = self.PAGE
        paper = ("#d9ccac", "#bfae88") if not dawn else ("#c8c6bd", "#a9a79f")
        c.set_source(vgrad(c, 0, y0, 0, y1, [(0, paper[0], 1), (1, paper[1], 1)]))
        c.rectangle(x0, y0, x1 - x0 + 200, y1 - y0)
        c.fill()
        # gutter shadow and the left page edge
        c.set_source(vgrad(c, x0 - 120, 0, x0 + 80, 0, [(0, "#000000", 0.0), (0.55, "#000000", 0.55), (1, "#000000", 0.0)]))
        c.rectangle(x0 - 120, y0, 200, y1 - y0)
        c.fill()
        c.set_source(vgrad(c, 0, y0, 0, y1, [(0, paper[0], 1), (1, paper[1], 1)]))
        c.rectangle(-300, y0, x0 - 60 + 300, y1 - y0)
        c.fill()
        setc(c, "#000000", 0.35)
        c.rectangle(x0 - 64, y0, 10, y1 - y0)
        c.fill()
        # ruling
        setc(c, "#6f87a3", 0.45)
        c.set_line_width(2)
        for i in range(-1, 14):
            y = self.row_y(i) + 14
            c.move_to(-300, y)
            c.line_to(x1 + 200, y)
            c.stroke()
        setc(c, "#b5564c", 0.5)
        for xv in (x0 + 140, x0 + 450, x0 + 610):
            c.move_to(xv, y0 + 60)
            c.line_to(xv, y1)
            c.stroke()
        ui_font(c, 24, True)
        for xv, lab in ((x0 + 30, "DATE"), (x0 + 160, "NAME"), (x0 + 470, "CAMP"), (x0 + 630, "NOTES")):
            text_at(c, xv, self.row_y(-1) - 4, lab, "#5b5448", 0.8)
        # old entries on the left page, mostly cut off
        lrng = np.random.default_rng(7)
        for i in range(9):
            hand_text(c, x0 - 330, self.row_y(i), ["Great hike", "cold", "2 of us", "Ravens!", "hot day", "water low", "",
                                                    "flash flood?", "beautiful"][i], 40, 0.7, 50 + i, "#3c3a40", 0.8)
        # paper texture
        prng = np.random.default_rng(3)
        for _ in range(900):
            setc(c, "#5a4d36", prng.uniform(0.02, 0.07))
            c.arc(prng.uniform(-300, 1300), prng.uniform(y0, y1), prng.uniform(0.6, 2.5), 0, TAU)
            c.fill()
        setc(c, "#000000", 0.6)
        c.rectangle(-300, y1, 2000, 800)
        c.fill()

    def entry_row(self, i):
        return sum(1 + len(e[3]) for e in self.entries[:i])

    def draw_entry(self, c, i, e, rev=1.0):
        date, name, camp, notes, jit, col, fam, ital, t0 = e
        x0 = self.PAGE[0]
        seed = 100 + i * 13 + (0 if self.mode == "first" else 500)
        y = self.row_y(self.entry_row(i))
        big = 54 if fam == HAND else 36
        parts = [(x0 + 24, date), (x0 + 160, name), (x0 + 470, camp)]
        pen = None
        tot = sum(len(p[1]) for p in parts) + sum(len(n) for n in notes)
        done = rev * tot
        for k, (xx, s) in enumerate(parts):
            if not s:
                continue
            r = min(max(done / max(len(s), 1), 0.0), 1.0)
            done -= len(s)
            _, p = hand_text(c, xx, y, s, big if k == 1 else big * 0.8, jit, seed + k, col, 0.92, fam, ital, r)
            if 0 < r < 1:
                pen = (p, y)
        for j, note in enumerate(notes):
            r = min(max(done / len(note), 0.0), 1.0)
            done -= len(note)
            ny = y + self.ROWH * (j + 1)
            _, p = hand_text(c, x0 + 160, ny, note, big * 0.86, jit, seed + 9 + j, col, 0.92, fam, ital, r)
            if 0 < r < 1:
                pen = (p, ny)
        return pen

    def practice(self, c):
        x0 = self.PAGE[0]
        for row in range(3):
            for k in range(4):
                jit = max(0.0, 2.2 - (row * 4 + k) * 0.2)
                hand_text(c, x0 + 10 + k * 225, 1290 + row * 64, "Leah C.", 50, jit, 900 + row * 10 + k, "#2d2b2e", 0.85)

    def static(self, ctx):
        W, H = self.W, self.H
        dawn = self.mode == "last"
        fill_bg(ctx, W, H, "#050505" if not dawn else "#11151a")
        s = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        c = cairo.Context(s)
        c.translate(540, 900)
        c.rotate(math.radians(self.ANG))
        c.translate(-540, -900)
        self.draw_page(c, dawn)
        for i, e in enumerate(self.entries):
            if e[-1] < 0:
                self.draw_entry(c, i, e)
        if dawn:
            self.practice(c)
        self.page = s
        if dawn:
            self.rim = self.draw_rim()

    def draw_rim(self):
        W, H = self.W, self.H
        s = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        c = cairo.Context(s)
        c.set_source(vgrad(c, 0, 0, 0, 860, [(0, "#1c2740", 1), (0.6, "#6f6078", 1), (1, "#e3a57a", 1)]))
        c.rectangle(0, 0, W, H)
        c.fill()
        rng = np.random.default_rng(41)
        setc(c, "#4a3946")
        c.move_to(0, 860)
        for x in range(0, 1120, 40):
            c.line_to(x, 860 - (60 if 180 < x < 420 or 700 < x < 900 else 18) - rng.uniform(0, 10))
        c.line_to(W, 900)
        c.line_to(0, 900)
        c.close_path()
        c.fill()
        c.set_source(vgrad(c, 0, 850, 0, H, [(0, "#8a6450", 1), (0.5, "#5a3d2e", 1), (1, "#26180f", 1)]))
        c.rectangle(0, 856, W, H)
        c.fill()
        # bootprints leading away toward the horizon
        for i in range(16):
            k = i / 15
            y = 1880 - (1880 - 880) * (1 - (1 - k) ** 2.2)
            sc = 1.5 * (1 - k) ** 1.4 + 0.08
            x = 330 - (1 - k) * 170 + (26 if i % 2 else -26) * sc * 1.4
            setc(c, "#2a1a12", 0.75)
            oval(c, x, y, 26 * sc, 52 * sc)
            c.fill()
            oval(c, x, y + 70 * sc, 20 * sc, 26 * sc)
            c.fill()
            setc(c, "#9a735c", 0.35)
            for j in range(4):
                c.rectangle(x - 18 * sc, y - 30 * sc + j * 18 * sc, 36 * sc, 5 * sc)
                c.fill()
        return s

    def camera(self, t):
        ts = self.ts
        if self.mode == "first":
            keys = [(0.0, 1.0, 0.5, 0.5), (ts[0] + 2.2, 1.28, 0.52, 0.5), (ts[1], 1.28, 0.52, 0.5),
                    (ts[1] + 0.8, 1.18, 0.5, 0.52), (ts[2], 1.2, 0.5, 0.52), (ts[2] + 1.2, 1.55, 0.36, 0.5),
                    (ts[3], 1.55, 0.36, 0.5), (ts[3] + 1.2, 1.45, 0.52, 0.5), (self.dur, 1.5, 0.52, 0.5)]
        else:
            keys = [(0.0, 1.05, 0.5, 0.5), (ts[0] + 2.5, 1.3, 0.5, 0.44), (ts[1], 1.32, 0.52, 0.47),
                    (ts[1] + 1.5, 1.45, 0.56, 0.5), (ts[2], 1.5, 0.58, 0.51), (ts[3], 1.0, 0.5, 0.5),
                    (self.dur, 1.06, 0.5, 0.45)]
        return cam_keys(t, keys)

    def dynamic(self, ctx, t):
        W, H = self.W, self.H
        dawn = self.mode == "last"
        phone_k = ramp(t, self.ts[3] - 0.2, self.ts[3] + 0.9) if dawn else 0.0
        if phone_k < 1:
            ctx.set_source_surface(self.page, 0, 0)
            ctx.paint()
            ctx.save()
            ctx.translate(540, 900)
            ctx.rotate(math.radians(self.ANG))
            ctx.translate(-540, -900)
            for i, e in enumerate(self.entries):
                if e[-1] >= 0 and t >= e[-1]:
                    dur = 2.2 if not dawn else 1.5
                    rev = ramp(t, e[-1], e[-1] + dur) if not dawn else min(1.0, (t - e[-1]) / dur)
                    pen = self.draw_entry(ctx, i, e, rev)
                    if pen and not dawn:
                        self.pencil(ctx, pen[0], pen[1], t)
            if dawn:
                self.loose_pencil(ctx)
            ctx.restore()
            if not dawn:
                # headlamp pool
                lx = 560 + 60 * math.sin(t * 0.5) + 30 * math.sin(t * 1.3)
                ly = 800 + 40 * math.sin(t * 0.4 + 1)
                ctx.set_source(rgrad(lx, ly, 120, 900, [(0, "#000000", 0.0), (0.35, "#140900", 0.15),
                                                          (0.75, "#000000", 0.7), (1, "#000000", 0.92)]))
                ctx.rectangle(0, 0, W, H)
                ctx.fill()
                ctx.set_source(rgrad(lx, ly, 0, 600, [(0, "#ffcf8a", 0.12), (1, "#ffcf8a", 0)]))
                ctx.rectangle(0, 0, W, H)
                ctx.fill()
            else:
                ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#8fa4c0", 0.16), (1, "#0b0f16", 0.35)]))
                ctx.rectangle(0, 0, W, H)
                ctx.fill()
        if dawn and phone_k > 0:
            if phone_k < 1:
                setc(ctx, "#000000", phone_k)
                ctx.rectangle(0, 0, W, H)
                ctx.fill()
            ctx.set_source_surface(self.rim, 0, 0)
            ctx.paint_with_alpha(phone_k)
            self.phone(ctx, t, phone_k)

    def pencil(self, ctx, x, y, t):
        wob = 4 * math.sin(t * 24)
        ctx.save()
        ctx.translate(x, y + wob)
        ctx.rotate(math.radians(32))
        setc(ctx, "#1e1a14")
        poly(ctx, [(0, 0), (22, -8), (22, 8)])
        ctx.fill()
        setc(ctx, "#c8953a")
        ctx.rectangle(22, -9, 420, 18)
        ctx.fill()
        setc(ctx, "#e2c07a", 0.5)
        ctx.rectangle(22, -9, 420, 5)
        ctx.fill()
        setc(ctx, "#050403", 0.97)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        oval(ctx, 330, 80, 190, 125)
        ctx.fill()
        ctx.set_line_width(40)
        ctx.move_to(330, -6)
        ctx.line_to(86, -16)
        ctx.stroke()
        ctx.set_line_width(38)
        ctx.move_to(270, 70)
        ctx.line_to(104, 22)
        ctx.stroke()
        for (fx, fy, r) in ((190, 96, 30), (226, 132, 32), (278, 160, 34), (340, 182, 36)):
            ctx.arc(fx, fy, r, 0, TAU)
            ctx.fill()
        ctx.move_to(380, -40)
        ctx.line_to(900, 60)
        ctx.line_to(900, 500)
        ctx.line_to(330, 200)
        ctx.close_path()
        ctx.fill()
        ctx.restore()

    def loose_pencil(self, ctx):
        ctx.save()
        ctx.translate(690, 1080)
        ctx.rotate(math.radians(-14))
        setc(ctx, "#000000", 0.25)
        ctx.rectangle(6, 10, 330, 20)
        ctx.fill()
        setc(ctx, "#2a241c")
        poly(ctx, [(0, 8), (26, 0), (26, 16)])
        ctx.fill()
        setc(ctx, "#d9a441")
        ctx.rectangle(26, 0, 280, 16)
        ctx.fill()
        setc(ctx, "#9c8b6a")
        ctx.rectangle(306, 0, 14, 16)
        ctx.fill()
        setc(ctx, "#c9776b")
        ctx.rectangle(320, 0, 20, 16)
        ctx.fill()
        setc(ctx, "#d8d2c0", 0.6)
        ctx.set_line_width(1.6)
        ctx.move_to(334, 8)
        ctx.curve_to(420, 40, 380, 140, 520, 200)
        ctx.stroke()
        ctx.restore()

    def phone(self, ctx, t, k):
        W = self.W
        rise = (1 - k) * 900
        x, y, w, h = 270, 330 + rise, 540, 1120
        ctx.save()
        glow(ctx, x + w / 2, y + 380, 700, "#a9c4ff", 0.12 * k)
        rrect(ctx, x - 12, y - 12, w + 24, h + 24, 70)
        setc(ctx, "#121316")
        ctx.fill()
        rrect(ctx, x, y, w, h, 60)
        ctx.set_source(vgrad(ctx, 0, y, 0, y + h, [(0, "#1d2740", 1), (0.5, "#3a3150", 1), (1, "#1a1424", 1)]))
        ctx.fill()
        rrect(ctx, x + w / 2 - 70, y + 24, 140, 38, 19)
        setc(ctx, "#000000")
        ctx.fill()
        ui_font(ctx, 26, True)
        text_at(ctx, x + 60, y + 54, "6:52", "#f2f2f2")
        # one bar of four
        for i in range(4):
            setc(ctx, "#f2f2f2", 1.0 if i == 0 else 0.25)
            ctx.rectangle(x + w - 150 + i * 13, y + 56 - (i + 1) * 7, 9, (i + 1) * 7)
            ctx.fill()
        setc(ctx, "#f2f2f2", 0.9)
        rrect(ctx, x + w - 88, y + 36, 44, 22, 6)
        ctx.set_line_width(2.5)
        ctx.stroke()
        ctx.rectangle(x + w - 84, y + 40, 10, 14)
        ctx.fill()
        ui_font(ctx, 30)
        text_at(ctx, x + w / 2, y + 150, "Sunday, October 19", "#e8e8ee", 0.85, align="center")
        ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(150)
        text_at(ctx, x + w / 2, y + 310, "6:52", "#eef0f6", 0.95, align="center")
        nk = ramp(t, self.ts[4] - 0.1, self.ts[4] + 0.35)
        if nk > 0:
            full = t >= self.ts[5] - 0.1
            bx, by, bw = x + 28, y + 360 + (1 - nk) * -30, w - 56
            bh = 250 if full else 130
            rrect(ctx, bx, by, bw, bh, 30)
            setc(ctx, "#e9e9ee", 0.9 * nk)
            ctx.fill()
            rrect(ctx, bx + 24, by + 24, 56, 56, 14)
            setc(ctx, "#34c759", nk)
            ctx.fill()
            setc(ctx, "#ffffff", nk)
            oval(ctx, bx + 52, by + 50, 18, 14)
            ctx.fill()
            poly(ctx, [(bx + 44, by + 60), (bx + 40, by + 70), (bx + 54, by + 62)])
            ctx.fill()
            ui_font(ctx, 28, True)
            text_at(ctx, bx + 98, by + 48, "Mom", "#111111", nk)
            ui_font(ctx, 24)
            text_at(ctx, bx + bw - 24, by + 48, "now", "#6b6b70", nk, align="right")
            ui_font(ctx, 27)
            if not full:
                text_at(ctx, bx + 98, by + 88, "1 new message", "#333338", nk)
            else:
                msg = ["So glad you're home early,", "sweetheart. You seem so", "much calmer. \u2764"]
                for i, ln in enumerate(msg):
                    text_at(ctx, bx + 98, by + 90 + i * 38, ln, "#1c1c1f", nk)
        # the hand holding it
        setc(ctx, "#000000", 0.98)
        for i in range(3):
            oval(ctx, x - 4, y + 700 + i * 105, 30, 44)
            ctx.fill()
        # thumb along the right edge, palm cupping the bottom of the phone
        ctx.move_to(x + w + 6, y + 640)
        ctx.curve_to(x + w + 46, y + 640, x + w + 52, y + 700, x + w + 40, y + 780)
        ctx.curve_to(x + w + 30, y + 900, x + w + 70, y + 1000, x + w + 140, y + 1100)
        ctx.line_to(x + w + 190, y + 1700)
        ctx.line_to(x + w - 40, y + 1700)
        ctx.close_path()
        ctx.fill()
        ctx.move_to(x - 30, y + h - 160)
        ctx.curve_to(x + 40, y + h - 60, x + w - 80, y + h - 40, x + w + 60, y + h - 140)
        ctx.line_to(x + w + 120, y + h + 700)
        ctx.line_to(x - 120, y + h + 700)
        ctx.close_path()
        ctx.fill()
        ctx.restore()


class TentWall(Scene):
    """Inside my tent at night, lying down, looking at the moonlit side wall. A tall shadow walks
    past on the nylon, around and around, closer each lap. Then it stops, and a face presses into
    the fabric right beside mine, breathing."""
    has_dynamic = True
    fog = 0.12
    grain = 1.0
    vignette = 0.9
    FACE = (770, 820)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        n = len(self.tm["lines"])
        self.ts = [self.line_start(i) if i < n else 1e9 for i in range(5)]
        self.t_face = self.word_time("is", line=3 if n > 3 else None, default=self.ts[3] + 1.0) - 0.05
        last = self.ts[3] - 0.4
        self.passes = []
        t0, k = 0.2, 0
        while t0 < min(last - 5.5, self.ts[2] + 0.5) and k < 4:
            d = 3.3 - 0.35 * k
            self.passes.append((t0, d, 0.82 + 0.12 * k, 0.5 + 0.08 * k))
            t0 += d + 0.5
            k += 1
        self.t_arrive = t0 - 0.2
        self.sprites = {}
        self.wall = None

    def camera(self, t):
        jolt = 0.06 * ramp(t, self.t_face, self.t_face + 0.12)
        return cam_keys(t, [(0.0, 1.0, 0.5, 0.5), (self.t_face, 1.08, 0.56, 0.48), (self.dur, 1.12, 0.62, 0.46)])[0] + jolt, \
            *cam_keys(t, [(0.0, 1.0, 0.5, 0.5), (self.t_face, 1.08, 0.56, 0.48), (self.dur, 1.12, 0.62, 0.46)])[1:]

    def wall_path(self, c):
        c.move_to(-40, 1500)
        c.curve_to(-20, 700, 160, 240, 540, 210)
        c.curve_to(920, 240, 1100, 700, 1120, 1500)
        c.close_path()

    def shadow_sprite(self, sigma):
        def draw(c):
            figure(c, 260, 60, 620, "#000000", 1.0, thin=0.8, neck=0.05,
                   arms=[{"side": -1, "a1": 6, "a2": 4, "l1": 0.42, "l2": 0.42, "w": 0.05},
                         {"side": 1, "a1": 8, "a2": 2, "l1": 0.42, "l2": 0.42, "w": 0.05}])
            c.set_line_width(38)
            c.set_line_cap(cairo.LINE_CAP_ROUND)
            for dx in (-40, 40):
                c.move_to(260 + dx * 0.6, 60 + 620 * 1.35)
                c.line_to(260 + dx, 60 + 620 * 2.0)
                c.stroke()
        return blur_sprite(520, 1400, draw, sigma)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        fill_bg(ctx, W, H, "#020305")
        s = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        c = cairo.Context(s)
        self.wall_path(c)
        c.set_source(rgrad(700, 520, 60, 1100, [(0, "#7d8fa8", 1), (0.45, "#4a5a72", 1), (1, "#18202c", 1)]))
        c.fill()
        c.save()
        self.wall_path(c)
        c.clip()
        # nylon ripstop texture and seams
        setc(c, "#ffffff", 0.025)
        c.set_line_width(1)
        for y in range(200, 1500, 14):
            c.move_to(-40, y)
            c.line_to(1120, y + 6)
            c.stroke()
        for x in range(-40, 1120, 14):
            c.move_to(x, 200)
            c.line_to(x + 4, 1500)
            c.stroke()
        setc(c, "#0c1118", 0.55)
        c.set_line_width(7)
        for (a, b) in ((180, 330), (540, 540), (900, 750)):
            c.move_to(a, 240)
            c.curve_to(a + (b - a) * 0.3, 700, b, 1100, b + (b - 540) * 0.3, 1520)
            c.stroke()
        # pole sleeves
        setc(c, "#05070b", 0.85)
        c.set_line_width(22)
        c.move_to(-40, 1300)
        c.curve_to(60, 600, 300, 330, 540, 300)
        c.curve_to(800, 330, 1020, 600, 1120, 1300)
        c.stroke()
        # folds, lighter ridges
        for _ in range(16):
            x, y = rng.uniform(0, 1080), rng.uniform(500, 1400)
            setc(c, "#c7d3e3", rng.uniform(0.03, 0.08))
            c.set_line_width(rng.uniform(10, 30))
            c.move_to(x, y)
            c.curve_to(x + 40, y + 120, x - 30, y + 200, x + rng.uniform(-40, 40), y + 320)
            c.stroke()
        c.restore()
        # mesh pocket and zipper on the far panel
        setc(c, "#0b0f15", 0.7)
        c.set_line_width(4)
        c.move_to(300, 1480)
        c.curve_to(300, 900, 780, 900, 780, 1480)
        c.stroke()
        setc(c, "#9aa7b8", 0.35)
        c.set_line_width(2)
        c.move_to(306, 1480)
        c.curve_to(306, 908, 774, 908, 774, 1480)
        c.stroke()
        setc(c, "#0b0f15", 0.9)
        rrect(c, 700, 1000, 18, 44, 6)
        c.fill()
        # floor, sleeping bag, gear
        c.set_source(vgrad(c, 0, 1450, 0, H, [(0, "#10161f", 1), (1, "#030406", 1)]))
        c.move_to(-40, 1500)
        c.curve_to(300, 1440, 800, 1440, 1120, 1500)
        c.line_to(1120, H)
        c.line_to(-40, H)
        c.close_path()
        c.fill()
        setc(c, "#05070b")
        c.move_to(-60, 1700)
        c.curve_to(200, 1560, 500, 1620, 760, 1590)
        c.curve_to(980, 1570, 1100, 1660, 1140, 1760)
        c.line_to(1140, H + 10)
        c.line_to(-60, H + 10)
        c.close_path()
        c.fill()
        setc(c, "#2a3647", 0.35)
        c.set_line_width(5)
        for k in range(5):
            c.move_to(80 + k * 200, 1640 + (k % 2) * 30)
            c.curve_to(120 + k * 200, 1720, 90 + k * 200, 1800, 130 + k * 200, 1920)
            c.stroke()
        setc(c, "#0a0e14")
        rrect(c, 880, 1380, 70, 150, 18)
        c.fill()
        setc(c, "#6e8098", 0.25)
        c.rectangle(890, 1400, 8, 110)
        c.fill()
        self.wall = s
        for sg in (16, 11, 7, 5):
            self.sprites[sg] = self.shadow_sprite(sg)

    def dynamic(self, ctx, t):
        ctx.set_source_surface(self.wall, 0, 0)
        ctx.paint()
        ctx.save()
        self.wall_path(ctx)
        ctx.clip()
        for i, (t0, d, sc, a) in enumerate(self.passes):
            if t0 <= t <= t0 + d:
                k = (t - t0) / d
                sg = (16, 11, 7, 5)[min(i, 3)]
                x = -300 + k * 1700
                bob = 10 * math.sin(k * 14)
                ctx.save()
                ctx.translate(x, 250 - (sc - 0.82) * 500 + bob)
                ctx.scale(sc, sc)
                ctx.set_source_surface(self.sprites[sg], -260, 0)
                ctx.paint_with_alpha(a * smooth(min(k, 1 - k) * 6))
                ctx.restore()
        if t >= self.t_arrive:
            # last lap: it stops right outside, beside my face, and leans down toward it
            sc = 1.35
            k1 = ramp(t, self.t_arrive, self.t_arrive + 2.2)
            k2 = ramp(t, self.t_arrive + 2.2, self.t_face)
            x = -300 + (self.FACE[0] + 300) * k1
            ty = (250 - (sc - 0.82) * 500) + (self.FACE[1] - 125 * sc + 15 - (250 - (sc - 0.82) * 500)) * k2
            a = (0.62 + 0.18 * k2) * (1 - 0.45 * ramp(t, self.t_face, self.t_face + 0.3))
            ctx.save()
            ctx.translate(x, ty)
            ctx.scale(sc, sc)
            ctx.set_source_surface(self.sprites[5], -260, 0)
            ctx.paint_with_alpha(a)
            ctx.restore()
        if t >= self.t_face:
            self.face(ctx, t - self.t_face)
        ctx.restore()

    def face_sprite(self):
        def draw(c):
            cx, cy = 300, 340
            for i in range(16):
                ang = i / 16 * TAU + 0.2
                L = 300 + 60 * math.sin(i * 2.3)
                setc(c, "#c3d0e2", 0.22)
                c.set_line_width(7)
                c.move_to(cx + math.cos(ang) * 125, cy + math.sin(ang) * 160)
                c.line_to(cx + math.cos(ang) * L, cy + math.sin(ang) * (L + 40))
                c.stroke()
            c.set_source(rgrad(cx, cy, 120, 260, [(0, "#000000", 0), (0.55, "#04070b", 0.6), (1, "#000000", 0)]))
            oval(c, cx, cy, 260, 300)
            c.fill()
            c.set_source(rgrad(cx - 10, cy - 20, 10, 180, [(0, "#d3deea", 0.9), (0.7, "#8797ad", 0.6), (1, "#3a4556", 0)]))
            oval(c, cx, cy, 140, 185)
            c.fill()
            setc(c, "#eaf0f7", 0.5)
            oval(c, cx, cy - 120, 90, 42)
            c.fill()
            for sx in (-1, 1):
                setc(c, "#141b27", 0.75)
                oval(c, cx + sx * 46, cy - 38, 36, 26)
                c.fill()
                setc(c, "#e1e8f2", 0.4)
                oval(c, cx + sx * 62, cy + 20, 30, 18)
                c.fill()
            setc(c, "#f4f7fb", 0.55)
            poly(c, [(cx - 8, cy - 50), (cx + 8, cy - 50), (cx + 16, cy + 40), (cx - 16, cy + 40)])
            c.fill()
            oval(c, cx, cy + 44, 20, 16)
            c.fill()
            setc(c, "#0d131c", 0.6)
            oval(c, cx, cy + 66, 30, 9)
            c.fill()
            setc(c, "#dde5ef", 0.45)
            oval(c, cx, cy + 165, 52, 22)
            c.fill()
        return blur_sprite(600, 700, draw, 7)

    def face(self, ctx, u):
        fx, fy = self.FACE
        if "face" not in self.sprites:
            self.sprites["face"] = self.face_sprite()
        br = 0.5 + 0.5 * math.sin(u * 3.6)
        k = smooth(min(u / 0.18, 1.0))
        sc = (0.88 + 0.12 * k) * (1 + 0.03 * br)
        ctx.set_source(rgrad(fx + 40, fy + 250, 80, 640, [(0, "#000000", 0.5 * k), (1, "#000000", 0)]))
        ctx.rectangle(0, 0, 1080, 1920)
        ctx.fill()
        ctx.save()
        ctx.translate(fx, fy)
        ctx.scale(sc, sc)
        ctx.set_source_surface(self.sprites["face"], -300, -340)
        ctx.paint_with_alpha(k)
        # the open mouth pulling the nylon in and out
        ctx.set_source(rgrad(0, 115, 0, 40 + 16 * br, [(0, "#05080d", (0.75 + 0.2 * br) * k), (1, "#05080d", 0)]))
        oval(ctx, 0, 115, 44 + 16 * br, 30 + 20 * br)
        ctx.fill()
        ctx.restore()


SCENES.update({
    "canyon_camp": CanyonCamp,
    "trail_logbook": TrailLogbook,
    "tent_wall": TentWall,
})


# ================================================================ File 012: the storm on the radar that breathes
BREATH_P = 4.4          # seconds per breath, shared by the sky shape and the radar cell


def breath(t):
    """0..1, slow and even: in, out."""
    return 0.5 - 0.5 * math.cos(TAU * t / BREATH_P)


SKY_STOPS = [(0, "#020308"), (0.5, "#050914"), (0.82, "#0b1220"), (1, "#161e2c")]


def sky_grad(ctx, y0, y1, dark=1.0):
    return vgrad(ctx, 0, y0, 0, y1, [(o, mixc("#000000", c, dark), 1) for o, c in SKY_STOPS])


def taper(ctx, pts, w0, w1):
    """Filled tapered limb through points, width w0 at the start to w1 at the end."""
    n = len(pts)
    left, right = [], []
    for i, (x, y) in enumerate(pts):
        if i == 0:
            dx, dy = pts[1][0] - x, pts[1][1] - y
        elif i == n - 1:
            dx, dy = x - pts[i - 1][0], y - pts[i - 1][1]
        else:
            dx, dy = pts[i + 1][0] - pts[i - 1][0], pts[i + 1][1] - pts[i - 1][1]
        L = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / L, dx / L
        w = (w0 + (w1 - w0) * i / (n - 1)) / 2
        left.append((x + nx * w, y + ny * w))
        right.append((x - nx * w, y - ny * w))
    poly(ctx, left + right[::-1])
    ctx.fill()
    ctx.arc(pts[0][0], pts[0][1], w0 / 2, 0, TAU)
    ctx.fill()
    ctx.arc(pts[-1][0], pts[-1][1], w1 / 2, 0, TAU)
    ctx.fill()


def bez(p0, p1, p2, n=14):
    return [((1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * p1[0] + u * u * p2[0],
             (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * p1[1] + u * u * p2[1]) for u in np.linspace(0, 1, n)]


def sky_giant(ctx, br):
    """The starless thing, in wide-shot coordinates (house roof peak at 540,1175): crouched behind the
    house and bent right over it. Head lowest, just above the roof; hunched shoulders above it; hips
    highest; legs straight down behind the house; long arms with the elbows jutting up and out,
    forearms braced on the fields either side. br = breath 0..1."""
    lift = 7 * br
    sw = 1 + 0.03 * br
    # legs, from the hips (high, far) straight down behind the house
    taper(ctx, bez((478, 420), (440, 900), (452, 1345)), 64, 30)
    taper(ctx, bez((602, 420), (640, 900), (628, 1345)), 64, 30)
    # the back, narrow at the hips up top, widening to the hunched shoulders
    ctx.save()
    ctx.translate(540, 0)
    ctx.scale(sw, 1.0)
    ctx.move_to(-70, 400)
    ctx.curve_to(-30, 372, 30, 372, 70, 400)
    ctx.curve_to(110, 500, 150, 600, 165, 690 + lift)
    ctx.curve_to(120, 740 + lift, -120, 740 + lift, -165, 690 + lift)
    ctx.curve_to(-150, 600, -110, 500, -70, 400)
    ctx.close_path()
    ctx.fill()
    for sx_ in (-1, 1):
        oval(ctx, sx_ * 150, 700 + lift, 62, 56)
        ctx.fill()
    ctx.restore()
    # long arms: up and out to sharp elbows, then down to the fields either side of the house
    taper(ctx, [(395, 695), (300, 610), (205, 545)], 52, 40)
    taper(ctx, bez((205, 545), (150, 900), (290, 1350)), 40, 22)
    taper(ctx, [(685, 695), (780, 610), (875, 545)], 52, 40)
    taper(ctx, bez((875, 545), (930, 900), (790, 1350)), 40, 22)
    # the neck hanging forward and the head, lowest, over the roof
    hy = 1035 + 10 * br
    taper(ctx, bez((540, 720 + lift), (550, 860), (540, hy - 40)), 66, 38)
    ctx.save()
    ctx.translate(540, hy)
    ctx.rotate(math.radians(-6))
    oval(ctx, 0, 0, 38 * sw, 64)
    ctx.fill()
    ctx.restore()


def farm_stars(rng, W, y1, n):
    out = []
    for _ in range(n):
        x, y = rng.uniform(0, W), rng.uniform(0, y1) ** 1.0
        out.append((x, y, rng.uniform(0.6, 2.0) if rng.random() < 0.93 else rng.uniform(2.0, 3.4),
                    rng.uniform(0.18, 0.75), rng.uniform(0, TAU), rng.uniform(0.6, 2.2)))
    return out


def milky_way(ctx, W, rng, a=1.0):
    """A faint diagonal band, lower left to upper right."""
    ctx.save()
    ctx.translate(540, 760)
    ctx.rotate(math.radians(-58))
    for i in range(7):
        ctx.set_source(rgrad(0, 0, 0, 1, [(0, "#4a5878", 0.10 * a), (1, "#4a5878", 0)]))
        ctx.save()
        ctx.translate(rng.uniform(-500, 500), rng.uniform(-40, 40))
        ctx.scale(rng.uniform(380, 620), rng.uniform(90, 170))
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.fill()
    for _ in range(1300):
        x, y = rng.uniform(-1100, 1100), rng.normal(0, 95)
        setc(ctx, "#c9d4ea", rng.uniform(0.08, 0.35) * a)
        ctx.arc(x, y, rng.uniform(0.5, 1.3), 0, TAU)
        ctx.fill()
    ctx.restore()


def windmill(ctx, x, base, h, col):
    setc(ctx, col)
    ctx.set_line_width(5)
    for dx in (-1, 1):
        ctx.move_to(x + dx * h * 0.16, base)
        ctx.line_to(x + dx * 5, base - h)
        ctx.stroke()
    ctx.set_line_width(3)
    for k in range(1, 5):
        yy = base - h * k / 5
        ww = h * 0.16 * (1 - k / 5) + 5
        ctx.move_to(x - ww, yy)
        ctx.line_to(x + ww, yy)
        ctx.stroke()
    cx, cy = x, base - h - 6
    for i in range(14):
        a = TAU * i / 14
        poly(ctx, [(cx + math.cos(a - 0.08) * 12, cy + math.sin(a - 0.08) * 12),
                   (cx + math.cos(a - 0.11) * h * 0.26, cy + math.sin(a - 0.11) * h * 0.26),
                   (cx + math.cos(a + 0.11) * h * 0.26, cy + math.sin(a + 0.11) * h * 0.26),
                   (cx + math.cos(a + 0.08) * 12, cy + math.sin(a + 0.08) * 12)])
        ctx.fill()
    poly(ctx, [(cx + 4, cy - 5), (cx + h * 0.32, cy - 26), (cx + h * 0.32, cy + 8), (cx + 4, cy + 5)])
    ctx.fill()


def barn(ctx, x, base, w, h, col):
    setc(ctx, col)
    ctx.move_to(x, base)
    ctx.line_to(x, base - h * 0.62)
    ctx.line_to(x + w * 0.18, base - h * 0.9)
    ctx.line_to(x + w * 0.5, base - h)
    ctx.line_to(x + w * 0.82, base - h * 0.9)
    ctx.line_to(x + w, base - h * 0.62)
    ctx.line_to(x + w, base)
    ctx.close_path()
    ctx.fill()


class PlainsFarm(Scene):
    """A wheat farm on the flat plains, clear and moonless, stars to the horizon. Over the house there
    is a region with no stars: something standing behind it, bent over the roof, breathing.
    mode "wide": the farm from the road, the starless shape only a hint.
    mode "porch": from the yard, the house close and big, a small figure on the porch steps; the camera
    starts on the porch and tilts up to the head hanging over the roof; a call timer appears."""
    has_dynamic = True
    fog = 0.12
    push = 0.0
    grain = 0.9
    vignette = 0.82

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.mode = self.p.get("mode", "wide")
        n = len(self.tm["lines"])
        if self.mode == "porch":
            self.hz = 1585
            self.t_rev = self.word_time("except", line=1 if n > 1 else None, default=3.0)
            self.t_shape = self.word_time("shape", line=1 if n > 1 else None, default=self.t_rev + 1.5)
            self.t_call = self.word_time("call", line=2 if n > 2 else None, default=self.dur * 0.5)
            self.t_walk = self.word_time("walking", line=3 if n > 3 else None, default=self.dur * 0.7)
            # wide-shot coordinates -> porch shot: roof peak (540,1175) -> (540,1500), x1.55
            self.g_s, self.g_anchor, self.g_to = 1.55, (540, 1175), (540, 1500)
            self.g_dark = 0.42
        else:
            self.hz = 1330
            self.g_s, self.g_anchor, self.g_to = 1.0, (540, 1175), (540, 1175)
            self.g_dark = 0.72
        r = self.rng
        self.stars = farm_stars(r, W, self.hz - 10, 1100 if self.mode == "porch" else 950)

    def camera(self, t):
        if self.mode == "porch":
            keys = [(0.0, 1.55, 0.5, 1560 / 1920), (max(self.t_rev - 0.2, 0.5), 1.5, 0.5, 1540 / 1920),
                    (self.t_rev + 2.2, 1.0, 0.5, 0.5), (self.t_call, 1.0, 0.5, 0.5),
                    (self.dur, 1.05, 0.5, 0.5)]
            return cam_keys(t, keys)
        k = smooth(t / max(self.dur, 0.01))
        return 1.0 + 0.10 * k, 0.5, 0.5 + 0.02 * k

    # -- layers
    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        hz = self.hz
        ctx.set_source(sky_grad(ctx, 0, hz))
        ctx.rectangle(0, 0, W, hz + 2)
        ctx.fill()
        milky_way(ctx, W, np.random.default_rng(self.p.get("seed", 1) + 7), a=1.0 if self.mode == "porch" else 0.8)
        # faint glow of a town far off on the horizon, right
        glow(ctx, 930, hz + 10, 240, "#5a4a3a", 0.16)
        glow(ctx, 930, hz + 10, 90, "#8a6a48", 0.12)
        # ground
        ctx.set_source(vgrad(ctx, 0, hz, 0, H, [(0, "#0c0f14", 1), (0.2, "#07090c", 1), (1, "#030405", 1)]))
        ctx.rectangle(0, hz, W, H - hz)
        ctx.fill()
        # everything standing on the ground goes on its own layer, painted over the stars and the thing
        self.fg = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        fctx = cairo.Context(self.fg)
        if self.mode == "porch":
            self.static_porch(fctx)
        else:
            self.static_wide(fctx)
        self.fg.flush()

    def static_wide(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        hz = self.hz
        # distant power poles along the road
        setc(ctx, "#05070a")
        ctx.set_line_width(1.5)
        for i, x in enumerate(range(-40, 1120, 170)):
            ph = 46 - i * 1.5
            ctx.rectangle(x, hz - ph, 4, ph)
            ctx.fill()
            ctx.rectangle(x - 12, hz - ph + 5, 28, 3)
            ctx.fill()
        setc(ctx, "#05070a", 0.8)
        ctx.move_to(-40, hz - 40)
        for i, x in enumerate(range(130, 1121, 170)):
            ctx.curve_to(x - 110, hz - 30, x - 60, hz - 30, x + 2, hz - 44 + i * 1.5)
        ctx.stroke()
        windmill(ctx, 300, hz, 170, "#030406")
        barn(ctx, 700, hz, 210, 150, "#040507")
        setc(ctx, "#040507")
        ctx.rectangle(918, hz - 210, 46, 210)
        ctx.fill()
        oval(ctx, 941, hz - 210, 23, 14)
        ctx.fill()
        # the house
        house(ctx, 540, hz, 150, 100, 75, "#030405", chimney=True)
        lit_window(ctx, 500, hz - 52, 26, 30)
        glow(ctx, 513, hz - 37, 90, "#f2b860", 0.18)
        setc(ctx, "#0b0c0e")
        ctx.rectangle(560, hz - 86, 20, 24)
        ctx.fill()
        # wheat stubble rows converging
        for i in range(70):
            y = hz + 12 + (i / 70) ** 1.7 * (H - hz)
            setc(ctx, "#1a1c1c", 0.10 + 0.25 * i / 70)
            ctx.set_line_width(1 + 2 * i / 70)
            ctx.move_to(0, y)
            ctx.line_to(W, y + rng.uniform(-2, 2))
            ctx.stroke()
        for _ in range(900):
            y = rng.uniform(hz + 20, H)
            x = rng.uniform(0, W)
            d = (y - hz) / (H - hz)
            setc(ctx, "#2a2a24", 0.15 + 0.35 * d)
            ctx.set_line_width(1 + 2 * d)
            ctx.move_to(x, y)
            ctx.line_to(x + rng.uniform(-3, 3) * d, y - 6 - 30 * d)
            ctx.stroke()
        # the gravel road toward the house
        setc(ctx, "#15171a", 0.9)
        poly(ctx, [(520, hz + 2), (560, hz + 2), (760, H), (320, H)])
        ctx.fill()

    def static_porch(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        hz = self.hz
        barn(ctx, -60, hz, 250, 180, "#040507")
        windmill(ctx, 1000, hz, 230, "#030406")
        # the house, close: gable front, porch below
        col = "#040506"
        setc(ctx, col)
        ctx.rectangle(200, 1660, 680, 300)
        ctx.fill()
        poly(ctx, [(170, 1672), (540, 1500), (910, 1672)])
        ctx.fill()
        ctx.rectangle(690, 1500, 44, 120)
        ctx.fill()
        # upstairs window dark, with a faint sky reflection
        setc(ctx, "#0b1018")
        ctx.rectangle(500, 1585, 80, 64)
        ctx.fill()
        setc(ctx, "#18202c", 0.6)
        poly(ctx, [(500, 1585), (540, 1585), (500, 1620)])
        ctx.fill()
        setc(ctx, col)
        ctx.rectangle(537, 1585, 6, 64)
        ctx.rectangle(500, 1614, 80, 5)
        ctx.fill()
        # porch roof and posts
        setc(ctx, "#060709")
        poly(ctx, [(120, 1770), (960, 1770), (930, 1728), (150, 1728)])
        ctx.fill()
        for x in (170, 410, 670, 910):
            setc(ctx, "#070809")
            ctx.rectangle(x - 7, 1770, 14, 150)
            ctx.fill()
        # the kitchen door open, light spilling out onto the porch boards and steps
        lit_window(ctx, 470, 1790, 110, 130, inner="#f0bb68", outer="#9c5e1c", bars=False)
        glow(ctx, 525, 1870, 330, "#e3a552", 0.22)
        ctx.set_source(vgrad(ctx, 0, 1905, 0, 1920, [(0, "#c98a40", 0.5), (1, "#c98a40", 0.0)]))
        poly(ctx, [(470, 1905), (580, 1905), (640, 1920), (420, 1920)])
        ctx.fill()
        lit_window(ctx, 270, 1805, 90, 80)
        lit_window(ctx, 720, 1805, 90, 80, inner="#d9a45c", outer="#7a4a18")
        # the narrator, small, on the steps in the door light, looking up
        figure(ctx, 615, 1772, 150, col="#020203")

    def dynamic(self, ctx, t):
        br = breath(t)
        hz = self.hz
        # twinkle a handful of the stars
        for (x, y, r, a, ph, f) in self.stars:
            k = 0.75 + 0.25 * math.sin(t * f + ph)
            setc(ctx, "#dfe6f2", a * k)
            ctx.arc(x, y, r, 0, TAU)
            ctx.fill()
            if r > 2.2:
                glow(ctx, x, y, r * 5, "#cdd8ee", 0.12 * k)
        # the thing: no stars where it stands
        ctx.save()
        ctx.rectangle(0, 0, self.W, hz)
        ctx.clip()
        ctx.translate(*self.g_to)
        ctx.scale(self.g_s, self.g_s)
        ctx.translate(-self.g_anchor[0], -self.g_anchor[1])
        ctx.set_source(sky_grad(ctx, (0 - self.g_to[1]) / self.g_s + self.g_anchor[1],
                                (hz - self.g_to[1]) / self.g_s + self.g_anchor[1], self.g_dark))
        sky_giant(ctx, br)
        ctx.restore()
        ctx.set_source_surface(self.fg, 0, 0)
        ctx.paint()
        if self.mode == "porch":
            self.dynamic_porch(ctx, t, br)

    def dynamic_porch(self, ctx, t, br):
        # frost breath off the head on each exhale, very faint
        hx, hy = 540, 1500 - 1.55 * (1175 - 1030 - 10 * br)
        ex = max(0.0, math.sin(TAU * t / BREATH_P + math.pi / 2)) * ramp(t, self.t_rev, self.t_rev + 2.0)
        glow(ctx, hx, hy + 110, 150, "#9aa8bc", 0.05 * ex)
        # the call pill
        if t >= self.t_call:
            a = ramp(t, self.t_call, self.t_call + 0.4)
            ui_font(ctx, 30, True)
            secs = int(t - self.t_call)
            s = "WEATHER OFFICE   0:%02d" % secs
            e = extents(ctx, s)
            w = e.x_advance + 96
            setc(ctx, "#0d1a12", 0.82 * a)
            rrect(ctx, 540 - w / 2, 440, w, 64, 32)
            ctx.fill()
            setc(ctx, "#35c46a", a)
            oval(ctx, 540 - w / 2 + 38, 472, 9, 9)
            ctx.fill()
            text_at(ctx, 540 - w / 2 + 62, 483, s, "#e4efe8", a)


# ---------------------------------------------------------------- the radar app
REF_PAL = [(0.00, "#04e9e7"), (0.10, "#019ff4"), (0.20, "#02fd02"), (0.32, "#01c501"), (0.44, "#008e00"),
           (0.54, "#fdf802"), (0.63, "#e5bc00"), (0.71, "#fd9500"), (0.79, "#fd0000"), (0.87, "#d40000"),
           (0.93, "#bc0000"), (0.97, "#f800fd")]
VEL_IN = ["#003d00", "#006400", "#009a00", "#00d000", "#52ff52"]     # toward the radar
VEL_OUT = ["#4a0000", "#7a0000", "#b00000", "#e80000", "#ff6a6a"]    # away from the radar
VEL_ZERO = "#6f7a78"


def _pal_lut(stops):
    lut = np.zeros((256, 3), np.uint8)
    for i in range(256):
        v = i / 255
        c = stops[0][1]
        for o, cc in stops:
            if v >= o:
                c = cc
        r, g, b, _ = hexc(c)
        lut[i] = (int(b * 255), int(g * 255), int(r * 255))   # BGR for cairo ARGB32 little-endian
    return lut


REF_LUT = _pal_lut(REF_PAL)


def _bgr(h):
    r, g, b, _ = hexc(h)
    return np.array([b * 255, g * 255, r * 255], np.float32)


class RadarApp(Scene):
    """A phone held in the dark kitchen, open on a weather-radar app over the farm.
    mode "velocity": zoomed right in on the section roads around HOME; one small red cell sits on the
    house. At "velocity" the view flips to wind velocity and the cell pulses green, red, green, red,
    slow and even. mode "wide": at "refreshes" the map zooms out to the whole county, the week-long
    track of the small echo from the state line, and a huge green (inbound) echo filling the west edge
    that steps east on "walking" and "faster". At "stops" the small cell goes flat gray."""
    has_dynamic = True
    fog = 0.08
    push = 0.0
    grain = 0.8
    vignette = 0.85
    PX, PY, PW, PH = 150, 280, 780, 1450
    MAP = (172, 560, 736, 930)            # x, y, w, h on screen
    HOME = (560, 900)                      # home pin on screen
    Z_NEAR, Z_FAR = 420.0, 11.5            # px per mile

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.mode = self.p.get("mode", "velocity")
        n = len(self.tm["lines"])
        r = self.rng
        self.ph = r.uniform(0, TAU, 12)
        self.kx = r.uniform(-1, 1, 12)
        self.ky = r.uniform(-1, 1, 12)
        if self.mode == "velocity":
            self.t_vel = self.word_time("velocity", line=1 if n > 1 else None, default=self.dur * 0.4)
            self.t_zoom = 1e9
            ev = []
            if n > 2:
                for w in self.tm["lines"][2]["words"]:
                    k = w["w"].lower().strip(".,!?;:'\"")
                    if k in ("green", "red") and len(ev) < 4:
                        ev.append((w["start"], 1.0 if k == "green" else -1.0))
            self.vel_events = ev
        else:
            self.t_vel = -1.0
            self.t_zoom = self.word_time("refreshes", line=0, default=0.8)
            self.t_big = self.line_start(1) if n > 1 else self.t_zoom + 2.0
            self.t_walk = self.word_time("walking", line=1 if n > 1 else None, default=self.t_big + 1.5)
            self.t_fast = self.word_time("faster", line=1 if n > 1 else None, default=self.t_walk + 1.0)
            self.t_hide = self.word_time("hiding", line=3 if n > 3 else None, default=self.dur * 0.75)
            self.t_stop = self.word_time("stops", line=4 if n > 4 else None, default=self.dur * 0.85)
        mx, my, mw, mh = self.MAP
        self.cell = 5
        self.gw, self.gh = mw // self.cell, mh // self.cell

    def camera(self, t):
        hx, hy = self.HOME
        if self.mode == "velocity":
            keys = [(0.0, 1.0, 0.5, 0.5), (self.t_vel, 1.04, 0.5, 0.49), (self.dur, 1.16, hx / 1080, (hy + 40) / 1920)]
            return cam_keys(t, keys)
        keys = [(0.0, 1.16, hx / 1080, (hy + 40) / 1920), (self.t_zoom, 1.16, hx / 1080, (hy + 40) / 1920),
                (self.t_zoom + 1.8, 1.0, 0.5, 0.5), (self.t_hide, 1.02, 0.5, 0.5),
                (self.t_stop, 1.05, (hx - 40) / 1080, (hy + 100) / 1920), (self.dur, 1.08, (hx - 30) / 1080, (hy + 100) / 1920)]
        return cam_keys(t, keys)

    # ---- map state
    def zoom(self, t):
        if self.mode == "velocity":
            return self.Z_NEAR
        k = ramp(t, self.t_zoom, self.t_zoom + 1.8)
        return math.exp(math.log(self.Z_NEAR) + (math.log(self.Z_FAR) - math.log(self.Z_NEAR)) * k)

    def velocity_on(self, t):
        return t >= self.t_vel

    def big_lead(self, t):
        """Leading (east) edge of the big echo, in miles from home (negative = west)."""
        x = -26.0
        x += 3.0 * ramp(t, self.t_walk, self.t_walk + 0.25)
        x += 4.5 * ramp(t, self.t_fast, self.t_fast + 0.2)
        x += 0.5 * max(0.0, t - self.t_fast)
        return x

    def noise(self, X, Y, s=1.0):
        v = 0
        for i in range(6):
            v = v + np.sin((self.kx[i] * 2.3 + 1.1) * X * s + (self.ky[i] * 2.1) * Y * s + self.ph[i])
        return v / 6

    def field(self, t):
        """Return (kind, value grid) for this frame. kind in ref/vel."""
        mx, my, mw, mh = self.MAP
        z = self.zoom(t)
        hx, hy = self.HOME
        xs = (mx + (np.arange(self.gw) + 0.5) * self.cell - hx) / z
        ys = (my + (np.arange(self.gh) + 0.5) * self.cell - hy) / z
        X, Y = np.meshgrid(xs, ys)
        # the small cell on the house: yard-sized, never smaller than a few radar bins on screen
        sig = max(0.16, 17.0 / z)
        small = np.exp(-(X ** 2 + (Y * 1.15) ** 2) / (2 * sig ** 2)) * (1 + 0.22 * self.noise(X / sig, Y / sig, 1.4))
        small = np.clip(small, 0, 1.2)
        out = {"small": small, "X": X, "Y": Y}
        if self.mode == "wide" and t >= self.t_big - 0.05:
            lead = self.big_lead(t)
            edge = lead + 2.2 * self.noise(X * 0.05, Y * 0.18, 1.0) + 1.2 * np.sin(Y * 0.31 + 1.0)
            depth = edge - X                       # miles inside the echo
            big = np.clip(depth / 9.0, 0, 1) * (0.75 + 0.25 * self.noise(X * 0.35, Y * 0.35, 1.0))
            big = np.where(depth > 0, np.clip(big + 0.18, 0, 1), 0)
            out["big"] = big * ramp(t, self.t_big - 0.05, self.t_big + 0.5)
        return out

    def render_field(self, t):
        f = self.field(t)
        gh, gw = self.gh, self.gw
        rgb = np.zeros((gh, gw, 3), np.float32)
        alpha = np.zeros((gh, gw), np.float32)
        small = f["small"]
        m = small > 0.18
        if self.velocity_on(t):
            if self.mode == "wide" and t >= self.t_stop:
                hold = ramp(t, self.t_stop, self.t_stop + 0.5)
            else:
                hold = 0.0
            s = math.sin(TAU * t / BREATH_P) * (1 - hold)
            ev = getattr(self, "vel_events", [])
            if len(ev) == 4 and t >= ev[0][0]:
                if t < ev[-1][0] + 0.9:
                    i = max(j for j in range(4) if ev[j][0] <= t)
                    s = ev[i][1] * (0.35 + 0.65 * ramp(t, ev[i][0], ev[i][0] + 0.3))
                else:
                    s = -math.cos(TAU * (t - ev[-1][0] - 0.9) / BREATH_P)
            lvl = np.clip((small * abs(s) * 5.2).astype(np.int32), 0, 4)
            pal = VEL_IN if s >= 0 else VEL_OUT
            cols = np.stack([_bgr(c) for c in pal])
            c = cols[lvl]
            zero = abs(s) < 0.18
            if zero:
                c[:] = _bgr(VEL_ZERO)
            else:
                weak = (small * abs(s)) < 0.12
                c[weak] = _bgr(VEL_ZERO)
            rgb[m] = c[m]
            alpha[m] = 0.92
        else:
            v = np.clip(0.42 + small * 0.52, 0, 0.99)
            c = REF_LUT[(v * 255).astype(np.int32)].astype(np.float32)
            rgb[m] = c[m]
            alpha[m] = 0.92
        if "big" in f:
            big = f["big"]
            mb = big > 0.02
            lvl = np.clip((big * 5.0).astype(np.int32), 0, 4)
            cols = np.stack([_bgr(c) for c in VEL_IN])
            cb = cols[lvl]
            # a few outbound speckles, like real radar noise
            sp = (self.noise(f["X"] * 1.7, f["Y"] * 1.7, 1.0) > 0.62) & mb
            cb[sp] = _bgr(VEL_OUT[1])
            rgb[mb] = cb[mb]
            alpha[mb] = np.maximum(alpha[mb], 0.9 * np.clip(big[mb] * 6, 0, 1))
        return rgb, alpha

    def blit_field(self, ctx, t):
        rgb, alpha = self.render_field(t)
        mx, my, mw, mh = self.MAP
        up = cv2.resize(np.dstack([rgb * alpha[..., None], alpha * 255]).astype(np.float32),
                        (self.gw * self.cell, self.gh * self.cell), interpolation=cv2.INTER_NEAREST)
        h, w = up.shape[:2]
        s = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
        arr = np.ndarray((h, s.get_stride() // 4, 4), np.uint8, s.get_data())
        arr[:, :w, :3] = np.clip(up[..., :3], 0, 255).astype(np.uint8)
        arr[:, :w, 3] = np.clip(up[..., 3], 0, 255).astype(np.uint8)
        s.mark_dirty()
        ctx.set_source_surface(s, mx, my)
        ctx.paint_with_alpha(0.9)

    # ---- drawing
    def static(self, ctx):
        W, H = self.W, self.H
        ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#06070a", 1), (0.6, "#090b0f", 1), (1, "#040506", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        # the kitchen window behind, a few stars in it
        setc(ctx, "#0a0f18")
        ctx.rectangle(0, 250, 120, 560)
        ctx.fill()
        r = np.random.default_rng(5)
        for _ in range(30):
            setc(ctx, "#cfd8e6", r.uniform(0.2, 0.6))
            ctx.arc(r.uniform(5, 115), r.uniform(260, 800), r.uniform(0.7, 1.6), 0, TAU)
            ctx.fill()
        setc(ctx, "#050608")
        ctx.rectangle(0, 520, 120, 10)
        ctx.rectangle(56, 250, 8, 560)
        ctx.fill()
        PX, PY, PW, PH = self.PX, self.PY, self.PW, self.PH
        glow(ctx, PX + PW / 2, PY + 600, 820, "#5d8a78", 0.14)
        setc(ctx, "#0a0b0d")
        rrect(ctx, PX - 14, PY - 14, PW + 28, PH + 60, 80)
        ctx.fill()
        setc(ctx, "#1c1e22")
        ctx.set_line_width(3)
        rrect(ctx, PX - 14, PY - 14, PW + 28, PH + 60, 80)
        ctx.stroke()

    def screen_ui(self, ctx, t):
        PX, PY, PW, PH = self.PX, self.PY, self.PW, self.PH
        sx, sy, sw, sh = PX + 8, PY + 8, PW - 16, PH + 30
        ctx.save()
        rrect(ctx, sx, sy, sw, sh, 68)
        ctx.clip()
        ctx.set_source(vgrad(ctx, 0, sy, 0, sy + sh, [(0, "#0f1216", 1), (1, "#0a0c0f", 1)]))
        ctx.paint()
        ui_font(ctx, 28, True)
        clock = "3:04" if self.mode == "velocity" else ("3:04" if t < self.t_zoom else "3:09")
        text_at(ctx, sx + 64, sy + 58, clock, "#e8ebf0")
        setc(ctx, "#e8ebf0")
        rrect(ctx, sx + sw - 110, sy + 38, 46, 22, 5)
        ctx.fill()
        for i in range(4):
            ctx.rectangle(sx + sw - 180 + i * 12, sy + 58 - 6 - i * 5, 8, 6 + i * 5)
            ctx.fill()
        # header
        ui_font(ctx, 46, True)
        text_at(ctx, sx + 52, sy + 140, "Radar", "#f2f4f6")
        ui_font(ctx, 26, False)
        text_at(ctx, sx + 54, sy + 184, "Home  ·  live loop", "#8d98a3")
        # mode pills
        vel = self.velocity_on(t)
        k = ramp(t, self.t_vel, self.t_vel + 0.35) if self.mode == "velocity" else 1.0
        px0, py0 = sx + 52, sy + 212
        setc(ctx, "#1b2026")
        rrect(ctx, px0, py0, 560, 54, 27)
        ctx.fill()
        setc(ctx, "#3a4654")
        rrect(ctx, px0 + 4 + 276 * k, py0 + 4, 276, 46, 23)
        ctx.fill()
        ui_font(ctx, 24, True)
        text_at(ctx, px0 + 142, py0 + 36, "REFLECTIVITY", "#f2f4f6" if not vel else "#7d8793", align="center")
        text_at(ctx, px0 + 418, py0 + 36, "VELOCITY", "#f2f4f6" if vel else "#7d8793", align="center")
        ctx.restore()

    def draw_map(self, ctx, t):
        mx, my, mw, mh = self.MAP
        hx, hy = self.HOME
        z = self.zoom(t)
        ctx.save()
        rrect(ctx, mx, my, mw, mh, 18)
        ctx.clip()
        setc(ctx, "#171c1a")
        ctx.paint()
        # faint field texture
        ctx.set_source(rgrad(hx, hy, 0, 900, [(0, "#1d2320", 1), (1, "#131715", 1)]))
        ctx.paint()

        def sx_(X):
            return hx + X * z

        def sy_(Y):
            return hy + Y * z

        # section roads every mile, fading out as we zoom out
        a_sec = min(1.0, max(0.0, (z - 14) / 40))
        if a_sec > 0.01:
            setc(ctx, "#3b423d", 0.9 * a_sec)
            ctx.set_line_width(3 if z > 100 else 1.2)
            x0, x1 = (mx - hx) / z, (mx + mw - hx) / z
            y0, y1 = (my - hy) / z, (my + mh - hy) / z
            for X in range(int(math.floor(x0)) - 1, int(math.ceil(x1)) + 2):
                ctx.move_to(sx_(X - 0.38), my)
                ctx.line_to(sx_(X - 0.38), my + mh)
            for Y in range(int(math.floor(y0)) - 1, int(math.ceil(y1)) + 2):
                ctx.move_to(mx, sy_(Y + 0.06))
                ctx.line_to(mx + mw, sy_(Y + 0.06))
            ctx.stroke()
            # the farm lane and the house block at close zoom
            if z > 120:
                setc(ctx, "#4a514b", a_sec)
                ctx.set_line_width(4)
                ctx.move_to(sx_(-0.38), sy_(0.02))
                ctx.line_to(sx_(0.0), sy_(0.02))
                ctx.stroke()
                setc(ctx, "#3d4540", a_sec)
                for (bx, by, bw, bh) in ((-0.03, -0.03, 0.06, 0.05), (0.07, -0.08, 0.1, 0.06), (0.06, 0.05, 0.035, 0.035)):
                    ctx.rectangle(sx_(bx), sy_(by), bw * z, bh * z)
                ctx.fill()
        # county lines every 24 miles, a highway, the state line
        a_cty = min(1.0, max(0.0, (60 - z) / 40))
        if a_cty > 0.01:
            setc(ctx, "#59625c", 0.8 * a_cty)
            ctx.set_line_width(1.6)
            for X in range(-96, 97, 24):
                ctx.move_to(sx_(X + 9.6), my)
                ctx.line_to(sx_(X + 9.6), my + mh)
            for Y in range(-96, 97, 24):
                ctx.move_to(mx, sy_(Y + 13.0))
                ctx.line_to(mx + mw, sy_(Y + 13.0))
            ctx.stroke()
            setc(ctx, "#6b5a3a", 0.75 * a_cty)
            ctx.set_line_width(2.4)
            ctx.move_to(mx, sy_(-6.0))
            ctx.line_to(mx + mw, sy_(-5.2))
            ctx.stroke()
            # the town and its radar site
            tx, ty = sx_(16.0), sy_(-6.6)
            setc(ctx, "#8d7a58", 0.8 * a_cty)
            oval(ctx, tx, ty, 9, 9)
            ctx.fill()
            ui_font(ctx, 20, True)
            text_at(ctx, tx + 14, ty - 12, "RADAR", "#a99a7c", 0.85 * a_cty)
            # the state line, dashed
            setc(ctx, "#a8b0b8", 0.55 * a_cty)
            ctx.set_line_width(2.2)
            ctx.set_dash([10, 8])
            ctx.move_to(sx_(-29.5), my)
            ctx.line_to(sx_(-29.5), my + mh)
            ctx.stroke()
            ctx.set_dash([])
            # the week-long track of the small echo: one marker a night, evenly spaced
            kk = ramp(t, self.t_zoom + 1.2, self.t_zoom + 2.4) if self.mode == "wide" else 0.0
            if kk > 0:
                pts = [(-29.5 + i * 29.5 / 7, -0.5 * (7 - i) / 7 * 6 + 0.5 * math.sin(i * 1.3)) for i in range(8)]
                setc(ctx, "#d8dde2", 0.55 * kk)
                ctx.set_line_width(2)
                ctx.set_dash([4, 6])
                ctx.move_to(sx_(pts[0][0]), sy_(pts[0][1]))
                for X, Y in pts[1:]:
                    ctx.line_to(sx_(X), sy_(Y))
                ctx.stroke()
                ctx.set_dash([])
                for i, (X, Y) in enumerate(pts[:-1]):
                    setc(ctx, "#d8dde2", 0.8 * kk)
                    ctx.set_line_width(2)
                    oval(ctx, sx_(X), sy_(Y), 6, 6)
                    ctx.stroke()
                ui_font(ctx, 19, True)
                text_at(ctx, sx_(pts[4][0]) - 30, sy_(pts[4][1]) - 18, "7 NIGHTS", "#d8dde2", 0.75 * kk)
        # radar echoes
        self.blit_field(ctx, t)
        # track arrow on the big echo
        if self.mode == "wide" and t > self.t_walk:
            a = ramp(t, self.t_walk, self.t_walk + 0.4)
            lead = self.big_lead(t)
            x0, yy = sx_(lead + 0.8), sy_(7.5)
            setc(ctx, "#ffffff", 0.85 * a)
            ctx.set_line_width(4)
            ctx.move_to(x0, yy)
            ctx.line_to(x0 + 120, yy - 3)
            ctx.stroke()
            poly(ctx, [(x0 + 136, yy - 3), (x0 + 112, yy - 16), (x0 + 112, yy + 10)])
            ctx.fill()
            ui_font(ctx, 20, True)
            lbl = "MOVING E" if t < self.t_fast else "MOVING E  ·  FAST"
            text_at(ctx, x0 + 4, yy - 20, lbl, "#ffffff", 0.9 * a)
        # home pin
        glow(ctx, hx, hy, 26, "#ffffff", 0.25)
        setc(ctx, "#ffffff")
        oval(ctx, hx, hy, 8, 8)
        ctx.fill()
        setc(ctx, "#ffffff", 0.9)
        ctx.set_line_width(3)
        oval(ctx, hx, hy, 15, 15)
        ctx.stroke()
        ui_font(ctx, 24, True)
        setc(ctx, "#0c0f12", 0.75)
        rrect(ctx, hx + 24, hy - 50, 100, 36, 8)
        ctx.fill()
        text_at(ctx, hx + 36, hy - 23, "HOME", "#ffffff")
        ctx.restore()
        setc(ctx, "#2a3038")
        ctx.set_line_width(2)
        rrect(ctx, mx, my, mw, mh, 18)
        ctx.stroke()

    def legend(self, ctx, t):
        mx, my, mw, mh = self.MAP
        y = my + mh + 34
        vel = self.velocity_on(t)
        ui_font(ctx, 22, True)
        if vel:
            cols = VEL_IN[::-1] + [VEL_ZERO] + VEL_OUT
            n = len(cols)
            bw = (mw - 60) / n
            for i, c in enumerate(cols):
                setc(ctx, c)
                ctx.rectangle(mx + 30 + i * bw, y, bw + 1, 22)
                ctx.fill()
            text_at(ctx, mx + 30, y + 56, "TOWARD RADAR", "#9fd8a4")
            text_at(ctx, mx + mw - 30, y + 56, "AWAY", "#e7a0a0", align="right")
        else:
            n = len(REF_PAL)
            bw = (mw - 60) / n
            for i, (o, c) in enumerate(REF_PAL):
                setc(ctx, c)
                ctx.rectangle(mx + 30 + i * bw, y, bw + 1, 22)
                ctx.fill()
            text_at(ctx, mx + 30, y + 56, "LIGHT", "#8d98a3")
            text_at(ctx, mx + mw - 30, y + 56, "HEAVY", "#8d98a3", align="right")
        ui_font(ctx, 22, False)
        stamp = "LOOP  3:04 AM" if (self.mode == "velocity" or t < self.t_zoom) else "UPDATED  3:09 AM"
        col = "#8d98a3"
        if self.mode == "wide" and self.t_zoom <= t < self.t_zoom + 1.2:
            col = "#f2f4f6"
        text_at(ctx, mx + mw / 2, y + 104, stamp, col, align="center")

    def hand(self, ctx):
        PX, PY, PW, PH = self.PX, self.PY, self.PW, self.PH
        col = "#020203"
        setc(ctx, col)
        # palm and wrist from the bottom, thumb up the left edge, fingers on the right
        ctx.move_to(PX + 40, 1920)
        ctx.curve_to(PX + 60, 1760, PX + 160, 1700, PX + 340, 1712)
        ctx.line_to(PX + PW + 20, 1700)
        ctx.curve_to(PX + PW + 90, 1760, PX + PW + 70, 1860, PX + PW + 60, 1920)
        ctx.close_path()
        ctx.fill()
        taper(ctx, [(PX + 90, 1790), (PX - 4, 1640), (PX - 20, 1520), (PX + 10, 1440)], 92, 58)
        for i, yy in enumerate((1390, 1500, 1610)):
            taper(ctx, [(PX + PW + 70, yy + 60), (PX + PW + 30, yy + 20), (PX + PW - 6, yy)], 78, 56)

    def dynamic(self, ctx, t):
        # sweep a faint refresh wipe across the map when it updates
        self.screen_ui(ctx, t)
        self.draw_map(ctx, t)
        self.legend(ctx, t)
        if self.mode == "wide" and self.t_zoom <= t < self.t_zoom + 0.9:
            mx, my, mw, mh = self.MAP
            u = (t - self.t_zoom) / 0.9
            x = mx + u * mw
            ctx.save()
            rrect(ctx, mx, my, mw, mh, 18)
            ctx.clip()
            ctx.set_source(vgrad(ctx, x - 80, 0, x, 0, [(0, "#bfe8ff", 0), (1, "#bfe8ff", 0.25)]))
            ctx.rectangle(x - 80, my, 80, mh)
            ctx.fill()
            ctx.restore()
        self.hand(ctx)


SCENES.update({
    "plains_farm": PlainsFarm,
    "radar_app": RadarApp,
})
