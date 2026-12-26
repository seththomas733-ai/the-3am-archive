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



# ----------------------------------------------------------------- File 009: blanket fort
def _star(ctx, x, y, r):
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * 0.42
        (ctx.move_to if i == 0 else ctx.line_to)(x + math.cos(a) * rr, y + math.sin(a) * rr)
    ctx.close_path()


def fort_path(ctx, cx, base, w, h):
    """Draped bedsheet over a broom ridge: peak at (cx, base - h), feet spread to +-w/2."""
    px, py = cx, base - h
    ctx.move_to(px, py)
    ctx.curve_to(cx + w * 0.16, base - h * 0.62, cx + w * 0.40, base - h * 0.16, cx + w / 2, base)
    n = 7
    for i in range(n):
        x0 = cx + w / 2 - w * (i + 0.5) / n
        x1 = cx + w / 2 - w * (i + 1) / n
        ctx.curve_to(x0 + w * 0.03, base + 10, x0 - w * 0.03, base + 10, x1, base)
    ctx.curve_to(cx - w * 0.40, base - h * 0.16, cx - w * 0.16, base - h * 0.62, px, py)
    ctx.close_path()


def opening_path(ctx, cx, base, w, h, k=1.0):
    top = base - h * 0.52 * k
    ctx.move_to(cx + w * 0.01, top)
    ctx.curve_to(cx - w * 0.05, base - h * 0.25 * k, cx - w * 0.13 * k, base - h * 0.06, cx - w * 0.17 * k, base + 2)
    ctx.line_to(cx + w * 0.19 * k, base + 2)
    ctx.curve_to(cx + w * 0.14 * k, base - h * 0.08, cx + w * 0.06, base - h * 0.26 * k, cx + w * 0.01, top)
    ctx.close_path()


def draw_fort(ctx, cx, base, w, h, light, dark, rng, inside="#020203", stars=True, alpha=1.0,
              opening=1.0, stick=True):
    if stick:
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        setc(ctx, "#1a120a", alpha)
        ctx.set_line_width(max(6, w * 0.016))
        ctx.move_to(cx - w * 0.05, base - h - h * 0.12)
        ctx.line_to(cx + w * 0.02, base - h + h * 0.05)
        ctx.stroke()
    ctx.save()
    fort_path(ctx, cx, base, w, h)
    ctx.clip()
    g = cairo.LinearGradient(cx - w / 2, 0, cx + w / 2, 0)
    for off, col in ((0, dark), (0.5, light), (1, dark)):
        g.add_color_stop_rgba(off, *hexc(col)[:3], alpha)
    ctx.set_source(g)
    ctx.paint()
    ctx.set_source(vgrad(ctx, 0, base - h, 0, base, [(0, "#000000", 0.0), (1, "#000000", 0.35 * alpha)]))
    ctx.paint()
    for k in (-0.42, -0.31, -0.2, -0.09, 0.08, 0.21, 0.33, 0.44):
        x_end = cx + k * w
        for col, lw, a in (("#000000", w * 0.022, 0.22), ("#ffffff", w * 0.006, 0.05)):
            setc(ctx, col, a * alpha)
            ctx.set_line_width(lw)
            ctx.move_to(cx + k * 30, base - h + 12)
            ctx.curve_to(cx + k * w * 0.35, base - h * 0.55, x_end - k * 40, base - h * 0.2, x_end, base + 10)
            ctx.stroke()
    if stars:
        setc(ctx, "#ffffff", 0.07 * alpha)
        for _ in range(int(w * h / 9000)):
            _star(ctx, cx + rng.uniform(-w / 2, w / 2), base - rng.uniform(0, h), rng.uniform(6, 13) * w / 700)
            ctx.fill()
    ctx.restore()
    if opening > 0:
        opening_path(ctx, cx, base, w, h, opening)
        setc(ctx, inside, alpha)
        ctx.fill()
        setc(ctx, "#000000", 0.35 * alpha)
        ctx.set_line_width(w * 0.01)
        opening_path(ctx, cx, base, w, h, opening)
        ctx.stroke()


def cushion(ctx, x, y, w, h, col):
    r = h * 0.35
    setc(ctx, col)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()
    ctx.fill()


def living_room(ctx, W, H, rng, floor_y=1450, warm=0.0, window=(70, 360, 250, 440)):
    wall_top, wall_bot = ("#0b0e15", "#141a25") if warm < 0.5 else ("#2a2118", "#16110c")
    ctx.set_source(vgrad(ctx, 0, 0, 0, floor_y, [(0, wall_top, 1), (1, wall_bot, 1)]))
    ctx.rectangle(0, 0, W, floor_y)
    ctx.fill()
    setc(ctx, "#ffffff", 0.012)
    for x in range(0, W, 64):
        ctx.rectangle(x, 0, 2, floor_y)
    ctx.fill()
    x, y, w, h = window
    setc(ctx, "#05060a")
    ctx.rectangle(x - 22, y - 22, w + 44, h + 44)
    ctx.fill()
    ctx.set_source(rgrad(x + w * 0.6, y + h * 0.3, 10, h, [(0, "#3d5578", 1), (1, "#101a2b", 1)]))
    ctx.rectangle(x, y, w, h)
    ctx.fill()
    ctx.save()
    ctx.rectangle(x, y, w, h)
    ctx.clip()
    treeline(ctx, y + h * 0.62, h * 0.22, "#070a10", rng, W, 14)
    ctx.restore()
    setc(ctx, wall_bot)
    ctx.rectangle(x + w + 22, y - 30, W, h + 60)
    ctx.fill()
    ctx.rectangle(0, y - 30, x - 22, h + 60)
    ctx.fill()
    setc(ctx, "#05060a")
    ctx.rectangle(x + w / 2 - 5, y, 10, h)
    ctx.rectangle(x, y + h * 0.45, w, 10)
    ctx.fill()
    for side in (0, 1):
        cxr = x - 40 if side == 0 else x + w - 20
        setc(ctx, "#080a0f", 0.95)
        ctx.move_to(cxr, y - 40)
        ctx.curve_to(cxr + 30, y + h * 0.4, cxr - 10, y + h * 0.8, cxr + 10, y + h + 60)
        ctx.line_to(cxr + 60, y + h + 60)
        ctx.curve_to(cxr + 40, y + h * 0.7, cxr + 70, y + h * 0.3, cxr + 60, y - 40)
        ctx.close_path()
        ctx.fill()
    fcol = "#0d0b0a" if warm < 0.5 else "#1a130d"
    ctx.set_source(vgrad(ctx, 0, floor_y, 0, H, [(0, fcol, 1), (1, "#040303", 1)]))
    ctx.rectangle(0, floor_y, W, H - floor_y)
    ctx.fill()
    setc(ctx, "#000000", 0.35)
    ctx.set_line_width(3)
    for i in range(-8, 9):
        ctx.move_to(W / 2 + i * 60, floor_y)
        ctx.line_to(W / 2 + i * 260, H)
        ctx.stroke()
    setc(ctx, "#050403")
    ctx.rectangle(0, floor_y - 18, W, 18)
    ctx.fill()


class FortRoom(Scene):
    """Dark living room with a bedsheet fort; two small silhouettes (the twins) kneel in
    front of it and press their palms to the sheet from the word 'press'."""
    has_dynamic = True
    fog = 0.22
    push = 0.07
    focus = (0.52, 0.6)
    FORT = (560, 1452, 780, 620)

    def static(self, ctx):
        W, H = self.W, self.H
        living_room(ctx, W, H, self.rng)
        # moonlight shaft from the window onto the floor
        setc(ctx, "#6f86a8", 0.07)
        ctx.move_to(70, 800)
        ctx.line_to(320, 800)
        ctx.line_to(760, 1700)
        ctx.line_to(260, 1760)
        ctx.close_path()
        ctx.fill()
        # couch behind the fort, right
        cushion(ctx, 690, 1150, 400, 300, "#07080b")
        cushion(ctx, 640, 1260, 120, 200, "#090a0e")
        # side table + lamp (lit, low)
        setc(ctx, "#08070a")
        ctx.rectangle(950, 1180, 110, 270)
        ctx.fill()
        glow(ctx, 1000, 1080, 380, "#e8a456", 0.22)
        ctx.move_to(950, 1120)
        ctx.line_to(1050, 1120)
        ctx.line_to(1030, 1040)
        ctx.line_to(970, 1040)
        ctx.close_path()
        ctx.set_source(vgrad(ctx, 0, 1040, 0, 1120, [(0, "#f0c58a", 1), (1, "#b06f2a", 1)]))
        ctx.fill()
        cx, base, w, h = self.FORT
        cushion(ctx, cx - w / 2 - 50, base - 150, 230, 160, "#1c2029")
        cushion(ctx, cx + w / 2 - 170, base - 140, 220, 150, "#1a1d25")
        glow(ctx, cx, base - h * 0.4, 700, "#8aa0c4", 0.10)
        draw_fort(ctx, cx, base, w, h, "#9aa5b8", "#384050", self.rng)
        glow(ctx, cx + w * 0.4, base - h * 0.3, 360, "#e8a456", 0.10)

    def dynamic(self, ctx, t):
        t_press = self.word_time("press", line=3, default=self.dur * 0.7)
        up = ramp(t, t_press - 0.1, t_press + 0.6)
        for i, (x, h) in enumerate(((448, 236), (680, 222))):
            bob = math.sin(t * 1.3 + i * 1.7) * 3
            top = 1540 - h * 1.4 + bob
            arms = [{"side": s, "a1": 12 + 30 * up, "a2": 8 + 166 * up, "l1": 0.27, "l2": 0.25,
                     "w": 0.075, "hand": up > 0.35} for s in (-1, 1)]
            figure(ctx, x, top, h, "#030304", thin=1.05, tilt=(-4 if i == 0 else 5) * (1 - up),
                   arms=arms, shoulders=0.95)
            # hair tufts so they read as kids from behind
            setc(ctx, "#030304")
            ctx.arc(x - h * 0.05, top + h * 0.05, h * 0.05, 0, TAU)
            ctx.arc(x + h * 0.06, top + h * 0.03, h * 0.045, 0, TAU)
            ctx.fill()


class FortGlow(Scene):
    """Close on the fort in the dark. A flashlight clicks on inside ('light'), the glow
    drifts ('glow'), a too-tall shadow sits up against the sheet ('sits'), turns toward
    the camera ('turns'), the light clicks off ('off'); lamps come on at 'lamp'."""
    has_dynamic = True
    fog = 0.16
    push = 0.08
    focus = (0.5, 0.52)
    FORT = (540, 1660, 1180, 1120)

    def static(self, ctx):
        W, H = self.W, self.H
        fill_bg(ctx, W, H, "#06070b")
        ctx.set_source(vgrad(ctx, 0, 1640, 0, H, [(0, "#0a0908", 1), (1, "#030303", 1)]))
        ctx.rectangle(0, 1640, W, H - 1640)
        ctx.fill()
        cx, base, w, h = self.FORT
        draw_fort(ctx, cx, base, w, h, "#2a3140", "#0e1118", self.rng)
        setc(ctx, "#8aa0c4", 0.05)
        ctx.set_line_width(5)
        fort_path(ctx, cx, base, w, h)
        ctx.stroke()

    def dynamic(self, ctx, t):
        cx, base, w, h = self.FORT
        t_on = self.word_time("light", line=0, default=1.0)
        t_glow = self.line_start(2)
        t_sit = self.word_time("sits", line=3, default=self.dur * 0.5)
        t_turn = self.word_time("turns", line=4, default=self.dur * 0.7)
        t_off = self.word_time("off", line=4, default=self.dur * 0.8) + 0.05
        t_lamp = self.word_time("lamp", line=5, default=self.dur * 0.9)
        on = 0.0
        if t_on <= t < t_off:
            on = 1.0
            dt = t - t_on
            if dt < 0.5:
                on = 1.0 if (int(dt * 22) % 3) else 0.35
            on *= 0.93 + 0.07 * math.sin(t * 17.0) * math.sin(t * 5.3)
        if on > 0:
            gx = 430 + 260 * math.sin(max(0.0, t - t_glow) * 0.55) * ramp(t, t_glow, t_glow + 1.0)
            gy = 1240 - 60 * math.sin(max(0.0, t - t_glow) * 0.8)
            settle = ramp(t, t_sit - 0.5, t_sit + 0.8)
            gx = gx + (700 - gx) * settle
            gy = gy + (1420 - gy) * settle
            ctx.save()
            fort_path(ctx, cx, base, w, h)
            ctx.clip()
            setc(ctx, "#c9893c", 0.16 * on)
            ctx.paint()
            ctx.set_source(rgrad(gx, gy, 0, 620, [(0, "#ffe3a8", 0.85 * on), (0.35, "#e7a64e", 0.45 * on),
                                                   (1, "#c9893c", 0.0)]))
            ctx.paint()
            for k in (-0.31, -0.09, 0.21, 0.44):
                setc(ctx, "#2a1505", 0.25 * on)
                ctx.set_line_width(w * 0.02)
                ctx.move_to(cx + k * 30, base - h + 12)
                ctx.curve_to(cx + k * w * 0.35, base - h * 0.55, cx + k * w - k * 40, base - h * 0.2, cx + k * w, base + 10)
                ctx.stroke()
            if t > t_sit - 0.1:
                rise = ramp(t, t_sit - 0.1, t_sit + 1.6)
                turn = ramp(t, t_turn, t_turn + 1.1)
                s = 1.0 + 0.1 * turn
                fh = 640 * s
                top = base - h + 40 + (1 - rise) * 900
                tilt = 24 * rise - 14 * turn
                hdx = -40 * rise + 55 * turn
                for a, grow in ((0.3, 1.05), (0.4, 1.025), (0.8, 1.0)):
                    ctx.save()
                    ctx.translate(560, top + fh * 0.7)
                    ctx.scale(grow, grow)
                    ctx.translate(-560, -(top + fh * 0.7))
                    info = figure(ctx, 560, top, fh, "#140803", a * on * (0.85 + 0.15 * turn),
                                  thin=0.95, neck=0.06, head_dx=hdx, tilt=tilt, shoulders=1.15)
                    setc(ctx, "#140803", a * on)
                    ctx.rectangle(560 - fh * 0.13, top + fh * 1.35, fh * 0.26, base - top)
                    ctx.fill()
                    ctx.restore()
            ctx.restore()
            setc(ctx, "#000000", 0.9)
            opening_path(ctx, cx, base, w, h)
            ctx.fill()
            ctx.set_source(rgrad(cx, base - 60, 0, 260, [(0, "#e7a64e", 0.25 * on), (1, "#e7a64e", 0)]))
            opening_path(ctx, cx, base, w, h)
            ctx.fill()
        if t >= t_lamp:
            k = ramp(t, t_lamp, t_lamp + 0.5)
            glow(ctx, 40, 900, 900, "#e8a456", 0.22 * k)
            glow(ctx, 1060, 1000, 900, "#e8a456", 0.18 * k)
            draw_fort(ctx, cx, base, w, h, "#6f604b", "#2a231a", np.random.default_rng(4), alpha=0.85 * k,
                      stick=False)


class EnvelopeSlide(Scene):
    """Floor-level close-up of the fort's hem. A door's light falls across the floor
    ('home'); an adult hand slides an envelope half under the sheet ('slides'); pale
    fingertips come out and drag it in ('pulls')."""
    has_dynamic = True
    fog = 0.12
    push = 0.05
    focus = (0.5, 0.52)
    HEM = 1300

    def hem_y(self, x):
        return self.HEM + 14 * math.sin(x / 90.0) + 6 * math.sin(x / 37.0 + 1.0)

    def static(self, ctx):
        W, H = self.W, self.H
        fill_bg(ctx, W, H, "#050608")
        ctx.set_source(vgrad(ctx, 0, self.HEM, 0, H, [(0, "#17120d", 1), (1, "#050403", 1)]))
        ctx.rectangle(0, self.HEM - 40, W, H)
        ctx.fill()
        setc(ctx, "#000000", 0.45)
        ctx.set_line_width(3)
        for i in range(-10, 11):
            ctx.move_to(W / 2 + i * 70, self.HEM)
            ctx.line_to(W / 2 + i * 330, H)
            ctx.stroke()
        # dark gap under the sheet
        ctx.set_source(vgrad(ctx, 0, self.HEM - 10, 0, self.HEM + 70, [(0, "#000000", 1), (1, "#000000", 0)]))
        ctx.rectangle(0, self.HEM - 10, W, 80)
        ctx.fill()
        # the sheet
        ctx.move_to(0, 0)
        ctx.line_to(W, 0)
        for x in range(W, -1, -12):
            ctx.line_to(x, self.hem_y(x))
        ctx.close_path()
        ctx.save()
        ctx.clip_preserve()
        ctx.new_path()
        g = cairo.LinearGradient(0, 0, W, 0)
        for off, col in ((0, "#151a24"), (0.35, "#2b3342"), (0.55, "#323b4c"), (1, "#141820")):
            g.add_color_stop_rgba(off, *hexc(col))
        ctx.set_source(g)
        ctx.paint()
        for i in range(14):
            x = self.rng.uniform(0, W)
            ww = self.rng.uniform(20, 70)
            ctx.set_source(vgrad(ctx, x - ww, 0, x + ww, 0, [(0, "#000000", 0), (0.5, "#000000", 0.28), (1, "#000000", 0)]))
            ctx.rectangle(x - ww, 0, 2 * ww, self.HEM + 30)
            ctx.fill()
        setc(ctx, "#ffffff", 0.06)
        for _ in range(26):
            _star(ctx, self.rng.uniform(0, W), self.rng.uniform(250, self.HEM - 40), self.rng.uniform(14, 26))
            ctx.fill()
        ctx.set_source(vgrad(ctx, 0, 0, 0, self.HEM, [(0, "#000000", 0.6), (0.4, "#000000", 0.0), (1, "#000000", 0.1)]))
        ctx.paint()
        ctx.restore()

    def _envelope(self, ctx, x, y, rot, a=1.0):
        ctx.save()
        ctx.translate(x, y)
        ctx.rotate(math.radians(rot))
        setc(ctx, "#d8d0bf", a)
        ctx.rectangle(-125, -75, 250, 150)
        ctx.fill()
        setc(ctx, "#8f8676", a)
        ctx.set_line_width(4)
        ctx.move_to(-125, -75)
        ctx.line_to(0, 10)
        ctx.line_to(125, -75)
        ctx.stroke()
        ctx.restore()

    def dynamic(self, ctx, t):
        W, H = self.W, self.H
        t_home = self.word_time("home", line=0, default=1.5)
        t_slide = self.word_time("slides", line=1, default=self.dur * 0.35)
        t_some = self.line_start(2)
        t_pull = self.word_time("pulls", line=2, default=self.dur * 0.6)
        door = ramp(t, t_home - 0.2, t_home + 0.6)
        if door > 0:
            setc(ctx, "#e3a75a", 0.16 * door)
            ctx.move_to(0, 1520)
            ctx.line_to(260, self.HEM + 30)
            ctx.line_to(620, self.HEM + 30)
            ctx.line_to(760, H)
            ctx.line_to(0, H)
            ctx.close_path()
            ctx.fill()
            # her long shadow across the light
            setc(ctx, "#050302", 0.55 * door)
            ctx.move_to(120, H)
            ctx.curve_to(220, 1700, 300, 1500, 360, self.HEM + 40)
            ctx.line_to(410, self.HEM + 40)
            ctx.curve_to(400, 1520, 380, 1720, 330, H)
            ctx.close_path()
            ctx.fill()
            ctx.save()
            ctx.move_to(0, 0)
            ctx.line_to(W, 0)
            for x in range(W, -1, -12):
                ctx.line_to(x, self.hem_y(x))
            ctx.close_path()
            ctx.clip()
            ctx.set_source(rgrad(300, self.HEM, 0, 600, [(0, "#e3a75a", 0.18 * door), (1, "#e3a75a", 0)]))
            ctx.paint()
            ctx.restore()
        # envelope position
        ex0, ey0 = 1180, 1800
        ex1, ey1 = 560, self.HEM + 52
        k = ramp(t, t_slide - 0.2, t_slide + 1.5)
        pulled = ramp(t, t_pull, t_pull + 0.16)
        ex = ex0 + (ex1 - ex0) * k
        ey = ey0 + (ey1 - ey0) * k - 150 * pulled
        rot = -10 + 6 * k
        if k > 0 and pulled < 1:
            ctx.save()
            ctx.move_to(0, H)
            ctx.line_to(0, 0)
            ctx.line_to(W, 0)
            ctx.line_to(W, H)
            ctx.move_to(0, self.HEM - 40)
            for x in range(0, W + 1, 12):
                ctx.line_to(x, self.hem_y(x))
            ctx.line_to(W, self.HEM - 40)
            ctx.close_path()
            ctx.restore()
            ctx.save()
            ctx.new_path()
            for x in range(0, W + 1, 12):
                (ctx.move_to if x == 0 else ctx.line_to)(x, self.hem_y(x))
            ctx.line_to(W, H)
            ctx.line_to(0, H)
            ctx.close_path()
            ctx.clip()
            ctx.set_source(rgrad(ex, ey + 60, 0, 220, [(0, "#000000", 0.5), (1, "#000000", 0)]))
            ctx.paint()
            self._envelope(ctx, ex, ey, rot)
            # the pale fingertips
            fing = ramp(t, t_some, t_some + 0.9) * (1 - pulled)
            if fing > 0:
                ctx.set_line_cap(cairo.LINE_CAP_ROUND)
                ctx.set_line_join(cairo.LINE_JOIN_ROUND)
                for i, (dx, ang, lk) in enumerate(((-58, -16, 0.78), (-20, -5, 1.0), (16, 4, 1.06), (50, 14, 0.9))):
                    fx = ex + dx
                    fy = self.hem_y(fx) - 8
                    ln = (36 + 74 * fing) * lk
                    a1 = math.radians(90 + ang)
                    a2 = math.radians(90 + ang * 1.6 + 10 * fing)
                    mx, my = fx + math.cos(a1) * ln * 0.55, fy + math.sin(a1) * ln * 0.55
                    tx, ty = mx + math.cos(a2) * ln * 0.45, my + math.sin(a2) * ln * 0.45
                    for col, lw0, lw1 in (("#050505", 25, 19), ("#9a9b9f", 16, 10)):
                        setc(ctx, col, 1.0)
                        ctx.set_line_width(lw0)
                        ctx.move_to(fx, fy)
                        ctx.line_to(mx, my)
                        ctx.stroke()
                        ctx.set_line_width(lw1)
                        ctx.move_to(mx, my)
                        ctx.line_to(tx, ty)
                        ctx.stroke()
            ctx.restore()
        # her hand: in with the envelope, out before the fingers come
        hand_k = k * (1 - ramp(t, t_slide + 1.9, t_slide + 2.9))
        if hand_k > 0.01:
            hx = 1300 + (ex1 + 120 - 1300) * hand_k
            hy = 1980 + (ey1 + 40 - 1980) * hand_k
            setc(ctx, "#020202")
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.set_line_width(120)
            ctx.move_to(1350, 2100)
            ctx.line_to(hx + 70, hy + 40)
            ctx.stroke()
            ctx.save()
            ctx.translate(hx, hy)
            ctx.rotate(math.radians(-60))
            ctx.scale(1.0, 0.75)
            hand(ctx, 0, 0, 190, 0, "#020202", spread=0.45)
            ctx.restore()


class TwoForts(Scene):
    """Lamps on. The old fort on the left, a smaller new fort on the right with a pillow at
    its door; the mom's silhouette stands in the foreground. Camera drifts to the new
    fort at 'second'; at 'yours' a light clicks on inside the old fort and a head turns."""
    has_dynamic = True
    fog = 0.14
    vignette = 0.8
    BIG = (330, 1440, 600, 560)
    SMALL = (700, 1462, 400, 350)

    def camera(self, t):
        t_sec = self.word_time("second", line=0, default=1.0)
        k = ramp(t, t_sec, t_sec + 2.2)
        e = ramp(t, self.dur - 4.0, self.dur)
        z = 1.05 + 0.08 * k + 0.05 * e
        fx = 0.42 + 0.12 * k
        fy = 0.6 + 0.03 * k
        return z, fx, fy

    def static(self, ctx):
        W, H = self.W, self.H
        living_room(ctx, W, H, self.rng, floor_y=1430, warm=1.0, window=(380, 330, 300, 420))
        glow(ctx, 60, 1030, 700, "#f0b267", 0.3)
        setc(ctx, "#0b0806")
        ctx.rectangle(-10, 1150, 150, 290)
        ctx.fill()
        ctx.move_to(0, 1090)
        ctx.line_to(110, 1090)
        ctx.line_to(90, 1000)
        ctx.line_to(10, 1000)
        ctx.close_path()
        ctx.set_source(vgrad(ctx, 0, 1000, 0, 1090, [(0, "#ffd9a0", 1), (1, "#c27a32", 1)]))
        ctx.fill()
        cx, base, w, h = self.BIG
        cushion(ctx, cx - w / 2 - 40, base - 140, 210, 150, "#3a2f24")
        draw_fort(ctx, cx, base, w, h, "#a8977a", "#3f3629", self.rng)
        cx, base, w, h = self.SMALL
        cushion(ctx, cx + w / 2 - 120, base - 100, 170, 110, "#33291f")
        draw_fort(ctx, cx, base, w, h, "#b3a68e", "#4a4033", np.random.default_rng(8), stars=False)
        ctx.save()
        fort_path(ctx, cx, base, w, h)
        ctx.clip()
        setc(ctx, "#5c4f3d", 0.35)
        for i in range(-6, 7):
            ctx.rectangle(cx + i * 34, base - h, 12, h)
        ctx.fill()
        ctx.restore()
        draw_fort(ctx, cx, base, w, h, "#b3a68e", "#4a4033", np.random.default_rng(8), stars=False,
                  alpha=0.0, stick=False)
        opening_path(ctx, cx, base, w, h)
        setc(ctx, "#020202")
        ctx.fill()
        cushion(ctx, cx - 70, base - 46, 150, 56, "#cfc6b3")
        setc(ctx, "#8b8270", 0.6)
        ctx.set_line_width(3)
        ctx.move_to(cx - 60, base - 18)
        ctx.line_to(cx + 70, base - 22)
        ctx.stroke()

    def dynamic(self, ctx, t):
        t_smile = self.word_time("smiles", line=2, default=self.dur * 0.8)
        t_yours = self.word_time("yours", line=2, default=self.dur * 0.9)
        on = ramp(t, t_yours - 0.02, t_yours + 0.06)
        if on > 0:
            cx, base, w, h = self.BIG
            ctx.save()
            fort_path(ctx, cx, base, w, h)
            ctx.clip()
            ctx.set_source(rgrad(cx + 60, base - 160, 0, 420, [(0, "#ffe0a0", 0.75 * on), (0.4, "#e7a64e", 0.4 * on),
                                                                (1, "#e7a64e", 0)]))
            ctx.paint()
            # a head and shoulders against the sheet, turned toward the new fort
            bx = cx + 120
            for a, grow in ((0.3, 1.06), (0.8, 1.0)):
                ctx.save()
                ctx.translate(bx, base)
                ctx.scale(grow, grow)
                ctx.translate(-bx, -base)
                setc(ctx, "#120702", a * on)
                ctx.save()
                ctx.translate(bx + 16, base - 318)
                ctx.rotate(math.radians(22))
                ctx.scale(44, 56)
                ctx.arc(0, 0, 1, 0, TAU)
                ctx.restore()
                ctx.fill()
                ctx.move_to(bx - 20, base - 270)
                ctx.line_to(bx + 18, base - 270)
                ctx.line_to(bx + 24, base - 236)
                ctx.curve_to(bx + 80, base - 230, bx + 104, base - 212, bx + 108, base - 170)
                ctx.line_to(bx + 118, base)
                ctx.line_to(bx - 118, base)
                ctx.line_to(bx - 108, base - 170)
                ctx.curve_to(bx - 104, base - 212, bx - 80, base - 230, bx - 26, base - 236)
                ctx.close_path()
                ctx.fill()
                ctx.restore()
            ctx.restore()
            setc(ctx, "#000000", 0.9)
            opening_path(ctx, cx, base, w, h)
            ctx.fill()
        tilt = 8 * ramp(t, t_smile, t_smile + 0.8)
        self._mom(ctx, 1005, 720 + math.sin(t * 0.9) * 2, tilt)

    def _mom(self, ctx, cx, top, tilt):
        col = "#040302"
        setc(ctx, col)
        # hair bun and head, seen from behind
        ctx.save()
        ctx.translate(cx, top + 95)
        ctx.rotate(math.radians(-tilt))
        ctx.save()
        ctx.scale(72, 92)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.fill()
        ctx.arc(-8, -88, 36, 0, TAU)
        ctx.fill()
        ctx.restore()
        # neck, shoulders and coat
        ctx.move_to(cx - 34, top + 170)
        ctx.line_to(cx + 30, top + 170)
        ctx.line_to(cx + 40, top + 230)
        ctx.curve_to(cx + 150, top + 236, cx + 180, top + 262, cx + 190, top + 330)
        ctx.curve_to(cx + 205, top + 600, cx + 195, top + 900, cx + 215, top + 1300)
        ctx.line_to(cx - 220, top + 1300)
        ctx.curve_to(cx - 200, top + 900, cx - 210, top + 600, cx - 192, top + 330)
        ctx.curve_to(cx - 180, top + 262, cx - 140, top + 236, cx - 40, top + 230)
        ctx.close_path()
        ctx.fill()
        # faint warm rim light from the lamps
        setc(ctx, "#f0b267", 0.10)
        ctx.set_line_width(4)
        ctx.move_to(cx - 192, top + 330)
        ctx.curve_to(cx - 180, top + 262, cx - 140, top + 236, cx - 40, top + 230)
        ctx.stroke()


SCENES = {
    "window_across": WindowAcross,
    "glass_hands": GlassHands,
    "binoculars": Binoculars,
    "fort_room": FortRoom,
    "fort_glow": FortGlow,
    "envelope_slide": EnvelopeSlide,
    "two_forts": TwoForts,
    "end_card": EndCard,
}
