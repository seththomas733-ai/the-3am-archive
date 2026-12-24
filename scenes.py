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


# ----------------------------------------------------------------- File 006: Christmas lights
BULB_COLS = {"r": ("#ff3b2f", "#ffd9cf"), "g": ("#38f26a", "#dcffe3")}


def pine(ctx, x, base, h, w, col):
    """Layered pine silhouette."""
    setc(ctx, col)
    tiers = 5
    for i in range(tiers):
        ty = base - h + h * i / tiers
        tw = w * (0.35 + 0.65 * (i + 1) / tiers)
        ctx.move_to(x, ty - h * 0.06)
        ctx.line_to(x - tw / 2, ty + h / tiers * 1.25)
        ctx.line_to(x + tw / 2, ty + h / tiers * 1.25)
        ctx.close_path()
        ctx.fill()
    ctx.rectangle(x - w * 0.04, base - h * 0.05, w * 0.08, h * 0.08)
    ctx.fill()


def strand(spans, ya, sag, spacing, size, group, start_col=0):
    """Bulbs hung on a wire across consecutive (xa, xb) spans. Returns bulbs and the wire."""
    bulbs, wire = [], []
    k = start_col
    for xa, xb in spans:
        n = max(1, int(round((xb - xa) / spacing)))
        pts = []
        for j in range(0, 21):
            u = j / 20
            pts.append((xa + (xb - xa) * u, ya + sag * 4 * u * (1 - u)))
        wire.append(pts)
        for i in range(n):
            u = (i + 0.5) / n
            bulbs.append({"x": xa + (xb - xa) * u, "y": ya + sag * 4 * u * (1 - u) + size * 1.1,
                          "c": "rg"[k % 2], "s": size, "g": group})
            k += 1
    return bulbs, wire


# yard layout, in full-frame coordinates (the view through the cabin window)
FENCE_POSTS = [130, 225, 320, 415, 480, 600, 665, 760, 855, 950]
PORCH_POSTS = [110, 290, 470, 610, 790, 970]


def yard_bulbs():
    out = []
    spans = list(zip(FENCE_POSTS[:-1], FENCE_POSTS[1:]))
    b, _ = strand(spans, 918, 12, 21, 4.6, "fence")
    out += b
    spans = [(110, 290), (290, 470), (610, 790), (790, 970)]
    b, _ = strand(spans, 1287, 10, 30, 7.4, "porch", 1)
    out += b
    for k, nx in enumerate((470, 610)):
        for i, yy in enumerate((1322, 1356, 1390)):
            out.append({"x": nx + (6 if (i + k) % 2 else -6), "y": yy, "c": "rg"[(i + k) % 2], "s": 6.8,
                        "g": "newel"})
    spans = [(x, x + 110) for x in range(100, 970, 110)]
    b, _ = strand(spans, 404, 15, 26, 6.0, "eave")
    out += b
    return out


def draw_yard(ctx, W, H, seed=6):
    """Night yard seen from inside the cabin: sky, pines, snow, split-rail fence with a gate,
    porch railing and the porch eave. Everything except the bulbs themselves."""
    rng = np.random.default_rng(seed)
    ctx.set_source(vgrad(ctx, 0, 300, 0, 860, [(0, "#04060b", 1), (0.6, "#0b111b", 1), (1, "#162032", 1)]))
    ctx.rectangle(0, 0, W, 900)
    ctx.fill()
    for _ in range(70):
        setc(ctx, "#cfd8e6", float(rng.uniform(0.15, 0.5)))
        ctx.arc(float(rng.uniform(0, W)), float(rng.uniform(420, 700)), float(rng.uniform(0.8, 1.8)), 0, TAU)
        ctx.fill()
    # far and near pines
    x = -30.0
    while x < W + 40:
        pine(ctx, x, 845, float(rng.uniform(150, 230)), float(rng.uniform(70, 110)), "#0a0f17")
        x += float(rng.uniform(34, 60))
    x = -10.0
    while x < W + 40:
        pine(ctx, x, 860, float(rng.uniform(200, 320)), float(rng.uniform(90, 140)), "#05070b")
        x += float(rng.uniform(60, 110))
    # snow field
    ctx.set_source(vgrad(ctx, 0, 840, 0, 1520, [(0, "#1a2333", 1), (0.45, "#273246", 1), (1, "#33405a", 1)]))
    ctx.rectangle(0, 845, W, H - 845)
    ctx.fill()
    for _ in range(14):
        cx, cy = float(rng.uniform(0, W)), float(rng.uniform(880, 1260))
        ctx.save()
        ctx.translate(cx, cy)
        ctx.scale(1.0, 0.12)
        ctx.set_source(rgrad(0, 0, 0, float(rng.uniform(120, 260)),
                             [(0, "#4a5874", 0.35), (1, "#4a5874", 0)]))
        ctx.arc(0, 0, 300, 0, TAU)
        ctx.fill()
        ctx.restore()
    # the buried path from the gate to the porch steps: smooth, untouched
    ctx.set_source(vgrad(ctx, 0, 1010, 0, 1440, [(0, "#3a4763", 0.0), (1, "#3d4a66", 0.55)]))
    ctx.move_to(505, 1012)
    ctx.line_to(575, 1012)
    ctx.line_to(640, 1440)
    ctx.line_to(440, 1440)
    ctx.close_path()
    ctx.fill()
    # colour pools on the snow under the fence and on the porch
    for b in yard_bulbs():
        col = BULB_COLS[b["c"]][0]
        if b["g"] == "fence":
            ctx.save()
            ctx.translate(b["x"], 1022)
            ctx.scale(1.0, 0.3)
            glow(ctx, 0, 0, 46, col, 0.2)
            ctx.restore()
    # fence
    wood = "#0a0c11"
    setc(ctx, wood)
    for px in FENCE_POSTS:
        top = 880 if px in (480, 600) else 905
        ctx.rectangle(px - 7, top, 14, 1016 - top)
    ctx.fill()
    for ry in (926, 972):
        ctx.rectangle(120, ry, 360, 9)
        ctx.rectangle(600, ry, 360, 9)
    ctx.fill()
    # gate: frame and brace
    ctx.set_line_width(8)
    ctx.rectangle(488, 924, 104, 62)
    ctx.stroke()
    ctx.move_to(490, 986)
    ctx.line_to(590, 926)
    ctx.stroke()
    setc(ctx, "#c9d3e2", 0.35)
    for ry in (926, 972):
        ctx.rectangle(120, ry - 2, 360, 2.5)
        ctx.rectangle(600, ry - 2, 360, 2.5)
    for px in FENCE_POSTS:
        top = 880 if px in (480, 600) else 905
        ctx.rectangle(px - 8, top - 3, 16, 4)
    ctx.fill()
    # fence strand wire
    _, wire = strand(list(zip(FENCE_POSTS[:-1], FENCE_POSTS[1:])), 918, 12, 21, 4.6, "fence")
    setc(ctx, "#030304", 0.9)
    ctx.set_line_width(1.6)
    for pts in wire:
        ctx.move_to(*pts[0])
        for q in pts[1:]:
            ctx.line_to(*q)
        ctx.stroke()
    # porch: deck, railing, balusters, newel posts
    ctx.set_source(vgrad(ctx, 0, 1430, 0, 1530, [(0, "#0d0e12", 1), (1, "#050608", 1)]))
    ctx.rectangle(0, 1432, W, 120)
    ctx.fill()
    setc(ctx, "#2a3346", 0.5)
    ctx.rectangle(0, 1430, 470, 4)
    ctx.rectangle(610, 1430, W - 610, 4)
    ctx.fill()
    setc(ctx, "#08090c")
    for a, b2 in ((0, 470), (610, W)):
        ctx.rectangle(a, 1290, b2 - a, 16)
        ctx.rectangle(a, 1408, b2 - a, 12)
        xx = a + 18
        while xx < b2 - 10:
            ctx.rectangle(xx, 1306, 9, 104)
            xx += 34
    for px in PORCH_POSTS:
        top = 1262 if px in (470, 610) else 1276
        ctx.rectangle(px - 12, top, 24, 1432 - top)
    ctx.fill()
    setc(ctx, "#d5dde9", 0.4)
    ctx.rectangle(0, 1287, 470, 3)
    ctx.rectangle(610, 1287, W - 610, 3)
    for px in (470, 610):
        ctx.rectangle(px - 13, 1259, 26, 4)
    ctx.fill()
    _, wire = strand([(110, 290), (290, 470), (610, 790), (790, 970)], 1287, 10, 30, 7.4, "porch")
    setc(ctx, "#020203", 0.95)
    ctx.set_line_width(2.2)
    for pts in wire:
        ctx.move_to(*pts[0])
        for q in pts[1:]:
            ctx.line_to(*q)
        ctx.stroke()
    # eave of the porch roof, top of the view
    setc(ctx, "#030406")
    ctx.rectangle(0, 300, W, 98)
    ctx.fill()
    setc(ctx, "#1c2332", 0.8)
    ctx.rectangle(0, 396, W, 3)
    ctx.fill()
    _, wire = strand([(x, x + 110) for x in range(100, 970, 110)], 404, 15, 26, 6.0, "eave")
    setc(ctx, "#020203", 0.95)
    ctx.set_line_width(1.8)
    for pts in wire:
        ctx.move_to(*pts[0])
        for q in pts[1:]:
            ctx.line_to(*q)
        ctx.stroke()


def draw_bulb(ctx, b, scale=1.0, a=1.0, cx=0.0, cy=0.0):
    x, y = cx + b["x"] * scale, cy + b["y"] * scale
    s = b["s"] * scale
    col, core = BULB_COLS[b["c"]]
    glow(ctx, x, y, s * 5.2, col, 0.5 * a)
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(s, s * 1.35)
    setc(ctx, col, 0.95 * a)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.fill()
    ctx.restore()
    setc(ctx, core, 0.9 * a)
    ctx.arc(x, y - s * 0.15, s * 0.45, 0, TAU)
    ctx.fill()


class FenceLights(Scene):
    """Through the cabin's front window: snowy yard, fence along the tree line, porch railing
    and eave, all strung with red and green bulbs. A soft dark gap (something between the
    narrator and the glass) slides along the fence and hides the bulbs behind it.
    params.phase 1: lamp on, gap drifts from the left end of the fence toward the gate.
    params.phase 2: lamp off at the word 'off'; gap reaches the gate, the porch railing
    ('porch'), the steps ('steps'), widens on 'Three' / 'Five' / 'Eight', keeps growing, and
    vanishes on 'once' (every bulb back on); then the camera pushes into the untouched snow."""
    has_dynamic = True
    fog = 0.22
    vignette = 0.7
    grain = 0.9
    PANES = [(110, 360, 420, 328), (550, 360, 420, 328), (110, 712, 420, 808), (550, 712, 420, 808)]

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.phase = int(self.p.get("phase", 1))
        self.bulbs = yard_bulbs()
        r = np.random.default_rng(66)
        self.flakes = [(float(r.uniform(100, 980)), float(r.uniform(0, 1500)), float(r.uniform(28, 70)),
                        float(r.uniform(1.0, 3.2)), float(r.uniform(0, TAU))) for _ in range(110)]
        if self.phase == 2:
            self.t_off = self.word_time("off", line=0, default=1.5)
            self.t_gate = self.word_time("gate", line=1, default=self.line_start(1) + 1)
            self.t_porch = self.word_time("porch", line=1, default=self.t_gate + 1)
            self.t_steps = self.word_time("steps", line=1, default=self.t_porch + 1)
            self.t_3 = self.word_time("three", line=2, default=self.line_start(2) + 1)
            self.t_5 = self.word_time("five", line=2, default=self.t_3 + 0.8)
            self.t_8 = self.word_time("eight", line=2, default=self.t_5 + 0.8)
            self.t_close = self.line_start(3)
            self.t_once = self.word_time("once", line=4, default=self.line_start(4) + 0.6)
            self.t_snow = self.line_start(5)

    # gap position (centre x, centre y, half width, half height) in frame coordinates
    def gap(self, t):
        if self.phase == 1:
            k = smooth(t / max(self.dur, 0.1)) * 0.6 + 0.4 * t / max(self.dur, 0.1)
            return 160 + (430 - 160) * k, 948, 25, 70
        if t >= self.t_once:
            return None
        cx, cy, rx, ry = 430, 948, 25, 70
        k = ramp(t, 0, self.t_gate)
        cx = 430 + 110 * k
        k = ramp(t, self.t_porch - 0.1, self.t_porch + 0.5)
        cx, cy, rx, ry = cx + (380 - cx) * k, cy + (1330 - cy) * k, rx + (36 - rx) * k, ry + (120 - ry) * k
        k = ramp(t, self.t_steps - 0.1, self.t_steps + 0.5)
        cx, cy = cx + (540 - cx) * k, cy + (1338 - cy) * k
        for tw, target in ((self.t_3, 52), (self.t_5, 80), (self.t_8, 124)):
            k = ramp(t, tw - 0.05, tw + 0.25)
            rx = rx + (target - rx) * k
            ry = ry + (target * 2.3 + 20 - ry) * k
        k = ramp(t, self.t_close, self.t_once)
        rx, ry, cy = rx + 44 * k, ry + 90 * k, cy - 40 * k
        return cx, cy, rx, ry

    def camera(self, t):
        if self.phase == 1:
            k = smooth(t / max(self.dur, 0.01))
            return 1.0 + 0.07 * k, 0.5, 0.52 - 0.02 * k
        z = 1.05 + 0.05 * ramp(t, 0, self.t_once)
        fx, fy = 0.5, 0.5 + 0.035 * ramp(t, self.t_porch, self.t_close)
        k = ramp(t, self.t_snow, self.t_snow + 3.2)
        return z + (1.38 - z) * k, fx + (0.37 - fx) * k, fy + (1110 / 1920 - fy) * k

    def static(self, ctx):
        W, H = self.W, self.H
        draw_yard(ctx, W, H, self.p.get("seed", 6))
        # the dark cabin room around the window
        ctx.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
        ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#050608", 1), (0.5, "#0a0b0f", 1), (1, "#040405", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.rectangle(110, 360, 860, 1160)
        ctx.fill()
        ctx.set_fill_rule(cairo.FILL_RULE_WINDING)
        # log wall seams
        setc(ctx, "#020203", 0.9)
        for yy in range(30, H, 62):
            if 330 < yy < 1550:
                ctx.rectangle(0, yy, 82, 3)
                ctx.rectangle(998, yy, 82, 3)
            else:
                ctx.rectangle(0, yy, W, 3)
        ctx.fill()
        self._bars(ctx)
        ctx.set_source(vgrad(ctx, 0, 1520, 0, 1590, [(0, "#2b2232", 1), (1, "#060608", 1)]))
        ctx.rectangle(80, 1520, 920, 66)
        ctx.fill()

    def _bars(self, ctx):
        setc(ctx, "#0b0c10")
        ctx.rectangle(96, 346, 888, 18)
        ctx.rectangle(96, 1516, 888, 18)
        ctx.rectangle(96, 346, 18, 1188)
        ctx.rectangle(966, 346, 18, 1188)
        ctx.rectangle(530, 346, 20, 1188)
        ctx.rectangle(96, 688, 888, 24)
        ctx.fill()
        setc(ctx, "#3a2c3c", 0.35)
        ctx.rectangle(114, 712, 416, 2)
        ctx.rectangle(550, 712, 416, 2)
        ctx.fill()

    def _clip_panes(self, ctx):
        for x, y, w, h in self.PANES:
            ctx.rectangle(x, y, w, h)
        ctx.clip()

    def dynamic(self, ctx, t):
        g = self.gap(t)
        ctx.save()
        self._clip_panes(ctx)
        for b in self.bulbs:
            if g is not None:
                d = ((b["x"] - g[0]) / g[2]) ** 2 + ((b["y"] - g[1]) / g[3]) ** 2
                if d < 1.0:
                    continue
            flick = 0.93 + 0.07 * math.sin(t * 9.0 + b["x"] * 0.37)
            draw_bulb(ctx, b, a=flick)
        # falling snow
        for fx0, fy0, sp, r, ph in self.flakes:
            y = (fy0 + sp * t) % 1250 + 330
            x = fx0 + 14 * math.sin(t * 0.8 + ph)
            setc(ctx, "#dfe7f2", 0.42)
            ctx.arc(x, y, r, 0, TAU)
            ctx.fill()
        # lamp reflection on the glass
        lamp = 1.0
        if self.phase == 2:
            lamp = 1.0 - ramp(t, self.t_off, self.t_off + 0.06)
        if lamp > 0.001:
            glow(ctx, 820, 1330, 260, "#ffb766", 0.16 * lamp)
            setc(ctx, "#ffcf8a", 0.09 * lamp)
            ctx.move_to(785, 1250)
            ctx.line_to(855, 1250)
            ctx.line_to(880, 1310)
            ctx.line_to(760, 1310)
            ctx.close_path()
            ctx.fill()
        # the gap: whatever is between the narrator and the glass
        if g is not None:
            cx, cy, rx, ry = g
            ctx.save()
            ctx.translate(cx, cy)
            ctx.scale(rx * 1.4, ry * 1.4)
            ctx.set_source(rgrad(0, 0, 0, 1, [(0, "#020203", 0.9), (0.5, "#020203", 0.8),
                                              (0.72, "#020203", 0.5), (1, "#020203", 0)]))
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.fill()
            ctx.restore()
        ctx.restore()
        if lamp > 0.001:
            ctx.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
            ctx.set_source(rgrad(900, 1500, 50, 900, [(0, "#ffae5c", 0.2 * lamp), (1, "#ffae5c", 0)]))
            ctx.rectangle(0, 0, self.W, self.H)
            ctx.rectangle(114, 364, 852, 1152)
            ctx.fill()
            ctx.set_fill_rule(cairo.FILL_RULE_WINDING)


class RoomWindow(Scene):
    """Inside the dark log cabin, from behind the narrator's armchair: the front window with
    the yard's red and green bulbs, the switched-off floor lamp. Something tall walks along
    the window inside the room (from line 1, flaring on 'inside'), then comes toward the
    chair (line 2 on), hiding more and more bulbs until, at 'single', none are left."""
    has_dynamic = True
    fog = 0.1
    vignette = 0.85
    grain = 1.0
    WX, WY, WS = 300, 460, 480 / 860
    SY0 = 430          # top of the yard view inside the window (below the porch eave)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        s = self.WS
        self.bulbs = []
        for b in yard_bulbs():
            if b["g"] == "eave":
                continue
            self.bulbs.append({**b, "x": self.WX + (b["x"] - 110) * s, "y": self.WY + (b["y"] - self.SY0) * s,
                               "s": b["s"] * s * 1.15})
        self.t1 = self.line_start(1)
        self.t_in = self.word_time("inside", line=1, default=self.t1 + 1.5)
        self.t2 = self.line_start(2)
        self.t4 = self.line_start(4)
        self.t_single = self.word_time("single", line=4, default=self.t4 + 1.2)

    def camera(self, t):
        k = smooth(t / max(self.dur, 0.01))
        z = 1.0 + 0.1 * k + 0.03 * ramp(t, self.t4, self.t_single)
        return z, 0.5, 0.5 - 0.03 * k

    def win_rect(self):
        return self.WX, self.WY, 480, (1520 - self.SY0) * self.WS

    def static(self, ctx):
        W, H = self.W, self.H
        wx, wy, ww, wh = self.win_rect()
        s = self.WS
        # outside, scaled into the window
        ctx.save()
        ctx.rectangle(wx, wy, ww, wh)
        ctx.clip()
        ctx.translate(wx, wy)
        ctx.scale(s, s)
        ctx.translate(-110, -self.SY0)
        draw_yard(ctx, W, H, self.p.get("seed", 6))
        ctx.restore()
        # log wall
        ctx.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
        setc(ctx, "#07080b")
        ctx.rectangle(0, 0, W, 1250)
        ctx.rectangle(wx, wy, ww, wh)
        ctx.fill()
        ctx.set_fill_rule(cairo.FILL_RULE_WINDING)
        ctx.save()
        ctx.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
        ctx.rectangle(0, 0, W, 1250)
        ctx.rectangle(wx - 26, wy - 26, ww + 52, wh + 52)
        ctx.clip()
        for yy in range(0, 1250, 58):
            ctx.set_source(vgrad(ctx, 0, yy, 0, yy + 58, [(0, "#0d0e12", 1), (0.5, "#0a0b0e", 1), (1, "#040405", 1)]))
            ctx.rectangle(0, yy, W, 58)
            ctx.fill()
            setc(ctx, "#010101", 0.9)
            ctx.rectangle(0, yy + 55, W, 3)
            ctx.fill()
        ctx.restore()
        # window light falling across the floor
        ctx.set_source(vgrad(ctx, 0, 1250, 0, H, [(0, "#08080a", 1), (1, "#030304", 1)]))
        ctx.rectangle(0, 1250, W, H - 1250)
        ctx.fill()
        setc(ctx, "#000000", 0.6)
        for i in range(-6, 8):
            ctx.move_to(540 + i * 40, 1250)
            ctx.line_to(540 + i * 170, H)
            ctx.set_line_width(2)
            ctx.stroke()
        for col, dx in (("#ff3b2f", -90), ("#38f26a", 90)):
            ctx.save()
            ctx.move_to(wx + 10, 1252)
            ctx.line_to(wx + ww - 10, 1252)
            ctx.line_to(wx + ww + 200 + dx, 1760)
            ctx.line_to(wx - 200 + dx, 1760)
            ctx.close_path()
            ctx.clip()
            ctx.set_source(vgrad(ctx, 0, 1250, 0, 1760, [(0, col, 0.1), (1, col, 0.0)]))
            ctx.paint()
            ctx.restore()
        setc(ctx, "#020203")
        ctx.rectangle(0, 1246, W, 8)
        ctx.fill()
        # window casing and sill
        setc(ctx, "#0e0f13")
        ctx.rectangle(wx - 26, wy - 26, ww + 52, 26)
        ctx.rectangle(wx - 26, wy, 26, wh)
        ctx.rectangle(wx + ww, wy, 26, wh)
        ctx.fill()
        ctx.set_source(vgrad(ctx, 0, wy + wh, 0, wy + wh + 36, [(0, "#2c2430", 1), (1, "#09090b", 1)]))
        ctx.rectangle(wx - 40, wy + wh, ww + 80, 34)
        ctx.fill()
        # the switched-off floor lamp
        setc(ctx, "#030304")
        ctx.rectangle(888, 760, 9, 486)
        ctx.fill()
        ctx.save()
        ctx.translate(892, 1248)
        ctx.scale(1, 0.25)
        ctx.arc(0, 0, 54, 0, TAU)
        ctx.restore()
        ctx.fill()
        ctx.move_to(838, 680)
        ctx.line_to(946, 680)
        ctx.line_to(978, 770)
        ctx.line_to(806, 770)
        ctx.close_path()
        ctx.fill()
        setc(ctx, "#3b2a3a", 0.4)
        ctx.set_line_width(2)
        ctx.move_to(838, 680)
        ctx.line_to(806, 770)
        ctx.stroke()
        # a small unlit tree in the corner
        pine(ctx, 150, 1250, 470, 230, "#030304")

    def thing(self, t):
        """(cx, top, height, width factor) of the tall shape."""
        feet, ht, wk = 1250.0, 790.0, 1.0
        cx = 150.0 + (430 - 150) * ramp(t, self.t1, self.t2 + 0.3)
        k = ramp(t, self.t2, self.t4 + 0.4)
        cx += (540 - cx) * k
        feet += (1640 - feet) * k
        ht += (1320 - ht) * k
        wk += (1.55 - wk) * k
        k = ramp(t, self.t4, self.t_single)
        feet += 200 * k
        ht += 200 * k
        wk += 0.4 * k
        cx += 3 * math.sin(t * 0.9)
        return cx, feet - ht, ht, wk

    def thing_parts(self, cx, top, ht, wk):
        sw = 0.075 * ht * wk
        parts = []

        def head(c):
            c.save()
            c.translate(cx + 0.006 * ht, top + 0.062 * ht)
            c.rotate(math.radians(-6))
            c.scale(0.043 * ht * min(wk, 1.3), 0.064 * ht)
            c.arc(0, 0, 1, 0, TAU)
            c.restore()

        def body(c):
            c.move_to(cx - 0.02 * ht, top + 0.11 * ht)
            c.line_to(cx - 0.025 * ht, top + 0.145 * ht)
            c.curve_to(cx - sw * 0.6, top + 0.15 * ht, cx - sw, top + 0.16 * ht, cx - sw, top + 0.2 * ht)
            c.line_to(cx - sw * 1.08, top + 0.55 * ht)
            c.line_to(cx - sw * 1.18, top + ht)
            c.curve_to(cx - sw * 0.6, top + ht * 1.012, cx + sw * 0.6, top + ht * 1.012, cx + sw * 1.18, top + ht)
            c.line_to(cx + sw * 1.08, top + 0.55 * ht)
            c.line_to(cx + sw, top + 0.2 * ht)
            c.curve_to(cx + sw, top + 0.16 * ht, cx + sw * 0.6, top + 0.15 * ht, cx + 0.025 * ht, top + 0.145 * ht)
            c.line_to(cx + 0.02 * ht, top + 0.11 * ht)
            c.close_path()

        def arm(side):
            def f(c):
                x0 = cx + side * sw * 0.98
                c.move_to(x0, top + 0.17 * ht)
                c.line_to(x0 + side * 0.03 * ht, top + 0.2 * ht)
                c.line_to(cx + side * (sw * 1.12 + 0.026 * ht), top + 0.82 * ht)
                c.line_to(cx + side * (sw * 1.12 + 0.01 * ht), top + 0.9 * ht)
                c.line_to(cx + side * (sw * 1.1 - 0.004 * ht), top + 0.82 * ht)
                c.line_to(cx + side * sw * 1.0, top + 0.3 * ht)
                c.close_path()
            return f

        parts = [head, body, arm(-1), arm(1)]
        return parts

    def dynamic(self, ctx, t):
        wx, wy, ww, wh = self.win_rect()
        cx, top, ht, wk = self.thing(t)
        parts = self.thing_parts(cx, top, ht, wk)
        hidden = set()
        for i, b in enumerate(self.bulbs):
            for p in parts:
                p(ctx)
                inside = ctx.in_fill(b["x"], b["y"])
                ctx.new_path()
                if inside:
                    hidden.add(i)
                    break
        if t >= self.t_single:
            hidden = set(range(len(self.bulbs)))
        ctx.save()
        ctx.rectangle(wx, wy, ww, wh)
        ctx.clip()
        for i, b in enumerate(self.bulbs):
            if i in hidden:
                continue
            draw_bulb(ctx, b, a=0.93 + 0.07 * math.sin(t * 9.0 + b["x"]))
        ctx.restore()
        # mullions
        s = self.WS
        setc(ctx, "#0e0f13")
        ctx.rectangle(wx + (530 - 110) * s, wy, 20 * s + 1, wh)
        ctx.rectangle(wx, wy + (688 - self.SY0) * s, ww, 24 * s + 1)
        ctx.fill()
        # rim light where the shape stands against the window
        rim = 0.28 + 0.3 * ramp(t, self.t_in - 0.05, self.t_in + 0.15) * (1 - 0.6 * ramp(t, self.t_in + 0.3, self.t_in + 2.0))
        rim *= 1 - 0.35 * ramp(t, self.t_single, self.t_single + 1.0)
        ctx.save()
        ctx.rectangle(wx - 30, wy - 30, ww + 60, wh + 60)
        ctx.clip()
        for p, col in ((parts[0], "#7a3a4a"), (parts[1], "#6a3b52"), (parts[2], "#8a2e2a"), (parts[3], "#2f7a45")):
            p(ctx)
            setc(ctx, col, rim)
            ctx.set_line_width(7)
            ctx.stroke()
        ctx.restore()
        for p in parts:
            p(ctx)
            setc(ctx, "#010102")
            ctx.fill()
        # the armchair and the narrator, from behind
        ncol = "#020203"
        setc(ctx, ncol)
        ctx.save()
        ctx.translate(540, 1318)
        ctx.scale(64, 76)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.fill()
        ctx.move_to(470, 1380)
        ctx.curve_to(480, 1395, 600, 1395, 610, 1380)
        ctx.line_to(700, 1440)
        ctx.line_to(380, 1440)
        ctx.close_path()
        ctx.fill()
        setc(ctx, "#030304")
        ctx.move_to(250, 1920)
        ctx.line_to(250, 1470)
        ctx.curve_to(250, 1400, 330, 1392, 540, 1392)
        ctx.curve_to(750, 1392, 830, 1400, 830, 1470)
        ctx.line_to(830, 1920)
        ctx.close_path()
        ctx.fill()
        for side in (-1, 1):
            x0 = 540 + side * 290
            ctx.move_to(x0, 1920)
            ctx.line_to(x0, 1560)
            ctx.curve_to(x0, 1520, x0 + side * 70, 1520, x0 + side * 70, 1560)
            ctx.line_to(x0 + side * 70, 1920)
            ctx.close_path()
            ctx.fill()
        setc(ctx, "#4a3346", 0.35 * (1 - 0.8 * ramp(t, self.t_single, self.t_single + 1)))
        ctx.set_line_width(2.5)
        ctx.move_to(262, 1450)
        ctx.curve_to(270, 1405, 340, 1398, 540, 1398)
        ctx.curve_to(740, 1398, 810, 1405, 818, 1450)
        ctx.stroke()


SCENES = {
    "window_across": WindowAcross,
    "glass_hands": GlassHands,
    "binoculars": Binoculars,
    "end_card": EndCard,
    "fence_lights": FenceLights,
    "room_window": RoomWindow,
}
