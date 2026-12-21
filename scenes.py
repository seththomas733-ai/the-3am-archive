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



# ================================================================ File 004: mile marker 88
HAZ_P = 0.72          # hazard / turn-signal period in seconds (matches the blinker sfx)
PAINTS = ["#5d6068", "#5a2222", "#2c3a55", "#4b5245", "#6b6152", "#3a3a3e"]


def blink(t, t0=0.0, p=HAZ_P):
    """Bulb-like on/off: 1 for the first half of each period (phase anchored at t0)."""
    ph = ((t - t0) / p) % 1.0
    if ph < 0.5:
        return min(1.0, ph / 0.05)
    return max(0.0, 1.0 - (ph - 0.5) / 0.09)


def mixc(a, b, k):
    ca, cb = hexc(a), hexc(b)
    k = min(max(k, 0.0), 1.0)
    return tuple(ca[i] + (cb[i] - ca[i]) * k for i in range(3))


def setrgb(ctx, rgb, a=1.0):
    ctx.set_source_rgba(rgb[0], rgb[1], rgb[2], a)


def quad(ctx, pts):
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    ctx.close_path()


def star_field(ctx, rng, W, y0, y1, n=170):
    for _ in range(n):
        x, y = rng.uniform(0, W), rng.uniform(y0, y1)
        a = rng.uniform(0.12, 0.55) * (1 - 0.6 * (y - y0) / (y1 - y0))
        setc(ctx, "#d4dcff", a)
        ctx.arc(x, y, rng.uniform(0.7, 1.9), 0, TAU)
        ctx.fill()


def wheat_strokes(ctx, rng, W, y0, y1, n, cols, amax=0.8, lmax=38, wmax=3.0):
    """Short leaning strokes for a wheat field; longer and thicker toward y1."""
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for _ in range(n):
        k = rng.random() ** 0.8
        y = y0 + (y1 - y0) * k
        L = 2 + lmax * k ** 1.6
        x = rng.uniform(-20, W + 20)
        setc(ctx, cols[rng.integers(len(cols))], (0.25 + 0.6 * rng.random()) * amax)
        ctx.set_line_width(0.6 + wmax * k)
        ctx.move_to(x, y)
        ctx.line_to(x + L * rng.uniform(-0.35, 0.35), y - L)
        ctx.stroke()


class Proj:
    """Pinhole camera over a flat road. X right, Y up, Z forward (metres)."""

    def __init__(self, hy=760, vx=540, f=900, camh=1.25):
        self.hy, self.vx, self.f, self.camh = hy, vx, f, camh

    def __call__(self, X, Y, Z):
        Z = max(Z, 0.35)
        return (self.vx + self.f * X / Z, self.hy + self.f * (self.camh - Y) / Z)

    def s(self, Z):
        return self.f / max(Z, 0.35)


def car3d(ctx, P, xc, zr, lum, haz, door=55.0, dome=0.0, paint="#62656d"):
    """Sedan parked on the right shoulder, seen from behind and to its left.
    lum = how much our headlights reach it (0..1), haz = hazard lamp brightness 0..1,
    door = driver door open angle in degrees, dome = interior light 0..1."""
    xl, xr = xc - 0.9, xc + 0.9
    pr = hexc(paint)
    rear = mixc("#050608", paint, lum)
    side = tuple(c * 0.45 for c in mixc("#050608", paint, lum))
    top = mixc("#06070a", "#3d4047", lum)
    glass = mixc("#020203", "#15171c", lum)
    warm = hexc("#ffcf86")
    # shadow
    setc(ctx, "#000000", 0.55)
    quad(ctx, [P(xl - 0.15, 0, zr - 0.1), P(xr + 0.15, 0, zr - 0.1), P(xr + 0.15, 0, zr + 4.6), P(xl - 0.15, 0, zr + 4.6)])
    ctx.fill()
    # side panel + wheels
    setrgb(ctx, side)
    quad(ctx, [P(xl, 0.22, zr), P(xl, 0.95, zr + 0.1), P(xl, 0.95, zr + 4.5), P(xl, 0.25, zr + 4.5)])
    ctx.fill()
    setc(ctx, "#010101")
    for zc in (zr + 0.85, zr + 3.65):
        quad(ctx, [P(xl - 0.01, 0.0, zc - 0.33), P(xl - 0.01, 0.62, zc - 0.33), P(xl - 0.01, 0.62, zc + 0.33), P(xl - 0.01, 0.0, zc + 0.33)])
        ctx.fill()
    # cabin side glass (lit by the dome light when the door is open)
    g = tuple(glass[i] + (warm[i] - glass[i]) * 0.14 * dome for i in range(3))
    setrgb(ctx, g)
    quad(ctx, [P(xl + 0.12, 0.95, zr + 1.1), P(xl + 0.2, 1.42, zr + 1.6), P(xl + 0.2, 1.42, zr + 3.0), P(xl + 0.12, 0.95, zr + 3.5)])
    ctx.fill()
    # roof (only when the camera is above it)
    if P.camh > 1.42:
        setrgb(ctx, top)
        quad(ctx, [P(xl + 0.2, 1.42, zr + 1.6), P(xr - 0.2, 1.42, zr + 1.6), P(xr - 0.2, 1.42, zr + 3.0), P(xl + 0.2, 1.42, zr + 3.0)])
        ctx.fill()
    if dome > 0:
        cx, cy = P(xc - 0.2, 1.15, zr + 2.4)
        glow(ctx, cx, cy, P.s(zr + 2.4) * 1.1, "#ffc878", 0.35 * dome)
    # open driver door, hinged at its front edge
    if door > 0:
        zh = zr + 3.05
        a = math.radians(door)
        xe, ze = xl - math.sin(a) * 1.05, zh - math.cos(a) * 1.05
        inner = mixc("#040404", "#2e2b27", lum * 0.8)
        setrgb(ctx, inner)
        quad(ctx, [P(xl, 0.3, zh), P(xl, 1.36, zh - 0.15), P(xe, 1.3, ze), P(xe, 0.32, ze)])
        ctx.fill()
        setrgb(ctx, mixc("#060606", "#8f897c", lum))
        ctx.set_line_width(max(1.0, P.s(ze) * 0.035))
        ctx.move_to(*P(xe, 0.32, ze))
        ctx.line_to(*P(xe, 1.3, ze))
        ctx.line_to(*P(xl, 1.36, zh - 0.15))
        ctx.stroke()
        setrgb(ctx, g)
        quad(ctx, [P(xl, 0.98, zh - 0.05), P(xl, 1.33, zh - 0.17), P(xe + 0.05 * math.sin(a), 1.28, ze + 0.1), P(xe, 0.98, ze)])
        ctx.fill()
    # trunk lid
    setrgb(ctx, top)
    quad(ctx, [P(xl, 0.95, zr + 0.1), P(xr, 0.95, zr + 0.1), P(xr, 0.95, zr + 1.15), P(xl, 0.95, zr + 1.15)])
    ctx.fill()
    # rear window
    setrgb(ctx, g)
    quad(ctx, [P(xl + 0.12, 0.95, zr + 1.12), P(xr - 0.12, 0.95, zr + 1.12), P(xr - 0.2, 1.42, zr + 1.6), P(xl + 0.2, 1.42, zr + 1.6)])
    ctx.fill()
    # rear face and bumper
    setrgb(ctx, rear)
    quad(ctx, [P(xl, 0.22, zr), P(xr, 0.22, zr), P(xr, 0.95, zr + 0.1), P(xl, 0.95, zr + 0.1)])
    ctx.fill()
    setrgb(ctx, mixc("#030304", "#2a2c31", lum))
    quad(ctx, [P(xl, 0.22, zr - 0.02), P(xr, 0.22, zr - 0.02), P(xr, 0.42, zr - 0.02), P(xl, 0.42, zr - 0.02)])
    ctx.fill()
    # plate
    setrgb(ctx, mixc("#0b0b0a", "#bdb8aa", lum))
    quad(ctx, [P(xc - 0.16, 0.45, zr - 0.01), P(xc + 0.16, 0.45, zr - 0.01), P(xc + 0.16, 0.61, zr - 0.01), P(xc - 0.16, 0.61, zr - 0.01)])
    ctx.fill()
    # tail lamps: dim red, amber when the hazards fire
    for x0, x1 in ((xl + 0.04, xl + 0.36), (xr - 0.36, xr - 0.04)):
        lamp = mixc("#2a0505", "#ffb236", haz)
        setrgb(ctx, lamp)
        quad(ctx, [P(x0, 0.66, zr + 0.02), P(x1, 0.66, zr + 0.02), P(x1, 0.86, zr + 0.06), P(x0, 0.86, zr + 0.06)])
        ctx.fill()
        if haz > 0.02:
            gx, gy = P((x0 + x1) / 2, 0.76, zr)
            glow(ctx, gx, gy, P.s(zr) * 0.55, "#ff9a1c", 0.45 * haz)


def mile_sign(ctx, P, X, Z, lum, num="88"):
    s = P.s(Z)
    setrgb(ctx, mixc("#050505", "#6d6a62", lum))
    quad(ctx, [P(X - 0.03, 0, Z), P(X + 0.03, 0, Z), P(X + 0.03, 1.25, Z), P(X - 0.03, 1.25, Z)])
    ctx.fill()
    x0, y0 = P(X - 0.27, 2.15, Z)
    x1, y1 = P(X + 0.27, 1.2, Z)
    w, h = x1 - x0, y1 - y0
    setrgb(ctx, mixc("#020a05", "#e9efe8", lum))
    ctx.rectangle(x0, y0, w, h)
    ctx.fill()
    setrgb(ctx, mixc("#021008", "#13804a", lum))
    ctx.rectangle(x0 + w * 0.07, y0 + w * 0.07, w * 0.86, h - w * 0.14)
    ctx.fill()
    if s * 0.5 < 14:
        return
    ink = mixc("#020a05", "#f2f5ef", lum)
    setrgb(ctx, ink)
    ctx.select_font_face("Anton")
    ctx.set_font_size(h * 0.17)
    e = extents(ctx, "MILE")
    ctx.move_to(x0 + w / 2 - e.width / 2 - e.x_bearing, y0 + h * 0.27)
    ctx.show_text("MILE")
    ctx.set_font_size(h * 0.42)
    e = extents(ctx, num)
    ctx.move_to(x0 + w / 2 - e.width / 2 - e.x_bearing, y0 + h * 0.8)
    ctx.show_text(num)
    if lum > 0.3:
        glow(ctx, x0 + w / 2, y0 + h / 2, w * 1.2, "#3cff9a", 0.08 * lum)


def windshield(ctx, W, H, cluster=False):
    """Car interior around the windshield: roof liner, A-pillars, mirror, dash, wheel."""
    setc(ctx, "#030304")
    ctx.move_to(0, 0)
    ctx.line_to(W, 0)
    ctx.line_to(W, 1330)
    ctx.curve_to(1040, 900, 1000, 560, 965, 345)
    ctx.curve_to(700, 318, 380, 318, 115, 345)
    ctx.curve_to(80, 560, 40, 900, 0, 1330)
    ctx.close_path()
    ctx.fill()
    # dashboard
    ctx.move_to(0, 1490)
    ctx.curve_to(300, 1455, 780, 1455, W, 1490)
    ctx.line_to(W, H)
    ctx.line_to(0, H)
    ctx.close_path()
    ctx.fill()
    setc(ctx, "#1b1e26", 0.8)
    ctx.set_line_width(3)
    ctx.move_to(0, 1490)
    ctx.curve_to(300, 1455, 780, 1455, W, 1490)
    ctx.stroke()
    # mirror
    setc(ctx, "#020203")
    ctx.rectangle(528, 318, 24, 50)
    ctx.fill()
    ctx.save()
    ctx.translate(540, 395)
    ctx.scale(150, 38)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    ctx.fill()
    setc(ctx, "#141822", 0.9)
    ctx.save()
    ctx.translate(540, 396)
    ctx.scale(134, 27)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    ctx.fill()
    if cluster:
        setc(ctx, "#020203")
        ctx.move_to(250, 1478)
        ctx.curve_to(270, 1370, 640, 1370, 660, 1478)
        ctx.close_path()
        ctx.fill()
        setc(ctx, "#3a4150", 0.7)
        ctx.set_line_width(3)
        ctx.arc(455, 1478, 92, math.pi * 1.1, math.pi * 1.9)
        ctx.stroke()
        for k in range(9):
            a = math.pi * (1.12 + 0.76 * k / 8)
            ctx.move_to(455 + math.cos(a) * 80, 1478 + math.sin(a) * 80)
            ctx.line_to(455 + math.cos(a) * 92, 1478 + math.sin(a) * 92)
        ctx.stroke()
    # steering wheel
    setc(ctx, "#010102")
    ctx.set_line_width(48)
    ctx.arc(455, 1780, 340, math.pi * 1.06, math.pi * 1.94)
    ctx.stroke()


def signal_arrow(ctx, x, y, size, side, k):
    """Dashboard turn-signal arrow; k = brightness 0..1."""
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(side, 1)
    quad(ctx, [(-size * 0.5, -size * 0.18), (0, -size * 0.18), (0, -size * 0.42), (size * 0.5, 0),
               (0, size * 0.42), (0, size * 0.18), (-size * 0.5, size * 0.18)])
    ctx.restore()
    setc(ctx, "#0c1a10", 1.0)
    ctx.fill_preserve()
    if k > 0:
        setc(ctx, "#38ff6a", k)
        ctx.fill()
        glow(ctx, x, y, size * 1.6, "#38ff6a", 0.35 * k)
    else:
        ctx.new_path()


def night_ground(ctx, W, H, P, rng, road=True):
    hy = P.hy
    ctx.set_source(vgrad(ctx, 0, 0, 0, hy, [(0, "#04060b", 1), (0.75, "#0b1120", 1), (1, "#18213a", 1)]))
    ctx.rectangle(0, 0, W, hy)
    ctx.fill()
    star_field(ctx, rng, W, 250, hy - 30)
    # distant power line along the horizon
    setc(ctx, "#030406", 0.9)
    for i in range(9):
        x = 30 + i * 128 + rng.uniform(-10, 10)
        ctx.rectangle(x, hy - 26, 3, 26)
        ctx.rectangle(x - 9, hy - 24, 21, 2)
        ctx.fill()
    ctx.set_source(vgrad(ctx, 0, hy, 0, H, [(0, "#0b0905", 1), (0.25, "#161107", 1), (1, "#241a0a", 1)]))
    ctx.rectangle(0, hy, W, H - hy)
    ctx.fill()
    wheat_strokes(ctx, rng, W, hy + 2, H, 5200, ["#3a2c12", "#2a1f0c", "#4a3816", "#1a1408"], amax=0.7)
    if not road:
        return
    far, near = 3000, 1.2
    setc(ctx, "#121210")
    quad(ctx, [P(1.9, 0, near), P(4.8, 0, near), P(4.8, 0, far), P(1.9, 0, far)])
    ctx.fill()
    setc(ctx, "#0b0c0e")
    quad(ctx, [P(-5.5, 0, near), P(1.9, 0, near), P(1.9, 0, far), P(-5.5, 0, far)])
    ctx.fill()
    for x in (1.78, -5.4):
        ctx.set_source(vgrad(ctx, 0, hy, 0, H, [(0, "#3a3a38", 1), (0.2, "#8d8c86", 1), (1, "#c8c6bd", 1)]))
        quad(ctx, [P(x, 0, near), P(x + 0.12, 0, near), P(x + 0.12, 0, far), P(x, 0, far)])
        ctx.fill()


def headlight_wash(ctx, P, reach=55.0, a=0.3):
    ctx.save()
    ctx.set_operator(cairo.OPERATOR_ADD)
    y_far = P(0, 0, reach)[1]
    ctx.set_source(vgrad(ctx, 0, P.hy + P.f * P.camh / 1.4, 0, y_far,
                         [(0, "#d8c49a", a * 0.35), (0.3, "#b09a70", a * 0.6), (1, "#000000", 0)]))
    quad(ctx, [P(-3.4, 0, 1.4), P(5.2, 0, 1.4), P(3.6, 0, reach), P(-2.2, 0, reach)])
    ctx.fill()
    ctx.restore()


class NightHighway(Scene):
    """(File 004) Driver's view down a straight two-lane highway through wheat country at night.
    params.passes: [[line, delay_s, n_cars], ...]: each pass sends the MILE 88 marker and n_cars
    hazard-blinking cars on the right shoulder past the car."""
    has_dynamic = True
    fog = 0.12
    grain = 0.9
    push = 0.05
    focus = (0.55, 0.45)
    V = 27.0

    def __init__(self, *a):
        super().__init__(*a)
        self.P = Proj(hy=770, vx=540, f=880, camh=1.25)
        self.passes = [(self.line_start(l) + d, n) for l, d, n in self.p.get("passes", [[0, 0.6, 1]])]

    def static(self, ctx):
        W, H = self.W, self.H
        night_ground(ctx, W, H, self.P, self.rng)
        headlight_wash(ctx, self.P)

    def dynamic(self, ctx, t):
        P, W, H = self.P, self.W, self.H
        objs = []
        off = (self.V * t) % 12.0
        for k in range(14):
            z = 1.5 + 12 * k - off
            if z > 1.0:
                objs.append((z + 1.5, "dash", z))
        off2 = (self.V * t) % 50.0
        for k in range(12):
            z = 3 + 50 * k - off2
            if z > 2.0:
                objs.append((z, "post", z))
        for tp, n in self.passes:
            zs = 170 - self.V * (t - tp)
            if zs > 170 or zs < -60:
                continue
            if zs > 1.5:
                objs.append((zs, "sign", zs))
            for j in range(n):
                zr = zs + 9 + 7.2 * j
                if 2.6 < zr < 200:
                    objs.append((zr + 2, "car", zr))
        objs.sort(key=lambda o: -o[0])
        haz = blink(t)
        for _, kind, z in objs:
            lum = min(1.0, max(0.0, 1.25 - z / 55.0))
            if kind == "dash":
                setc(ctx, "#c9a640", 0.25 + 0.75 * lum)
                quad(ctx, [P(-1.9, 0, z), P(-1.78, 0, z), P(-1.78, 0, z + 3), P(-1.9, 0, z + 3)])
                ctx.fill()
            elif kind == "post":
                setrgb(ctx, mixc("#060606", "#9a9890", lum))
                quad(ctx, [P(5.0, 0, z), P(5.07, 0, z), P(5.07, 1.1, z), P(5.0, 1.1, z)])
                ctx.fill()
                x, y = P(5.035, 1.0, z)
                setc(ctx, "#ffd8a0", 0.3 + 0.7 * lum)
                ctx.arc(x, y, max(1.2, P.s(z) * 0.05), 0, TAU)
                ctx.fill()
            elif kind == "sign":
                mile_sign(ctx, P, 3.7, z, lum)
            else:
                car3d(ctx, P, 3.35, z, lum * 0.85, haz, door=55, dome=0.8, paint=PAINTS[0])
        windshield(ctx, W, H)


class HazardRow(Scene):
    """(File 004) Rolling slowly past a row of empty cars on the shoulder: doors open, dome lights on,
    every hazard blinking in sync. The dashboard's right turn arrow starts blinking along with them
    at params.tick_word (line params.tick_line), goes dark at 'off' and comes back at 'clicked'."""
    has_dynamic = True
    fog = 0.1
    grain = 0.9
    push = 0.08
    focus = (0.6, 0.5)

    def __init__(self, *a):
        super().__init__(*a)
        self.P = Proj(hy=745, vx=470, f=900, camh=1.2)
        tl = self.p.get("tick_line", 1)
        self.t_tick = self.word_time(self.p.get("tick_word", "ticking"), line=tl, default=self.line_start(tl))
        ol = self.p.get("off_line", 2)
        self.t_off = self.word_time("off", line=ol, default=self.dur + 1)
        self.t_on = self.word_time("clicked", line=ol, default=self.dur + 1)
        self.n = self.p.get("cars", 6)

    def travel(self, t):
        d = max(self.dur, 1.0)
        t = min(t, d)
        return 1.6 * t - 0.5 * t * t / d

    def static(self, ctx):
        night_ground(ctx, self.W, self.H, self.P, self.rng)
        headlight_wash(ctx, self.P, reach=45, a=0.32)

    def dynamic(self, ctx, t):
        P, W, H = self.P, self.W, self.H
        haz = blink(t, self.t_tick)
        # amber pulse on the wheat beside the row
        if haz > 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            ctx.set_source(vgrad(ctx, 0, P.hy, 0, P.hy + 420, [(0, "#000000", 0), (0.3, "#5a3006", 0.22 * haz), (1, "#000000", 0)]))
            quad(ctx, [P(4.8, 0, 3), P(30, 0, 3), P(30, 0, 120), P(4.8, 0, 120)])
            ctx.fill()
            ctx.restore()
        d = self.travel(t)
        off = d % 12.0
        for k in range(10, -1, -1):
            z = 1.5 + 12 * k - off
            if z > 1.0:
                lum = min(1.0, max(0.0, 1.25 - z / 45.0))
                setc(ctx, "#c9a640", 0.25 + 0.75 * lum)
                quad(ctx, [P(-1.9, 0, z), P(-1.78, 0, z), P(-1.78, 0, z + 3), P(-1.9, 0, z + 3)])
                ctx.fill()
        cars = [(9 + 6.4 * j - d, PAINTS[j % len(PAINTS)]) for j in range(self.n)]
        for zr, paint in sorted(cars, reverse=True):
            if zr < 2.2:
                continue
            lum = min(0.85, max(0.12, 1.15 - zr / 40.0))
            car3d(ctx, P, 3.45, zr, lum, haz, door=62, dome=1.0, paint=paint)
        windshield(ctx, W, H, cluster=True)
        on = t >= self.t_tick and not (self.t_off <= t < self.t_on)
        k = blink(t, self.t_tick) if on else 0.0
        signal_arrow(ctx, 560, 1432, 36, 1, k)
        signal_arrow(ctx, 350, 1432, 36, -1, 0.0)


def coat_figure(ctx, cx, top, h, col, a=1.0):
    """Standing figure in a long hooded coat, seen from behind. Returns the outline path points."""
    hr = 0.1 * h
    sw = 0.2 * h
    sh = top + hr * 2.1
    hem = sh + 1.35 * h
    pts = [
        (cx - hr * 0.15, top),
        (cx + hr * 0.75, top + hr * 0.35),
        (cx + hr * 1.08, top + hr * 1.3),
        (cx + hr * 0.95, top + hr * 2.0),
        (cx + sw * 0.85, sh + 0.02 * h),
        (cx + sw * 1.05, sh + 0.12 * h),
        (cx + sw * 1.06, sh + 0.5 * h),
        (cx + sw * 1.12, sh + 0.86 * h),
        (cx + sw * 1.02, sh + 0.9 * h),
        (cx + sw * 0.86, sh + 0.55 * h),
        (cx + sw * 0.9, hem),
        (cx - sw * 0.9, hem),
        (cx - sw * 0.86, sh + 0.55 * h),
        (cx - sw * 1.02, sh + 0.9 * h),
        (cx - sw * 1.12, sh + 0.86 * h),
        (cx - sw * 1.06, sh + 0.5 * h),
        (cx - sw * 1.05, sh + 0.12 * h),
        (cx - sw * 0.85, sh + 0.02 * h),
        (cx - hr * 0.95, top + hr * 2.0),
        (cx - hr * 1.1, top + hr * 1.2),
        (cx - hr * 0.8, top + hr * 0.3),
    ]
    def path():
        ctx.move_to(*pts[0])
        n = len(pts)
        for i in range(n):
            p0, p1 = pts[i], pts[(i + 1) % n]
            mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
            ctx.curve_to(p0[0], p0[1], mx, my, p1[0], p1[1]) if False else ctx.line_to(*p1)
        ctx.close_path()
    return path


def draw_coat(ctx, cx, top, h, k):
    """The narrator's coat: black until k>0, then a dim, headlight-caught dark red with a rim of light."""
    path = coat_figure(ctx, cx, top, h, "#040302")
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    path()
    setc(ctx, "#040302")
    ctx.fill()
    if k <= 0:
        return
    path()
    ctx.set_source(cairo.LinearGradient(cx - 0.25 * h, 0, cx + 0.25 * h, 0))
    g = cairo.LinearGradient(cx - 0.25 * h, 0, cx + 0.25 * h, 0)
    g.add_color_stop_rgba(0, *hexc("#5a1c16", 0.85 * k))
    g.add_color_stop_rgba(0.45, *hexc("#2a0b09", 0.75 * k))
    g.add_color_stop_rgba(1, *hexc("#0a0303", 0.6 * k))
    ctx.set_source(g)
    ctx.fill()
    # hood seam and back seam
    setc(ctx, "#050101", 0.7 * k)
    ctx.set_line_width(2.5)
    ctx.move_to(cx - 0.02 * h, top + 0.05 * h)
    ctx.curve_to(cx - 0.03 * h, top + 0.12 * h, cx - 0.02 * h, top + 0.18 * h, cx - 0.01 * h, top + 0.21 * h)
    ctx.move_to(cx, top + 0.3 * h)
    ctx.line_to(cx + 0.01 * h, top + 0.9 * h)
    ctx.stroke()
    # rim light on the side facing the headlights
    path()
    ctx.save()
    ctx.clip()
    setc(ctx, "#e0b98a", 0.0)
    ctx.restore()
    ctx.save()
    path()
    ctx.clip()
    setc(ctx, "#d9a878", 0.55 * k)
    ctx.set_line_width(5)
    path()
    ctx.restore()
    ctx.save()
    ctx.rectangle(0, 0, cx - 0.02 * h, 4000)
    ctx.clip()
    path()
    setc(ctx, "#d9a878", 0.5 * k)
    ctx.set_line_width(3)
    ctx.stroke()
    ctx.restore()


class WheatRow(Scene):
    """(File 004) Out the passenger window as the car rolls to a stop: eleven people standing in the
    wheat in one evenly spaced row, backs to the road, lit by the cars' synced amber hazards."""
    has_dynamic = True
    fog = 0.18
    grain = 1.0
    push = 0.1
    focus = (0.5, 0.45)
    HY = 860

    def __init__(self, *a):
        super().__init__(*a)
        self.n = self.p.get("count", 11)

    def drift(self, t):
        d = max(self.dur, 1.0)
        t = min(t, d)
        return 95 * t - 47.5 * t * t / d

    def static(self, ctx):
        W, H, rng, hy = self.W, self.H, self.rng, self.HY
        ctx.set_source(vgrad(ctx, 0, 0, 0, hy, [(0, "#03050a", 1), (0.7, "#0c1426", 1), (1, "#1b2742", 1)]))
        ctx.rectangle(0, 0, W, hy)
        ctx.fill()
        star_field(ctx, rng, W, 380, hy - 20, 140)
        ctx.set_source(vgrad(ctx, 0, hy, 0, 1300, [(0, "#0d0a05", 1), (0.5, "#171107", 1), (1, "#22180a", 1)]))
        ctx.rectangle(0, hy, W, 1300 - hy)
        ctx.fill()
        wheat_strokes(ctx, rng, W, hy + 2, 1300, 4200, ["#3a2c12", "#2a1f0c", "#4a3816", "#1a1408"], amax=0.7, lmax=26)
        self.front = [(rng.uniform(-200, W + 1400), rng.uniform(1150, 1330), rng.uniform(60, 150), rng.uniform(-0.3, 0.3))
                      for _ in range(160)]

    def dynamic(self, ctx, t):
        W, H, hy = self.W, self.H, self.HY
        haz = blink(t)
        dx = self.drift(t)
        # amber wash from the hazards, strongest near the road
        if haz > 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            ctx.set_source(vgrad(ctx, 0, hy, 0, 1320, [(0, "#000000", 0), (0.55, "#4a2806", 0.2 * haz), (1, "#7a4208", 0.38 * haz)]))
            ctx.rectangle(0, hy, W, 1320 - hy)
            ctx.fill()
            ctx.restore()
        # the row: feet just below the horizon, everyone waist-deep and facing away
        h = 118
        top = hy - 122
        for i in range(self.n):
            x = 120 + i * 122 - dx * 0.45 + 300
            if -60 < x < W + 60:
                sway = 0.0
                figure(ctx, x + sway, top, h, "#050302", thin=0.92,
                       arms=[{"side": -1, "a1": 6, "a2": 3, "l1": 0.32, "l2": 0.3, "w": 0.06, "hand": False},
                             {"side": 1, "a1": 6, "a2": 3, "l1": 0.32, "l2": 0.3, "w": 0.06, "hand": False}])
                if haz > 0:
                    glow(ctx, x, top + h * 1.15, 70, "#ff9a1c", 0.06 * haz)
        # wheat in front of their waists
        ctx.set_source(vgrad(ctx, 0, hy - 40, 0, hy + 30, [(0, "#0f0b05", 0), (0.45, "#120d06", 1), (1, "#151007", 1)]))
        ctx.rectangle(0, hy - 18, W, 60)
        ctx.fill()
        rng = np.random.default_rng(5)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_width(2.0)
        for _ in range(420):
            x = (rng.uniform(0, W + 400) - dx * 0.45) % (W + 400) - 200
            y = hy - 14 + rng.uniform(0, 26)
            setc(ctx, "#2c210d", 0.9)
            ctx.move_to(x, y + 22)
            ctx.line_to(x + rng.uniform(-6, 6), y - rng.uniform(4, 22))
            ctx.stroke()
        # near stalks rushing past (slowing down)
        for x0, y0, L, lean in self.front:
            x = (x0 - dx * 3.2) % (W + 1600) - 200
            setc(ctx, "#0b0804", 1.0)
            ctx.set_line_width(5)
            ctx.move_to(x, y0 + 60)
            ctx.line_to(x + lean * L, y0 - L)
            ctx.stroke()
            setc(ctx, "#2a1f0c", 0.9)
            ctx.save()
            ctx.translate(x + lean * L, y0 - L)
            ctx.rotate(lean)
            ctx.scale(6, 16)
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.restore()
            ctx.fill()
        # passenger door and window frame
        setc(ctx, "#030304")
        ctx.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
        ctx.rectangle(0, 0, W, H)
        ctx.move_to(130, 440)
        ctx.curve_to(400, 360, 760, 350, 960, 400)
        ctx.curve_to(1000, 700, 1000, 1000, 985, 1290)
        ctx.line_to(95, 1300)
        ctx.curve_to(90, 1000, 100, 700, 130, 440)
        ctx.close_path()
        ctx.fill()
        ctx.set_fill_rule(cairo.FILL_RULE_WINDING)
        setc(ctx, "#1a1d24", 0.9)
        ctx.set_line_width(4)
        ctx.move_to(95, 1300)
        ctx.line_to(985, 1290)
        ctx.stroke()
        setc(ctx, "#08090c")
        ctx.rectangle(140, 1410, 520, 46)
        ctx.fill()
        setc(ctx, "#161922", 0.9)
        ctx.rectangle(580, 1420, 60, 18)
        ctx.fill()
        if haz > 0:
            glow(ctx, 540, 1300, 520, "#ff9a1c", 0.05 * haz)


class PlateReveal(Scene):
    """(File 004) Stopped on the shoulder behind the first car, headlights on its bumper and plate.
    Beyond it the row of drivers recedes along the field; at params.reveal_line the camera finds the
    nearest one, in the narrator's long hooded coat."""
    has_dynamic = True
    fog = 0.12
    grain = 1.0
    vignette = 0.8
    HY = 830
    PLATE = "LKR 4196"

    def __init__(self, *a):
        super().__init__(*a)
        self.t_rev = self.line_start(self.p.get("reveal_line", 3))
        self.t_dies = self.word_time("dies", line=0, default=0.6)

    def camera(self, t):
        k = ramp(t, self.t_rev - 0.1, self.t_rev + 1.8)
        z0 = 1.08 + 0.12 * ramp(t, 0, self.t_rev)
        z = z0 + (1.45 - z0) * k
        fx = 0.5 + (0.76 - 0.5) * k
        fy = 0.6 + (0.42 - 0.6) * k
        return z, fx, fy

    def static(self, ctx):
        W, H, rng, hy = self.W, self.H, self.rng, self.HY
        ctx.set_source(vgrad(ctx, 0, 0, 0, hy, [(0, "#03050a", 1), (0.7, "#0b1222", 1), (1, "#18223a", 1)]))
        ctx.rectangle(0, 0, W, hy)
        ctx.fill()
        star_field(ctx, rng, W, 340, hy - 20, 150)
        ctx.set_source(vgrad(ctx, 0, hy, 0, H, [(0, "#0b0905", 1), (0.3, "#161107", 1), (1, "#241a0a", 1)]))
        ctx.rectangle(0, hy, W, H - hy)
        ctx.fill()
        wheat_strokes(ctx, rng, W, hy + 2, H, 4200, ["#3a2c12", "#2a1f0c", "#4a3816", "#1a1408"], amax=0.7)
        # gravel shoulder and road in front
        setc(ctx, "#121210")
        quad(ctx, [(470, hy), (590, hy), (1500, H), (-300, H)])
        ctx.fill()
        setc(ctx, "#0b0c0e")
        quad(ctx, [(380, hy), (470, hy), (-300, H), (-900, H)])
        ctx.fill()
        # headlight pool on the gravel
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        ctx.set_source(rgrad(540, 1330, 40, 640, [(0, "#bfae88", 0.42), (0.6, "#6b5c40", 0.18), (1, "#000000", 0)]))
        ctx.rectangle(0, hy, W, H - hy)
        ctx.fill()
        ctx.restore()
        # receding row of drivers along the field (nearest one is drawn in dynamic)
        vx, vy = 548, hy
        for i in range(1, 11):
            z = 1.0 + i * 0.55
            x = vx + 360 / z
            hgt = 150 / z
            figure(ctx, x, vy - hgt * 1.05, hgt, "#040302", thin=0.92)
        setc(ctx, "#130e06")
        ctx.rectangle(560, hy - 6, W - 560, 10)
        ctx.fill()

    def car(self, ctx, haz, lum):
        # rear of the first car, close and centred, fully in the headlights
        x0, x1 = 230, 850
        setc(ctx, "#000000", 0.6)
        ctx.save()
        ctx.translate(540, 1312)
        ctx.scale(360, 26)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.fill()
        setc(ctx, "#010101")
        ctx.rectangle(265, 1235, 95, 78)
        ctx.rectangle(720, 1235, 95, 78)
        ctx.fill()
        # roof and rear window
        setrgb(ctx, mixc("#040406", "#3b3e45", lum))
        quad(ctx, [(330, 905), (750, 905), (790, 1010), (290, 1010)])
        ctx.fill()
        setrgb(ctx, mixc("#020203", "#101218", lum))
        quad(ctx, [(345, 918), (735, 918), (770, 1006), (310, 1006)])
        ctx.fill()
        # dome light glowing through the rear glass
        glow(ctx, 470, 975, 120, "#ffc878", 0.22)
        # trunk and rear face
        ctx.set_source(vgrad(ctx, 0, 1010, 0, 1250, [(0, "#3c3f46", lum), (0.5, "#5a5d65", lum), (1, "#3a3c42", lum)]))
        quad(ctx, [(275, 1010), (805, 1010), (845, 1060), (850, 1250), (230, 1250), (235, 1060)])
        ctx.fill()
        setc(ctx, "#1a1b1f", 0.9)
        ctx.set_line_width(3)
        ctx.move_to(240, 1062)
        ctx.line_to(840, 1062)
        ctx.stroke()
        # bumper with a dent on the left
        ctx.set_source(vgrad(ctx, 0, 1215, 0, 1290, [(0, "#2c2e33", 1), (1, "#141518", 1)]))
        quad(ctx, [(222, 1215), (858, 1215), (860, 1290), (220, 1290)])
        ctx.fill()
        setc(ctx, "#060607", 0.75)
        ctx.save()
        ctx.translate(330, 1250)
        ctx.scale(62, 22)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.fill()
        setc(ctx, "#5c5f66", 0.5)
        ctx.set_line_width(2)
        ctx.arc(330, 1244, 55, math.pi * 1.1, math.pi * 1.9)
        ctx.stroke()
        # plate
        setc(ctx, "#cfc9b8")
        ctx.rectangle(455, 1120, 170, 80)
        ctx.fill()
        setc(ctx, "#2a2a28")
        ctx.set_line_width(3)
        ctx.rectangle(455, 1120, 170, 80)
        ctx.stroke()
        ctx.select_font_face("Anton")
        ctx.set_font_size(48)
        e = extents(ctx, self.PLATE)
        setc(ctx, "#1b2333")
        ctx.move_to(540 - e.width / 2 - e.x_bearing, 1178)
        ctx.show_text(self.PLATE)
        # tail lamps
        for xa, xb in ((240, 345), (735, 840)):
            setrgb(ctx, mixc("#2a0505", "#ffb236", haz))
            quad(ctx, [(xa, 1080), (xb, 1080), (xb, 1140), (xa, 1140)])
            ctx.fill()
            if haz > 0.02:
                glow(ctx, (xa + xb) / 2, 1110, 190, "#ff9a1c", 0.5 * haz)

    def dynamic(self, ctx, t):
        W, H, hy = self.W, self.H, self.HY
        haz = blink(t, self.t_dies)
        lum = 1.0
        if self.t_dies <= t < self.t_dies + 0.5:
            lum = 0.55 + 0.45 * abs(math.sin((t - self.t_dies) * 28))
        # the nearest driver, at the end of the row closest to the car, in a long hooded coat
        k = ramp(t, self.t_rev + 0.3, self.t_rev + 1.6)
        fx, ftop, fh = 905, 664, 128
        if k > 0:
            glow(ctx, fx, ftop + fh * 0.7, 200, "#c9b38a", 0.08 * k)
        draw_coat(ctx, fx, ftop, fh, k)
        # wheat at its waist
        ctx.set_source(vgrad(ctx, 0, 760, 0, 860, [(0, "#120d06", 0), (0.35, "#140f07", 1), (1, "#17110a", 1)]))
        quad(ctx, [(700, 800), (1080, 790), (1080, 870), (600, 870)])
        ctx.fill()
        rng = np.random.default_rng(9)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for _ in range(240):
            x = rng.uniform(620, 1080)
            y = rng.uniform(795, 850)
            setc(ctx, "#2e220e", 0.9)
            ctx.set_line_width(2.4)
            ctx.move_to(x, y + 30)
            ctx.line_to(x + rng.uniform(-8, 8), y - rng.uniform(6, 30))
            ctx.stroke()
        if haz > 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            setc(ctx, "#5a3006", 0.12 * haz)
            ctx.rectangle(0, hy, W, H - hy)
            ctx.fill()
            ctx.restore()
        self.car(ctx, haz, lum)
        windshield(ctx, W, H)
        # our own hazards reflecting on the dash edge
        if haz > 0:
            glow(ctx, 540, 1480, 420, "#ff9a1c", 0.07 * haz)


SCENES = {
    "window_across": WindowAcross,
    "glass_hands": GlassHands,
    "binoculars": Binoculars,
    "night_highway": NightHighway,
    "hazard_row": HazardRow,
    "wheat_row": WheatRow,
    "plate_reveal": PlateReveal,
    "end_card": EndCard,
}
