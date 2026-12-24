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


def np_surface(arr):
    """Wrap a premultiplied BGRA uint8 array (h, w, 4) as a cairo surface (keep arr alive)."""
    h, w = arr.shape[:2]
    return cairo.ImageSurface.create_for_data(memoryview(arr.reshape(-1)), cairo.FORMAT_ARGB32, w, h, w * 4)


def mask_to_bgra(mask, col, max_a=1.0):
    """float mask 0..1 (h, w) -> premultiplied BGRA uint8 in one colour."""
    r, g, b, _ = hexc(col)
    a = np.clip(mask * max_a, 0, 1)
    out = np.zeros(mask.shape + (4,), np.uint8)
    out[..., 0] = (b * a * 255).astype(np.uint8)
    out[..., 1] = (g * a * 255).astype(np.uint8)
    out[..., 2] = (r * a * 255).astype(np.uint8)
    out[..., 3] = (a * 255).astype(np.uint8)
    return out


class AnchoredCamera:
    """Camera that zooms in place around self.focus instead of recentring on it,
    so the layout drawn in static() stays where it was drawn."""

    def camera(self, t):
        k = smooth(t / max(self.dur, 0.01))
        z = 1.0 + self.push * k
        px, py = self.focus[0] * self.W, self.focus[1] * self.H
        cx = (self.W / 2 - px * (1 - z)) / z
        cy = (self.H / 2 - py * (1 - z)) / z
        return z, cx / self.W, cy / self.H


XMAS_LIGHTS = ["#e0453a", "#3fae5a", "#e8a73c", "#4a7fd6", "#d65ad0"]


class PorchGift(AnchoredCamera, Scene):
    """Outside Mom's house in the snow: porch light, frosted front door, a wrapped
    present on the bottom step. From the word 'gone' (line params.gone_line) the box is
    gone, a folded square of paper is left behind and the sky turns to grey dawn."""
    has_dynamic = True
    fog = 0.35
    push = 0.12
    focus = (0.5, 1340 / 1920)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        r = np.random.default_rng(self.p.get("seed", 5) + 100)
        self.flakes = [(r.uniform(0, W), r.uniform(0, H), r.uniform(1.5, 4.5), r.uniform(40, 110),
                        r.uniform(0, TAU)) for _ in range(150)]
        gl = self.p.get("gone_line", 2)
        self.t_gone = self.word_time("gone", line=min(gl, max(len(timing["lines"]) - 1, 0)),
                                     default=self.dur * 0.45)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 0, 0, 1300, [(0, "#070a10", 1), (0.6, "#121a27", 1), (1, "#1c2433", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        treeline(ctx, 520, 90, "#0b0f16", rng, W, step=22)
        # snowy yard
        ctx.set_source(vgrad(ctx, 0, 1440, 0, H, [(0, "#3a4458", 1), (0.4, "#222a38", 1), (1, "#0c0f15", 1)]))
        ctx.rectangle(0, 1440, W, H - 1440)
        ctx.fill()
        # house facade
        setc(ctx, "#0c0e13")
        ctx.rectangle(0, 470, W, 980)
        ctx.fill()
        ctx.move_to(-40, 500)
        ctx.line_to(540, 300)
        ctx.line_to(1120, 500)
        ctx.close_path()
        ctx.fill()
        # siding lines
        setc(ctx, "#12151c")
        for yy in range(520, 1260, 34):
            ctx.rectangle(0, yy, W, 3)
        ctx.fill()
        # dark side windows
        for x0 in (90, 830):
            setc(ctx, "#07080b")
            ctx.rectangle(x0, 760, 160, 230)
            ctx.fill()
            setc(ctx, "#151a24")
            ctx.rectangle(x0 + 8, 768, 144, 214)
            ctx.fill()
            setc(ctx, "#07080b")
            ctx.rectangle(x0 + 77, 768, 6, 214)
            ctx.rectangle(x0 + 8, 870, 144, 6)
            ctx.fill()
        # porch roof and posts
        setc(ctx, "#08090d")
        ctx.rectangle(250, 700, 580, 34)
        ctx.fill()
        ctx.rectangle(272, 734, 22, 530)
        ctx.rectangle(786, 734, 22, 530)
        ctx.fill()
        # porch light glow on wall
        glow(ctx, 690, 930, 330, "#f2b866", 0.30)
        # door
        setc(ctx, "#050608")
        ctx.rectangle(440, 860, 200, 404)
        ctx.fill()
        setc(ctx, "#1a120c")
        ctx.rectangle(452, 872, 176, 392)
        ctx.fill()
        ctx.set_source(rgrad(540, 960, 10, 110, [(0, "#6b5236", 1), (1, "#2b2016", 1)]))
        ctx.rectangle(478, 900, 124, 150)
        ctx.fill()
        setc(ctx, "#120c08")
        for yy in (1090, 1170):
            ctx.rectangle(478, yy, 124, 60)
        ctx.fill()
        # wreath
        setc(ctx, "#0e1a12")
        ctx.set_line_width(16)
        ctx.arc(540, 975, 40, 0, TAU)
        ctx.stroke()
        setc(ctx, "#6e1414")
        ctx.arc(540, 1017, 8, 0, TAU)
        ctx.fill()
        # porch lantern
        setc(ctx, "#050505")
        ctx.rectangle(678, 902, 26, 50)
        ctx.fill()
        ctx.set_source(rgrad(691, 925, 0, 16, [(0, "#fff0cf", 1), (1, "#e8a24a", 1)]))
        ctx.rectangle(682, 908, 18, 38)
        ctx.fill()
        glow(ctx, 691, 925, 70, "#ffd79a", 0.55)
        # porch floor + steps
        ctx.set_source(vgrad(ctx, 0, 1250, 0, 1270, [(0, "#3d3a38", 1), (1, "#1b1a19", 1)]))
        ctx.rectangle(230, 1250, 620, 20)
        ctx.fill()
        setc(ctx, "#0a0a0c")
        ctx.rectangle(230, 1270, 620, 180)
        ctx.fill()
        for i, (top, half) in enumerate(((1320, 230), (1380, 260))):
            ctx.set_source(vgrad(ctx, 0, top, 0, top + 14, [(0, "#4a4f5c", 1), (1, "#2a2d35", 1)]))
            ctx.rectangle(540 - half, top, half * 2, 14)
            ctx.fill()
            setc(ctx, "#101116")
            ctx.rectangle(540 - half, top + 14, half * 2, 46)
            ctx.fill()
        # snow on step edges and railings
        setc(ctx, "#8d97aa", 0.55)
        for top, half in ((1250, 310), (1320, 230), (1380, 260)):
            ctx.rectangle(540 - half, top - 4, half * 2, 5)
        ctx.fill()
        # warm light pooling on the steps
        ctx.save()
        ctx.translate(560, 1360)
        ctx.scale(1.0, 0.32)
        glow(ctx, 0, 0, 380, "#e9a85a", 0.22)
        ctx.restore()
        # unlit / dim string lights along the porch roof
        x = 262
        i = 0
        while x < 820:
            sag = 14 * math.sin((x - 262) / 558 * math.pi)
            col = XMAS_LIGHTS[i % len(XMAS_LIGHTS)]
            lit = rng.random() > 0.35
            if lit:
                glow(ctx, x, 744 + sag, 22, col, 0.5)
            setc(ctx, col, 0.85 if lit else 0.25)
            ctx.arc(x, 744 + sag, 5, 0, TAU)
            ctx.fill()
            x += 31
            i += 1

    def _box(self, ctx, a):
        if a <= 0.001:
            return
        x, y, w, h = 492, 1306, 96, 76
        ctx.set_source(vgrad(ctx, 0, y, 0, y + h, [(0, "#9c2a24", a), (1, "#4d1210", a)]))
        ctx.rectangle(x, y, w, h)
        ctx.fill()
        setc(ctx, "#d8b25e", a)
        ctx.rectangle(x + w / 2 - 6, y, 12, h)
        ctx.rectangle(x, y + 30, w, 10)
        ctx.fill()
        ctx.set_line_width(7)
        for s in (-1, 1):
            ctx.move_to(x + w / 2, y)
            ctx.curve_to(x + w / 2 + s * 34, y - 34, x + w / 2 + s * 42, y + 4, x + w / 2, y)
        ctx.stroke()
        setc(ctx, "#e9e2d0", a * 0.9)
        ctx.rectangle(x + w - 30, y + 46, 22, 15)
        ctx.fill()

    def _folded(self, ctx, a):
        if a <= 0.001:
            return
        ctx.save()
        ctx.translate(540, 1374)
        ctx.scale(1.0, 0.34)
        ctx.rotate(math.radians(12))
        setc(ctx, "#8e2420", a)
        ctx.rectangle(-30, -30, 60, 60)
        ctx.fill()
        setc(ctx, "#5a1614", a)
        ctx.move_to(-30, -30)
        ctx.line_to(30, 30)
        ctx.set_line_width(3)
        ctx.stroke()
        ctx.restore()

    def dynamic(self, ctx, t):
        W, H = self.W, self.H
        k = ramp(t, self.t_gone - 0.1, self.t_gone + 0.25)
        dawn = ramp(t, self.t_gone, self.t_gone + 2.5)
        if dawn > 0:
            setc(ctx, "#56627a", 0.18 * dawn)
            ctx.rectangle(0, 0, W, 700)
            ctx.fill()
        self._box(ctx, 1 - k)
        self._folded(ctx, k)
        for (x0, y0, r, v, ph) in self.flakes:
            y = (y0 + v * t) % (H + 40) - 20
            x = x0 + 18 * math.sin(t * 0.6 + ph)
            setc(ctx, "#dfe6f0", 0.35 + 0.1 * r / 4.5)
            ctx.arc(x, y, r, 0, TAU)
            ctx.fill()


class FrostedDoor(AnchoredCamera, Scene):
    """Inside the dark front hall, facing the front door's frosted glass panel, with the
    Christmas tree on the left. The porch light comes on at params.bell_word in line
    params.bell_line; a blurred figure appears behind the glass from params.figure_line.
    params.close: the figure is right up against the door; it sharpens from
    params.sharpen_line as if leaning to the glass."""
    has_dynamic = True
    fog = 0.15
    flicker = 0.04
    push = 0.10
    focus = (0.5, 700 / 1920)
    GX, GY, GW, GH = 400, 470, 280, 440

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        p, gw, gh = self.p, self.GW, self.GH
        r = np.random.default_rng(p.get("seed", 2) + 7)
        tex = cv2.GaussianBlur(r.random((gh, gw)).astype(np.float32), (0, 0), 1.6)
        tex = (tex - tex.min()) / (tex.max() - tex.min() + 1e-6)
        yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
        # unlit: faint cold glass; lit: warm porch light, brightest near the lantern (right)
        base_d = 0.13 + 0.05 * tex
        self.glass_dark = mask_to_bgra(np.ones((gh, gw), np.float32), "#2a3446", 1.0)
        self.glass_dark[..., :3] = (self.glass_dark[..., :3] * base_d[..., None] * 3.0).clip(0, 255).astype(np.uint8)
        lit = np.clip(0.55 + 0.45 * np.exp(-(((xx - gw * 0.8) / (gw * 0.7)) ** 2 + ((yy - gh * 0.45) / (gh * 0.7)) ** 2)), 0, 1)
        lit = lit * (0.86 + 0.14 * tex)
        g = np.zeros((gh, gw, 4), np.uint8)
        g[..., 0] = (lit * 120).astype(np.uint8)
        g[..., 1] = (lit * 178).astype(np.uint8)
        g[..., 2] = (lit * 226).astype(np.uint8)
        g[..., 3] = 255
        self.glass_lit = g
        # the figure behind the glass, as a mask, blurred by the frosting
        self.fig = {}
        close = p.get("close", False)
        for name, sigma in (("soft", 10 if not close else 12), ("sharp", 6)):
            surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, gw, gh)
            c = cairo.Context(surf)
            if close:
                figure(c, gw * 0.44, 30, 330, "#ffffff", thin=0.86, shoulders=1.45, neck=0.09,
                       head_dx=-14, tilt=-16)
            else:
                figure(c, gw * 0.66, 150, 190, "#ffffff", thin=0.82, shoulders=1.2, neck=0.08,
                       head_dx=-4, tilt=-8)
            surf.flush()
            m = np.ndarray((gh, gw, 4), np.uint8, surf.get_data())[..., 3].astype(np.float32) / 255.0
            m = cv2.GaussianBlur(m, (0, 0), sigma)
            self.fig[name] = mask_to_bgra(m, "#1a0f07", 0.93)
        self.surfs = {k: np_surface(v) for k, v in
                      (("dark", self.glass_dark), ("lit", self.glass_lit),
                       ("soft", self.fig["soft"]), ("sharp", self.fig["sharp"]))}
        bl = p.get("bell_line", 0)
        self.t_bell = self.word_time(p.get("bell_word", "rings"), line=min(bl, len(timing["lines"]) - 1),
                                     default=self.line_start(bl))
        self.t_fig = self.line_start(p.get("figure_line", 0)) if not p.get("figure_from_start") else -1.0
        sl = p.get("sharpen_line")
        self.t_sharp = self.line_start(sl) if sl is not None else 1e9
        rr = np.random.default_rng(p.get("seed", 2))
        self.bulbs = []
        for _ in range(46):
            yy0 = rr.uniform(640, 1440)
            spread = (yy0 - 600) / 840 * 230
            self.bulbs.append((150 + rr.uniform(-spread, spread) * 0.95, yy0,
                               XMAS_LIGHTS[int(rr.integers(0, len(XMAS_LIGHTS)))], rr.uniform(0, TAU),
                               rr.uniform(0.6, 1.4)))

    def static(self, ctx):
        W, H = self.W, self.H
        gx, gy, gw, gh = self.GX, self.GY, self.GW, self.GH
        ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#06070a", 1), (0.6, "#0c0d11", 1), (1, "#050506", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        setc(ctx, "#0f1116")
        for xx in range(0, W, 54):
            ctx.rectangle(xx, 0, 4, 1520)
        ctx.fill()
        # floorboards
        ctx.set_source(vgrad(ctx, 0, 1500, 0, H, [(0, "#17110c", 1), (1, "#060403", 1)]))
        ctx.rectangle(0, 1500, W, H - 1500)
        ctx.fill()
        setc(ctx, "#0a0705")
        for i in range(-6, 14):
            ctx.move_to(540 + i * 40, 1500)
            ctx.line_to(540 + i * 150, H)
        ctx.set_line_width(4)
        ctx.stroke()
        # door frame and door
        setc(ctx, "#040405")
        ctx.rectangle(312, 368, 456, 1140)
        ctx.fill()
        ctx.set_source(vgrad(ctx, 330, 0, 750, 0, [(0, "#120d09", 1), (0.5, "#1b140e", 1), (1, "#100b08", 1)]))
        ctx.rectangle(330, 384, 420, 1120)
        ctx.fill()
        setc(ctx, "#0b0806")
        ctx.rectangle(gx - 18, gy - 18, gw + 36, gh + 36)
        ctx.fill()
        for yy in (980, 1210):
            setc(ctx, "#0d0a07")
            ctx.rectangle(376, yy, 328, 200)
            ctx.fill()
            setc(ctx, "#1f1710")
            ctx.rectangle(388, yy + 12, 304, 176)
            ctx.fill()
        setc(ctx, "#5c4a2c")
        ctx.arc(708, 1080, 13, 0, TAU)
        ctx.fill()
        setc(ctx, "#a8905c", 0.6)
        ctx.arc(704, 1076, 4, 0, TAU)
        ctx.fill()
        # the tree, left
        setc(ctx, "#05080a")
        for i in range(6):
            top = 560 + i * 140
            half = 70 + i * 48
            ctx.move_to(150, top)
            ctx.line_to(150 + half, top + 240)
            ctx.line_to(150 - half, top + 240)
            ctx.close_path()
            ctx.fill()
        ctx.rectangle(130, 1440, 40, 70)
        ctx.fill()
        # a coat on a hook, right
        setc(ctx, "#08090c")
        ctx.move_to(905, 620)
        ctx.curve_to(840, 700, 830, 900, 850, 1230)
        ctx.line_to(985, 1230)
        ctx.curve_to(1000, 900, 975, 700, 925, 620)
        ctx.close_path()
        ctx.fill()

    def dynamic(self, ctx, t):
        gx, gy, gw, gh = self.GX, self.GY, self.GW, self.GH
        p = self.p
        if p.get("lit_from_start"):
            lit = 1.0
            # the porch bulb buzzes when the bell goes
            if self.t_bell <= t < self.t_bell + 0.7:
                lit = 0.75 + 0.25 * abs(math.sin((t - self.t_bell) * 31))
        else:
            lit = 0.0
            if t >= self.t_bell:
                lit = 1.0 if (t - self.t_bell) > 0.35 or int((t - self.t_bell) * 20) % 2 else 0.25
        ctx.set_source_surface(self.surfs["dark"], gx, gy)
        ctx.paint()
        if lit > 0:
            ctx.set_source_surface(self.surfs["lit"], gx, gy)
            ctx.paint_with_alpha(lit)
            fa = ramp(t, self.t_fig, self.t_fig + 1.6) if self.t_fig >= 0 else 1.0
            if fa > 0:
                sh = ramp(t, self.t_sharp, self.t_sharp + 1.4)
                sway = 2.0 * math.sin(t * 0.5)
                if sh < 1:
                    ctx.set_source_surface(self.surfs["soft"], gx + sway, gy)
                    ctx.paint_with_alpha(fa * lit * (1 - sh))
                if sh > 0:
                    ctx.set_source_surface(self.surfs["sharp"], gx + sway, gy)
                    ctx.paint_with_alpha(fa * lit * sh)
            # light from the glass spills onto the hall floor
            ctx.move_to(gx - 20, 1500)
            ctx.line_to(gx + gw + 20, 1500)
            ctx.line_to(gx + gw + 260, 1920)
            ctx.line_to(gx - 260, 1920)
            ctx.close_path()
            ctx.set_source(vgrad(ctx, 0, 1500, 0, 1920, [(0, "#e2a75e", 0.16 * lit), (1, "#e2a75e", 0)]))
            ctx.fill()
            glow(ctx, gx + gw / 2, gy + gh / 2, 420, "#e8ac62", 0.10 * lit)
        # mullion
        setc(ctx, "#0b0806")
        ctx.rectangle(gx + gw / 2 - 4, gy, 8, gh)
        ctx.fill()
        # tree lights
        for (bx, by, col, ph, sp) in self.bulbs:
            a = 0.55 + 0.45 * math.sin(t * sp * 1.7 + ph)
            glow(ctx, bx, by, 26, col, 0.45 * a)
            setc(ctx, col, 0.5 + 0.5 * a)
            ctx.arc(bx, by, 4.5, 0, TAU)
            ctx.fill()


class Notebook(AnchoredCamera, Scene):
    """Mom's notebook under the bedside lamp. Entries write themselves in as they are
    spoken: 'my voice' (on the word 'voice'), then 'the ring', 'a photograph',
    'a good year', then a column of older entries on line 4."""
    has_dynamic = True
    fog = 0.12
    flicker = 0.03
    push = 0.08
    focus = (0.5, 0.42)
    ANG = -3.5
    ROW0, ROWH = 560, 92

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        n = len(timing["lines"])
        t_voice = self.word_time("voice", line=min(1, n - 1), default=self.line_start(1))
        self.entries = [("my voice", t_voice, 0),
                        ("the ring", self.word_time("ring", line=min(2, n - 1), default=self.line_start(2)), 1),
                        ("a photograph", self.word_time("photograph", line=min(2, n - 1), default=self.line_start(2)), 2),
                        ("a good year", self.word_time("good", line=min(2, n - 1), default=self.line_start(2)), 3)]
        t4 = self.line_start(3)
        # rows 6-7 sit under the caption band, so the older entries skip them
        more = [("Sundays", 4), ("the piano", 5), ("his laugh", 8), ("the dog", 9)]
        for i, (txt, row) in enumerate(more):
            self.entries.append((txt, t4 + 0.45 * i, row))

    def _page_xy(self, ctx):
        ctx.translate(540, 920)
        ctx.rotate(math.radians(self.ANG))
        ctx.translate(-540, -920)

    def static(self, ctx):
        W, H = self.W, self.H
        ctx.set_source(vgrad(ctx, 0, 0, W, H, [(0, "#0d0906", 1), (0.5, "#140e09", 1), (1, "#070504", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        setc(ctx, "#1a120b", 0.6)
        for yy in range(0, H, 23):
            ctx.rectangle(0, yy, W, 2)
        ctx.fill()
        glow(ctx, 620, 760, 980, "#f0b766", 0.22)
        ctx.save()
        self._page_xy(ctx)
        setc(ctx, "#000000", 0.55)
        ctx.rectangle(176, 352, 760, 1150)
        ctx.fill()
        ctx.set_source(rgrad(600, 760, 40, 900, [(0, "#d8c8a2", 1), (0.6, "#a8966f", 1), (1, "#4d412d", 1)]))
        ctx.rectangle(160, 330, 760, 1150)
        ctx.fill()
        setc(ctx, "#2c3c5c", 0.32)
        y = self.ROW0
        while y < 1470:
            ctx.rectangle(160, y + 6, 760, 2)
            y += self.ROWH
        ctx.fill()
        setc(ctx, "#8a2a24", 0.4)
        ctx.rectangle(262, 330, 3, 1150)
        ctx.fill()
        setc(ctx, "#2a2015")
        for yy in range(360, 1460, 58):
            ctx.arc(160, yy, 9, 0, TAU)
            ctx.fill()
        ctx.select_font_face("Crimson Text", cairo.FONT_SLANT_ITALIC, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(58)
        setc(ctx, "#1c2233", 0.85)
        ctx.move_to(300, self.ROW0 - self.ROWH)
        ctx.show_text("for the visitor")
        ctx.restore()
        # pen lying across the page corner
        ctx.save()
        ctx.translate(860, 1470)
        ctx.rotate(math.radians(-32))
        setc(ctx, "#050506")
        ctx.rectangle(-210, -11, 360, 22)
        ctx.fill()
        setc(ctx, "#6d5a33")
        ctx.rectangle(110, -12, 18, 24)
        ctx.fill()
        ctx.restore()

    def dynamic(self, ctx, t):
        ctx.save()
        self._page_xy(ctx)
        ctx.select_font_face("Crimson Text", cairo.FONT_SLANT_ITALIC, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(66)
        for txt, t0, row in self.entries:
            if t < t0 - 0.05:
                continue
            k = ramp(t, t0 - 0.05, t0 + 0.75)
            y = self.ROW0 + row * self.ROWH
            ext = extents(ctx, txt)
            ctx.save()
            ctx.rectangle(270, y - 80, 30 + (ext.x_advance + 60) * k, 110)
            ctx.clip()
            setc(ctx, "#1c2233", 0.9 if row < 4 else 0.62)
            ctx.move_to(300, y)
            ctx.show_text(txt)
            setc(ctx, "#1c2233", 0.75)
            ctx.set_line_width(4)
            ctx.move_to(284, y - 20)
            ctx.line_to(296, y - 20)
            ctx.stroke()
            ctx.restore()
        ctx.restore()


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


SCENES = {
    "window_across": WindowAcross,
    "glass_hands": GlassHands,
    "binoculars": Binoculars,
    "porch_gift": PorchGift,
    "frosted_door": FrostedDoor,
    "notebook": Notebook,
    "end_card": EndCard,
}
