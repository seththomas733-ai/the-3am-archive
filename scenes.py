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



# ----------------------------------------------------------------- crayon + lattice helpers (file 009)
def crayon_line(ctx, pts, col, w, rng, passes=3, jit=2.2, a=0.8):
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    for _ in range(passes):
        ctx.new_path()
        for i, (x, y) in enumerate(pts):
            jx, jy = rng.normal(0, jit, 2)
            if i == 0:
                ctx.move_to(x + jx, y + jy)
            else:
                ctx.line_to(x + jx, y + jy)
        setc(ctx, col, a * (0.55 + 0.45 * rng.random()))
        ctx.set_line_width(w * rng.uniform(0.7, 1.1))
        ctx.stroke()


def crayon_circle(ctx, cx, cy, rx, col, w, rng, ry=None, a=0.8):
    ry = rx if ry is None else ry
    pts = [(cx + rx * math.cos(q), cy + ry * math.sin(q)) for q in np.linspace(0, TAU * 1.08, 30)]
    crayon_line(ctx, pts, col, w, rng, a=a)


def crayon_fill(ctx, path_fn, bbox, col, rng, w=7, gap=10, a=0.55, slope=0.55):
    x0, y0, x1, y1 = bbox
    ctx.save()
    path_fn(ctx)
    ctx.clip()
    h = y1 - y0
    d = -h * slope - 20
    while d < (x1 - x0) + 20:
        crayon_line(ctx, [(x0 + d, y1 + 10), (x0 + d + h * slope + 20, y0 - 10)], col, w, rng,
                    passes=1, jit=1.5, a=a)
        d += gap * rng.uniform(0.8, 1.2)
    ctx.restore()


def crayon_text(ctx, word, x, y, size, col, rng, w=7):
    """Childlike capital letters from strokes. Supports M, E."""
    s = size
    for ch in word:
        if ch == "M":
            crayon_line(ctx, [(x, y + s), (x + s * 0.05, y), (x + s * 0.38, y + s * 0.62),
                              (x + s * 0.7, y), (x + s * 0.78, y + s)], col, w, rng)
            x += s * 1.0
        elif ch == "E":
            crayon_line(ctx, [(x + s * 0.6, y), (x, y), (x, y + s), (x + s * 0.62, y + s)], col, w, rng)
            crayon_line(ctx, [(x, y + s * 0.5), (x + s * 0.5, y + s * 0.48)], col, w, rng)
            x += s * 0.8


def wax_texture(surf, rng, lo=0.5):
    surf.flush()
    w, h = surf.get_width(), surf.get_height()
    arr = np.ndarray((h, surf.get_stride() // 4, 4), np.uint8, surf.get_data())[:, :w]
    n = rng.random((h // 2 + 1, w // 2 + 1)).astype(np.float32)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_NEAREST)
    n = cv2.GaussianBlur(n, (0, 0), 0.8)
    k = lo + (1 - lo) * np.clip(n * 1.4, 0, 1)
    arr[:] = (arr.astype(np.float32) * k[..., None]).astype(np.uint8)
    surf.mark_dirty()


def lattice(ctx, rect, s, sw, src, ox=0.0):
    """Diagonal garden lattice of strip width sw, spacing s (along x), filled with src."""
    x0, y0, x1, y1 = rect
    ctx.save()
    ctx.rectangle(x0, y0, x1 - x0, y1 - y0)
    ctx.clip()
    ctx.set_source(src) if not isinstance(src, str) else setc(ctx, src)
    hw = sw * math.sqrt(2) / 2
    span = (x1 - x0) + (y1 - y0)
    for k in range(int((x0 + y0 - span) // s) - 2, int((x1 + y1) // s) + 3):
        c = k * s + ox
        # x + y = c  band
        ctx.move_to(c - hw - y0 + 0, y0)
        ctx.line_to(c + hw - y0, y0)
        ctx.line_to(c + hw - y1, y1)
        ctx.line_to(c - hw - y1, y1)
        ctx.close_path()
        # x - y = c  band
        ctx.move_to(c - hw + y0, y0)
        ctx.line_to(c + hw + y0, y0)
        ctx.line_to(c + hw + y1, y1)
        ctx.line_to(c - hw + y1, y1)
        ctx.close_path()
    ctx.fill()
    ctx.restore()


def lattice_gap(x, y, s, ox=0.0):
    u = (math.floor((x + y - ox) / s) + 0.5) * s + ox
    v = (math.floor((x - y - ox) / s) + 0.5) * s + ox
    return (u + v) / 2, (u - v) / 2


def grey_fingers(ctx, gx, gy, t, n=4, spread=19, length=78, col="#8e9399", edge="#2c2f33"):
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for pass_, (c, wd) in enumerate(((edge, 19), (col, 13))):
        for i in range(n):
            dx = (i - (n - 1) / 2) * spread
            curl = 7 * math.sin(t * 1.25 + i * 0.9)
            ln = length * (0.82 if i in (0, n - 1) else 1.0)
            bx, by = gx + dx * 0.6, gy - 6
            tx, ty = gx + dx * 1.7, gy + ln + curl
            ctx.move_to(bx, by)
            ctx.curve_to(bx + dx * 0.4, by + ln * 0.45, tx + dx * 0.25, ty - ln * 0.25, tx, ty)
            setc(ctx, c)
            ctx.set_line_width(wd)
            ctx.stroke()
    # knuckle shading
    setc(ctx, "#5d6166", 0.5)
    for i in range(n):
        dx = (i - (n - 1) / 2) * spread
        ctx.arc(gx + dx * 1.05, gy + length * 0.42, 3, 0, TAU)
        ctx.fill()


# ----------------------------------------------------------------- file 009 scenes
class PorchLattice(Scene):
    """Memory: the back of a small house at night, porch light on, a child in the
    kitchen window. Thin grey fingers curl out through the lattice under the porch;
    from params.paper_line a crayon drawing slides out onto the grass."""
    has_dynamic = True
    fog = 0.3
    flicker = 0.03
    push = 0.09
    focus = (520 / 1080, 1010 / 1920)
    LAT = (0, 905, 1080, 1390)
    S, SW = 130, 24

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 0, 0, 400, [(0, "#05070c", 1), (1, "#101826", 1)]))
        ctx.rectangle(0, 0, W, 400)
        ctx.fill()
        for _ in range(40):
            setc(ctx, "#cfd8e6", rng.uniform(0.15, 0.5))
            ctx.arc(rng.uniform(0, W), rng.uniform(250, 340), rng.uniform(0.8, 1.8), 0, TAU)
            ctx.fill()
        # siding
        setc(ctx, "#1a1e26")
        ctx.rectangle(0, 360, W, 520)
        ctx.fill()
        for yy in range(372, 880, 34):
            setc(ctx, "#0f1217")
            ctx.rectangle(0, yy, W, 4)
            ctx.fill()
            setc(ctx, "#2a303a", 0.6)
            ctx.rectangle(0, yy + 4, W, 2)
            ctx.fill()
        # eave + gutter
        setc(ctx, "#07080b")
        ctx.rectangle(0, 330, W, 42)
        ctx.fill()
        setc(ctx, "#1c222b")
        ctx.rectangle(0, 368, W, 8)
        ctx.fill()
        # kitchen window with the child watching
        wx, wy, ww, wh = 140, 450, 250, 230
        setc(ctx, "#2b2621")
        ctx.rectangle(wx - 14, wy - 14, ww + 28, wh + 28)
        ctx.fill()
        lit_window(ctx, wx, wy, ww, wh, inner="#f3cf86", outer="#b5772c", bars=False)
        ctx.save()
        ctx.rectangle(wx, wy, ww, wh)
        ctx.clip()
        figure(ctx, wx + ww * 0.52, wy + 58, 175, "#2a1606", thin=1.05, shoulders=1.3)
        ctx.restore()
        setc(ctx, "#1b120a")
        ctx.rectangle(wx + ww / 2 - 5, wy, 10, wh)
        ctx.rectangle(wx, wy + wh * 0.45 - 5, ww, 10)
        ctx.fill()
        glow(ctx, wx + ww / 2, wy + wh / 2, 330, "#f0b45a", 0.14)
        # back door + porch light
        dx0, dy0, dw, dh = 600, 470, 170, 410
        setc(ctx, "#2b241c")
        ctx.rectangle(dx0 - 12, dy0 - 12, dw + 24, dh + 12)
        ctx.fill()
        setc(ctx, "#100d0a")
        ctx.rectangle(dx0, dy0, dw, dh)
        ctx.fill()
        lit_window(ctx, dx0 + 30, dy0 + 34, dw - 60, 110, inner="#6a5434", outer="#3a2c19")
        setc(ctx, "#08070a")
        ctx.rectangle(822, 500, 26, 40)
        ctx.fill()
        glow(ctx, 835, 520, 520, "#ffcf86", 0.30)
        glow(ctx, 835, 520, 60, "#fff1d0", 0.85)
        # railing
        rail = vgrad(ctx, 0, 640, 0, 860, [(0, "#5a4936", 1), (1, "#2c241b", 1)])
        ctx.set_source(rail)
        ctx.rectangle(0, 640, W, 22)
        ctx.rectangle(0, 836, W, 18)
        for x in range(10, W, 54):
            ctx.rectangle(x, 662, 14, 174)
        ctx.fill()
        setc(ctx, "#6e5a42")
        ctx.rectangle(0, 640, W, 4)
        ctx.fill()
        # fascia board
        ctx.set_source(vgrad(ctx, 0, 858, 0, 905, [(0, "#4d3f30", 1), (1, "#2a2219", 1)]))
        ctx.rectangle(0, 858, W, 47)
        ctx.fill()
        # darkness under the porch, then the lattice
        x0, y0, x1, y1 = self.LAT
        setc(ctx, "#020203")
        ctx.rectangle(x0, y0, x1 - x0, y1 - y0)
        ctx.fill()
        lat = vgrad(ctx, 0, y0, 0, y1, [(0, "#8a7458", 1), (0.5, "#5c4c39", 1), (1, "#2e261d", 1)])
        lattice(ctx, self.LAT, self.S, self.SW, lat)
        for px in (0, 352, 704, 1056):
            ctx.set_source(vgrad(ctx, 0, y0, 0, y1, [(0, "#4a3c2d", 1), (1, "#1d1813", 1)]))
            ctx.rectangle(px - 4, y0, 28, y1 - y0)
            ctx.fill()
        glow(ctx, 835, 905, 420, "#ffcf86", 0.10)
        # grass
        ctx.set_source(vgrad(ctx, 0, 1385, 0, H, [(0, "#121a12", 1), (1, "#040604", 1)]))
        ctx.rectangle(0, 1385, W, H - 1385)
        ctx.fill()
        setc(ctx, "#1d281b")
        ctx.set_line_width(3)
        for _ in range(260):
            gx = rng.uniform(0, W)
            gy = rng.uniform(1386, 1440)
            ctx.move_to(gx, gy)
            ctx.line_to(gx + rng.uniform(-6, 6), gy - rng.uniform(10, 26))
            ctx.stroke()
        self.gap = lattice_gap(520, 990, self.S)

    def dynamic(self, ctx, t):
        gx, gy = self.gap
        grey_fingers(ctx, gx, gy + 2, t, spread=25, length=104)
        tp = self.line_start(self.p.get("paper_line", 2)) + 1.2
        if t > tp:
            k = ramp(t, tp, tp + 1.4)
            ctx.save()
            ctx.rectangle(0, 1388, self.W, self.H)
            ctx.clip()
            ctx.translate(600, 1240 + 160 * k)
            ctx.rotate(math.radians(-3 + 9 * k))
            setc(ctx, "#000000", 0.35)
            ctx.rectangle(6, 8, 210, 150)
            ctx.fill()
            setc(ctx, "#d9d1bf")
            ctx.rectangle(0, 0, 210, 150)
            ctx.fill()
            r = np.random.default_rng(91)
            crayon_circle(ctx, 70, 50, 16, "#b8322b", 5, r)
            crayon_line(ctx, [(70, 66), (70, 110)], "#b8322b", 5, r)
            crayon_line(ctx, [(50, 84), (90, 84)], "#b8322b", 5, r)
            crayon_line(ctx, [(70, 110), (56, 134)], "#b8322b", 5, r)
            crayon_line(ctx, [(70, 110), (84, 134)], "#b8322b", 5, r)
            crayon_line(ctx, [(150, 30), (150, 140)], "#7c7f84", 5, r)
            crayon_circle(ctx, 150, 36, 12, "#7c7f84", 5, r)
            ctx.restore()


def _draw_swing_kid(ctx, r):
    crayon_line(ctx, [(20, 610), (760, 600)], "#3d8a3a", 9, r)
    crayon_circle(ctx, 120, 110, 50, "#e0b52a", 9, r)
    for q in range(8):
        a = q * TAU / 8
        crayon_line(ctx, [(120 + 70 * math.cos(a), 110 + 70 * math.sin(a)),
                          (120 + 100 * math.cos(a), 110 + 100 * math.sin(a))], "#e0b52a", 7, r)
    crayon_fill(ctx, lambda c: c.rectangle(610, 230, 44, 375), (610, 230, 654, 605), "#6b4423", r, gap=8)
    crayon_circle(ctx, 632, 180, 120, "#3d8a3a", 10, r, ry=95)
    crayon_line(ctx, [(615, 270), (430, 262)], "#6b4423", 11, r)
    crayon_line(ctx, [(455, 264), (455, 470)], "#222222", 5, r)
    crayon_line(ctx, [(545, 266), (545, 470)], "#222222", 5, r)
    crayon_line(ctx, [(440, 472), (560, 472)], "#6b4423", 10, r)
    crayon_circle(ctx, 500, 385, 32, "#b8322b", 7, r)
    crayon_line(ctx, [(500, 418), (500, 470)], "#b8322b", 7, r)
    crayon_line(ctx, [(500, 432), (458, 400)], "#b8322b", 6, r)
    crayon_line(ctx, [(500, 432), (542, 400)], "#b8322b", 6, r)
    crayon_line(ctx, [(490, 472), (470, 530)], "#b8322b", 6, r)
    crayon_line(ctx, [(510, 472), (530, 530)], "#b8322b", 6, r)
    crayon_line(ctx, [(488, 392), (500, 400), (512, 392)], "#222222", 4, r)
    # porch with lattice, grey fingers in a gap
    crayon_line(ctx, [(30, 420), (320, 420)], "#6b4423", 10, r)
    for x in range(30, 330, 48):
        crayon_line(ctx, [(x, 430), (x + 60, 600)], "#8a5a2b", 5, r, passes=2)
        crayon_line(ctx, [(x + 60, 430), (x, 600)], "#8a5a2b", 5, r, passes=2)
    crayon_fill(ctx, lambda c: c.arc(200, 515, 30, 0, TAU), (170, 485, 230, 545), "#222222", r, gap=5)
    for i in range(3):
        crayon_line(ctx, [(186 + i * 14, 520), (180 + i * 18, 556)], "#8a8a8a", 5, r)
    crayon_text(ctx, "ME", 380, 150, 46, "#2f5fb3", r)
    crayon_line(ctx, [(430, 215), (480, 330)], "#2f5fb3", 6, r)
    crayon_line(ctx, [(462, 312), (480, 336), (488, 306)], "#2f5fb3", 6, r)


def _draw_locker(ctx, r):
    crayon_line(ctx, [(20, 600), (760, 594)], "#6b4423", 8, r)
    for i in range(5):
        x = 50 + i * 138
        crayon_line(ctx, [(x, 590), (x, 110), (x + 124, 110), (x + 124, 590), (x, 590)], "#2f5fb3", 7, r)
        for v in range(3):
            crayon_line(ctx, [(x + 30, 150 + v * 18), (x + 94, 150 + v * 18)], "#2f5fb3", 4, r, passes=2)
        crayon_circle(ctx, x + 100, 360, 7, "#222222", 4, r)
    # last locker ajar, something grey inside
    x = 50 + 4 * 138
    crayon_fill(ctx, lambda c: c.rectangle(x + 4, 114, 40, 472), (x, 110, x + 48, 590), "#222222", r, gap=6)
    crayon_circle(ctx, x + 26, 300, 15, "#8a8a8a", 6, r)
    for i in range(3):
        crayon_line(ctx, [(x + 30, 352 + i * 12), (x + 64, 344 + i * 14)], "#8a8a8a", 5, r)
    # kid with backpack
    crayon_circle(ctx, 300, 280, 36, "#b8322b", 7, r)
    crayon_line(ctx, [(300, 318), (300, 470)], "#b8322b", 7, r)
    crayon_fill(ctx, lambda c: c.rectangle(252, 340, 44, 80), (252, 340, 296, 420), "#e0b52a", r, gap=7)
    crayon_line(ctx, [(300, 360), (350, 420)], "#b8322b", 6, r)
    crayon_line(ctx, [(300, 360), (256, 430)], "#b8322b", 6, r)
    crayon_line(ctx, [(300, 470), (272, 570)], "#b8322b", 6, r)
    crayon_line(ctx, [(300, 470), (330, 570)], "#b8322b", 6, r)
    crayon_text(ctx, "ME", 60, 26, 40, "#3d8a3a", r)
    crayon_line(ctx, [(110, 76), (262, 262)], "#3d8a3a", 6, r)
    crayon_line(ctx, [(240, 250), (264, 266), (264, 236)], "#3d8a3a", 6, r)


def _draw_wedding(ctx, r):
    crayon_line(ctx, [(160, 470), (180, 180), (390, 70), (600, 180), (620, 470)], "#3d8a3a", 10, r)
    for x, y in ((210, 220), (280, 130), (390, 100), (500, 130), (570, 220)):
        crayon_circle(ctx, x, y, 14, "#d6457a", 6, r)
    # two figures
    crayon_circle(ctx, 320, 260, 32, "#b8322b", 7, r)
    crayon_line(ctx, [(320, 292), (280, 450), (360, 450), (320, 292)], "#c9a400", 7, r)
    crayon_circle(ctx, 460, 255, 32, "#222222", 7, r)
    crayon_fill(ctx, lambda c: c.rectangle(440, 290, 40, 120), (440, 290, 480, 410), "#222222", r, gap=7)
    crayon_line(ctx, [(450, 410), (445, 470)], "#222222", 6, r)
    crayon_line(ctx, [(470, 410), (478, 470)], "#222222", 6, r)
    crayon_line(ctx, [(340, 330), (440, 330)], "#b8322b", 5, r)
    # chairs, and a small grey guest at the back waving
    for row, y in enumerate((520, 590)):
        for i in range(6):
            x = 70 + i * 110 + row * 20
            crayon_line(ctx, [(x, y), (x, y - 40), (x + 40, y - 40), (x + 40, y)], "#6b4423", 5, r, passes=2)
    gx = 715
    crayon_circle(ctx, gx, 470, 18, "#8a8a8a", 6, r)
    crayon_line(ctx, [(gx, 488), (gx, 570)], "#8a8a8a", 6, r)
    crayon_line(ctx, [(gx, 505), (gx - 40, 440)], "#8a8a8a", 5, r)
    for i in range(4):
        crayon_line(ctx, [(gx - 40, 440), (gx - 58 + i * 10, 410)], "#8a8a8a", 3, r, passes=2)
    crayon_text(ctx, "ME", 60, 120, 44, "#2f5fb3", r)
    crayon_line(ctx, [(120, 175), (280, 270)], "#2f5fb3", 6, r)


def _draw_asleep(ctx, r):
    crayon_fill(ctx, lambda c: c.rectangle(0, 0, 780, 680), (0, 0, 780, 680), "#1f2a52", r, gap=13, a=0.35)
    crayon_line(ctx, [(470, 70), (720, 70), (720, 260), (470, 260), (470, 70)], "#2f5fb3", 8, r)
    crayon_line(ctx, [(595, 70), (595, 260)], "#2f5fb3", 6, r)
    crayon_circle(ctx, 540, 140, 30, "#e0b52a", 7, r)
    crayon_fill(ctx, lambda c: c.rectangle(90, 400, 470, 150), (90, 400, 560, 550), "#b8322b", r, gap=8, a=0.7)
    crayon_line(ctx, [(90, 400), (560, 400), (560, 550), (90, 550), (90, 400)], "#7a1f1a", 7, r)
    crayon_line(ctx, [(80, 330), (80, 610)], "#6b4423", 10, r)
    crayon_line(ctx, [(570, 470), (570, 610)], "#6b4423", 10, r)
    crayon_circle(ctx, 165, 370, 46, "#efefef", 6, r, ry=28)
    crayon_circle(ctx, 170, 350, 30, "#b8322b", 7, r)
    crayon_line(ctx, [(154, 350), (164, 356)], "#222222", 4, r)
    crayon_line(ctx, [(178, 350), (188, 356)], "#222222", 4, r)
    crayon_text(ctx, "ME", 230, 280, 40, "#e0b52a", r)
    # it stands at the foot of the bed
    gx = 650
    crayon_fill(ctx, lambda c: (c.arc(gx, 330, 26, 0, TAU)), (gx - 30, 300, gx + 30, 360), "#8a8a8a", r, gap=5)
    crayon_line(ctx, [(gx, 356), (gx, 520)], "#8a8a8a", 9, r)
    crayon_line(ctx, [(gx, 380), (gx - 60, 470), (gx - 64, 520)], "#8a8a8a", 5, r)
    crayon_line(ctx, [(gx, 380), (gx + 50, 480), (gx + 48, 530)], "#8a8a8a", 5, r)
    crayon_line(ctx, [(gx, 520), (gx - 20, 610)], "#8a8a8a", 6, r)
    crayon_line(ctx, [(gx, 520), (gx + 20, 610)], "#8a8a8a", 6, r)
    for ex in (-9, 9):
        crayon_circle(ctx, gx + ex, 326, 3, "#111111", 4, r)


def _draw_now(ctx, r):
    crayon_fill(ctx, lambda c: c.rectangle(0, 0, 780, 300), (0, 0, 780, 300), "#1f2a52", r, gap=12, a=0.4)
    crayon_circle(ctx, 120, 90, 34, "#e0b52a", 7, r)
    crayon_line(ctx, [(20, 610), (760, 602)], "#3d8a3a", 9, r)
    # porch and lattice
    crayon_line(ctx, [(40, 240), (520, 240)], "#6b4423", 11, r)
    for x in range(50, 520, 60):
        crayon_line(ctx, [(x, 180), (x, 240)], "#6b4423", 6, r, passes=2)
    crayon_line(ctx, [(40, 180), (520, 180)], "#6b4423", 7, r)
    for x in range(40, 500, 76):
        crayon_line(ctx, [(x, 250), (x + 80, 600)], "#8a5a2b", 5, r, passes=2)
        crayon_line(ctx, [(x + 80, 250), (x, 600)], "#8a5a2b", 5, r, passes=2)
    crayon_fill(ctx, lambda c: c.arc(285, 440, 48, 0, TAU), (237, 392, 333, 488), "#222222", r, gap=5)
    for i in range(4):
        crayon_line(ctx, [(262 + i * 15, 446), (250 + i * 20, 510)], "#d9a27c", 10, r)
    crayon_circle(ctx, 282, 482, 6, "#e0b52a", 6, r)
    crayon_text(ctx, "ME", 120, 300, 40, "#2f5fb3", r)
    crayon_line(ctx, [(180, 350), (250, 432)], "#2f5fb3", 6, r)
    crayon_line(ctx, [(230, 424), (252, 436), (250, 410)], "#2f5fb3", 6, r)
    # the swing, and him on it with a crayon
    crayon_fill(ctx, lambda c: c.rectangle(690, 200, 40, 405), (690, 200, 730, 605), "#6b4423", r, gap=8)
    crayon_line(ctx, [(700, 230), (560, 225)], "#6b4423", 10, r)
    crayon_line(ctx, [(585, 228), (585, 460)], "#222222", 4, r)
    crayon_line(ctx, [(665, 230), (665, 460)], "#222222", 4, r)
    crayon_line(ctx, [(575, 462), (675, 462)], "#6b4423", 9, r)
    gx = 625
    crayon_fill(ctx, lambda c: c.arc(gx, 375, 24, 0, TAU), (gx - 26, 349, gx + 26, 401), "#8a8a8a", r, gap=5)
    crayon_line(ctx, [(gx, 398), (gx, 458)], "#8a8a8a", 9, r)
    crayon_line(ctx, [(gx, 415), (gx - 36, 445)], "#8a8a8a", 5, r)
    crayon_line(ctx, [(gx, 415), (gx + 34, 440)], "#8a8a8a", 5, r)
    crayon_line(ctx, [(gx + 34, 440), (gx + 52, 420)], "#b8322b", 7, r)
    crayon_line(ctx, [(gx - 6, 462), (gx - 12, 520)], "#8a8a8a", 5, r)
    crayon_line(ctx, [(gx + 6, 462), (gx + 12, 520)], "#8a8a8a", 5, r)
    for ex in (-8, 8):
        crayon_circle(ctx, gx + ex, 372, 3, "#111111", 4, r)


DRAWINGS = {"swing": _draw_swing_kid, "locker": _draw_locker, "wedding": _draw_wedding,
            "asleep": _draw_asleep, "now": _draw_now}


class CrayonDrawings(Scene):
    """Flashlight under the porch: a rusted coffee can and a growing pile of crayon
    drawings. set 'past' slaps down swing -> locker -> wedding -> asleep on cue words;
    set 'now' shows the newest drawing and the camera searches it (fingers, then swing)."""
    has_dynamic = True
    fog = 0.12
    flicker = 0.0
    vignette = 0.6
    push = 0.05
    SW_, SH_ = 780, 680
    CX, CY = 540, 680

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.set = self.p.get("set", "past")
        if self.set == "now":
            self.seq = [("wedding", -0.5, -8, 18, -4.0), ("asleep", -0.5, 14, -10, 3.0), ("now", 0.0, 0, 0, -1.0)]
        else:
            self.seq = [("swing", self.word_time("drawings", default=1.0) + 0.1, 0, 0, -2.5),
                        ("locker", self.word_time("twelve", default=3.0), 16, -12, 2.0),
                        ("wedding", self.word_time("wedding", default=5.0), -14, 10, -1.5),
                        ("asleep", self.line_start(3), 8, 4, 1.8)]
        self.sheets = {}

    def sheet(self, name):
        if name in self.sheets:
            return self.sheets[name]
        r = np.random.default_rng(sum(ord(ch) * (i + 1) for i, ch in enumerate(name)))
        w, h = self.SW_, self.SH_
        ink = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
        c = cairo.Context(ink)
        DRAWINGS[name](c, r)
        wax_texture(ink, r, 0.45)
        s = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
        c = cairo.Context(s)
        c.set_source(rgrad(w * 0.45, h * 0.4, 50, w * 0.8, [(0, "#efe7d6", 1), (1, "#cfc3aa", 1)]))
        c.rectangle(0, 0, w, h)
        c.fill()
        setc(c, "#b8ab90", 0.5)
        c.set_line_width(2)
        c.move_to(0, h * 0.52)
        c.line_to(w, h * 0.5)
        c.stroke()
        c.set_source_surface(ink, 0, 0)
        c.paint()
        self.sheets[name] = s
        return s

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        fill_bg(ctx, W, H, "#0d0a07")
        for _ in range(1400):
            setc(ctx, rng.choice(["#1b150f", "#050403", "#241b12"]), rng.uniform(0.4, 0.9))
            ctx.arc(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(1, 5), 0, TAU)
            ctx.fill()
        # stray papers in the dirt
        for (x, y, a) in ((-40, 1180, 0.4), (840, 260, -0.3), (40, 1560, -0.2), (900, 1040, 0.6)):
            ctx.save()
            ctx.translate(x, y)
            ctx.rotate(a)
            setc(ctx, "#8f8676", 0.55)
            ctx.rectangle(0, 0, 260, 200)
            ctx.fill()
            ctx.restore()
        # the coffee can
        cx, top, cw, ch = 860, 1330, 190, 230
        ctx.set_source(vgrad(ctx, cx - cw / 2, 0, cx + cw / 2, 0,
                             [(0, "#2a1408", 1), (0.35, "#7a4220", 1), (0.6, "#5b2f15", 1), (1, "#1c0d05", 1)]))
        ctx.rectangle(cx - cw / 2, top, cw, ch)
        ctx.fill()
        ctx.save()
        ctx.translate(cx, top + ch)
        ctx.scale(cw / 2, 22)
        ctx.arc(0, 0, 1, 0, math.pi)
        ctx.restore()
        ctx.fill()
        setc(ctx, "#3a1e0c", 0.8)
        ctx.rectangle(cx - cw / 2, top + 70, cw, 80)
        ctx.fill()
        for _ in range(30):
            setc(ctx, "#a0582a", rng.uniform(0.2, 0.6))
            ctx.arc(cx + rng.uniform(-cw / 2, cw / 2), top + rng.uniform(0, ch), rng.uniform(2, 7), 0, TAU)
            ctx.fill()
        ctx.save()
        ctx.translate(cx, top)
        ctx.scale(cw / 2, 22)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        setc(ctx, "#140904")
        ctx.fill_preserve()
        setc(ctx, "#8a5a33")
        ctx.set_line_width(3)
        ctx.stroke()
        for i, a in enumerate((-0.3, 0.1, 0.35)):
            ctx.save()
            ctx.translate(cx - 40 + i * 35, top + 4)
            ctx.rotate(a)
            setc(ctx, "#cfc6b3")
            ctx.rectangle(-30, -60, 60, 64)
            ctx.fill()
            ctx.restore()

    def camera(self, t):
        z, fx, fy = super().camera(t)
        if self.set != "now":
            return z, fx, fy
        p1, p2 = self.line_start(2) + 1.0, self.line_start(3)
        # sheet coords -> frame coords
        def frame(px, py):
            return (self.CX - self.SW_ / 2 + px) / self.W, (self.CY - self.SH_ / 2 + py) / self.H
        f0 = (0.5, 0.42)
        f1 = frame(270, 450)
        f2 = frame(625, 420)
        a = ramp(t, p1, p1 + 1.6)
        b = ramp(t, p2, p2 + 1.6)
        fx = f0[0] + (f1[0] - f0[0]) * a + (f2[0] - f1[0]) * b
        fy = f0[1] + (f1[1] - f0[1]) * a + (f2[1] - f1[1]) * b
        z = 1.0 + 0.05 * smooth(t / self.dur) + 0.45 * a
        return z, fx, fy

    def dynamic(self, ctx, t):
        W, H = self.W, self.H
        for name, ts, dx, dy, rot in self.seq:
            if t < ts:
                continue
            k = ramp(t, ts, ts + 0.22)
            s = 1.0 + 0.06 * (1 - k)
            ctx.save()
            ctx.translate(self.CX + dx, self.CY + dy)
            ctx.rotate(math.radians(rot))
            ctx.scale(s, s)
            setc(ctx, "#000000", 0.45 * k)
            ctx.rectangle(-self.SW_ / 2 + 10, -self.SH_ / 2 + 14, self.SW_, self.SH_)
            ctx.fill()
            ctx.set_source_surface(self.sheet(name), -self.SW_ / 2, -self.SH_ / 2)
            ctx.paint_with_alpha(k)
            ctx.restore()
        # flashlight: starts on the can, swings up to the drawings
        if self.set == "past":
            m = ramp(t, self.seq[0][1] - 0.8, self.seq[0][1] + 0.2)
        else:
            m = 1.0
        lx = 820 + (540 - 820) * m + 14 * math.sin(t * 0.9)
        ly = 1330 + (690 - 1330) * m + 10 * math.sin(t * 1.3 + 1)
        ctx.set_source(rgrad(lx, ly, 260 - 60 * (1 - m), 1150,
                             [(0, "#000000", 0.0), (0.45, "#000000", 0.55), (1, "#000000", 0.92)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        glow(ctx, lx, ly, 420, "#fff2d6", 0.07)


class UnderPorch(Scene):
    """Under the porch looking out through the lattice at the moonlit yard and a tree
    swing. Something crawls out through the open access panel (line 0), the panel
    swings shut at 'clicks' (line 1), and from line 2 a small grey figure swings."""
    has_dynamic = True
    fog = 0.22
    vignette = 0.7
    push = 0.08
    focus = (0.55, 0.55)
    S, SW = 200, 22
    LAT = (0, 430, 1080, 1520)
    DOOR = (400, 1200, 680, 1520)
    PIV = (600, 412)
    ROPE = 548

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.t_click = self.word_time("clicks", default=self.line_start(1) + 0.5)
        self.layers = None

    def _layer(self, fn):
        s = cairo.ImageSurface(cairo.FORMAT_ARGB32, self.W, self.H)
        fn(cairo.Context(s))
        s.flush()
        return s

    def _frame_layer(self, ctx):
        W, H, rng = self.W, self.H, np.random.default_rng(66)
        x0, y0, x1, y1 = self.LAT
        dx0, dy0, dx1, dy1 = self.DOOR
        ctx.save()
        ctx.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
        ctx.rectangle(0, 0, W, H)
        ctx.rectangle(dx0, dy0, dx1 - dx0, dy1 - dy0)
        ctx.clip()
        lattice(ctx, self.LAT, self.S, self.SW, "#060606")
        ctx.restore()
        setc(ctx, "#2d3646", 0.35)
        ctx.set_line_width(2)
        ctx.save()
        ctx.rectangle(0, y0, W, y1 - y0)
        ctx.clip()
        ctx.restore()
        # posts and the panel frame
        setc(ctx, "#070605")
        for px in (0, 380, 680, 1060):
            ctx.rectangle(px, y0, 22, y1 - y0)
        ctx.rectangle(dx0 - 20, dy0 - 22, dx1 - dx0 + 40, 22)
        ctx.fill()
        # deck underside
        ctx.set_source(vgrad(ctx, 0, 0, 0, y0 + 10, [(0, "#020202", 1), (1, "#0b0907", 1)]))
        ctx.rectangle(0, 0, W, y0 + 10)
        ctx.fill()
        for i, yy in enumerate(range(40, y0, 56)):
            setc(ctx, "#6a7a96", 0.18 + 0.12 * (i / 7))
            ctx.rectangle(0, yy, W, 2)
            ctx.fill()
        for jx in (180, 560, 940):
            setc(ctx, "#030303")
            ctx.move_to(jx - 40, 0)
            ctx.line_to(jx + 40, 0)
            ctx.line_to(jx + 30, y0 + 10)
            ctx.line_to(jx - 30, y0 + 10)
            ctx.close_path()
            ctx.fill()
        setc(ctx, "#b9c2cf", 0.12)
        ctx.set_line_width(1.2)
        for cx, cy, rr in ((60, 40, 140), (1030, 60, 120)):
            for k in range(5):
                ctx.arc(cx, cy, rr * (k + 1) / 5, 0.2, 1.4)
                ctx.stroke()
        # dirt floor in front of the lattice
        ctx.set_source(vgrad(ctx, 0, y1, 0, H, [(0, "#0b0a08", 1), (1, "#030302", 1)]))
        ctx.rectangle(0, y1, W, H - y1)
        ctx.fill()
        for _ in range(500):
            setc(ctx, rng.choice(["#15120e", "#020202"]), 0.8)
            ctx.arc(rng.uniform(0, W), rng.uniform(y1, H), rng.uniform(1, 6), 0, TAU)
            ctx.fill()
        ctx.set_source(vgrad(ctx, 0, 0, 220, 0, [(0, "#3a1d0c", 1), (0.5, "#5b2f15", 1), (1, "#1c0d05", 1)]))
        ctx.rectangle(110, 1600, 150, 170)
        ctx.fill()
        setc(ctx, "#12080a")
        ctx.save()
        ctx.translate(185, 1600)
        ctx.scale(75, 16)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.fill()
        for (x, y, a) in ((300, 1640, 0.3), (40, 1800, -0.4), (330, 1790, 0.1)):
            ctx.save()
            ctx.translate(x, y)
            ctx.rotate(a)
            setc(ctx, "#6d6658", 0.35)
            ctx.rectangle(0, 0, 170, 120)
            ctx.fill()
            ctx.restore()

    def _door_layer(self, ctx):
        dx0, dy0, dx1, dy1 = self.DOOR
        lattice(ctx, self.DOOR, self.S * 0.7, self.SW * 0.8, "#080807")
        setc(ctx, "#080706")
        ctx.rectangle(dx0, dy0, 16, dy1 - dy0)
        ctx.rectangle(dx1 - 16, dy0, 16, dy1 - dy0)
        ctx.rectangle(dx0, dy0, dx1 - dx0, 16)
        ctx.fill()

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 300, 0, 1060, [(0, "#121c2e", 1), (1, "#33476a", 1)]))
        ctx.rectangle(0, 0, W, 1070)
        ctx.fill()
        moon(ctx, 300, 600, 34)
        treeline(ctx, 990, 80, "#0d1520", rng, W)
        ctx.set_source(vgrad(ctx, 0, 1050, 0, 1600, [(0, "#34493f", 1), (1, "#16211b", 1)]))
        ctx.rectangle(0, 1050, W, H - 1050)
        ctx.fill()
        ctx.save()
        ctx.translate(560, 1300)
        ctx.scale(1.0, 0.22)
        glow(ctx, 0, 0, 380, "#9fb3cc", 0.16)
        ctx.restore()
        setc(ctx, "#05070a")
        ctx.move_to(812, 1120)
        ctx.curve_to(824, 800, 818, 600, 830, 360)
        ctx.line_to(878, 360)
        ctx.curve_to(868, 620, 880, 820, 892, 1120)
        ctx.close_path()
        ctx.fill()
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_width(26)
        ctx.move_to(850, 440)
        ctx.curve_to(760, 420, 660, 400, 540, 392)
        ctx.stroke()
        tree(ctx, 860, 380, 120, -math.pi / 2 + 0.2, 16, 5, rng)
        tree(ctx, 600, 396, 80, -math.pi / 2 - 0.4, 8, 4, rng)

    def _crawler(self, ctx, x, y, sc, ang, ph, a):
        ctx.save()
        ctx.translate(x, y)
        ctx.rotate(ang)
        ctx.scale(sc, sc)
        setc(ctx, "#2a2d31", a)
        ctx.save()
        ctx.scale(70, 30)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.fill()
        ctx.arc(78, -4, 26, 0, TAU)
        ctx.fill()
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_width(11)
        for (bx, side, off) in ((40, -1, 0.0), (40, 1, math.pi), (-40, -1, math.pi), (-40, 1, 0.0)):
            sw = math.sin(ph + off)
            kx, ky = bx + 30 * sw, side * 58
            fx, fy = bx + 55 * sw + (25 if bx > 0 else -25), side * 92
            ctx.move_to(bx, side * 18)
            ctx.line_to(kx, ky)
            ctx.line_to(fx, fy)
            ctx.stroke()
        ctx.restore()

    def dynamic(self, ctx, t):
        if self.layers is None:
            self.layers = (self._layer(self._frame_layer), self._layer(self._door_layer))
        frame_l, door_l = self.layers
        t_sit = self.line_start(2) - 0.4
        sit = ramp(t, t_sit, t_sit + 0.8)
        # swing (behind the lattice)
        th = 0.04 * math.sin(1.45 * (t - t_sit)) * sit
        px, py = self.PIV
        ctx.save()
        ctx.translate(px, py)
        ctx.rotate(th)
        setc(ctx, "#05070a")
        ctx.set_line_width(6)
        for rx in (-48, 48):
            ctx.move_to(rx, 0)
            ctx.line_to(rx, self.ROPE)
        ctx.stroke()
        ctx.rectangle(-62, self.ROPE, 124, 14)
        ctx.fill()
        if sit > 0:
            col = "#aab0b8"
            info = figure(ctx, 0, self.ROPE - 147, 105, col, a=sit, thin=0.9, neck=0.03, tilt=-10,
                          shoulders=1.0)
            setc(ctx, col, sit)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.set_line_width(7)
            sy = info["shoulder_y"] + 6
            for s in (-1, 1):
                ctx.move_to(s * 16, sy)
                ctx.line_to(s * 38, sy + 40)
                ctx.line_to(s * 48, self.ROPE - 70)
                ctx.stroke()
                ctx.move_to(s * 12, self.ROPE)
                ctx.line_to(s * 18, self.ROPE + 70)
                ctx.stroke()
            hx, hy, _, _ = info["head"]
            ea = 0.8 * ramp(t, self.line_start(2) + 0.6, self.line_start(2) + 1.4)
            for ex in (-6, 6):
                glow(ctx, hx + ex, hy + 2, 7, "#e6edf5", ea)
        ctx.restore()
        # the crawler
        c0, c1 = self.line_start(0) + 0.2, self.line_start(1) + 0.4
        s = (t - c0) / (c1 - c0)
        behind = 0.0 <= s <= 1.0 and s > 0.62
        def draw_crawler():
            if s < 0.62:
                q = smooth(s / 0.62)
                x, y = 160 + (540 - 160) * q, 1900 + (1460 - 1900) * q
                sc = 1.7 + (0.5 - 1.7) * q
            else:
                q = smooth((s - 0.62) / 0.38)
                x, y = 540 + (640 - 540) * q, 1460 + (1250 - 1460) * q
                sc = 0.5 + (0.28 - 0.5) * q
            ang = math.atan2(-440, 380) if s < 0.62 else math.atan2(-210, 100)
            a = min(1.0, s / 0.1) * (1 - ramp(s, 0.85, 1.0))
            self._crawler(ctx, x, y, sc, ang, t * 9.0, a)
        if behind:
            draw_crawler()
        ctx.set_source_surface(frame_l, 0, 0)
        ctx.paint()
        dx0, dy0, dx1, dy1 = self.DOOR
        k = ramp(t, self.t_click - 0.3, self.t_click)
        ctx.save()
        ctx.translate(dx0, 0)
        ctx.scale(0.05 + 0.95 * k, 1.0)
        ctx.translate(-dx0, 0)
        ctx.set_source_surface(door_l, 0, 0)
        ctx.paint()
        ctx.restore()
        if 0.0 <= s < 0.62:
            draw_crawler()

    def camera(self, t):
        z, fx, fy = super().camera(t)
        j = ramp(t, self.t_click, self.t_click + 0.05) * (1 - ramp(t, self.t_click + 0.05, self.t_click + 0.4))
        return z + 0.015 * j, fx, fy + 0.004 * j


SCENES = {
    "window_across": WindowAcross,
    "glass_hands": GlassHands,
    "binoculars": Binoculars,
    "porch_lattice": PorchLattice,
    "crayon_drawings": CrayonDrawings,
    "under_porch": UnderPorch,
    "end_card": EndCard,
}
