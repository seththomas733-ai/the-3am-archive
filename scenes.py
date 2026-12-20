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


def crack_path(rng, x, y, ang, length, steps, jitter=0.45):
    pts = [(x, y)]
    seg = length / steps
    for _ in range(steps):
        ang += rng.uniform(-jitter, jitter)
        x += math.cos(ang) * seg
        y += math.sin(ang) * seg
        pts.append((x, y))
    return pts


def poly(ctx, pts):
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)


class FrozenLake(Scene):
    """(File 003) A lone plywood ice-fishing shanty far out on a frozen lake at night:
    warm light in its window, snow blowing across the ice. On params.knock_line the
    window light jumps and a crack runs out from under the shanty, one step per knock."""
    has_dynamic = True
    fog = 0.3
    push = 0.15
    focus = (540 / 1080, 900 / 1920)
    HORIZON = 790
    BASE = 990
    WIN = (590, 846, 58, 50)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        hz = self.HORIZON
        ctx.set_source(vgrad(ctx, 0, 0, 0, hz, [(0, "#03050a", 1), (0.55, "#0a1220", 1), (1, "#1c2a3e", 1)]))
        ctx.rectangle(0, 0, W, hz + 5)
        ctx.fill()
        for _ in range(190):
            x, y = rng.uniform(0, W), rng.uniform(240, hz - 30)
            setc(ctx, "#dfe6f0", rng.uniform(0.15, 0.75))
            ctx.arc(x, y, rng.uniform(0.6, 2.1), 0, TAU)
            ctx.fill()
        moon(ctx, 830, 470, 30)
        treeline(ctx, hz - 46, 44, "#070b11", rng, W, step=11)
        # the ice
        ctx.set_source(vgrad(ctx, 0, hz, 0, H, [(0, "#3d4d63", 1), (0.12, "#2c3a4e", 1),
                                                (0.45, "#18212e", 1), (1, "#07090d", 1)]))
        ctx.rectangle(0, hz, W, H - hz)
        ctx.fill()
        # moonlight smear on the ice
        ctx.save()
        ctx.translate(830, hz + 120)
        ctx.scale(0.35, 1.0)
        glow(ctx, 0, 0, 260, "#9fb3cc", 0.18)
        ctx.restore()
        # wind-blown snow streaks, bigger toward the viewer
        for _ in range(260):
            y = hz + (H - hz) * rng.random() ** 1.6
            k = (y - hz) / (H - hz)
            x = rng.uniform(-100, W + 100)
            lw = 40 + 260 * k * rng.uniform(0.5, 1.4)
            ctx.save()
            ctx.translate(x, y)
            ctx.scale(lw, 2 + 9 * k)
            setc(ctx, "#a9b9cc", rng.uniform(0.03, 0.09) * (1.2 - k))
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.restore()
            ctx.fill()
        # old pressure cracks in the foreground
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for _ in range(7):
            pts = crack_path(rng, rng.uniform(0, W), rng.uniform(1250, 1800), rng.uniform(-0.4, 0.4) + (math.pi if rng.random() < 0.5 else 0), rng.uniform(200, 500), 9)
            setc(ctx, "#020304", 0.55)
            ctx.set_line_width(2.5)
            poly(ctx, pts)
            ctx.stroke()
            setc(ctx, "#7f93ab", 0.10)
            ctx.set_line_width(1.2)
            poly(ctx, [(x + 1, y + 2) for x, y in pts])
            ctx.stroke()
        # the shanty
        b = self.BASE
        ctx.save()
        ctx.translate(540, b + 6)
        ctx.scale(1.0, 0.12)
        glow(ctx, 0, 0, 260, "#000000", 0.75)
        ctx.restore()
        setc(ctx, "#0c0e12")
        ctx.move_to(400, b)
        ctx.line_to(400, 760)
        ctx.line_to(690, 790)
        ctx.line_to(690, b)
        ctx.close_path()
        ctx.fill()
        setc(ctx, "#070809")
        ctx.move_to(388, 752)
        ctx.line_to(704, 785)
        ctx.line_to(704, 797)
        ctx.line_to(388, 764)
        ctx.close_path()
        ctx.fill()
        setc(ctx, "#15181e")
        for xx in range(430, 690, 44):
            ctx.rectangle(xx, 770 + (xx - 400) * 0.1, 2, b - 772 - (xx - 400) * 0.1)
        ctx.fill()
        # door with a sliver of light at its edge
        setc(ctx, "#08090b")
        ctx.rectangle(428, 840, 92, b - 840)
        ctx.fill()
        setc(ctx, "#f0a850", 0.55)
        ctx.rectangle(519, 842, 3, b - 844)
        ctx.fill()
        # stovepipe
        setc(ctx, "#06070a")
        ctx.rectangle(640, 700, 16, 90)
        ctx.rectangle(634, 696, 28, 10)
        ctx.fill()
        # lantern light spilling onto the ice
        ctx.save()
        ctx.translate(560, b + 26)
        ctx.scale(1.0, 0.16)
        glow(ctx, 0, 0, 220, "#f0a850", 0.28)
        ctx.restore()
        # sled and auger beside it
        setc(ctx, "#08090c")
        ctx.move_to(712, b - 4)
        ctx.line_to(812, b - 4)
        ctx.curve_to(830, b - 4, 836, b - 22, 826, b - 30)
        ctx.line_to(712, b - 30)
        ctx.close_path()
        ctx.fill()
        ctx.set_line_width(6)
        ctx.move_to(352, b + 4)
        ctx.line_to(346, 868)
        ctx.stroke()
        ctx.set_line_width(7)
        ctx.move_to(316, 872)
        ctx.line_to(378, 864)
        ctx.stroke()
        # pre-baked snow particles
        self.snow = [(rng.uniform(0, W), rng.uniform(300, 1700), rng.uniform(1.2, 3.6), rng.uniform(90, 220), rng.uniform(0, TAU))
                     for _ in range(140)]
        k_line = self.p.get("knock_line")
        self.knocks = []
        if k_line is not None:
            t0 = self.line_start(k_line)
            self.knocks = [t0, t0 + 0.3]
        self.crack = crack_path(np.random.default_rng(3), 548, b + 8, math.pi / 2 + 0.25, 560, 14, 0.35)

    def dynamic(self, ctx, t):
        x, y, w, h = self.WIN
        jump = 0.0
        for tk in self.knocks:
            if t >= tk:
                jump = max(jump, math.exp(-(t - tk) / 0.18))
        flick = 0.9 + 0.1 * math.sin(t * 13.0) * math.sin(t * 2.3) - 0.55 * jump
        glow(ctx, x + w / 2, y + h / 2, 120, "#f0b45a", 0.22 * flick)
        lit_window(ctx, x, y, w, h, inner="#f6c878", outer="#b06d22", frame="#0b0805")
        setc(ctx, "#000000", max(0.0, 1 - flick))
        ctx.rectangle(x, y, w, h)
        ctx.fill()
        # crack grows one step per knock
        n_k = sum(1 for tk in self.knocks if t >= tk)
        if n_k:
            frac = 0.0
            for i, tk in enumerate(self.knocks):
                frac = max(frac, (i + ramp(t, tk, tk + 0.12)) / len(self.knocks))
            m = max(2, int(len(self.crack) * frac))
            pts = self.crack[:m]
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.set_line_join(cairo.LINE_JOIN_ROUND)
            setc(ctx, "#010203", 0.8)
            ctx.set_line_width(4)
            poly(ctx, pts)
            ctx.stroke()
            setc(ctx, "#b8cadc", 0.22)
            ctx.set_line_width(1.5)
            poly(ctx, [(px + 2, py + 2) for px, py in pts])
            ctx.stroke()
        # blowing snow
        for sx, sy, r, v, ph in self.snow:
            xx = (sx + v * t) % (self.W + 40) - 20
            yy = sy + 18 * math.sin(t * 0.8 + ph)
            setc(ctx, "#dfe8f2", 0.35)
            ctx.arc(xx, yy, r, 0, TAU)
            ctx.fill()


class IceHole(Scene):
    """(File 003) Straight down at the floor of the ice shanty: lantern-lit ice, a round
    hole of black water with a fishing line in it. Ripples spread when the narrator knocks
    (params.my_knock_line, word 'knock') and harder when something answers
    (params.answer_line). With params.prints: the lantern is out, the hole is wider and
    ragged, and a flashlight sweeps from the hole along wet boot prints to the narrator's
    own boots on the second line."""
    has_dynamic = True
    fog = 0.12
    push = 0.08
    focus = (0.5, 0.45)
    HC = (540, 760)

    def _floor(self, ctx, lit, prints):
        W, H = self.W, self.H
        rng = np.random.default_rng(self.p.get("seed", 9))
        hx, hy = self.HC
        r = 200 if prints else 150
        base = "#4a5b6e" if lit else "#3a4b5e"
        fill_bg(ctx, W, H, base)
        ctx.set_source(rgrad(hx, hy, 40, 1100, [(0, "#61748a", 1), (0.6, "#33414f", 1), (1, "#121820", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        # frozen bubbles and scratches in the ice
        for _ in range(240):
            x, y = rng.uniform(0, W), rng.uniform(0, H)
            setc(ctx, "#dfe9f2", rng.uniform(0.05, 0.22))
            ctx.arc(x, y, rng.uniform(1, 6), 0, TAU)
            ctx.fill()
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for _ in range(40):
            x, y = rng.uniform(0, W), rng.uniform(0, H)
            a = rng.uniform(0, TAU)
            l = rng.uniform(40, 220)
            setc(ctx, "#e4edf5", rng.uniform(0.04, 0.12))
            ctx.set_line_width(rng.uniform(1, 3))
            ctx.move_to(x, y)
            ctx.line_to(x + math.cos(a) * l, y + math.sin(a) * l)
            ctx.stroke()
        for _ in range(6):
            pts = crack_path(rng, hx + rng.uniform(-60, 60), hy + rng.uniform(-60, 60), rng.uniform(0, TAU), rng.uniform(300, 700), 12)
            setc(ctx, "#0c1218", 0.35)
            ctx.set_line_width(2.2)
            poly(ctx, pts)
            ctx.stroke()
            setc(ctx, "#e8f0f7", 0.12)
            ctx.set_line_width(1.2)
            poly(ctx, [(x + 2, y + 1) for x, y in pts])
            ctx.stroke()
        # plywood wall edge at the top, bucket and the jig rod
        setc(ctx, "#1b1610")
        ctx.rectangle(0, 0, W, 300)
        ctx.fill()
        setc(ctx, "#2a2117")
        for yy in range(20, 300, 70):
            ctx.rectangle(0, yy, W, 3)
        ctx.fill()
        setc(ctx, "#0e0b08")
        ctx.rectangle(0, 292, W, 14)
        ctx.fill()
        # five-gallon bucket seen from above: white rim, dark inside, wire handle
        ctx.save()
        ctx.translate(890, 480)
        ctx.scale(1.0, 0.9)
        glow(ctx, 14, 20, 170, "#000000", 0.5)
        ctx.restore()
        setc(ctx, "#c9cdd0" if lit else "#9aa2a8")
        ctx.arc(890, 470, 112, 0, TAU)
        ctx.fill()
        setc(ctx, "#8d9398" if lit else "#6a7177")
        ctx.arc(890, 470, 96, 0, TAU)
        ctx.fill()
        ctx.set_source(rgrad(905, 485, 10, 92, [(0, "#2a2f34", 1), (1, "#5c6369", 1)]))
        ctx.arc(890, 470, 90, 0, TAU)
        ctx.fill()
        setc(ctx, "#b8bec2", 0.9)
        ctx.set_line_width(4)
        ctx.move_to(780, 470)
        ctx.curve_to(800, 330, 980, 330, 1000, 470)
        ctx.stroke()
        setc(ctx, "#0a0b0d")
        ctx.set_line_width(10)
        ctx.move_to(130, 1010)
        ctx.line_to(400, 860)
        ctx.stroke()
        ctx.set_line_width(4)
        ctx.move_to(400, 860)
        ctx.line_to(hx - 40, hy - 30)
        ctx.stroke()
        setc(ctx, "#111316")
        ctx.arc(205, 968, 26, 0, TAU)
        ctx.fill()
        # slush rim and the hole
        ctx.save()
        ctx.translate(hx, hy)
        pts = []
        for i in range(90):
            a = TAU * i / 90
            rr = r * (1 + (0.09 if prints else 0.03) * math.sin(a * 5 + 1) + (0.06 if prints else 0.015) * rng.standard_normal())
            pts.append((math.cos(a) * rr, math.sin(a) * rr))
        self._hole_pts = [(hx + x, hy + y) for x, y in pts]
        setc(ctx, "#e6edf3", 0.55 if lit else 0.4)
        ctx.set_line_width(36 if prints else 28)
        poly(ctx, pts)
        ctx.close_path()
        ctx.stroke()
        if prints:
            ctx.set_source(rgrad(0, 0, r * 0.9, r * 1.8, [(0, "#0b1015", 0.75), (1, "#0b1015", 0)]))
            ctx.arc(0, 0, r * 1.8, 0, TAU)
            ctx.fill()
        ctx.set_source(rgrad(-r * 0.2, -r * 0.25, 0, r * 1.05, [(0, "#0d141b", 1), (0.7, "#04070a", 1), (1, "#010203", 1)]))
        poly(ctx, pts)
        ctx.close_path()
        ctx.fill()
        ctx.restore()
        if prints:
            # splashed water and wet boot prints from the hole to the boots
            for _ in range(26):
                a = rng.uniform(0, TAU)
                d = r * rng.uniform(1.05, 1.6)
                setc(ctx, "#0a0f14", rng.uniform(0.3, 0.6))
                ctx.save()
                ctx.translate(hx + math.cos(a) * d, hy + math.sin(a) * d)
                ctx.scale(rng.uniform(8, 26), rng.uniform(5, 14))
                ctx.arc(0, 0, 1, 0, TAU)
                ctx.restore()
                ctx.fill()
            self.prints = []
            y = hy + r + 90
            side = -1
            while y < 1300:
                self.prints.append((540 + side * 58 + rng.uniform(-6, 6), y, side))
                y += 150
                side = -side
            for px, py, s in self.prints:
                self._bootprint(ctx, px, py, s)
            # the narrator's boots, toes pointing away, shins running off the bottom edge
            ctx.set_source(rgrad(540, 1530, 40, 300, [(0, "#05080b", 0.9), (0.7, "#05080b", 0.6), (1, "#05080b", 0)]))
            ctx.save()
            ctx.translate(540, 1530)
            ctx.scale(1.0, 0.55)
            ctx.arc(0, 0, 300, 0, TAU)
            ctx.restore()
            ctx.fill()
            for i in range(9):
                setc(ctx, "#dfeaf3", rng.uniform(0.08, 0.2))
                ctx.save()
                ctx.translate(540 + rng.uniform(-240, 240), 1500 + rng.uniform(-60, 60))
                ctx.scale(rng.uniform(20, 60), rng.uniform(2, 4))
                ctx.arc(0, 0, 1, 0, TAU)
                ctx.restore()
                ctx.fill()
            for s in (-1, 1):
                ctx.save()
                ctx.translate(540 + s * 92, 1440)
                ctx.rotate(math.radians(s * 7))
                # trouser leg, then the boot
                setc(ctx, "#020304")
                ctx.rectangle(-62, 150, 124, 400)
                ctx.fill()
                setc(ctx, "#06080a")
                ctx.move_to(-58, 520)
                ctx.line_to(-60, 40)
                ctx.curve_to(-62, -60, -36, -92, 0, -92)
                ctx.curve_to(36, -92, 62, -60, 60, 40)
                ctx.line_to(58, 520)
                ctx.close_path()
                ctx.fill()
                # rubber toe cap and laces catching the light
                setc(ctx, "#33404d", 0.8)
                ctx.set_line_width(4)
                ctx.move_to(-50, -30)
                ctx.curve_to(-44, -82, 44, -82, 50, -30)
                ctx.stroke()
                setc(ctx, "#5d6c7a", 0.65)
                ctx.set_line_width(3)
                for j in range(4):
                    yy = 10 + j * 34
                    ctx.move_to(-22, yy)
                    ctx.line_to(22, yy + 18)
                    ctx.move_to(22, yy)
                    ctx.line_to(-22, yy + 18)
                ctx.stroke()
                setc(ctx, "#dfeaf3", 0.22)
                ctx.save()
                ctx.translate(-28, -40)
                ctx.scale(6, 22)
                ctx.arc(0, 0, 1, 0, TAU)
                ctx.restore()
                ctx.fill()
                ctx.restore()

    def _bootprint(self, ctx, x, y, s):
        ctx.save()
        ctx.translate(x, y)
        ctx.rotate(math.radians(-s * 4))
        # boot sole: wide toe, narrow waist, separate heel; toe points away (up)
        setc(ctx, "#05080b", 0.85)
        ctx.move_to(0, -66)
        ctx.curve_to(30, -66, 38, -40, 36, -14)
        ctx.curve_to(34, 8, 26, 16, 24, 26)
        ctx.line_to(-24, 26)
        ctx.curve_to(-26, 16, -34, 8, -36, -14)
        ctx.curve_to(-38, -40, -30, -66, 0, -66)
        ctx.close_path()
        ctx.fill()
        ctx.move_to(-26, 36)
        ctx.line_to(26, 36)
        ctx.curve_to(28, 60, 20, 72, 0, 72)
        ctx.curve_to(-20, 72, -28, 60, -26, 36)
        ctx.close_path()
        ctx.fill()
        setc(ctx, "#a9bfd3", 0.22)
        ctx.set_line_width(3)
        for i in range(5):
            yy = -50 + i * 14
            ctx.move_to(-24, yy)
            ctx.line_to(0, yy + 6)
            ctx.line_to(24, yy)
        ctx.stroke()
        # wet sheen
        setc(ctx, "#dfeaf3", 0.16)
        ctx.save()
        ctx.translate(-10, -40)
        ctx.scale(8, 18)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.fill()
        ctx.restore()

    def static(self, ctx):
        prints = bool(self.p.get("prints"))
        self.prints_mode = prints
        if prints:
            self._floor(ctx, False, True)
            setc(ctx, "#000000", 0.82)
            ctx.rectangle(0, 0, self.W, self.H)
            ctx.fill()
            self._lit = cairo.ImageSurface(cairo.FORMAT_ARGB32, self.W, self.H)
            c2 = cairo.Context(self._lit)
            self._floor(c2, True, True)
            self._lit.flush()
        else:
            self._floor(ctx, True, False)
            hx, hy = self.HC
            glow(ctx, 160, 420, 700, "#f0a850", 0.16)
        ml = self.p.get("my_knock_line")
        al = self.p.get("answer_line")
        self.ripples = []
        if ml is not None:
            tk = self.word_time("knock", line=ml, default=self.line_start(ml))
            self.ripples += [(tk + i * 0.5, 0.35) for i in range(3)]
        if al is not None:
            ta = self.line_start(al)
            self.ripples += [(ta + i * 0.26, 1.0) for i in range(3)]
        self.t_answer = self.line_start(al) if al is not None else None

    def _ripples(self, ctx, t):
        hx, hy = self.HC
        ctx.save()
        poly(ctx, self._hole_pts)
        ctx.close_path()
        ctx.clip()
        for t0, strength in self.ripples:
            age = t - t0
            if 0 <= age < 2.2:
                for k in range(3):
                    rr = 12 + 90 * (age - k * 0.12)
                    if rr <= 4:
                        continue
                    a = strength * 0.35 * math.exp(-age / 0.8) * (1 - k * 0.3)
                    setc(ctx, "#9fb6cc", a)
                    ctx.set_line_width(3)
                    ctx.arc(hx + 10, hy + 6, rr, 0, TAU)
                    ctx.stroke()
        ctx.restore()

    def dynamic(self, ctx, t):
        hx, hy = self.HC
        if not self.prints_mode:
            flick = 0.85 + 0.15 * math.sin(t * 11.0) * math.sin(t * 2.7)
            glow(ctx, 160, 420, 520, "#f0a850", 0.06 * flick)
            # reflection of the lantern on the water
            setc(ctx, "#f0b45a", 0.16 * flick)
            ctx.arc(hx - 50, hy - 55, 16, 0, TAU)
            ctx.fill()
            self._ripples(ctx, t)
            # fishing line: jerks when something answers
            jerk = 0.0
            if self.t_answer is not None and t >= self.t_answer:
                jerk = 18 * math.sin((t - self.t_answer) * 30) * math.exp(-(t - self.t_answer) / 0.5)
            setc(ctx, "#e8eef3", 0.55)
            ctx.set_line_width(1.6)
            ctx.move_to(hx - 40, hy - 30)
            ctx.curve_to(hx - 20 + jerk, hy - 10, hx + jerk * 0.5, hy + 10, hx + 4 + jerk, hy + 30)
            ctx.stroke()
            return
        # flashlight sweep: hole first, then down the prints to the boots
        t1 = self.line_start(1)
        t2 = self.line_start(2)
        k = ramp(t, t1 + 0.2, t2 - 0.3)
        sx = 540 + 30 * math.sin(t * 1.3)
        sy = hy + 40 + (1440 - hy - 40) * k
        on = ramp(t, 0.0, 0.5)
        rad = 430 + 60 * k
        pat = rgrad(sx, sy, 0, rad, [(0, "#ffffff", 0.95 * on), (0.55, "#ffffff", 0.55 * on), (1, "#ffffff", 0.0)])
        ctx.set_source_surface(self._lit, 0, 0)
        ctx.mask(pat)
        glow(ctx, sx, sy, rad * 0.8, "#dbe7f2", 0.07 * on)


class UnderIce(Scene):
    """(File 003) Flashlight pointed straight down through clear black lake ice. The
    light comes on at the word 'flashlight' and finds a man pressed under the ice on the
    next line: fists pounding from 'pounding', mouth shaping one word, then the bubbles
    slide off ('slide') and his orange hat shows its colour ('hat')."""
    has_dynamic = True
    fog = 0.0
    flicker = 0.0
    vignette = 0.85
    push = 0.12
    focus = (0.5, 820 / 1920)
    FC = (540, 800)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        fill_bg(ctx, W, H, "#020407")
        # the lit view of the ice, painted later through the flashlight spot
        self._lit = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        c = cairo.Context(self._lit)
        c.set_source(rgrad(540, 820, 0, 900, [(0, "#1d3044", 1), (0.5, "#0f1c2a", 1), (1, "#060b12", 1)]))
        c.rectangle(0, 0, W, H)
        c.fill()
        # deep particles in the water
        for _ in range(220):
            setc(c, "#9fb6cc", rng.uniform(0.04, 0.16))
            c.arc(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(0.8, 2.6), 0, TAU)
            c.fill()
        self._lit.flush()
        # cracks and frozen bubble columns that sit in the ice, above the man
        self._ice = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        c = cairo.Context(self._ice)
        c.set_line_cap(cairo.LINE_CAP_ROUND)
        c.set_line_join(cairo.LINE_JOIN_ROUND)
        for _ in range(9):
            pts = crack_path(rng, rng.uniform(0, W), rng.uniform(300, 1500), rng.uniform(0, TAU), rng.uniform(300, 800), 14, 0.5)
            setc(c, "#d8e6f2", 0.32)
            c.set_line_width(rng.uniform(1.4, 3.0))
            poly(c, pts)
            c.stroke()
            for j in range(2, len(pts) - 1, 4):
                bp = crack_path(rng, pts[j][0], pts[j][1], rng.uniform(0, TAU), rng.uniform(40, 140), 4, 0.6)
                c.set_line_width(1.0)
                setc(c, "#d8e6f2", 0.2)
                poly(c, bp)
                c.stroke()
        for _ in range(11):
            bx = rng.uniform(80, W - 80)
            by = rng.uniform(380, 1450)
            if abs(bx - 540) < 330 and abs(by - 800) < 300:
                bx += 360 if bx > 540 else -360
            for i in range(int(rng.integers(4, 9))):
                rx = rng.uniform(10, 34) * (1 - i * 0.07)
                setc(c, "#eef4f9", rng.uniform(0.22, 0.45))
                c.save()
                c.translate(bx + rng.uniform(-6, 6), by + i * rng.uniform(16, 26))
                c.scale(rx, rx * 0.42)
                c.arc(0, 0, 1, 0, TAU)
                c.restore()
                c.fill()
        self._ice.flush()
        self.t_light = self.word_time("flashlight", line=0, default=self.dur * 0.15)
        self.t_man = self.line_start(1)
        self.t_pound = self.word_time("pounding", line=2, default=self.line_start(2))
        self.t_out = self.line_start(3)
        self.t_slide = self.word_time("slide", line=4, default=self.line_start(4))
        self.t_hat = self.word_time("hat", line=4, default=self.line_start(4) + 1.5)
        self.t_face = self.word_time("face", line=4, default=self.dur - 1)
        brng = np.random.default_rng(21)
        self.bubbles = [(brng.uniform(-170, 170), brng.uniform(-200, 220), brng.uniform(5, 18), brng.uniform(0, TAU))
                        for _ in range(46)]

    def _light(self, t):
        if t < self.t_light:
            return 0.0
        a = ramp(t, self.t_light, self.t_light + 0.25)
        if t < self.t_light + 0.5:
            a *= 0.6 + 0.4 * (math.sin((t - self.t_light) * 70) > -0.2)
        return a

    def _fist(self, ctx, x, y, s, col, a, side):
        """Underside of a fist against the ice: a soft pale block, curled fingers as creases."""
        ctx.save()
        ctx.translate(x, y)
        ctx.rotate(math.radians(side * -12))
        ctx.scale(s, s)
        ctx.set_source(rgrad(0, 0, 10, 120, [(0, col, a), (0.6, col, a * 0.8), (1, col, 0)]))
        ctx.save()
        ctx.scale(1.0, 0.8)
        ctx.arc(0, 0, 120, 0, TAU)
        ctx.restore()
        ctx.fill()
        setc(ctx, "#0b141d", a * 0.55)
        ctx.set_line_width(5)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for i in range(3):
            xx = -38 + i * 38
            ctx.move_to(xx, -54)
            ctx.curve_to(xx + 4, -20, xx + 4, 10, xx, 30)
        ctx.stroke()
        # wrist fading into the dark water
        ctx.set_source(vgrad(ctx, 0, 40, 0, 260, [(0, col, a * 0.55), (1, col, 0)]))
        ctx.rectangle(-54, 40, 108, 220)
        ctx.fill()
        ctx.restore()

    def dynamic(self, ctx, t):
        L = self._light(t)
        if L <= 0:
            return
        k_move = ramp(t, self.t_light, self.t_man)
        sx = 360 + (540 - 360) * k_move + 14 * math.sin(t * 1.1)
        sy = 1150 + (820 - 1150) * k_move + 10 * math.sin(t * 0.9 + 1)
        spot = rgrad(sx, sy, 0, 620, [(0, "#ffffff", L), (0.5, "#ffffff", 0.75 * L), (1, "#ffffff", 0)])
        ctx.set_source_surface(self._lit, 0, 0)
        ctx.mask(spot)
        # the man under the ice
        fa = ramp(t, self.t_man - 0.6, self.t_man + 0.4) * L
        if fa > 0.01:
            fx, fy = self.FC
            fy += 4 * math.sin(t * 0.8)
            clear = ramp(t, self.t_face - 0.3, self.t_face + 0.4)
            skin = "#aebdca"
            # shoulders and coat, fading into the water
            ctx.set_source(vgrad(ctx, 0, fy + 220, 0, fy + 620, [(0, "#1a2633", 0.95 * fa), (1, "#1a2633", 0)]))
            ctx.move_to(fx - 420, fy + 640)
            ctx.curve_to(fx - 400, fy + 330, fx - 230, fy + 250, fx - 90, fy + 230)
            ctx.line_to(fx + 90, fy + 230)
            ctx.curve_to(fx + 230, fy + 250, fx + 400, fy + 330, fx + 420, fy + 640)
            ctx.close_path()
            ctx.fill()
            # head: a long oval, pressed flat and pale
            ctx.save()
            ctx.translate(fx, fy + 20)
            ctx.scale(0.74, 1.0)
            ctx.set_source(rgrad(0, -10, 20, 215, [(0, skin, 0.66 * fa), (0.7, skin, 0.5 * fa), (1, skin, 0)]))
            ctx.arc(0, 0, 215, 0, TAU)
            ctx.fill()
            ctx.restore()
            # cheek and jaw shadow, nose shadow
            for sx_ in (-1, 1):
                ctx.set_source(rgrad(fx + sx_ * 120, fy + 70, 0, 110, [(0, "#0b1621", 0.4 * fa), (1, "#0b1621", 0)]))
                ctx.arc(fx + sx_ * 120, fy + 70, 110, 0, TAU)
                ctx.fill()
            ctx.set_source(rgrad(fx + 10, fy + 62, 0, 30, [(0, "#0b1621", 0.55 * fa), (1, "#0b1621", 0)]))
            ctx.arc(fx + 10, fy + 62, 30, 0, TAU)
            ctx.fill()
            # hat: murky until 'hat'
            hk = ramp(t, self.t_hat - 0.1, self.t_hat + 0.5)
            r0, g0, b0 = 0x34 / 255, 0x3a / 255, 0x42 / 255
            r1, g1, b1 = 0xc8 / 255, 0x62 / 255, 0x1c / 255
            hc = (r0 + (r1 - r0) * hk, g0 + (g1 - g0) * hk, b0 + (b1 - b0) * hk)
            ctx.set_source_rgba(*hc, 0.9 * fa)
            ctx.move_to(fx - 166, fy - 80)
            ctx.curve_to(fx - 170, fy - 270, fx + 170, fy - 270, fx + 166, fy - 80)
            ctx.close_path()
            ctx.fill()
            ctx.set_source_rgba(hc[0] * 0.72, hc[1] * 0.72, hc[2] * 0.72, 0.95 * fa)
            ctx.move_to(fx - 172, fy - 120)
            ctx.curve_to(fx - 60, fy - 136, fx + 60, fy - 136, fx + 172, fy - 120)
            ctx.line_to(fx + 168, fy - 70)
            ctx.curve_to(fx + 60, fy - 84, fx - 60, fy - 84, fx - 168, fy - 70)
            ctx.close_path()
            ctx.fill()
            setc(ctx, "#000000", 0.12 * fa)
            ctx.set_line_width(4)
            for i in range(-5, 6):
                ctx.move_to(fx + i * 28, fy - 136)
                ctx.line_to(fx + i * 30, fy - 230 + abs(i) * 9)
            ctx.stroke()
            # eye hollows, eyes wide open
            ea = 0.8 * fa
            for ex in (-54, 54):
                ctx.set_source(rgrad(fx + ex, fy - 6, 0, 46, [(0, "#04070b", ea), (0.6, "#04070b", ea * 0.7), (1, "#04070b", 0)]))
                ctx.save()
                ctx.translate(fx + ex, fy - 6)
                ctx.scale(1.0, 0.62)
                ctx.arc(0, 0, 46, 0, TAU)
                ctx.restore()
                ctx.fill()
                setc(ctx, "#dfe8ef", 0.38 * fa)
                ctx.arc(fx + ex, fy - 6, 6, 0, TAU)
                ctx.fill()
            mouth = 0.2
            if t >= self.t_pound - 0.8:
                mouth = 0.5 + 0.5 * math.sin((t - self.t_pound) * TAU / 1.1)
            if self.t_out - 0.1 <= t < self.t_out + 0.9:
                mouth = max(mouth, 1 - ramp(t, self.t_out + 0.4, self.t_out + 0.9))
            if t >= self.t_face - 0.3:
                mouth = 0.7
            mh = 8 + 30 * mouth
            ctx.set_source(rgrad(fx, fy + 128, 0, 50, [(0, "#020305", 0.85 * fa), (1, "#020305", 0)]))
            ctx.save()
            ctx.translate(fx, fy + 128)
            ctx.scale(26 + 4 * mouth, mh)
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.restore()
            ctx.fill()
            # fists pounding, then palms flat on the ice
            if t >= self.t_pound - 0.3:
                hits = [self.t_pound, self.t_pound + 0.11]
                tt = self.t_pound + 0.9
                while tt < self.t_slide:
                    hits.append(tt)
                    tt += 0.85
                s = 0.92
                for th in hits:
                    if th - 0.18 <= t < th + 0.35:
                        s = 0.92 + 0.16 * (ramp(t, th - 0.18, th) - ramp(t, th, th + 0.35))
                if t < self.t_slide:
                    for side in (-1, 1):
                        self._fist(ctx, fx + side * 300, fy - 30, s, skin, 0.62 * fa * min(1, s + 0.1), side)
                else:
                    for side in (-1, 1):
                        hand(ctx, fx + side * 285, fy - 10, 195, side * 10, skin, 0.55 * fa, spread=1.05)
            # bubbles drifting over his face until they slide off
            off = ramp(t, self.t_slide, self.t_slide + 1.4)
            if off < 1:
                for bx, by, br, ph in self.bubbles:
                    xx = fx + bx + off * (520 if bx > 0 else -520) + 6 * math.sin(t * 1.3 + ph)
                    yy = fy + by - off * 60
                    setc(ctx, "#e6eef5", 0.3 * fa * (1 - off))
                    ctx.arc(xx, yy, br, 0, TAU)
                    ctx.fill()
                ctx.set_source(rgrad(fx, fy, 0, 420, [(0, "#081018", 0.38 * (1 - off) * fa), (0.7, "#081018", 0.2 * (1 - off) * fa), (1, "#081018", 0)]))
                ctx.arc(fx, fy, 420, 0, TAU)
                ctx.fill()
            if clear < 1:
                ctx.set_source(rgrad(fx, fy, 0, 420, [(0, "#0a1520", 0.2 * (1 - clear) * fa), (1, "#0a1520", 0)]))
                ctx.arc(fx, fy, 420, 0, TAU)
                ctx.fill()
        ctx.set_source_surface(self._ice, 0, 0)
        ctx.mask(spot)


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
    "frozen_lake": FrozenLake,
    "ice_hole": IceHole,
    "under_ice": UnderIce,
    "end_card": EndCard,
}
