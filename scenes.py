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


# ----------------------------------------------------------------- laundromat (file 002)
def label_text(ctx, x, y, txt, size, col, a=1.0, font="Anonymous Pro", bold=True, center=True):
    ctx.select_font_face(font, cairo.FONT_SLANT_NORMAL,
                         cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)
    ext = extents(ctx, txt)
    setc(ctx, col, a)
    ctx.move_to(x - ext.width / 2 - ext.x_bearing if center else x, y)
    ctx.show_text(txt)


def blob(ctx, x, y, r, rot, rng_vals, col, a=1.0):
    """Soft irregular lump (a wet bundle of cloth, or something like it)."""
    setc(ctx, col, a)
    p = [float(v) * 7.0 for v in rng_vals[:3]]
    k = float(rng_vals[3]) if len(rng_vals) > 3 else 1.0
    n = 40
    for i in range(n + 1):
        ang = TAU * (i % n) / n
        rr = r * k * (1 + 0.2 * math.sin(2 * ang + p[0]) + 0.12 * math.sin(3 * ang + p[1])
                      + 0.06 * math.sin(5 * ang + p[2]))
        aa = ang + rot
        px, py = x + math.cos(aa) * rr, y + math.sin(aa) * rr * 0.78
        if i == 0:
            ctx.move_to(px, py)
        else:
            ctx.line_to(px, py)
    ctx.close_path()
    ctx.fill()


def fog_surface(size, seed, strength=0.55):
    """Square RGBA cairo surface of condensation fog, used over dryer glass."""
    rng = np.random.default_rng(seed)
    n = rng.standard_normal((size // 8, size // 8)).astype(np.float32)
    n = cv2.resize(n, (size, size), interpolation=cv2.INTER_CUBIC)
    n = cv2.GaussianBlur(n, (0, 0), size / 40)
    n = (n - n.min()) / (n.max() - n.min() + 1e-6)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    d = np.hypot(xx - size / 2, yy - size / 2) / (size / 2)
    a = np.clip(strength * (0.55 + 0.45 * n) * (0.75 + 0.5 * d * d), 0, 0.92)
    drops = rng.random((size, size)) > 0.9985
    drops = cv2.dilate(drops.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    a[drops] *= 0.35
    rgb = np.array([205, 200, 190], np.float32)
    out = np.zeros((size, size, 4), np.uint8)
    for c in range(3):
        out[..., c] = (rgb[2 - c] * a).astype(np.uint8)
    out[..., 3] = (a * 255).astype(np.uint8)
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, size, size)
    buf = np.ndarray((size, size, 4), np.uint8, surf.get_data())
    buf[:] = out
    surf.mark_dirty()
    return surf


class Laundromat(Scene):
    """Wide shot of an empty 24-hour laundromat under cold fluorescent light. A wall of
    stacked dryers; only dryer nine is lit, its fogged window full of tumbling shapes.
    params.mode: "tumble" (it is running; wet-floor sign and mop bucket in the foreground)
    or "phone" (the drum has stopped; the narrator stands in the foreground on the phone,
    back to the dryer, and dryer nine flashes at the word 'buzzed').
    params.clock: [hour, minute] for the wall clock."""
    has_dynamic = True
    fog = 0.22
    grain = 1.0
    vignette = 0.8
    VP = (540, 800)
    BACK = (100, 330, 980, 1080)
    D9 = (432, 882)   # door centre of dryer nine (column 2, bottom row)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.mode = self.p.get("mode", "tumble")
        if self.mode == "phone":
            self.push, self.focus = 0.07, (0.56, 0.5)
        else:
            self.push, self.focus = 0.2, (self.D9[0] / W, (self.D9[1] + 20) / H)
        self.blobs = [(self.rng.uniform(0.75, 1.2, 9), self.rng.uniform(0, TAU), r)
                      for r in (17, 14, 12, 15)]
        self.t_buzz = self.word_time("buzzed", default=-1.0) if self.mode == "phone" else -1.0

    # -- static layers
    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        bx0, by0, bx1, by1 = self.BACK
        fill_bg(ctx, W, H, "#06080a")
        # ceiling
        setc(ctx, "#0a0d11")
        ctx.move_to(0, 0); ctx.line_to(W, 0); ctx.line_to(W, 223); ctx.line_to(bx1, by0)
        ctx.line_to(bx0, by0); ctx.line_to(0, 223); ctx.close_path(); ctx.fill()
        # back wall, lit from above
        ctx.set_source(vgrad(ctx, 0, by0, 0, by1, [(0, "#2b3638", 1), (0.5, "#1c2427", 1), (1, "#121719", 1)]))
        ctx.rectangle(bx0, by0, bx1 - bx0, by1 - by0); ctx.fill()
        # side walls
        for side in (-1, 1):
            x_edge = 0 if side < 0 else W
            xb = bx0 if side < 0 else bx1
            ctx.set_source(vgrad(ctx, x_edge, 0, xb, 0, [(0, "#07090b", 1), (1, "#151b1d", 1)]))
            ctx.move_to(x_edge, 223); ctx.line_to(xb, by0); ctx.line_to(xb, by1); ctx.line_to(x_edge, 1143)
            ctx.close_path(); ctx.fill()
        # floor + tiles
        ctx.set_source(vgrad(ctx, 0, by1, 0, H, [(0, "#15191b", 1), (0.4, "#0b0e10", 1), (1, "#040506", 1)]))
        ctx.move_to(0, 1143); ctx.line_to(bx0, by1); ctx.line_to(bx1, by1); ctx.line_to(W, 1143)
        ctx.line_to(W, H); ctx.line_to(0, H); ctx.close_path(); ctx.fill()
        vx, vy = self.VP
        setc(ctx, "#252c30", 0.5)
        ctx.set_line_width(2)
        for xb in range(bx0, bx1 + 1, 88):
            ctx.move_to(xb, by1)
            ctx.line_to(vx + (xb - vx) * 4.2, vy + (by1 - vy) * 4.2)
        for i in range(8):
            y = vy + (by1 - vy) / (1 - 0.115 * i)
            if y > H:
                break
            ctx.move_to(0, y); ctx.line_to(W, y)
        ctx.stroke()
        # baseboard
        setc(ctx, "#0b0e10")
        ctx.rectangle(bx0, by1 - 26, bx1 - bx0, 26); ctx.fill()
        # fluorescent tube (the near one; the far one flickers in dynamic)
        self._tube(ctx, 230, 850, 34, 18, 1.0)
        glow(ctx, 540, 300, 520, "#bfe0d8", 0.08)
        # wall clock
        cx, cy, r = 800, 440, 46
        setc(ctx, "#05070a"); ctx.arc(cx, cy, r + 7, 0, TAU); ctx.fill()
        setc(ctx, "#a9b1ae"); ctx.arc(cx, cy, r, 0, TAU); ctx.fill()
        setc(ctx, "#1a1f22")
        for k in range(12):
            a = TAU * k / 12
            ctx.rectangle(cx + math.sin(a) * r * 0.82 - 2, cy - math.cos(a) * r * 0.82 - 2, 4, 4)
        ctx.fill()
        hh, mm = self.p.get("clock", [3, 12])
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for ang, ln, lw in ((TAU * ((hh % 12) + mm / 60) / 12, 0.5, 6), (TAU * mm / 60, 0.78, 4)):
            ctx.set_line_width(lw)
            ctx.move_to(cx, cy)
            ctx.line_to(cx + math.sin(ang) * r * ln, cy - math.cos(ang) * r * ln)
            ctx.stroke()
        # price sign
        setc(ctx, "#c9c3ae", 0.8)
        ctx.rectangle(190, 400, 250, 84); ctx.fill()
        label_text(ctx, 315, 436, "WASH  3.50", 28, "#1c1b18")
        label_text(ctx, 315, 470, "DRY   .25", 28, "#1c1b18")
        # stacked dryers: 4 columns x 2 rows, numbered 4-7 over 8-11
        num = 4
        for row in range(2):
            for col in range(4):
                ux, uy = 120 + col * 210, 520 + row * 230
                self._dryer(ctx, ux, uy, 204, 224, num, lit=(num == 9))
                num += 1
        # warm spill from dryer nine onto the floor
        dx, dy = self.D9
        ctx.save(); ctx.translate(dx, 1150); ctx.scale(0.7, 1.6)
        glow(ctx, 0, 0, 170, "#e0954a", 0.16)
        ctx.restore()
        glow(ctx, dx, dy, 190, "#f0a457", 0.12)
        if self.mode == "phone":
            self._bucket(ctx, 150, 1410)
            self._narrator(ctx)
        else:
            self._sign(ctx, 240, 1330)
            self._bucket(ctx, 780, 1420)

    def _tube(self, ctx, x0, x1, y, h, k):
        glow(ctx, (x0 + x1) / 2, y + h / 2, (x1 - x0) * 0.55, "#c9ece4", 0.16 * k)
        setc(ctx, "#0d1013")
        ctx.rectangle(x0 - 14, y - 10, x1 - x0 + 28, h + 16); ctx.fill()
        ctx.set_source(vgrad(ctx, 0, y, 0, y + h, [(0, "#e8fbf6", k), (1, "#9fc9bf", k)]))
        ctx.rectangle(x0, y, x1 - x0, h); ctx.fill()

    def _dryer(self, ctx, x, y, w, h, num, lit=False):
        ctx.set_source(vgrad(ctx, 0, y, 0, y + h, [(0, "#2a3338", 1), (1, "#161c20", 1)]))
        ctx.rectangle(x, y, w, h); ctx.fill()
        setc(ctx, "#0a0d0f")
        ctx.set_line_width(4); ctx.rectangle(x, y, w, h); ctx.stroke()
        setc(ctx, "#11161a")
        ctx.rectangle(x + 10, y + 10, w - 20, 34); ctx.fill()
        label_text(ctx, x + 34, y + 37, str(num), 26, "#b9b3a2", 0.85)
        setc(ctx, "#050607")
        ctx.rectangle(x + w - 66, y + 18, 44, 18); ctx.fill()
        cx, cy = x + w / 2, y + h / 2 + 20
        ctx.set_source(rgrad(cx - 20, cy - 20, 10, 80, [(0, "#5a656e", 1), (1, "#20272d", 1)]))
        ctx.arc(cx, cy, 72, 0, TAU); ctx.fill()
        if not lit:
            ctx.set_source(rgrad(cx, cy, 5, 58, [(0, "#0f1418", 1), (1, "#06080a", 1)]))
            ctx.arc(cx, cy, 57, 0, TAU); ctx.fill()
            setc(ctx, "#8fa1ab", 0.08)
            ctx.arc(cx, cy, 46, math.radians(200), math.radians(250)); ctx.set_line_width(6); ctx.stroke()
        else:
            # a taped note on the panel
            ctx.save(); ctx.translate(x + w - 46, y + 74); ctx.rotate(math.radians(8))
            setc(ctx, "#d8d2bf", 0.9); ctx.rectangle(-24, -18, 48, 36); ctx.fill()
            setc(ctx, "#3a352c", 0.8)
            for k in range(3):
                ctx.rectangle(-16, -9 + k * 8, 30 - k * 6, 2.5)
            ctx.fill()
            ctx.restore()

    def _bucket(self, ctx, x, y):
        setc(ctx, "#2f2a12")
        ctx.move_to(x, y); ctx.line_to(x + 170, y); ctx.line_to(x + 150, y + 150); ctx.line_to(x + 20, y + 150)
        ctx.close_path(); ctx.fill()
        setc(ctx, "#4a421b", 0.8); ctx.rectangle(x - 4, y - 6, 178, 14); ctx.fill()
        setc(ctx, "#060708")
        ctx.set_line_width(12); ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(x + 95, y + 40); ctx.line_to(x + 230, y - 560); ctx.stroke()
        for k in range(9):
            ctx.set_line_width(7)
            ctx.move_to(x + 95, y + 40)
            ctx.curve_to(x + 70 + k * 7, y + 10, x + 40 + k * 14, y - 4, x + 30 + k * 16, y + 4)
            ctx.stroke()

    def _sign(self, ctx, x, y):
        """Yellow wet-floor A-frame."""
        ctx.set_source(vgrad(ctx, 0, y - 190, 0, y + 150, [(0, "#b89a1c", 1), (1, "#5c4b0c", 1)]))
        ctx.move_to(x - 40, y - 190); ctx.line_to(x + 40, y - 190); ctx.line_to(x + 95, y + 150)
        ctx.line_to(x - 95, y + 150); ctx.close_path(); ctx.fill()
        setc(ctx, "#141109")
        ctx.move_to(x - 34, y - 70); ctx.line_to(x + 34, y - 70); ctx.line_to(x + 18, y - 8)
        ctx.line_to(x - 18, y - 8); ctx.close_path(); ctx.fill()
        label_text(ctx, x, y + 50, "CAUTION", 30, "#141109", font="Anton", bold=False)
        label_text(ctx, x, y + 88, "WET FLOOR", 22, "#141109")

    def _narrator(self, ctx):
        col = "#030405"
        cx, top, h = 770, 760, 560
        info = figure(ctx, cx, top, h, col, thin=1.0, shoulders=1.3)
        by = top + h * 1.4
        setc(ctx, col)
        ctx.move_to(cx - 94, by - 6); ctx.line_to(cx + 94, by - 6); ctx.line_to(cx + 104, self.H)
        ctx.line_to(cx + 8, self.H); ctx.line_to(cx, by + 70); ctx.line_to(cx - 8, self.H)
        ctx.line_to(cx - 104, self.H); ctx.close_path(); ctx.fill()
        hx, hy, hrx, hry = info["head"]
        sy = info["shoulder_y"]
        setc(ctx, col)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND); ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        ctx.set_line_width(44)
        ctx.move_to(cx - 0.21 * h, sy + 30); ctx.line_to(cx - 0.25 * h, sy + 175)
        ctx.set_line_width(38)
        ctx.line_to(hx - hrx * 0.95, hy + hry * 0.25)
        ctx.stroke()
        # phone against the ear, its screen lighting the cheek
        glow(ctx, hx - hrx * 0.95, hy + 10, 80, "#9ec3ff", 0.18)
        setc(ctx, "#0d1626")
        ctx.save(); ctx.translate(hx - hrx * 0.95, hy + 6); ctx.rotate(math.radians(-18))
        ctx.rectangle(-12, -40, 24, 80); ctx.fill()
        setc(ctx, "#7fa7e0", 0.55); ctx.rectangle(-9, -34, 4, 66); ctx.fill()
        ctx.restore()
        setc(ctx, "#5f7aa0", 0.25)
        ctx.set_line_width(3)
        ctx.arc(hx, hy, hrx * 1.0, math.radians(140), math.radians(230)); ctx.stroke()
        # rim light from the fluorescent tube
        setc(ctx, "#bfe0d8", 0.12)
        ctx.set_line_width(4)
        ctx.arc(hx, hy, hrx * 1.02, math.radians(230), math.radians(320)); ctx.stroke()

    # -- moving parts
    def drum_angle(self, t):
        return 2.4 * t if self.mode == "tumble" else 0.0

    def dynamic(self, ctx, t):
        # far tube flickers
        fl = 0.55 + 0.45 * (1 if math.sin(t * 9.1) * math.sin(t * 2.3 + 1) > -0.55 else 0.15)
        self._tube(ctx, 340, 740, 262, 10, fl)
        cx, cy = self.D9
        buzz = 0.0
        if self.t_buzz >= 0 and t >= self.t_buzz:
            buzz = 0.5 + 0.5 * math.sin((t - self.t_buzz) * TAU * 3.0)
            buzz *= 1 - ramp(t, self.t_buzz + 1.6, self.t_buzz + 2.4) * 0.6
        ctx.save()
        ctx.arc(cx, cy, 57, 0, TAU); ctx.clip()
        k = 0.85 if self.mode == "tumble" else 0.65
        ctx.set_source(rgrad(cx, cy - 10, 4, 62, [(0, "#f2b15e", k), (0.6, "#b0661f", k), (1, "#4a2509", 1)]))
        ctx.paint()
        th = self.drum_angle(t)
        for i, (vals, off, r) in enumerate(self.blobs):
            if self.mode == "tumble":
                ang = th * (0.8 + 0.1 * i) + off
                rr = 26 + 6 * math.sin(th * 1.3 + i)
                bx, by = cx + math.cos(ang) * rr, cy + math.sin(ang) * rr * 0.9
            else:
                bx, by = cx - 24 + i * 16, cy + 30 + (i % 2) * 6
            blob(ctx, bx, by, r, th * 1.5 + off, vals, "#1e1008", 0.95)
        setc(ctx, "#d8d2c4", 0.38); ctx.paint()
        if buzz > 0:
            setc(ctx, "#ffcf8a", 0.25 * buzz); ctx.paint()
        ctx.restore()
        setc(ctx, "#ffffff", 0.08)
        ctx.set_line_width(5)
        ctx.arc(cx, cy, 44, math.radians(195), math.radians(245)); ctx.stroke()
        # LCD on dryer nine
        lx, ly = 120 + 210 + 204 - 66, 750 + 18
        setc(ctx, "#050607"); ctx.rectangle(lx, ly, 44, 18); ctx.fill()
        if self.mode == "tumble":
            label_text(ctx, lx + 22, ly + 15, "RUN", 15, "#ff3a2a", 0.9)
        else:
            on = buzz > 0.3 or (self.t_buzz < 0 or t < self.t_buzz) and (int(t * 1.6) % 2 == 0)
            if on:
                label_text(ctx, lx + 22, ly + 15, "0:00" if buzz <= 0 else "DONE", 15 if buzz <= 0 else 13,
                           "#ff3a2a", 0.95)
            if buzz > 0:
                glow(ctx, lx + 22, ly + 9, 70, "#ff3a2a", 0.25 * buzz)


class DryerDoor(Scene):
    """Close-up of dryer nine's round door: fogged glass, an amber drum, dark lumps
    tumbling. params.mode "stop": the drum slows at 'slowed' and stops at 'stopped'.
    params.mode "reveal": drum still, display reads DONE; from 'clearing' a circle of fog
    is wiped away from the inside by a hand that presses flat at 'palm'; from params.eyes_line
    two pale eyes look out; at 'hungry' the light dies and the door comes ajar."""
    has_dynamic = True
    fog = 0.15
    flicker = 0.04
    vignette = 0.7
    C = (540, 840)
    R_RING, R_GLASS = 330, 250

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.mode = self.p.get("mode", "stop")
        if self.mode == "reveal":
            self.push, self.focus = 0.2, (520 / W, 820 / H)
        else:
            self.push, self.focus = 0.09, (0.5, 840 / H)
        self.fogs = fog_surface(2 * self.R_GLASS, self.p.get("seed", 9))
        self.blobs = [(self.rng.uniform(0.72, 1.22, 11), self.rng.uniform(0, TAU), r, self.rng.uniform(0, TAU))
                      for r in (78, 64, 92, 58, 70)]
        self.dots = [(self.rng.uniform(0, TAU), self.rng.uniform(120, 240)) for _ in range(140)]
        self.t_slow = self.word_time("slowed", default=self.dur * 0.4)
        self.t_stop = self.word_time("stopped", default=self.dur * 0.7) + 0.15
        self.t_clear = self.word_time("clearing", default=1.5)
        self.t_palm = self.word_time("palm", default=self.t_clear + 3)
        self.t_eyes = self.line_start(self.p.get("eyes_line", 3))
        self.t_dark = self.word_time("hungry", default=self.dur - 1.5)

    def static(self, ctx):
        W, H = self.W, self.H
        cx, cy = self.C
        ctx.set_source(vgrad(ctx, 0, 0, W, H, [(0, "#222a31", 1), (0.6, "#151b20", 1), (1, "#0b0e11", 1)]))
        ctx.rectangle(0, 0, W, H); ctx.fill()
        rng = np.random.default_rng(3)
        for _ in range(140):
            y = rng.uniform(0, H)
            setc(ctx, "#ffffff", rng.uniform(0.005, 0.02))
            ctx.rectangle(0, y, W, rng.uniform(1, 3)); ctx.fill()
        # control strip
        setc(ctx, "#0b0e11"); ctx.rectangle(0, 240, W, 210); ctx.fill()
        setc(ctx, "#2c353d"); ctx.rectangle(0, 446, W, 6); ctx.fill()
        label_text(ctx, 190, 395, "9", 150, "#cdc6b4", 0.92, font="Anton", bold=False)
        setc(ctx, "#1a2026"); ctx.rectangle(330, 300, 90, 110); ctx.fill()
        setc(ctx, "#020203"); ctx.rectangle(368, 318, 14, 60); ctx.fill()
        setc(ctx, "#6b7782", 0.5); ctx.set_line_width(2); ctx.rectangle(330, 300, 90, 110); ctx.stroke()
        label_text(ctx, 375, 402, "25¢", 20, "#8d959b", 0.8)
        setc(ctx, "#030303"); ctx.rectangle(560, 292, 380, 120); ctx.fill()
        setc(ctx, "#3a434b"); ctx.set_line_width(4); ctx.rectangle(560, 292, 380, 120); ctx.stroke()
        # taped note, top right of the door
        ctx.save(); ctx.translate(880, 560); ctx.rotate(math.radians(9))
        setc(ctx, "#000000", 0.35); ctx.rectangle(-86, -56, 180, 124); ctx.fill()
        setc(ctx, "#d9d3c0"); ctx.rectangle(-90, -62, 180, 124); ctx.fill()
        setc(ctx, "#e8e2cf", 0.7); ctx.rectangle(-30, -72, 60, 20); ctx.fill()
        ctx.select_font_face("Anonymous Pro", cairo.FONT_SLANT_ITALIC, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(30)
        setc(ctx, "#2b2620")
        for k, s in enumerate(("DO NOT", "OPEN")):
            ext = extents(ctx, s)
            ctx.move_to(-ext.width / 2 - ext.x_bearing, -8 + k * 40)
            ctx.show_text(s)
        ctx.restore()
        # door ring and handle
        R = self.R_RING
        setc(ctx, "#000000", 0.5); ctx.arc(cx + 8, cy + 14, R + 6, 0, TAU); ctx.fill()
        ctx.set_source(rgrad(cx - 90, cy - 110, 40, R * 1.1, [(0, "#6f7b86", 1), (0.6, "#39424b", 1), (1, "#161b20", 1)]))
        ctx.arc(cx, cy, R, 0, TAU); ctx.fill()
        setc(ctx, "#0a0c0e"); ctx.arc(cx, cy, self.R_GLASS + 26, 0, TAU); ctx.fill()
        ctx.set_source(rgrad(cx, cy, self.R_GLASS, self.R_GLASS + 24, [(0, "#2a3138", 1), (1, "#0c0f12", 1)]))
        ctx.arc(cx, cy, self.R_GLASS + 22, 0, TAU); ctx.fill()
        setc(ctx, "#d6e2ea", 0.18); ctx.set_line_width(8)
        ctx.arc(cx, cy, R - 20, math.radians(195), math.radians(260)); ctx.stroke()
        setc(ctx, "#1b2127")
        ctx.rectangle(cx + R - 30, cy - 70, 54, 140); ctx.fill()
        setc(ctx, "#5c6670", 0.6); ctx.rectangle(cx + R - 22, cy - 60, 10, 120); ctx.fill()

    def drum_angle(self, t):
        w0 = 2.2
        if self.mode != "stop":
            return 0.0
        ts, te = self.t_slow, max(self.t_stop, self.t_slow + 0.3)
        if t < ts:
            return w0 * t
        if t < te:
            u = t - ts
            return w0 * ts + w0 * u - 0.5 * w0 / (te - ts) * u * u
        return w0 * ts + 0.5 * w0 * (te - ts)

    def dynamic(self, ctx, t):
        cx, cy = self.C
        rg = self.R_GLASS
        dark = ramp(t, self.t_dark, self.t_dark + 0.08) if self.mode == "reveal" else 0.0
        stopped = 1.0 if self.mode == "reveal" else ramp(t, self.t_stop - 0.3, self.t_stop + 0.6)
        ctx.save()
        ctx.arc(cx, cy, rg, 0, TAU); ctx.clip()
        k = 1.0 - 0.25 * stopped
        ctx.set_source(rgrad(cx, cy - 30, 10, rg * 1.05,
                             [(0, "#f0ae5c", k), (0.55, "#a65f1d", k), (1, "#3a1c07", 1)]))
        ctx.paint()
        th = self.drum_angle(t)
        # perforated drum wall + baffles
        setc(ctx, "#2b1606", 0.55)
        for a0, rr in self.dots:
            a = a0 + th
            ctx.arc(cx + math.cos(a) * rr, cy + math.sin(a) * rr, 3.2, 0, TAU)
            ctx.new_sub_path()
        ctx.fill()
        setc(ctx, "#2a1405", 0.8)
        for j in range(3):
            a = th + TAU * j / 3
            ctx.save(); ctx.translate(cx + math.cos(a) * (rg - 20), cy + math.sin(a) * (rg - 20)); ctx.rotate(a)
            ctx.rectangle(-40, -22, 60, 44); ctx.fill()
            ctx.restore()
        # the load
        for i, (vals, off, r, spin) in enumerate(self.blobs):
            ang = th * (0.85 + 0.07 * i) + off
            rr = 120 + 35 * math.sin(th * 1.2 + i * 1.7)
            tx, ty = cx + math.cos(ang) * rr, cy + math.sin(ang) * rr
            # resting pile at the bottom of the drum
            px, py = cx - 140 + i * 70, cy + 150 - (i % 2) * 40
            s = stopped
            bx, by = tx + (px - tx) * s, ty + (py - ty) * s
            blob(ctx, bx, by, r, th * 1.3 + spin, vals, "#1a0c05", 0.97)
        if self.mode == "reveal":
            self._reveal_inside(ctx, t)
        if dark > 0:
            setc(ctx, "#000000", 0.93 * dark); ctx.paint()
            if t >= self.t_eyes:
                self._eyes(ctx, t, 1.0)
        # fog, with a wiped hole in reveal mode
        ctx.push_group()
        ctx.set_source_surface(self.fogs, cx - rg, cy - rg)
        ctx.paint_with_alpha(1.0 - 0.5 * dark)
        if self.mode == "reveal":
            hr = 125 * ramp(t, self.t_clear, self.t_palm)
            if hr > 1:
                hx, hy = self._hole()
                ctx.set_operator(cairo.OPERATOR_DEST_OUT)
                ctx.set_source(rgrad(hx, hy, hr * 0.7, hr, [(0, "#000000", 1), (1, "#000000", 0)]))
                ctx.arc(hx, hy, hr, 0, TAU); ctx.fill()
                ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.pop_group_to_source()
        ctx.paint()
        # glass glare
        setc(ctx, "#ffffff", 0.07)
        ctx.move_to(cx - 210, cy - 40); ctx.line_to(cx - 120, cy - 200); ctx.line_to(cx - 70, cy - 200)
        ctx.line_to(cx - 170, cy - 20); ctx.close_path(); ctx.fill()
        ctx.restore()
        # display
        self._display(ctx, t, dark)
        if dark > 0:
            # the door has come off its latch
            setc(ctx, "#000000", dark)
            ctx.set_line_width(16)
            ctx.arc(cx + 6, cy, self.R_RING + 6, math.radians(-55), math.radians(55)); ctx.stroke()

    def _hole(self):
        return self.C[0] - 20, self.C[1] - 30

    def _reveal_inside(self, ctx, t):
        hx, hy = self._hole()
        a = ramp(t, self.t_clear - 0.3, self.t_clear + 0.6)
        if a <= 0:
            return
        # behind the wiped glass it is darker: whatever is in there blocks the light
        ctx.save()
        ctx.arc(hx, hy, 150, 0, TAU); ctx.clip()
        ctx.set_source(rgrad(hx, hy, 20, 150, [(0, "#0c0503", 0.9 * a), (1, "#0c0503", 0)]))
        ctx.paint()
        ctx.restore()
        if t >= self.t_eyes:
            self._eyes(ctx, t, ramp(t, self.t_eyes, self.t_eyes + 1.2))
        # the hand: wiping in circles, then pressed flat
        press = ramp(t, self.t_palm - 0.1, self.t_palm + 0.15)
        wipe = (t - self.t_clear) * TAU * 0.55
        ox, oy = math.cos(wipe) * 38 * (1 - press), math.sin(wipe) * 30 * (1 - press)
        px, py = hx + 45 + ox, hy + 40 + oy
        size = 120 + 22 * press
        glow(ctx, px, py, 150, "#f4c48a", 0.10 * press)
        hand(ctx, px, py, size, -8 + 10 * math.sin(wipe) * (1 - press), "#080302", a, spread=0.9 + 0.25 * press)

    def _eyes(self, ctx, t, a):
        hx, hy = self._hole()
        ex, ey = hx - 70, hy - 50
        blink = 0.1 if 0.0 < ((t - self.t_eyes) % 3.7) < 0.12 else 1.0
        for dx in (-22, 22):
            glow(ctx, ex + dx, ey, 26, "#e9efe6", 0.55 * a * blink)
            setc(ctx, "#f4f7f0", 0.9 * a)
            ctx.save(); ctx.translate(ex + dx, ey); ctx.scale(7, 4.5 * blink)
            ctx.arc(0, 0, 1, 0, TAU); ctx.restore(); ctx.fill()

    def _display(self, ctx, t, dark):
        x, y = 750, 383
        if self.mode == "stop":
            if t < self.t_stop:
                txt, on = "RUN", True
            else:
                txt, on = "0:00", int((t - self.t_stop) * 1.6) % 2 == 0
        else:
            txt, on = "DONE", dark < 0.5
        if on:
            glow(ctx, x, y - 34, 150, "#ff3a2a", 0.16)
            label_text(ctx, x, y, txt, 96, "#ff3a2a", 0.95)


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
    "laundromat": Laundromat,
    "dryer_door": DryerDoor,
    "end_card": EndCard,
}
