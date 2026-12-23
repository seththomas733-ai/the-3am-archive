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


SCENES = {
    "window_across": WindowAcross,
    "glass_hands": GlassHands,
    "binoculars": Binoculars,
    "end_card": EndCard,
}


# ================================================================= File 005: the motel
class Rain:
    """Precomputed rain streaks; draw(ctx, t) inside any clip."""

    def __init__(self, W, y0, y1, seed, n=160, slant=0.16, speed=2100, length=(38, 95), a=0.16, col="#a9b8d0"):
        r = np.random.default_rng(seed)
        self.x = r.uniform(-200, W + 120, n)
        self.y = r.uniform(0, 1, n)
        self.l = r.uniform(*length, n)
        self.s = r.uniform(0.75, 1.25, n)
        self.y0, self.y1, self.slant, self.speed, self.a, self.col = y0, y1, slant, speed, a, col

    def draw(self, ctx, t):
        hgt = self.y1 - self.y0
        setc(ctx, self.col, self.a)
        ctx.set_line_width(2.2)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for x, y, l, s in zip(self.x, self.y, self.l, self.s):
            yy = self.y0 + ((y * hgt + t * self.speed * s) % hgt)
            xx = x + (yy - self.y0) * self.slant
            ctx.move_to(xx, yy)
            ctx.line_to(xx - l * self.slant, yy - l)
        ctx.stroke()


def neon_text(ctx, txt, cx, y, size, col, on=1.0, core="#ffe3f1", font="Anton"):
    ctx.select_font_face(font)
    ctx.set_font_size(size)
    e = extents(ctx, txt)
    x = cx - e.width / 2 - e.x_bearing
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    if on > 0.01:
        for lw, a in ((30, 0.06), (16, 0.12), (7, 0.32)):
            ctx.new_path()
            ctx.move_to(x, y)
            ctx.text_path(txt)
            setc(ctx, col, a * on)
            ctx.set_line_width(lw)
            ctx.stroke()
    ctx.new_path()
    ctx.move_to(x, y)
    ctx.text_path(txt)
    setc(ctx, "#2a1a22", 0.9)
    ctx.fill_preserve()
    setc(ctx, core, 0.95 * on)
    ctx.fill()
    return e


def neon_on(t, seed=0.0):
    """Buzzing neon: mostly on, with short irregular drop-outs."""
    k = math.sin(t * 1.7 + seed) * math.sin(t * 0.63 + 2 * seed) * math.sin(t * 5.3)
    if k > 0.62:
        return 0.25
    return 0.9 + 0.1 * math.sin(t * 61.0)


def peephole(ctx, x, y, r, lit, col="#ffb98a"):
    """Brass door viewer seen from inside the room; lit = 0..1 light through the lens."""
    setc(ctx, "#6d5631")
    ctx.arc(x, y, r, 0, TAU)
    ctx.fill()
    setc(ctx, "#b8955a", 0.9)
    ctx.set_line_width(max(1.5, r * 0.18))
    ctx.arc(x - r * 0.08, y - r * 0.08, r * 0.78, math.pi * 0.9, math.pi * 1.7)
    ctx.stroke()
    setc(ctx, "#050405")
    ctx.arc(x, y, r * 0.52, 0, TAU)
    ctx.fill()
    if lit > 0.01:
        glow(ctx, x, y, r * 4.2, col, 0.22 * lit)
        setc(ctx, "#fff0e0", 0.95 * lit)
        ctx.arc(x, y, r * 0.34, 0, TAU)
        ctx.fill()


def car(ctx, x, base, w, col):
    setc(ctx, col)
    h = w * 0.22
    ctx.move_to(x, base)
    ctx.line_to(x, base - h * 0.75)
    ctx.curve_to(x + w * 0.02, base - h, x + w * 0.2, base - h, x + w * 0.26, base - h)
    ctx.curve_to(x + w * 0.34, base - h * 1.9, x + w * 0.66, base - h * 1.9, x + w * 0.74, base - h)
    ctx.line_to(x + w * 0.97, base - h * 0.9)
    ctx.curve_to(x + w, base - h * 0.6, x + w, base - h * 0.2, x + w, base)
    ctx.close_path()
    ctx.fill()
    setc(ctx, "#000000")
    for wx in (0.2, 0.8):
        ctx.arc(x + w * wx, base, h * 0.42, 0, TAU)
        ctx.fill()


class MotelBase(Scene):
    """Push-in toward self.focus without ever showing past the frame edge
    (the engine centres the focus point, so it is clamped to what the zoom allows)."""

    def camera(self, t):
        k = smooth(t / max(self.dur, 0.01))
        z = 1.0 + self.push * k
        mx = (1 - 1 / z) / 2
        fx = 0.5 + max(-mx, min(mx, self.focus[0] - 0.5))
        fy = 0.5 + max(-mx, min(mx, self.focus[1] - 0.5))
        return z, fx, fy


class MotelWalkway(MotelBase):
    """Roadside motel at night in the rain: a row of doors under an overhang, pink
    MOTEL / VACANCY sign. The door of room 14 is taller than the others and has a
    second peephole up near its top."""
    has_dynamic = True
    fog = 0.32
    flicker = 0.03
    push = 0.10
    focus = (0.5, 0.52)
    DOORS = [(60, 900, 190, 410, "12"), (445, 760, 190, 550, "14"), (830, 900, 190, 410, "16")]

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.rain = Rain(W, 0, H, self.p.get("seed", 14), n=180)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 0, 0, 720, [(0, "#06080e", 1), (0.7, "#141426", 1), (1, "#22192c", 1)]))
        ctx.rectangle(0, 0, W, 730)
        ctx.fill()
        glow(ctx, 850, 440, 520, "#ff4fa3", 0.13)
        # sign pole and box
        setc(ctx, "#07070a")
        ctx.rectangle(845, 540, 18, 120)
        ctx.fill()
        setc(ctx, "#0d0a10")
        ctx.rectangle(690, 318, 330, 232)
        ctx.fill()
        setc(ctx, "#ff4fa3", 0.5)
        ctx.set_line_width(4)
        ctx.rectangle(704, 332, 302, 204)
        ctx.stroke()
        neon_text(ctx, "MOTEL", 855, 440, 104, "#ff7ab8", core="#ffe7f2")
        # building wall
        ctx.set_source(vgrad(ctx, 0, 700, 0, 1320, [(0, "#0c0d13", 1), (1, "#1a1c25", 1)]))
        ctx.rectangle(0, 700, W, 620)
        ctx.fill()
        # brick courses
        setc(ctx, "#000000", 0.18)
        for yy in range(720, 1310, 22):
            ctx.rectangle(0, yy, W, 2)
        ctx.fill()
        # windows between doors, curtains drawn
        for wx, lit in ((290, False), (675, True)):
            if lit:
                ctx.set_source(rgrad(wx + 65, 1000, 10, 160, [(0, "#d99a52", 1), (1, "#5a3414", 1)]))
            else:
                setc(ctx, "#0b0c11")
            ctx.rectangle(wx, 920, 130, 170)
            ctx.fill()
            setc(ctx, "#000000", 0.35)
            for k in range(6):
                ctx.rectangle(wx + 8 + k * 21, 920, 6, 170)
            ctx.fill()
            setc(ctx, "#06070a")
            ctx.set_line_width(10)
            ctx.rectangle(wx, 920, 130, 170)
            ctx.stroke()
            if lit:
                glow(ctx, wx + 65, 1005, 230, "#e0a058", 0.12)
        # lamp over room 14
        glow(ctx, 540, 735, 380, "#ffb062", 0.30)
        for x, y, w, h, num in self.DOORS:
            setc(ctx, "#07080b")
            ctx.rectangle(x - 14, y - 14, w + 28, h + 14)
            ctx.fill()
            ctx.set_source(vgrad(ctx, 0, y, 0, y + h, [(0, "#22333a", 1), (1, "#132026", 1)]))
            ctx.rectangle(x, y, w, h)
            ctx.fill()
            setc(ctx, "#000000", 0.28)
            ctx.set_line_width(4)
            ctx.rectangle(x + 24, y + 30, w - 48, h * 0.4)
            ctx.rectangle(x + 24, y + h * 0.5, w - 48, h * 0.42)
            ctx.stroke()
            setc(ctx, "#a88247")
            ctx.arc(x + w - 30, y + h - 175, 9, 0, TAU)
            ctx.fill()
            ctx.select_font_face("Anton")
            ctx.set_font_size(40)
            e = extents(ctx, num)
            setc(ctx, "#b4914f", 0.9)
            ctx.move_to(x + w / 2 - e.width / 2 - e.x_bearing, 1080)
            ctx.show_text(num)
            # normal peephole (5 ft 3)
            cx = x + w / 2
            setc(ctx, "#c49a52")
            ctx.arc(cx, 1000, 6, 0, TAU)
            ctx.fill()
            if num == "14":
                ctx.arc(cx, 820, 6, 0, TAU)
                ctx.fill()
                glow(ctx, cx, 820, 22, "#ffd08a", 0.5)
        # the lamp fixture over 14 (on the overhang)
        setc(ctx, "#2a2018")
        ctx.rectangle(520, 712, 40, 16)
        ctx.fill()
        glow(ctx, 540, 730, 60, "#ffe2b0", 0.7)
        # overhang
        setc(ctx, "#050609")
        ctx.rectangle(0, 650, W, 62)
        ctx.fill()
        setc(ctx, "#2b2433")
        ctx.rectangle(0, 706, W, 6)
        ctx.fill()
        # posts
        setc(ctx, "#08090c")
        for px in (20, 352, 738, 1058):
            ctx.rectangle(px - 9, 712, 18, 600)
        ctx.fill()
        # walkway, curb, lot
        ctx.set_source(vgrad(ctx, 0, 1310, 0, 1390, [(0, "#2b2d36", 1), (1, "#1c1e25", 1)]))
        ctx.rectangle(0, 1310, W, 80)
        ctx.fill()
        setc(ctx, "#0e0f13")
        ctx.rectangle(0, 1390, W, 16)
        ctx.fill()
        ctx.set_source(vgrad(ctx, 0, 1406, 0, H, [(0, "#0b0c10", 1), (1, "#040405", 1)]))
        ctx.rectangle(0, 1406, W, H - 1406)
        ctx.fill()
        # wet reflections
        for rx, col, a in ((540, "#ffb062", 0.22), (855, "#ff4fa3", 0.2), (740, "#e0a058", 0.08)):
            ctx.save()
            ctx.translate(rx, 1600)
            ctx.scale(0.28, 1.0)
            glow(ctx, 0, 0, 300, col, a)
            ctx.restore()
        setc(ctx, "#cfd6e0", 0.10)
        ctx.set_line_width(6)
        for k in range(-2, 6):
            x0 = 160 + k * 260
            ctx.move_to(x0, 1410)
            ctx.line_to(x0 + (x0 - 540) * 0.9, 1920)
        ctx.stroke()
        car(ctx, -40, 1640, 420, "#040406")

    def dynamic(self, ctx, t):
        on = neon_on(t, 0.4)
        ctx.save()
        neon_text(ctx, "VACANCY", 855, 515, 54, "#ff4fa3", on=on, core="#ffd0e6")
        ctx.restore()
        f = 0.94 + 0.06 * math.sin(t * 23.0) * math.sin(t * 2.3)
        setc(ctx, "#000000", (1 - f) * 0.6)
        ctx.rectangle(400, 712, 280, 600)
        ctx.fill()
        self.rain.draw(ctx, t)


class PeepholeView(MotelBase):
    """Fish-eye view through the normal peephole of room 14: the empty walkway, rain,
    the parking lot and the pink sign. Shakes on the taps; at the word 'sign'
    long fingers curl over the edge of the overhang at the top of the lens."""
    has_dynamic = True
    fog = 0.15
    vignette = 0.5
    push = 0.05
    flicker = 0.02
    CX, CY, R = 540, 900, 450

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        m = np.zeros((H, W), np.uint8)
        cv2.circle(m, (self.CX, self.CY), self.R, 255, -1, cv2.LINE_AA)
        m = cv2.GaussianBlur(m, (0, 0), 10)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.hypot(xx - self.CX, yy - self.CY) / self.R
        ring = np.clip(1.2 - d ** 4 * 0.75, 0, 1)
        self.post_mask = (m.astype(np.float32) * ring).astype(np.uint8)
        self.rain = Rain(W, self.CY - self.R, self.CY + self.R, self.p.get("seed", 5), n=120,
                         length=(20, 55), a=0.2, speed=1500)
        self.taps = [self.word_time("taps", line=0, default=1.5)]

    def camera(self, t):
        z, fx, fy = super().camera(t)
        z += 0.02
        for tt in self.taps:
            for k in range(3):
                dt = t - (tt + k * 0.32)
                if 0 <= dt < 0.25:
                    a = (1 - dt / 0.25)
                    fy += 0.004 * a * math.sin(dt * 90)
                    fx += 0.003 * a * math.sin(dt * 70)
        return z, fx, fy

    def bow(self, y0, c):
        pts = []
        for x in range(self.CX - self.R - 20, self.CX + self.R + 21, 20):
            pts.append((x, y0 + c * ((x - self.CX) / self.R) ** 2))
        return pts

    def static(self, ctx):
        W, H, CX, CY, R = self.W, self.H, self.CX, self.CY, self.R
        fill_bg(ctx, W, H, "#020203")
        ctx.save()
        ctx.arc(CX, CY, R, 0, TAU)
        ctx.clip()
        ctx.set_source(vgrad(ctx, 0, CY - R, 0, CY + 60, [(0, "#0a0b14", 1), (1, "#1c1828", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        # far road and a pole light
        glow(ctx, 330, 800, 150, "#ffb062", 0.25)
        setc(ctx, "#050507")
        ctx.rectangle(326, 800, 7, 150)
        ctx.fill()
        # lot (bowed horizon, ends drop toward the centre)
        ctx.move_to(0, H)
        for x, y in self.bow(940, -40):
            ctx.line_to(x, y)
        ctx.line_to(W, H)
        ctx.close_path()
        ctx.set_source(vgrad(ctx, 0, 900, 0, CY + R, [(0, "#0d0d12", 1), (1, "#07070a", 1)]))
        ctx.fill()
        # sign across the lot
        glow(ctx, 760, 830, 210, "#ff4fa3", 0.22)
        setc(ctx, "#08070a")
        ctx.rectangle(752, 860, 10, 80)
        ctx.fill()
        ctx.rectangle(690, 790, 140, 74)
        ctx.fill()
        # wet reflections
        for rx, col, a in ((760, "#ff4fa3", 0.18), (330, "#ffb062", 0.16)):
            ctx.save()
            ctx.translate(rx, 1040)
            ctx.scale(0.25, 1.0)
            glow(ctx, 0, 0, 140, col, a)
            ctx.restore()
        # walkway (bowed up at the ends), lit by the lamp over the door
        ctx.move_to(0, H)
        for x, y in self.bow(1150, -150):
            ctx.line_to(x, y)
        ctx.line_to(W, H)
        ctx.close_path()
        ctx.set_source(vgrad(ctx, 0, 1050, 0, CY + R, [(0, "#3a3532", 1), (1, "#1a1716", 1)]))
        ctx.fill()
        glow(ctx, CX, CY + R - 30, 380, "#ffb062", 0.18)
        # posts bowing outward
        setc(ctx, "#060608")
        for side in (-1, 1):
            ctx.move_to(CX + side * 300, CY - R)
            ctx.curve_to(CX + side * 370, CY - 100, CX + side * 370, CY + 100, CX + side * 300, CY + R)
            ctx.line_to(CX + side * 340, CY + R)
            ctx.curve_to(CX + side * 412, CY + 100, CX + side * 412, CY - 100, CX + side * 340, CY - R)
            ctx.close_path()
            ctx.fill()
        # overhang underside and its lit front edge
        ctx.move_to(0, 0)
        for x, y in self.bow(560, 150):
            ctx.line_to(x, y)
        ctx.line_to(W, 0)
        ctx.close_path()
        setc(ctx, "#060507")
        ctx.fill()
        ctx.new_path()
        for i, (x, y) in enumerate(self.bow(560, 150)):
            (ctx.move_to if i == 0 else ctx.line_to)(x, y)
        setc(ctx, "#4a3d44")
        ctx.set_line_width(16)
        ctx.stroke()
        glow(ctx, CX, 560, 200, "#ffb062", 0.14)
        ctx.restore()

    def dynamic(self, ctx, t):
        CX, CY, R = self.CX, self.CY, self.R
        ctx.save()
        ctx.arc(CX, CY, R, 0, TAU)
        ctx.clip()
        neon_text(ctx, "VACANCY", 760, 846, 30, "#ff4fa3", on=neon_on(t, 0.4), core="#ffd0e6")
        self.rain.draw(ctx, t)
        t_f = self.word_time("sign", line=1, default=self.dur - 1.8)
        k = ramp(t, t_f - 0.1, t_f + 0.9)
        if k > 0:
            setc(ctx, "#010101", min(1.0, k * 1.2))
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            for i, fx in enumerate((470, 500, 528, 556)):
                y0 = 560 + 150 * ((fx - CX) / R) ** 2
                ln = (84, 104, 98, 72)[i] * (0.4 + 0.6 * k)
                ctx.set_line_width(13 if i else 12)
                ctx.move_to(fx, y0 - 30)
                ctx.curve_to(fx + 5, y0 - 4, fx + 8, y0 + ln * 0.55, fx - 3, y0 + ln)
                ctx.stroke()
        ctx.restore()


class MotelDoor(MotelBase):
    """Inside room 14, close on the tall door: chain, deadbolt, knob, the normal
    peephole at eye level and the high one near the top. The high lens is a dot of
    light until the word 'dark' in params.dark_line; then it goes black and the
    light leaking round the top of the door is blotted out."""
    has_dynamic = True
    fog = 0.2
    flicker = 0.04
    vignette = 0.85
    push = 0.16
    focus = (540 / 1080, 620 / 1920)
    DOOR = (300, 300, 480, 1180)
    HIGH = (540, 432)
    LOW = (540, 790)

    def static(self, ctx):
        W, H = self.W, self.H
        x, y, w, h = self.DOOR
        fill_bg(ctx, W, H, "#0b090d")
        setc(ctx, "#130f15")
        for xx in range(0, W, 64):
            ctx.rectangle(xx, 0, 26, H)
        ctx.fill()
        glow(ctx, 1000, 1150, 950, "#c98a4a", 0.16)
        # carpet
        ctx.set_source(vgrad(ctx, 0, y + h, 0, H, [(0, "#17120f", 1), (1, "#060505", 1)]))
        ctx.rectangle(0, y + h, W, H - y - h)
        ctx.fill()
        setc(ctx, "#050405")
        ctx.rectangle(0, y + h - 30, W, 30)
        ctx.fill()
        # light under the door spilling onto the carpet
        ctx.save()
        ctx.translate(x + w / 2, y + h + 8)
        ctx.scale(1.0, 0.16)
        glow(ctx, 0, 0, 420, "#ffb36b", 0.5)
        ctx.restore()
        # casing
        setc(ctx, "#1d1a22")
        ctx.rectangle(x - 34, y - 34, w + 68, h + 34)
        ctx.fill()
        setc(ctx, "#000000", 0.5)
        ctx.set_line_width(3)
        ctx.rectangle(x - 12, y - 12, w + 24, h + 12)
        ctx.stroke()
        # door slab with six panels
        ctx.set_source(vgrad(ctx, x, 0, x + w, 0, [(0, "#1b1920", 1), (0.7, "#25222b", 1), (1, "#2c2832", 1)]))
        ctx.rectangle(x, y, w, h)
        ctx.fill()
        for r in range(3):
            for c in range(2):
                px, py = x + 44 + c * 212, y + 70 + r * 370
                setc(ctx, "#000000", 0.35)
                ctx.set_line_width(6)
                ctx.rectangle(px, py, 180, 320)
                ctx.stroke()
                setc(ctx, "#ffffff", 0.04)
                ctx.set_line_width(3)
                ctx.move_to(px + 186, py)
                ctx.line_to(px + 186, py + 326)
                ctx.line_to(px, py + 326)
                ctx.stroke()
        # light leaking round the right edge
        setc(ctx, "#ffb98a", 0.32)
        ctx.rectangle(x + w - 2, y + 4, 3, h - 4)
        ctx.fill()
        glow(ctx, x + w, y + h * 0.55, 160, "#ffb98a", 0.05)
        # under-door strip
        setc(ctx, "#ffc98f", 0.9)
        ctx.rectangle(x + 4, y + h - 4, w - 8, 5)
        ctx.fill()
        # hardware
        kx = x + w - 52
        setc(ctx, "#6d5631")
        ctx.arc(kx, 1010, 26, 0, TAU)
        ctx.fill()
        setc(ctx, "#b8955a", 0.8)
        ctx.arc(kx - 6, 1004, 12, 0, TAU)
        ctx.fill()
        setc(ctx, "#6d5631")
        ctx.arc(kx, 905, 20, 0, TAU)
        ctx.fill()
        setc(ctx, "#2b2214")
        ctx.rectangle(kx - 3, 893, 6, 24)
        ctx.fill()
        # chain lock
        setc(ctx, "#6d5631")
        ctx.rectangle(x + w - 120, 832, 84, 18)
        ctx.fill()
        ctx.rectangle(x + w + 6, 826, 18, 40)
        ctx.fill()
        setc(ctx, "#9c7d47")
        ctx.set_line_width(5)
        for i in range(9):
            tt = i / 8
            cx = (x + w - 100) + tt * (x + w + 15 - (x + w - 100))
            cy = 841 + 46 * math.sin(math.pi * tt)
            ctx.arc(cx, cy, 6, 0, TAU)
            ctx.stroke()
        peephole(ctx, *self.LOW, 15, 1.0)

    def dynamic(self, ctx, t):
        x, y, w, h = self.DOOR
        dl = self.p.get("dark_line", 1)
        t_dark = self.word_time("dark", line=dl, default=self.line_start(dl))
        # top-edge light leak, blotted out when something is pressed against the door
        k = 1.0 - ramp(t, t_dark - 0.15, t_dark + 0.1)
        if k > 0.01:
            setc(ctx, "#ffb98a", 0.35 * k)
            ctx.rectangle(x + 4, y - 3, w - 8, 3)
            ctx.fill()
            glow(ctx, x + w / 2, y, 200, "#ffb98a", 0.06 * k)
        lit = k
        if t_dark - 0.5 < t < t_dark - 0.15:
            lit = 0.6 + 0.4 * math.sin(t * 80)
        peephole(ctx, *self.HIGH, 15, lit)
        if k < 0.99:
            # faint breathing sheen on the black lens
            b = 0.5 + 0.5 * math.sin((t - t_dark) * 1.4)
            setc(ctx, "#3a2a2a", 0.25 * b * (1 - k))
            ctx.arc(self.HIGH[0] - 3, self.HIGH[1] - 3, 3, 0, TAU)
            ctx.fill()


class MotelRoom(MotelBase):
    """Room 14 from behind the narrator, who stands under the ceiling light facing
    the tall door. His shadow falls up the door. The door jolts on each knock
    (params.knock_line / again_line); at params.twist_line a second shadow, the same
    size as his, stands beside it on the wall."""
    has_dynamic = True
    fog = 0.22
    flicker = 0.05
    vignette = 0.8
    push = 0.07
    focus = (0.5, 0.42)
    DOOR = (400, 420, 280, 780)

    def knock_times(self):
        out = []
        for key, word in (("knock_line", "once"), ("again_line", "again")):
            li = self.p.get(key)
            if li is not None:
                out.append(self.word_time(word, line=li, default=self.line_start(li)))
        return out

    def camera(self, t):
        z, fx, fy = super().camera(t)
        for tk in self.knock_times():
            dt = t - tk
            if 0 <= dt < 0.3:
                a = 1 - dt / 0.3
                fy += 0.003 * a * math.sin(dt * 80)
        return z, fx, fy

    def static(self, ctx):
        W, H = self.W, self.H
        x, y, w, h = self.DOOR
        fill_bg(ctx, W, H, "#0c0a0d")
        setc(ctx, "#120e13")
        for xx in range(0, W, 54):
            ctx.rectangle(xx, 0, 22, y + h)
        ctx.fill()
        glow(ctx, 540, 700, 760, "#d8a066", 0.20)
        # floor
        ctx.set_source(vgrad(ctx, 0, y + h, 0, H, [(0, "#1d1712", 1), (0.5, "#120e0b", 1), (1, "#050404", 1)]))
        ctx.rectangle(0, y + h, W, H - y - h)
        ctx.fill()
        setc(ctx, "#050405")
        ctx.rectangle(0, y + h - 14, W, 14)
        ctx.fill()
        ctx.save()
        ctx.translate(560, 1500)
        ctx.scale(1.0, 0.3)
        glow(ctx, 0, 0, 460, "#e0aa70", 0.24)
        ctx.restore()
        # door
        setc(ctx, "#1c1920")
        ctx.rectangle(x - 22, y - 22, w + 44, h + 22)
        ctx.fill()
        ctx.set_source(vgrad(ctx, x, 0, x + w, 0, [(0, "#24212a", 1), (1, "#2e2a34", 1)]))
        ctx.rectangle(x, y, w, h)
        ctx.fill()
        for r in range(3):
            for c in range(2):
                setc(ctx, "#000000", 0.3)
                ctx.set_line_width(4)
                ctx.rectangle(x + 26 + c * 122, y + 44 + r * 245, 104, 210)
                ctx.stroke()
        setc(ctx, "#6d5631")
        ctx.arc(x + w - 32, y + h - 230, 15, 0, TAU)
        ctx.fill()
        peephole(ctx, x + w / 2, y + h - 460, 9, 1.0)
        peephole(ctx, x + w / 2, y + 86, 9, 0.0)
        # bed corner, lower left
        setc(ctx, "#070607")
        ctx.move_to(0, 1310)
        ctx.line_to(250, 1330)
        ctx.curve_to(300, 1340, 300, 1420, 260, 1450)
        ctx.line_to(0, 1720)
        ctx.close_path()
        ctx.fill()
        setc(ctx, "#2a2025", 0.6)
        ctx.set_line_width(4)
        ctx.move_to(0, 1310)
        ctx.line_to(250, 1330)
        ctx.stroke()
        # nightstand and dark lamp, right
        setc(ctx, "#080708")
        ctx.rectangle(860, 1140, 220, 260)
        ctx.fill()
        ctx.move_to(900, 1000)
        ctx.line_to(1010, 1000)
        ctx.line_to(1040, 1090)
        ctx.line_to(870, 1090)
        ctx.close_path()
        ctx.fill()
        ctx.rectangle(948, 1090, 14, 50)
        ctx.fill()

    def shadow(self, ctx, cx, a, tilt=0.0, thin=1.0):
        info = figure(ctx, cx, 480, 300, "#000000", a=a, thin=thin, tilt=tilt, shoulders=1.15)
        setc(ctx, "#000000", a)
        sw = 0.17 * 300 * 1.15 * thin * 0.72
        ctx.move_to(cx - sw, 480 + 420)
        ctx.line_to(cx + sw, 480 + 420)
        ctx.line_to(cx + sw * 0.8, 1200)
        ctx.line_to(cx - sw * 0.8, 1200)
        ctx.close_path()
        ctx.fill()
        return info

    def dynamic(self, ctx, t):
        x, y, w, h = self.DOOR
        jolt = 0.0
        flash = 0.0
        for tk in self.knock_times():
            dt = t - tk
            if 0 <= dt < 0.35:
                jolt += 4 * (1 - dt / 0.35) * math.sin(dt * 70)
                flash = max(flash, 1 - dt / 0.35)
        # light under the door flares as the door jolts
        setc(ctx, "#ffc98f", 0.75 + 0.25 * flash)
        ctx.rectangle(x + 3, y + h - 3 + jolt * 0.2, w - 6, 3)
        ctx.fill()
        if flash > 0:
            ctx.save()
            ctx.translate(x + w / 2, y + h)
            ctx.scale(1.0, 0.15)
            glow(ctx, 0, 0, 240, "#ffb36b", 0.25 * flash)
            ctx.restore()
        sway = math.sin(t * 0.8) * 2
        # his shadow up the door and wall
        self.shadow(ctx, 560 + sway, 0.42)
        tw = self.p.get("twist_line")
        if tw is not None:
            t_tw = self.word_time("alone", line=tw, default=self.line_start(tw))
            k = ramp(t, t_tw - 0.2, t_tw + 0.5)
            if k > 0:
                self.shadow(ctx, 392 + sway * 0.4, 0.42 * k, tilt=-9, thin=0.92)
        # the narrator, from behind
        col = "#030303"
        nx, top, nh = 560 + sway, 700, 380
        info = figure(ctx, nx, top, nh, col, shoulders=1.12)
        setc(ctx, col)
        sw = 0.17 * nh * 1.12
        ww = sw * 0.72
        sh_y = info["shoulder_y"]
        hip = top + nh * 1.4
        feet = 1600
        # legs, slightly apart
        ctx.move_to(nx - ww * 1.02, hip - 6)
        ctx.line_to(nx + ww * 1.02, hip - 6)
        ctx.line_to(nx + ww * 0.78, feet)
        ctx.line_to(nx + 10, feet)
        ctx.line_to(nx + 2, hip + 70)
        ctx.line_to(nx - 2, hip + 70)
        ctx.line_to(nx - 10, feet)
        ctx.line_to(nx - ww * 0.78, feet)
        ctx.close_path()
        ctx.fill()
        # arms hanging, a little bent, hands at the hips
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        for side in (-1, 1):
            x0, y0 = nx + side * sw * 0.9, sh_y + 0.06 * nh
            ctx.set_line_width(0.10 * nh)
            ctx.move_to(x0, y0)
            ctx.line_to(x0 + side * 0.035 * nh, y0 + 0.5 * nh)
            ctx.set_line_width(0.085 * nh)
            ctx.line_to(x0 - side * 0.005 * nh, hip + 0.06 * nh)
            ctx.stroke()

SCENES.update({
    "motel_walkway": MotelWalkway,
    "peephole_view": PeepholeView,
    "motel_door": MotelDoor,
    "motel_room": MotelRoom,
})
