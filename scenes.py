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


# ----------------------------------------------------------------- File 004: the night nurse
def digit_hand(ctx, x, y, size, n, col="#000000", a=1.0, rot=0.0, open_k=1.0,
               grow_last=1.0, twitch=0.0, rim=None, rim_a=0.0):
    """Open hand with n digits (thumb included), palm centred at (x, y), fingers up.
    Extra digits fan out wide and thin so every one can be counted.
    open_k 0..1 curls/opens the fingers; grow_last 0..1 grows the last digit;
    twitch (radians) wiggles the fingers; rim draws a faint edge light first."""
    def draw(colr, alpha, dx, dy, widen):
        setc(ctx, colr, alpha)
        ctx.save()
        ctx.translate(x + dx, y + dy)
        ctx.rotate(math.radians(rot))
        ctx.save()
        ctx.scale(size * 0.37 + widen, size * 0.42 + widen)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.fill()
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        # thumb
        ta = math.radians(-150 + 14 * (1 - open_k))
        tx, ty = -size * 0.22, size * 0.06
        ctx.set_line_width(size * 0.15 + widen * 2)
        ctx.move_to(tx, ty)
        jx, jy = tx + math.cos(ta) * size * 0.30, ty + math.sin(ta) * size * 0.30
        ctx.line_to(jx, jy)
        ta2 = ta + 0.35
        ctx.line_to(jx + math.cos(ta2) * size * 0.26 * (0.5 + 0.5 * open_k),
                    jy + math.sin(ta2) * size * 0.26 * (0.5 + 0.5 * open_k))
        ctx.stroke()
        m = max(n - 1, 1)
        spread = 0.34 + 0.13 * (m - 4)
        for i in range(m):
            f = i / max(m - 1, 1)
            ang = -math.pi / 2 + (f - 0.40) * 2 * spread
            ang += twitch * math.sin(i * 1.7 + 0.5)
            bx = (-0.25 + 0.53 * f) * size
            by = -size * (0.28 + 0.07 * math.sin(f * math.pi))
            ln = size * (0.56 + 0.18 * math.sin(f * math.pi) + 0.07 * (m - 4)) * (0.38 + 0.62 * open_k)
            wd = size * max(0.085, 0.135 - 0.014 * (m - 4))
            if i == m - 1 and grow_last < 1.0:
                ln *= max(grow_last, 0.02)
            curl = (1 - open_k) * 0.9 * (1 if f > 0.42 else -1)
            px, py = bx, by
            for k, frac in enumerate((0.42, 0.33, 0.25)):
                aa = ang + curl * k + (0.06 * k if f > 0.5 else -0.06 * k)
                nx, ny = px + math.cos(aa) * ln * frac, py + math.sin(aa) * ln * frac
                ctx.set_line_width((wd + widen * 2) * (1.0 - 0.17 * k))
                ctx.move_to(px, py)
                ctx.line_to(nx, ny)
                ctx.stroke()
                px, py = nx, ny
        ctx.restore()
    if rim:
        draw(rim, rim_a, 3, -3, 2)
    draw(col, a, 0, 0, 0)


def nurse(ctx, cx, top, h, col, a=1.0, tilt=0.0, reach=None, clipboard=True, rim=None, rim_a=0.0):
    """Standing nurse silhouette with an old-fashioned cap. reach=(x, y) stretches her
    near arm to that point. rim draws a faint edge light behind her first."""
    if rim:
        nurse(ctx, cx + 5, top - 4, h, rim, a * rim_a, tilt, None if reach is None else
              (reach[0] + 5, reach[1] - 4), clipboard)
    arms = []
    if clipboard:
        arms.append({"side": 1, "a1": 22, "a2": 245, "l1": 0.27, "l2": 0.22, "w": 0.06, "hand": False})
    info = figure(ctx, cx, top, h, col, a, thin=0.86, neck=0.03, tilt=tilt,
                  head_dx=math.sin(math.radians(tilt)) * h * 0.1, arms=arms, shoulders=0.95)
    hx, hy, hrx, hry = info["head"]
    setc(ctx, col, a)
    ctx.save()
    ctx.translate(hx, hy)
    ctx.rotate(math.radians(tilt))
    ctx.move_to(-hrx * 1.05, -hry * 0.55)
    ctx.line_to(-hrx * 0.8, -hry * 1.45)
    ctx.line_to(hrx * 0.8, -hry * 1.45)
    ctx.line_to(hrx * 1.05, -hry * 0.55)
    ctx.close_path()
    ctx.fill()
    ctx.restore()
    if clipboard:
        sh = info["shoulder_y"]
        ctx.save()
        ctx.translate(cx + h * 0.05, sh + h * 0.2)
        ctx.rotate(math.radians(-12))
        ctx.rectangle(-h * 0.1, -h * 0.13, h * 0.2, h * 0.27)
        ctx.fill()
        ctx.restore()
    if reach is not None:
        sx, sy = cx - 0.15 * h, info["shoulder_y"] + 0.05 * h
        ex, ey = reach
        mx, my = (sx + ex) / 2 - 0.05 * h, (sy + ey) / 2 + 0.08 * h
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_width(0.06 * h)
        ctx.move_to(sx, sy)
        ctx.line_to(mx, my)
        ctx.set_line_width(0.045 * h)
        ctx.line_to(ex, ey)
        ctx.stroke()
    return info


def ecg(ph):
    """One heartbeat, ph in 0..1 -> -1..1 (P, QRS, T)."""
    v = 0.12 * math.exp(-((ph - 0.12) / 0.03) ** 2)
    v -= 0.15 * math.exp(-((ph - 0.27) / 0.008) ** 2)
    v += 1.0 * math.exp(-((ph - 0.30) / 0.011) ** 2)
    v -= 0.3 * math.exp(-((ph - 0.33) / 0.01) ** 2)
    v += 0.22 * math.exp(-((ph - 0.55) / 0.05) ** 2)
    return v


class NightWard(Scene):
    """Patient's-eye view from a hospital bed at 3 AM: privacy curtain, IV pole, a heart
    monitor, and the door with its narrow lit window.
    mode "count": the nurse stands by the bed; from line params.fingers_from_line a hand
      rises in front of the door light showing 5, 6, then 7 digits (one more per line).
    mode "lift": the door clicks open (word "click"), the nurse comes to the bed and
      leans over ("lean"), the narrator's eyes shut ("shut": red eyelid tint), she lifts the
      narrator's arm by the wrist ("lift"), the hand opens on line 3 with seven digits,
      a pulse on line 5, and the eighth digit grows on the word "eight"."""
    has_dynamic = True
    fog = 0.12
    flicker = 0.03
    push = 0.08
    focus = (0.5, 0.42)
    DOOR = (430, 430, 240, 790)
    WIN = (502, 500, 96, 330)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.mode = self.p.get("mode", "count")
        if self.mode == "lift":
            self.flicker = 0.05
            self.push = 0.14
            self.focus = (0.5, 0.40)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#05070a", 1), (0.25, "#0c1117", 1),
                                               (0.62, "#121820", 1), (1, "#06080b", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        # ceiling line and floor
        setc(ctx, "#040507")
        ctx.rectangle(0, 0, W, 300)
        ctx.fill()
        ctx.set_source(vgrad(ctx, 0, 1220, 0, 1500, [(0, "#0e1318", 1), (1, "#07090c", 1)]))
        ctx.rectangle(0, 1220, W, 300)
        ctx.fill()
        # door frame + door
        x, y, w, h = self.DOOR
        glow(ctx, x + w / 2, y + h * 0.35, 520, "#9ec3d6", 0.10)
        setc(ctx, "#030405")
        ctx.rectangle(x - 22, y - 22, w + 44, h + 22)
        ctx.fill()
        setc(ctx, "#0b0f13")
        ctx.rectangle(x, y, w, h)
        ctx.fill()
        setc(ctx, "#05070a")
        ctx.rectangle(x + w - 46, y + h * 0.52, 26, 9)
        ctx.fill()
        # privacy curtain on the left
        setc(ctx, "#020303")
        ctx.rectangle(0, 318, 260, 10)
        ctx.fill()
        for i in range(7):
            cx0 = i * 38
            ctx.set_source(vgrad(ctx, cx0, 0, cx0 + 38, 0, [(0, "#151d1c", 1), (0.5, "#1d2826", 1), (1, "#0c1111", 1)]))
            ctx.move_to(cx0, 330)
            ctx.line_to(cx0 + 38, 330)
            ctx.line_to(cx0 + 38 + 6 * math.sin(i), 1450)
            ctx.line_to(cx0 + 6 * math.sin(i + 1), 1450)
            ctx.close_path()
            ctx.fill()
        glow(ctx, 300, 720, 420, "#8fb0c0", 0.09)
        # IV pole and bag (right of the curtain)
        setc(ctx, "#030405")
        ctx.rectangle(318, 360, 9, 1100)
        ctx.fill()
        ctx.set_line_width(5)
        ctx.move_to(285, 372)
        ctx.line_to(360, 372)
        ctx.stroke()
        ctx.set_source(vgrad(ctx, 0, 385, 0, 520, [(0, "#4f5f66", 0.5), (1, "#26323a", 0.5)]))
        ctx.move_to(296, 388)
        ctx.line_to(352, 388)
        ctx.curve_to(362, 450, 356, 505, 324, 520)
        ctx.curve_to(292, 505, 286, 450, 296, 388)
        ctx.fill()
        setc(ctx, "#2b363d", 0.7)
        ctx.set_line_width(3)
        ctx.move_to(324, 520)
        ctx.curve_to(330, 760, 420, 1080, 470, 1520)
        ctx.stroke()
        # heart monitor on an arm, right wall
        setc(ctx, "#030405")
        ctx.rectangle(930, 760, 14, 120)
        ctx.rectangle(890, 860, 190, 14)
        ctx.fill()
        setc(ctx, "#080b0d")
        ctx.rectangle(745, 585, 270, 190)
        ctx.fill()
        setc(ctx, "#020604")
        ctx.rectangle(762, 600, 236, 150)
        ctx.fill()
        glow(ctx, 880, 675, 330, "#2dff8a", 0.07)
        # bed: rails and the blanket over the narrator's legs
        ctx.set_source(vgrad(ctx, 0, 1330, 0, 1920, [(0, "#2a323a", 1), (0.25, "#1b2128", 1), (1, "#0a0d10", 1)]))
        ctx.move_to(-20, 1520)
        ctx.curve_to(220, 1400, 420, 1355, 560, 1370)
        ctx.curve_to(720, 1385, 900, 1430, 1100, 1500)
        ctx.line_to(1100, 1920)
        ctx.line_to(-20, 1920)
        ctx.close_path()
        ctx.fill()
        setc(ctx, "#3b4651", 0.35)
        ctx.set_line_width(3)
        for k in range(3):
            ctx.move_to(160 + k * 220, 1560 + k * 30)
            ctx.curve_to(260 + k * 220, 1480 + k * 20, 340 + k * 220, 1500, 420 + k * 220, 1620)
            ctx.stroke()
        setc(ctx, "#050607")
        for side in (-1, 1):
            x0 = 0 if side < 0 else W
            ctx.set_line_width(22)
            ctx.move_to(x0, 1470)
            ctx.line_to(x0 - side * 300, 1395)
            ctx.stroke()
            ctx.set_line_width(14)
            for k in range(4):
                xx = x0 - side * (40 + k * 75)
                ctx.move_to(xx, 1470 - (40 + k * 75) * 0.25)
                ctx.line_to(xx, 1600)
                ctx.stroke()

    # ---- moving parts
    def _monitor(self, ctx, t, rate, hr):
        x0, y0, w, h = 762, 600, 236, 150
        ctx.save()
        ctx.rectangle(x0, y0, w, h)
        ctx.clip()
        setc(ctx, "#2dff8a", 0.9)
        ctx.set_line_width(3)
        base = y0 + 92
        period = 60.0 / rate
        for px in range(0, 148, 2):
            ph = ((t - (148 - px) / 150.0) / period) % 1.0
            yy = base - ecg(ph) * 52
            if px == 0:
                ctx.move_to(x0 + 8 + px, yy)
            else:
                ctx.line_to(x0 + 8 + px, yy)
        ctx.stroke()
        ctx.select_font_face("Anonymous Pro")
        ctx.set_font_size(30)
        setc(ctx, "#2dff8a", 0.85)
        ctx.move_to(x0 + 168, y0 + 40)
        ctx.show_text("HR")
        ctx.set_font_size(34)
        ctx.move_to(x0 + 164, y0 + 84)
        ctx.show_text(str(int(hr)))
        ctx.restore()

    def _door(self, ctx, t, open_k):
        x, y, w, h = self.DOOR
        wx, wy, ww, wh = self.WIN
        flick = 0.93 + 0.07 * math.sin(t * 19.0) * math.sin(t * 2.7)
        if open_k > 0:
            gap = 175 * open_k
            ctx.set_source(vgrad(ctx, 0, y, 0, y + h, [(0, "#e6f1f4", flick), (1, "#b9ccd4", flick)]))
            ctx.rectangle(x + w - gap, y, gap, h)
            ctx.fill()
            ctx.set_source(vgrad(ctx, 0, y + h, 0, 1500, [(0, "#a9c4cf", 0.55 * open_k), (1, "#a9c4cf", 0)]))
            ctx.move_to(x + w - gap, y + h)
            ctx.line_to(x + w, y + h)
            ctx.line_to(x + w + 260 * open_k, 1500)
            ctx.line_to(x + w - gap - 120 * open_k, 1500)
            ctx.close_path()
            ctx.fill()
            glow(ctx, x + w - gap / 2, y + h * 0.4, 600, "#cfe5ee", 0.16 * open_k)
        glow(ctx, wx + ww / 2, wy + wh / 2, 300, "#bcd8e6", 0.22 * flick)
        ctx.set_source(vgrad(ctx, 0, wy, 0, wy + wh, [(0, "#eaf3f6", flick), (1, "#a8c2ce", flick)]))
        ctx.rectangle(wx, wy, ww, wh)
        ctx.fill()
        setc(ctx, "#bcd8e6", 0.5 * flick * (1 - open_k))
        ctx.rectangle(x + 4, y + h - 5, w - 8, 5)
        ctx.fill()
        setc(ctx, "#05070a")
        ctx.set_line_width(6)
        ctx.rectangle(wx, wy, ww, wh)
        ctx.stroke()
        # wire glass grid
        setc(ctx, "#31414a", 0.35)
        ctx.set_line_width(1.5)
        for k in range(1, 8):
            ctx.move_to(wx, wy + k * wh / 8)
            ctx.line_to(wx + ww, wy + k * wh / 8)
        ctx.move_to(wx + ww / 2, wy)
        ctx.line_to(wx + ww / 2, wy + wh)
        ctx.stroke()

    def _arm(self, ctx, wrist, hand_xy, size, n, open_k, grow, twitch, grip):
        wx, wy = wrist
        hx, hy = hand_xy
        rim = "#7fe8b4"
        for colr, alpha, off, wd in ((rim, 0.28, 3, size * 0.44), ("#020203", 1.0, 0, size * 0.40)):
            setc(ctx, colr, alpha)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.set_line_width(wd)
            ctx.move_to(wx + 70 + off, 1700)
            ctx.curve_to(wx + 40 + off, 1300, wx + off, wy + 120, wx + off, wy - off)
            ctx.line_to(hx + off, hy + size * 0.2 - off)
            ctx.stroke()
        digit_hand(ctx, hx, hy, size, n, "#020203", 1.0, rot=-4, open_k=open_k,
                   grow_last=grow, twitch=twitch, rim=rim, rim_a=0.32)
        if grip > 0:
            # her hand: palm against the inside of the wrist, long fingers wrapping over it
            px, py = wx - size * 0.30, wy + 95
            for colr, alpha, off in (("#e0c2b4", 0.30 * grip, 3), ("#000000", grip, 0)):
                setc(ctx, colr, alpha)
                ctx.save()
                ctx.translate(px - off, py - off)
                ctx.rotate(math.radians(-25))
                ctx.scale(size * 0.17, size * 0.23)
                ctx.arc(0, 0, 1, 0, TAU)
                ctx.restore()
                ctx.fill()
                ctx.set_line_cap(cairo.LINE_CAP_ROUND)
                for k in range(3):
                    y0 = py - 45 + k * 46
                    ctx.set_line_width(21 - 2 * k)
                    ctx.move_to(px - off, y0 - off)
                    ctx.curve_to(wx - size * 0.05 - off, y0 - 40 - off, wx + size * 0.16 - off, y0 - 34 - off,
                                 wx + size * 0.25 - off, y0 + 6 - off)
                    ctx.stroke()
                ctx.set_line_width(22)
                ctx.move_to(px - off, py + 30 - off)
                ctx.curve_to(px + 30 - off, py + 70 - off, wx + 10 - off, py + 72 - off, wx + 40 - off, py + 58 - off)
                ctx.stroke()

    def dynamic(self, ctx, t):
        if self.mode == "lift":
            return self._dyn_lift(ctx, t)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        self._monitor(ctx, t, 70, 72)
        self._door(ctx, t, 0.0)
        sway = math.sin(t * 0.6) * 4
        first = self.p.get("fingers_from_line", 2)
        t_hand = self.line_start(first) - 0.3
        rise = ramp(t, t_hand, t_hand + 1.1)
        hand_x, hand_y = 552, 640 + 900 * (1 - rise)
        nurse(ctx, 268 + sway, 455, 520, "#030405", tilt=9 + sway * 0.4,
              reach=(hand_x - 105, 1010 + 200 * (1 - rise)), rim="#9fc3d2", rim_a=0.35)
        if rise > 0:
            n = 5
            for k in range(1, 4):
                if t >= self.line_start(first + k) - 0.2 and first + k < len(self.tm["lines"]):
                    n = 5 + k
            if t >= self.line_start(first + 1) - 0.2:
                n = max(n, 6)
            if t >= self.line_start(first + 2) - 0.2:
                n = max(n, 7)
            self._arm(ctx, (hand_x + 8, hand_y + 150), (hand_x, hand_y), 235, n,
                      open_k=1.0, grow=1.0, twitch=0.02 * math.sin(t * 2.2), grip=0.0)

    def _dyn_lift(self, ctx, t):
        L = self.line_start
        t_click = self.word_time("click", line=0, default=L(0) + 1.5)
        open_k = ramp(t, t_click, t_click + 1.4)
        rate = 74 + 70 * ramp(t, t_click, L(5))
        if t > L(5):
            rate = 150 - 40 * ramp(t, L(5), self.dur)
        self._monitor(ctx, t, rate, rate)
        self._door(ctx, t, open_k)
        # nurse: appears in the doorway, then comes to the bed and leans over the rail
        t_lean = self.word_time("lean", line=1, default=L(1) + 2.5)
        come = ramp(t, t_lean - 1.6, t_lean + 0.4)
        appear = ramp(t, t_click + 0.6, t_click + 1.6)
        if appear > 0:
            cx = 600 + (250 - 600) * come
            top = 600 + (330 - 600) * come
            hh = 330 + (700 - 330) * come
            t_lift = self.word_time("lift", line=2, default=L(2) + 1.8)
            lift = ramp(t, t_lift - 0.5, t_lift + 1.0)
            wrist = (578, 860 + 900 * (1 - lift))
            reach = (wrist[0] - 60, wrist[1] + 60) if t > L(2) - 0.3 else None
            nurse(ctx, cx, top, hh, "#020304", a=appear, tilt=14 * come,
                  reach=reach, clipboard=come < 0.5, rim="#d9b7a8", rim_a=0.30)
        if t > L(2) - 0.6:
            t_lift = self.word_time("lift", line=2, default=L(2) + 1.8)
            lift = ramp(t, t_lift - 0.5, t_lift + 1.0)
            hand_x, hand_y = 568, 640 + 900 * (1 - lift)
            t_count = L(3)
            open_k = 0.15 + 0.85 * ramp(t, t_count + 0.2, t_count + 1.5)
            t_eight = self.word_time("eight", line=7, default=L(7))
            grow = ramp(t, t_eight - 0.25, t_eight + 0.55)
            n = 8 if t >= t_eight - 0.25 else 7
            tw = 0.0
            if t > L(6):
                tw = 0.07 * math.sin(t * 7.0) * ramp(t, L(6), L(6) + 0.5)
            self._arm(ctx, (hand_x + 10, hand_y + 150), (hand_x, hand_y), 245, n,
                      open_k=open_k, grow=grow if n == 8 else 1.0, twitch=tw, grip=1.0)
        # eyes shut: a warm eyelid tint that breathes
        t_shut = self.word_time("shut", line=1, default=L(1) + 1.0)
        lid = ramp(t, t_shut - 0.2, t_shut + 0.8)
        if lid > 0:
            pulse = 0.0
            if t > L(5):
                pulse = 0.22 * math.exp(-(t - L(5)) * 1.6)
            setc(ctx, "#3a0404", lid * (0.42 + 0.05 * math.sin(t * 1.3) + pulse))
            ctx.rectangle(0, 0, self.W, self.H)
            ctx.fill()
            for y0, y1 in ((0, 520), (1920, 1380)):
                ctx.set_source(vgrad(ctx, 0, y0, 0, y1, [(0, "#000000", 0.85 * lid), (1, "#000000", 0)]))
                ctx.rectangle(0, min(y0, y1), self.W, abs(y1 - y0))
                ctx.fill()


class ShiftBoard(Scene):
    """Daylight close-up of a nurse-station whiteboard: DAY and EVE shifts filled in with
    marker scribbles, the NIGHT column empty except for half-erased ghost marks, and a
    printed sign: WARD LOCKED 12 AM - 6 AM. The camera drifts to the NIGHT column; the
    ghost marks darken for a moment on the word 'nobody'."""
    has_dynamic = True
    fog = 0.06
    flicker = 0.02
    vignette = 0.7
    BOARD = (90, 360, 900, 760)
    COLS = (260, 500, 740, 970)

    def camera(self, t):
        k = smooth(t / max(self.dur, 0.01))
        t_ck = self.word_time("checked", line=1, default=self.dur * 0.35)
        pan = ramp(t, t_ck - 0.5, t_ck + 2.6)
        z = 1.08 + 0.14 * k
        return z, 0.42 + 0.22 * pan, 0.42 + 0.03 * pan

    def _scribble(self, ctx, x, y, w, rng, col, a, lw=5):
        setc(ctx, col, a)
        ctx.set_line_width(lw)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        px = x
        ctx.move_to(px, y + rng.uniform(-6, 6))
        while px < x + w:
            px += rng.uniform(9, 17)
            ctx.line_to(px, y + rng.uniform(-14, 10))
        ctx.stroke()

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#1a2124", 1), (0.5, "#283235", 1), (1, "#12171a", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        glow(ctx, W / 2, 200, 900, "#dfeee8", 0.10)
        x, y, w, h = self.BOARD
        setc(ctx, "#000000", 0.35)
        ctx.rectangle(x + 14, y + 18, w, h)
        ctx.fill()
        setc(ctx, "#7d8588")
        ctx.rectangle(x - 16, y - 16, w + 32, h + 32)
        ctx.fill()
        ctx.set_source(vgrad(ctx, x, y, x + w, y + h, [(0, "#c9cfcb", 1), (0.6, "#b9c0bc", 1), (1, "#a4aba8", 1)]))
        ctx.rectangle(x, y, w, h)
        ctx.fill()
        for _ in range(26):
            setc(ctx, "#8e9692", rng.uniform(0.04, 0.10))
            cx0, cy0 = rng.uniform(x, x + w), rng.uniform(y, y + h)
            ctx.save()
            ctx.translate(cx0, cy0)
            ctx.scale(rng.uniform(40, 120), rng.uniform(10, 30))
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.restore()
            ctx.fill()
        ctx.select_font_face("Anton")
        ctx.set_font_size(54)
        setc(ctx, "#1d2a52", 0.9)
        ctx.move_to(x + 36, y + 80)
        ctx.show_text("WARD 4  ·  STAFFING")
        ctx.set_font_size(38)
        heads = [("DAY", "7A-3P"), ("EVE", "3P-11P"), ("NIGHT", "11P-7A")]
        for i, (a1, a2) in enumerate(heads):
            cx0 = self.COLS[i]
            setc(ctx, "#1d2a52", 0.9)
            ctx.set_font_size(40)
            ctx.move_to(cx0 + 20, y + 150)
            ctx.show_text(a1)
            ctx.set_font_size(24)
            setc(ctx, "#3a4560", 0.8)
            ctx.move_to(cx0 + 22, y + 182)
            ctx.show_text(a2)
        setc(ctx, "#5b6466", 0.7)
        ctx.set_line_width(2.5)
        top = y + 200
        rows = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]
        rh = (y + h - 30 - top) / len(rows)
        for i in range(len(rows) + 1):
            ctx.move_to(x + 24, top + i * rh)
            ctx.line_to(x + w - 24, top + i * rh)
        for cx0 in self.COLS:
            ctx.move_to(cx0, y + 110)
            ctx.line_to(cx0, top + len(rows) * rh)
        ctx.stroke()
        ctx.set_font_size(28)
        for i, r in enumerate(rows):
            setc(ctx, "#2b3346", 0.85)
            ctx.move_to(x + 40, top + i * rh + rh * 0.62)
            ctx.show_text(r)
            for c in range(2):
                for k in range(2 if rng.random() < 0.6 else 1):
                    col = "#1f3a8a" if (i + c + k) % 3 else "#151515"
                    self._scribble(ctx, self.COLS[c] + 22, top + i * rh + rh * (0.38 + 0.32 * k),
                                   rng.uniform(110, 190), rng, col, 0.85, 4.5)
        self.rows_top, self.rh, self.nrows = top, rh, len(rows)
        # ghost marks in the NIGHT column (half erased), kept for dynamic darkening
        self.ghost_seeds = [int(rng.integers(0, 10 ** 6)) for _ in range(len(rows))]
        for i, sd in enumerate(self.ghost_seeds):
            self._scribble(ctx, self.COLS[2] + 22, top + i * rh + rh * 0.5, 150,
                           np.random.default_rng(sd), "#5d6770", 0.16, 6)
        # marker tray
        setc(ctx, "#6d7477")
        ctx.rectangle(x - 16, y + h + 16, w + 32, 22)
        ctx.fill()
        for i, col in enumerate(("#1f3a8a", "#151515", "#b3191f")):
            setc(ctx, col)
            ctx.rectangle(x + 120 + i * 130, y + h + 4, 100, 18)
            ctx.fill()
        # the printed sign below the board
        sx, sy, sw, sh = 250, 1260, 580, 175
        setc(ctx, "#000000", 0.35)
        ctx.rectangle(sx + 10, sy + 12, sw, sh)
        ctx.fill()
        setc(ctx, "#e6e2d6")
        ctx.rectangle(sx, sy, sw, sh)
        ctx.fill()
        setc(ctx, "#b3191f")
        ctx.rectangle(sx + 14, sy + 14, sw - 28, sh - 28)
        ctx.fill()
        ctx.select_font_face("Anton")
        setc(ctx, "#f3efe4")
        for txt, size, yy in (("WARD LOCKED", 64, sy + 88), ("12 AM - 6 AM  ·  NO ENTRY", 34, sy + 140)):
            ctx.set_font_size(size)
            e = extents(ctx, txt)
            ctx.move_to(sx + sw / 2 - e.width / 2 - e.x_bearing, yy)
            ctx.show_text(txt)
        setc(ctx, "#d8d3bf", 0.75)
        for tx in (sx - 12, sx + sw - 50):
            ctx.save()
            ctx.translate(tx + 30, sy + 4)
            ctx.rotate(math.radians(-18 if tx < sx else 18))
            ctx.rectangle(-36, -12, 72, 24)
            ctx.fill()
            ctx.restore()

    def dynamic(self, ctx, t):
        t_nb = self.word_time("nobody", line=2, default=self.dur * 0.8)
        k = math.exp(-max(t - t_nb, 0) * 0.45) if t >= t_nb - 0.05 else 0.0
        if k < 0.02:
            return
        for i, sd in enumerate(self.ghost_seeds):
            self._scribble(ctx, self.COLS[2] + 22, self.rows_top + i * self.rh + self.rh * 0.5, 150,
                           np.random.default_rng(sd), "#26131a", 0.55 * k, 6)


SCENES = {
    "night_ward": NightWard,
    "shift_board": ShiftBoard,
    "window_across": WindowAcross,
    "glass_hands": GlassHands,
    "binoculars": Binoculars,
    "end_card": EndCard,
}
