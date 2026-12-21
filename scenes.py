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


# ----------------------------------------------------------------- File 003: the low siren
def ellipse(ctx, cx, cy, rx, ry):
    ctx.save()
    ctx.translate(cx, cy)
    ctx.scale(max(rx, 0.1), max(ry, 0.1))
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()


def sitter(ctx, x, base, s, col="#010102", a=1.0, head_dx=0.0):
    """Someone sitting wrapped in a blanket, seen from behind/front: a lump with a head."""
    setc(ctx, col, a)
    ctx.move_to(x - s * 0.48, base)
    ctx.curve_to(x - s * 0.5, base - s * 0.45, x - s * 0.3, base - s * 0.78, x, base - s * 0.8)
    ctx.curve_to(x + s * 0.3, base - s * 0.78, x + s * 0.5, base - s * 0.45, x + s * 0.48, base)
    ctx.close_path()
    ctx.fill()
    ellipse(ctx, x + head_dx, base - s * 0.92, s * 0.17, s * 0.2)
    ctx.fill()


def fog_band(ctx, W, top, bottom, t, col, a, ph=0.0, warm=None):
    """Rolling ground fog with a soft wavy top edge."""
    ctx.move_to(0, bottom)
    x = 0
    while x <= W + 20:
        y = top + 16 * math.sin(x * 0.009 + t * 0.45 + ph) + 9 * math.sin(x * 0.023 - t * 0.8 + ph * 2)
        ctx.line_to(x, y)
        x += 20
    ctx.line_to(W, bottom)
    ctx.close_path()
    ctx.set_source(vgrad(ctx, 0, top - 30, 0, bottom, [(0, col, 0), (0.12, col, a * 0.7), (0.4, col, a), (1, col, a)]))
    ctx.fill()


class SirenTower(Scene):
    """A civil-defence siren on a pole above a small town at night. Porch lights glow along the
    street; from params.siren_word the siren turns slowly and throws out low rings of sound,
    and one by one the porch lights go out."""
    has_dynamic = True
    fog = 0.35
    push = 0.12
    focus = (0.55, 0.47)
    PX = 650

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        rng = np.random.default_rng(self.p.get("seed", 5) + 100)
        self.houses = []
        x = -40
        while x < W + 120:
            w = rng.uniform(150, 215)
            self.houses.append((x + w / 2, w, rng.uniform(105, 150), rng.uniform(70, 100),
                                rng.random() < 0.5))
            x += w + rng.uniform(40, 80)
        self.t_siren = self.word_time(self.p.get("siren_word", "heard"), default=self.dur * 0.6)
        n = len(self.houses)
        offs = rng.permutation(n)
        span = max(self.dur - 0.8 - (self.t_siren + 1.6), 1.0)
        self.off_t = [self.t_siren + 1.6 + span * (k / max(n - 1, 1)) for k in offs]

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 0, 0, 1300, [(0, "#070b14", 1), (0.55, "#141c2b", 1), (1, "#25304a", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        ctx.save()
        ctx.translate(540, 1260)
        ctx.scale(1.0, 0.35)
        glow(ctx, 0, 0, 900, "#46587a", 0.3)
        ctx.restore()
        for i in range(6):
            y = 330 + i * 120 + rng.uniform(-30, 30)
            ctx.save()
            ctx.translate(rng.uniform(100, 980), y)
            ctx.scale(1.0, 0.09)
            glow(ctx, 0, 0, rng.uniform(380, 620), "#33405a", 0.35)
            ctx.restore()
        treeline(ctx, 1210, 100, "#0b0f17", rng, W)
        setc(ctx, "#040508")
        ctx.rectangle(0, 1495, W, 500)
        ctx.fill()
        for cx, w, h, rh, chim in self.houses:
            house(ctx, cx, 1505, w, h, rh, "#06080c", chimney=chim)
            setc(ctx, "#0e1219")
            ctx.rectangle(cx - w * 0.3, 1505 - h * 0.7, w * 0.16, h * 0.22)
            ctx.rectangle(cx + w * 0.14, 1505 - h * 0.7, w * 0.16, h * 0.22)
            ctx.fill()
        # pole, crossarm, wires
        P = self.PX
        setc(ctx, "#020305")
        ctx.move_to(P - 11, 1510)
        ctx.line_to(P - 6, 360)
        ctx.line_to(P + 6, 360)
        ctx.line_to(P + 11, 1510)
        ctx.close_path()
        ctx.fill()
        ctx.rectangle(P - 95, 560, 190, 12)
        ctx.fill()
        for dx in (-85, -35, 35, 85):
            ctx.rectangle(P + dx - 4, 540, 8, 22)
        ctx.fill()
        ctx.set_line_width(3)
        for x0, x1, y1, sag in ((P - 85, -10, 660, 70), (P - 35, -10, 720, 90),
                                (P + 35, W + 10, 640, 60), (P + 85, W + 10, 700, 80)):
            ctx.move_to(x0, 542)
            ctx.curve_to(x0 + (x1 - x0) * 0.35, 542 + sag, x0 + (x1 - x0) * 0.7, y1 + sag * 0.3, x1, y1)
            ctx.stroke()
        # control box on the pole
        ctx.rectangle(P - 30, 1180, 60, 90)
        ctx.fill()

    def horn(self, ctx, t):
        P = self.PX
        ang = 0.0 if t < self.t_siren else 0.32 * (t - self.t_siren) * ramp(t, self.t_siren, self.t_siren + 1.5)
        c, s = math.cos(ang), math.sin(ang)
        col = "#030407"
        mouth = (P - 185 * c, 440)
        mrx = max(10, 70 * abs(s))

        def draw_mouth():
            ellipse(ctx, mouth[0], mouth[1], mrx, 68)
            setc(ctx, "#0f141d")
            ctx.fill_preserve()
            setc(ctx, "#2a3448", 0.8)
            ctx.set_line_width(3)
            ctx.stroke()

        if s < 0:
            draw_mouth()
        ctx.save()
        ctx.translate(P, 0)
        ctx.scale(c if abs(c) > 0.02 else 0.02, 1)
        setc(ctx, col)
        ctx.move_to(-28, 412)
        ctx.line_to(-185, 372)
        ctx.line_to(-185, 508)
        ctx.line_to(-28, 468)
        ctx.close_path()
        ctx.fill()
        ctx.restore()
        setc(ctx, col)
        ctx.rectangle(P - 34, 396, 68, 92)
        ctx.fill()
        ellipse(ctx, P, 396, 34, 10)
        ctx.fill()
        if s >= 0:
            draw_mouth()
        # rim light on the housing
        setc(ctx, "#4a5a78", 0.5)
        ctx.set_line_width(2)
        ctx.move_to(P - 34, 400)
        ctx.line_to(P - 34, 486)
        ctx.stroke()
        return mouth

    def dynamic(self, ctx, t):
        # porch lights along the street
        for (cx, w, h, rh, chim), toff in zip(self.houses, self.off_t):
            k = 1.0 - ramp(t, toff, toff + 0.12)
            if k <= 0.01:
                setc(ctx, "#141820")
                ctx.rectangle(cx + w * 0.22, 1505 - 58, 8, 12)
                ctx.fill()
                continue
            px, py = cx + w * 0.22 + 4, 1505 - 52
            glow(ctx, px, py + 26, 95, "#f0a64a", 0.28 * k)
            glow(ctx, px, py, 22, "#ffd28a", 0.9 * k)
        mouth = self.horn(ctx, t)
        if t >= self.t_siren:
            age = t - self.t_siren
            for i in range(8):
                ta = age - i * 1.15
                if ta <= 0 or ta > 3.4:
                    continue
                r = 40 + ta * 230
                a = 0.2 * (1 - ta / 3.4) * ramp(age, 0, 1.0)
                setc(ctx, "#b9c8dc", a)
                ctx.set_line_width(7 - ta)
                ctx.arc(mouth[0], mouth[1], r, 0, TAU)
                ctx.stroke()
        blink = 0.5 + 0.5 * math.cos(TAU * 0.5 * t)
        glow(ctx, self.PX, 352, 46, "#ff3b30", 0.55 * blink ** 3)
        setc(ctx, "#c42a20", 0.9)
        ctx.arc(self.PX, 352, 6, 0, TAU)
        ctx.fill()


class RoofRow(Scene):
    """From the narrator's roof (chimney at left): the houses across the street, a neighbor
    wrapped in a blanket on every ridge. Ground fog fills the street from the word 'fog';
    from 'walking' something wide moves through it, stopping and leaning at each porch."""
    has_dynamic = True
    fog = 0.2
    push = 0.07
    focus = (0.5, 0.5)
    BASE = 1060
    HOUSES = ((175, 300, 270, 190), (545, 320, 285, 200), (915, 300, 265, 185))

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.t_fog = self.word_time("fog", default=self.dur * 0.4)
        self.t_walk = self.word_time("walking", default=self.dur * 0.55)
        n = len(timing["lines"])
        self.t_stop0 = self.line_start(4) if n > 4 else self.dur * 0.65
        self.t_dark = self.line_start(5) if n > 5 else self.dur * 0.85
        self.t_stops_end = self.t_dark + 0.55 * (self.dur - self.t_dark)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        ctx.set_source(vgrad(ctx, 0, 0, 0, 1100, [(0, "#080c16", 1), (0.6, "#172033", 1), (1, "#2a3550", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        for i in range(5):
            ctx.save()
            ctx.translate(rng.uniform(80, 1000), 380 + i * 90)
            ctx.scale(1.0, 0.08)
            glow(ctx, 0, 0, rng.uniform(400, 650), "#3a4864", 0.3)
            ctx.restore()
        treeline(ctx, 690, 150, "#0d121b", rng, W)
        setc(ctx, "#0b0f16")
        ctx.rectangle(0, self.BASE, W, 400)
        ctx.fill()
        B = self.BASE
        for i, (cx, w, h, rh) in enumerate(self.HOUSES):
            house(ctx, cx, B, w, h, rh, "#0a0d14", chimney=(i == 1))
            setc(ctx, "#36425a", 0.55)
            ctx.set_line_width(3)
            ctx.move_to(cx - w / 2 - 26, B - h + 4)
            ctx.line_to(cx, B - h - rh)
            ctx.line_to(cx + w / 2 + 26, B - h + 4)
            ctx.stroke()
            setc(ctx, "#121722")
            for wx in (cx - w * 0.36, cx + w * 0.16):
                ctx.rectangle(wx, B - h * 0.78, w * 0.2, h * 0.28)
            ctx.fill()
            setc(ctx, "#05070a")
            ctx.rectangle(cx - 26, B - 120, 52, 120)
            ctx.fill()
            setc(ctx, "#10141c")
            ctx.rectangle(cx - 70, B - 140, 140, 16)
            ctx.fill()
            setc(ctx, "#1c2029")
            ctx.rectangle(cx + 38, B - 100, 9, 14)
            ctx.fill()
            # neighbors on the ridge
            ridge = B - h - rh
            sitter(ctx, cx - 34, ridge + 34, 78, head_dx=-2)
            if i != 1:
                sitter(ctx, cx + 42, ridge + 44, 66, head_dx=2)
        setc(ctx, "#1d2430", 0.8)
        ctx.rectangle(0, B + 52, W, 5)
        ctx.fill()

    def foreground(self, ctx):
        W, H = self.W, self.H
        setc(ctx, "#07090d")
        ctx.move_to(0, 1430)
        ctx.line_to(W, 1520)
        ctx.line_to(W, H)
        ctx.line_to(0, H)
        ctx.close_path()
        ctx.fill()
        setc(ctx, "#252c3a", 0.9)
        ctx.set_line_width(5)
        ctx.move_to(0, 1430)
        ctx.line_to(W, 1520)
        ctx.stroke()
        setc(ctx, "#10131a")
        ctx.set_line_width(3)
        for k in range(1, 6):
            y0 = 1430 + k * 75
            ctx.move_to(0, y0)
            ctx.line_to(W, y0 + 90)
            ctx.stroke()
        # chimney
        setc(ctx, "#0c0a0a")
        ctx.rectangle(-10, 1000, 120, 520)
        ctx.fill()
        setc(ctx, "#171312")
        ctx.rectangle(-20, 975, 143, 34)
        ctx.fill()
        setc(ctx, "#15110f")
        ctx.set_line_width(2)
        for r, y in enumerate(range(1040, 1500, 38)):
            ctx.move_to(-10, y)
            ctx.line_to(110, y)
            ctx.stroke()
            off = 0 if r % 2 else 40
            for x in range(off, 110, 80):
                ctx.move_to(x, y)
                ctx.line_to(x, y + 38)
                ctx.stroke()
        setc(ctx, "#3a4660", 0.5)
        ctx.set_line_width(3)
        ctx.move_to(110, 1009)
        ctx.line_to(110, 1500)
        ctx.stroke()

    def creature_x(self, t):
        stops = [h[0] for h in self.HOUSES]
        if t < self.t_stop0:
            return -220 + (stops[0] + 220) * smooth((t - self.t_walk) / max(self.t_stop0 - self.t_walk, 0.1)), 0.0
        if t < self.t_stops_end:
            seg = (self.t_stops_end - self.t_stop0) / 3
            k = int((t - self.t_stop0) // seg)
            k = min(k, 2)
            u = (t - self.t_stop0 - k * seg) / seg
            lean = math.sin(math.pi * min(u / 0.6, 1.0)) if u < 0.6 else 0.0
            if u < 0.6 or k == 2:
                return stops[k], lean if u < 0.6 else 0.0
            v = smooth((u - 0.6) / 0.4)
            return stops[k] + (stops[k + 1] - stops[k]) * v, 0.0
        u = (t - self.t_stops_end) / max(self.dur - self.t_stops_end, 0.1)
        return stops[2] + (1400 - stops[2]) * smooth(u), 0.0

    def dynamic(self, ctx, t):
        W = self.W
        rise = ramp(t, self.t_fog, self.t_fog + 3.5)
        fog_top = 1440 - 470 * rise
        if t >= self.t_walk:
            x, lean = self.creature_x(t)
            a = ramp(t, self.t_walk, self.t_walk + 0.8)
            base = 1200
            w, h = 470, 400
            setc(ctx, "#020305", a)
            ellipse(ctx, x, base - h * 0.42, w / 2, h / 2)
            ctx.fill()
            ellipse(ctx, x + 30 * lean, base - h * 0.8 - 45 * lean, w * 0.2 - 10 * lean, h * 0.24 + 6 * lean)
            ctx.fill()
            setc(ctx, "#56657f", 0.3 * a)
            ctx.set_line_width(3)
            ctx.save()
            ctx.translate(x, base - h * 0.42)
            ctx.scale(w / 2, h / 2)
            ctx.arc(0, 0, 0.99, math.pi * 1.12, math.pi * 1.88)
            ctx.restore()
            ctx.stroke()
        if rise > 0:
            fog_band(ctx, W, fog_top + 40, 1530, t, "#4c576b", 0.42 * rise, ph=0.0)
            fog_band(ctx, W, fog_top + 120, 1530, t * 1.3, "#66728a", 0.3 * rise, ph=2.1)
        self.foreground(ctx)


class PorchLight(Scene):
    """Looking down over the narrator's gutter at their own porch: the only lit porch on the
    street. From line 1 something huge rises out of the fog at the foot of the steps; the
    light buzzes at 'buzzed', the thing breathes at 'breath', and the light dies at 'new'."""
    has_dynamic = True
    fog = 0.18
    push = 0.09
    focus = (0.5, 0.52)
    LX, LY = 800, 800

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.t_rise = self.line_start(1)
        self.t_buzz = self.word_time("buzzed", default=self.dur * 0.5)
        self.t_breath = self.word_time("breath", default=self.dur * 0.6)
        self.t_out = self.word_time("new", default=self.dur * 0.92)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        fill_bg(ctx, W, H, "#050607")
        # yard
        setc(ctx, "#080a0b")
        ctx.rectangle(0, 300, W, 1620)
        ctx.fill()
        # porch floor seen from above
        ctx.set_source(vgrad(ctx, 0, 430, 0, 900, [(0, "#16110c", 1), (1, "#2c2116", 1)]))
        ctx.move_to(110, 430)
        ctx.line_to(970, 430)
        ctx.line_to(930, 900)
        ctx.line_to(150, 900)
        ctx.close_path()
        ctx.fill()
        setc(ctx, "#0d0a07", 0.9)
        ctx.set_line_width(3)
        for k in range(1, 12):
            y = 430 + k * 40
            ctx.move_to(110 + k * 3.4, y)
            ctx.line_to(970 - k * 3.4, y)
            ctx.stroke()
        setc(ctx, "#130e0a")
        ctx.rectangle(380, 520, 280, 110)
        ctx.fill()
        # steps
        for i in range(3):
            y = 900 + i * 95
            x0, x1 = 300 - i * 14, 760 + i * 14
            ctx.set_source(vgrad(ctx, 0, y, 0, y + 60, [(0, "#3a2c1d", 1), (1, "#2a1f14", 1)]))
            ctx.rectangle(x0, y, x1 - x0, 60)
            ctx.fill()
            setc(ctx, "#0b0806")
            ctx.rectangle(x0, y + 60, x1 - x0, 35)
            ctx.fill()
        # walkway
        setc(ctx, "#111214")
        ctx.move_to(330, 1185)
        ctx.line_to(730, 1185)
        ctx.line_to(800, 1920)
        ctx.line_to(260, 1920)
        ctx.close_path()
        ctx.fill()
        # bushes and railing posts
        for bx, by, r in ((90, 960, 120), (1000, 1010, 130), (120, 1260, 90), (980, 1300, 100)):
            setc(ctx, "#040505")
            ctx.arc(bx, by, r, 0, TAU)
            ctx.fill()
        setc(ctx, "#0f0b08")
        for px in (150, 930):
            ctx.rectangle(px - 12, 430, 24, 480)
        ctx.fill()
        ctx.rectangle(150, 430, 780, 16)
        ctx.fill()
        # warm light pooled on the porch and steps
        ctx.save()
        ctx.translate(self.LX - 160, 1000)
        ctx.scale(1.0, 0.75)
        glow(ctx, 0, 0, 620, "#f0a64a", 0.32)
        ctx.restore()
        # our gutter, foreground
        setc(ctx, "#060709")
        ctx.rectangle(0, 0, W, 380)
        ctx.fill()
        setc(ctx, "#1d222b")
        ctx.rectangle(0, 370, W, 18)
        ctx.fill()
        setc(ctx, "#0e1015")
        ctx.set_line_width(3)
        for x in range(-40, W, 70):
            ctx.move_to(x, 300)
            ctx.line_to(x + 30, 370)
            ctx.stroke()

    def light_level(self, t):
        L = 1.0
        if self.t_buzz <= t < self.t_buzz + 1.6:
            n = math.sin(t * 91.0) * math.sin(t * 37.0 + 1.3) + 0.4 * math.sin(t * 13.0)
            L = 0.35 if n < -0.35 else 1.0
        if t >= self.t_out:
            L = 0.06 + 0.4 * (1 - ramp(t, self.t_out, self.t_out + 0.08)) * (1 if t < self.t_out + 0.05 else 0)
        return L

    def dynamic(self, ctx, t):
        W, H = self.W, self.H
        L = self.light_level(t)
        # the thing at the foot of the steps
        up = ramp(t, self.t_rise, self.t_rise + 2.6)
        if up > 0:
            br = 1.0 + 0.05 * math.sin(math.pi * min(max((t - self.t_breath) / 2.6, 0), 1))
            cx, base = 520, 1620 - 200 * up
            rx, ry = 340 * br, 250 * br
            setc(ctx, "#020202", min(1.0, up * 1.4))
            ellipse(ctx, cx, base, rx, ry)
            ctx.fill()
            ellipse(ctx, cx - 40, base - ry * 0.72, rx * 0.42, ry * 0.42)
            ctx.fill()
            setc(ctx, "#c8873c", 0.4 * up * L)
            ctx.set_line_width(4)
            ctx.save()
            ctx.translate(cx, base)
            ctx.scale(rx, ry)
            ctx.arc(0, 0, 0.99, math.pi * 1.15, math.pi * 1.7)
            ctx.restore()
            ctx.stroke()
            for k, (f, a0, a1) in enumerate(((0.8, 1.2, 1.62), (0.62, 1.25, 1.58), (0.45, 1.3, 1.55))):
                setc(ctx, "#b37733", 0.16 * up * L)
                ctx.set_line_width(3)
                ctx.save()
                ctx.translate(cx + 20, base + 10 + k * 8)
                ctx.scale(rx * f, ry * f)
                ctx.arc(0, 0, 1, math.pi * a0, math.pi * a1)
                ctx.restore()
                ctx.stroke()
            ctx.save()
            ctx.translate(cx - 40, base - ry * 0.72)
            ctx.scale(rx * 0.42, ry * 0.42)
            ctx.arc(0, 0, 0.99, math.pi * 1.1, math.pi * 1.75)
            ctx.restore()
            ctx.set_line_width(3)
            ctx.stroke()
            if t > self.t_breath:
                for i in range(4):
                    ta = t - self.t_breath - i * 0.5
                    if 0 < ta < 3.0:
                        glow(ctx, cx - 60 + i * 25, base - ry - 20 - ta * 70, 70 + ta * 40,
                             "#e8c9a0", 0.16 * (1 - ta / 3.0) * L)
        fog_band(ctx, W, 1440, H, t, "#3c404b", 0.4, ph=0.7)
        fog_band(ctx, W, 1560, H, t * 1.2, "#5e5548", 0.28, ph=2.4)
        # lantern on the post by the steps
        LX, LY = self.LX, self.LY
        setc(ctx, "#0d0a07")
        ctx.rectangle(LX - 9, LY + 40, 18, 420)
        ctx.fill()
        glow(ctx, LX, LY, 330, "#f3b55c", 0.36 * L)
        glow(ctx, LX, LY, 70, "#fff1cf", 0.85 * L)
        setc(ctx, "#0a0806")
        ctx.set_line_width(6)
        ctx.rectangle(LX - 32, LY - 46, 64, 90)
        ctx.stroke()
        ctx.move_to(LX - 40, LY - 46)
        ctx.line_to(LX, LY - 76)
        ctx.line_to(LX + 40, LY - 46)
        ctx.close_path()
        ctx.fill()
        if L < 1.0:
            setc(ctx, "#000000", (1 - L) * 0.82)
            ctx.rectangle(0, 0, W, H)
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
    "siren_tower": SirenTower,
    "roof_row": RoofRow,
    "porch_light": PorchLight,
    "end_card": EndCard,
}
