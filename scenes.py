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



# ------------------------------------------------- File 005: elevator mirror
def legs(ctx, cx, hip_y, h, col="#000000", a=1.0, stride=0.0, thin=1.0):
    """Two simple legs under a figure() torso; feet end at hip_y + 0.75 h."""
    setc(ctx, col, a)
    ww = 0.17 * h * thin * 0.72
    for sd in (-1, 1):
        st = stride * sd * h
        ctx.move_to(cx + sd * ww, hip_y - 3)
        ctx.line_to(cx + sd * 0.006 * h, hip_y - 3)
        ctx.line_to(cx + sd * 0.03 * h + st, hip_y + 0.75 * h)
        ctx.line_to(cx + sd * 0.105 * h * thin + st, hip_y + 0.75 * h)
        ctx.close_path()
        ctx.fill()


def person(ctx, cx, feet_y, h, col="#07090b", a=1.0, rim=None, stride=0.0, head_dx=0.0, tilt=0.0, breath=0.0):
    """Whole standing silhouette (torso via figure() plus legs), placed by its feet."""
    top = feet_y - 2.15 * h + breath
    if rim:
        figure(ctx, cx + 3, top - 2, h, rim, a * 0.55, head_dx=head_dx, tilt=tilt)
        legs(ctx, cx + 3, top - 2 + 1.4 * h, h, rim, a * 0.55, stride)
    info = figure(ctx, cx, top, h, col, a, head_dx=head_dx, tilt=tilt)
    legs(ctx, cx, top + 1.4 * h, h, col, a, stride)
    return info


def brushed(ctx, x0, y0, x1, y1, rng, a=0.05, step=7):
    ctx.set_line_width(1)
    x = x0
    while x < x1:
        setc(ctx, "#ffffff" if rng.random() < 0.5 else "#000000", a * rng.uniform(0.3, 1))
        ctx.move_to(x, y0)
        ctx.line_to(x, y1)
        ctx.stroke()
        x += step * rng.uniform(0.5, 1.5)


def poly(ctx, pts, col=None, a=1.0, src=None):
    ctx.move_to(*pts[0])
    for q in pts[1:]:
        ctx.line_to(*q)
    ctx.close_path()
    if src is not None:
        ctx.set_source(src)
    else:
        setc(ctx, col, a)
    ctx.fill()


def mirrored_text(ctx, txt, cx, cy, size, col, a=1.0, font="Anton", mirror=True):
    ctx.save()
    ctx.select_font_face(font)
    ctx.set_font_size(size)
    ext = extents(ctx, txt)
    ctx.translate(cx, cy)
    if mirror:
        ctx.scale(-1, 1)
    setc(ctx, col, a)
    ctx.move_to(-ext.width / 2 - ext.x_bearing, ext.height / 2)
    ctx.show_text(txt)
    ctx.new_path()
    ctx.restore()
    ctx.new_path()


def hallway(ctx, x0, y0, x1, y1, vp, rng, light=1.0):
    """One-point apartment corridor drawn into the box (x0,y0)-(x1,y1)."""
    vx, vy = vp
    fw, fh = (x1 - x0) * 0.22, (y1 - y0) * 0.17
    fx0, fx1, fy0, fy1 = vx - fw / 2, vx + fw / 2, vy - fh * 0.45, vy + fh * 0.55
    poly(ctx, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], "#1a211f")
    poly(ctx, [(x0, y0), (x1, y0), (fx1, fy0), (fx0, fy0)], "#232b28")          # ceiling
    poly(ctx, [(x0, y1), (x1, y1), (fx1, fy1), (fx0, fy1)], "#2a1416")          # carpet
    poly(ctx, [(x0, y0), (fx0, fy0), (fx0, fy1), (x0, y1)], "#2c3430")          # left wall
    poly(ctx, [(x1, y0), (fx1, fy0), (fx1, fy1), (x1, y1)], "#29312d")          # right wall
    poly(ctx, [(fx0, fy0), (fx1, fy0), (fx1, fy1), (fx0, fy1)], "#1d2422")     # end wall
    # carpet runner stripes
    for u in (0.12, 0.3, 0.5, 0.72):
        yy = y1 + (fy1 - y1) * u
        xl = x0 + (fx0 - x0) * u
        xr = x1 + (fx1 - x1) * u
        setc(ctx, "#3a1c1e", 0.6)
        ctx.set_line_width(max(1.5, 5 * (1 - u)))
        ctx.move_to(xl, yy)
        ctx.line_to(xr, yy)
        ctx.stroke()
    # doors along both walls
    for side in (-1, 1):
        for ua, ub in ((0.18, 0.3), (0.52, 0.6), (0.78, 0.83)):
            pts = []
            for u, top in ((ua, True), (ub, True), (ub, False), (ua, False)):
                xe = (x0 if side < 0 else x1) + ((fx0 if side < 0 else fx1) - (x0 if side < 0 else x1)) * u
                yt = y0 + (fy0 - y0) * u
                yb = y1 + (fy1 - y1) * u
                pts.append((xe, yb - (yb - yt) * 0.72 if top else yb))
            poly(ctx, pts, "#160e0b")
    # ceiling lights
    for u in (0.08, 0.42, 0.7):
        lx = vx
        ly = y0 + (fy0 - y0) * u
        r = (1 - u) * (x1 - x0) * 0.5 + 20
        glow(ctx, lx, ly + 8, r, "#cfe6d8", 0.22 * light)
        setc(ctx, "#e8f4ec", 0.8 * light)
        ctx.rectangle(lx - r * 0.18, ly, r * 0.36, max(2, 9 * (1 - u)))
        ctx.fill()


class ElevatorMirror(Scene):
    """Inside an elevator car, facing the mirrored back wall. The mirror shows the car's
    door wall (doors, mirrored floor digit) and the narrator's reflection; the narrator
    stands in the foreground, seen from behind. params.events drive floor, doors and the
    reflection (fig: in | out | exit | fade_in, turn, smile)."""
    has_dynamic = True
    fog = 0.12
    flicker = 0.04
    push = 0.07
    focus = (600 / 1080, 880 / 1920)
    M = (130, 300, 950, 1520)
    R = (330, 470, 750, 1330)
    DOOR = (362, 590, 718, 1330)
    STAND = (655, 1985, 590)       # reflection: cx, feet_y, h
    EXIT_A = (540, 1318, 236)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        evs = []
        for e in self.p.get("events", []):
            t0 = self.line_start(e.get("line", 0))
            if e.get("word"):
                t0 = self.word_time(e["word"], e.get("line", 0), default=t0)
            evs.append((t0, e))
        evs.sort(key=lambda x: x[0])
        self.ev = evs
        self.sheen_rng = np.random.default_rng(self.p.get("seed", 1) + 99)

    def state(self, t):
        st = {"floor": 1, "doors": 0, "door_t": -9, "fig": "in", "fig_t": -9, "turn_t": None, "smile_t": None}
        for t0, e in self.ev:
            if t0 > t + 1e-6:
                if e.get("line", 0) == 0 and not e.get("word") and t0 <= 0.5:
                    pass
                else:
                    continue
            if "floor" in e:
                st["floor"] = e["floor"]
            if "doors" in e and e["doors"] != st["doors"]:
                st["doors"], st["door_t"] = e["doors"], t0
            if "fig" in e:
                st["fig"], st["fig_t"] = e["fig"], t0
            if e.get("turn"):
                st["turn_t"] = t0
            if e.get("smile"):
                st["smile_t"] = t0
        return st

    def camera(self, t):
        k = smooth(t / max(self.dur, 0.01))
        z, fx, fy = 1.0 + self.push * k, self.focus[0], self.focus[1]
        st = self.state(t)
        if st["turn_t"] is not None:
            q = ramp(t, st["turn_t"], st["turn_t"] + 2.6)
            z += 0.16 * q
            fx += (640 / 1080 - fx) * q
            fy += (780 / 1920 - fy) * q
        return z, fx, fy

    # ---------------------------------------------------------- static
    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        mx0, my0, mx1, my1 = self.M
        rx0, ry0, rx1, ry1 = self.R
        fill_bg(ctx, W, H, "#0c0d0e")
        # real car: ceiling, walls, floor
        poly(ctx, [(0, 0), (W, 0), (W, 80), (mx1, my0), (mx0, my0), (0, 80)], "#141719")
        glow(ctx, 540, 232, 520, "#d8eef2", 0.2)
        poly(ctx, [(380, 214), (700, 214), (680, 252), (400, 252)], "#e9f6f8", 0.85)
        steel = vgrad(ctx, 0, 80, 0, 1760, [(0, "#2b3034", 1), (0.5, "#1d2124", 1), (1, "#121416", 1)])
        poly(ctx, [(0, 80), (mx0, my0), (mx0, my1), (0, 1760)], src=steel)
        steel2 = vgrad(ctx, 0, 80, 0, 1760, [(0, "#30363a", 1), (0.5, "#202427", 1), (1, "#131517", 1)])
        poly(ctx, [(W, 80), (mx1, my0), (mx1, my1), (W, 1760)], src=steel2)
        ctx.save()
        ctx.rectangle(0, 80, mx0, 1700)
        ctx.rectangle(mx1, 80, W - mx1, 1700)
        ctx.clip()
        brushed(ctx, 0, 0, W, H, rng, 0.035, 9)
        ctx.restore()
        poly(ctx, [(0, 1760), (mx0, my1), (mx1, my1), (W, 1760), (W, H), (0, H)], "#0a0b0c")
        # call-button panel on the right wall
        poly(ctx, [(984, 690), (1046, 676), (1046, 1070), (984, 1046)], "#3a4146")
        for i in range(5):
            for j in range(2):
                setc(ctx, "#ffb347", 0.55 if (i, j) == (0, 1) else 0.12)
                ctx.arc(1000 + j * 28, 730 + i * 62 - j * 4, 8, 0, TAU)
                ctx.fill()
        # ---- inside the mirror (reflected car)
        ctx.save()
        ctx.rectangle(mx0, my0, mx1 - mx0, my1 - my0)
        ctx.clip()
        fill_bg(ctx, W, H, "#0e1213")
        poly(ctx, [(mx0, my0), (mx1, my0), (rx1, ry0), (rx0, ry0)], "#171c1e")
        glow(ctx, 540, 372, 300, "#cfe6ea", 0.2)
        poly(ctx, [(400, 352), (680, 352), (662, 380), (418, 380)], "#dcecef", 0.7)
        rs = vgrad(ctx, 0, my0, 0, my1, [(0, "#232a2d", 1), (1, "#111517", 1)])
        poly(ctx, [(mx0, my0), (rx0, ry0), (rx0, ry1), (mx0, my1)], src=rs)
        poly(ctx, [(mx1, my0), (rx1, ry0), (rx1, ry1), (mx1, my1)], src=rs)
        poly(ctx, [(rx0, ry1), (rx1, ry1), (mx1, my1), (mx0, my1)], "#0a0c0d")
        poly(ctx, [(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)], "#1b2225")
        brushed(ctx, rx0, ry0, rx1, ry1, rng, 0.03, 8)
        # header + floor display (reads mirrored, as a reflection should)
        setc(ctx, "#050607")
        ctx.rectangle(500, 500, 80, 66)
        ctx.fill()
        # door frame
        d0, d1, d2, d3 = self.DOOR
        setc(ctx, "#2f373b")
        ctx.rectangle(d0 - 12, d1 - 12, d2 - d0 + 24, d3 - d1 + 12)
        ctx.fill()
        # reflected handrail on the far wall
        setc(ctx, "#384045", 0.8)
        ctx.rectangle(rx0, 1150, rx1 - rx0, 8)
        ctx.fill()
        ctx.restore()

    # ---------------------------------------------------------- dynamic
    def draw_reflection(self, ctx, t, st):
        mode, ft = st["fig"], st["fig_t"]
        cx, fy, h = self.STAND
        a = 1.0
        stride = 0.0
        breath = 2.5 * math.sin(t * TAU * 0.35)
        head_dx = tilt = 0.0
        if mode == "out":
            return None
        if mode == "fade_in":
            a = ramp(t, ft, ft + 0.7)
            pant = max(0.0, 1 - (t - ft) / 7.0)
            breath = 7.0 * pant * math.sin((t - ft) * TAU * 1.5) + 2.5 * math.sin(t * TAU * 0.35)
        if mode == "exit":
            q1 = ramp(t, ft, ft + 2.1)
            ex, ey, eh = self.EXIT_A
            cx = cx + (ex - cx) * q1
            # feet move along a curve so the size shrink reads as walking away
            fy = fy + (ey - fy) * (1 - (1 - q1) ** 1.6)
            h = h + (eh - h) * (1 - (1 - q1) ** 1.3)
            walking = 0 < t - ft < 3.2
            if walking:
                stride = 0.05 * math.sin((t - ft) * TAU * 1.6)
                breath = -abs(math.sin((t - ft) * TAU * 1.6)) * 6 * (h / 590)
            q2 = ramp(t, ft + 2.1, ft + 3.2)
            if q2 > 0:
                d0, d1, d2, d3 = self.DOOR
                ctx.save()
                ctx.rectangle(d0, d1, d2 - d0, d3 - d1)
                ctx.clip()
                person(ctx, cx - 300 * q2, fy, h, "#07090b", 1.0, "#6c7c84", stride, -0.02 * h * q2)
                ctx.restore()
                return None
        if st["turn_t"] is not None:
            q = ramp(t, st["turn_t"], st["turn_t"] + 0.9)
            head_dx = -0.035 * h * q
            tilt = -9 * q
        info = person(ctx, cx, fy, h, "#07090b", a, "#6c7c84", stride, head_dx, tilt, breath)
        return info

    def dynamic(self, ctx, t):
        st = self.state(t)
        mx0, my0, mx1, my1 = self.M
        d0, d1, d2, d3 = self.DOOR
        ctx.save()
        ctx.rectangle(mx0, my0, mx1 - mx0, my1 - my0)
        ctx.clip()
        # doors
        k = ramp(t, st["door_t"], st["door_t"] + 0.9)
        k = k if st["doors"] else 1 - k
        if k > 0.001:
            hallway(ctx, d0, d1, d2, d3, (540, 900), self.rng.__class__(np.random.PCG64(3)))
        mid = (d0 + d2) / 2
        lw = (mid - d0) * (1 - k)
        for x, w in ((d0, lw), (mid + (d2 - mid) * k, (d2 - mid) * (1 - k))):
            if w > 0.5:
                ctx.set_source(vgrad(ctx, x, 0, x + w, 0, [(0, "#283034", 1), (0.5, "#323b40", 1), (1, "#252c30", 1)]))
                ctx.rectangle(x, d1, w, d3 - d1)
                ctx.fill()
        setc(ctx, "#0b0d0e")
        ctx.rectangle(mid - (mid - d0) * k - 1.5, d1, 3, d3 - d1)
        ctx.rectangle(mid + (d2 - mid) * k - 1.5, d1, 3, d3 - d1)
        ctx.fill()
        # mirrored floor digit
        glow(ctx, 540, 533, 70, "#ff9a3c", 0.18)
        mirrored_text(ctx, str(st["floor"]), 540, 533, 44, "#ffb347", 0.95)
        info = self.draw_reflection(ctx, t, st)
        if info is not None and st["smile_t"] is not None:
            q = ramp(t, st["smile_t"], st["smile_t"] + 0.9)
            hx, hy, hrx, hry = info["head"]
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            setc(ctx, "#ece6d8", 0.9 * q)
            ctx.set_line_width(5)
            ctx.arc(hx, hy + hry * 0.02, hrx * 0.62, math.radians(25), math.radians(155))
            ctx.stroke()
            glow(ctx, hx, hy + hry * 0.45, hrx * 0.9, "#ece6d8", 0.10 * q)
        # glass sheen
        ctx.set_source(vgrad(ctx, 200, 300, 900, 1500, [(0, "#ffffff", 0), (0.42, "#ffffff", 0),
                                                        (0.47, "#ffffff", 0.045), (0.55, "#ffffff", 0),
                                                        (0.62, "#ffffff", 0.025), (0.66, "#ffffff", 0), (1, "#ffffff", 0)]))
        ctx.rectangle(mx0, my0, mx1 - mx0, my1 - my0)
        ctx.fill()
        ctx.restore()
        # mirror frame and the real handrail in front of it
        setc(ctx, "#3b4247")
        ctx.set_line_width(14)
        ctx.rectangle(mx0, my0, mx1 - mx0, my1 - my0)
        ctx.stroke()
        setc(ctx, "#5c656b", 0.6)
        ctx.set_line_width(2)
        ctx.rectangle(mx0 + 8, my0 + 8, mx1 - mx0 - 16, my1 - my0 - 16)
        ctx.stroke()
        ctx.set_source(vgrad(ctx, 0, 1326, 0, 1350, [(0, "#8a949a", 1), (0.4, "#4a5257", 1), (1, "#1c2023", 1)]))
        ctx.rectangle(mx0 - 10, 1326, mx1 - mx0 + 20, 24)
        ctx.fill()
        # the narrator, seen from behind, in the foreground
        breath = 3 * math.sin(t * TAU * 0.3)
        figure(ctx, 175, 880 + breath, 820, "#020203", 1.0, shoulders=1.05)


class MirrorHall(Scene):
    """From inside the mirror: the car's open doors on nine, the corridor beyond, and the
    double walking away to the narrator's door. Glass sheen; hand prints on the hit."""
    has_dynamic = True
    fog = 0.15
    flicker = 0.03
    push = 0.06
    focus = (560 / 1080, 980 / 1920)
    F = (230, 380, 850, 1520)
    DOOR = (300, 560, 780, 1520)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.t_step = self.word_time("stepped", 0, default=self.line_start(0) + 1.2)
        hl = self.p.get("hit_line", 1)
        self.t_hit = self.word_time(self.p.get("hit_word", "hit"), hl, default=self.line_start(hl))
        dl = self.p.get("door_line", 2)
        self.t_door = self.word_time("door", dl, default=self.line_start(dl) + 2.5)
        self.t_keys = self.word_time("keys", dl, default=self.t_door - 1.0)

    def wall_pt(self, u, side):
        """Corridor wall geometry (inside the door box): x at depth u, ceiling y, floor y."""
        x0, y0, x1, y1 = self.DOOR
        vx, vy = 540, 930
        fw, fh = (x1 - x0) * 0.22, (y1 - y0) * 0.17
        fx0, fx1, fy0, fy1 = vx - fw / 2, vx + fw / 2, vy - fh * 0.45, vy + fh * 0.55
        xe = (x0 if side < 0 else x1) + ((fx0 if side < 0 else fx1) - (x0 if side < 0 else x1)) * u
        return xe, y0 + (fy0 - y0) * u, y1 + (fy1 - y1) * u

    def camera(self, t):
        z, fx, fy = Scene.camera(self, t)
        dt = t - self.t_hit
        if 0 <= dt < 0.45:
            amp = 0.006 * (1 - dt / 0.45)
            fx += amp * math.sin(dt * 90)
            fy += amp * math.cos(dt * 73)
        return z, fx, fy

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        f0, f1, f2, f3 = self.F
        d0, d1, d2, d3 = self.DOOR
        fill_bg(ctx, W, H, "#0b0c0d")
        poly(ctx, [(0, 0), (W, 0), (W, 120), (f2, f1), (f0, f1), (0, 120)], "#131618")
        glow(ctx, 540, 290, 380, "#d8eef2", 0.14)
        rs = vgrad(ctx, 0, 120, 0, 1800, [(0, "#2a2f33", 1), (1, "#111315", 1)])
        poly(ctx, [(0, 120), (f0, f1), (f0, f3), (0, 1800)], src=rs)
        poly(ctx, [(W, 120), (f2, f1), (f2, f3), (W, 1800)], src=rs)
        poly(ctx, [(0, 1800), (f0, f3), (f2, f3), (W, 1800), (W, H), (0, H)], "#0a0b0c")
        poly(ctx, [(f0, f1), (f2, f1), (f2, f3), (f0, f3)], "#1e2428")
        brushed(ctx, f0, f1, f2, f3, rng, 0.03, 8)
        # the corridor through the open doors
        hallway(ctx, d0, d1, d2, d3, (540, 930), rng)
        # open door panels tucked at the sides + frame
        setc(ctx, "#2a3236")
        ctx.rectangle(d0 - 16, d1 - 16, 16, d3 - d1 + 16)
        ctx.rectangle(d2, d1 - 16, 16, d3 - d1 + 16)
        ctx.rectangle(d0 - 16, d1 - 16, d2 - d0 + 32, 16)
        ctx.fill()
        # floor display above the doors: seen from inside the glass, it reads backwards
        setc(ctx, "#050607")
        ctx.rectangle(500, 440, 80, 70)
        ctx.fill()
        glow(ctx, 540, 475, 70, "#ff9a3c", 0.16)
        mirrored_text(ctx, "9", 540, 475, 46, "#ffb347", 0.9)
        # the narrator's door, on the right wall, deep in the corridor
        xa, ta, ba = self.wall_pt(0.5, 1)
        xb, tb, bb = self.wall_pt(0.6, 1)
        self.door_pts = [(xa, ba - (ba - ta) * 0.72), (xb, bb - (bb - tb) * 0.72), (xb, bb), (xa, ba)]

    def dynamic(self, ctx, t):
        W, H = self.W, self.H
        d0, d1, d2, d3 = self.DOOR
        # door of the apartment swings open on "door": warm light
        qd = ramp(t, self.t_door - 0.2, self.t_door + 0.8)
        if qd > 0:
            (xa, ya), (xb, yb), (xc, yc), (xd, yd) = self.door_pts
            poly(ctx, self.door_pts, "#f2c46a", 0.9 * qd)
            glow(ctx, (xa + xb) / 2, (ya + yd) / 2, 120, "#f2b45a", 0.35 * qd)
            # door leaf swinging into the corridor
            w = (xb - xa)
            poly(ctx, [(xa, ya), (xa - w * 2.2 * qd, ya - 6 * qd), (xa - w * 2.2 * qd, yd + 10 * qd), (xa, yd)], "#1a100c")
        # the double
        keys = [  # time, cx, feet, h
            (0.0, 540, 2060, 560),
            (self.t_step, 540, 2060, 560),
            (self.t_step + 2.4, 545, 1505, 330),
            (self.t_keys, 600, 1250, 205),
            (self.t_door, 640, 1200, 172),
        ]
        cx, fy, h = keys[-1][1:]
        stride = 0.0
        for (ta, xa, fa, ha), (tb, xb, fb, hb) in zip(keys, keys[1:]):
            if ta <= t < tb:
                q = (t - ta) / max(tb - ta, 1e-3)
                qe = smooth(q) if ta == self.t_step else q
                cx, fy, h = xa + (xb - xa) * qe, fa + (fb - fa) * qe, ha + (hb - ha) * qe
                if t > self.t_step:
                    stride = 0.045 * math.sin((t - self.t_step) * TAU * 1.5)
                break
        if t < self.t_step:
            cx, fy, h = keys[0][1:]
        a = 1.0 - ramp(t, self.t_door + 0.6, self.t_door + 1.6)
        if t >= self.t_door:
            cx += 30 * ramp(t, self.t_door + 0.2, self.t_door + 1.6)
            stride = 0.045 * math.sin((t - self.t_step) * TAU * 1.5) * (1 - ramp(t, self.t_door + 0.8, self.t_door + 1.6))
        bob = -abs(math.sin((t - self.t_step) * TAU * 1.5)) * 5 * (h / 560) if t > self.t_step else 0
        if a > 0:
            # clip deep-corridor positions to the doorway so it never floats over the car walls
            if fy < 1530:
                ctx.save()
                ctx.rectangle(d0, d1, d2 - d0, d3 - d1)
                ctx.clip()
                person(ctx, cx, fy, h, "#050607", a, None, stride, 0, 0, bob)
                ctx.restore()
            else:
                person(ctx, cx, fy, h, "#050607", a, None, stride, 0, 0, bob)
        # we are behind glass: a cool tint, sheen bands and a dark rim
        setc(ctx, "#7fa7ad", 0.05)
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        ctx.set_source(vgrad(ctx, 0, 200, W, 1700, [(0, "#ffffff", 0), (0.3, "#ffffff", 0), (0.36, "#ffffff", 0.05),
                                                    (0.44, "#ffffff", 0), (0.7, "#ffffff", 0), (0.74, "#ffffff", 0.03),
                                                    (0.78, "#ffffff", 0), (1, "#ffffff", 0)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        # hand prints on the glass
        qh = ramp(t, self.t_hit, self.t_hit + 0.12)
        if qh > 0:
            fade = 1 - 0.45 * ramp(t, self.t_hit + 0.8, self.t_hit + 4.0)
            for x, y, r in ((400, 930, -12), (690, 900, 14)):
                glow(ctx, x, y, 150, "#dfe9ec", 0.08 * qh * fade)
                hand(ctx, x, y, 170, r, "#dfe9ec", 0.22 * qh * fade, spread=1.15)


class ButtonPanel(Scene):
    """Close-up of the car's button panel as seen from inside the mirror: layout and every
    numeral reversed. Buttons are dark until params.light_word, then light up top to bottom."""
    has_dynamic = True
    fog = 0.1
    flicker = 0.02
    push = 0.05
    focus = (540 / 1080, 820 / 1920)
    ROWS = [("9", "8"), ("7", "6"), ("5", "4"), ("3", "2"), ("1", "L")]   # mirrored order

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        ll = self.p.get("light_line", 1)
        self.t_light = self.word_time(self.p.get("light_word", "every"), ll, default=self.line_start(ll))

    def camera(self, t):
        k = smooth(t / max(self.dur, 0.01))
        z = 1.0 + self.push * k + 0.06 * ramp(t, self.t_light, self.t_light + 0.5)
        return z, self.focus[0], self.focus[1]

    def btn(self, i, j):
        return 430 + j * 220, 520 + i * 125

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        fill_bg(ctx, W, H, "#0c0d0e")
        ctx.set_source(vgrad(ctx, 0, 0, W, 0, [(0, "#15181a", 1), (0.5, "#262b2f", 1), (1, "#141618", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        brushed(ctx, 0, 0, W, H, rng, 0.03, 6)
        # panel plate
        setc(ctx, "#06070800")
        ctx.set_source(vgrad(ctx, 290, 0, 790, 0, [(0, "#2c3236", 1), (0.5, "#3c4348", 1), (1, "#2a2f33", 1)]))
        ctx.rectangle(290, 300, 500, 1210)
        ctx.fill()
        brushed(ctx, 290, 300, 790, 1510, rng, 0.04, 5)
        setc(ctx, "#0e1012")
        ctx.set_line_width(4)
        ctx.rectangle(290, 300, 500, 1210)
        ctx.stroke()
        for x, y in ((315, 325), (765, 325), (315, 1485), (765, 1485)):
            setc(ctx, "#15181a")
            ctx.arc(x, y, 7, 0, TAU)
            ctx.fill()
        # display window
        setc(ctx, "#040505")
        ctx.rectangle(470, 345, 140, 100)
        ctx.fill()
        # button sockets
        for i in range(5):
            for j in range(2):
                x, y = self.btn(i, j)
                ctx.set_source(rgrad(x - 10, y - 10, 0, 60, [(0, "#59626a", 1), (1, "#22272b", 1)]))
                ctx.arc(x, y, 54, 0, TAU)
                ctx.fill()
                setc(ctx, "#0d0f10")
                ctx.arc(x, y, 43, 0, TAU)
                ctx.fill()
        # door buttons below the caption band, engraved capacity plate
        for j, sym in enumerate((">|<", "<|>")):
            x, y = 430 + j * 220, 1330
            ctx.set_source(rgrad(x - 8, y - 8, 0, 50, [(0, "#4e575e", 1), (1, "#1f2427", 1)]))
            ctx.arc(x, y, 44, 0, TAU)
            ctx.fill()
            mirrored_text(ctx, sym, x, y, 30, "#8d969c", 0.6, "Anonymous Pro")
        setc(ctx, "#1a1d20")
        ctx.rectangle(350, 1410, 380, 60)
        ctx.fill()
        mirrored_text(ctx, "CAPACITY 2000 LB", 540, 1440, 30, "#7d868c", 0.55, "Anonymous Pro")

    def dynamic(self, ctx, t):
        # light from the open doors narrows as they close
        close = ramp(t, 0.3, self.t_light)
        wband = 520 * (1 - close)
        if wband > 2:
            setc(ctx, "#cfe6d8", 0.07)
            ctx.rectangle(780 - wband * 0.2, 0, wband, self.H)
            ctx.fill()
        # display: floor 9, reversed
        glow(ctx, 540, 395, 90, "#ff9a3c", 0.2)
        mirrored_text(ctx, "9", 540, 395, 70, "#ffb347", 0.9)
        for n, (i, j) in enumerate([(i, j) for i in range(5) for j in range(2)]):
            x, y = self.btn(i, j)
            txt = self.ROWS[i][j]
            q = ramp(t, self.t_light + n * 0.07, self.t_light + n * 0.07 + 0.18)
            if q <= 0:
                mirrored_text(ctx, txt, x, y, 52, "#2a2f33", 0.9)
                continue
            setc(ctx, "#ffb347", 0.9 * q)
            ctx.set_line_width(5)
            ctx.new_path()
            ctx.arc(x, y, 47, 0, TAU)
            ctx.stroke()
            glow(ctx, x, y, 110, "#ff9a3c", 0.22 * q)
            mirrored_text(ctx, txt, x, y, 54, "#fff1d6", q)



SCENES = {
    "window_across": WindowAcross,
    "glass_hands": GlassHands,
    "binoculars": Binoculars,
    "end_card": EndCard,
    "elevator_mirror": ElevatorMirror,
    "mirror_hall": MirrorHall,
    "button_panel": ButtonPanel,
}
