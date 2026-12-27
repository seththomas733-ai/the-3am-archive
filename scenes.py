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


# ----------------------------------------------------------------- File 010 scenes
def rrect(ctx, x, y, w, h, r):
    r = min(r, w / 2, h / 2)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -TAU / 4, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, TAU / 4)
    ctx.arc(x + r, y + h - r, r, TAU / 4, TAU / 2)
    ctx.arc(x + r, y + r, r, TAU / 2, TAU * 3 / 4)
    ctx.close_path()


def poly(ctx, pts):
    ctx.move_to(*pts[0])
    for q in pts[1:]:
        ctx.line_to(*q)
    ctx.close_path()


class GarageLevel4(Scene):
    """Concrete parking deck, level 4. The narrator's car in the far corner under a
    broken, flickering tube light, a phone glowing through the rear window."""
    has_dynamic = True
    fog = 0.35
    push = 0.16
    focus = (600 / 1080, 0.5)
    VP = (540, 860)
    F = 700.0

    def pr(self, X, Y, Z):
        return (self.VP[0] + self.F * X / Z, self.VP[1] + self.F * Y / Z)

    def quad(self, ctx, a, b, c, d):
        poly(ctx, [self.pr(*a), self.pr(*b), self.pr(*c), self.pr(*d)])

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        fill_bg(ctx, W, H, "#050506")
        ZB, YC, YF, XL, XR = 8.5, -1.6, 1.2, -4.0, 4.0
        # floor
        self.quad(ctx, (XL, YF, 0.9), (XR, YF, 0.9), (XR, YF, ZB), (XL, YF, ZB))
        ctx.set_source(vgrad(ctx, 0, 960, 0, 1920, [(0, "#2a2b2c", 1), (1, "#141415", 1)]))
        ctx.fill()
        # ceiling
        self.quad(ctx, (XL, YC, 0.9), (XR, YC, 0.9), (XR, YC, ZB), (XL, YC, ZB))
        ctx.set_source(vgrad(ctx, 0, 0, 0, 730, [(0, "#131314", 1), (1, "#2c2d2e", 1)]))
        ctx.fill()
        # side walls
        self.quad(ctx, (XL, YC, 0.9), (XL, YC, ZB), (XL, YF, ZB), (XL, YF, 0.9))
        setc(ctx, "#1a1b1c")
        ctx.fill()
        self.quad(ctx, (XR, YC, 0.9), (XR, YC, ZB), (XR, YF, ZB), (XR, YF, 0.9))
        setc(ctx, "#1d1e1f")
        ctx.fill()
        # back wall
        self.quad(ctx, (XL, YC, ZB), (XR, YC, ZB), (XR, YF, ZB), (XL, YF, ZB))
        setc(ctx, "#2b2c2d")
        ctx.fill()
        # open slot in the back wall: the city at night
        self.quad(ctx, (XL + 0.3, -0.55, ZB), (XR - 0.3, -0.55, ZB), (XR - 0.3, 0.15, ZB), (XL + 0.3, 0.15, ZB))
        setc(ctx, "#0a1018")
        ctx.fill()
        x0, y0 = self.pr(XL + 0.3, -0.55, ZB)
        x1, y1 = self.pr(XR - 0.3, 0.15, ZB)
        for _ in range(26):
            bx = rng.uniform(x0, x1)
            bw = rng.uniform(8, 26)
            bh = rng.uniform(10, (y1 - y0) * 0.9)
            setc(ctx, "#070a0f")
            ctx.rectangle(bx, y1 - bh, bw, bh)
            ctx.fill()
            if rng.random() < 0.6:
                setc(ctx, "#d9a85a", 0.55)
                ctx.rectangle(bx + bw * 0.3, y1 - bh * rng.uniform(0.3, 0.9), 2.5, 2.5)
                ctx.fill()
        # painted sign on the back wall
        ctx.select_font_face("Anton")
        ctx.set_font_size(54)
        lx, ly = self.pr(-3.2, 0.85, ZB)
        setc(ctx, "#c9a227", 0.75)
        ctx.move_to(lx, ly)
        ctx.show_text("LEVEL 4")
        # ceiling beams
        for z in (1.3, 1.9, 2.6, 3.4, 4.3, 5.3, 6.4, 7.5):
            self.quad(ctx, (XL, YC, z), (XR, YC, z), (XR, YC + 0.32, z + 0.05), (XL, YC + 0.32, z + 0.05))
            setc(ctx, "#08090a")
            ctx.fill()
            self.quad(ctx, (XL, YC + 0.32, z + 0.05), (XR, YC + 0.32, z + 0.05), (XR, YC + 0.32, z + 0.35), (XL, YC + 0.32, z + 0.35))
            setc(ctx, "#232425")
            ctx.fill()
        # stall lines on the floor
        ctx.set_line_cap(cairo.LINE_CAP_BUTT)
        for x in (-3.3, -1.0, 0.5, 3.4):
            a, b = self.pr(x, YF, 1.2), self.pr(x, YF, ZB)
            setc(ctx, "#cfcabb", 0.16)
            ctx.set_line_width(5)
            ctx.move_to(*a)
            ctx.line_to(*b)
            ctx.stroke()
        # working light, mid deck, left
        lx0, ly0 = self.pr(-2.4, YC + 0.34, 3.0)
        lx1, _ = self.pr(-1.1, YC + 0.34, 3.0)
        glow(ctx, (lx0 + lx1) / 2, ly0 + 20, 520, "#b9d4c4", 0.16)
        setc(ctx, "#e6f2ea", 0.9)
        ctx.rectangle(lx0, ly0, lx1 - lx0, 9)
        ctx.fill()
        fx, fy = self.pr(-1.8, YF, 3.2)
        ctx.save()
        ctx.translate(fx, fy)
        ctx.scale(1.0, 0.25)
        glow(ctx, 0, 0, 420, "#a9c2b4", 0.18)
        ctx.restore()
        # near pillar with the big 4
        self.quad(ctx, (-2.25, YC, 2.6), (-1.65, YC, 2.6), (-1.65, YF, 2.6), (-2.25, YF, 2.6))
        setc(ctx, "#303132")
        ctx.fill()
        self.quad(ctx, (-1.65, YC, 2.6), (-1.65, YC, 3.2), (-1.65, YF, 3.2), (-1.65, YF, 2.6))
        setc(ctx, "#141516")
        ctx.fill()
        px0, py0 = self.pr(-2.25, YC, 2.6)
        px1, py1 = self.pr(-1.65, YF, 2.6)
        pw = px1 - px0
        # hazard stripes at the base
        ctx.save()
        ctx.rectangle(px0, py1 - 120, pw, 120)
        ctx.clip()
        setc(ctx, "#b58f1c", 0.75)
        ctx.rectangle(px0, py1 - 120, pw, 120)
        ctx.fill()
        setc(ctx, "#0c0c0c", 0.9)
        for i in range(-4, 8):
            xx = px0 + i * 44
            poly(ctx, [(xx, py1), (xx + 22, py1), (xx + 22 + 120, py1 - 120), (xx + 120, py1 - 120)])
            ctx.fill()
        ctx.restore()
        ctx.select_font_face("Anton")
        ctx.set_font_size(190)
        e = extents(ctx, "4")
        setc(ctx, "#c9a227", 0.85)
        ctx.move_to(px0 + pw / 2 - e.width / 2 - e.x_bearing, 760)
        ctx.show_text("4")
        # the car, seen from behind, in the far corner
        self.car(ctx)

    def car(self, ctx):
        Z = 5.2
        X0, X1 = 0.9, 3.0
        bx0, _ = self.pr(X0, 0, Z)
        bx1, _ = self.pr(X1, 0, Z)
        _, yb = self.pr(0, 1.2, Z)
        _, yt = self.pr(0, -0.28, Z)
        w = bx1 - bx0
        h = yb - yt
        self.car_box = (bx0, yt, w, h)
        cx = (bx0 + bx1) / 2
        # soft shadow
        ctx.save()
        ctx.translate(cx, yb)
        ctx.scale(1.0, 0.12)
        glow(ctx, 0, 0, w * 0.75, "#000000", 0.8)
        ctx.restore()
        setc(ctx, "#050506")
        # body
        ctx.move_to(bx0 + 4, yb - h * 0.08)
        ctx.line_to(bx0, yb - h * 0.45)
        ctx.curve_to(bx0 + w * 0.06, yb - h * 0.55, bx0 + w * 0.14, yt + h * 0.12, bx0 + w * 0.26, yt)
        ctx.line_to(bx1 - w * 0.26, yt)
        ctx.curve_to(bx1 - w * 0.14, yt + h * 0.12, bx1 - w * 0.06, yb - h * 0.55, bx1, yb - h * 0.45)
        ctx.line_to(bx1 - 4, yb - h * 0.08)
        ctx.close_path()
        ctx.fill()
        # wheels
        for wx in (bx0 + w * 0.12, bx1 - w * 0.12 - w * 0.13):
            rrect(ctx, wx, yb - h * 0.12, w * 0.13, h * 0.12, 6)
            ctx.fill()
        # rear window
        rw = (bx0 + w * 0.2, yt + h * 0.08, w * 0.6, h * 0.3)
        self.rear_win = rw
        poly(ctx, [(rw[0] + rw[2] * 0.08, rw[1]), (rw[0] + rw[2] * 0.92, rw[1]),
                   (rw[0] + rw[2], rw[1] + rw[3]), (rw[0], rw[1] + rw[3])])
        setc(ctx, "#10161f")
        ctx.fill()
        # narrator's head in the driver's seat, lit by the phone
        hx, hy = rw[0] + rw[2] * 0.3, rw[1] + rw[3] * 0.62
        glow(ctx, hx + 6, hy + 18, 70, "#8fb6ff", 0.55)
        setc(ctx, "#020203")
        ctx.save()
        ctx.translate(hx, hy)
        ctx.scale(17, 21)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.fill()
        ctx.rectangle(hx - 32, hy + 14, 64, rw[1] + rw[3] - hy - 14)
        ctx.fill()
        # number plate (blank) and tail lights
        setc(ctx, "#2a2a2a")
        ctx.rectangle(cx - w * 0.1, yb - h * 0.33, w * 0.2, h * 0.08)
        ctx.fill()
        for lx in (bx0 + w * 0.03, bx1 - w * 0.03 - w * 0.16):
            setc(ctx, "#ff2a1a", 0.9)
            ctx.rectangle(lx, yb - h * 0.5, w * 0.16, h * 0.07)
            ctx.fill()
            glow(ctx, lx + w * 0.08, yb - h * 0.465, 60, "#ff2a1a", 0.35)

    def dynamic(self, ctx, t):
        # broken tube light over the car: mostly off, stuttering on
        on = 0.0
        ph = t * 1.0
        k = (math.sin(ph * 5.1) + math.sin(ph * 13.7 + 1.1) + math.sin(ph * 2.3 + 0.4))
        if k > 1.35:
            on = 0.85
        elif k > 1.0:
            on = 0.3
        lx0, ly0 = self.pr(1.2, -1.6 + 0.34, 4.9)
        lx1, _ = self.pr(2.7, -1.6 + 0.34, 4.9)
        setc(ctx, "#3a3d3b")
        ctx.rectangle(lx0, ly0, lx1 - lx0, 8)
        ctx.fill()
        if on > 0:
            setc(ctx, "#eaf4ee", on)
            ctx.rectangle(lx0, ly0, (lx1 - lx0) * 0.62, 8)
            ctx.fill()
            glow(ctx, (lx0 + lx1) / 2, ly0 + 40, 340, "#c8dcd0", 0.22 * on)
            bx, by, bw, bh = self.car_box
            ctx.save()
            ctx.translate(bx + bw / 2, by + bh)
            ctx.scale(1.0, 0.2)
            glow(ctx, 0, 0, 260, "#c8dcd0", 0.10 * on)
            ctx.restore()
        # the phone glow breathing inside the car
        rw = self.rear_win
        glow(ctx, rw[0] + rw[2] * 0.3, rw[1] + rw[3] * 0.8, 46, "#a8c6ff", 0.25 + 0.08 * math.sin(t * 2.0))


class PhoneSuggest(Scene):
    """Close on the narrator's phone: a blank note filling up, one word at a time,
    from the middle predictive-text suggestion."""
    has_dynamic = True
    fog = 0.15
    push = 0.07
    focus = (0.5, 0.5)
    PX, PY, PW, PH = 230, 300, 620, 1360

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        self.typed = []
        for li in self.p.get("type_lines", []):
            if li < len(timing["lines"]):
                for w in timing["lines"][li]["words"]:
                    self.typed.append((w["start"], w["w"], li))
        self.alts = [("I", "the"), ("and", "my"), ("is", "a"), ("you", "it"), ("so", "we")]

    def static(self, ctx):
        W, H = self.W, self.H
        ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#06070a", 1), (1, "#020203", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        # steering wheel rim behind the phone
        setc(ctx, "#0d0f13")
        ctx.set_line_width(70)
        ctx.arc(540, 1650, 760, math.radians(205), math.radians(335))
        ctx.stroke()
        x, y, w, h = self.PX, self.PY, self.PW, self.PH
        glow(ctx, x + w / 2, y + h * 0.4, 900, "#6f93d6", 0.16)
        rrect(ctx, x - 14, y - 14, w + 28, h + 28, 86)
        setc(ctx, "#15171b")
        ctx.fill()
        rrect(ctx, x, y, w, h, 72)
        setc(ctx, "#0b0b0d")
        ctx.fill()
        # status bar
        ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(30)
        setc(ctx, "#f2f2f2")
        ctx.move_to(x + 70, y + 74)
        ctx.show_text("11:52")
        rrect(ctx, x + w / 2 - 80, y + 30, 160, 46, 23)
        setc(ctx, "#000000")
        ctx.fill()
        setc(ctx, "#f2f2f2", 0.9)
        rrect(ctx, x + w - 120, y + 52, 50, 24, 6)
        ctx.set_line_width(2.5)
        ctx.stroke()
        ctx.rectangle(x + w - 116, y + 56, 30, 16)
        ctx.fill()
        # note header
        ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(34)
        setc(ctx, "#e5b93c")
        ctx.move_to(x + 44, y + 150)
        ctx.show_text("< Notes")
        e = extents(ctx, "Done")
        ctx.move_to(x + w - 44 - e.x_advance, y + 150)
        ctx.show_text("Done")
        ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(24)
        setc(ctx, "#8a8a8e")
        txt = "Today at 11:52 PM"
        e = extents(ctx, txt)
        ctx.move_to(x + w / 2 - e.x_advance / 2, y + 205)
        ctx.show_text(txt)
        # suggestion bar + keyboard
        ky = y + 620
        self.ky = ky
        setc(ctx, "#1f1f22")
        rrect(ctx, x, ky, w, h - (ky - y), 72)
        ctx.fill()
        ctx.rectangle(x, ky, w, 60)
        ctx.fill()
        setc(ctx, "#3a3a3e")
        for i in (1, 2):
            ctx.rectangle(x + w * i / 3 - 1, ky + 22, 2, 52)
            ctx.fill()
        rows = [10, 9, 7]
        kw, kh, gap = (w - 40) / 10, 92, 14
        for r, n in enumerate(rows):
            ry = ky + 120 + r * (kh + gap)
            off = (w - n * kw) / 2
            for i in range(n):
                rrect(ctx, x + off + i * kw + 5, ry, kw - 10, kh, 10)
                setc(ctx, "#38383c")
                ctx.fill()
        ry = ky + 120 + 3 * (kh + gap)
        rrect(ctx, x + w * 0.26, ry, w * 0.48, kh, 10)
        setc(ctx, "#38383c")
        ctx.fill()

    def wrap(self, ctx, words, maxw):
        lines, cur = [], ""
        for wd in words:
            if wd == "\n":
                lines.append(cur)
                cur = ""
                continue
            trial = (cur + " " + wd).strip()
            if extents(ctx, trial).x_advance > maxw and cur:
                lines.append(cur)
                cur = wd
            else:
                cur = trial
        lines.append(cur)
        return lines

    def dynamic(self, ctx, t):
        x, y, w, ky = self.PX, self.PY, self.PW, self.ky
        done = [(ts, wd, li) for ts, wd, li in self.typed if ts <= t]
        words, prev = [], None
        for ts, wd, li in done:
            if prev is not None and li != prev:
                words.append("\n")
            words.append(wd)
            prev = li
        ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(42)
        lines = self.wrap(ctx, words, w - 90)
        LH = 56
        top = y + 280
        maxn = int((ky - 30 - top) / LH) + 1
        lines = lines[-maxn:]
        ly = top
        setc(ctx, "#f4f4f4")
        for ln in lines:
            ctx.move_to(x + 46, ly)
            ctx.show_text(ln)
            ly += LH
        # cursor
        last = lines[-1] if lines else ""
        cxp = x + 46 + extents(ctx, last).x_advance + 6
        if int(t * 2.2) % 2 == 0 or (done and t - done[-1][0] < 0.5):
            setc(ctx, "#e5b93c")
            ctx.rectangle(cxp, ly - LH - 34, 4, 44)
            ctx.fill()
        # suggestions
        nxt = next(((ts, wd, li) for ts, wd, li in self.typed if ts > t), None)
        n_done = len(done)
        alt = self.alts[n_done % len(self.alts)]
        mid = nxt[1].strip(".,") if nxt else ""
        last_tap = done[-1][0] if done else -9
        tap = max(0.0, 1 - (t - last_tap) / 0.25)
        cells = [alt[0], mid, alt[1]]
        for i, txt in enumerate(cells):
            cx = x + w * (i + 0.5) / 3
            if i == 1 and tap > 0:
                setc(ctx, "#5a5a60", 0.85 * tap)
                rrect(ctx, x + w / 3 + 8, ky + 14, w / 3 - 16, 70, 14)
                ctx.fill()
            if not txt:
                continue
            ctx.set_font_size(36 if i == 1 else 32)
            txt2 = '"%s"' % txt if i == 1 else txt
            e = extents(ctx, txt2)
            setc(ctx, "#ffffff" if i == 1 else "#c8c8cc")
            ctx.move_to(cx - e.x_advance / 2, ky + 62)
            ctx.show_text(txt2)
        # thumb (silhouette) hovering over the middle suggestion, dipping on each tap
        dip = 18 * tap
        tx, ty = x + w * 0.5 + 18, ky + 70 + dip
        setc(ctx, "#000000", 0.97)
        ctx.save()
        ctx.translate(tx, ty)
        ctx.rotate(math.radians(-24))
        ctx.move_to(-44, 40)
        ctx.curve_to(-44, -14, 44, -14, 44, 40)
        ctx.curve_to(52, 200, 70, 330, 96, 470)
        ctx.line_to(-80, 520)
        ctx.curve_to(-62, 360, -46, 200, -44, 40)
        ctx.close_path()
        ctx.fill()
        ctx.restore()
        ctx.save()
        ctx.translate(tx + 280, ty + 720)
        ctx.rotate(math.radians(-30))
        ctx.scale(250, 360)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.fill()
        # fingertips curling around the left edge
        for i in range(4):
            fy = y + 760 + i * 104
            ctx.save()
            ctx.translate(x + 4, fy)
            ctx.scale(34, 44)
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.restore()
            ctx.fill()


class RideshareMirror(Scene):
    """From the back seat of a ride at night: the driver's silhouette, his eyes in the
    rear-view mirror flicking to the empty seat beside the narrator."""
    has_dynamic = True
    fog = 0.12
    push = 0.10
    focus = (0.5, 0.52)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        lines = timing["lines"]
        self.glance0 = self.word_time("glancing", default=(lines[-1]["start"] if lines else 0.0))
        self.lights = [(i * 1.15 + self.rng.uniform(0, 0.5), self.rng.choice([-1, 1])) for i in range(40)]

    def static(self, ctx):
        W, H = self.W, self.H
        fill_bg(ctx, W, H, "#030304")
        # windshield
        self.ws = [(150, 330), (930, 330), (1060, 860), (20, 860)]
        poly(ctx, self.ws)
        ctx.set_source(vgrad(ctx, 0, 330, 0, 860, [(0, "#0b111b", 1), (0.62, "#1a2130", 1), (1, "#0d0f14", 1)]))
        ctx.fill()

    def dynamic(self, ctx, t):
        W, H = self.W, self.H
        VPx, VPy = 540, 640
        # road outside the windshield
        ctx.save()
        poly(ctx, self.ws)
        ctx.clip()
        setc(ctx, "#07080a")
        poly(ctx, [(VPx - 8, VPy), (VPx + 8, VPy), (1200, 900), (-120, 900)])
        ctx.fill()
        for i in range(8):
            z = ((i * 0.6 - t * 1.6) % 4.8) + 0.25
            yy = VPy + 300 / z
            ln = 60 / z
            setc(ctx, "#d6c79a", min(0.7, 0.9 / z))
            ctx.set_line_width(max(2, 14 / z))
            ctx.move_to(VPx, yy)
            ctx.line_to(VPx, yy + ln)
            ctx.stroke()
        for t0, side in self.lights:
            z = 5.0 - (t - t0) * 2.2
            if 0.35 < z < 5.0:
                lx = VPx + side * 520 / z
                ly = VPy - 260 / z
                glow(ctx, lx, ly, 60 + 260 / z, "#ffa64d", min(0.6, 0.5 / z + 0.1))
        ctx.restore()
        # dashboard
        setc(ctx, "#050506")
        poly(ctx, [(0, 800), (1080, 800), (1080, 1920), (0, 1920)])
        ctx.fill()
        glow(ctx, 330, 860, 90, "#6fb2ff", 0.18)
        glow(ctx, 760, 1000, 700, "#4a5a78", 0.10)
        # front seats: passenger headrest (right), driver (left)
        setc(ctx, "#101216")
        rrect(ctx, 660, 650, 230, 230, 60)
        ctx.fill()
        rrect(ctx, 600, 860, 360, 900, 80)
        ctx.fill()
        # driver: head, neck, shoulders
        setc(ctx, "#010101")
        ctx.save()
        ctx.translate(340, 690)
        ctx.scale(112, 138)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.fill()
        ctx.rectangle(285, 780, 110, 120)
        ctx.fill()
        ctx.move_to(80, 1700)
        ctx.curve_to(70, 1000, 160, 900, 340, 880)
        ctx.curve_to(520, 900, 610, 1000, 600, 1700)
        ctx.close_path()
        ctx.fill()
        # passing light sweeps through the cabin
        for t0, side in self.lights:
            z = 5.0 - (t - t0) * 2.2
            if 0.0 < z < 0.6:
                k = 1 - z / 0.6
                sx = 540 + side * (100 + 900 * k)
                ctx.save()
                ctx.rectangle(0, 860, W, 1060)
                ctx.clip()
                glow(ctx, sx, 1350, 520, "#ff9a3c", 0.10 * math.sin(math.pi * k))
                ctx.restore()
        # rear-view mirror with the driver's eyes
        mx, my, mw, mh = 395, 360, 290, 118
        setc(ctx, "#050506")
        ctx.rectangle(mx + mw / 2 - 8, 300, 16, 70)
        ctx.fill()
        rrect(ctx, mx - 10, my - 10, mw + 20, mh + 20, 30)
        ctx.fill()
        rrect(ctx, mx, my, mw, mh, 24)
        setc(ctx, "#2a2520")
        ctx.fill()
        ctx.save()
        rrect(ctx, mx, my, mw, mh, 24)
        ctx.clip()
        ctx.set_source(rgrad(mx + mw / 2, my + mh / 2, 10, mw * 0.7, [(0, "#4a3a2c", 1), (1, "#120e0b", 1)]))
        ctx.paint()
        # look direction: 0 = at the road, 1 = at the empty seat (screen right)
        look = 0.0
        if t >= self.glance0:
            ph = (t - self.glance0) % 2.6
            look = ramp(ph, 0.0, 0.25) * (1 - ramp(ph, 1.6, 1.9))
        blink = 1.0
        if 0.9 < (t % 4.3) < 1.0:
            blink = 0.15
        for ex in (mx + mw * 0.34, mx + mw * 0.66):
            ey = my + mh * 0.52
            setc(ctx, "#d8cbb6", 0.9)
            ctx.save()
            ctx.translate(ex, ey)
            ctx.scale(30, 13 * blink)
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.restore()
            ctx.fill()
            setc(ctx, "#0a0806")
            ctx.arc(ex - 4 + 18 * look, ey + 1, 9 * min(1, blink * 1.2), 0, TAU)
            ctx.fill()
            # brow, pulled down when he looks
            setc(ctx, "#0e0b08")
            ctx.set_line_width(7)
            ctx.move_to(ex - 32, ey - 24 + 6 * look)
            ctx.line_to(ex + 30, ey - 26 + (2 if ex < mx + mw / 2 else 9) * look)
            ctx.stroke()
        ctx.restore()
        # the empty seat beside the narrator (bottom right), with its belt hanging
        setc(ctx, "#15171c")
        rrect(ctx, 640, 1560, 520, 420, 60)
        ctx.fill()
        setc(ctx, "#1d1f26")
        rrect(ctx, 700, 1500, 460, 120, 40)
        ctx.fill()
        setc(ctx, "#2a2c33")
        ctx.set_line_width(26)
        ctx.move_to(1040, 1180)
        ctx.curve_to(1000, 1380, 960, 1480, 900, 1620)
        ctx.stroke()
        # the seat cushion is pressed down, as if someone is sitting there
        sink = ramp(t, self.glance0 + 1.2, self.glance0 + 3.0)
        if sink > 0:
            ctx.save()
            ctx.translate(880, 1570)
            ctx.scale(1.0, 0.28)
            glow(ctx, 0, 0, 170, "#000000", 0.9 * sink)
            ctx.restore()


class PorchTwoShadows(Scene):
    """The sister's front door at night, porch light on. The narrator's shadow falls on
    the door from the streetlight behind her. Her text appears; then a second shadow."""
    has_dynamic = True
    fog = 0.3
    push = 0.12
    focus = (540 / 1080, 860 / 1920)

    def __init__(self, W, H, params, timing):
        super().__init__(W, H, params, timing)
        lines = timing["lines"]
        self.t_type = self.word_time("I'm", line=1 if len(lines) > 1 else None, default=self.line_start(1))
        self.t_second = self.line_start(2)
        self.t_change = self.word_time("We're", line=2 if len(lines) > 2 else None, default=self.line_start(2) + 1.0)

    def static(self, ctx):
        W, H, rng = self.W, self.H, self.rng
        # siding
        ctx.set_source(vgrad(ctx, 0, 0, 0, H, [(0, "#0d1016", 1), (0.6, "#1a1f27", 1), (1, "#0a0c10", 1)]))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        setc(ctx, "#05070a", 0.6)
        ctx.set_line_width(3)
        for yy in range(240, 1420, 46):
            ctx.move_to(0, yy)
            ctx.line_to(W, yy)
            ctx.stroke()
        # porch floor and steps
        ctx.set_source(vgrad(ctx, 0, 1400, 0, 1920, [(0, "#1d1a16", 1), (1, "#0a0908", 1)]))
        ctx.rectangle(0, 1400, W, 520)
        ctx.fill()
        setc(ctx, "#070605", 0.8)
        for yy in (1520, 1660, 1800):
            ctx.rectangle(0, yy, W, 8)
            ctx.fill()
        # door frame and door
        dx, dy, dw, dh = 330, 500, 420, 900
        self.door = (dx, dy, dw, dh)
        setc(ctx, "#e4ddd0")
        ctx.rectangle(dx - 34, dy - 34, dw + 68, dh + 34)
        ctx.fill()
        ctx.set_source(vgrad(ctx, 0, dy, 0, dy + dh, [(0, "#4a2a22", 1), (1, "#2c1813", 1)]))
        ctx.rectangle(dx, dy, dw, dh)
        ctx.fill()
        setc(ctx, "#1d0f0b", 0.7)
        ctx.set_line_width(6)
        for (px, py, pw, ph) in ((dx + 40, dy + 260, 150, 260), (dx + dw - 190, dy + 260, 150, 260),
                                 (dx + 40, dy + 580, 150, 260), (dx + dw - 190, dy + 580, 150, 260)):
            ctx.rectangle(px, py, pw, ph)
            ctx.stroke()
        # small lit window in the door: she's up
        lit_window(ctx, dx + 90, dy + 60, dw - 180, 150, inner="#f6cf7d", outer="#b4722a", bars=False)
        setc(ctx, "#2c1813")
        ctx.rectangle(dx + dw / 2 - 4, dy + 60, 8, 150)
        ctx.fill()
        # knob
        setc(ctx, "#c9a45a")
        ctx.arc(dx + dw - 60, dy + 520, 16, 0, TAU)
        ctx.fill()
        # porch light (left of the door)
        lx, ly = 200, 640
        glow(ctx, lx, ly, 420, "#ffcf7a", 0.28)
        setc(ctx, "#0b0a08")
        ctx.rectangle(lx - 30, ly - 70, 60, 16)
        ctx.fill()
        rrect(ctx, lx - 26, ly - 54, 52, 92, 8)
        setc(ctx, "#ffe3a6")
        ctx.fill()
        setc(ctx, "#0b0a08")
        ctx.set_line_width(4)
        rrect(ctx, lx - 26, ly - 54, 52, 92, 8)
        ctx.stroke()
        ctx.move_to(lx, ly - 54)
        ctx.line_to(lx, ly + 38)
        ctx.stroke()
        # moths
        for _ in range(5):
            setc(ctx, "#2a2418", 0.8)
            ctx.arc(lx + rng.uniform(-90, 90), ly + rng.uniform(-110, 80), 3, 0, TAU)
            ctx.fill()
        # potted plant silhouette right
        setc(ctx, "#050605")
        ctx.rectangle(860, 1300, 120, 110)
        ctx.fill()
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for i in range(9):
            a = math.radians(-150 + i * 15)
            ctx.set_line_width(12)
            ctx.move_to(920, 1300)
            ctx.line_to(920 + math.cos(a) * 170, 1300 + math.sin(a) * 200)
            ctx.stroke()

    def shadow(self, ctx, cx, top, h, a, lean=0.0, tall=1.0):
        ctx.save()
        dx, dy, dw, dh = self.door
        ctx.rectangle(dx - 34, dy - 34, dw + 68, 1420 - dy + 34)
        ctx.rectangle(0, 1400, self.W, 520)
        ctx.clip()
        ctx.translate(cx, top + h * 1.6)
        ctx.transform(cairo.Matrix(1, 0, lean, 1, 0, 0))
        ctx.scale(1.0, tall)
        ctx.translate(-cx, -(top + h * 1.6))
        figure(ctx, cx, top, h, col="#000000", a=a)
        ctx.rectangle(cx - 0.12 * h, top + h * 1.38, 0.24 * h, 900)
        ctx.fill()
        ctx.restore()

    def dynamic(self, ctx, t):
        # narrator's shadow on the door
        self.shadow(ctx, 520, 700, 420, 0.55)
        # the second one: taller, right behind her, leaning in
        k = ramp(t, self.t_second, self.t_second + 0.5)
        if k > 0:
            self.shadow(ctx, 600, 470, 520, 0.62 * k, lean=-0.06, tall=1.0)
        # her phone: the message she is typing
        if t < self.t_type - 0.2:
            return
        a = ramp(t, self.t_type - 0.2, self.t_type + 0.1)
        bx, by, bw, bh = 170, 250, 740, 220
        rrect(ctx, bx, by, bw, bh, 36)
        setc(ctx, "#0b0b0d", 0.92 * a)
        ctx.fill()
        ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(28)
        setc(ctx, "#9a9aa0", a)
        ctx.move_to(bx + 36, by + 52)
        ctx.show_text("To: Sis")
        changed = t >= self.t_change
        glitch = 0 <= t - self.t_change < 0.22
        txt = "We're here." if changed else "I'm here."
        ctx.set_font_size(52)
        ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        e = extents(ctx, txt)
        pw = e.x_advance + 70
        px = bx + bw - 36 - pw
        py = by + 80
        rrect(ctx, px, py, pw, 100, 46)
        setc(ctx, "#2f6fe0" if not changed else "#3a76e6", a)
        ctx.fill()
        if glitch:
            setc(ctx, "#ff3b30", 0.7)
            ctx.move_to(px + 35 + 6, py + 68)
            ctx.show_text(txt)
        setc(ctx, "#ffffff", a)
        ctx.move_to(px + 35, py + 68)
        ctx.show_text(txt)
        if changed:
            ctx.set_font_size(24)
            ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
            setc(ctx, "#9a9aa0", ramp(t, self.t_change + 0.6, self.t_change + 1.0))
            ctx.move_to(px + pw - 110, py + 136)
            ctx.show_text("Delivered")


SCENES = {
    "window_across": WindowAcross,
    "glass_hands": GlassHands,
    "binoculars": Binoculars,
    "garage_level4": GarageLevel4,
    "phone_suggest": PhoneSuggest,
    "rideshare_mirror": RideshareMirror,
    "porch_two_shadows": PorchTwoShadows,
    "end_card": EndCard,
}
