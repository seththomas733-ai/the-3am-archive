#!/usr/bin/env python3
"""The 3AM Archive - makes one vertical scary-story Short from an episode folder.

    python3 -I make_short.py EPISODE_DIR --models /home/claude/models [--stills 1.5,20,48] [--audio-only]

EPISODE_DIR/story.json  (see file001_story.json in the repo for the format)
Outputs in EPISODE_DIR: narration.wav, timeline.json, fx.wav, audio.m4a,
                        stills/*.jpg (with --stills), final.mp4, meta.json
Line sfx: boom, hit, silence, palm_thud, glass_tap, knock, heartbeat_start,
          heartbeat_stop, heartbeat_slow_stop, riser_to_next, static, click, steps, drip.  "name@word" fires on that word.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys

KIT = os.path.dirname(os.path.abspath(__file__))
if KIT not in sys.path:
    sys.path.insert(0, KIT)

import numpy as np
import cv2
import soundfile as sf
import cairocffi as cairo
from scipy import signal

import scenes as S

W, H, FPS = 1080, 1920, 30
SR = 48000
LEAD = 0.35
END_CARD = 2.6
CAP_Y = 1160          # caption centre line (clear of the Shorts UI at the bottom)
RED = "#ff3b30"


# ================================================================ narration
def trim(s, sr, thr=0.012, pad=0.03):
    idx = np.where(np.abs(s) > thr)[0]
    if len(idx) == 0:
        return s
    a = max(0, idx[0] - int(pad * sr))
    b = min(len(s), idx[-1] + int(pad * sr))
    return s[a:b]


def word_times(text, t0, dur):
    words = text.split()
    wts = []
    for w in words:
        core = len(w.strip(".,!?;:'\"-"))
        tail = 2.5 if w[-1] in ",;:" else (4.0 if w[-1] in ".!?" else 0.0)
        wts.append((max(core, 1) + 1.2, tail))
    total = sum(a + b for a, b in wts)
    out, c = [], 0.0
    for w, (a, b) in zip(words, wts):
        s = t0 + dur * c / total
        e = t0 + dur * (c + a) / total
        out.append({"w": w, "start": round(s, 3), "end": round(e, 3)})
        c += a + b
    return out


def make_narration(story, ep, models):
    key = hashlib.sha1(json.dumps([story["voice"], story.get("speed", 0.9), story.get("lang", "en-us"),
                                   [[(l["text"], l.get("pause", 0.5)) for l in sc["lines"]]
                                    for sc in story["scenes"]]]).encode()).hexdigest()
    tl_path = os.path.join(ep, "timeline.json")
    wav_path = os.path.join(ep, "narration.wav")
    if os.path.exists(tl_path) and os.path.exists(wav_path):
        tl = json.load(open(tl_path))
        if tl.get("key") == key:
            return tl
    from kokoro_onnx import Kokoro
    k = Kokoro(os.path.join(models, "kokoro-v1.0.onnx"), os.path.join(models, "voices-v1.0.bin"))
    sr0 = 24000
    chunks = [np.zeros(int(LEAD * sr0), np.float32)]
    t = LEAD
    scenes = []
    for sc in story["scenes"]:
        lines = []
        for ln in sc["lines"]:
            s, sr0 = k.create(ln["text"], voice=story["voice"], speed=story.get("speed", 0.9),
                              lang=story.get("lang", "en-us"))
            s = trim(np.asarray(s, np.float32), sr0)
            d = len(s) / sr0
            lines.append({"text": ln["text"], "start": round(t, 3), "end": round(t + d, 3),
                          "pause": ln.get("pause", 0.5), "sfx": ln.get("sfx", []),
                          "words": word_times(ln["text"], t, d)})
            chunks += [s, np.zeros(int(ln.get("pause", 0.5) * sr0), np.float32)]
            t += d + ln.get("pause", 0.5)
            print(f"  tts {t:6.1f}s  {ln['text'][:60]}", flush=True)
        scenes.append({"kind": sc["kind"], "lines": lines})
    audio = np.concatenate(chunks)
    sf.write(wav_path, audio, sr0)
    tl = {"key": key, "speech_end": round(t, 3), "scenes": scenes}
    json.dump(tl, open(tl_path, "w"), indent=1)
    return tl


# ================================================================ sound design
def env_exp(n, tau, attack=0.005):
    t = np.arange(n) / SR
    return (1 - np.exp(-t / attack)) * np.exp(-t / tau)


def lp(x, f, order=2):
    return signal.sosfilt(signal.butter(order, f, "low", fs=SR, output="sos"), x)


def hp(x, f, order=2):
    return signal.sosfilt(signal.butter(order, f, "high", fs=SR, output="sos"), x)


def bp(x, f1, f2, order=2):
    return signal.sosfilt(signal.butter(order, [f1, f2], "band", fs=SR, output="sos"), x)


def sfx_boom(rng, dur=3.2, f0=68, f1=27):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = f1 + (f0 - f1) * np.exp(-t / 0.55)
    ph = 2 * np.pi * np.cumsum(f) / SR
    tone = np.sin(ph) * env_exp(n, 1.1, 0.008)
    nz = lp(rng.standard_normal(n), 160) * env_exp(n, 0.35, 0.004) * 0.9
    return (tone + nz) * 0.9


def sfx_hit(rng):
    b = sfx_boom(rng, 4.5, 90, 24) * 1.1
    n = len(b)
    t = np.arange(n) / SR
    clus = sum(signal.sawtooth(2 * np.pi * f * t) for f in (233.1, 246.9, 261.6, 277.2, 466.2))
    clus = bp(clus, 200, 3000) * env_exp(n, 1.6, 0.02) * 0.09
    crash = hp(rng.standard_normal(n), 2500) * env_exp(n, 0.6, 0.002) * 0.12
    return b + clus + crash


def sfx_thud(rng, n_hits=2, gap=0.11):
    out = np.zeros(int(0.9 * SR))
    for i in range(n_hits):
        n = int(0.35 * SR)
        t = np.arange(n) / SR
        h = (np.sin(2 * np.pi * 85 * t) * env_exp(n, 0.07, 0.002)
             + lp(rng.standard_normal(n), 900) * env_exp(n, 0.03, 0.001) * 0.8)
        o = int(i * gap * SR)
        out[o:o + n] += h * (0.9 - 0.2 * i)
    return out * 0.8


def sfx_tap(rng, n_hits=3, gap=0.2):
    out = np.zeros(int((n_hits * gap + 0.4) * SR))
    for i in range(n_hits):
        n = int(0.08 * SR)
        h = bp(rng.standard_normal(n), 1800, 6000) * env_exp(n, 0.012, 0.0005)
        o = int(i * gap * SR)
        out[o:o + n] += h * 0.5
    return out


def sfx_knock(rng):
    return sfx_thud(rng, 3, 0.26) * 1.1


def sfx_static(rng, dur=0.8):
    n = int(dur * SR)
    return hp(rng.standard_normal(n), 1500) * env_exp(n, dur / 3, 0.003) * 0.12


def sfx_click(rng):
    """A wall or lamp switch: a short bright snap over a small low knock."""
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    snap = bp(rng.standard_normal(n), 2000, 7000) * env_exp(n, 0.006, 0.0003) * 0.9
    body = np.sin(2 * np.pi * 180 * t) * env_exp(n, 0.02, 0.001) * 0.35
    return (snap + body) * 0.8


def sfx_steps(rng, n_steps=6, gap=0.36):
    """Bare wet feet on concrete: a soft slap and a small splash per step, fading away."""
    out = np.zeros(int((n_steps * gap + 0.6) * SR))
    for i in range(n_steps):
        n = int(0.22 * SR)
        t = np.arange(n) / SR
        slap = bp(rng.standard_normal(n), 400, 3200) * env_exp(n, 0.018, 0.0008)
        body = np.sin(2 * np.pi * 95 * t) * env_exp(n, 0.035, 0.002) * 0.5
        wet = hp(rng.standard_normal(n), 3500) * env_exp(n, 0.05, 0.004) * 0.25
        o = int((i * gap + rng.uniform(-0.03, 0.03)) * SR)
        amp = (1.0 - 0.1 * i) * (0.85 if i % 2 else 1.0)
        out[max(o, 0):max(o, 0) + n] += (slap + body + wet) * amp
    return out * 0.55


def sfx_drip(rng, n_drips=3):
    """Water drips: small pitch-rising plinks."""
    out = np.zeros(int(1.6 * SR))
    at = 0.0
    for i in range(n_drips):
        n = int(0.09 * SR)
        t = np.arange(n) / SR
        f = 900 + 1500 * (t / t[-1]) ** 0.6
        plink = np.sin(2 * np.pi * np.cumsum(f) / SR) * env_exp(n, 0.02, 0.001)
        o = int(at * SR)
        out[o:o + n] += plink * (0.5 - 0.1 * i)
        at += rng.uniform(0.35, 0.55)
    return out * 0.5


def heartbeat(rng, t0, t1, bpm0=62, bpm1=92, bpm_fn=None):
    n = int((t1 - t0) * SR)
    out = np.zeros(n + SR)
    t = 0.0
    while t < t1 - t0:
        bpm = bpm_fn(t) if bpm_fn else bpm0 + (bpm1 - bpm0) * (t / max(t1 - t0, 0.1))
        for off, amp in ((0.0, 1.0), (0.22, 0.65)):
            m = int(0.25 * SR)
            tt = np.arange(m) / SR
            beat = np.sin(2 * np.pi * 52 * tt) * env_exp(m, 0.06, 0.004) * amp
            o = int((t + off) * SR)
            if o + m < len(out):
                out[o:o + m] += beat
        t += 60.0 / bpm
    return out * 0.75


def smooth_k(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def riser(rng, dur):
    n = int(dur * SR)
    t = np.arange(n) / SR
    nz = bp(rng.standard_normal(n), 300, 4000)
    k = (t / dur) ** 2.2
    f = 110 + 330 * k
    tone = np.sin(2 * np.pi * np.cumsum(f) / SR) * 0.25
    return (nz * 0.5 + tone) * k * 0.35


def add(buf, x, at):
    o = int(at * SR)
    if o >= len(buf):
        return
    if o < 0:
        x, o = x[-o:], 0
    m = min(len(x), len(buf) - o)
    buf[o:o + m] += x[:m]


def find_word(line, word):
    for w in line["words"]:
        if w["w"].lower().strip(".,!?;:'\"") == word.lower():
            return w["start"]
    return line["start"]


def make_fx(tl, total, ep, seed):
    rng = np.random.default_rng(seed)
    n = int(total * SR)
    t = np.arange(n) / SR
    rumble = lp(hp(rng.standard_normal(n), 25), 220, 4) * 3.0
    drone = (np.sin(2 * np.pi * 49 * t) + 0.8 * np.sin(2 * np.pi * 51.4 * t + 1.3)) * (0.65 + 0.35 * np.sin(2 * np.pi * 0.045 * t))
    air = bp(rng.standard_normal(n), 2500, 7000) * 0.05 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.11 * t + 2))
    hum = np.sin(2 * np.pi * (196 + 1.5 * np.sin(2 * np.pi * 0.2 * t)) * t) * 0.02
    bed = rumble * 0.5 + drone * 0.22 + air + hum
    bed /= np.sqrt(np.mean(bed ** 2)) + 1e-9
    gain = np.ones(n)
    fx = np.zeros(n)
    lines = [ln for sc in tl["scenes"] for ln in sc["lines"]]
    hb_start = None
    for i, ln in enumerate(lines):
        nxt = lines[i + 1]["start"] if i + 1 < len(lines) else ln["end"] + ln["pause"]
        for item in ln["sfx"]:
            name, _, word = item.partition("@")
            at = find_word(ln, word) if word else ln["start"]
            if name == "boom":
                add(fx, sfx_boom(rng), at - 0.04)
            elif name == "hit":
                add(fx, sfx_hit(rng), at - 0.03)
                a, b = int(at * SR), int((at + 0.05) * SR)
                gain[a:b] = np.linspace(1, 0.15, b - a)
                gain[b:] = 0.15
            elif name == "palm_thud":
                add(fx, sfx_thud(rng), at)
            elif name == "glass_tap":
                add(fx, sfx_tap(rng), at)
            elif name == "knock":
                add(fx, sfx_knock(rng), at)
            elif name == "static":
                add(fx, sfx_static(rng), at)
            elif name == "click":
                add(fx, sfx_click(rng), at)
            elif name == "steps":
                add(fx, sfx_steps(rng), at)
            elif name == "drip":
                add(fx, sfx_drip(rng), at)
            elif name == "heartbeat_start":
                hb_start = at
            elif name == "heartbeat_stop" and hb_start is not None:
                add(fx, heartbeat(rng, hb_start, at), hb_start)
                hb_start = None
            elif name == "heartbeat_slow_stop" and hb_start is not None:
                # races, then slows down to a crawl after the cue word (File 008)
                race = at - hb_start
                tail = max(nxt - at, 1.0) + 1.6

                def bpm_fn(tt, race=race, tail=tail):
                    if tt < race:
                        return 96 + 26 * min(tt / max(race * 0.4, 0.1), 1.0)
                    return 122 - (122 - 22) * smooth_k((tt - race) / tail)
                add(fx, heartbeat(rng, hb_start, at + tail, bpm_fn=bpm_fn), hb_start)
                hb_start = None
            elif name == "riser_to_next":
                add(fx, riser(rng, nxt - at), at)
            elif name == "silence":
                a, b = int(at * SR), int(nxt * SR)
                fade = int(0.25 * SR)
                gain[a:b] = np.minimum(gain[a:b], 0.12)
                if b + fade < n:
                    gain[b:b + fade] = np.minimum(gain[b:b + fade], np.linspace(0.12, 1, fade))
    if hb_start is not None:
        add(fx, heartbeat(rng, hb_start, tl["speech_end"]), hb_start)
    fade_out = int(1.2 * SR)
    gain[-fade_out:] *= np.linspace(1, 0, fade_out)
    gain[:int(0.4 * SR)] *= np.linspace(0, 1, int(0.4 * SR))
    gain = lp(gain, 30, 1)
    mix = bed * 0.075 * gain + fx * 0.5
    mix = np.clip(mix, -0.98, 0.98).astype(np.float32)
    p = os.path.join(ep, "fx.wav")
    sf.write(p, mix, SR)
    return p


def make_audio(ep, total):
    out = os.path.join(ep, "audio.m4a")
    tmp = os.path.join(ep, "audio.tmp.m4a")
    flt = ("[0:a]aresample=48000,highpass=f=70,lowpass=f=12000,"
           "aecho=0.85:0.5:48|96:0.14|0.07,volume=1.6[n];"
           "[1:a]volume=1.0[b];[n][b]amix=inputs=2:normalize=0:duration=longest,"
           f"apad,atrim=0:{total:.3f},loudnorm=I=-13:TP=-1.5:LRA=11,aresample=48000[a]")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(ep, "narration.wav"),
                    "-i", os.path.join(ep, "fx.wav"), "-filter_complex", flt, "-map", "[a]",
                    "-c:a", "aac", "-b:a", "192k", tmp], check=True)
    os.replace(tmp, out)
    return out


# ================================================================ captions
def chunk_words(line):
    chunks, cur = [], []
    for w in line["words"]:
        cur.append(w)
        chars = sum(len(x["w"]) for x in cur)
        if w["w"][-1] in ".,!?;:" or len(cur) >= 3 or chars >= 13:
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


def build_captions(tl):
    caps = []
    lines = [ln for sc in tl["scenes"] for ln in sc["lines"]]
    for ln in lines:
        for ch in chunk_words(ln):
            caps.append({"words": [w["w"].upper() for w in ch], "times": [w["start"] for w in ch],
                         "start": ch[0]["start"] - 0.04, "line_end": ln["end"] + min(ln["pause"], 0.3)})
    for i, c in enumerate(caps):
        nxt = caps[i + 1]["start"] if i + 1 < len(caps) else 1e9
        c["end"] = min(nxt, c["line_end"])
    return caps


class CaptionCache:
    def __init__(self):
        self.cache = {}

    def get(self, cap, active, size=116):
        key = (id(cap), active)
        if key in self.cache:
            return self.cache[key]
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, 300)
        ctx = cairo.Context(surf)
        ctx.select_font_face("Anton")
        sz = size
        while True:
            ctx.set_font_size(sz)
            space = S.extents(ctx, "  ").x_advance * 0.55
            widths = [S.extents(ctx, w).x_advance for w in cap["words"]]
            total = sum(widths) + space * (len(widths) - 1)
            if total <= 920 or sz < 60:
                break
            sz -= 6
        x = (W - total) / 2
        base = 150 + sz * 0.36
        for i, (w, wd) in enumerate(zip(cap["words"], widths)):
            ctx.move_to(x, base)
            ctx.text_path(w)
            ctx.set_line_join(cairo.LINE_JOIN_ROUND)
            ctx.set_line_width(15)
            S.setc(ctx, "#000000", 0.95)
            ctx.stroke_preserve()
            S.setc(ctx, RED if i == active else "#f4f1ea")
            ctx.fill()
            x += wd + space
        arr = np.ndarray((300, W, 4), np.uint8, surf.get_data()).copy()
        self.cache[key] = arr
        return arr


def label_layer(story):
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, 260)
    ctx = cairo.Context(surf)
    ctx.select_font_face("Anonymous Pro")
    ctx.set_font_size(36)
    S.setc(ctx, "#d9d4c8", 0.78)
    t1 = "THE 3AM ARCHIVE"
    e = S.extents(ctx, t1)
    ctx.move_to(W / 2 - e.width / 2 - e.x_bearing, 170)
    ctx.show_text(t1)
    ctx.set_font_size(30)
    t2 = f"FILE {story['file_no']:03d}" + (f"   ·   {story['corner_label']}" if story.get("corner_label") else "")
    e = S.extents(ctx, t2)
    S.setc(ctx, "#b8b2a6", 0.6)
    ctx.move_to(W / 2 - e.width / 2 - e.x_bearing, 215)
    ctx.show_text(t2)
    S.setc(ctx, RED, 0.85)
    ctx.arc(W / 2 - 205, 158, 8, 0, math.tau)
    ctx.fill()
    return np.ndarray((260, W, 4), np.uint8, surf.get_data()).copy()


def over(dst, rgba, x, y, alpha=1.0):
    """Composite premultiplied BGRA onto BGR dst at (x, y)."""
    h, w = rgba.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, dst.shape[1]), min(y + h, dst.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    src = rgba[y0 - y:y1 - y, x0 - x:x1 - x]
    if alpha < 1.0:
        src = (src.astype(np.float32) * alpha).astype(np.uint8)
    a = src[..., 3:4].astype(np.uint16)
    d = dst[y0:y1, x0:x1].astype(np.uint16)
    dst[y0:y1, x0:x1] = (src[..., :3].astype(np.uint16) + (d * (255 - a) + 127) // 255).clip(0, 255).astype(np.uint8)


# ================================================================ picture
class Post:
    def __init__(self, total, seed):
        rng = np.random.default_rng(seed)
        self.grain = [np.clip(rng.normal(128, 22, (H, W)), 0, 255).astype(np.uint8) for _ in range(6)]
        self.grain = [cv2.merge([g, g, g]) for g in self.grain]
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.hypot((xx - W / 2) / (W * 0.62), (yy - H / 2) / (H * 0.6))
        self.vig_base = np.clip(1.0 - d ** 2.4, 0, 1)
        self.vig_cache = {}
        fw = W // 2 + int(total * 24) + 80
        fogs = []
        for k, (cells, blur) in enumerate(((9, 40), (16, 22))):
            small = rng.random((cells * 2, max(4, fw // (W // 2) * cells + cells))).astype(np.float32)
            big = cv2.resize(small, (fw, H // 2), interpolation=cv2.INTER_CUBIC)
            big = cv2.GaussianBlur(big, (0, 0), blur)
            big = (big - big.min()) / (big.max() - big.min() + 1e-6)
            big = np.clip((big - 0.35) * 1.7, 0, 1)
            fogs.append(big)
        self.fogs = fogs

    def vignette(self, s):
        k = round(s, 2)
        if k not in self.vig_cache:
            v = (1 - k) + k * (0.35 + 0.65 * self.vig_base)
            v8 = (v * 255).astype(np.uint8)
            self.vig_cache[k] = cv2.merge([v8, v8, v8])
        return self.vig_cache[k]

    def fog(self, t, strength):
        acc = None
        for i, f in enumerate(self.fogs):
            off = int(t * (14 if i == 0 else 24)) + (0 if i == 0 else 40)
            crop = f[:, off:off + W // 2]
            acc = crop * (0.6 if i == 0 else 0.4) if acc is None else acc + crop * (0.6 if i == 0 else 0.4)
        f8 = (acc * 70 * strength).astype(np.uint8)
        f8 = cv2.resize(f8, (W, H), interpolation=cv2.INTER_LINEAR)
        return cv2.merge([(f8 * 1.0).astype(np.uint8), (f8 * 0.92).astype(np.uint8), (f8 * 0.85).astype(np.uint8)])


class Renderer:
    def __init__(self, story, tl, total):
        self.story, self.tl, self.total = story, tl, total
        self.post = Post(total, story.get("file_no", 1))
        self.caps = build_captions(tl)
        self.cc = CaptionCache()
        self.labels = label_layer(story)
        self.segments = []
        sc_list = tl["scenes"]
        starts = [0.0] + [sc["lines"][0]["start"] - 0.15 for sc in sc_list[1:]]
        speech_end = sc_list[-1]["lines"][-1]["end"] + sc_list[-1]["lines"][-1]["pause"]
        ends = starts[1:] + [speech_end]
        for i, sc in enumerate(sc_list):
            params = story["scenes"][i].get("params", {})
            self.segments.append({"kind": sc["kind"], "params": params, "t0": starts[i], "t1": ends[i],
                                  "lines": sc["lines"]})
        self.segments.append({"kind": "end_card", "params": story.get("end_card", {}),
                              "t0": speech_end, "t1": total, "lines": []})
        self.live = {}

    def scene(self, idx):
        if idx in self.live:
            return self.live[idx]
        seg = self.segments[idx]
        t0 = seg["t0"]
        lines = [{**ln, "start": ln["start"] - t0, "end": ln["end"] - t0,
                  "words": [{**w, "start": w["start"] - t0, "end": w["end"] - t0} for w in ln["words"]]}
                 for ln in seg["lines"]]
        timing = {"dur": seg["t1"] - t0, "lines": lines}
        cls = S.SCENES[seg["kind"]]
        sc = cls(W, H, seg["params"], timing)
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        ctx = cairo.Context(surf)
        sc.static(ctx)
        surf.flush()
        sc._static = np.ndarray((H, W, 4), np.uint8, surf.get_data()).copy()
        if sc.post_mask is not None:
            sc._mask3 = cv2.merge([sc.post_mask] * 3)
        self.live = {k: v for k, v in self.live.items() if abs(k - idx) <= 1}
        self.live[idx] = sc
        return sc

    def frame(self, idx, t):
        seg = self.segments[idx]
        sc = self.scene(idx)
        lt = t - seg["t0"]
        if sc.has_dynamic:
            buf = sc._static.copy()
            surf = cairo.ImageSurface.create_for_data(memoryview(buf.reshape(-1)), cairo.FORMAT_ARGB32, W, H)
            ctx = cairo.Context(surf)
            sc.dynamic(ctx, lt)
            surf.flush()
            del ctx, surf
        else:
            buf = sc._static
        img = cv2.cvtColor(buf, cv2.COLOR_BGRA2BGR)
        z, fx, fy = sc.camera(lt)
        if abs(z - 1) > 1e-4 or abs(fx - 0.5) > 1e-4 or abs(fy - 0.5) > 1e-4:
            cx, cy = fx * W, fy * H
            M = np.float32([[z, 0, W / 2 - z * cx], [0, z, H / 2 - z * cy]])
            img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if sc.fog > 0:
            img = cv2.add(img, self.post.fog(t, sc.fog))
        if sc.flicker > 0:
            g = 1 - sc.flicker * (0.5 + 0.5 * math.sin(t * 23.0) * math.sin(t * 7.3 + 1.7))
            img = cv2.convertScaleAbs(img, alpha=g)
        if getattr(sc, "_mask3", None) is not None:
            img = cv2.multiply(img, sc._mask3, scale=1 / 255.0)
        img = cv2.multiply(img, self.post.vignette(sc.vignette), scale=1 / 255.0)
        fade = min(1.0, (lt + 0.001) / 0.22, (seg["t1"] - t) / 0.22) if idx > 0 else min(1.0, (seg["t1"] - t) / 0.22, (t + 0.05) / 0.3)
        if idx == len(self.segments) - 1:
            fade = min(1.0, (lt + 0.001) / 0.22, (seg["t1"] - t) / 0.5)
        if fade < 1.0:
            img = cv2.convertScaleAbs(img, alpha=max(fade, 0.0))
        gi = int(t * FPS) % len(self.post.grain)
        img = cv2.addWeighted(img, 1.0, self.post.grain[gi], 0.09 * sc.grain, -128 * 0.09 * sc.grain)
        if sc.show_captions:
            over(img, self.labels, 0, 0, 0.9 * max(0.0, min(1.0, fade)))
            cap = next((c for c in self.caps if c["start"] <= t < c["end"]), None)
            if cap is not None:
                active = max([i for i, ts in enumerate(cap["times"]) if ts <= t] or [0])
                rgba = self.cc.get(cap, active)
                age = t - cap["start"]
                if age < 0.1:
                    s = 0.9 + 0.1 * (age / 0.1)
                    hh, ww = int(rgba.shape[0] * s), int(rgba.shape[1] * s)
                    small = cv2.resize(rgba, (ww, hh), interpolation=cv2.INTER_LINEAR)
                    over(img, small, (W - ww) // 2, CAP_Y - hh // 2)
                else:
                    over(img, rgba, 0, CAP_Y - rgba.shape[0] // 2)
        return img

    def render_segment(self, idx, path):
        seg = self.segments[idx]
        f0 = int(round(seg["t0"] * FPS))
        f1 = int(round(seg["t1"] * FPS))
        tmp = path[:-4] + ".tmp.mp4"
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                              "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                              "-crf", "19", "-pix_fmt", "yuv420p", "-g", "60", "-movflags", "+faststart", tmp],
                             stdin=subprocess.PIPE)
        for f in range(f0, f1):
            p.stdin.write(self.frame(idx, f / FPS).tobytes())
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("ffmpeg failed on segment %d" % idx)
        os.replace(tmp, path)
        return f1 - f0

    def seg_at(self, t):
        for i, s in enumerate(self.segments):
            if s["t0"] <= t < s["t1"]:
                return i
        return len(self.segments) - 1


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode")
    ap.add_argument("--models", required=True)
    ap.add_argument("--stills", default="")
    ap.add_argument("--audio-only", action="store_true")
    a = ap.parse_args()
    ep = os.path.abspath(a.episode)
    story = json.load(open(os.path.join(ep, "story.json")))
    print("narration...", flush=True)
    tl = make_narration(story, ep, a.models)
    total = round(tl["speech_end"] + END_CARD, 3)
    total = math.floor(total * FPS) / FPS
    print(f"length {total:.1f}s", flush=True)
    make_fx(tl, total, ep, story.get("file_no", 1))
    make_audio(ep, total)
    if a.audio_only:
        return
    r = Renderer(story, tl, total)
    if a.stills:
        os.makedirs(os.path.join(ep, "stills"), exist_ok=True)
        for ts in a.stills.split(","):
            t = float(ts)
            img = r.frame(r.seg_at(t), t)
            cv2.imwrite(os.path.join(ep, "stills", f"t{t:06.2f}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            print("still", t, flush=True)
        return
    parts = []
    for i in range(len(r.segments)):
        pth = os.path.join(ep, f"seg{i:02d}.mp4")
        n = r.render_segment(i, pth)
        print(f"segment {i} {r.segments[i]['kind']}: {n} frames", flush=True)
        parts.append(pth)
    lst = os.path.join(ep, "concat.txt")
    with open(lst, "w") as fh:
        for pth in parts:
            fh.write(f"file '{pth}'\n")
    vid = os.path.join(ep, "video.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", vid], check=True)
    tmp = os.path.join(ep, "final.tmp.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", vid, "-i", os.path.join(ep, "audio.m4a"),
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "copy", "-shortest",
                    "-movflags", "+faststart", tmp], check=True)
    os.replace(tmp, os.path.join(ep, "final.mp4"))
    meta = {"title": story["title"], "description": story["description"], "tags": story.get("tags", []),
            "duration": total}
    json.dump(meta, open(os.path.join(ep, "meta.json"), "w"), indent=1)
    print("done", os.path.join(ep, "final.mp4"), flush=True)


if __name__ == "__main__":
    main()
