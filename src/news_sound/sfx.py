"""Procedural, layered SFX designs. Each design takes an rng and returns stereo float32 at SR.

Every design draws its parameters from the rng, so one design yields many candidates
that the scorer then ranks. Layering follows trailer/broadcast practice: transient +
body + sub + air, glued with saturation, compression and a stereo room.
"""
from __future__ import annotations

import numpy as np

from .dsp import (
    SR, compress, env_ad, env_swell, fade, filt, haas, midi_hz, mix_at, noise, pad_to,
    pan, reverb, saturate, saw, stereo, sweep_filter, sweep_sine, t_axis, trim_silence, width,
)


def _u(rng, a, b):
    return float(rng.uniform(a, b))


# ---------------- impacts ----------------

def impact(rng: np.random.Generator, size: float = 1.0) -> np.ndarray:
    """Cinematic hit: click transient + noise body + pitched sub drop + metallic ring + room."""
    dur = 2.6 * size
    # sub drop
    f0, f1 = _u(rng, 90, 150), _u(rng, 32, 45)
    sub = sweep_sine(f0, f1, dur) * env_ad(dur, 0.002, _u(rng, 0.35, 0.7) * size)
    sub = saturate(sub, _u(rng, 1.5, 3.0))
    # body: band noise burst
    body = filt(noise(dur, rng, "pink"), "band", (_u(rng, 120, 250), _u(rng, 1500, 3500)), 2)
    body *= env_ad(dur, 0.001, _u(rng, 0.06, 0.15))
    # transient click
    click = filt(noise(0.02, rng), "high", 2500, 2) * env_ad(0.02, 0.0003, 0.004)
    # metallic / orchestral-ish ring: inharmonic partials
    ring = np.zeros(int(dur * SR), np.float32)
    base = _u(rng, 90, 180)
    t = t_axis(dur)
    for ratio, amp in [(1, 1), (2.76, .6), (5.40, .4), (8.93, .25), (13.3, .15)]:
        ring += amp * np.sin(2 * np.pi * base * ratio * t + rng.uniform(0, 6.28)).astype(np.float32)
    ring *= env_ad(dur, 0.002, _u(rng, 0.15, 0.4) * size) * _u(rng, 0.08, 0.2)
    # low tom/timpani-like thump
    thump = sweep_sine(_u(rng, 160, 220), _u(rng, 70, 95), 0.5) * env_ad(0.5, 0.001, 0.09)
    x = np.zeros(int(dur * SR), np.float32)
    x[: len(sub)] += 1.0 * sub
    x[: len(body)] += 0.55 * body
    x[: len(click)] += 0.5 * click
    x[: len(thump)] += 0.6 * thump
    x += ring
    st = haas(x, _u(rng, 6, 14)) * 0.6 + stereo(x) * 0.4
    st = compress(st, -14, 3, 0.002, 0.15, 3)
    st = reverb(st, _u(rng, 1.6, 2.8) * size, wet=_u(rng, 0.18, 0.32), damp_hz=5000, seed=int(rng.integers(1e6)))
    return trim_silence(fade(st, 0, 0.2), -65)


def boom_slam(rng: np.random.Generator) -> np.ndarray:
    """Logo slam: two stacked impacts, wider and longer, plus reverse-swell pre-lap removed."""
    a = impact(rng, 1.3)
    b = impact(rng, 0.8)
    x = mix_at(a, b * 0.6, 0.0)
    return width(x, 1.4)


# ---------------- whooshes ----------------

def whoosh(rng: np.random.Generator) -> np.ndarray:
    dur = _u(rng, 0.45, 1.1)
    n = int(dur * SR)
    t = np.linspace(0, 1, n)
    peak = _u(rng, 0.45, 0.7)  # where the pass-by peaks
    shape = np.where(t < peak, (t / peak) ** _u(rng, 2, 3.5), np.exp(-(t - peak) / _u(rng, 0.08, 0.2)))
    fc = _u(rng, 250, 500) + shape * _u(rng, 2500, 6000)
    src = noise(dur, rng, "pink") * 0.7 + noise(dur, rng) * 0.3
    bp = sweep_filter(src, "bp", fc, q=_u(rng, 1.2, 3.0))
    lp = sweep_filter(src, "lp", fc * 1.2, q=0.8) * 0.5
    x = (bp + lp) * shape.astype(np.float32)
    # tonal doppler layer
    if rng.random() < 0.7:
        tf = _u(rng, 180, 400) * (1 + 0.35 * np.tanh((peak - t) * 6))
        ph = 2 * np.pi * np.cumsum(tf) / SR
        x += 0.12 * np.sin(ph).astype(np.float32) * shape.astype(np.float32)
    d = rng.choice([-1, 1])
    pos = d * np.tanh((t - peak) * _u(rng, 3, 6))
    st = pan(x, pos * 0.85)
    st = reverb(st, _u(rng, 0.6, 1.2), wet=_u(rng, 0.12, 0.25), damp_hz=7000, seed=int(rng.integers(1e6)))
    st = filt(st, "high", 70, 2)
    st = pad_to(trim_silence(st, -60), int(min(dur + 0.18, 1.2) * SR))
    return fade(st, 0.005, 0.08)


# ---------------- risers ----------------

def riser(rng: np.random.Generator, dur: float | None = None) -> np.ndarray:
    dur = dur or _u(rng, 1.8, 2.8)
    n = int(dur * SR)
    t = np.linspace(0, 1, n)
    sw = env_swell(dur, _u(rng, 1.6, 2.6))
    # noise sweep
    fc = 300 * (40 ** (t ** _u(rng, 1.2, 1.8)))
    nz = sweep_filter(noise(dur, rng), "bp", fc, q=1.5) * 0.8
    # rising detuned saw cluster (tension, not a melody)
    root = midi_hz(int(rng.integers(38, 46)))
    rise = 2 ** (t * _u(rng, 1.0, 2.0))
    tone = np.zeros(n, np.float32)
    for k, det in enumerate([1.0, 1.006, 0.994, 1.5, 2.0]):
        tone += saw(root * det * rise, dur, rng) * (0.25 if k < 3 else 0.15)
    tone = sweep_filter(tone, "lp", 400 + 6000 * t ** 2, q=0.9)
    # accelerating tremolo
    rate = 4 + 24 * t ** 2
    trem = 0.7 + 0.3 * np.sin(2 * np.pi * np.cumsum(rate) / SR)
    x = (nz + 0.7 * tone * trem.astype(np.float32)) * sw
    # reverse cymbal on top
    cy = filt(noise(dur, rng), "high", 5000, 2) * env_swell(dur, 4) * 0.35
    x = x + cy
    st = width(haas(x, 9), 1.2)
    st = reverb(st, 1.2, wet=0.18, seed=int(rng.integers(1e6)))[:n]
    st = compress(st, -16, 3, 0.01, 0.1, 2)
    return fade(st, 0.05, 0.01)


# ---------------- UI ----------------

def ui_blip(rng: np.random.Generator) -> np.ndarray:
    dur = 0.35
    f = midi_hz(int(rng.choice([79, 81, 83, 84, 86])))
    t = t_axis(dur)
    tone = np.sin(2 * np.pi * f * t) * env_ad(dur, 0.002, 0.05)
    tone += 0.4 * np.sin(2 * np.pi * f * 2.01 * t) * env_ad(dur, 0.001, 0.025)
    tone += 0.25 * np.sin(2 * np.pi * f * 1.5 * t + 1) * env_ad(dur, 0.03, 0.04) * (t > 0.03)
    st = reverb(haas(tone.astype(np.float32), 5), 0.5, wet=_u(rng, 0.12, 0.22))
    return trim_silence(fade(st, 0, 0.05), -60)


def ticker_tick(rng: np.random.Generator) -> np.ndarray:
    dur = 0.06
    c = filt(noise(dur, rng), "band", (_u(rng, 2500, 3500), _u(rng, 6000, 9000)), 2) * env_ad(dur, 0.0005, 0.006)
    t = t_axis(dur)
    c += 0.3 * np.sin(2 * np.pi * _u(rng, 1800, 2600) * t) * env_ad(dur, 0.0005, 0.01)
    return fade(stereo(c.astype(np.float32)), 0, 0.01)


def breaking_alert(rng: np.random.Generator) -> np.ndarray:
    """Urgent: impact, then pulsing two-note synth stabs over a tension drone, then a second hit."""
    dur = _u(rng, 2.4, 3.0)
    bpm = _u(rng, 132, 150)
    step = 60 / bpm / 4
    root = int(rng.integers(50, 56))
    pattern = [0, 0, 12, 0, 1, 0, 12, 1, 0, 0, 12, 0, 1, 13, 12, 7]  # semitone offsets: minor 2nd tension
    x = np.zeros((int((dur + 2) * SR), 2), np.float32)
    for i, off in enumerate(pattern):
        at = 0.15 + i * step
        if at > dur - 0.6:
            break
        f = midi_hz(root + off)
        s = (saw(f, step * 0.9, rng) + 0.5 * saw(f * 1.005, step * 0.9, rng)) * env_ad(step * 0.9, 0.002, step * 0.35)
        s = filt(s, "low", 3500, 2)
        x = mix_at(x, pan(s, 0.35 * (-1) ** i), at, 0.45)
    drone = (saw(midi_hz(root - 12), dur, rng) + saw(midi_hz(root - 11) * 1.003, dur, rng)) * 0.18
    drone = filt(drone, "low", 900, 2) * env_swell(dur, 1.2)
    x = mix_at(x, haas(drone, 11), 0.0)
    x = mix_at(x, impact(rng, 0.9), 0.0, 0.9)
    x = mix_at(x, impact(rng, 1.1), dur - 0.55, 1.0)
    x = compress(x, -14, 3, 0.003, 0.1, 2)
    return fade(pad_to(x, int((dur + 0.7) * SR)), 0, 0.6)


def sting_layer(rng: np.random.Generator) -> np.ndarray:
    """Whoosh into hit: used under music stings to make transitions land."""
    w = whoosh(rng)
    h = impact(rng, 0.7)
    lead = len(w) / SR * _u(rng, 0.55, 0.7)
    return mix_at(w, h * 0.8, lead)


DESIGNS = {
    "hit": lambda r: impact(r, _u(r, 0.8, 1.2)),
    "slam": boom_slam,
    "whoosh": whoosh,
    "riser": riser,
    "ui_blip": ui_blip,
    "ticker_tick": ticker_tick,
    "breaking_alert": breaking_alert,
    "sting_layer": sting_layer,
}


def make(kind: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return DESIGNS[kind](rng)
