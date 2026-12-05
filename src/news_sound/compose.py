"""Original guide tracks used as melody/chroma conditioning for MusicGen-melody.

These are not meant to be heard. They fix harmony and timing (chord changes, the slam
moment, the loop length) so generated music lines up with the DSP layers. All motifs
here are written for this project (D minor, a rising-fourth figure); none is taken
from an existing broadcast theme.
"""
from __future__ import annotations

import numpy as np

MG_SR = 32000

# (start_s, dur_s, midi)
THEME_MELODY = [
    (0.00, 0.50, 62), (0.50, 0.25, 57), (0.75, 0.25, 62), (1.00, 1.00, 65),
    (2.00, 0.50, 64), (2.50, 0.25, 62), (2.75, 0.25, 60), (3.00, 1.00, 62),
    (4.00, 0.50, 65), (4.50, 0.25, 64), (4.75, 0.25, 65), (5.00, 0.50, 67),
    (5.50, 0.75, 69), (6.25, 0.25, 68), (6.50, 0.50, 69),
    (7.00, 3.50, 74),
]
THEME_CHORDS = [  # (start, dur, root midi, quality)
    (0.0, 2.0, 50, "m"), (2.0, 2.0, 46, "M"), (4.0, 1.5, 43, "m"),
    (5.5, 0.75, 45, "sus4"), (6.25, 0.75, 45, "M"), (7.0, 3.5, 50, "m9"),
]
SLAM_S = 7.0
THEME_DUR = 10.5

OUTRO_MELODY = [
    (0.0, 0.5, 62), (0.5, 0.25, 57), (0.75, 0.25, 62), (1.0, 1.0, 65),
    (2.0, 1.0, 67), (3.0, 1.0, 69), (4.0, 3.5, 74),
]
OUTRO_CHORDS = [(0.0, 2.0, 46, "M"), (2.0, 2.0, 48, "M"), (4.0, 4.0, 50, "m9")]
OUTRO_DUR = 8.0

STING_MELODIES = [
    [(0.0, 0.25, 62), (0.25, 0.25, 57), (0.5, 0.25, 62), (0.75, 1.5, 65)],
    [(0.0, 0.25, 69), (0.25, 0.25, 67), (0.5, 1.75, 62)],
    [(0.0, 0.5, 57), (0.5, 1.75, 62)],
    [(0.0, 0.25, 65), (0.25, 0.25, 64), (0.5, 0.25, 62), (0.75, 1.5, 69)],
]
STING_CHORDS = [
    [(0.0, 0.75, 46, "M"), (0.75, 1.5, 50, "m")],
    [(0.0, 0.5, 45, "M"), (0.5, 1.75, 50, "m9")],
    [(0.0, 0.5, 45, "sus4"), (0.5, 1.75, 50, "m")],
    [(0.0, 0.75, 43, "m"), (0.75, 1.5, 45, "M")],
]
STING_DUR = 2.4

BED_BPM = 120
BED_BAR = 60 / BED_BPM * 4  # 2.0 s
BED_CHORDS_CYCLE = [(50, "m"), (50, "m"), (46, "M"), (48, "M")]  # 4 bars = 8 s
BED_DUR = 30.0

QUAL = {"m": [0, 3, 7], "M": [0, 4, 7], "sus4": [0, 5, 7], "m9": [0, 3, 7, 14]}


def _tone(f: float, n: int) -> np.ndarray:
    t = np.arange(n) / MG_SR
    x = sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3))
    env = np.minimum(1, t / 0.01) * np.minimum(1, (n / MG_SR - t) / 0.02)
    return (x * env).astype(np.float32)


def _hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def render(melody, chords, dur: float, mel_gain: float = 1.0, chord_gain: float = 0.35) -> np.ndarray:
    out = np.zeros(int(dur * MG_SR), np.float32)

    def add(start, d, f, g):
        i, n = int(start * MG_SR), int(d * MG_SR)
        seg = _tone(f, n) * g
        out[i:i + len(seg)] += seg[: len(out) - i]

    for s, d, m in melody:
        add(s, d, _hz(m), mel_gain)
    for s, d, root, q in chords:
        for iv in QUAL[q]:
            add(s, d, _hz(root + iv), chord_gain)
    return out / (np.abs(out).max() + 1e-9) * 0.8


def theme_guide() -> np.ndarray:
    return render(THEME_MELODY, THEME_CHORDS, THEME_DUR)


def outro_guide() -> np.ndarray:
    return render(OUTRO_MELODY, OUTRO_CHORDS, OUTRO_DUR)


def sting_guide(i: int) -> np.ndarray:
    return render(STING_MELODIES[i % 4], STING_CHORDS[i % 4], STING_DUR)


def bed_guide() -> np.ndarray:
    """Pulsing 8th-note root bass over the 4-bar cycle; no lead melody (it sits under speech)."""
    chords, bass = [], []
    t, i = 0.0, 0
    eighth = BED_BAR / 8
    while t < BED_DUR:
        root, q = BED_CHORDS_CYCLE[i % 4]
        chords.append((t, BED_BAR, root, q))
        for k in range(8):
            bass.append((t + k * eighth, eighth * 0.8, root - 12 + (12 if k % 4 == 3 else 0)))
        t += BED_BAR
        i += 1
    return render(bass, chords, BED_DUR, mel_gain=1.0, chord_gain=0.3)


HIT_DUR = 2.0


def hit_guide(i: int) -> np.ndarray:
    """One chord stab at t=0 then silence: asks MusicGen-melody for a single orchestral hit."""
    roots = [(50, "m"), (46, "M"), (45, "M"), (43, "m")]
    root, q = roots[i % 4]
    return render([(0.0, 0.35, root + 12)], [(0.0, 0.35, root, q)], HIT_DUR)
