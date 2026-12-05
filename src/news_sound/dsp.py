"""DSP primitives. All signals are float32 numpy arrays at SR; stereo is shape (n, 2)."""
from __future__ import annotations

import numpy as np
from scipy import signal

SR = 48000


def t_axis(dur: float) -> np.ndarray:
    return np.arange(int(dur * SR)) / SR


def stereo(x: np.ndarray) -> np.ndarray:
    return x if x.ndim == 2 else np.stack([x, x], axis=1)


def mono(x: np.ndarray) -> np.ndarray:
    return x if x.ndim == 1 else x.mean(axis=1)


def pad_to(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    pad = [(0, n - len(x))] + [(0, 0)] * (x.ndim - 1)
    return np.pad(x, pad)


def mix_at(dst: np.ndarray, src: np.ndarray, at_s: float, gain: float = 1.0) -> np.ndarray:
    """Add src into dst starting at at_s (grows dst if needed)."""
    dst, src = stereo(dst), stereo(src)
    i = int(at_s * SR)
    if i < 0:
        src, i = src[-i:], 0
    end = i + len(src)
    if end > len(dst):
        dst = pad_to(dst, end)
    dst = dst.copy()
    dst[i:end] += gain * src
    return dst


def db(x: float) -> float:
    return 10 ** (x / 20)


# ---------- sources ----------

def noise(dur: float, rng: np.random.Generator, color: str = "white") -> np.ndarray:
    n = int(dur * SR)
    w = rng.standard_normal(n).astype(np.float32)
    if color == "white":
        return w
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1]
    spec /= np.sqrt(f) if color == "pink" else f
    out = np.fft.irfft(spec, n)
    return (out / (np.abs(out).max() + 1e-9)).astype(np.float32)


def sweep_sine(f0: float, f1: float, dur: float, curve: str = "exp", phase: float = 0.0) -> np.ndarray:
    t = t_axis(dur)
    if curve == "exp":
        f = f0 * (f1 / f0) ** (t / dur)
    else:
        f = f0 + (f1 - f0) * t / dur
    return np.sin(2 * np.pi * np.cumsum(f) / SR + phase).astype(np.float32)


def saw(freq: np.ndarray | float, dur: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """Band-limited-ish saw via additive partials (cheap, for short sources)."""
    t = t_axis(dur)
    f = np.full_like(t, freq) if np.isscalar(freq) else freq
    ph = 2 * np.pi * np.cumsum(f) / SR
    if rng is not None:
        ph += rng.uniform(0, 2 * np.pi)
    out = np.zeros_like(t)
    fmax = float(np.max(f))
    for k in range(1, 40):
        if k * fmax > SR / 2.2:
            break
        out += np.sin(k * ph) / k
    return (out * 0.6).astype(np.float32)


def env_ad(dur: float, attack: float, decay_tau: float) -> np.ndarray:
    t = t_axis(dur)
    a = np.clip(t / max(attack, 1e-4), 0, 1)
    d = np.exp(-np.maximum(t - attack, 0) / decay_tau)
    return (a * d).astype(np.float32)


def env_swell(dur: float, power: float = 2.0) -> np.ndarray:
    t = t_axis(dur)
    return ((t / dur) ** power).astype(np.float32)


def fade(x: np.ndarray, fin: float = 0.0, fout: float = 0.0) -> np.ndarray:
    x = x.copy()
    n_in, n_out = int(fin * SR), int(fout * SR)
    if n_in:
        e = np.linspace(0, 1, n_in) ** 2
        x[:n_in] *= e if x.ndim == 1 else e[:, None]
    if n_out:
        e = np.linspace(1, 0, n_out) ** 2
        x[-n_out:] *= e if x.ndim == 1 else e[:, None]
    return x


# ---------- filters ----------

def _sos(kind: str, f, order: int = 4):
    nyq = SR / 2
    if isinstance(f, (tuple, list)):
        wn = [min(max(v / nyq, 1e-4), 0.999) for v in f]
    else:
        wn = min(max(f / nyq, 1e-4), 0.999)
    return signal.butter(order, wn, btype=kind, output="sos")


def filt(x: np.ndarray, kind: str, f, order: int = 4) -> np.ndarray:
    return signal.sosfilt(_sos(kind, f, order), x, axis=0).astype(np.float32)


def sweep_filter(x: np.ndarray, kind: str, f_curve: np.ndarray, q: float = 0.7, block: int = 256) -> np.ndarray:
    """Time-varying biquad (state-variable filter), f_curve per sample. kind: lp|bp|hp."""
    x1 = mono(x).astype(np.float64)
    n = len(x1)
    f_curve = np.broadcast_to(f_curve, (n,))
    out = np.zeros(n)
    low = band = 0.0
    damp = 1.0 / q
    for s in range(0, n, block):
        fc = float(np.clip(f_curve[s], 20, SR / 6))
        g = 2 * np.sin(np.pi * fc / SR)
        seg = x1[s:s + block]
        res = np.empty_like(seg)
        for i, v in enumerate(seg):
            low += g * band
            high = v - low - damp * band
            band += g * high
            res[i] = low if kind == "lp" else band if kind == "bp" else high
        out[s:s + block] = res
    return out.astype(np.float32)


def shelf_eq(x: np.ndarray, low_db: float = 0.0, high_db: float = 0.0, low_f: float = 150, high_f: float = 6000) -> np.ndarray:
    """Crude shelving EQ by parallel band split."""
    lo = filt(x, "low", low_f, 2)
    hi = filt(x, "high", high_f, 2)
    return (x + (db(low_db) - 1) * lo + (db(high_db) - 1) * hi).astype(np.float32)


# ---------- dynamics / colour ----------

def saturate(x: np.ndarray, drive: float = 2.0) -> np.ndarray:
    return (np.tanh(drive * x) / np.tanh(drive)).astype(np.float32)


def compress(x: np.ndarray, thresh_db: float = -18, ratio: float = 4, attack: float = 0.005, release: float = 0.12, makeup_db: float = 0.0) -> np.ndarray:
    xs = stereo(x)
    lvl = np.abs(xs).max(axis=1)
    a_c, r_c = np.exp(-1 / (attack * SR)), np.exp(-1 / (release * SR))
    # Envelope follower in blocks of 1 sample is slow in Python; use a decimated follower.
    hop = 32
    pk = lvl[: len(lvl) // hop * hop].reshape(-1, hop).max(axis=1)
    if len(lvl) % hop:
        pk = np.append(pk, lvl[len(pk) * hop:].max())
    env = np.empty_like(pk)
    e = 0.0
    a_h, r_h = a_c ** hop, r_c ** hop
    for i, v in enumerate(pk):
        e = a_h * e + (1 - a_h) * v if v > e else r_h * e + (1 - r_h) * v
        env[i] = e
    env = np.repeat(env, hop)[: len(lvl)]
    env_db = 20 * np.log10(env + 1e-9)
    over = np.maximum(env_db - thresh_db, 0)
    gain_db = -over * (1 - 1 / ratio) + makeup_db
    g = db(1) ** 0 * 10 ** (gain_db / 20)
    out = xs * g[:, None]
    return out.astype(np.float32) if x.ndim == 2 else out[:, 0].astype(np.float32)


def limiter(x: np.ndarray, ceiling_db: float = -1.0, lookahead: float = 0.005, release: float = 0.08) -> np.ndarray:
    """Look-ahead brickwall-ish limiter on 4x-oversampled peak estimate."""
    xs = stereo(x).astype(np.float64)
    ceil = db(ceiling_db)
    up = signal.resample_poly(xs, 4, 1, axis=0)
    pk = np.abs(up).max(axis=1).reshape(-1, 4).max(axis=1)[: len(xs)]
    pk = pad_to(pk, len(xs))
    need = np.minimum(1.0, ceil / np.maximum(pk, 1e-9))
    la = int(lookahead * SR)
    # min over lookahead window, then smooth release
    from scipy.ndimage import minimum_filter1d
    g = minimum_filter1d(need, size=2 * la + 1, origin=0)
    r = np.exp(-1 / (release * SR))
    out_g = np.empty_like(g)
    cur = 1.0
    for i in range(0, len(g), 64):
        tgt = g[i:i + 64].min()
        cur = tgt if tgt < cur else r ** 64 * cur + (1 - r ** 64) * tgt
        out_g[i:i + 64] = cur
    delayed = np.roll(xs, 0, axis=0)
    y = delayed * out_g[:, None]
    y = np.clip(y, -ceil, ceil)  # catches inter-block residue only
    return y.astype(np.float32)


def width(x: np.ndarray, amount: float = 1.3) -> np.ndarray:
    xs = stereo(x)
    m = (xs[:, 0] + xs[:, 1]) / 2
    s = (xs[:, 0] - xs[:, 1]) / 2 * amount
    return np.stack([m + s, m - s], axis=1).astype(np.float32)


def haas(x: np.ndarray, ms: float = 12.0) -> np.ndarray:
    m = mono(x)
    d = int(ms / 1000 * SR)
    r = np.concatenate([np.zeros(d, np.float32), m[:-d]]) if d else m
    return np.stack([m, r], axis=1)


def pan(x: np.ndarray, pos: np.ndarray | float) -> np.ndarray:
    """pos -1..1, constant power; pos can be a per-sample curve."""
    m = mono(x)
    p = (np.broadcast_to(pos, m.shape) + 1) * np.pi / 4
    return np.stack([m * np.cos(p), m * np.sin(p)], axis=1).astype(np.float32)


_IR_CACHE: dict = {}


def reverb_ir(seconds: float, damp_hz: float = 6000, seed: int = 7, predelay: float = 0.012) -> np.ndarray:
    key = (round(seconds, 3), round(damp_hz), seed, predelay)
    if key in _IR_CACHE:
        return _IR_CACHE[key]
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    decay = np.exp(-6.9 * t / seconds)  # -60 dB at `seconds`
    ir = rng.standard_normal((n, 2)) * decay[:, None]
    # darken the tail: blend a low-passed copy in over time
    dark = filt(ir, "low", damp_hz * 0.3, 2)
    mixc = np.clip(t / seconds * 1.5, 0, 1)[:, None]
    ir = ir * (1 - mixc) + dark * mixc
    ir = filt(ir, "high", 120, 2)
    ir = np.concatenate([np.zeros((int(predelay * SR), 2)), ir])
    ir /= np.sqrt((ir ** 2).sum(axis=0, keepdims=True)) + 1e-9
    _IR_CACHE[key] = ir.astype(np.float32)
    return _IR_CACHE[key]


def reverb(x: np.ndarray, seconds: float = 1.8, wet: float = 0.25, damp_hz: float = 6000, seed: int = 7) -> np.ndarray:
    xs = stereo(x)
    ir = reverb_ir(seconds, damp_hz, seed)
    tail_n = len(ir)
    padded = pad_to(xs, len(xs) + tail_n)
    wet_sig = np.stack([signal.fftconvolve(padded[:, c], ir[:, c])[: len(padded)] for c in range(2)], axis=1)
    return (padded * (1 - wet * 0.5) + wet_sig * wet).astype(np.float32)


def trim_silence(x: np.ndarray, thresh_db: float = -70) -> np.ndarray:
    a = np.abs(stereo(x)).max(axis=1)
    idx = np.where(a > db(thresh_db))[0]
    if not len(idx):
        return x
    return x[: idx[-1] + int(0.02 * SR)]


def normalize_peak(x: np.ndarray, peak_db: float = -3.0) -> np.ndarray:
    up = signal.resample_poly(stereo(x), 4, 1, axis=0)
    pk = np.abs(up).max()
    return (x * db(peak_db) / (pk + 1e-12)).astype(np.float32)


def resample(x: np.ndarray, sr_in: int, sr_out: int = SR) -> np.ndarray:
    from math import gcd
    g = gcd(sr_in, sr_out)
    return signal.resample_poly(x, sr_out // g, sr_in // g, axis=0).astype(np.float32)


def midi_hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)
