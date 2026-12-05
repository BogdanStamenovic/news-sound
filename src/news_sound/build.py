"""Generate -> score -> keep, for every item in the kit, then master and write the manifest."""
from __future__ import annotations

import json
import os
import shutil
import sys
import time

import numpy as np
import soundfile as sf

from . import compose, sfx
from .dsp import (
    SR, compress, db, fade, filt, mix_at, normalize_peak, pad_to, resample, stereo, width,
)
from .master import master, measure
from .score import Scorer, pick_diverse, technical, total

MG_LICENSE = "MusicGen stereo-melody 1.5B (facebook/musicgen-stereo-melody, weights CC-BY-NC-4.0: private/non-commercial use only)"
DSP_LICENSE = "procedural DSP synthesis in news-sound (MIT); no samples"

PROMPTS = {
    "theme": "epic cinematic broadcast news opening theme, powerful orchestral brass, timpani hits, driving synth pulse, staccato strings, big dramatic intro",
    "outro": "cinematic news program closing theme, orchestral brass and strings over a synth pulse, resolving final chord",
    "sting": "short dramatic news transition sting, orchestral brass hit with timpani and synth swell",
    "hit": "one single massive cinematic orchestral hit, brass stab with timpani and taiko boom, then silence",
    "bed": "news broadcast background underscore, steady driving synth pulse, ticking hi-hats, low strings, minimal, serious, no melody",
}
CLAP_TARGET = {
    "theme": "epic orchestral news intro theme with brass and a big impact",
    "outro": "orchestral news theme ending with a final chord",
    "sting": "short orchestral news transition sting",
    "bed": "steady pulsing background music for a news broadcast",
    "hit": "a powerful cinematic impact boom",
    "whoosh": "a fast whoosh swoosh sound effect",
    "riser": "a rising tension riser sound effect building up",
    "ui_blip": "a short clean user interface blip notification sound",
    "ticker_tick": "a soft short click tick",
    "breaking_alert": "urgent breaking news alert sound with pulsing synth and impacts",
    "slam": "a huge cinematic logo slam impact",
}
GUIDANCE = 3.5


class Build:
    def __init__(self, out: str, work: str, n: int, gpu: bool, log=print):
        self.out, self.work, self.n, self.gpu, self.log = out, work, n, gpu, log
        os.makedirs(out, exist_ok=True)
        os.makedirs(os.path.join(work, "raw"), exist_ok=True)
        os.makedirs(os.path.join(work, "cand"), exist_ok=True)
        from .gpu import CLAP
        self.scorer = Scorer(CLAP)
        self.manifest: list[dict] = []
        self.report: dict = {}
        # Off by default: aligning MusicGen's strongest onset to t=0 scored lower on CLAP
        # (best hybrid hit 0.155 aligned vs 0.183 unaligned, 8 candidates each, 2026-12-05).
        self.align_stabs = os.environ.get("NEWS_SOUND_ALIGN_STABS", "0") == "1"
        mp = os.path.join(out, "manifest.json")
        if os.path.exists(mp):  # partial rebuilds keep the other entries
            self.manifest = json.load(open(mp))

    # ---------- helpers ----------
    def _score(self, x, kind, extra_tech_ok=0.15):
        c = self.scorer.clap(x, CLAP_TARGET[kind])
        t = technical(x)
        return {"score": total(c, t, extra_tech_ok), "clap": c["clap"], "clap_neg": c["clap_neg"], "emb": c["emb"], **t}

    def _write(self, name, x, kind, loud_kind, source, marks=None, scores=None):
        y = master(x, loud_kind)
        path = os.path.join(self.out, f"{name}.wav")
        sf.write(path, y, SR, subtype="PCM_24")
        m = measure(y)
        entry = {
            "name": name, "path": path, "duration_s": m["duration_s"], "kind": kind,
            "marks": marks or {}, "source": source,
            "loudness": {"target": loud_kind_target(loud_kind), "lufs_i": m["lufs_i"], "true_peak_dbfs": m["true_peak_dbfs"]},
        }
        if scores:
            entry["selection"] = scores
        self.manifest = [e for e in self.manifest if e["name"] != name] + [entry]
        self.log(f"  wrote {name}: {m['duration_s']}s, {m['lufs_i']} LUFS, TP {m['true_peak_dbfs']} dBFS")
        return entry

    def _raw(self, key: str, jobs: list[dict]) -> list[np.ndarray]:
        """MusicGen jobs with an on-disk cache in work/raw (32 kHz stereo)."""
        res: list[np.ndarray | None] = []
        todo = []
        for j in jobs:
            p = os.path.join(self.work, "raw", f"{key}_{j['tag']}_s{j['seed']}.wav")
            j["path"] = p
            if os.path.exists(p):
                res.append(sf.read(p, dtype="float32")[0])
            else:
                res.append(None)
                todo.append(j)
        if todo:
            if not self.gpu:
                raise SystemExit(f"news-sound: {len(todo)} {key} generations missing and --no-gpu given")
            t0 = time.time()
            from .gpu import musicgen_batch
            outs = musicgen_batch(todo)
            for j, a in zip(todo, outs):
                sf.write(j["path"], a, 32000)
            self.log(f"  musicgen {key}: {len(todo)} clips in {time.time() - t0:.0f}s")
            it = iter(outs)
            res = [r if r is not None else next(it) for r in res]
        return [stereo(r) for r in res]

    def _sfx_pool(self, design, count, base_seed):
        cands = []
        for i in range(count):
            seed = base_seed + i
            x = sfx.make(design, seed)
            sc = self._score(normalize_peak(x, -3), design if design in CLAP_TARGET else "hit", 0.6)
            cands.append({"seed": seed, "x": x, **sc})
        return cands

    @staticmethod
    def _sel(c, rank):
        return {k: (None if c.get(k) is None else c[k]) for k in ("score", "clap", "clap_neg", "clip_frac", "silent_frac", "lr_corr", "slam_contrast_lu") if k in c} | {"rank": rank, "seed": c.get("seed")}

    def _keep(self, item, cands, k):
        kept = pick_diverse(cands, k)
        self.report[item] = {
            "candidates": len(cands),
            "scores": sorted([c["score"] for c in cands], reverse=True),
            "kept_seeds": [c.get("seed") for c in kept],
        }
        self.log(f"  {item}: {len(cands)} candidates, scores {self.report[item]['scores'][:6]}, kept {self.report[item]['kept_seeds']}")
        return kept

    # ---------- SFX ----------
    def sfx_items(self):
        self.log("SFX (procedural, CPU)")
        pool = self._sfx_pool("hit", self.n * 2, 1000)
        for c in pool:
            c["src"] = DSP_LICENSE + "; layered sub-drop/click/body/metal ring/room"
        hyb = self._hybrid_hits()
        pool += hyb
        for i, c in enumerate(self._keep("hit", pool, 3)):
            self._write(f"hit_{i + 1}", c["x"], "hit", "sfx", c["src"], scores=self._sel(c, i + 1) | {"generator": c.get("gen", "dsp")})
        for i, c in enumerate(self._keep("whoosh", self._sfx_pool("whoosh", self.n * 3, 2000), 5)):
            self._write(f"whoosh_{i + 1}", c["x"], "whoosh", "sfx", DSP_LICENSE + "; swept band-pass noise, doppler tone, pan", scores=self._sel(c, i + 1))
        for i, c in enumerate(self._keep("riser", self._sfx_pool("riser", self.n * 2, 3000), 2)):
            self._write(f"riser_{i + 1}", c["x"], "riser", "sfx", DSP_LICENSE + "; noise sweep, rising saw cluster, accelerating tremolo, reverse cymbal", scores=self._sel(c, i + 1))
        hyb.sort(key=lambda c: c["score"], reverse=True)
        for off, name in enumerate(["ui_blip", "ticker_tick", "breaking_alert"]):
            pool = self._sfx_pool(name, self.n * 2, 4000 + 100 * off)
            for c in pool:
                c["src"], c["gen"] = DSP_LICENSE, "dsp"
            if name == "breaking_alert" and hyb:
                # same designs with an orchestral stab on the downbeat; CLAP decides which wins
                for k, c in enumerate(list(pool)):
                    x = mix_at(normalize_peak(c["x"], -3), normalize_peak(hyb[k % min(3, len(hyb))]["x"], -5), 0.0)
                    pool.append({"seed": c["seed"], "x": x, "gen": "dsp+musicgen-stab",
                                 "src": DSP_LICENSE + "; plus a hybrid orchestral stab on the downbeat (" + MG_LICENSE + ")",
                                 **self._score(normalize_peak(x, -3), name, 0.6)})
            c = self._keep(name, pool, 1)[0]
            x = c["x"] * (db(-12) if name == "ticker_tick" else 1)
            self._write(name, x, name, "sfx", c["src"], scores=self._sel(c, 1) | {"generator": c["gen"]})
        # ticker is meant to be subtle: re-master at a lower peak than the other SFX
        e = next(e for e in self.manifest if e["name"] == "ticker_tick")
        y, _ = sf.read(e["path"], dtype="float32")
        y = normalize_peak(y, -15)
        sf.write(e["path"], y, SR, subtype="PCM_24")
        m = measure(y)
        e["loudness"] = {"target": "peak -15 dBFS (subtle, deliberately below the -3 dBFS SFX target)", "lufs_i": m["lufs_i"], "true_peak_dbfs": m["true_peak_dbfs"]}

    def _hybrid_hits(self) -> list[dict]:
        """MusicGen orchestral stab + DSP sub/transient. Skipped (DSP only) without a GPU or cache."""
        jobs = [{"tag": f"g{i % 4}", "prompt": PROMPTS["hit"], "guide": compose.hit_guide(i % 4), "dur": compose.HIT_DUR, "seed": 61 + i // 4} for i in range(self.n)]
        try:
            raws = self._raw("hit", jobs)
        except SystemExit as e:
            self.log(f"  hybrid hits skipped: {e}")
            return []
        out = []
        for j, r in zip(jobs, raws):
            rng = np.random.default_rng(j["seed"] * 7 + int(j["tag"][1]))
            mus = resample(r, 32000)
            # MusicGen rarely puts its loudest stab at t=0 (measured peaks at 0.8-1.9 s);
            # optionally cut at the strongest onset and put that on the downbeat.
            if self.align_stabs:
                mus = mus[max(0, strongest_onset(mus) - int(0.01 * SR)):]
                mus = pad_to(mus, int(compose.HIT_DUR * SR))
            # keep the stab, kill whatever MusicGen continued with after it
            mus = mus * gain_curve(len(mus), [(0, 0), (0.6, 0), (1.6, -40), (2.0, -60)])[:, None]
            d = sfx.impact(rng, 0.9)
            x = mix_at(normalize_peak(mus, -3), normalize_peak(d, -6), 0.0)
            x = fade(pad_to(compress(x, -12, 3, 0.002, 0.12, 2), int(2.6 * SR)), 0, 0.4)
            sc = self._score(normalize_peak(x, -3), "hit", 0.6)
            out.append({"seed": j["seed"] * 10 + int(j["tag"][1]), "x": x, "gen": "musicgen+dsp",
                        "src": MG_LICENSE + "; orchestral stab from an original chord guide, layered with a DSP sub/transient", **sc})
        return out

    # ---------- music ----------
    def theme(self):
        self.log("open_theme (MusicGen + DSP slam)")
        g = compose.theme_guide()
        raws = self._raw("theme", [{"tag": "v1", "prompt": PROMPTS["theme"], "guide": g, "dur": compose.THEME_DUR, "seed": s, "guidance": GUIDANCE} for s in range(11, 11 + self.n)])
        slam_pool = self._keep("slam", self._sfx_pool("slam", 6, 5000), 1)[0]["x"]
        hyb = sorted(self._hybrid_hits(), key=lambda c: c["score"], reverse=True)
        if hyb:  # orchestral stab on top of the DSP boom: the hybrid won the hit head-to-head
            slam_pool = mix_at(normalize_peak(slam_pool, -1), normalize_peak(hyb[0]["x"], -2), 0.0)
        cold = hyb[1]["x"] if len(hyb) > 1 else None
        cands = []
        for i, r in enumerate(raws):
            seed = 11 + i
            rng = np.random.default_rng(seed)
            mus = master(pad_to(resample(r, 32000), int(compose.THEME_DUR * SR)), "theme") * db(-7)
            # Arc: build ramp -> 0.2 s pre-slam gap -> slam with the band back louder.
            x = mus * gain_curve(len(mus), [(0.0, -4), (6.75, 0), (6.82, -24), (7.0, -24), (7.02, 2), (10.5, 2)])[:, None]
            x = mix_at(x, normalize_peak(cold if cold is not None else sfx.impact(rng, 1.0), -1.5), 0.0)
            rz = sfx.riser(rng, 2.6)
            x = mix_at(x, normalize_peak(rz, -7), compose.SLAM_S - len(rz) / SR)
            x = mix_at(x, normalize_peak(slam_pool, 0), compose.SLAM_S - 0.004)
            x = pad_to(x, int(compose.THEME_DUR * SR))
            x = fade(compress(x, -10, 2.0, 0.01, 0.25), 0.0, 1.6)
            sc = self._score(x, "theme")
            sc["slam_contrast_lu"] = contrast(x, compose.SLAM_S)
            sc["score"] = round(sc["score"] + 0.01 * min(sc["slam_contrast_lu"], 8), 4)
            cands.append({"seed": seed, "x": x, **sc})
        c = self._keep("open_theme", cands, 1)[0]
        self._write("open_theme", c["x"], "theme", "theme", MG_LICENSE + "; conditioned on an original D-minor guide (compose.py); cold-open hit and logo slam are MusicGen orchestral stabs layered with DSP boom; DSP riser into the slam",
                    marks={"slam_s": compose.SLAM_S}, scores=self._sel(c, 1))

    def outro(self):
        self.log("outro_theme")
        g = compose.outro_guide()
        raws = self._raw("outro", [{"tag": "v1", "prompt": PROMPTS["outro"], "guide": g, "dur": compose.OUTRO_DUR, "seed": s, "guidance": GUIDANCE} for s in range(21, 21 + self.n)])
        hyb = sorted(self._hybrid_hits(), key=lambda c: c["score"], reverse=True)
        cands = []
        for i, r in enumerate(raws):
            seed = 21 + i
            rng = np.random.default_rng(seed)
            x = master(pad_to(resample(r, 32000), int(compose.OUTRO_DUR * SR)), "theme") * db(-7)
            x = x * gain_curve(len(x), [(0.0, -2), (3.85, 0), (3.92, -18), (4.0, -18), (4.02, 2), (8.0, 2)])[:, None]
            fh = sfx.impact(rng, 1.1)
            if hyb:
                fh = mix_at(normalize_peak(fh, -2), normalize_peak(hyb[0]["x"], -1), 0.0)
            x = mix_at(x, normalize_peak(fh, -1), 4.0)
            w = sfx.whoosh(rng)
            x = mix_at(x, normalize_peak(w, -9), 4.0 - len(w) / SR * 0.6)
            x = pad_to(x, int(compose.OUTRO_DUR * SR))
            x = fade(compress(x, -10, 2.0, 0.01, 0.25), 0.0, 2.2)
            sc = self._score(x, "outro")
            cands.append({"seed": seed, "x": x, **sc})
        c = self._keep("outro_theme", cands, 1)[0]
        self._write("outro_theme", c["x"], "theme", "theme", MG_LICENSE + "; original guide; DSP whoosh and a hybrid (MusicGen stab + DSP boom) final hit at 4.0 s",
                    marks={"final_hit_s": 4.0}, scores=self._sel(c, 1))

    def stings(self):
        self.log("segment stings")
        jobs = []
        per = max(2, self.n // 2)
        for gi in range(4):
            for s in range(per):
                jobs.append({"tag": f"g{gi}", "prompt": PROMPTS["sting"], "guide": compose.sting_guide(gi), "dur": compose.STING_DUR, "seed": 31 + s, "guidance": GUIDANCE, "gi": gi})
        raws = self._raw("sting", jobs)
        hyb = sorted(self._hybrid_hits(), key=lambda c: c["score"], reverse=True)
        best_per_guide = []
        for gi in range(4):
            cands = []
            for j, r in zip(jobs, raws):
                if j["gi"] != gi:
                    continue
                rng = np.random.default_rng(j["seed"] * 10 + gi)
                mus = master(pad_to(resample(r, 32000), int(compose.STING_DUR * SR)), "theme") * db(-3)
                w = sfx.whoosh(rng)
                lead = len(w) / SR * 0.6
                x = mix_at(normalize_peak(w, -9), mus, lead)
                h = hyb[(gi + j["seed"]) % len(hyb)]["x"] if hyb else sfx.impact(rng, 0.7)
                x = mix_at(x, normalize_peak(h, -6), lead)
                x = pad_to(x, int(min(3.0, lead + compose.STING_DUR) * SR))
                x = fade(compress(x, -12, 2.5, 0.005, 0.15), 0.0, 0.6)
                sc = self._score(x, "sting")
                cands.append({"seed": j["seed"], "x": x, "lead": lead, **sc})
            best_per_guide.append(self._keep(f"segment_sting_{gi + 1}", cands, 1)[0])
        for i, c in enumerate(best_per_guide):
            self._write(f"segment_sting_{i + 1}", c["x"], "sting", "theme",
                        MG_LICENSE + f"; original sting guide {i + 1}; DSP whoosh lead-in and a hybrid hit",
                        marks={"hit_s": round(c["lead"], 3)}, scores=self._sel(c, 1))

    def bed(self):
        self.log("bed_loop")
        g = compose.bed_guide()
        raws = self._raw("bed", [{"tag": "v1", "prompt": PROMPTS["bed"], "guide": g, "dur": compose.BED_DUR, "seed": s, "guidance": 3.0} for s in range(41, 41 + max(2, self.n - 1))])
        cands = []
        for i, r in enumerate(raws):
            y = resample(r, 32000)
            unit, info = make_loop(y)
            if unit is None:
                continue
            reps = max(1, int(np.ceil(80 / (len(unit) / SR))))
            x = np.concatenate([unit] * reps)
            # carve 1-4 kHz a little so speech sits on top
            x = x - 0.3 * filt(x, "band", (1000, 4000), 2)
            sc = self._score(unit, "bed", 0.05)
            sc["score"] = round(sc["score"] + 0.2 * info["loop_corr"], 4)
            cands.append({"seed": 41 + i, "x": x, "info": info, "reps": reps, **sc})
        c = self._keep("bed_loop", cands, 1)[0]
        n = len(c["x"]) / SR
        sel = self._sel(c, 1) | {"loop_corr": c["info"]["loop_corr"], "loop_unit_s": c["info"]["unit_s"], "repeats": c["reps"]}
        self._write("bed_loop", c["x"], "bed", "bed",
                    MG_LICENSE + f"; original 120 BPM D-minor pulse guide; {c['info']['unit_s']:.2f}s loop cut at the best-correlating bar boundary with a {LOOP_XFADE}s baked crossfade, tiled x{c['reps']}; 1-4 kHz carved -3 dB for voice",
                    marks={"loop_start_s": 0.0, "loop_end_s": round(n, 4)}, scores=sel)

    def finish(self):
        order = ["open_theme", "bed_loop"] + [f"segment_sting_{i}" for i in range(1, 5)]
        self.manifest.sort(key=lambda e: (order.index(e["name"]) if e["name"] in order else 99, e["name"]))
        for e in self.manifest:
            e.get("selection", {}).pop("emb", None)
        json.dump(self.manifest, open(os.path.join(self.out, "manifest.json"), "w"), indent=2, default=_jsonable)
        json.dump(self.report, open(os.path.join(self.work, "selection_report.json"), "w"), indent=2, default=_jsonable)
        total_mb = sum(os.path.getsize(e["path"]) for e in self.manifest) / 1e6
        self.log(f"kit: {len(self.manifest)} files, {total_mb:.1f} MB in {self.out}")


LOOP_XFADE = 0.25


def strongest_onset(x: np.ndarray, hop_s: float = 0.005) -> int:
    """Sample index of the largest short-term energy jump (dB per 20 ms) in a clip."""
    m = np.abs(x).max(axis=1) if x.ndim == 2 else np.abs(x)
    h = int(hop_s * SR)
    n = len(m) // h
    e = 20 * np.log10(m[: n * h].reshape(n, h).max(axis=1) + 1e-6)
    rise = e[4:] - e[:-4]
    return int((np.argmax(rise) + 4) * h - 2 * h)


def gain_curve(n: int, points: list[tuple[float, float]]) -> np.ndarray:
    """Piecewise-linear gain in dB over (time_s, dB) points, returned as linear gain."""
    t = np.arange(n) / SR
    ts, ds = zip(*points)
    return (10 ** (np.interp(t, ts, ds) / 20)).astype(np.float32)


def contrast(x: np.ndarray, hit_s: float) -> float:
    """Loudness jump at the hit: RMS dB of [hit, hit+0.4] minus [hit-1.5, hit-0.3]."""
    m = x.mean(axis=1) if x.ndim == 2 else x
    def r(a, b):
        seg = m[int(a * SR):int(b * SR)]
        return 10 * np.log10((seg ** 2).mean() + 1e-12)
    return round(float(r(hit_s, hit_s + 0.4) - r(hit_s - 1.5, hit_s - 0.3)), 2)


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return None
    raise TypeError(type(o))


def loud_kind_target(k):
    from .master import TARGETS
    mode, v = TARGETS[k]
    return f"{v} LUFS" if mode == "lufs" else f"peak {v} dBFS"


def estimate_tempo(m: np.ndarray, lo: float = 70, hi: float = 170) -> float:
    """Onset-envelope autocorrelation tempo (numpy only; librosa's numba beat tracker hung
    for minutes on a loaded box, so it is not used here)."""
    hop = SR // 100
    n = len(m) // hop
    e = np.sqrt((m[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    onset = np.maximum(np.diff(np.log(e + 1e-6)), 0)
    onset -= onset.mean()
    ac = np.correlate(onset, onset, mode="full")[len(onset) - 1:]
    # Comb over beat multiples (a 3-eighth accent pattern otherwise wins as "80 BPM"),
    # weighted by a one-octave log-normal prior centred on 120 BPM, as beat trackers do.
    best_t, best_v = 120.0, -np.inf
    for lag in range(int(6000 / hi), int(6000 / lo) + 1):
        ks = [k * lag for k in (1, 2, 3, 4) if k * lag < len(ac)]
        t = 6000.0 / lag
        v = np.mean(ac[ks]) * np.exp(-0.5 * np.log2(t / 120) ** 2)
        if v > best_v:
            best_t, best_v = t, v
    return best_t


def make_loop(y: np.ndarray, target=(20.0, 27.0)):
    """Find a loop unit [a, a+L) where y[a+L:] best continues y[a:] (waveform xcorr), bake a crossfade."""
    m = y.mean(axis=1)
    tempo = estimate_tempo(m)
    bar = 4 * 60 / tempo
    nbars = max(1, int(round(np.mean(target) / bar)))
    L0 = nbars * bar
    X = int(LOOP_XFADE * SR)
    W = int(1.0 * SR)
    lo = filt(m, "low", 2000, 2)
    best = (-1.0, None, None)
    search = int(0.3 * SR)
    for a_s in np.arange(1.5, len(y) / SR - L0 - 1.5, 0.25):
        a = int(a_s * SR)
        seg = lo[a:a + W]
        b0 = a + int(L0 * SR) - search
        reg = lo[b0:b0 + W + 2 * search]
        if len(reg) < W + 2 * search:
            break
        from scipy.signal import fftconvolve
        xc = fftconvolve(reg, seg[::-1], mode="valid")
        cs = np.concatenate([[0.0], np.cumsum(reg.astype(np.float64) ** 2)])
        e_reg = np.sqrt(cs[W:] - cs[:-W]) * np.sqrt((seg ** 2).sum())  # sliding energy, O(n)
        nc = xc / (e_reg + 1e-9)
        k = int(np.argmax(nc))
        if nc[k] > best[0]:
            best = (float(nc[k]), a, b0 + k - a)
    corr, a, L = best
    if a is None or a + L + X > len(y):
        return None, {}
    s = y[a:a + L + X]
    unit = s[:L].copy()
    fin = np.sin(np.linspace(0, np.pi / 2, X)) ** 2
    unit[:X] = s[:X] * fin[:, None] + s[L:L + X] * (1 - fin)[:, None]
    # seamlessness check: sample jump at the wrap vs typical sample-to-sample step
    jump = float(np.abs(unit[0] - unit[-1]).max())
    typical = float(np.percentile(np.abs(np.diff(unit, axis=0)).max(axis=1), 99))
    return unit, {"loop_corr": round(corr, 4), "unit_s": round(L / SR, 4), "start_in_raw_s": round(a / SR, 3),
                  "tempo_bpm": round(float(tempo), 1), "wrap_jump_vs_p99_step": round(jump / (typical + 1e-9), 3)}
