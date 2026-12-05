"""Automatic candidate scoring: CLAP text-audio similarity plus technical checks.

CLAP is a screen, not a verdict: it reliably separates "orchestral hit" from "noise
burst" and catches broken generations, but its fine ordering between two decent
candidates is roughly a coin flip. Technical penalties (clipping, silence, length)
are hard numbers. If CLAP weights are missing, scoring degrades to technical checks only.
"""
from __future__ import annotations

import os
import sys

import numpy as np

from .dsp import SR, mono, stereo

NEGATIVE = [
    "low quality distorted noisy amateur recording",
    "a person speaking",
    "silence",
]


class Scorer:
    def __init__(self, path: str | None):
        self.ok = False
        self._text_cache: dict[str, np.ndarray] = {}
        if not path or not os.path.isdir(path):
            print("news-sound: CLAP weights missing; scoring on technical checks only", file=sys.stderr)
            return
        try:
            import torch
            from transformers import ClapModel, ClapProcessor
            torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
            self.torch = torch
            self.model = ClapModel.from_pretrained(path).eval()
            self.proc = ClapProcessor.from_pretrained(path)
            self.ok = True
        except Exception as e:  # degrade, never fail the build over scoring
            print(f"news-sound: CLAP unavailable ({e}); technical checks only", file=sys.stderr)

    def _text(self, texts: list[str]) -> np.ndarray:
        miss = [t for t in texts if t not in self._text_cache]
        if miss:
            inp = self.proc(text=miss, return_tensors="pt", padding=True)
            with self.torch.inference_mode():
                e = self.model.get_text_features(**inp)
            e = getattr(e, "pooler_output", e)
            e = e / e.norm(dim=-1, keepdim=True)
            for t, v in zip(miss, e.numpy()):
                self._text_cache[t] = v
        return np.stack([self._text_cache[t] for t in texts])

    def audio_emb(self, x: np.ndarray) -> np.ndarray:
        m = mono(x).astype(np.float32)
        # CLAP's feature extractor picks random crops of clips over 10 s; seed it so a
        # re-score of the same audio gives the same number (it drifted ~0.01 otherwise).
        np.random.seed(0)
        inp = self.proc(audio=[m], sampling_rate=SR, return_tensors="pt")
        with self.torch.inference_mode():
            e = self.model.get_audio_features(**inp)
        e = getattr(e, "pooler_output", e)
        e = e / e.norm(dim=-1, keepdim=True)
        return e.numpy()[0]

    def clap(self, x: np.ndarray, prompt: str) -> dict:
        if not self.ok:
            return {"clap": None, "clap_neg": None, "emb": None}
        a = self.audio_emb(x)
        pos = float((self._text([prompt]) @ a)[0])
        neg = float((self._text(NEGATIVE) @ a).max())
        return {"clap": round(pos, 4), "clap_neg": round(neg, 4), "emb": a}


def technical(x: np.ndarray) -> dict:
    xs = stereo(x)
    a = np.abs(xs)
    clip = float((a >= 0.999).mean())
    frame = int(0.05 * SR)
    n = len(xs) // frame
    rms = np.sqrt((mono(xs)[: n * frame].reshape(n, frame) ** 2).mean(axis=1)) if n else np.array([0.0])
    silent = float((20 * np.log10(rms + 1e-9) < -55).mean())
    corr = float(np.corrcoef(xs[:, 0], xs[:, 1])[0, 1]) if xs[:, 0].std() > 0 and xs[:, 1].std() > 0 else 1.0
    return {"clip_frac": round(clip, 6), "silent_frac": round(silent, 3), "lr_corr": round(corr, 3)}


def total(clap_res: dict, tech: dict, silent_ok: float = 0.15) -> float:
    s = 0.0
    if clap_res.get("clap") is not None:
        s += clap_res["clap"] - 0.5 * max(0.0, clap_res["clap_neg"])
    s -= 50 * tech["clip_frac"]
    s -= 0.5 * max(0.0, tech["silent_frac"] - silent_ok)
    return round(s, 4)


def pick_diverse(cands: list[dict], k: int, max_sim: float = 0.97) -> list[dict]:
    """Best-first, skipping candidates whose CLAP embedding nearly duplicates a kept one."""
    ranked = sorted(cands, key=lambda c: c["score"], reverse=True)
    kept: list[dict] = []
    for c in ranked:
        if len(kept) == k:
            break
        e = c.get("emb")
        if e is not None and any(float(e @ k_["emb"]) > max_sim for k_ in kept if k_.get("emb") is not None):
            continue
        kept.append(c)
    for c in ranked:  # top up if diversity filter was too strict
        if len(kept) == k:
            break
        if c not in kept:
            kept.append(c)
    return kept
