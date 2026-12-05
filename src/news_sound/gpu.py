"""MusicGen generation. Every GPU job holds the shared GPU lock and unloads the model after."""
from __future__ import annotations

import contextlib
import fcntl
import gc
import os
import sys
import time

import numpy as np

GPU_LOCK = os.environ.get("NEWS_SOUND_GPU_LOCK", "/tmp/morning-brief-gpu.lock")
MODELS = os.environ.get("NEWS_SOUND_MODELS", "/mnt/windows/hf/news-sound")
MUSICGEN = os.path.join(MODELS, "musicgen-stereo-melody")
CLAP = os.path.join(MODELS, "larger_clap_general")


@contextlib.contextmanager
def gpu_lock():
    t0 = time.time()
    with open(GPU_LOCK, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        waited = time.time() - t0
        if waited > 1:
            print(f"news-sound: waited {waited:.0f}s for the GPU lock", file=sys.stderr)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def musicgen_batch(jobs: list[dict]) -> list[np.ndarray]:
    """jobs: [{prompt, guide(np 32k mono), dur, seed, guidance}] -> stereo float32 at 32 kHz.

    Loads the model, generates, unloads, all inside the GPU lock.
    """
    import torch
    from transformers import MusicgenMelodyForConditionalGeneration, MusicgenMelodyProcessor

    outs: list[np.ndarray] = []
    with gpu_lock():
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if dev == "cuda" else torch.float32
        proc = MusicgenMelodyProcessor.from_pretrained(MUSICGEN)
        model = MusicgenMelodyForConditionalGeneration.from_pretrained(MUSICGEN, dtype=dtype).to(dev)
        rate = model.config.audio_encoder.frame_rate  # 50 tokens/s
        try:
            for j in jobs:
                torch.manual_seed(j["seed"])
                kw = dict(text=[j["prompt"]], padding=True, return_tensors="pt")
                if j.get("guide") is not None:
                    kw.update(audio=[j["guide"]], sampling_rate=32000)
                inp = proc(**kw).to(dev)
                if "input_features" in inp:
                    inp["input_features"] = inp["input_features"].to(dtype)
                with torch.inference_mode():
                    audio = model.generate(
                        **inp, do_sample=True, guidance_scale=j.get("guidance", 3.5),
                        max_new_tokens=int(j["dur"] * rate) + 4,
                        temperature=j.get("temperature", 1.0), top_k=250,
                    )
                a = audio[0].float().cpu().numpy()  # (channels, n)
                outs.append(a.T.astype(np.float32))
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
    return outs
