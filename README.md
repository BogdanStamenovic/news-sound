# news-sound

A CLI that generates an original broadcast-news sound package (cold-open theme with a
logo slam, a loopable underscore bed, segment stings, whooshes, hits, risers, UI
sounds, a breaking-news alert and an outro) locally on one consumer GPU. It was built
for [morning-brief](https://github.com/BogdanStamenovic/morning-brief), which reads the
kit from `~/.local/share/morning-brief/sound/`.

The music is written for this project (D minor, a rising-fourth motif in
`compose.py`). It does not quote any real channel's theme.

## How it works

Every item goes through the same loop: **generate several candidates → score each
automatically → keep the best → master to a loudness target → measure and record.**

| Item | Generator | Candidates (default `-n 8`) | Kept |
|---|---|---|---|
| `open_theme` | MusicGen stereo-melody conditioned on an original guide track, plus DSP cold-open hit, riser and logo slam layered at a known time | n | 1 |
| `bed_loop` | MusicGen on a 120 BPM pulse guide; loop cut at the best-correlating bar boundary, crossfade baked in, tiled | n | 1 |
| `segment_sting_1..4` | MusicGen on 4 short original guides, DSP whoosh lead-in + hit | n/2 per guide | 1 per guide |
| `outro_theme` | MusicGen on an original resolving guide, DSP whoosh + final hit | n | 1 |
| `hit_*`, `whoosh_*`, `riser_*`, `ui_blip`, `ticker_tick`, `breaking_alert` | Procedural layered DSP (`sfx.py`): sub drop, transient, body, metal ring, swept filters, doppler pan, synthetic stereo room | 2n-3n | 1-5, diversity-filtered |

**Why guide tracks:** MusicGen-melody conditions on the chroma of an input clip. Feeding
it a plain sine rendering of an original chord/melody sketch pins harmony and timing,
so the DSP slam lands on the downbeat the music is also built around (7.0 s), and the
bed has a steady bar grid to loop on.

**Scoring** (`score.py`): LAION CLAP (`laion/larger_clap_general`) cosine similarity
between the audio and a target description, minus 0.5 × the highest similarity to
negative prompts ("low quality distorted", "a person speaking", "silence"), minus
penalties for clipped samples and excess silence. Themes add a small bonus for the
loudness jump at the slam (RMS of 0.4 s after vs 1.2 s before); the bed adds
0.2 × loop-junction correlation. Near-duplicate candidates (CLAP embedding cosine
> 0.97) are skipped when keeping several. Without CLAP weights the build still runs
and ranks on technical checks only.

**Mastering** (`master.py`): themes and stings -16 LUFS integrated with a look-ahead
limiter at -1.3 dBTP; bed -24 LUFS with 1-4 kHz carved about 3 dB so speech sits on
top; SFX peak-normalised to -3 dBFS (4× oversampled peak); the ticker tick to -15
dBFS so it stays subtle. All files 48 kHz stereo 24-bit WAV. Loudness is measured
with pyloudnorm (BS.1770) and written into `manifest.json`.

**GPU etiquette:** every MusicGen job takes `flock` on `/tmp/morning-brief-gpu.lock`
(override `NEWS_SOUND_GPU_LOCK`), loads the model, generates one item's batch, unloads
and releases. CLAP runs on CPU. MusicGen output is cached in the work directory, so
re-mastering or re-scoring needs no GPU (`--no-gpu`).

## Install

```sh
ownbox install news-sound
```

`ownbox.sh setup` creates the venv at `$NEWS_SOUND_HOME/venv` (default
`/mnt/windows/news-sound`, symlinked as `.venv`), downloads the weights (~7 GB) to
`$NEWS_SOUND_MODELS` (default `/mnt/windows/hf/news-sound`), and refuses to run if
`/mnt/windows` is not mounted, because the venv (5.7 GB) must not land on the nearly
full root disk. `update` reinstalls dependencies and keeps weights, cache and kit.
`remove` deletes the venv and asks (TTY only) before deleting weights, cache or the kit.

## Usage

```sh
news-sound build                       # full kit into ~/.local/share/morning-brief/sound
news-sound build --only theme,bed -n 8 # regenerate two items with more candidates
news-sound build --no-gpu              # re-score/re-master from cached MusicGen output
news-sound build --dry-run             # print the plan
news-sound status                      # names, durations, LUFS, true peak, scores
```

`manifest.json` entries: `name, path, duration_s, kind, marks` (`slam_s`,
`loop_start_s`, `loop_end_s`, `hit_s`, `final_hit_s`), `source` (generator, model,
license), `loudness` (target, measured LUFS, true peak) and `selection` (score, CLAP,
seed, rank).

## Measured (kit built 2026-12-05, RTX 4060 8 GB shared with another agent)

| Item | Dur (s) | LUFS-I | True peak (dBFS) | Score | CLAP | Picked from | Generator of winner |
|---|---|---|---|---|---|---|---|
| open_theme | 10.50 | -16.1 | -1.3 | 0.364 | 0.350 | 8 | MusicGen + hybrid slam; slam at 7.0 s, +8.6 dB jump |
| bed_loop | 95.97 | -24.0 | -12.2 | 0.348 | 0.289 | 8 | MusicGen; 24.0 s unit (12 bars at 120 BPM) ×4, junction corr 0.59 |
| segment_sting_1..4 | 2.9-3.0 | -16.0 | -2.5 to -3.8 | 0.40-0.45 | 0.42-0.45 | 4 each | MusicGen + whoosh + hybrid hit |
| outro_theme | 8.00 | -16.2 | -1.3 | 0.390 | 0.417 | 8 | MusicGen + hybrid final hit at 4.0 s |
| hit_1..3 | 2.60 | -16.8 to -18.3 | -3.0 | 0.13-0.18 | 0.14-0.21 | 24 (16 DSP + 8 hybrid) | all three hybrid |
| whoosh_1..5 | 0.77-1.05 | -15.0 to -16.8 | -3.0 | 0.41-0.43 | same | 24 | DSP |
| riser_1..2 | 2.63-2.65 | -13.2 / -13.9 | -3.0 | 0.29 / 0.25 | same | 16 | DSP |
| breaking_alert | 3.11 | -16.9 | -3.0 | 0.286 | 0.286 | 32 (16 DSP + 16 DSP+stab) | DSP + orchestral stab |
| ui_blip | 0.47 | -16.1 | -3.0 | 0.253 | same | 16 | DSP |
| ticker_tick | 0.06 | n/a | -15.0 | (meaningless) | | 16 | DSP |

Total 20 files, 42.5 MB. Head-to-head results that changed the design:

| Comparison (same CLAP prompt) | Best A | Best B |
|---|---|---|
| hit: pure DSP vs MusicGen stab + DSP | 0.107 | **0.183** |
| theme: DSP slam vs hybrid slam (same 8 MusicGen takes) | 0.246, slam jump 5.6 dB | **0.364**, slam jump 8.6 dB |
| breaking_alert: DSP vs DSP + stab | 0.257 | **0.286** |
| hybrid hit: MusicGen part as generated vs cut at its strongest onset | **0.183** | 0.155 (kept as `NEWS_SOUND_ALIGN_STABS=1`) |
| bed loop tempo: librosa vs onset-autocorrelation comb | 126 BPM (wrong), corr 0.39 | **120 BPM**, corr 0.59 |

Timing: MusicGen stereo-melody in fp16 makes about 10 s of audio in 15-25 s on the
4060 (more when the other agent holds the GPU). A full build from scratch is about
12 min of GPU time and 3 min of CPU; a `--no-gpu` re-master is about 2 min.

## Limitations

This list is the honest part.

- **License of the music.** MusicGen weights are CC-BY-NC 4.0. The generated themes,
  bed and stings are fine for private use (a projector at home) and not cleared for
  anything commercial. The DSP sound effects are pure synthesis and MIT.
- **MusicGen fidelity.** 32 kHz codec audio upsampled to 48 kHz: nothing above 16 kHz,
  and brass/strings have the soft, slightly smeared EnCodec texture. It sounds like a
  good library cue through a projector speaker, not like a scored network package.
- **Stable Audio Open was not used.** It is gated on Hugging Face and this box has no
  token with access; the tool does not accept licence terms on anyone's behalf.
- **CLAP is a screen, not a judge.** It reliably rejects broken or off-topic
  generations; its ordering between two decent candidates is close to noise. CLAP
  also reads the DSP hits as "a bass drum hit" more than "cinematic impact".
- **The ticker tick is too short (60 ms) for CLAP or integrated loudness**; its score
  and LUFS are not meaningful (LUFS is recorded as null).
- **Bed loop** is one 24 s unit tiled 4×, so it repeats audibly if you listen for it.
  The wrap is sample-continuous by construction (step at the wrap 0.0014 vs a 99th
  percentile step of 0.0096); the junction's waveform correlation is 0.59, so the
  0.25 s crossfade still does part of the work.
- **The tempo estimate is simple** (onset autocorrelation with a 120 BPM prior). It is
  right on the bed guide and 7 of 8 bed generations; one came out at 146 BPM, and
  that candidate also scored low, so it was not picked.
- **CLAP numbers for clips over 10 s depend on its crop.** Before the crop was
  seeded, re-scoring the same theme gave 0.419 one run and 0.364 the next. Treat
  differences under ~0.05 as ties.
- **Hit scores look low (0.13-0.18)** because CLAP hears them as "a bass drum hit"
  (0.28) more than "cinematic impact". They are relative ranks, not quality grades.
- **The "orchestral stab" in the hybrid hits is mostly not at t=0.** MusicGen's
  loudest moment in a 2 s "single hit" clip lands at 0.8-1.9 s, and the hybrid
  fades it out from 0.6 s, so the attack is the DSP boom and the orchestra is the
  colour behind it. Cutting at MusicGen's onset scored lower and is off by default.
- **Interactive `ownbox remove` prompts were not exercised** (no TTY in the agent
  session); the non-interactive path was: it deletes the venv and keeps weights,
  cache and kit.
- **No human listening test** decided anything; selection is fully automatic.
