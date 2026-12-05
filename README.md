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

| Item | Generator | Candidates (default `-n 6`) | Kept |
|---|---|---|---|
| `open_theme` | MusicGen stereo-melody conditioned on an original guide track, plus DSP cold-open hit, riser and logo slam layered at a known time | n | 1 |
| `bed_loop` | MusicGen on a 120 BPM pulse guide; loop cut at the best-correlating bar boundary, crossfade baked in, tiled | n-1 | 1 |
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

## Limitations

See the measured numbers in the section below; this list is the honest part.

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
- **Bed loop** is one ~23 s unit tiled 4×, so it repeats audibly if you listen for it.
  The wrap is sample-continuous by construction; the junction's waveform correlation
  is low (~0.4), so the 0.25 s crossfade is doing the work.
- **No human listening test** decided anything; selection is fully automatic.
