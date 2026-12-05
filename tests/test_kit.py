"""CPU-only checks of the parts that do not need model weights."""
import numpy as np

from news_sound import compose, sfx
from news_sound.build import estimate_tempo, make_loop
from news_sound.dsp import SR, resample
from news_sound.master import lufs, master, true_peak_db


def test_sfx_deterministic_and_finite():
    for kind in ("hit", "whoosh", "riser", "ui_blip", "ticker_tick", "breaking_alert"):
        a, b = sfx.make(kind, 3), sfx.make(kind, 3)
        assert a.shape == b.shape and a.ndim == 2 and a.shape[1] == 2
        assert np.array_equal(a, b) and np.isfinite(a).all()


def test_whoosh_length_in_spec():
    for seed in range(10):
        d = len(sfx.make("whoosh", seed)) / SR
        assert 0.4 <= d <= 1.2


def test_master_targets():
    x = sfx.make("breaking_alert", 1)
    y = master(x, "theme")
    assert abs(lufs(y) - (-16)) < 0.5 and true_peak_db(y) <= -1.0
    assert abs(true_peak_db(master(x, "sfx")) - (-3)) < 0.05


def test_loop_on_guide_is_seamless():
    g = resample(np.stack([compose.bed_guide()] * 2, axis=1), 32000)
    assert abs(estimate_tempo(g.mean(axis=1)) - 120) < 3
    unit, info = make_loop(g)
    assert unit is not None
    assert abs(info["unit_s"] / compose.BED_BAR - round(info["unit_s"] / compose.BED_BAR)) < 0.05
    wrap = np.abs(unit[0] - unit[-1]).max()
    assert wrap < np.percentile(np.abs(np.diff(unit, axis=0)).max(axis=1), 99.9) + 1e-3
