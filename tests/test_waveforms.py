import math

import numpy as np
import pytest
from scipy import signal

from pyfungen.waveforms import (
    SOURCES, ArbitraryFile, ArbitraryFormula, BurstRandom, ChannelConfig, ChannelSignal, Chirp,
    Crossfade, Multisine, NarrowBand, PhaseNoise, Program, Random, Silence, Sine, SineSweep,
    WaveformError, defaults)

FS = 10_000.0


def make(cls, **kw):
    return cls(FS, **{**defaults(cls.label), **kw})


@pytest.mark.parametrize("label", [s for s in SOURCES if s != ArbitraryFile.label])
def test_block_size_does_not_matter_and_peak_is_a_bound(label):
    params = defaults(label)
    if "seed" in params:
        params["seed"] = 7
    whole = SOURCES[label](FS, **params)
    parts = SOURCES[label](FS, **params)
    a = whole.read(24_000)
    b = np.concatenate([parts.read(n) for n in (1, 999, 10_000, 13_000)])
    if label != NarrowBand.label:  # its I and Q rows are drawn per block
        np.testing.assert_allclose(a, b, atol=1e-7)
    assert np.abs(a).max() <= whole.peak + 1e-9
    assert np.abs(b).max() <= whole.peak + 1e-9


@pytest.mark.parametrize("label", [s for s in SOURCES if s != ArbitraryFile.label])
def test_rms_level(label):
    cfg = ChannelConfig(label, defaults(label), level=0.5, level_is_rms=True)
    if "normalise" in cfg.params:
        cfg.params["normalise"] = True
    if "burst" in cfg.params:
        cfg.params["burst"] = 100.0
    if "seed" in cfg.params:
        cfg.params["seed"] = 1
    if label == NarrowBand.label:
        cfg.params.update(center=1000.0, bw=200.0)  # enough bandwidth to average well
    y = ChannelSignal(cfg, FS, 10).read(600_000)
    assert np.sqrt(np.mean(y**2)) == pytest.approx(0.5, rel=0.05)


def test_sine():
    y = make(Sine, freq=100, phase=90).read(200)
    np.testing.assert_allclose(y, np.cos(2 * np.pi * 100 * np.arange(200) / FS), atol=1e-12)


def test_random_distributions():
    u = make(Random, dist="Uniform", seed=1).read(200_000)
    assert np.histogram(u, 10, (-1, 1))[0] == pytest.approx(20_000, rel=0.05)
    g = make(Random, dist="Gaussian", seed=1).read(200_000) * 4
    assert g.std() == pytest.approx(1, rel=0.01)
    assert np.mean(np.abs(g) < 1) == pytest.approx(0.683, abs=0.01)


def test_multisine_is_periodic_and_flat_in_band():
    src = make(Multisine, f0=100, f1=200, period=0.5)
    y = src.read(10_000)
    np.testing.assert_allclose(y[:5000], y[5000:])
    mag = np.abs(np.fft.rfft(y[:5000]))
    band = mag[50:101]
    assert src.lines == 51 and np.ptp(band) < 1e-6 * band[0]
    assert np.delete(mag, np.s_[50:101]).max() < 1e-6 * band[0]


def _freq(y):
    return np.diff(np.unwrap(np.angle(signal.hilbert(y)))) * FS / 2 / np.pi


def test_chirp_period_and_gap():
    y = make(Chirp, f0=100, f1=1000, period=1, active=50).read(20_000)
    np.testing.assert_allclose(y[:10_000], y[10_000:], atol=1e-9)
    assert not y[5000:10_000].any()
    assert _freq(y[:5000])[2500] == pytest.approx(550, rel=0.02)


def test_log_sweep_rate_and_single_shot():
    src = make(SineSweep, f0=50, f1=800, spacing="Logarithmic", rate_log=60, repeat=False)
    y = src.read(40_000)  # four octaves at one per second
    assert _freq(y)[20_000] == pytest.approx(200, rel=0.02)
    assert src.done and not src.read(100).any()


def test_up_and_back_sweep_is_smooth():
    y = make(SineSweep, f0=10, f1=100, rate_lin=90, direction="Up and back").read(60_000)
    assert np.abs(np.diff(y)).max() < 2 * np.pi * 100 / FS * 1.01


def test_burst_random():
    y = make(BurstRandom, period=0.1, burst=30).read(10_000).reshape(10, 1000)
    assert y[:, :300].all() and not y[:, 300:].any()
    assert not np.allclose(y[0], y[1])


def test_narrow_band_minus_3db_edges():
    y = make(NarrowBand, center=1000, bw=200, seed=3).read(2_000_000)
    f, p = signal.welch(y, FS, nperseg=1000)
    mid = p[(f > 950) & (f < 1050)].mean()
    for edge in (900, 1100):
        assert p[f == edge][0] / mid == pytest.approx(0.5, abs=0.07)
    assert p[f == 1400][0] / mid < 1e-4


def test_phase_noise_is_constant_envelope_with_specified_linewidth():
    y = make(PhaseNoise, center=1000, bw=50, seed=3).read(4_000_000)
    assert np.abs(y).max() <= 1 and np.sqrt(np.mean(y**2)) == pytest.approx(0.7071, rel=0.01)
    f, p = signal.welch(y, FS, nperseg=5000)
    top = p[np.abs(f - 1000) <= 2].mean()
    for edge in (974, 976, 1024, 1026):
        assert p[f == edge][0] / top == pytest.approx(0.5, abs=0.07)


def test_phase_noise_follows_the_sde():
    nu, dt = 8.0, 1 / FS
    kw = dict(center=100, given=PhaseNoise.NU, nu=nu, seed=5)
    np.testing.assert_allclose(  # nu = 0 leaves cos(Omega t)
        make(PhaseNoise, **{**kw, "nu": 0.0}).read(500),
        np.cos(2 * np.pi * 100 * np.arange(500) * dt), atol=1e-9)
    # E[cos x(t)] = exp(-nu^2 t / 2) cos(Omega t), over an ensemble started at x = 0
    y = np.mean([make(PhaseNoise, **{**kw, "seed": s}).read(401) for s in range(1, 8001)], axis=0)
    t = np.arange(401) * dt
    np.testing.assert_allclose(y, np.exp(-nu**2 * t / 2) * np.cos(2 * np.pi * 100 * t), atol=0.04)
    same = make(PhaseNoise, center=100, bw=nu**2 / (2 * np.pi), seed=5).read(1000)
    np.testing.assert_allclose(make(PhaseNoise, **kw).read(1000), same, atol=1e-9)


def test_narrow_band_varies_in_amplitude_but_phase_noise_does_not():
    def envelope_spread(cls):
        y = make(cls, center=1000, bw=20, seed=2).read(500_000)
        env = np.abs(signal.hilbert(y))[1000:-1000]
        return env.std() / env.mean()
    assert envelope_spread(NarrowBand) == pytest.approx(0.52, abs=0.05)  # Rayleigh
    assert envelope_spread(PhaseNoise) < 0.1


def test_formula():
    y = make(ArbitraryFormula, expr="where(t < 0.5, 2*t, -1)", length=1).read(10_000)
    assert y[2500] == pytest.approx(0.5) and y[7500] == -1
    for bad in ("__import__('os')", "t.real", "foo(t)", "sin(", "[t]", "1/(t-t)", "(lambda: t)()",
                "9**9**9**9", ""):
        with pytest.raises(WaveformError):
            make(ArbitraryFormula, expr=bad)


def test_file_formats_and_resampling(tmp_path):
    csv = tmp_path / "w.csv"
    csv.write_text("time,volts\n0,0.5\n1,-2\n2,1\n")
    src = make(ArbitraryFile, path=str(csv), column=2, normalise=False)
    np.testing.assert_allclose(src.read(4), [0.5, -2, 1, 0.5])
    assert src.absolute and src.peak == 2
    npy = tmp_path / "w.npy"
    np.save(npy, np.sin(2 * np.pi * 50 * np.arange(1000) / 1000))
    y = make(ArbitraryFile, path=str(npy), rate=1000).read(10_000)
    np.testing.assert_allclose(y[1000:9000], np.sin(2 * np.pi * 50 * np.arange(1000, 9000) / FS),
                               atol=0.01)
    with pytest.raises(WaveformError):
        make(ArbitraryFile, path=str(npy), column=2)
    with pytest.raises(WaveformError):
        make(ArbitraryFile)


def test_every_waveform_is_silent_until_the_level_is_raised(tmp_path):
    path = tmp_path / "w.csv"
    path.write_text("5\n-5\n")
    for label in SOURCES:
        cfg = ChannelConfig(label, defaults(label))
        if "path" in cfg.params:
            cfg.params["path"] = str(path)
        assert not ChannelSignal(cfg, FS, 10).read(20_000).any(), label


def test_limit_is_enforced():
    ChannelSignal(ChannelConfig(level=4, offset=1), FS, 5)
    with pytest.raises(WaveformError):
        ChannelSignal(ChannelConfig(level=4.1, offset=1), FS, 5)
    for cls, bad in ((Sine, dict(freq=5000)), (Chirp, dict(f1=6000)), (Multisine, dict(f1=5))):
        with pytest.raises(WaveformError):
            make(cls, **bad)


def signal_of(waveform=Sine.label, level=1.0, offset=0.0, **params):
    return ChannelSignal(ChannelConfig(waveform, {**defaults(waveform), **params}, level,
                                       offset=offset), FS, 10)


@pytest.mark.parametrize("n_fade", [0, 300])
def test_live_frequency_change_keeps_phase_and_amplitude(n_fade):
    prog = Program([signal_of(freq=100)])
    a = prog.read(1234)[0]
    prog.change({0: signal_of(freq=130)}, n_fade)
    b = np.concatenate([prog.read(n)[0] for n in (100, 150, 3000)])
    y = np.concatenate((a, b))
    assert np.abs(np.diff(y)).max() < 2 * np.pi * 130 / FS * 1.01  # no jump
    cycle_peaks = np.lib.stride_tricks.sliding_window_view(np.abs(y), 51).max(axis=1)
    assert cycle_peaks.min() > 0.99  # no dip in amplitude
    assert _freq(b)[2000] == pytest.approx(130, rel=0.01)


def test_live_level_change_does_not_restart_the_waveform():
    kw = dict(waveform=SineSweep.label, rate_lin=100)
    prog, ref = Program([signal_of(**kw)]), signal_of(**kw)
    prog.read(5000), ref.read(5000)
    prog.change({0: signal_of(**kw, level=3, offset=1)}, 200)
    y, r = prog.read(1000)[0], ref.read(1000)
    np.testing.assert_allclose(y[200:], 3 * r[200:] + 1, atol=1e-9)
    assert y[0] == pytest.approx(r[0])


def test_live_change_leaves_other_channels_alone():
    kw = dict(waveform=Random.label, seed=3)
    prog, ref = Program([signal_of(), signal_of(**kw)]), signal_of(**kw)
    prog.read(500), ref.read(500)
    prog.change({0: signal_of(Chirp.label)}, 100)
    np.testing.assert_array_equal(prog.read(500)[1], ref.read(500))


def test_rapid_changes_of_waveform_settle_and_do_not_pile_up():
    prog = Program([signal_of()])
    for f1 in range(100, 600, 50):
        prog.change({0: signal_of(Chirp.label, f1=f1, level=2)}, 400)
        assert np.abs(prog.read(50)).max() <= 2
    for _ in range(30):
        prog.read(500)
    assert isinstance(prog.signals[0], ChannelSignal)
    assert prog.signals[0].cfg.params["f1"] == 550


def test_repeat_can_be_switched_off_live():
    prog = Program([signal_of(Chirp.label, period=0.1)])
    prog.read(1500)
    prog.change({0: signal_of(Chirp.label, period=0.1, repeat=False)}, 10)
    y = prog.read(1000)[0]
    assert y[:500].any() and not y[500:].any() and prog.done


def test_crossfade_start_and_stop():
    prog = Program([ChannelSignal(ChannelConfig(level=0, offset=2), FS, 5)])
    up = Crossfade(Silence(1), prog, 100)
    y = up.read(150)[0]
    assert y[0] == 0 and np.all(np.diff(y) >= 0) and y[-1] == 2
    down = Crossfade(up, Silence(1), 100)
    y = np.concatenate([down.read(30)[0] for _ in range(5)])
    assert y[0] == 2 and np.all(np.diff(y) <= 0) and not y[100:].any()
    assert math.isclose(y[50], 1)
