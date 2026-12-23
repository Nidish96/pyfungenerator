"""Waveform sources.

Every source is a stream: ``read(n)`` returns the next ``n`` samples, carrying
its state between calls, so output is continuous across blocks and random
waveforms never repeat.  ``PARAMS`` describes the settings of each waveform and
is what the GUI builds its forms from.

``peak`` is a guaranteed bound on ``abs(read())`` and ``rms`` is the nominal RMS
level; :class:`ChannelSignal` uses them to scale to volts and to check limits.
"""
from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import integrate, signal

TWO_PI = 2 * math.pi
MAX_TABLE = 20_000_000  # longest precomputed waveform, samples


class WaveformError(ValueError):
    """Settings that cannot be generated. The message is shown to the user."""


@dataclass(frozen=True)
class Param:
    name: str
    label: str
    default: object
    kind: str = "float"  # float | int | choice | bool | text | file
    lo: float = 0.0
    hi: float = 1e6
    unit: str = ""
    choices: tuple = ()
    tip: str = ""
    when: tuple = ()  # (other parameter, value): only relevant if it has that value


def _seed_param(default=0):
    return Param("seed", "Seed", default, "int", 0, 2**31 - 1,
                 tip="0 = a different sequence every start; any other value is repeatable.\n"
                     "Channels sharing a nonzero seed get the same sequence.")


CLIP = Param("clip", "Gaussian clip", 4.0, lo=1.0, hi=8.0, unit="σ",
             tip="Peaks are limited to this many standard deviations")
CLIP_IF_GAUSSIAN = replace(CLIP, when=("dist", "Gaussian"))


def _rng(seed):
    return np.random.default_rng(seed or None)


def _check_freq(f, fs, what="Frequency"):
    if not 0 < f < fs / 2:
        raise WaveformError(
            f"{what} ({f:g} Hz) must be above 0 and below half the sample rate ({fs / 2:g} Hz)")


def _check_band(f0, f1, fs):
    _check_freq(f0, fs, "Lower band edge")
    _check_freq(f1, fs, "Upper band edge")
    if f1 <= f0:
        raise WaveformError("Upper frequency must be above lower frequency")


def clipped_gaussian_rms(c):
    """RMS of a unit Gaussian hard-clipped at +/-c."""
    tail = math.erfc(c / math.sqrt(2))
    return math.sqrt(1 - tail - c * math.sqrt(2 / math.pi) * math.exp(-c * c / 2) + c * c * tail)


class Ramped:
    """A number that can be moved to a new value gradually while it is being streamed."""

    def __init__(self, value):
        self.value, self.ramp = value, np.zeros(0)

    def to(self, value, n):
        start = self.ramp[0] if len(self.ramp) else self.value
        self.ramp = np.linspace(start, value, n, endpoint=False)
        self.value = value

    def read(self, n):
        """The next ``n`` values, as a plain number if it is not changing."""
        if not len(self.ramp):
            return self.value
        out = np.full(n, self.value, float)
        part = self.ramp[:n]
        out[:len(part)] = part
        self.ramp = self.ramp[n:]
        return out


class Carrier:
    """Running phase, in cycles, that stays continuous when the frequency changes."""

    def __init__(self, step):
        self.step, self.cycles = Ramped(step), 0.0  # step: cycles per sample

    def read(self, n):
        step = self.step.read(n)
        if np.ndim(step):
            total = np.cumsum(step)
            c, end = self.cycles + np.concatenate(([0.0], total[:-1])), total[-1]
        else:
            c, end = self.cycles + step * np.arange(n), step * n
        self.cycles = (self.cycles + end) % 1.0
        return c


class Source:
    label = ""
    LIVE: tuple = ()  # parameters that retune() can change without starting over
    description = ""  # one or two sentences shown when hovering over the waveform type
    PARAMS: tuple = ()
    peak = 1.0
    rms = 1.0
    done = False  # True once a single-shot waveform has played out
    absolute = False  # True if samples are already in volts

    def read(self, n: int) -> np.ndarray:
        raise NotImplementedError

    def retune(self, new, n):
        """Take over the LIVE parameters of ``new``, a source of the same type, in ``n`` samples."""


class Sine(Source):
    label = "Sine"
    description = "A single steady frequency."
    PARAMS = (
        Param("freq", "Frequency", 100.0, unit="Hz"),
        Param("phase", "Phase", 0.0, lo=-360, hi=360, unit="°"),
    )
    LIVE = ("freq", "phase")
    rms = 1 / math.sqrt(2)

    def __init__(self, fs, freq, phase):
        _check_freq(freq, fs)
        self.carrier, self.phase = Carrier(freq / fs), Ramped(phase / 360)

    def read(self, n):
        return np.sin(TWO_PI * (self.carrier.read(n) + self.phase.read(n)))

    def retune(self, new, n):
        self.carrier.step.to(new.carrier.step.value, n)
        self.phase.to(new.phase.value, n)


class _Noise:
    """White noise with a known peak and RMS, uniform or clipped Gaussian."""

    def __init__(self, dist, clip, seed):
        self.rng = _rng(seed)
        self.gaussian = dist == "Gaussian"
        self.clip = clip
        self.rms = clipped_gaussian_rms(clip) / clip if self.gaussian else 1 / math.sqrt(3)

    def read(self, n):
        if self.gaussian:
            return np.clip(self.rng.standard_normal(n) / self.clip, -1, 1)
        return self.rng.uniform(-1, 1, n)


DIST = Param("dist", "Distribution", "Gaussian", "choice", choices=("Gaussian", "Uniform"))


class Random(Source):
    label = "Random"
    description = "Broadband white noise, flat up to half the sample rate. Never repeats."
    PARAMS = (DIST, CLIP_IF_GAUSSIAN, _seed_param())

    def __init__(self, fs, dist, clip, seed):
        self.noise = _Noise(dist, clip, seed)
        self.rms = self.noise.rms

    def read(self, n):
        return self.noise.read(n)


class BurstRandom(Source):
    label = "Burst random"
    description = (
        "White noise for part of each period, then silence. The noise is new in every "
        "burst.")
    PARAMS = (
        Param("period", "Period", 1.0, lo=1e-3, hi=1e4, unit="s"),
        Param("burst", "Burst length", 50.0, lo=0.1, hi=100, unit="%",
              tip="Part of each period that is random; the rest is zero"),
        DIST, CLIP_IF_GAUSSIAN, _seed_param(),
    )

    def __init__(self, fs, period, burst, dist, clip, seed):
        self.n_period = round(period * fs)
        self.n_on = round(self.n_period * burst / 100)
        if self.n_on < 1:
            raise WaveformError("Burst is shorter than one sample")
        self.noise = _Noise(dist, clip, seed)
        self.rms = self.noise.rms  # level refers to the burst itself
        self.pos = 0

    def read(self, n):
        on = (self.pos + np.arange(n)) % self.n_period < self.n_on
        y = np.zeros(n)
        y[on] = self.noise.read(int(on.sum()))
        self.pos = (self.pos + n) % self.n_period
        return y


class _LowpassGaussian:
    """Rows of independent unit-variance Gaussian noise, low-passed at ``fc``."""

    ORDER = 4

    def __init__(self, fs, fc, rows, rng):
        if fc < 1e-6 * fs:
            raise WaveformError(
                f"Bandwidth is too small for this sample rate (minimum {2e-6 * fs:.2g} Hz); "
                "lower the sample rate")
        if fc >= fs / 2:
            raise WaveformError("Bandwidth is too large for this sample rate")
        self.rng, self.rows = rng, rows
        self.sos = signal.butter(self.ORDER, fc, fs=fs, output="sos")
        # Output variance for unit white input: the mean of |H|^2 over frequency,
        # with the frequency axis mapped to where the digital filter is |H|^2 = 1/(1+u^2N).
        t = math.tan(math.pi * fc / fs)
        power = integrate.quad(
            lambda u: 2 * t / (math.pi * (1 + (t * u) ** 2) * (1 + u ** (2 * self.ORDER))),
            0, np.inf)[0]
        self.gain = 1 / math.sqrt(power)
        self.zi = np.zeros((self.sos.shape[0], rows, 2))
        settle = int(2 * fs / fc)  # discard the filter's start-up transient
        while settle > 0:
            self.read(min(settle, 500_000))
            settle -= 500_000

    def read(self, n):
        x = self.rng.standard_normal((self.rows, n)) * self.gain
        y, self.zi = signal.sosfilt(self.sos, x, axis=1, zi=self.zi)
        return y


class NarrowBand(Source):
    label = "Narrow-band random"
    description = (
        "Gaussian noise filtered to a band around the center frequency. Its amplitude "
        "rises and falls randomly; for constant amplitude use Phase noise.")
    PARAMS = (
        Param("center", "Center frequency", 100.0, unit="Hz"),
        Param("bw", "Bandwidth (−3 dB)", 10.0, unit="Hz"),
        CLIP, _seed_param(),
    )
    LIVE = ("center",)

    def __init__(self, fs, center, bw, clip, seed):
        _check_freq(center, fs, "Center frequency")
        _check_band(center - bw / 2, center + bw / 2, fs)
        # Filter at baseband and shift up: stays accurate for very narrow bands.
        self.lp = _LowpassGaussian(fs, bw / 2, 2, _rng(seed))
        self.carrier = Carrier(center / fs)
        self.clip = clip
        self.rms = clipped_gaussian_rms(clip) / clip

    def read(self, n):
        i, q = self.lp.read(n)
        a = TWO_PI * self.carrier.read(n)
        return np.clip((i * np.cos(a) - q * np.sin(a)) / self.clip, -1, 1)

    def retune(self, new, n):
        self.carrier.step.to(new.carrier.step.value, n)


class PhaseNoise(Source):
    """cos(x) with dx = Omega dt + nu dW, W a unit Wiener process, x(0) = 0.

    The spectrum is a Lorentzian line at Omega whose full width at -3 dB is
    nu^2 rad/s, i.e. nu^2 / (2 pi) Hz. The SDE is sampled exactly, without
    discretisation error, because its increments are Gaussian.
    """

    label = "Phase noise"
    description = (
        "cos(x) with dx = Ω dt + ν dW: a sine of constant amplitude whose phase drifts "
        "randomly. For randomly varying amplitude use Narrow-band random.")
    WIDTH, NU = "−3 dB width", "ν"
    PARAMS = (
        Param("center", "Center frequency Ω/2π", 100.0, unit="Hz"),
        Param("given", "Bandwidth given as", WIDTH, "choice", choices=(WIDTH, NU),
              tip="cos(x) with dx = Ω dt + ν dW.\n−3 dB width in Hz = ν² / 2π"),
        Param("bw", "Bandwidth (−3 dB)", 5.0, unit="Hz", when=("given", WIDTH),
              tip="Full width of the spectral line; ν = √(2π · bandwidth)"),
        Param("nu", "ν", 5.6, hi=1e4, unit="rad/√s", when=("given", NU),
              tip="−3 dB width in Hz = ν² / 2π"),
        _seed_param(),
    )
    LIVE = ("center", "given", "bw", "nu")
    rms = 1 / math.sqrt(2)

    def __init__(self, fs, center, given, bw, nu, seed):
        _check_freq(center, fs, "Center frequency")
        if given == self.WIDTH:
            nu = math.sqrt(TWO_PI * bw)
        if center + nu * nu / TWO_PI / 2 >= fs / 2:
            raise WaveformError("Band extends past half the sample rate")
        self.rng = _rng(seed)
        self.drift = Ramped(TWO_PI * center / fs)  # Omega dt
        self.sigma = Ramped(nu / math.sqrt(fs))  # nu sqrt(dt)
        self.x = 0.0

    def read(self, n):
        steps = np.cumsum(self.drift.read(n) + self.sigma.read(n) * self.rng.standard_normal(n))
        x = self.x + np.concatenate(([0.0], steps[:-1]))
        self.x = (self.x + steps[-1]) % TWO_PI
        return np.cos(x)

    def retune(self, new, n):
        self.drift.to(new.drift.value, n)
        self.sigma.to(new.sigma.value, n)


class _Repeating(Source):
    """A waveform with an end, at which it repeats or finishes."""

    LIVE = ("repeat",)

    def retune(self, new, n):
        self.repeat = new.repeat
        self.done = self.done and not self.repeat


class _Legs(_Repeating):
    """Swept sine made of legs ``(f_start, f_end, n_samples)``, optionally then a silent gap."""

    def _setup(self, fs, legs, log, repeat, gap=0, reset_phase=False):
        self.fs, self.legs, self.log, self.repeat = fs, legs, log, repeat
        self.gap, self.reset_phase = gap, reset_phase
        self.leg = self.pos = 0
        self.cycles = 0.0
        on = sum(leg[2] for leg in legs)
        if min(leg[2] for leg in legs) < 2:
            raise WaveformError("Sweep is shorter than two samples")
        self.rms = 1 / math.sqrt(2)
        self.n_total = on + gap

    def _phase(self, leg, k):
        """Cycles elapsed after ``k`` samples of ``leg``."""
        fa, fb, n = leg
        t, T = k / self.fs, n / self.fs
        if fa == fb:
            return fa * t
        if self.log:
            r = math.log(fb / fa)
            return fa * T / r * np.expm1(r * t / T)
        return fa * t + (fb - fa) * t * t / (2 * T)

    def read(self, n):
        y = np.zeros(n)
        i = 0
        while i < n and not self.done:
            silent = self.leg == len(self.legs)
            length = self.gap if silent else self.legs[self.leg][2]
            m = min(n - i, length - self.pos)
            if not silent:
                k = np.arange(self.pos, self.pos + m)
                y[i:i + m] = np.sin(TWO_PI * (self.cycles + self._phase(self.legs[self.leg], k)))
            i += m
            self.pos += m
            if self.pos == length:
                if not silent:
                    self.cycles = (self.cycles + self._phase(self.legs[self.leg], length)) % 1.0
                self.pos = 0
                self.leg += 1
                if self.leg == len(self.legs) + (self.gap > 0):
                    self.leg = 0
                    self.done = not self.repeat
                    if self.reset_phase:
                        self.cycles = 0.0
        return y


SPACING = Param("spacing", "Sweep type", "Linear", "choice", choices=("Linear", "Logarithmic"))
REPEAT = Param("repeat", "Repeat", True, "bool",
               tip="Off: play once, then stop automatically when every channel has finished")


class Chirp(_Legs):
    label = "Chirp"
    description = "A fast frequency sweep, repeated identically every period."
    PARAMS = (
        Param("f0", "Start frequency", 10.0, unit="Hz"),
        Param("f1", "End frequency", 1000.0, unit="Hz"),
        Param("period", "Period", 1.0, lo=1e-4, hi=1e4, unit="s",
              tip="Each period is identical (phase restarts), so the waveform is periodic"),
        Param("active", "Active part", 100.0, lo=0.1, hi=100, unit="%",
              tip="Below 100 % gives a burst chirp: the sweep, then silence"),
        SPACING, REPEAT,
    )

    def __init__(self, fs, f0, f1, period, active, spacing, repeat):
        _check_freq(f0, fs, "Start frequency")
        _check_freq(f1, fs, "End frequency")
        total = round(period * fs)
        on = round(total * active / 100)
        self._setup(fs, [(f0, f1, on)], spacing == "Logarithmic", repeat, total - on, True)


class SineSweep(_Legs):
    label = "Sine sweep"
    description = "A slow sweep at a set rate, with continuous phase."
    PARAMS = (
        Param("f0", "Start frequency", 10.0, unit="Hz"),
        Param("f1", "End frequency", 1000.0, unit="Hz"),
        SPACING,
        Param("rate_lin", "Rate (linear)", 10.0, lo=1e-4, unit="Hz/s",
              when=("spacing", "Linear")),
        Param("rate_log", "Rate (logarithmic)", 1.0, lo=1e-3, hi=1e4, unit="oct/min",
              when=("spacing", "Logarithmic")),
        Param("direction", "Direction", "One way", "choice", choices=("One way", "Up and back"),
              tip="Phase is continuous throughout. One way jumps back to the start frequency; "
                  "up and back retraces the sweep."),
        REPEAT,
    )

    def __init__(self, fs, f0, f1, spacing, rate_lin, rate_log, direction, repeat):
        _check_freq(f0, fs, "Start frequency")
        _check_freq(f1, fs, "End frequency")
        if f0 == f1:
            raise WaveformError("Start and end frequency are the same")
        log = spacing == "Logarithmic"
        secs = abs(math.log2(f1 / f0)) / rate_log * 60 if log else abs(f1 - f0) / rate_lin
        n = round(secs * fs)
        legs = [(f0, f1, n)]
        if direction == "Up and back":
            legs.append((f1, f0, n))
        self._setup(fs, legs, log, repeat)


class _Table(_Repeating):
    """Plays a precomputed array, looped or once."""

    def _setup(self, y, repeat=True):
        self.y, self.repeat, self.pos = y, repeat, 0
        self.peak = float(np.max(np.abs(y)))
        self.rms = float(np.sqrt(np.mean(y * y)))

    def read(self, n):
        size = len(self.y)
        if self.repeat:
            y = self.y[(self.pos + np.arange(n)) % size]
            self.pos = (self.pos + n) % size
            return y
        y = np.zeros(n)
        part = self.y[self.pos:self.pos + n]
        y[:len(part)] = part
        self.pos += len(part)
        self.done = self.pos >= size
        return y


class Multisine(_Table):
    label = "Periodic random (multisine)"
    description = (
        "A sum of equal-amplitude sines, evenly spaced across a band. Looks random but "
        "repeats exactly every period.")
    PARAMS = (
        Param("f0", "Lowest frequency", 10.0, unit="Hz"),
        Param("f1", "Highest frequency", 1000.0, unit="Hz"),
        Param("period", "Period", 1.0, lo=1e-3, hi=1e4, unit="s",
              tip="Line spacing is 1 / period"),
        Param("phases", "Phases", "Random", "choice", choices=("Random", "Schroeder"),
              tip="Schroeder phases give a low crest factor"),
        _seed_param(1),
    )

    def __init__(self, fs, f0, f1, period, phases, seed):
        _check_band(f0, f1, fs)
        n = round(period * fs)
        if n > MAX_TABLE:
            raise WaveformError(f"Period is too long (limit {MAX_TABLE / fs:.0f} s at this rate)")
        # Small tolerance so that edges lying on a line are included.
        k0 = max(1, math.ceil(f0 * n / fs - 1e-6))
        k1 = min((n - 1) // 2, math.floor(f1 * n / fs + 1e-6))
        if k1 < k0:
            raise WaveformError("No spectral line falls in the band; use a longer period")
        count = k1 - k0 + 1
        if phases == "Schroeder":
            i = np.arange(count)
            phi = -np.pi * i * (i + 1) / count
        else:
            phi = _rng(seed).uniform(0, TWO_PI, count)
        spec = np.zeros(n // 2 + 1, complex)
        spec[k0:k1 + 1] = np.exp(1j * phi)
        self._setup(np.fft.irfft(spec, n) * n / 2)
        self.lines = count


# --- arbitrary input --------------------------------------------------------

_FUNCS = {f: getattr(np, f) for f in (
    "sin cos tan arcsin arccos arctan arctan2 sinh cosh tanh exp log log2 log10 sqrt abs sign "
    "floor ceil mod where minimum maximum clip sinc heaviside").split()}
_FUNCS["square"] = signal.square
_FUNCS["sawtooth"] = signal.sawtooth
_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Call, ast.Name, ast.Load,
          ast.Constant, ast.operator, ast.unaryop, ast.cmpop)


def evaluate(expr, t):
    """Evaluate a formula in ``t`` allowing only arithmetic and the functions in _FUNCS."""
    names = {**_FUNCS, "t": t, "pi": math.pi, "e": math.e}
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise WaveformError(f"Formula: {exc.msg}") from None
    for node in ast.walk(tree):
        if not isinstance(node, _NODES) or (
                isinstance(node, ast.Constant) and not isinstance(node.value, (int, float))):
            raise WaveformError(f"Formula: {type(node).__name__} is not allowed")
        if isinstance(node, ast.Constant):
            node.value = float(node.value)  # keeps things like 9**9**9 from hanging
        if isinstance(node, ast.Name) and node.id not in names:
            raise WaveformError(f"Formula: unknown name '{node.id}'")
    try:
        with np.errstate(all="ignore"):
            y = eval(compile(tree, "<formula>", "eval"), {"__builtins__": {}}, names)
            return np.broadcast_to(np.asarray(y, float), t.shape).copy()
    except Exception as exc:
        raise WaveformError(f"Formula: {exc}") from None


NORMALISE = Param("normalise", "Scale to level", True, "bool",
                  tip="On: the waveform is scaled to the Level setting.\n"
                      "Off: values are output directly in volts and Level is ignored.")


class ArbitraryFormula(_Table):
    label = "Arbitrary (formula)"
    description = "Your own formula in t, evaluated over the length below."
    PARAMS = (
        Param("expr", "y(t) =", "sin(2*pi*50*t) + 0.5*sin(2*pi*150*t)", "text",
              tip="t is in seconds. Available: " + ", ".join(sorted(_FUNCS)) + ", pi, e"),
        Param("length", "Length", 1.0, lo=1e-4, hi=1e4, unit="s"),
        NORMALISE, REPEAT,
    )

    def __init__(self, fs, expr, length, normalise, repeat):
        n = round(length * fs)
        if not 1 <= n <= MAX_TABLE:
            raise WaveformError(f"Length must be 1 to {MAX_TABLE} samples")
        self.absolute = not normalise
        self._setup(_finite(evaluate(expr, np.arange(n) / fs)), repeat)


def _finite(y):
    if not np.all(np.isfinite(y)):
        raise WaveformError("Waveform contains NaN or infinite values")
    return y


_file_cache: dict = {}


def load_file(path, column):
    """Return ``(samples, native_rate or None)`` for column ``column`` (1-based) of a file."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise WaveformError("Choose a waveform file" if str(path) == "." else f"No such file: {path}")
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key not in _file_cache:
        rate = None
        try:
            ext = path.suffix.lower()
            if ext == ".npy":
                data = np.load(path, allow_pickle=False)
            elif ext == ".wav":
                from scipy.io import wavfile
                rate, data = wavfile.read(path)
                if data.dtype == np.uint8:
                    data = (data.astype(float) - 128) / 128
                elif data.dtype.kind == "i":
                    data = data / -float(np.iinfo(data.dtype).min)
            else:
                data = _load_text(path)
            data = np.asarray(data, float)
        except WaveformError:
            raise
        except Exception as exc:
            raise WaveformError(f"Cannot read {path.name}: {exc}") from None
        if data.ndim == 1:
            data = data[:, None]
        if data.ndim != 2 or not data.size:
            raise WaveformError(f"{path.name} does not hold a 1-D or 2-D array of samples")
        _file_cache.clear()  # keep only the latest file
        _file_cache[key] = data, rate
    data, rate = _file_cache[key]
    if column > data.shape[1]:
        raise WaveformError(f"File has {data.shape[1]} column(s)")
    return data[:, column - 1], rate


def _load_text(path):
    """Numeric text, any of comma / semicolon / tab / space separated, header lines skipped."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()

    def numeric(line):
        try:
            return bool([float(v) for v in split(line)])
        except ValueError:
            return False

    def split(line):
        for sep in ",;\t":
            line = line.replace(sep, " ")
        return line.split()

    first = next((i for i, line in enumerate(lines) if numeric(line)), None)
    if first is None:
        raise WaveformError(f"{path.name} contains no numbers")
    rows = [[float(v) for v in split(line)] for line in lines[first:]
            if line.strip() and not line.lstrip().startswith("#")]
    return np.array(rows)


class ArbitraryFile(_Table):
    label = "Arbitrary (file)"
    description = "Samples from a CSV, TXT, NPY or WAV file."
    PARAMS = (
        Param("path", "File", "", "file",
              tip="CSV / TXT (one sample per row), NPY or WAV"),
        Param("column", "Column", 1, "int", 1, 10_000),
        Param("rate", "File sample rate", 0.0, hi=1e7, unit="S/s",
              tip="0 = use the rate stored in a WAV file, otherwise play one sample per output "
                  "clock.\nOther values: the waveform is resampled to the output rate."),
        NORMALISE, REPEAT,
    )

    def __init__(self, fs, path, column, rate, normalise, repeat):
        y, native = load_file(path, column)
        _finite(y)
        rate = rate or native or fs
        if len(y) * fs / rate > MAX_TABLE:
            raise WaveformError(f"Waveform is too long (limit {MAX_TABLE} samples)")
        if abs(rate / fs - 1) > 1e-9:
            ratio = Fraction(fs / rate).limit_denominator(1000)
            if not ratio:
                raise WaveformError("File sample rate is too high for this output rate")
            y = signal.resample_poly(y, ratio.numerator, ratio.denominator, padtype="line")
        self.absolute = not normalise
        self._setup(y, repeat)


SOURCES = {c.label: c for c in (
    Sine, Random, Multisine, Chirp, SineSweep, BurstRandom, NarrowBand, PhaseNoise,
    ArbitraryFile, ArbitraryFormula)}


def defaults(label):
    return {p.name: p.default for p in SOURCES[label].PARAMS}


# --- channels ---------------------------------------------------------------

@dataclass
class ChannelConfig:
    waveform: str = Sine.label
    params: dict = field(default_factory=lambda: defaults(Sine.label))
    level: float = 0.0  # V; nothing is output until the user raises it
    level_is_rms: bool = False
    offset: float = 0.0


class ChannelSignal:
    """One channel in volts: source scaled to level, plus offset, checked against ``limit``."""

    def __init__(self, cfg: ChannelConfig, fs: float, limit: float):
        self.cfg = cfg
        self.source = SOURCES[cfg.waveform](fs, **cfg.params)
        ref = self.source.rms if cfg.level_is_rms else self.source.peak
        if self.source.absolute:
            gain = 1.0
        else:
            gain = cfg.level / ref if ref else 0.0
        self.gain, self.offset, self.limit = Ramped(gain), Ramped(cfg.offset), limit
        self.peak = abs(cfg.offset) + gain * self.source.peak
        self.rms = gain * self.source.rms
        if self.peak > limit * (1 + 1e-9):
            raise WaveformError(
                f"Peak of {self.peak:.3g} V exceeds the ±{limit:g} V output limit")

    @property
    def done(self):
        return self.source.done

    def read(self, n):
        y = self.source.read(n) * self.gain.read(n) + self.offset.read(n)
        return np.clip(y, -self.limit, self.limit)

    def change_to(self, new, n):
        """Move to the settings of ``new`` within ``n`` samples; returns the signal to go on with.

        The waveform carries on where it is if possible (level, offset and the source's
        LIVE parameters). Otherwise the new one starts from its beginning, faded in.
        """
        if new.cfg == self.cfg:
            return self
        if new.cfg.waveform == self.cfg.waveform:
            changed = {k for k, v in new.cfg.params.items() if v != self.cfg.params[k]}
            if changed <= set(self.source.LIVE):
                if changed:
                    self.source.retune(new.source, n)
                self.gain.to(new.gain.value, n)
                self.offset.to(new.offset.value, n)
                self.cfg = new.cfg
                return self
        return Crossfade(self, new, n)


class Silence:
    done = False

    def __init__(self, channels):
        self.channels = channels

    def read(self, n):
        return np.zeros((self.channels, n))


class Program:
    """All channels together; ``read(n)`` returns ``(channels, n)`` volts."""

    def __init__(self, signals):
        self.signals = signals

    @property
    def done(self):
        return all(s.done for s in self.signals)

    def read(self, n):
        self.signals = [s.b if isinstance(s, Crossfade) and s.finished else s
                        for s in self.signals]
        return np.array([s.read(n) for s in self.signals])

    def change(self, new, n):
        """Move channels to new settings; ``new`` maps channel index to ChannelSignal."""
        for i, signal_ in new.items():
            self.signals[i] = self.signals[i].change_to(signal_, n)


class Crossfade:
    """Raised-cosine transition from ``a`` to ``b`` over ``n_fade`` samples.

    Used for start (from silence), changes of waveform, and stop (to silence). Being
    a signal itself it can be faded again before it has finished. Works on one
    channel or on all of them.
    """

    def __init__(self, a, b, n_fade):
        self.a, self.b, self.n_fade, self.pos = a, b, n_fade, 0

    @property
    def done(self):
        return self.b.done

    @property
    def finished(self):
        return self.pos >= self.n_fade

    def change_to(self, new, n):
        self.b = self.b.change_to(new, n)
        return self

    def read(self, n):
        y = self.b.read(n)
        m = min(n, self.n_fade - self.pos)
        if m > 0:
            w = 0.5 - 0.5 * np.cos(np.pi * (self.pos + np.arange(m)) / self.n_fade)
            y[..., :m] = self.a.read(m) * (1 - w) + y[..., :m] * w
            self.pos += m
        else:
            self.a = None
        return y
