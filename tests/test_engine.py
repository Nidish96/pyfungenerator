import re
import threading
import time
from pathlib import Path
from unittest import mock

import nidaqmx
import numpy as np
import pytest

from pyfungen import daq
from pyfungen.daq import AOChannel, NIBackend, SimBackend, ZeroError
from pyfungen.engine import IDLE, RUNNING, Engine, RunSettings
from pyfungen.waveforms import ArbitraryFormula, ChannelConfig, defaults

FAST = RunSettings(rate=10_000, ramp=0.05, latency=0.1)
DC = ChannelConfig(level=0, offset=2)


class RecordingBackend(SimBackend):
    """Simulation that records what was written and in which order things were called."""

    def __init__(self):
        super().__init__()
        self.calls, self.data, self.fail_after = [], [], None

    def open(self, channels, rate, buffer_size):
        out = super().open(channels, rate, buffer_size)
        write, backend = out.write, self

        def recording_write(data):
            if backend.fail_after is not None and out.written >= backend.fail_after:
                raise RuntimeError("cable unplugged")
            write(data)
            backend.data.append(data.copy())
        out.write = recording_write
        out.close = lambda: (self.calls.append("close"),
                             setattr(self, "played", out.generated() if out.t0 else 0))
        return out

    def zero(self, channels, rate):
        self.calls.append("zero")
        super().zero(channels, rate)


@pytest.fixture
def rig():
    backend, errors = RecordingBackend(), []
    engine = Engine(backend, on_error=errors.append)
    yield backend, engine, errors
    engine.stop(fade=False)
    assert engine.join(5)


def wait_for(cond, timeout=5):
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.005)


def go(backend, engine, cfg=DC, settings=FAST, n=2):
    engine.start(backend.list_channels()[:n], [cfg] * n, [10] * n, settings)


def test_stop_ramps_plays_out_zeros_then_clears_then_zeroes(rig):
    backend, engine, errors = rig
    go(backend, engine)
    wait_for(lambda: engine.state == RUNNING)
    time.sleep(0.3)
    engine.stop()
    assert engine.join(5) and engine.state == IDLE and not errors
    assert backend.calls == ["close", "zero"]
    y = np.hstack(backend.data)
    assert y.max() == 2
    assert np.abs(np.diff(y)).max() < 0.02  # no step anywhere
    assert not y[:, backend.played - 100:].any()  # zeros had really been generated
    assert set(backend.level.values()) == {0.0}


def test_restart_many_times(rig):
    backend, engine, errors = rig
    for _ in range(5):
        go(backend, engine)
        wait_for(lambda: engine.state == RUNNING)
        with pytest.raises(RuntimeError):
            go(backend, engine)
        engine.stop()
        assert engine.join(5)
    assert not errors and backend.calls == ["close", "zero"] * 5


@pytest.mark.parametrize("block, queue", [(50, 1000), (1000, 2000), (0, 1000)])
def test_block_size_is_used(rig, block, queue):
    backend, engine, errors = rig
    settings = RunSettings(10_000, 0.05, 0.1, block)
    assert settings.sizes() == (block or 200, queue)
    go(backend, engine, settings=settings)
    wait_for(lambda: engine.state == RUNNING)
    time.sleep(0.3)
    engine.stop()
    assert engine.join(5) and not errors
    assert {d.shape for d in backend.data} == {(2, block or 200)}
    assert np.abs(np.diff(np.hstack(backend.data))).max() < 0.02


def test_abort_is_quick(rig):
    backend, engine, _ = rig
    go(backend, engine, settings=RunSettings(10_000, 5, 1))
    wait_for(lambda: engine.state == RUNNING)
    t = time.monotonic()
    engine.stop(fade=False)
    assert engine.join(2) and time.monotonic() - t < 0.3
    assert backend.calls == ["close", "zero"]


def test_live_update_crossfades(rig):
    backend, engine, errors = rig
    go(backend, engine)
    wait_for(lambda: engine.state == RUNNING)
    engine.update([ChannelConfig(level=0, offset=-1)] * 2)
    wait_for(lambda: backend.data[-1][0, -1] == -1)
    assert np.abs(np.diff(np.hstack(backend.data))).max() < 0.02
    assert not errors


def test_single_shot_ends_by_itself(rig):
    backend, engine, errors = rig
    params = {**defaults(ArbitraryFormula.label), "expr": "1+0*t", "length": 0.3, "repeat": False}
    go(backend, engine, ChannelConfig(ArbitraryFormula.label, params, level=1))
    assert engine.join(5) and not errors
    assert np.hstack(backend.data)[0].sum() == pytest.approx(3000 - 250, abs=2)  # minus fade in
    assert backend.calls == ["close", "zero"]


def test_failure_still_clears_and_zeroes(rig):
    backend, engine, errors = rig
    backend.fail_after = 3000
    go(backend, engine)
    assert engine.join(5)
    assert errors == ["cable unplugged"] and backend.calls == ["close", "zero"]
    assert engine.state == IDLE


def test_failed_zero_is_reported(rig):
    backend, engine, errors = rig
    backend.zero = mock.Mock(side_effect=ZeroError("nope"))
    go(backend, engine)
    wait_for(lambda: engine.state == RUNNING)
    engine.stop()
    assert engine.join(5) and "MAY NOT BE AT 0 V" in errors[0]


def test_stop_during_start(rig):
    backend, engine, _ = rig
    go(backend, engine)
    engine.stop()
    assert engine.join(5) and backend.calls == ["close", "zero"]


# --- the real NI backend against the real nidaqmx package, with the driver faked ---

REAL_TASK = nidaqmx.Task


class FakeDriver:
    """Replaces nidaqmx.Task; each task checks attributes against the real classes."""

    def __init__(self, on_demand=True):
        self.log, self.on_demand = [], on_demand
        self.lock = threading.Lock()

    def __call__(self):
        n = sum(e[1] == "create" for e in self.log)
        task = mock.create_autospec(REAL_TASK, instance=True)
        add = lambda what, *a: self.log.append((n, what, *a))  # noqa: E731
        task.out_stream = mock.create_autospec(nidaqmx.task.OutStream, instance=True)
        task.timing = mock.create_autospec(nidaqmx.task.Timing, instance=True)
        task.ao_channels = mock.create_autospec(
            nidaqmx.task.collections.AOChannelCollection, instance=True)
        task.__enter__.return_value = task
        task.__exit__.side_effect = lambda *a: add("close")
        task.close.side_effect = lambda: add("close")
        task.stop.side_effect = lambda: add("stop")
        task.timing.samp_clk_rate = 9999.5
        t0 = []
        task.start.side_effect = lambda: (add("start"), t0.append(time.perf_counter()))
        type(task.out_stream).total_samp_per_chan_generated = property(
            lambda _: int((time.perf_counter() - t0[0]) * 9999.5))
        task.ao_channels.add_ao_voltage_chan.side_effect = (
            lambda name, **kw: add("channel", name))

        def write(data, auto_start):
            if not self.on_demand:
                raise RuntimeError("on-demand not supported")
            add("write", data)
        task.write.side_effect = write
        add("create")
        return task


CHANS = [AOChannel("cDAQ1Mod1/ao0", "NI 9263", -10, 10, 1e5),
         AOChannel("cDAQ1Mod1/ao1", "NI 9263", -10, 10, 1e5)]


@pytest.mark.parametrize("on_demand", [True, False])
def test_ni_backend_sequence(on_demand):
    driver, errors, writes = FakeDriver(on_demand), [], []
    writer = mock.Mock()
    writer.return_value.write_many_sample.side_effect = (
        lambda d, timeout=None: writes.append(d.copy()))
    with mock.patch("nidaqmx.Task", driver), \
            mock.patch("nidaqmx.stream_writers.AnalogMultiChannelWriter", writer):
        engine = Engine(NIBackend(), on_error=errors.append)
        engine.start(CHANS, [DC, DC], [10, 10], FAST)
        wait_for(lambda: engine.state == RUNNING)
        assert engine.rate == 9999.5
        engine.stop()
        assert engine.join(5)
    assert not errors
    what = [(e[0], e[1]) for e in driver.log]
    assert what.index((0, "stop")) < what.index((0, "close")) < what.index((1, "create"))
    created = {e[0] for e in driver.log if e[1] == "create"}
    assert {e[0] for e in driver.log if e[1] == "close"} == created  # nothing leaked
    if on_demand:
        assert (1, "write", [0.0, 0.0]) in driver.log
    else:
        assert not writes[-1].any() and len(created) == 3


def test_never_resets_a_device():
    for path in Path(daq.__file__).parent.glob("*.py"):
        assert not re.search(r"reset_device|self_test|\.reset\(|TaskMode|ABORT", path.read_text())
