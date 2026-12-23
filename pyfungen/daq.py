"""Hardware access.

This module only ever touches tasks it created itself. It deliberately never
resets a device or chassis: that would abort the tasks of every other program
using it.  Outputs are returned to 0 V by writing zeros instead.
"""
from __future__ import annotations

import logging
import time
import warnings
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class AOChannel:
    name: str  # e.g. "cDAQ1Mod2/ao0"
    module: str  # e.g. "NI 9263"
    vmin: float
    vmax: float
    max_rate: float

    @property
    def device(self):
        return self.name.split("/")[0]


class ZeroError(RuntimeError):
    """The outputs could not be confirmed to be at 0 V."""


class NIBackend:
    name = "NI-DAQmx"

    def list_channels(self) -> list[AOChannel]:
        from nidaqmx.constants import UsageTypeAO
        from nidaqmx.errors import Error
        from nidaqmx.system import System

        found = []
        for dev in System.local().devices:
            try:
                chans = list(dev.ao_physical_chans)
                if not chans:
                    continue
                # Ranges come as [low, high, low, high, ...]; use the widest.
                rngs = list(dev.ao_voltage_rngs)
                if not rngs:
                    continue  # current-output module
                vmin, vmax = max(zip(rngs[::2], rngs[1::2]), key=lambda r: r[1] - r[0])
                for ch in chans:
                    if UsageTypeAO.VOLTAGE in ch.ao_output_types:
                        found.append(AOChannel(ch.name, dev.product_type, vmin, vmax,
                                               dev.ao_max_rate))
            except Error as exc:  # e.g. a listed module that is not plugged in
                log.warning("Skipping %s: %s", dev.name, exc)
        return found

    def open(self, channels, rate, buffer_size):
        return NIOutput(channels, rate, buffer_size)

    def zero(self, channels, rate):
        """Drive ``channels`` to 0 V with short-lived tasks of our own."""
        problems = []
        by_device = {}
        for ch in channels:
            by_device.setdefault(ch.device, []).append(ch)
        for device, chans in by_device.items():  # one failing module must not block the rest
            try:
                self._zero_on_demand(chans)
            except Exception as first:
                try:  # some modules only support hardware-timed output
                    self._zero_clocked(chans, rate)
                except Exception as second:
                    log.error("Zeroing %s failed: %s / %s", device, first, second)
                    problems.append(f"{device}: {second}")
        if problems:
            raise ZeroError("Could not write 0 V to " + "; ".join(problems))

    @staticmethod
    def _zero_on_demand(chans):
        import nidaqmx

        with nidaqmx.Task() as task:
            _add_channels(task, chans)
            task.write([0.0] * len(chans) if len(chans) > 1 else 0.0, auto_start=True)

    @staticmethod
    def _zero_clocked(chans, rate):
        import nidaqmx
        from nidaqmx.constants import AcquisitionType
        from nidaqmx.stream_writers import AnalogMultiChannelWriter

        n = max(64, int(rate * 0.05))
        with nidaqmx.Task() as task:
            _add_channels(task, chans)
            task.timing.cfg_samp_clk_timing(rate, sample_mode=AcquisitionType.FINITE,
                                            samps_per_chan=n)
            AnalogMultiChannelWriter(task.out_stream, auto_start=False).write_many_sample(
                np.zeros((len(chans), n)))
            task.start()
            task.wait_until_done(timeout=n / rate + 5)


def _add_channels(task, chans):
    for ch in chans:
        task.ao_channels.add_ao_voltage_chan(ch.name, min_val=ch.vmin, max_val=ch.vmax)


class NIOutput:
    """A continuous, non-regenerating hardware-timed AO task."""

    def __init__(self, channels, rate, buffer_size):
        import nidaqmx
        from nidaqmx.constants import AcquisitionType, RegenerationMode
        from nidaqmx.stream_writers import AnalogMultiChannelWriter

        self.task = nidaqmx.Task()
        try:
            _add_channels(self.task, channels)
            self.task.timing.cfg_samp_clk_timing(
                rate, sample_mode=AcquisitionType.CONTINUOUS, samps_per_chan=buffer_size)
            self.task.out_stream.regen_mode = RegenerationMode.DONT_ALLOW_REGENERATION
            self.task.out_stream.output_buf_size = buffer_size
            # The hardware rounds to a rate it can produce; waveforms must use that one.
            self.rate = self.task.timing.samp_clk_rate
            self.writer = AnalogMultiChannelWriter(self.task.out_stream, auto_start=False)
        except BaseException:
            self.close()
            raise

    def write(self, data):
        self.writer.write_many_sample(np.ascontiguousarray(data, dtype=np.float64), timeout=5.0)

    def start(self):
        self.task.start()

    def generated(self):
        return self.task.out_stream.total_samp_per_chan_generated

    def close(self):
        """Stop and clear the task, releasing its channels and timing engine."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                self.task.stop()
            except Exception as exc:  # the task may already have failed; still clear it
                log.info("Task stop: %s", exc)
            self.task.close()


class SimBackend:
    """Stand-in without hardware (``--sim``): keeps time by the wall clock."""

    name = "SIMULATION (no hardware output)"

    def __init__(self):
        self.level = {}  # last voltage on each channel
        self.zeroed = 0

    def list_channels(self):
        return [AOChannel(f"SimMod1/ao{i}", "Simulated", -10.0, 10.0, 100_000.0) for i in range(4)]

    def open(self, channels, rate, buffer_size):
        return SimOutput(self, channels, rate)

    def zero(self, channels, rate):
        self.level.update({ch.name: 0.0 for ch in channels})
        self.zeroed += 1


class SimOutput:
    def __init__(self, backend, channels, rate):
        self.backend, self.channels, self.rate = backend, channels, rate
        self.written, self.t0 = 0, None

    def write(self, data):
        self.written += data.shape[1]
        self.backend.level.update(zip((c.name for c in self.channels), data[:, -1].tolist()))

    def start(self):
        self.t0 = time.perf_counter()

    def generated(self):
        n = int((time.perf_counter() - self.t0) * self.rate)
        if n > self.written:
            raise RuntimeError("Simulated output buffer underflow")
        return n

    def close(self):
        pass
