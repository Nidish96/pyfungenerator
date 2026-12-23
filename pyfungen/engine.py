"""Output engine: one background thread per run, from start to verified shutdown."""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from .waveforms import ChannelSignal, Crossfade, Program, Silence

log = logging.getLogger(__name__)

IDLE, STARTING, RUNNING, STOPPING = "Idle", "Starting", "Running", "Stopping"
HISTORY = 5.0  # s of output kept for display


@dataclass
class RunSettings:
    rate: float = 10_000.0
    ramp: float = 0.1  # s, fade in / out / between settings
    latency: float = 0.25  # s of signal kept queued ahead of the output
    block: int = 0  # samples per channel generated and written at a time; 0 = automatic

    def sizes(self):
        """``(block, queue)`` in samples. The queue always holds at least two blocks."""
        queue = max(64, round(self.latency * self.rate))
        block = self.block or queue // 5
        return block, max(queue, 2 * block)


class Engine:
    """Streams a :class:`Program` to the hardware.

    ``on_state(state)`` and ``on_error(message)`` are called from the worker thread.
    However a run ends (stop, end of waveform, or any error) the task is cleared
    first and then zeros are written to the channels it used.
    """

    def __init__(self, backend, on_state=lambda s: None, on_error=lambda m: None):
        self.backend, self.on_state, self.on_error = backend, on_state, on_error
        self.state = IDLE
        self.rate = 0.0  # actual rate of the current run
        self._recent = deque()  # last few seconds of blocks written, each (channels, n)
        self._thread = None
        self._lock = threading.Lock()
        self._pending = {}  # channel index -> ChannelSignal to change to
        self._stop, self._abort = threading.Event(), threading.Event()

    @property
    def busy(self):
        return self.state != IDLE

    def start(self, channels, configs, limits, settings: RunSettings):
        if self.busy:
            raise RuntimeError("Output is already running")
        self._stop.clear()
        self._abort.clear()
        self._pending = {}
        self._recent = deque()
        self.rate = 0.0
        self.channels, self.limits, self.settings = list(channels), list(limits), settings
        self._configs = list(configs)
        self._set_state(STARTING)
        self._thread = threading.Thread(
            target=self._run, args=(list(configs),), name="ao-stream", daemon=True)
        self._thread.start()

    def update(self, configs):
        """Change a running output smoothly to new settings; unchanged channels are untouched.

        Raises WaveformError, changing nothing, if any of the settings are invalid.
        """
        new = {i: ChannelSignal(cfg, self.rate, self.limits[i])
               for i, cfg in enumerate(configs) if cfg != self._configs[i]}
        self._configs = list(configs)
        with self._lock:
            self._pending.update(new)

    def stop(self, fade=True):
        """Request a stop; ``fade=False`` skips the ramp and drops queued samples."""
        if not fade:
            self._abort.set()
        self._stop.set()

    def join(self, timeout=None):
        if self._thread:
            self._thread.join(timeout)
        return not self.busy

    def zero(self, channels, rate):
        """Write 0 V while nothing is running."""
        if self.busy:
            raise RuntimeError("Output is running")
        self.backend.zero(channels, rate)

    def recent(self, index):
        """The last HISTORY seconds sent to channel ``index`` of this run."""
        blocks = self._recent.copy()
        return np.concatenate([b[index] for b in blocks]) if blocks else np.zeros(0)

    # --- worker thread ---

    def _set_state(self, state):
        self.state = state
        self.on_state(state)

    def _program(self, configs):
        return Program([ChannelSignal(c, self.rate, lim)
                        for c, lim in zip(configs, self.limits)])

    def _run(self, configs):
        errors = []
        output = None
        try:
            block, target = self.settings.sizes()
            output = self.backend.open(self.channels, self.settings.rate, 2 * target)
            self.rate = output.rate
            self._stream(output, self._program(configs), block, target)
        except Exception as exc:
            log.exception("Output failed")
            errors.append(str(exc))
        finally:
            if output is not None:
                self._set_state(STOPPING)
                try:
                    output.close()
                except Exception as exc:
                    log.exception("Clearing the task failed")
                    errors.append(f"Clearing the task failed: {exc}")
                try:
                    self.backend.zero(self.channels, self.rate)
                except Exception as exc:
                    log.exception("Zeroing failed")
                    errors.append(f"OUTPUTS MAY NOT BE AT 0 V. {exc}")
            if errors:
                self.on_error("\n".join(errors))
            self._set_state(IDLE)

    def _stream(self, out, program, block, target):
        """Strictly serial loop: generate a block, write it, wait for room, repeat."""
        fs = out.rate
        n_fade = round(self.settings.ramp * fs)
        silence = Silence(len(self.channels))
        sig = Crossfade(silence, program, n_fade)
        written = 0
        end = None  # sample index by which the output is at zero, once stopping
        self._recent = deque(maxlen=max(1, round(HISTORY * fs / block)))

        def write():
            nonlocal written
            data = sig.read(block)
            out.write(data)
            written += block
            self._recent.append(data)

        while written + block <= target:
            write()
        if self._stop.is_set():
            return  # cancelled before anything came out
        out.start()
        self._set_state(RUNNING)

        last, moved = 0, time.monotonic()
        while not self._abort.is_set():
            done = out.generated()
            if done != last:
                last, moved = done, time.monotonic()
            elif time.monotonic() - moved > 5 + target / fs:
                raise RuntimeError("The output stopped advancing")

            if end is None:
                if self._stop.is_set() or sig.done:
                    # Fade out, then wait until the zeros have physically been generated
                    # (with some margin for the converter's own delay).
                    sig = Crossfade(sig, silence, n_fade)
                    end = written + n_fade + max(16, round(0.02 * fs))
                    self._set_state(STOPPING)
                else:
                    with self._lock:
                        new, self._pending = self._pending, {}
                    program.change(new, n_fade)
            elif done >= end:
                return

            # Pace on samples generated, not on free buffer space: the module's own FIFO
            # would otherwise swallow seconds of signal at low rates and delay stopping.
            if written - done + block <= target:
                write()
            else:
                wait = min(0.02, block / fs / 4)
                (self._abort if end is not None else self._stop).wait(wait)
