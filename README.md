# pyfungenerator

A PySide6 GUI that turns NI cDAQ voltage output channels into an arbitrary waveform generator.

## Install and run

Needs Python 3.10+ and the [NI-DAQmx driver](https://www.ni.com/en/support/downloads/drivers/download.ni-daq-mx.html).

- **Windows:** double-click `run.bat`
- **Linux:** `./run.sh`

The launcher creates a virtual environment in `.venv`, installs `requirements.txt` into it and starts
the program. Nothing is installed outside `.venv`. The first start needs internet and takes a few
minutes; later ones are quick, and packages are updated only when `requirements.txt` changes. To
start afresh, delete `.venv`.

Add `--sim` (`run.bat --sim`, `./run.sh --sim`) to try it without hardware or driver.

On Debian or Ubuntu you may also need `sudo apt install python3-venv libxcb-cursor0`.

Click a channel to edit its waveform, tick it to output it, and press Start. Ticking a channel also
selects it for editing; the panel below the list always names the channel you are editing.
All ticked channels run in one task at one sample rate, each with its own waveform.

## Waveforms

| Type | Notes |
|---|---|
| Sine | frequency, phase |
| Random | Gaussian (clipped at a chosen σ) or uniform; never repeats |
| Periodic random (multisine) | flat lines at 1/period spacing, random or Schroeder phases |
| Chirp | linear or log, identical every period; active part < 100 % gives a burst chirp |
| Sine sweep | Hz/s or oct/min, one way or up and back, phase-continuous |
| Burst random | Gaussian or uniform, new noise in each burst |
| Narrow-band random | center frequency and −3 dB bandwidth |
| Phase noise | cos(x) with dx = Ω dt + ν dW, see below |
| Arbitrary (file) | CSV / TXT / NPY / WAV, optionally resampled |
| Arbitrary (formula) | e.g. `exp(-5*t)*sin(2*pi*50*t)` |

Phase noise is cos(x), where x follows the SDE dx = Ω dt + ν dW and W is a unit Wiener process.
Enter Ω as Ω/2π in Hz. Enter the bandwidth either as ν (rad/√s) or as the −3 dB full width of the
spectral line, which is ν²/2π in Hz.

Level is peak or RMS, and starts at 0 V on every channel, so nothing is output until you raise it.
Arbitrary waveforms are scaled to Level too, unless you switch "Scale to level" off to output their
values directly in volts.

## Controls

- **Sample rate, block size, buffer**: set before starting. One loop generates a block, writes it,
  waits for room in the buffer, then does the next. Block size is in samples per channel; Auto is a
  fifth of the buffer. The buffer always holds at least two blocks, so a large block lengthens it.
- **Stop** (Esc): ramps to 0 V, waits until the zeros have been generated, stops and clears the
  task, then writes 0 V to the channels that were used. Takes about the buffer time plus the ramp time.
- **Stop now**: same, without the ramp; queued samples are dropped.
- **Restart**: Stop, then Start from the beginning.
- **Reset**: Stop, clear errors, look for channels again, write 0 V to the ticked channels.
- **Live changes** (on by default): edits reach the running output at once, or on Enter for typed
  values, after the buffer time. Level, offset and the frequencies of sine, narrow-band random and
  phase noise glide over the ramp time without interrupting the waveform. Other settings start that
  channel's waveform over, crossfaded. Other channels are not disturbed. Switch it off to collect
  several edits and send them together with **Apply changes**.

The task is also cleared and the outputs zeroed when the window is closed, a single-shot waveform
ends, or an error occurs. If zeroing fails, the GUI says so.

The theme selector at the top right switches between light, dark and the system setting, and is
remembered. It can be changed while output is running.

## Sharing the chassis with other programs

The program never resets a device or chassis; it only stops and clears its own tasks. Other
programs' tasks, such as analog input for monitoring, are left alone. cDAQ chassis generally
support only one hardware-timed analog output task at a time, so if another program is running one,
Start reports a "resource reserved" error.

## Good to know

- If the process is killed or the computer crashes, nothing can zero the outputs: the module may
  hold its last voltage.
- The ramp also fades in the start of single-shot waveforms. Set it to 0 to leave them untouched.
- On an underflow error, raise the buffer time or lower the sample rate.

## Tests

After running the launcher once (on Windows use `.venv\Scripts\python`):

    .venv/bin/python -m pip install pytest
    .venv/bin/python -m pytest
