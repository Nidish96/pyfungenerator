# pyfungenerator

A PySide6 GUI that turns NI cDAQ voltage output channels into an arbitrary waveform generator.

## Install and run

Needs Python 3.10+ and the [NI-DAQmx driver](https://www.ni.com/en/support/downloads/drivers/download.ni-daq-mx.html).

    pip install .
    pyfungen            # or: python -m pyfungen
    pyfungen --sim      # try it without hardware or driver

Tick the channels to drive, select a channel to edit its waveform, and press Start.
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
| Phase noise | constant-amplitude sine with random phase, see below |
| Arbitrary (file) | CSV / TXT / NPY / WAV, optionally resampled |
| Arbitrary (formula) | e.g. `exp(-5*t)*sin(2*pi*50*t)` |

Phase noise has two models. *Random walk* gives a Lorentzian line whose −3 dB full width is the
bandwidth. *Band-limited phase* modulates the phase with Gaussian noise from 0 Hz up to the
bandwidth, with the RMS deviation you choose.

Level is peak or RMS. Arbitrary waveforms are output directly in volts unless "Scale to level" is on.

## Controls

- **Stop** (Esc): ramps to 0 V, waits until the zeros have been generated, stops and clears the
  task, then writes 0 V to the channels that were used. Takes about the buffer time plus the ramp time.
- **Stop now**: same, without the ramp; queued samples are dropped.
- **Restart**: Stop, then Start from the beginning.
- **Reset**: Stop, clear errors, look for channels again, write 0 V to the ticked channels.
- **Apply changes**: crossfades the running output to the edited settings. Edits do nothing until then.

The task is also cleared and the outputs zeroed when the window is closed, a single-shot waveform
ends, or an error occurs. If zeroing fails, the GUI says so.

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

    pip install .[test]
    pytest
