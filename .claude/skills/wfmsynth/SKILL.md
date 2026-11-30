---
name: wfmsynth
description: Synthesise oscilloscope-realistic waveforms with known ground truth (serial links, analog and CMOS sources, buses, RF and I/Q, optical): compose a chain of impairments, model the acquiring instrument, export HDF5 or Zarr, replay from a recipe. Read TRAPS.md before writing code.
version: 16
---
# wfmsynth

A waveform is an ordered list of ops, each one physical effect: source, then channel, then the instrument that captures it, then store. `ws.IMPAIRMENTS` and `ws.PATTERNS` list what exists.
Check the install from outside any folder named `wfmsynth` (it would shadow the package): `python -c "import wfmsynth; print(wfmsynth.__version__)"`.

Two rules that decide whether the data means anything:
- The sample rate follows the fastest edge (`fs = k / tr_s`, k >= 8), not the symbol rate; the record length follows the pattern period.
- `waveform()` is normalised (about +/-1), not volts. A unipolar source such as `cmos` is already in volts.

| need | read (progressively; do not load them all) |
|---|---|
| a record built end to end, sizing, recipes, export, validation | `REFERENCE.md`: `grep -n "^## " REFERENCE.md`, then read the section |
| the shape of the library, chains that meet, staying current | `GUIDE.md` |
| the silent mistakes | `TRAPS.md`: `grep -n "^[0-9]*\. \*\*" TRAPS.md` lists them; read the ones for your area |

Before writing any code, read TRAPS.md items 1, 2, 4, 8, 16, 17 (units, sizing, exporting), then the items for your area (numbers in TRAPS.md):
units and levels 2, 18, 48. Sizing the grid and rates 1, 4, 10, 17, 23-25, 46. Seeds, randomness and chain mechanics 3, 5, 26-29, 39, 41, 47, 49.
Patterns, events and labels 6, 7, 9, 11, 31, 32. Measuring 12-15. Exporting to a file or instrument 8, 16, 20, 21. Analog, CMOS and buses 19, 22, 30, 42.
RF, I/Q and OFDM 33-38, 43. Optical 40, 44, 45.

Assert the effect, never the call.
