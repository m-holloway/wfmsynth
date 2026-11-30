# wfmsynth guide

Moved verbatim from `SKILL.md` (GitHub #107), which is now a short index. Where the text below
says "this file", it means `SKILL.md`; the numbered traps are in `TRAPS.md`.

## Setup and where things are

A waveform is an ordered list of operations. Each op owns one physical effect and is a function
from a waveform to a waveform, so a record is their composition and the list of ops is data.

```bash
git clone https://github.com/m-holloway/wfmsynth.git
cd wfmsynth && pip install -e .          # or: export PYTHONPATH=$PWD
python -c "import wfmsynth; print(wfmsynth.__version__)"
```

Python 3.9+, numpy 2.0+, scipy 1.13+. `h5py` only for HDF5 export.

**`REFERENCE.md`, beside this file, has the worked examples** — a record end to end, the sizing
arithmetic, recipes and digests, the pattern registry, chains that meet, I/Q, export, and
validation snippets. Read it before writing code. This file is the shape of the thing and the
mistakes that cost time.

## The shape

```
 bits ─► line code ─► symbols ─► levels ─► waveform
                                              │
  transmitter   tx_ffe · nonlinearity · dcd   │
  timing        ssc · timing · intra_pair_skew┤
  channel       lossy · reflect · crosstalk   │
                cascade · sparam              │
  supply        supply_coupling               │
                                              ▼
  instrument    probe ─► scope ─► sample_clock ─► digitize ─► scope ─► store
                   or: acquire(AcquisitionProfile(...))
                   then, optionally: trigger(pre_s=, post_s=)   keeps the windows a scope would

  a parameter that takes a signal takes a chain:   .crosstalk(aggressor=Signal().carrier(...).lossy(...))
  several named chains are one record:             ws.Channels({...}, shared={...})  +  .use("name")
  a record may be a complex envelope:              .iq("qam16", prbs=15) | .ofdm(...)  ...  .upconvert(fc_hz=)
  or light:                                        .eo() | .laser(start_nm=, stop_nm=)  ...  .photodetect()
  a useful arrangement is a function, not an op:   ws.recipes.hum(...) · multipath(...) · ring(...)
```

Order is physical. A band limit before the sampler is a measurement; after it, an artefact. A
defect placed upstream of a filter that removes it produces a label with no signal behind it.

A chain is a SERIES path with one source and one probe. When several parties share one net and
hand it over — a bus, a backplane, a level translator — that has no expression as a chain:
`Signal.net()` solves the whole network, and `wfmsynth.scenario` compiles its schedule from
"who held the net when". Each driver may bring its OWN chain as its level (`source=`, with a
required `volts=`), so parties with different supplies, output impedances and edge rates share
one solve instead of being summed by hand — and a released driver then contributes nothing
rather than leaving its last level in the next owner's baseline. Elements are lumped R, L and
C, so a hand-over RINGS rather than merely settling: package inductance against node
capacitance is what a scope shows at turn-on and release, and it was the last visible
difference between a synthetic record and a measured one. The protocol above it is yours to
write (`examples/i2c_bus.py`, `examples/multi_driver_bus.py` and
`examples/inductive_handover.py` are worked ones); see `REFERENCE.md`.

## When chains meet

A chain is a line; these let lines meet, and all of them are data in the recipe. `REFERENCE.md`
has each one worked.

- **A sub-chain is a value.** Write it `Signal()` — no seed, no grid — and pass it wherever a
  signal goes (`aggressor=`, `message=`, `by=`, `on=`, `others=`, a `sequence` segment). It
  joins the record under a namespace (`crosstalk/1/aggressor`). `{"from": other.recipe()}`
  embeds another record as rendered instead.
- **Joins.** `combine(other)`; `gain`/`offset`/`gate`/`delay` with `by=` a number or a chain;
  `sequence([...])` and `switch(select=, inputs=)` are sources made of chains.
- **`ws.Channels({name: chain}, shared={name: chain}, seed=, grid=)`** is several channels from
  one recipe; `.use(name)` applies a shared stage or stands for a shared signal.
- **`law(kind, ...)` / `filter(kind, ...)`** are the shapes with no named op; **`trigger(pre_s=,
  post_s=)`** cuts windows from a LONG render; **`ws.tol(nom, pct)`** in place of a number is
  a toleranced part and `sig.unit(seed)` another unit.
- **I/Q.** `.iq("qam16", prbs=15)` starts a complex envelope (the record's domain follows its
  source; `Grid(fc_hz=)` states the centre). `upconvert()` / `downconvert(lpf=dict(pass_hz=))`
  cross to a real passband voltage and back; `dac`, `iq_imbalance`, `iq_offset`,
  `phase_noise`, `freq_offset`, `awgn`, `spur` impair it; `ws.rf` measures it; `ws.read_iq` /
  `ws.to_sigmf` are files. `.ofdm(n_fft=, scs_hz=, cp=, active=)` is the multicarrier source
  (`rf.evm(..., ofdm=)`). `delay`, a complex `gain`, `lossy`, `sparam` and
  `law("saleh" | "rapp")` act on the envelope about `fc_hz`. An op or a measure handed the
  wrong kind of record refuses by name and says what to use.
- **The optical field** is a third domain between `eo()` (or `laser(...)`) and `photodetect()`.
  A `laser`'s field is held in the frame of its own swept carrier, where `delay` makes
  interferometer fringes and `resonator` is a ring; `ws.swept.wavelength_map` is the truth and
  `ws.measure.swept_map` / `transmission` / `resonances` read a record as a bench does.
- **`ws.Segments(chain, n=, arrival=, trigger=dict(...), seed=, grid=)`** is many occurrences
  of a RARE event, each rendered on its own short grid (`grid` is one occurrence's render),
  laid end to end as `trigger(n_segments=)` lays them. `ws.tol(..., per="segment")` draws a
  value per occurrence, `ws.trend("ramp" | "step", ...)` moves one across them
  (`seg.without("trend/*")` removes it), `variants=` makes some another chain;
  `seg.occurrences()` and `ws.segment_params(recipe, op)` are what each one used.
- **`carrier("states", dwell=[...])`** dwells at levels for random times (burst noise, an
  activity schedule for `gate`/`switch`); `ws.states.intervals(events, at=)` is what it drew.
- **`ws.recipes`** is the shipped compositions, each a function returning a visible chain:
  `hum`, `ripple`, `pickup`, `flicker` (for `combine`); `bounce`, `intermittent` (for
  `gate`); `oscillator_startup`, `multitone`, `buck` (sources); `fading`, `multipath` (I/Q);
  `mzi`, `stray_reflection`, `ring`, `gas_cell` (a laser's field).

`sig.summary()` prints any of this as a tree. `sig.roles()` is exactly the randomness the
record draws from, and `sig.contrast(name)` re-rolls one of them alone.

**Do not add an op for an arrangement.** If it can be written as a chain, write a function
that returns the `Signal()` sub-chain. An op is one mechanism nothing else expresses
(`docs/ARCHITECTURE.md`, "What becomes an op").

`ws.IMPAIRMENTS` and `ws.PATTERNS` list what exists; `Signal.stage_kinds()` says which stage each
op in a chain belongs to.

## Not just a serial link

`carrier()` also takes analog and CMOS/PWM sources, and `capture()` starts a chain from a real
file instead of a synthesized one — both take the SAME later ops (`probe`, `lossy`, `events`, …).

```python
g = ws.Grid(fs=10e9, n=4096)   # k = tr_s * fs = 20 below, the k >= 8 rule again
ws.Signal(seed=1, grid=g).carrier("cmos", v_lo=0.0, v_hi=3.3, duty=0.5, f_hz=10e6, tr_s=2e-9)
ws.Signal(seed=1).capture(path="scope.npy")   # a real capture, first op instead of a carrier
```

`probe()` also takes a fuller instrument pack (`compensate`, `l_gnd_h`, `r_term_ohm`,
`coupling="ac"`, `overload_range`/`overload_tau_s`); `open_drain()` takes a `second=` wired-AND
sink; `burst()` gates any carrier on/off (`off="zero"` or `"hold"`); `pass_fet()` is a
gate-controlled switch (off is high-Z unless a body diode clamps it to a stated rail);
`modulate()` is AM/ASK/OOK/FM/FSK/PM, its message a nested carrier spec; `events("clamped_exp",
...)` is a generic rail transient (which standard's pulse numbers apply is the caller's own
registry, same as a PRBS polynomial). None of these add a protocol name or a second builder —
same `Signal`, same one-op-one-effect rule.

## Two numbers decide whether the data means anything

**The sample rate follows the fastest edge, not the symbol rate.** `fs = k / tr_s` with k ≥ 8. A
grid chosen from samples-per-symbol can leave a fraction of a sample across the transition, and
then every rise time, jitter and slew measurement on that record is measuring the grid.

**The record length follows the pattern period.** Folding averages N repetitions and cuts
uncorrelated noise by √N — measured: 256 repeats buys 15.8×, 128 buys 11.4×. Choose the length
from the period, not from a round number of symbols.

## Where the boundary sits

Mechanisms live in the library; standards knowledge does not. A pseudo-random sequence is a
polynomial, a seed and a length — that is arithmetic. Which sequence a given standard names for a
given test has a revision date and a document behind it, so it goes in the registry the caller
populates, and a recipe records both the name and the resolved parameters.

## Staying current

The `version:` in this file's own front matter is the number to compare; the copy in the
repository is the source of truth, so an installed copy can fall behind it. (Do not restate that
number in this paragraph — it was written out here once and was two behind within a month.)
Run this with the same `HOME` the install used:

```bash
sed -n 's/^version: *//p' ~/.claude/skills/wfmsynth/SKILL.md | head -1
curl -fsSL https://raw.githubusercontent.com/m-holloway/wfmsynth/main/.claude/skills/wfmsynth/SKILL.md \
  | sed -n 's/^version: *//p' | head -1
```

On Windows, where there is no `sed`:

```powershell
Select-String -Path "$HOME\.claude\skills\wfmsynth\SKILL.md" -Pattern '^version:' | Select-Object -First 1
```

`skills/install.sh --check` in a clone prints both and changes nothing; `skills/install.sh`
updates in place, and `skills/README.md` has the PowerShell equivalent. Report a difference plainly and offer to update; do not update without asking.
Raise `version` whenever this file changes, or an installed copy is undetectably stale.

## Read next

- `REFERENCE.md` — worked examples for everything above
- `docs/ARCHITECTURE.md` in the repository — why the library is shaped this way, and the rules for
  laying out an archive of many records
- `docs/DATASET-METHODOLOGY.md` — sourcing parameters, marking how good each one is, and the
  sizing arithmetic in full
