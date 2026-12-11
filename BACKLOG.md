# wfmsynth prioritized backlog

This is the actionable work list for `wfmsynth`. The broader direction lives in
[`ROADMAP.md`](ROADMAP.md); usage guidance lives in [`README.md`](README.md).

The previous backlog mixed active work with long essays for more than forty completed
items. Git history preserves those implementation narratives. This file now keeps only
current work, known limitations, and a compact delivered-milestone record.

## Definition of done

An item is complete when:

1. its public behavior and physical assumptions are documented;
2. a hard assertion in `wfmsynth.validate` checks the claimed physical property;
3. automated tests cover API behavior and compatibility;
4. provenance records any new randomized or approximated values; and
5. existing defaults remain bit-identical unless a deliberate versioned change is stated.

Priority order is: measured fidelity, ground-truth correctness, consolidation, then breadth.

## P0 — canonical pipelines and trustworthy provenance

### #52 The record's head after U-16 — a lead-in the composer renders and discards

**Status:** DELIVERED in `compose.py` as `Signal(lead_in=...)` / `.with_lead_in()`, default OFF
(off is byte-identical: 7 of 7 sampled chains, waveform and recipe hash). See the closing
notes at the end of this item for what it did and did not fix. **ON BY DEFAULT from 0.49 (#109)**,
with `acquire` and `events` supported, true symbol history, a guard that opens at the pattern's
DC level, and a tail guard only as long as the chain reaches forward; the measurements below
describe the opt-in form it grew from.

U-16 made every frequency-domain stage a LINEAR convolution: the response to the record's last
samples no longer wraps onto its first. That is the correct convolution, and it has a
consequence that has to be owned somewhere. Before sample 0 there is now a quiescent line, so a
record that begins mid-pattern begins with a TURN-ON EDGE — the line was never high before the
capture started. A real deep-memory capture is a window on a link that was already running and
has no such edge.

*Since 0.48.0 (#100) the line is no longer quiescent at sample 0 but held at the record's first
sample, so a record that idles at a level has no turn-on edge; one that begins mid-pattern
still lacks the pattern's history, which is what the lead-in supplies. The measurements below
are of the zero-padded form (`physics.zero_edges()`).*

Three measured consequences, on the shipped full-chain recipe (carrier -> channel -> reflection
-> timing -> supply -> crosstalk -> front end -> converter -> export):

- the turn-on is a step in the record's periodic extension, and an unwindowed whole-record FFT
  spreads it flat: the 11-bit stored record's stop band reads **−165.3 dB/Hz instead of its
  lattice's −182.1**. `validate.py`'s floor instrument now windows, which recovers −182.3 and
  still recovers both constructed quantisation floors to 0.03 dB — but a downstream consumer
  measuring the record's PSD without a window will see the edge.
- `scope(kind="brickwall")` is still a CIRCULAR frequency-domain stage, so it rings on that step.
  The overshoot lands on the record's LAST samples at **6.8 % above** anything the link does, and
  the ranged 11-bit code count falls from **1949 to 1830**, outside the 1851–2035 band the three
  real captures set. `validate.py` trims 1024 samples off each end to measure the interior.
- a zero-phase (non-causal) stage additionally rolls the record's TAIL off, because its
  pre-cursor reaches for samples past the end that are not there.

**Done when:** a chain renders `guard` extra samples of the same pattern before the record (and,
for a non-causal stage, after it), applies the channel, and discards the lead-in — so the
delivered record is a window on a running link and carries neither a turn-on nor its ringing;
and `validate.py`'s edge trims and windows are no longer load-bearing.

Sizing it needs no new estimate: `physics.response_extent` already measures exactly how many
samples the lead-in has to be.

**What was delivered, measured.** `Signal(lead_in=True)` renders `guard` extra samples of the same
pattern before the record and after it, runs the chain on the longer record and delivers the middle;
the guard is `physics.response_extent` on the chain's own combined impulse response (the LTI ops
applied to a unit impulse), rounded UP to a whole UI so samples-per-UI (`n/n_ui`, exact rational)
cannot move. On an exactly periodic constructed record whose steady-state answer is `np.convolve`'s
and nothing of ours, a 5-UI lead-in recovers the WHOLE record to 4.4e-16, where the same record
without one is wrong by 0.696 of a +/-1 signal in 106 samples split across its two ends. The sizer
recovers a closed-form extent exactly (a lumped reflection's echo train: measured 433 = 2*td*k_max+1).
On the shipped chain, with NOTHING TRIMMED: the ranged 11-bit code count is 1950 against 1840
(1851-2035 is the band the three real captures set), the Hann-windowed stop band is -0.02 dB on its own
lattice's `q**2/12` and +3.02 dB with dither, and the brickwall's 6.2 % edge overshoot is gone.
`validate.py`'s 1024-sample edge trim is removed. The guard is also floored at the SOURCE's own
settling (`32 * tr`), which no impulse probe can see because a carrier is not a filter of the record --
without that floor `lead_in='auto'` is zero on a chain whose other ops are all memoryless, and the
record's last edge stays missing.

**What it costs.** The render is `(n + lead + tail)/n` longer, and the extent probe adds a few FFTs.
Measured on a 1 M-sample record at 256 GSa/s: a grid-consistent carrier (16 samples/UI) pays 1.087x
the samples and 0.28 s against 0.10 s; the shipped recipe's 32-UI carrier pays 1.312x and 0.18 s
against 0.09 s -- more, because its rise time is 4,915 samples (`tr_frac` of a 32,768-sample UI) and
the source's own settling floor is what sizes it, not the channel.

**Three things it also fixed that the item did not name.** (a) The record's LAST samples were wrong
before any channel at all: `physics._shape_edges` is `sosfiltfilt`, whose padding invents the samples
past the end, so a constructed record's final falling edge was simply MISSING -- its last four samples
read 1.0/1.0/1.0/1.0 where the running link's are 0.961/0.824/0.568/0.204 (0.796 of full scale, 68
samples across the two ends). A lead-in delivers them to 0.0e+00. (b) The vertical: `store`/`digitize`
with an automatic full scale must range to the DELIVERED WINDOW, not to the guard -- ranging to the
guard gives 1850 codes against 1950, i.e. the same defect wearing a different hat. (c) #54's wrap is
confined to the guard (see #54).

**What it does NOT fix, stated so nobody re-discovers it.** The record's stop band read on an
UNWINDOWED whole-record periodogram is still not `q**2/12`, and a lead-in makes it worse, not better:
a window on a running link starts and ends mid-pattern, so its periodic extension has a step of order
the signal amplitude (measured |x[-1]-x[0]| = 1.13 against 0.15 without a lead-in) and a rectangular
window leaks it flat across the band (+7.4 dB at n = 1 M, +3.1 dB at n = 65 k, against +0.00 / +0.12 dB
Hann-windowed). This is not a defect the lead-in should chase: REAL captures are windows on running
links and are not periodic either, so a window is the correct instrument for any record's PSD. The
only reason a rectangular window ever worked here is that the pre-U-16 circular convolution made
records exactly periodic. `validate.py`'s floor and centroid instruments stay windowed for that
reason, and that is no longer a workaround.

**Not covered, deliberately.** A lead-in REFUSES `events`, `drift`, `acquire`, `digitize(n_out=)` and
every record-fraction knob (`td_frac`, `fc_frac`, `f0_frac`, `dfe(phase=)`), because a lead-in moves
the record's origin and lengthens the record those fractions are fractions of -- see #55.
*Since 0.49 (#109) `events` and `acquire` are accepted; the rest are still refused (#55, #110).*

### #53 `_op_lossy` and `_op_resonant` drop the `linear` and `guard` keywords

**Status:** DELIVERED. Both ops now forward `linear` and `guard` (and `method`, the block-path
choice added by the performance work), so the linear-vs-circular comparison is runnable from a
recipe and a caller who knows their channel's impulse-response length can state it. Pinned by
`tests/test_signal_method_recipe.py::test_linear_and_guard_also_reach_the_op`. Existing recipes
gain no key and render identically.

`compose._op_lossy` whitelists the keys it forwards to `physics.lossy_channel`, so a recipe
cannot ask for `linear=False` (the pinned-length circular convolution) or set `guard=`. The
same is true of the other frequency-domain ops. That makes the U-16 comparison impossible to do
from a recipe, and it means a caller who knows their channel's impulse-response length cannot
skip the probe. Add both keys to the whitelist and to the recipe schema.

### #54 `scope`/`brickwall` and the other frequency-domain stages outside `physics`/`sparam`
still wrap

**Status:** Open. Owner: whoever owns `instrument.py`.

U-16 covered `physics.lossy_channel`, `physics.resonant_reflection`, `sparam.sparam_channel`
and `sparam.cascade_channel`. `instrument.scope`'s frequency-domain kinds (`brickwall`, the
Gaussian mask) are still `irfft(rfft(x) * H)` at the record length and still wrap. They are
also the stages that now ring on the head that #52 describes. `physics.apply_transfer` is the
shared implementation; pointing them at it is the whole change.

**Measured against the lead-in (#52), because "a lead-in makes it harmless" is a claim, not a fact.**
The shipped 1 M-sample chain through the same 32 GHz brickwall, applied circularly and applied as a
linear convolution, differs by **362 LSB** of an 11-bit record INSIDE the delivered record with no
lead-in. With an auto-sized lead-in (163,840 samples each end) the difference inside the delivered window is
**0.005 LSB**, and 0.027 LSB at 16,384 samples of guard -- a fortieth of a code or less, so it cannot
move a stored code except on a rounding tie. Guard sweep on a second 1 M record on the same grid (a 65,536-UI carrier, so the guard quantum
is 16 samples rather than 32,768): no lead-in 220 LSB; guard 4,096 -> 0.086 LSB, 16,384 -> 0.027,
45,840 -> 0.014, 131,072 -> 0.006. The wrap falls only as ~1/guard, because the stage's impulse
response is a sinc -- 243,269 samples long at -100 dB, a quarter of the record -- which is also why
containing it fully is not the bar; being under one code is.

So: a lead-in CONFINES this defect to the samples that are thrown away; it does not fix the stage.
The 362-LSB error is still there, in the guard, and every caller who uses `scope(kind="brickwall")`
or the Gaussian mask WITHOUT a lead-in still receives it. This item stays open, and it is the single
biggest remaining reason a record needs a lead-in at all.

### #55 The ops a lead-in refuses: shift the record's origin instead of rejecting

**Status:** PARTLY DELIVERED in 0.49 (#109). `events` anchor on the window (positions, the mask
and `EventList` are the record's own), and `acquire` resamples the window from the extended render
and stores exactly it. `ac_couple(fc_frac=)` and the other fraction knobs still have absolute-unit
equivalents, and the refusal names them. Still open: `drift`, `digitize(n_out=)` and `dfe(phase=)`.
The `np.ptp` note below is resolved for `crosstalk` (refused under a lead-in, history in #110) and
`open_drain` (window-ranged with `agc`, `store` and `digitize`). `impairments.drift(kind="dc")`
remains. Owner: whoever owns `compose.py` (`_LEAD_REJECT` / `_LEAD_RELATIVE`).

*The text below is the original framing.*

`Signal(lead_in=...)` refuses five things rather than silently changing what they mean, and each is a
real gap:

- `events` places a mechanism at an absolute position in the record; a lead-in moves the origin, so
  every anchor (`sample`, `t`, `frac`, and the realized times `EventList` reports) needs shifting by
  the lead-in and the mask needs slicing to the window. This is the one that matters most -- a fault
  dataset cannot use a lead-in today.
- `drift`'s profile is defined ACROSS the record ("0 to 1 over the capture"), so a guarded render is a
  different drift; it needs to be told the window rather than the array.
- `acquire` resamples onto a second rate, so the guard's sample count is not the record's; the window
  has to be sliced on the OUTPUT rate.
- `digitize(n_out=)` changes the record length for the same reason.
- the record-fraction knobs (`reflect(td_frac=)`, `resonant_reflect(td_frac=/f0_frac=)`,
  `ac_couple(fc_frac=)`, `dfe(phase=)`) are fractions of a record the lead-in lengthens. These have
  absolute-unit equivalents already; the refusal names them.

Also unfixed, and NOT refused because it only changes an amplitude scale: ops that scale themselves by
`np.ptp(x)` of the whole array -- `physics.crosstalk`'s coupling and `impairments.drift(kind="dc")` --
see the guarded render's span, not the window's, and the guarded span is larger by whatever the turn-on
does. Only `store` and `digitize` are window-ranged today (`_LEAD_WINDOW_RANGED`). Threading the window
into those primitives is a `physics`/`impairments` change, not a composer one.

### #56 A dataset-wide lead-in policy, and whether it should be the default

**Status:** DECIDED in 0.49 (#109). The default renders history for pattern carriers wherever it can
be known and measured, and falls back silently elsewhere. The concern about advancing the pattern
no longer applies: the guard holds the symbols that really preceded the window, so a record keeps
the symbols it had without a lead-in. Pinned recipes are safe because a recipe without a `lead_in`
key replays as switch-on. A dataset needs no `lead_in` argument now, and the naming hazard below is
still real for anyone who passes one.

*The text below is the original framing.*

`lead_in` is off by default, because turning it on changes every rendered record and this kernel is
pinned by SHA and diffed sample-for-sample downstream. But a record without one is a record that begins
on a step no link makes, and #52's measurements say the cost of the truth is 6 % of the render for a
typical chain (1.062x-1.125x on the shipped recipe). The decision that has to be made deliberately,
with a version label: which datasets are rendered with a lead-in, and whether v5 flips the default. Note
that a lead-in ADVANCES the pattern by `lead_ui` symbols (the history has to be genuine), so a v4 record
rendered with one is not the same record -- unless the lead-in is a whole multiple of the pattern's
period, in which case the symbols are identical and only the history is added. A dataset that wants both
should size its lead-in up to the next multiple of its pattern period.

One naming hazard to settle before wiring this up: the standard-specific dataset generator already
has a `lead_in` (and a `LEAD_IN_UI`) meaning *unit intervals of warm-up an analysis SKIPS when
scoring*. `Signal(lead_in=...)` means *samples of extra record the composer RENDERS and discards*.
They are different quantities in different units, and passing one to the other would be silently
accepted (an integer is honoured as samples, rounded up to one UI). Whoever wires a dataset to a
lead-in should pass `Signal(lead_in=True)` and read the resolved lengths back from `lead_plan()`
rather than sharing a constant between the two.

### #57 The zero-phase filters still left in the kernel, outside `instrument.py`

**Status:** Open. Owner: whoever owns `physics.py`, `grammar.py`, `pam4.py`, `impairments.py`.

`instrument.scope_bandwidth` and `instrument.probe_loading` are now single-pass causal by
default, and the ANALOG/DIGITAL distinction is explicit (`instrument.ANALOG_KINDS` /
`DIGITAL_KINDS`, and asking a digital kind for a causal form raises). The same `sosfiltfilt`
pattern is still live in four files this change did not own. Each one below is MEASURED, and
they are not all defects — the distinction is whether the stage claims a corner or a delay.

**Defects: a stated corner that is not the realised corner.**

- `physics.ac_couple` — a coupling capacitor is a physical single-pole high-pass, and this one
  runs `butter(1, ..., 'high')` through `sosfiltfilt`. MEASURED on `fs=256e9`: asked 2 GHz →
  realised 3.107 GHz; asked 5 GHz → 7.756 GHz; asked 200 MHz → 310.5 MHz. **1.5537x, 1.5512x,
  1.5527x** — the constant `1/sqrt(sqrt(2)-1)` of a squared first-order response. A single
  forward `sosfilt` of the same design realises 2.002 GHz for a 2 GHz request (1.0010x). It
  also has no group delay, where a real coupling network's is not zero.
  `tests/test_no_fabricated_data.py` holds `ac_couple` to 2x, so it passes at 1.55x; tightening
  that row to 1.02 like the `scope` rows is the check that closes this.
- `impairments.py:193` — a bandwidth-limiting impairment, `bessel(4, U(0.2, 0.45))` through
  `sosfiltfilt`, so the realised corner is roughly half the drawn one and every
  domain-randomised record is band-limited to a different number than the one recorded in its
  provenance.

**Also zero-phase, and it is edge shaping, which the library already calls a causality
violation.** `physics._shape_edges` has a `causal=` flag and it still DEFAULTS to `False`;
`grammar.py:35`, `grammar.py:119` and `pam4.py:62` reimplement the same zero-phase shaping with
no flag at all. `compose.py`'s lead-in comment already records that this shaping "invents the
samples past both ends".

**Not defects, and worth saying so rather than converting them uniformly.** `physics.py:681`
and `physics.py:904` smooth a random sequence into coloured phase noise, and `grammar.py:80`
and `grammar.py:104` shape synthetic-family envelopes. None claims a corner, a delay or
causality; zero-phase smoothing of a noise process is a legitimate choice, and a
`grammar`/`validate` fixture is not an instrument stage. The three `sosfiltfilt` calls left in
`validate.py` (lines 116, 129, 441) are source fixtures for that reason and are commented as
such.

**Done when:** `ac_couple` realises the corner it is given to 2 %, with the old response
reachable and pinned; `impairments.py:193`'s drawn bandwidth is the realised one; the
edge-shaping default is decided one way with a hash to show what moved; and each remaining
`sosfiltfilt` carries a one-line note saying which of the two categories it is in.

### #58 `probe_loading`'s exact pole is applied CIRCULARLY

**Status:** Open. Owner: whoever owns `instrument.py` — deliberately not taken with the
zero-phase fix, because it changes different arithmetic.

`probe_loading(causal=True)` divides the record's `rfft` by `1 + j*f/fc`, which is a circular
convolution: the pole's response to the record's tail lands on its head. It is exact in
magnitude and phase (5.3e-15 dB, 7.1e-15 deg), which is why it was kept as-is — the
closed-form gate in `validate.py` and `tests/test_acquisition_path.py` measures a whole-record
tone, and a linear application would show edge effects there instead of the exactness. The
pole's time constant is 22.5 ps at R=50, C=0.45 pF, so the wrap is small on any long record,
but it is not zero and it is the same class of defect U-16 removed everywhere else. This is
the same family as #54 (`brickwall` and the Gaussian mask, both still circular).

**Done when:** the pole goes through `physics.apply_transfer`, the exactness gate is restated
as a measurement on the record's interior, and the move is quantified in LSB of an 11-bit
export both with and without a lead-in — the way #54 quantified its own.

**ATTEMPTED AND BACKED OUT, with the measurement, so it is not re-attempted blind.** The move
to `apply_transfer` was made and reverted. It is not a free correctness win — it costs
**0.051 dB and 1.42 degrees** across f/fc = 0.25..4, against the 5.3e-15 dB / 7.1e-15 deg the
circular form delivers.

The reason is structural rather than a matter of tuning, which is the part worth recording: an
ANALOG pole does not vanish at Nyquist (|H| = 0.032 there at fs = 400 GSa/s, fc = 6.37 GHz), so
the sampled impulse response carries a **1/k tail, not exp(-k/tau)** — MEASURED |h[k]|/peak =
4.7e-3 at k=50, 2.0e-4 at k=500, 5.0e-6 at k=20000, still 1.4e-6 at k=60000. A linear
convolution truncated to the record's own length must discard that tail, and the error it
leaves does NOT fall with a bigger guard: identical at `guard=n` and `guard=4n`, because the
truncation is at the OUTPUT length, not the guard. The circular form reproduces H exactly by
construction and has no such term.

So the trade is: a wrap that corrupts about five time constants at the record's HEAD (and which
`Signal.lead_in` already renders and discards) against 0.05 dB and 1.4 deg across the WHOLE
record. On any record long against the pole the circular form is the more faithful of the two,
and that is why it stays. Anyone revisiting this should either keep the exact pole and attack
the cost differently, or state plainly that 0.05 dB is acceptable for this stage.

There is a performance motive that is now also answered. A raw-length transform is what an
AWKWARD record length pays for here: MEASURED, a 2,097,143-sample record (prime) spent 278 ms
in this stage against 24 ms at 2**21 — an **11.6x** penalty, and the whole of that chain's 3.3x.
An exact DFT at a prime length cannot be made cheap (Bluestein already costs ~8x), so the only
escape is to stop demanding one, which is the semantic change above. Record lengths with small
prime factors (2**k, 10**k, and the 40 M = 2**9 * 5**7 a deep capture actually uses) are 5-smooth
and pay none of it, so this is a tail risk rather than the common case.

### #27 Unify `Signal.digitize()` with `instrument.digitize()`

**Status:** Open.

The composer's `_op_digitize` and `instrument.digitize()` independently implement ADC
stages. The instrument path has the canonical order:

```text
noise -> interleave mismatch -> clipping -> quantization
```

The composer uses separate role-based random streams and currently omits clipping. Delegation
must retain those independent streams so `Signal.contrast()` remains a valid controlled
ablation.

**Done when:**

- `Signal.digitize()` delegates to one canonical instrument pipeline;
- noise and interleave role streams remain independently rerollable;
- clipping is available through the composed path;
- recipe round trips and contrastive-pair assertions pass; and
- any intentional output change is documented as a versioned compatibility change.

### #48 Refactor `deep_capture()` onto generalized acquisition

**Status:** Open.

`pam4.deep_capture()` still owns a fixed PAM4-specific digitization path. General acquisition
now exists in `AcquisitionProfile`, `Signal.acquire()`, and `acquire_record()`.

**Done when:**

- `deep_capture()` is a segmented PAM4 dataset preset over the generalized acquisition
  stages;
- segment labels, `needle_idx`, `group_id`, and default array shapes remain stable;
- the shared-link defect model remains intact;
- acquisition settings and realized rates appear in provenance; and
- compatibility tests prove whether defaults are bit-identical or explicitly migrated.

### #49 Absolute and realized transmitter rise time

**Status:** Partial. The former B2 silent-clamp bug is fixed: low samples/UI now produces a
visible warning and validation covers the floor. Absolute rise-time input and recipe
reporting are still missing.

At low samples/UI, a requested fractional rise time can be below the representable limit.
Clamping is physically necessary; hiding the realized value is not.

**Done when:**

- carriers accept `tr_ps` when a `Grid` is present;
- recipes record requested rise time, realized rise time, and whether clamping occurred;
- the fractional `tr_frac` path remains compatible;
- validation shows realized rise time follows requests over the usable range; and
- unrepresentable requests remain visible and never produce a response below the sampling
  limit.

### #51 Make named impairments and domain randomization length-aware

**Status:** Open.

`domain_randomize()` still draws some nuisance arrays at the legacy global length `N=4096`.
Passing a valid waveform with another record length can fail with a shape mismatch, which
conflicts with the library's general rate/record-length parameterization.

**Done when:**

- every nuisance and named impairment infers length from its input array;
- default 4096-point output remains bit-identical;
- tests cover shorter, default, and deep-memory inputs; and
- `generate()` behavior and labels remain unchanged.

## P1 — standards and missing instrument distinctions

### #46 Full 8b/10b coding

**Status:** Open.

Current `dc_balanced()` is an 8b/10b-style block-inversion helper, not a standards-complete
8b/10b codec. Current 64b/66b scrambling is implemented; 128b/130b is not.

**Done when:**

- 5b/6b and 3b/4b tables are implemented;
- running disparity and K control characters are supported;
- encoded streams satisfy run length <= 5 and remain DC-balanced;
- decoding round-trips valid input bytes and control symbols; and
- arbitrary encoded symbols drive `Signal.symbols()` end to end.

### #50 Trigger jitter distinct from timebase jitter

**Status:** DELIVERED in 0.46.0 as `trigger(jitter_s=)` (role `trigger/<i>`), with #85.

`timebase_jitter()` models sample-clock uncertainty. Trigger jitter is one draw per trigger that
moves the whole window: a single record is moved, not smeared, and averaging smears. Both are
hard checks in `wfmsynth.validate`.

**Done when:**

- the API states exactly which alignment varies and which samples remain unchanged;
- repeated acquisitions exhibit the requested trigger-position distribution;
- single-record sample-clock jitter remains a separate effect; and
- validation distinguishes trigger movement from edge smearing.

## P2 — evidence-ordered fidelity work

Do not implement these in list order by intuition. First compare synthetic and measured
captures with `separability()` and realized metrics, then promote the strongest observed gap
into a scoped item with a definition of done.

Candidate areas:

- mixed-mode Touchstone handling for differential channels;
- a fuller causal dielectric model;
- explicit connector/via/stub networks;
- dual-Dirac and target-BER jitter products;
- ground bounce, EMI, and intermodulation;
- additional standards-flavored carrier recipes;
- the rest of a switched-mode converter: diode (DCM), C+ESR ripple, skip/PFM. The
  synchronous, ideal-capacitor case shipped in 0.46.0 as `recipes.buck`, one `net` op, which
  needed no lead-in closed form (#91); and
- distribution-level regression against versioned measured datasets.

## P3 — dataset tooling and scale

These improve production workflows but do not outrank demonstrated fidelity gaps:

- dataset manifest and schema versioning;
- NPZ, Parquet, and HDF5 export helpers;
- batched/parallel generation;
- memory-mapped long-record output; and
- optional accelerated backends after profiling.

### `dataset()` returns no labels, and the label path is undocumented

**Status:** Open. Found by reviewing the library as an ML engineer would use it — the primary
audience named in `README.md`'s own opening.

`ws.dataset(build, n, seed)` returns `(X, recipes)`. There is no `y`. Someone building a
classifier — the README's own first example prompt is "200 records, half with excess loss,
labelled" — has no documented route, and the obvious one is wrong:

```python
LABELS = []
def build(rng): LABELS.append(int(bad)); ...      # order-dependent, silently misaligns
X, recipes = ws.dataset(build, 40, seed=0)
```

The GOOD path already exists and is written down nowhere: the label is recoverable from the
recipe, because the sampled knob values are baked into the ops.

```python
loss = [o for o in r["ops"] if o["op"] == "lossy"][0]["loss_db"]
```

That is exactly the property `dataset()`'s docstring already claims ("the SAMPLED values are
baked into the Signal's ops, hence recorded"), and it is the honest labelling route: the label
is read from the same artifact that reproduces the record, so it cannot drift out of alignment
with it.

**Done when:** the recipe→label idiom is documented with a worked example, and/or `dataset()`
takes an optional `label=` callable receiving the Signal and returning a dict per record. Prefer
the documented idiom first — it needs no API and teaches the right mental model.

**Do NOT** add `make_dataset(n=1000, defect="glitch")`. Choosing physical parameters on the
user's behalf crosses the boundary `CONTRIBUTING.md` and `DATASET-METHODOLOGY.md` both draw.

### ~~The README is a reference manual wearing a README~~

**Status: DONE.** 867 lines and 47 sections -> 442 lines and 21, with the 31 per-feature recipes
in [`docs/COOKBOOK.md`](docs/COOKBOOK.md).

Two passes. First the ORDER: it used to be pitch -> "Working with an agent" (~60 lines of skill
installation) -> "Install and verify" -> first waveform, so someone who wanted `pip install`
scrolled past a page about agent tooling. An ergonomics review and a target-user review flagged
that independently, which is the signal worth trusting.

Then the SPLIT, cut at "Instrument / ADC model". Everything before it is orientation — the two
numbers that decide whether a record means anything, the pattern-vs-registry scope boundary,
absolute units, provenance, ground-truth-as-measured — and everything after it is "how do I do
X". The README is now the thing someone reads once; the cookbook is the thing they come back to.

Both moves were verified as MOVES: the multiset of lines is unchanged across the two files, so
nothing was rewritten under cover of shuffling, and a link checker confirms every relative path
still resolves (the split broke one, `examples/events.py`, which needed `../` from `docs/`).

### Two smaller quality gates worth having

**Status:** Open, both cheap.

- ~~A suffix→dimension gate over `OP_KEYS`.~~ **DONE** —
  `tests/test_unit_suffix_convention.py` freezes the 86 unit-suffixed parameter names, so a new
  one fails until it is declared, which is the moment to check its suffix is honest. `gamma_s`
  is the single declared exception, and a tripwire fails if a second is ever added — one is a
  quirk, two means the convention has stopped carrying its weight. A unit type system was
  considered and rejected: 171 of 257 parameters are dimensionless, and `Grid` already owns the
  conversions.
- **`validate.py` prints margins but never collects them.** Each of its 310 checks hardcodes its
  own threshold inline, so there is no inventory of how much headroom each physical claim
  actually has — and therefore no way to see a claim drifting toward its bound before it breaks.
  Emitting the margins as machine-readable output would make that visible.

### ~~Two thirds of the shipped examples break the library's own `k >= 8` rule~~

**Status: DONE.** All twelve demos satisfy the rule; `tests/test_examples_run.py` now gates it
plainly ("no demo may warn") instead of carrying a debt list.

Kept because what it cost is worth knowing. Eight of twelve took the default `tr_frac=0.15` on
2.3–10 samples/UI, and those cannot both hold: a 15 %-of-UI edge needs ~53 samples/UI to resolve
at k = 8. Every fix therefore had to choose a slower edge (`tr_frac=0.5`) at a higher rate, and
that changes what a demo shows — which is why it was ranked by cost and done in three passes
rather than silenced in one.

Three findings came out of it that the warning had been hiding:

- **`ground_truth.py` was understating the effect it exists to teach, by 3x.** The
  contour-vs-sigma eye divergence read **0.034** at 4 samples/UI and reads **0.103** at 16. It
  also printed a flat `0.00 samples` sampling phase, because there was no sub-sample resolution
  for `best_phase` to find — a number that looked like a result and was an artifact.
- **Three examples hardcoded a samples-per-UI divisor** (`g.n // 4`, `g.n // 8`) rather than
  deriving `n_ui` from `grid.samples_per_ui`. Those silently contradicted their own grid the
  moment the rate changed — in `provenance.py` the stated `baud=112e9` was decorative, since the
  carrier rendered at 8 samples/UI regardless. All now derive it.
- **Raising `fs` costs no runtime**, because `n` is fixed: it trades UI count for edge
  resolution. The "4x fs" cost in the old debt list described needing 4x the samples to hold the
  UI count, which none of these demos needed.

`touchstone_channel.py` additionally needed its synthetic response widened to span DC..Nyquist,
since a measured response must cover the band it is applied to at BOTH ends or `sparam` refuses.

### #72 Shared nets: the tiers not yet built

**Status:** Tier 1 DELIVERED (`wfmsynth/net.py`, `Signal.net`). This is what remains.

Delivered: nodes, rails, lumped R, L and C, Thevenin drivers with a scheduled output
conductance, a schedule of absolute-time events against stable ids, several probes off one
solve, and an exact closed-form solution per configuration. `open_drain_line` is reproduced to
2.2e-15.

**Deferred, in the order they are likely worth having:**

1. **Transmission lines and `sparam` blocks inside a net.** This is the case the lumped tier
   cannot represent AT ALL, rather than represent slowly, so it is the one that earns the
   frequency-domain solve the issue originally proposed first. **Static half DELIVERED (#117,
   `wfmsynth/network.py`, `Signal.network`):** lossy lines in a branched network that does not
   switch. Still deferred: the join with a schedule (solve per state, reduce to a Thevenin model
   at the switched nodes), several sources and rails, Touchstone N-port blocks, coupled lines. The tier order was inverted
   deliberately — see the note below.
2. **Voltage-dependent (nonlinear) laws**, named with parameters rather than callables so a
   recipe stays JSON-able. Needs the time-stepped tier the issue describes.
3. **Sub-nets** — a block with ports instantiated several times, for several identical devices
   on one net.
4. **Driver and element state intervals emitted as events**, in the existing events vocabulary,
   so a labelled defect can have a physical origin.
5. ~~**A driver whose VOLTAGE follows the incoming waveform.**~~ **DELIVERED** — see the
   section below. It was indeed the zero-order-hold recurrence predicted here, but in the
   modal basis rather than on the node voltages, which keeps it one `lfilter` per mode instead
   of a per-sample loop and lets an interval that does not move route back to the closed form
   bit-for-bit.
6. ~~**Inductors.**~~ **DELIVERED** (#74) — see the section below. `{"kind": "l"}` with an
   optional series `ohm`, its current in the state vector, and a line reachable as a lumped
   ladder. Item 1 above is NOT closed by it: a ladder is an approximation with a measured error
   and a section count that grows as the 1.5 power of the line's length in rise times, so a
   distributed element is still the distributed tier's job.

**Why the tier order was inverted, since the issue proposed the frequency-domain solve first.**
For a LUMPED switched net the closed form is exact: between events the network is constant, the
symmetric generalised eigenproblem decouples it, and continuity across a switch is the capacitor
voltages carried forward. There is no step size, no guard time and no periodicity assumption —
the three things a frequency-domain solve of a switched network needs, and the reason the
issue's own prototype quotes 0.2 % of swing rather than an equality. The frequency-domain tier's
real advantage is distributed elements, which tier 1 does not have; it should arrive with them.

**Also unresolved, from the issue's own Open Questions:** stage rank. `net` is registered as
`channel`. It does contain sources, but every alternative read worse: it sits where a channel
sits, it is refused a lead-in like `events`, and a new rank would have to be ordered against the
existing five for no behaviour that depends on it.

### #73 Scenario layer: what the tier-1 answers were, and what is deferred

**Status:** DELIVERED (`wfmsynth/scenario.py`, `Signal.net(holds=, agents=)`,
`examples/i2c_bus.py`). `Hold`, `Agent`, `schedule`, `merge_holds`, `hold_windows`, and the
`g` / `src` event vocabulary in the solver.

**The issue's three open questions, answered:**

1. *Module placement — with the net op, or a small module returning an event list?* A separate
   module. `net` is a solver and this is pure data to data with no numerics: keeping them apart
   means the layer is testable and usable without a solve, and `net` keeps its plain-list
   interface for anyone generating a schedule some other way. The one import it does take from
   `net` is `sample_at`, so the boundary rule is written once.
2. *Should the shelf-like `then` be a named driver behaviour instead of timed events?* Timed
   events. A named behaviour would hide a time-varying element behind a stage that guarantees
   a closed-form solve, and the whole value of `net` is that the exactness claim is checkable.
   Timed rows are inspectable, JSON-able and land in the recipe.
3. *Emit holds into the existing events/labels vocabulary directly?* No — into **windows**, not
   events. An `Event` is a point defect with a mechanism `kind`; a hold is an interval with an
   owner. `hold_windows` emits the `{i, start, stop, center}` dicts `events.label_windows`
   already consumes, so holds join measured attributes without either vocabulary bending.

**Deferred, in the order they are likely worth having:**

1. **`gate` and `relax`** — a turn-on slew and a settle toward another strength. Both are
   elements that vary *during* an interval, which is the one assumption the closed form rests
   on, so they belong with the time-stepped tier (#72 item 2). Refused by name today, with the
   staircase-of-`g`-events workaround in the message.
2. **`src` as a named shape or a caller-supplied waveform** rather than a level. Same reason:
   a time-varying source is #72 item 5's ZOH recurrence.
3. **A driver state emitted back out as an event/label**, so a contention or a hand-over the
   solve found shows up in the label table without the caller having inferred it from the
   holds. Related to #72 item 4.
4. **Per-agent `rest` rows.** Today `schedule(rest=True)` seeds every agent's settled state at
   t=0 and `rest=False` seeds none. An agent that wants a different initial row than its
   settled one has to say so in the net description instead.

**Not planned, deliberately:** protocol encoders, traffic and gap generators, fault injection
and parameter priors. Caller code — `examples/i2c_bus.py` is the worked pattern, and the
boundary is the one `CONTRIBUTING.md` already draws for patterns.

### #72 follow-on: drivers whose output follows their own signal chain

**Status:** DELIVERED (`net.solve(sources=)`, `Signal.net(drivers=[{"source": ...}])`,
`examples/multi_driver_bus.py`, `tests/test_net_sources.py`). This closes deferred item 5
above; item 2 of the #73 list (`src` as a shape or a caller-supplied waveform) is closed by it
too, since a caller-supplied waveform is exactly what a driver source is.

**How it stays exact.** Between events the network is still constant — only `b` moves — so the
eigenbasis is computed once per interval as before and the sampled source is carried through it
by `z[k+1] = exp(-lam dt) z[k] + (1 - exp(-lam dt))/lam f[k]`, one first-order recurrence per
mode, run by `lfilter`. That is the analytic response to a source held across each sample,
which is what a sampled source IS, and is the same hold `physics.open_drain_line` applies to
its target. An interval across which no conducting source actually moves is routed back to the
closed form, so the reduction to tier 1 is `np.array_equal` and not a tolerance.

**Three decisions worth recording.**

1. **The arrays do not go in the net description.** `solve` takes `sources={id: volts}`
   separately, because the description has to stay JSON for the recipe to be provenance and
   volts are numbers. `Signal.net` carries each driver's `source` as a nested *spec* and
   renders it. A `source` key found in a description is refused, pointing at the argument.
2. **`volts` is required on a source, not defaulted.** A net is in volts and a carrier returns
   normalised ±1, so a source passed through unconverted is a driver a thousand times too weak
   and the solve is perfectly correct about it — the silent-impairment failure mode
   `docs/ARCHITECTURE.md` exists to stop. `volts=True` asserts already-volts; `[lo, hi]` maps
   ±1 onto those two, affinely, so a `tx_ffe`'s amplitude or an overshoot survives rather than
   being renormalised away. Both wrong combinations are refused by name against the carrier
   kind the spec ends on, where that is knowable.
3. **Randomness is namespaced by driver id** (`net/<op>/<id>/<role>`), not drawn from the
   parent chain's op roles — two drivers written from one spec would otherwise share every
   draw with each other and with op 0 of the chain the net sits in.

**Deferred from this, in order:**

1. **A driver whose output conductance is a waveform.** The source may move; the strength may
   not. That is the one thing the closed form cannot absorb, and it is the same deferral as
   `gate` / `relax` — a real output stage's turn-on slew is both at once.
2. **A source rendered on a different grid and resampled into the net.** Today a source chain
   must render exactly `n` samples, and the ops that change a record's length (`acquire`,
   `digitize(n_out=)`, `sample_clock`) are refused inside one rather than silently
   interpolated.
3. **Driver sources as labels.** `hold_windows` says who held the net; what each driver was
   *sending* while it held is in its own chain and is not emitted back out. Related to #72
   item 4.

### #74: inductance in the shared net, so that a hand-over rings

**Status:** DELIVERED (`{"kind": "l", "henry":, "ohm":}`, `probes=["i(lp)"]`, `v0={"i(lp)":}`,
`net.line_ladder` / `net.line_sections`, `examples/inductive_handover.py`,
`tests/test_net_inductors.py`). This closes deferred item 6 above. Acceptance criteria 1-3 of
the issue are pinned in `validate.py` as hard checks, and a net with no inductors is verified
bit-identical to 0.44.0 by digest, in the test suite by a sentinel that refuses to let an R-C
net enter the inductive code at all.

**Why the decomposition had to change, and why not eigenvectors.** An inductor's branch current
joins the state vector, and the resulting system matrix is no longer symmetric — that skew
coupling between charge and flux is exactly what makes a mode OSCILLATE rather than decay — so
`eigh` does not apply. A general eigendecomposition does not either: at EXACTLY critical damping
(`R = 2*sqrt(L/C)`, which is a damping network somebody designs on purpose) the matrix is
defective, its eigenvector matrix is singular, and the modal solve returns **368 mV** of
nonsense on a 1 V step. Measured, in the obvious implementation, before it was replaced. So the
inductive path takes the exact zero-order-hold pair for one sample from one matrix exponential
(van Loan's identity, so `W` is never inverted) and back-substitutes it through a SCHUR form,
whose basis is unitary and therefore `cond == 1` at every damping. Each triangular row is one
`lfilter` call, as in the source path.

The cost is a rounding floor the R-C path does not have, because the answer is accumulated one
sample at a time rather than evaluated at `k dt`: **3.5e-14 V** on a 1 V step for any mode that
decays, and **8.4e-12 V** over 262144 samples of a LOSSLESS tank, the worst case there is. That
is the trade — exactness at critical damping, and one code path for all three regimes, against
a floor at 1e-13.

**Four decisions worth recording.**

1. **An inductor is not switchable, and neither is a capacitor.** Both are STATE; removing
   either from the stamp would take its current or its charge to zero within one sample. Both
   are now refused by name, in the description and in the schedule. Before this, an event on a
   capacitor rendered as though it had not been written — a silent no-op, and the same class of
   bug as the misspelled-key refusals 0.44.0 added.
2. **The series resistance lives ON the inductor** (`ohm`), not as a separate `r`. The node
   between a series R and a series L has no capacitance, so it is not a state and this tier
   refuses it — and the refusal now says so by name. A bond wire is one piece of metal with
   both properties, so it is one element with both numbers. The two-element form is still
   expressible where the intermediate node has real capacitance, and `tests/test_net_inductors.py`
   pins the two against each other to 1e-5 V (the difference being the parasitic the split form
   has to invent, not the reading of `ohm`).
3. **"Every node has capacitance" was kept rather than relaxed.** Eliminating capacitance-free
   nodes algebraically would have let the series-R-then-L form through, but an inductor in
   series with an opening switch and no capacitance across it is a NON-physical model — the
   current has nowhere to go, and the real board's answer is the pad capacitance ringing. The
   rule is the physics, so the refusal stands and the message names the fix.
4. **An under-resolved RING gets its own warning, separate from an under-resolved decay.** A
   decay too fast for the grid is simply absent from the record; a ring too fast ALIASES and
   comes back at a frequency that is not the circuit's and looks entirely plausible. The warning
   fires below 8 samples per period (the library's own k >= 8 rule) and says explicitly which
   side of Nyquist the mode fell on.

**The line, which the issue marked optional.** `line_ladder` emits a lumped L-C ladder with the
line's own capacitance as a half section at each end, sized by a MEASURED rule,
`ceil(6 * (delay/tr) ** 1.5)`, which holds its error between 1.1 % and 1.9 % of the swing for
lines from half a rise time to ten rise times long (measured at seven lengths; three of them are
pinned in `tests/test_net_inductors.py` and one in `validate.py`). Below the rule it degrades to ~5 % at half
the count and 10-16 % at a quarter, so an explicit smaller `sections=` warns. It is refused past
256 sections, because the state count grows as the 1.5 power of the line's length in rise times
and the per-interval solve as roughly its cube — 0.45 s at ten rise times, *per switch*. An
electrically long line is still `lossy` / `sparam` / `cascade` / `reflect`, which represent it
exactly at any length; the only thing they cannot do is sit inside a switched net.

**Deferred from this, in order:**

1. **A distributed line inside a net** (#72 item 1, unchanged). The ladder is an approximation
   with a stated error and a cost that grows steeply; a real line needs the frequency-domain
   tier.
2. **Frequency-dependent line loss.** `loss_ohm` spreads a total series DC resistance along the
   ladder and is nothing more than a divider. Skin effect and dielectric loss are `lossy`'s, and
   putting them in a ladder would mean a per-section pole nobody measured.
3. **Mutual inductance between branches** (`k` or a mutual-henry matrix), for a connector or a
   bond-wire pair whose coupled inductance is the actual aggressor. The state system already
   carries branch currents, so this is an off-diagonal in the `M` block rather than new
   machinery — but it needs its own measured check against a closed form.
4. **An inductor current emitted as a label.** `probes=["i(lp)"]` reads it; nothing emits an
   interval of it back out, same as #72 item 4.

### #75–#87: chains that meet, and an I/Q domain

**Status:** DELIVERED in 0.46.0. #87 is the tracking issue; its proposed rule for what becomes
an op is adopted and stated in `docs/ARCHITECTURE.md` ("What becomes an op"), with its two open
questions answered there. The user-facing text is the two closing chapters of
`docs/COOKBOOK.md`; `examples/composed_capture.py` uses the composition primitives together.
Two `NUMERIC_CHANGES` entries (`carrier/square`, `carrier/cmos`, ruling 1 below); everything
else was compared against `main` by digest with `tools/digest_compare.py`.

| Issue | Delivered as | Module |
|---|---|---|
| #75 | a sub-chain is a value: `Signal()` / `{"ops"}` / `{"from": recipe}` in every signal-taking parameter; `summary()`, `subchain()`, `subchains()`; `Event.at`, `on_record()`; `crosstalk_matrix(aggressors=)` | `subchain` |
| #76, #79 | `combine`; `gain` / `offset` / `gate` / `delay` with `by=` a number or a chain; `delay_errors()` | `joins` |
| #77 | `sequence`, `switch`, `sequence.layout` | `sequence` |
| #78 | `ws.Channels`, the `use` op, HDF5 with names and the recipe | `channels` |
| #80 | `law`, `filter`, `filter_delays()` | `stages` |
| #81 | `iq` (the record's domain follows it), `Grid(fc_hz=)`, `upconvert`, `downconvert`, `transmitted()`, the opt-in table | `iq`, `domain` |
| #82 | `read_iq`, `capture(format=)`, `to_sigmf`, `to_interleaved` | `iqfile` |
| #83 | `dac`, `iq_imbalance`, `iq_offset`, `phase_noise`, `freq_offset`, `awgn`, `spur`, `rf_report()`, `lo_phase()` | `rf` |
| #84 | `rf.spectrum`, `band_power`, `aclr`, `ccdf`, `evm`, `constellation_density` | `rf` |
| #85 | `trigger` (edge, width, runt; segments, holdoff, averaging, trigger jitter; `on=`) | `trigger` |
| #86 | `ws.tol`, `ws.corners`, `unit()`, `unit_dataset`, `unit_of`, `tolerance.resolved` | `tolerance` |

**Decisions, where the issue left a question open.**

- *One nested-signal form (#75).* The `net` driver form was generalised, with `from` added for
  "another record". A different grid or rate is refused, never resampled. Sub-chain events are
  listed with `Event.at` and excluded from `mask()`: labelling a victim's window with an
  aggressor's glitch would be a false label. New parameters do not take the bare carrier-spec
  shorthand; it survives on the six legacy parameters only.
- *Sum against solve (#76).* `combine` refuses only what is certain. Whether two sources load
  each other cannot be read from samples, so the line is stated, not guessed: superposition
  holds where sources do not load one another, and two drivers on one node is `net`.
- *What a variable delay promises (#79).* Error per tone bounded by a figure measured on the
  kernel; causal means `by >= 0`; rate of change below `max_rate`. Reported at design level
  (`delay_errors()`), not per record.
- *One mechanism or two (#77).* Two. A sequence states its instants and a switch emits them;
  folding one into the other needs an invented selector. State is per segment, default
  `restart`, and is never carried between segments' chains.
- *Shared by name, not by object (#78).* Names serialise. `fork()`, `tap()` and a shared-op
  registry collapsed into `use`. Mutual crosstalk is a cycle and is refused; couple the
  launched signals.
- *Are general `law` / `filter` worth having (#80).* Yes, with the named ops canonical and the
  overlap refused by name. `zero_phase` removes the phase of the stated design and is not
  `filtfilt`, which squares the response.
- *Domain on the grid, not a second record type (#81).* Mixers do not resample. Only ops with a
  stated meaning on an envelope opt in; a channel stated at RF applied to an envelope would
  filter about DC and is not opted in.
- *How much to check a file (#82).* Byte order, because it is detectable from bytes. Scale is
  not checked, because every scale is self-consistent; it is recorded, and export refuses to
  clip.
- *No `image` op (#83).* An image is what imbalance produces; `rf.imbalance_for(rejection_db)`
  returns the imbalance. LO phase noise is not shared with `timing(phase_noise=)`: different
  mechanisms.
- *EVM hides nothing (#84).* Nothing fitted by default; each correction named and its amount
  returned. A separate module from `measure`, which folds a real record without the sent data.
- *Render long and cut (#85).* A window is a slice of the long render, never resampled; the
  exact crossing is in the event. This also delivers #50.
- *Syntax or a sampling step (#86).* Both, as one mechanism: the tolerance is written in place
  and resolved on the way into the recipe, so executors see numbers and replay draws nothing.
  `group=` was added so a process corner moves several parameters together.

**Deliberately cut.** Weighted corner probabilities; a train/test split helper (`unit_of` and
one line of numpy); Zarr export for `Channels` (the library has no Zarr exporter to extend);
pattern, timeout and window triggers; gate hysteresis and edge shaping (a comparator or filter
in the enable's sub-chain); CSV and MAT writers; real and unsigned SigMF; timing recovery and a
blind phase estimator in `rf.evm`; a `Signal`-level EVM convenience; a per-symbol event list
(`transmitted()` is the container).

**Deferred, each with the hook that is already there.**

1. (Done, 0.46.0.) `unit_dataset` and `dataset` take a builder that returns a `Channels`,
   and `Channels.contrast` re-rolls one part as `Signal.contrast` does.
2. (Done, 0.46.0, #89, but for one item.) `delay` on an envelope, a complex `by`, and a
   baseband-equivalent channel are in; receiver-side I/Q imbalance was ruled a composition.
   Still deferred: a trigger on I/Q magnitude.
3. (Done, 0.46.0, #92.) The optical field is a domain.
4. (Done, 0.46.0, ruling 8.) `measure` / `eye` refuse a complex record by name.
5. A whole-chain delay report: `filter_delays()` covers `filter` ops only.
6. Crossing finders: `law("comparator")` and `trigger` now run one state machine
   (`stages.schmitt`); `gate` and `switch` are memoryless comparisons and keep their own two
   lines. Events onto another clock: a rate change and a delay go through `events.rescale` /
   `events.shift`; `trigger._retime`, `stages.window_events` and the segment shift in
   `sequence._render` each still carry their own.

**Ruled** (the lead architect ruled on every item the review round left open; each is
delivered in 0.46.0 with the test named).

1. *`carrier("square")` / `carrier("cmos")` snapped each edge to the sample grid.* Fixed with
   sub-sample placement. Two mechanisms were found, not one: an edge between samples went
   to the next sample, and an edge exactly on a sample was decided by the rounding of
   `f * t % 1.0` (1 GHz at 64 GSa/s: 35 of 510 periods were 63 or 65 samples). Measured
   edge-time error at 0.997 GHz on 64 GSa/s, by polynomial crossing: 15.58 ps peak to peak
   before; after, 3.0e-5 ps with a 9.6-sample edge, 1.1e-2 ps at `square`'s default
   3.2-sample edge and 5.2e-2 ps for a 2.2-sample `cmos` edge. Edges on samples and rightly placed are bit-identical.
   `NUMERIC_CHANGES`: `carrier/square`, `carrier/cmos`. `tests/test_edge_placement.py`.
2. *`n_ui` defaults to 32 whatever `Grid(baud=)` says.* The default is unchanged. One
   RuntimeWarning when the grid states a baud the 32 symbols do not come out at, naming both
   rates and the `n_ui` that agrees. It fired in one test file and three `validate` chains,
   each the trap itself; no example. `tests/test_carrier_default_n_ui.py`.
3. *`roles()` omitted conditional roles.* It is now exactly what is drawn, both ways, checked
   against the generators on 41 chains. `tests/test_roles_complete.py`.
4. *Domain inference.* A grid that does not state a domain takes its source's; a stated one
   that contradicts the source is refused. Real-record recipes and digests are unchanged.
   `tests/test_domain_follows_source.py`.
5. *Builders mutate.* Kept. `Signal.copy()` branches a chain. `Channels` has no builders and
   takes its chains as data, so it has no such trap and no `copy`. `tests/test_signal_copy.py`.
6. *`rf.evm(reference="decided")` did not pull in.* It acquires the carrier blind first (the
   line in the M-th power of the symbols, pull-in &plusmn;baud/(2M)), checks the lock, and
   refuses a record it cannot lock to. The result always carries the pull-in range and the
   alias spacing (baud/M); with `sent`, a lock on the wrong alias is detected and refused;
   with too few symbols for a line it falls back to the fit from zero offset, kept only if
   self-consistent. `tests/test_evm_acquisition.py`.
7. *Naming.* `downconvert(fs_out_hz=)`, `awgn(eb_n0_db=)`, and `downconvert(lpf=dict(pass_hz=))`
   in place of a bare number; the old 0.46.0-only spellings are refused naming the new. This
   supersedes the earlier note that `fs_out` and a numeric `lpf` would stay. `_deg` and `_pct`
   joined the suffix table. `delay(by=)` keeps its name: `by` is the one word the four joins
   share. `tests/test_046_spellings.py`.
8. *Measures and the wrong domain.* `measure` and `eye` refuse a complex record by name; the
   envelope measures already refused a real one. `tests/test_measure_domain.py`.
9. *`net`'s `{"ops": Signal}` drops that Signal's seed and grid.* Output unchanged; it warns
   when what is dropped differs from the record's. It fired once, in
   `examples/multi_driver_bus.py`, which had the trap. `tests/test_net_source_signal.py`.
10. *`unit()` and a pinned record.* Correct as it was. `roles()` listed the pinned record's
    toleranced part while `contrast()` refused it; `roles()` no longer lists it.
    `tests/test_pinned_unit.py`.
11. (Ruled earlier, 0.46.0.) `filter` and `law` draw a tolerance before they check their
    design, and `ws.tol` on a count (`tolerance.WHOLE_NUMBERS`) is refused naming
    `ws.corners`.

**Still open** (each as on `main`; none was ruled on).

1. The NAMED link and instrument ops (`scope`, `probe`, `lossy`, `events`, ...) placed after
   an `acquire` still read the synthesis grid's rate: `scope(bw_hz=2e9)` after an 80 -> 20
   GSa/s acquisition has its -3 dB point at 0.5 GHz (measured; the same on `main`). The
   general stages and the I/Q impairments were moved to the record's own rate in 0.46.0 because
   they were new; moving these changes released records and needs a `NUMERIC_CHANGES` entry,
   or a refusal.
2. `coded(bits=, prbs=)` lets `bits` win and records `prbs` unused (as on `main`); `iq`
   refuses the same pair.
3. Found while fixing ruling 1, the same grid placement in other sources. `nrz` / `pam<N>` /
   `symbols` / `coded` edges and `carrier(jitter=)` were fixed in 0.48.0 (#98;
   `physics._place_symbols` through `_delay_steps`). Still on a sample, unchanged: `step` /
   `pulse` / `sawtooth` round their one edge or flyback to a sample (`physics._edge_train` is the
   mechanism to reuse; each needs its own `NUMERIC_CHANGES` entry); the label side of the
   carrier, `events._symbol_edges` and `events._ui_bounds`, which give an edge or a UI window as
   an INTEGER sample (`round` / `floor` of `ui * spb`), so on a non-whole samples-per-UI an event
   label can sit up to a sample from the edge now rendered; the legacy random-corpus sources
   (`physics.psk` / `qam`, `grammar._prbs_levels`), which are pinned by digest; and a PAM-N
   whose `N` has no `NUMERIC_CHANGES` entry (only 3, 4, 5, 8 do).
   `timing(rj_ps=)` stays per sample (documented in 0.48.0); a per-edge option on `timing` would
   need edge detection on an arbitrary record, and `carrier(jitter=)` already is per edge.
4. Python 3.9 with numpy 2.0.x on macOS arm64 raises spurious `matmul` floating-point
   warnings inside `net.py` (the results are finite and the tests of their values pass),
   which fails `test_the_demo_does_not_warn` for two examples there. Not seen on 3.14.

### #88–#94: OFDM, a channel on the envelope, dwelling sources, recipes, and photonics

**Status:** DELIVERED in 0.46.0. Each issue was first written as a chain of what existed; the
table of what became an op and what a composition, with the reason, is in
`docs/ARCHITECTURE.md` ("What becomes an op"). User-facing text: the COOKBOOK chapters
"Realistic clutter", "I/Q" (from "OFDM" on) and "Photonics". Nothing that existed moved:
`tools/digest_compare.py` against the branch tip each piece started from, 31 chains and every
example render in common, 0 differ.

| Issue | Delivered as | Module |
|---|---|---|
| #88 | op `ofdm`; `ofdm.plan` / `resource_grid` / `demodulate`; `rf.evm(..., ofdm=)` per resource element; a caller's registry of parameter sets; `ofdm_symbol` events | `ofdm` |
| #89 | on I/Q: `delay`, complex `gain`, `lossy`, `sparam`, `law("saleh" / "rapp")`; `filter("doppler")`; `awgn` as a first op; `recipes.fading`, `recipes.multipath` | `baseband`, `joins`, `stages`, `recipes` |
| #90 | `carrier("states")`, `states.intervals` / `occupancy`; `recipes.flicker` | `states`, `recipes` |
| #91 | `recipes.hum`, `ripple`, `pickup`, `bounce`, `intermittent`, `oscillator_startup`, `multitone`, `buck`; `spur` as a first op | `recipes` |
| #92 | the `optical` domain: `eo` and `photodetect` as bridges, the general stages on a field, `Grid(domain="optical")` | `domain` |
| #93, #94 | ops `laser` and `resonator`; `delay` on a laser's field; `swept.wavelength_map`; `measure.swept_map` / `transmission` / `resonances`; `recipes.mzi`, `stray_reflection`, `ring`, `gas_cell` | `swept`, `measure`, `recipes` |

**Decisions, where the issue left a question open.**

- *OFDM off the FFT rate (#88).* Refused, not resampled: the grid is `n_fft * scs_hz` or a
  whole multiple, where the same sum is evaluated exactly. One constellation per chain;
  per-block constellations are chains with disjoint `active=` joined by `combine`.
- *Does a passband law give AM/PM (#89).* No, measured (under 1e-5 rad), so `saleh` is a
  mechanism. `rapp` is the stated envelope equivalent of `law("tanh")` on the passband.
- *Fading: a source kind or a filter on noise (#89).* A filter on complex noise. The ruling
  allowed one missing mechanism and two were missing; both were added in their smallest form
  (`filter("doppler")`, a first-op `awgn`).
- *One dwelling source (#90).* A `carrier` kind, with `tr_s` (the ruling said
  `transition_s`; it is the edge `cmos(tr_s=)` already names). Its jump is half way AT the
  stated time, which `square` / `cmos` / `step` are not (half a sample early; left alone to
  stay bit-identical).
- *Where compositions live (#91).* `wfmsynth/recipes.py`, importable. A recipe converts its
  arguments, so it takes numbers and refuses a `ws.tol` by name.
- *The field's domain (#92).* Its own, never "iq". A chain through `eo` still starts real, so
  its recipe and digest are unchanged.
- *A wavelength axis (#93).* Not exposed. The record stays in time; the map is ground truth.
  A mode hop is a parameter of the source.
- *A device library (#94).* Thin functions only: `ring` and `gas_cell` are `resonator` ops
  with their parameters converted.

**Found by using the pieces together, and fixed** (`tests/test_pieces_meet.py`): an enable
written as a `sequence` (`recipes.bounce`) gates an envelope or a field; every recipe answers
a tolerance the same way; a path's complex gain is accepted when the transmitter is a named
chain; a chain that starts with `spur` or `awgn` is a channel of a `Channels` record (and
stays a stage under `shared`); a first `awgn` / `spur` reports as `source`; `summary()` shows
a dwell spec and a pair of levels, not their count.

**Declined, each with what to use.** A 1/f op (`recipes.flicker`); heavy-tailed amplitudes on
`events(on="poisson")` (one `events` op per amplitude); receiver-side I/Q imbalance (three
existing ops); an etalon function (`stray_reflection` or `resonator`); Pareto dwells (`table`);
named channel models and OFDM numerologies (the caller's registry).

**Deferred, each with the reason.**

1. *Bragg gratings.* A distributed reflector is not a coupled mode or a delayed copy; it
   needs its own response solved in the laser's frame.
2. *Polarisation-dependent loss*, and anything else that couples the two fields of a
   polarisation pair: today they are two independent chains of a `Channels` record.
3. *Validation against measured sweeps.* Every swept check is against a closed form or an
   independent integrator; there is no measured-capture corpus (as for the electrical side).
4. *A resonator's drop port and reflected wave, FSR dispersion; laser linewidth, power
   variation across a sweep and the power dip at a hop.* Through port and an ideal source
   only.
5. *A carrier through `sequence` / `switch`.* A sequence of laser chains ends with no stated
   carrier, so `delay` and `resonator` after it are refused.
6. *Coherent detection* (an optical -> I/Q bridge) and a stated optical carrier on the grid.
7. *A tap inside a sub-chain* (one chain's samples used twice). It would give a contact that
   opens fast and recovers slowly, and let `recipes.multipath` take a transmitter that draws;
   today both go through a `Channels` shared chain.
8. *`buck` with a capacitor's ESR, a diode (DCM) or inductor DCR.* `net` needs capacitance on
   every node. This answers P2's deferred converter for the synchronous, ideal-capacitor case.
9. *A trigger on I/Q magnitude*; reflections and crosstalk on an envelope (each bounce also
   turns the carrier; a reflection there is `recipes.multipath`).
10. *State events clipped to a window.* `trigger` and a restarting `sequence` segment drop the
    `state` event in force at the window's start instead of clipping it.
11. *`Signal.awgn(eb_n0_db=)` on an `ofdm` source* does not infer bits per symbol.

### #97: a segmented acquisition of a rare event

**Status:** DELIVERED in 0.47.0 as `ws.Segments` (`wfmsynth/segments.py`), with
`ws.tol(..., per="segment")` / `ws.corners(..., per="segment")`, `ws.trend` and
`ws.segment_params`. User-facing text: COOKBOOK "Many occurrences of a rare event: Segments";
worked example `examples/segmented_events.py`. Nothing that existed moved:
`tools/digest_compare.py` against main, 31 chains and 588 example renders in common, 0 differ.

**The issue's three questions, answered.**

- *A composition, or an option on `trigger`?* A composition beside `Channels`. `trigger`
  cuts a render it is handed; an occurrence needs a render of its own, and what differs between
  occurrences belongs to the acquisition rather than to an op. It reuses `trigger.apply` for
  each occurrence, so the output and the `trigger` events are `trigger(n_segments=)`'s
  (`docs/ARCHITECTURE.md`, "Where chains meet").
- *What the per-segment level is called, and does it nest in a unit?* `per="segment"` (the
  event field is `params.segment`, and "occurrence" is the word for the thing captured). Yes:
  a unit's values stay put for the acquisition and the segment's are drawn under it
  (`vary/<i>/<param>`), so several units each captured n times is `[seg.unit(s) for s in
  seeds]`. A part that varies at both levels is two factors on two ops, not a tolerance
  inside a tolerance (still refused).
- *How far should carried state go?* None in this release: see deferred item 1.

**Decisions.** A variant is a parameter of `Segments` (`variants=`), not `switch`: `switch`
selects within a record, sample by sample, by a signal; a variant is one choice per
occurrence. Removing a cause needed a mechanism the library did not have
(`composed_capture.py` rebuilds with the number changed): a trend is the one cause with
nothing drawn, so `Segments.without("trend/...")` holds it at its first value and keeps every
draw. An arrival is a `carrier("states")` dwell spec through the same parser; a bare number is
refused (a period or a mean?). Each occurrence's source is delayed by the fraction of a sample
its arrival falls after one, so the trigger's sub-sample placement spreads as on a
free-running scope: measured against `trigger(n_segments=400)`, placement rms 0.4790 against
0.4810 samples, two-sample KS p = 0.81. The scope's dead time is `post_s` plus `rearm_s=`
(default 0), counted arrival to arrival, so the render's length never changes which
occurrences are captured. A variant is the same unit: a part it holds at the same op and
parameter as the main chain is the same draw. `level=None` is refused: a scope's level is
set once.

**Deferred, each with the reason.**

1. *State carried from one occurrence to the next.* The seam is `Segments._plan`, which
   resolves each occurrence's ops before any renders; a carrier would be a value read off
   occurrence k's render and written into occurrence k + 1's ops there. The first named
   carriers would be a capacitor's residual charge (the settled level at the window's end,
   feeding the next occurrence's initial level) and a temperature (a first-order lag of
   dissipated energy per occurrence, feeding a `trend`-like parameter). Each needs a stated
   law and its own refusal when the render does not reach steady state.
2. *A `Channels` record as the occurrence.* Each channel's source would need the same
   sub-sample delay, and a shared signal chain is rendered once for all channels, so
   `channels._Render` would need an occurrence clock. Until then a multi-channel rare event
   is a `Channels` record per occurrence in `dataset`, or one channel.
3. *A trend that is another chain sampled at the arrivals.* The chain's render length would
   depend on the arrival draw, so re-rolling `arrival` would change the trend's own render.
4. *`average=`, `holdoff_s=`, `on=` in `Segments(trigger=)`.* Refused by name with what to
   do; the dead time is `post_s + rearm_s`, and a holdoff would be a second name for it.
5. *An op after the source that states its own instants* (`events(on="times")`, a later
   sub-chain) keeps them on the occurrence's render clock, not shifted by the sub-sample
   delay. Stated in `wfmsynth.segments`; a fix needs a time origin every such op reads.
6. *An optical field as the occurrence* (the delay on a field needs its laser's frame).

### #100: a record that idles at a level starts there

**Status:** DELIVERED in 0.48.0 (`physics.apply_transfer` and the stages listed in CHANGELOG
0.48.0). `tests/test_steady_state_start.py` drives every stage that can be driven with a flat
input at three levels and requires the first and last samples to equal the interior, which is
the stage's DC gain times the level. What it settled and what it left:

- *Held ends, one rule.* The line was at `x[0]` before the record and stays at `x[-1]` after
  it. It is the rule `scope_bandwidth` and `filter` already had, applied to the frequency-domain
  stages (a held pad as far out as the response reaches; the block path adds the same from its
  taps), to the delays and FIRs (`reflect`, `tx_ffe`, `rx_ffe`, the near-end crosstalk delay),
  to `ctle`, and to the `resample_poly` behind `digitize(n_out=)`. A record that starts and ends at
  zero takes the old path, bit for bit. A pure DELAY longer than the response's width now also
  gets the pad its lag needs on this path, which the linear length used to leave short (see the
  note under #52).
- *What it costs to hold at the guard cap.* The guard is capped at twice the record, so a
  response with an algebraic tail (`lossy`'s sqrt(f) skin term) leaves a residual at the ends:
  0.05 % of the level on the slow channel in the tests, and the interior of such a record moves
  by up to 3.4 % of a step 200 samples in (causal; 0.35 % at 1000), the line's history the zero
  pad was missing. Raising the guard buys it back at the cost of a longer transform.
- *Not changed, with the reason.* (1) `dfe` starts its decision history at zero: it works on
  per-symbol samples, and the decisions before the record are not knowable from them, so there is
  no steady state to settle to without inventing a pattern. (2) `cdr.recover_clock` and the eye's
  `_recover_clock` start the loop at zero state: that is a loop ACQUIRING lock on a phase whose
  first value is random jitter, not a level the line idles at, and settling it at `phase[0]`
  would be a different, and wrong, claim. (3) `probe_loading`, `scope(kind="brickwall")` and
  the zero-phase Gaussian are circular, so a flat record is flat but a record whose ends differ
  still wraps (#54, #58).
- *An impulse at index 0.* A stage that holds its first sample answers it as a step down from
  1. `physics.zero_edges()` is the way to read an impulse response there; `compose._lead_extent`
  and `stream.channel_fir` use it. A user's own impulse probe needs the same or an impulse past
  sample 0.

## Known limitations and claim boundaries

Keep these statements synchronized with user-facing documentation:

- `Signal.digitize()` and `instrument.digitize()` are not unified yet (#27).
- `deep_capture()` is a specialized parallel acquisition path (#48).
- Rise-time clamping is visible, but absolute `tr_ps` and realized recipe fields are not
  implemented (#49).
- `domain_randomize()` currently expects the legacy 4096-point record length (#51).
- `dc_balanced()` is not full 8b/10b; 128b/130b is not implemented (#46).
- Acquisition models timebase/sample-clock jitter, not a distinct trigger-jitter process
  (#50).
- The optical model is a field about one carrier per record: no WDM, no coherent receiver, no
  polarisation coupling. A swept record's resonator is coupled-mode, through port only, and is
  checked against closed forms, not against measured sweeps (#93, #94).
- `recipes.oscillator_startup` is the closed-form solution of an amplitude equation, not a
  loop; `recipes.buck` is synchronous with an ideal capacitor (#91).
- An electrical op between `eo` and `photodetect`, and a field op on a voltage with no `eo`,
  rendered before 0.46.0 and are now refused, replay included (`docs/COMPATIBILITY.md`).
- Low-speed bus support currently covers open-drain composition and UART framing/decoding.
  It is not a full SPI, CAN, or RS-485 protocol stack.
- Touchstone support applies selected single-ended S-parameters; mixed-mode conversion is
  future work.
- `simreal.separability()` provides a diagnostic method, but the repository does not ship a
  measured-capture benchmark corpus.
- Frequency-domain stages in `physics` and `sparam` apply a LINEAR convolution and pad to a
  5-smooth transform length; the guard is MEASURED (`physics.response_extent`, -100 dB below
  the impulse response's peak) and capped at twice the record, so a channel with an algebraic
  tail keeps a residual bounded at that level -- ~3e-5 of a record's span, about a fifteenth of
  one LSB at 11 bits. `guard=` overrides it.
- A record rendered WITHOUT `Signal(lead_in=...)` begins on a quiescent line, so it carries a
  turn-on edge at its head, its last edge is missing (`sosfiltfilt` padding), and the
  frequency-domain stages outside `physics`/`sparam` still wrap 362 LSB of an 11-bit record onto it
  (#52 delivers the lead-in, #54 is the stage that still wraps). Since 0.49 the lead-in is on by
  default for pattern carriers (#109); analog, CMOS, captured and explicit-symbol sources still open
  on the held first sample unless `with_lead_in()` is asked for.
- A record's PSD must be measured through a window. A window on a running link is not periodic, so
  a rectangular whole-record periodogram reads its own edge step, not the record's floor: +7.4 dB
  above `q**2/12` at n = 1 M, against +0.01 dB Hann-windowed (#52).
- **The linear-convolution guard is the response's WIDTH, not its REACH.** `response_extent`
  measures the shortest ARC holding the impulse response, and `linear_fft_length` pads by that
  width -- but a response that is a short arc sitting at a long DELAY (a cascade section with a
  real line length; anything carrying `exp(-j*2*pi*f*td)`) reaches `lag + width`, not `width`.
  The transform is then too short by the lag and the record's tail wraps onto its head, which is
  exactly what `linear=True` exists to prevent. MEASURED, on a 65536-sample record with a
  3107-sample loss arc at a 20000-sample delay: `linear_fft_length` returns 69120 where
  `n + lag + width` is 88643, and content from the record's end reappears at index 16415 at
  **0.95 of peak**. `apply_transfer(method="overlap")` is immune (it carries `lag_min`
  explicitly, and `tests/test_apply_transfer_method.py` pins that), so the block path is
  currently the correct one here. NOT fixed in the performance pass that found it: widening the
  guard to the reach changes the rendered output of every chain with a delayed response,
  including the shipped PCIe cascade lineages, so it needs its own change with a dataset-impact
  assessment rather than being folded into an optimisation.

## Delivered milestones

The following capabilities are implemented, tested, and represented in the validation gate.
Version labels refer to the historical development sequence, not separate supported release
branches.

| Backlog items | Delivered capability |
|---|---|
| #1–4 | Real-unit grids, non-integer samples/UI, ADC artifacts, source-applied jitter |
| #5–10 | Reproducible recipes, role-based RNG, controlled sweeps, measured labels, constant-power mixing, intermittent masks |
| #11–12 | Tx FFE and clock-recovery transfer |
| #13–20 | Touchstone channels, resonant reflections, nominal nonlinearity, multiple aggressors, realistic noise, causal-chain checks, pattern lock, streaming |
| #21–26 | Sim-to-real diagnostics, critical-sampling guidance, CI foundation, canonical instrument quantization/digitization/absolute offsets |
| #28–38 | Rx CTLE/DFE, waveform CDR fold, shot noise, SSC, differential pairs, supply coupling, optical primitives, timing sources, scenes, phase noise, drift |
| #39 | DC-balance helper and 64b/66b scrambling; standards-complete 8b/10b remains #46 |
| #40 | Scope bandwidth, probe loading, and timebase jitter; trigger jitter (#50) arrived with `trigger` in 0.46.0 |
| #41–45 | Open-drain/UART primitives, de-emphasis presets, electrical idle/LFPS, laser chirp, arbitrary-symbol carriers |
| #47 | Generalized two-rate acquisition and record decimation |
| events | Localized placeable needles (`Signal.events` / `place_events`) with per-window labels; clock recovery stays external |
| analog/instrument extension | Analog (`step`/`pulse`/`exp`/`chirp`/`two_tone`/`noise`) and unipolar `cmos` carrier kinds; `Signal.capture()` importing a real file (sha256 over sample values, named errors on a missing/changed file); a probe pack (`compensate`, `l_gnd_h`, `r_term_ohm`, `coupling="ac"`, `overload_range`); an `open_drain` wired-AND second sink; `burst`/idle; a `pass_fet` analog switch; `modulate` (AM/ASK/OOK/FM/FSK/PM). SMPS (behavioral switched-mode converter) was scoped as a follow-on phase and deferred -- see P2 below |
| #52–57 | Six correctness fixes filed against 0.39.1: `align_symbols` locked onto noise on an inverted record (`argmax(&#124;corr&#124;)`, not `argmax(corr)`); `de_emphasis_taps`'s sign was backwards from how every spec quotes it (now negative db = de-emphasis, e.g. PCIe "-3.5 dB"); `__version__` is now derived from `pyproject.toml` rather than a second literal that can drift from it; `crosstalk`/`crosstalk_matrix`/`crosstalk_sum`'s `kind` and `drift`'s `shape` now raise on an unrecognised value instead of silently taking the fallback branch; `Signal.sparam` now passes a mixed-mode `ports` pairing through to `touchstone_channel` unmangled (`tuple("13_24")` had been shredding the string) and forwards its full parameter set; `lossy_channel` vs `stream_convolve` at the record head was found already correct on current `main` and pinned with a regression test in that exact framing |
| #58–61 | `read_touchstone` records a file's own reference impedance (`# ... R <z0>`, or a Touchstone 2.0 `[Reference]` block); `write_touchstone`/`touchstone_channel` can state or renormalize to a system impedance via the standard closed-form transform; `sparam.check_response(freqs, S)` reports passivity (max singular value) and a precursor-energy fraction as a causality diagnostic, leaving samples alone; `sparam.measured(..., left=, right=)` takes a 4-port (or wider) measured file as a differential cascade SECTION via its mixed-mode SDD block, so a chain of these composes exactly like a chain of 2-port sections; `sparam.stub(...)` adds an open/short transmission-line stub as its own lossless, reciprocal cascade section (`"stub"` in a declarative `Signal.cascade(path=[...])`) |
| #62 | `read_mdif` reads one well-documented MDIF (`.mdf`) dialect -- `BEGIN`/`END` blocks, each a full S-matrix sweep at one point of an outer VAR sweep (a stub length, a Z0) -- into an `MdifSweep` (`.freqs`, `.S`, `.axes`); `.select(**kwargs)` names one sweep point and returns `(freqs, S)`, ready for `sparam_channel`'s own slicing. An unrecognised column layout (MA/dB pairs, an unstated dialect) or a mismatch between blocks (VAR names, frequency axis, port count) raises rather than guessing |
| performance | A benchmark suite (`tools/benchmark.py`) gated on peak memory and on SCALING rather than wall time, wired into per-PR CI. `resample_at` -- reached by `acquire`, `sample_clock`, `dcd` and `shift`, so most instrument chains pay it -- rewritten as a polyphase table gather with a sliding-window view: 2.7x faster and 3.3x -> 1.3x the record in peak memory, agreeing to 1.6e-15. `_min_phase_H` no longer builds the magnitude mirror, the complex cepstrum or the folding weight vector: every chain 8.5x -> 6.0x the record. An opt-in `method="auto"/"overlap"` block path for `lossy`/`sparam`/`cascade` takes a channel to 1.2x the record, recorded in the recipe because the two paths differ by 1e-5 (a behaviour change by the byte-identity gate's own band, not round-off). Net on a full instrument chain: 603 -> 303 ms and 8.5x -> 6.0x memory by default, 1.2x with the block path |
| #75–#87 | Chains that meet (a sub-chain as a value, `combine` and signal-driven `gain`/`offset`/`gate`/`delay`, `sequence`/`switch`, `Channels` and `use`, general `law`/`filter`, a triggered acquisition, toleranced parts) and an I/Q domain (complex-baseband records, `upconvert`/`downconvert`, open-format recordings, transmitter and LO impairments, RF measures). The rule for what becomes an op is in `docs/ARCHITECTURE.md`; decisions, cuts and what is deferred are under "#75–#87" above |
| #88–#94 | An OFDM source with its receiver and per-element EVM; a channel, a delay, a complex gain and an amplifier's AM/PM on an envelope; a source that dwells in states; `wfmsynth.recipes` (clutter, contacts, fading and multipath, a buck converter, photonic devices) as functions returning chains; the optical field as a third domain; a swept laser held in its own frame, a coupled-mode resonator, and the measures that read a swept record as a bench does. Decisions, what was declined and what is deferred are under "#88–#94" above |
| #73 | A scenario layer over the shared net: `Hold(who, t0, t1, **tag)` says who was on the net and when, `Agent(during, after, lead, lag, then, unless)` says what being on it does, and `scenario.schedule` compiles the two into the net's event list -- pure, deterministic and JSON-able, adding no physics. `merge_holds` unions an agent's touching holds (consecutive identical bits are one hold, tolerating the float-noise case where `t0 + i*dt + dt` and `t0 + (i+1)*dt` differ in the last bit), and `hold_windows` turns the same list into `events.label_windows` input, so the thing that produced the waveform is the thing that labels it. A release reaction is all-or-nothing over its whole window, because half a settling sequence parks the thing it was settling in its intermediate state permanently; the t=0 rest row is the agent SETTLED (`after` with the reaction applied), which for a switch that stays closed then opens is the opposite of `after`. Solver events gained `g` (siemens; zero IS an open) and `src` (a driver's level), while `gate`/`relax` are refused by name as time-varying elements. `examples/i2c_bus.py` is the worked caller layer: an I2C write across a 3.3 V/1.8 V MOSFET translator, ~40 lines of protocol, finding t_r = 1209 ns against the 300 ns Fast-mode limit and R_ds(on) eating 90 % of the high side's V_OL budget |
| #72 (tier 1) | A shared net as one channel stage: several drivers, switched terminations and one solve, where a `cascade` is a series 2-port chain with one source and one probe. Nodes, rails, lumped R/C, Thevenin drivers with a scheduled output conductance, and a schedule of absolute-time events against stable ids, all plain JSON so a protocol or fault generator can produce one. EXACT rather than integrated: between events the network is constant and the symmetric generalised eigenproblem gives it in closed form, so there is no step size, no guard time and no accuracy that decays over a long record. `physics.open_drain_line` is reproduced to 2.2e-15 and a two-node coupled net with a switched termination agrees with an independently-written RK45 integrator to 5.9e-12 |
| #63 | `Signal.sparam(..., z0=...)` now forwards the reference-impedance renormalization `touchstone_channel` already offered directly -- it was being silently dropped on the composable path, the same class of bug #57 fixed for `ports`. Recorded in the recipe; omitting it is unchanged |
| long-record performance | MEASURED end to end at 4.2 M samples, output bit-exact or within 1.4e-15: an instrument chain 0.400 -> 0.250 s and 614 -> 381 MB, a jitter/supply chain 2.278 -> 0.879 s and 682 -> 389 MB. `lfsr` jumps over GF(2) instead of stepping per bit (738 -> 18 ms at 4 M, uniform across PRBS7..31, bit-exact, and `phase` becomes log(phase)); `resample_at` factors its kernel weights into a polyphase table and takes its normaliser from a phase table (~3.4x, ~1e-15); `_min_phase_H` stops building three record-length temporaries and can return the rfft half; `apply_transfer(method=)` offers an overlap-save block path (1.5x, 5.0x -> 1.1x peak) as a RECORDED choice rather than a default, because it differs by 7.7e-5 of peak-to-peak; `dataset()` streams records into the output array instead of collecting them (3.0x -> 1.2x the array) and reuses minimum-phase responses across the batch (`physics.response_cache`, 1.28x, bit-exact). `tools/benchmark.py` + a CI gate on peak memory and the SCALING RATIO t(2n)/t(n), which divides the runner's speed out. Two things measured and NOT taken: `probe_loading`'s circular pole (linear costs 0.05 dB and 1.4 deg across the whole record to fix a wrap confined to ~5 time constants at its head -- see #58) and reduced-rate processing after band-limiting |

## Follow-ups owed by the acquisition-path work (recovered-clock DFE + probe op)

Left undone deliberately, because each needs a file outside that change's scope.

### `probe_loading`'s default is not the pole it documents

**Status:** DELIVERED by the zero-phase filter-family fix. `probe_loading` defaults to
`causal=True`, which is the closed form `1/(1 + j*f/fc)` to 5.3e-15 dB and 7.1e-15 degrees over
`f/fc = 0.25..4` (asserted in `validate.py`, not only in tests). The old behaviour is
`causal=False` and is still exactly the closed form SQUARED — 1.9959..2.0169x its dB at every
frequency, which is the gate observed failing. The two weak `validate.py` checks that this item
named ("rolls off HF at all", "attenuates HF") are still there but are no longer the only ones:
they are now followed by the realised -3 dB point, the 0.35/BW rise time, the group delay
against the analog closed form, and the RC pole in magnitude AND phase.

### `wfmsynth/validate.py` has no entry for either mechanism

Both are covered by `tests/test_acquisition_path.py` (41 assertions, incl. 17 closed-form probe
rows) but neither appears in `validate.py`, so `python -m wfmsynth.validate` still reports a
green physics run for a chain with no probe and a DFE that diverges.

**Done when:** `validate.py` carries (a) the RC pole against `1/(2*pi*R*C)` in magnitude and
phase, and (b) a constructed-symbol round trip showing the recovered-clock DFE at zero symbol
errors and the fixed stride at the constellation's chance rate.

### `rx_ffe`'s tap spacing is quantised to whole samples

Not the DFE's defect — a time-invariant FIR cannot accumulate — but a real fixed error:
`int(round(samples_per_ui * spacing_ui))` misplaces every tap by up to half a sample, measured
at 0.020 UI for 7.143 samples/UI, constant from the first block of a record to the last.
Fractionally-spaced taps by interpolation would remove it, and would need `wfmsynth/rx.py`.

### The DFE's default amplitude normalisation is the 99th percentile of ISI-corrupted samples

Separate from the timing, and exposed by the same constructed answer. `_op_dfe` normalises the
sampled magnitudes by their own 99th percentile, which post-cursor ISI inflates above the
constellation's full scale, so the slicer's levels sit wrong even on a record with a perfect
clock: measured 12.3 % symbol error on a chain that reads perfectly with `scale=1.0`. The
`scale=` parameter is in; the default is unchanged because changing it is a compatibility
break. An AGC that estimates the level scale from the DECIDED levels rather than a percentile
of the raw samples would fix it without a parameter.

### `_op_dfe` renders equalised symbols onto the nominal timebase

`P.from_symbols(eq, n=len(x))` lays the equalised symbols back down at a uniform rate even
when the decisions were taken on a clock that was not uniform. The decisions and their instants
are right (`compose.dfe_decisions` returns both); only the waveform rendering is nominal.

### `physics._edge_disp` realises DCD at -2x the request (was also quantised to whole samples, fixed in 0.48.0)

Not this unit's file (`wfmsynth/physics.py`), so it is logged rather than changed. `dcd` is now a
first-class knob (`Signal.dcd(ps=)`, `compose._op_dcd`) with the standard definition; the SOURCE
route carried two defects: the quantisation is fixed (0.48.0, #98); the -2x remains. MEASURED on a 1024 UI clock pattern, fs=256e9, baud=16e9, as
`mean(high pulse width) - mean(low pulse width)` at the constructed 0 V threshold:

| `jitter=dict(dcd=...)` (samples) | stated | realised high-minus-low | ratio |
|---|---|---|---|
| 0.256 | 1.000 ps | -7.672703 ps | -7.67 |
| 1.024 | 4.000 ps | -7.672703 ps | -1.92 |
| 2.000 | 7.813 ps | -15.338243 ps | -1.96 |
| 4.000 | 15.625 ps | -30.656340 ps | -1.96 |

1. **Sign and scale.** `_edge_disp` adds `(jitter.dcd/2)*sign(diff(levels))`, i.e. rising edges
   LATER by dcd/2 and falling EARLIER by dcd/2, which makes each high pulse `2*dcd` SHORTER. By
   the standard definition the realised DCD is therefore about `-2x` the number asked for. The
   fix is `-(dcd/4)*sign(...)`, which makes `dcd` the high-minus-low width directly.
2. **Sub-sample quantisation.** `_place_symbols` lays the displaced edges down with
   `searchsorted` on the INTEGER sample grid, so `dcd=0.256` and `dcd=1.024` produce a
   BIT-IDENTICAL record (asserted in `tests/test_link_physics.py::
   test_the_indirect_route_quantises_sub_sample_dcd_to_a_bit_identical_record`). Every
   sub-sample DCD -- 1 ps is 0.256 samples on this grid, so all of them -- is unreachable. The
   same quantisation applies to Rj and Pj at the source, which is the larger problem: a 200 fs
   Rj request is 0.05 samples. The fix is to shape the edges on a sub-sample grid (or warp with
   `instrument.resample_at`, which is now available) instead of re-indexing integer samples.

Both gates are live and reachable in `tests/test_link_physics.py`; fixing either will fail them,
which is the intended signal.

### `acquire.acquire_record` samples the acquisition grid with LINEAR interpolation

`np.interp(t_acq, t_sim, conditioned)` -- not this unit's file (`wfmsynth/acquire.py`). Linear
interpolation of a bandlimited record is a lowpass with a large, frequency-dependent error.
MEASURED against the analytic tone at a half-sample offset, max absolute error on a unit tone:

| f/fs | `np.interp` | `instrument.resample_at` |
|---|---|---|
| 0.020 | 1.97e-03 | 1.11e-07 |
| 0.100 | 4.89e-02 | 1.01e-07 |
| 0.200 | 1.85e-01 | 1.22e-07 |
| 0.300 | 4.12e-01 | 1.30e-08 |

i.e. 18 % of full scale at 0.2 fs, six orders of magnitude worse than the windowed sinc. The
acquisition grid is exactly the place a real two-rate capture needs bandlimited resampling, and
the primitive now exists. Replace the `np.interp` call and add the tone-accuracy gate.

`instrument.timebase_jitter` has the same `np.interp` (per-sample random offsets, so the error
is a per-sample amplitude noise correlated with the local slope); it is in this unit's file but
changing it changes every record that has ever used it, so it is logged with the same fix.

### the new stages are not exported from `wfmsynth/__init__.py`

Not this unit's file. `instrument.resample_at`, `sample_positions`, `sample_clock`,
`clock_slip_samples`, `out_of_band_fraction` and `rx.agc`, `agc_gain`, `agc_level`,
`input_noise` are reachable as `wfmsynth.instrument.*` / `wfmsynth.rx.*` (both modules are
imported by the package) but are not in the top-level `from .instrument import (...)` /
`from .rx import ...` lists or `__all__`. Add them alongside `scope_bandwidth` and `ctle`.

### other constant fractional delays checked for #104, left as they are

`resample.shift` (used by `differential_pair` skew) already builds one fixed kernel, and the
`Segments` source delay goes through `joins.delay`, so it gained the speed-up. `_delay_steps`
(#98 carrier edges) delays each edge by its OWN fraction, so there is no single kernel to share.
`timing` and `apply_phase` warp by a per-sample phase (`np.interp`); a timing source that is a
pure constant offset is not a case the op has. `interleave_adc` skew is per-core, not one value.

## CI status

The current workflow uses a fast Linux/Python 3.12 gate for pull requests and a scheduled
Linux/Windows matrix for Python 3.9 and 3.12. It does not currently run macOS or a full
cross-platform matrix on every push. Update this section if the workflow policy changes.

## Contributing an item

Before adding work:

1. show the measured-data gap or downstream failure;
2. explain why composition of existing primitives is insufficient;
3. state compatibility and provenance effects;
4. define the measurable property and acceptable tolerance; and
5. write the validation assertion that will mark the item complete.

Completed items should move into the milestone table rather than accumulating historical
design essays in the active queue.
