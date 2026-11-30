# wfmsynth traps

Moved verbatim from `SKILL.md` (GitHub #107). List the titles with
`grep -n "^[0-9]*\. \*\*" TRAPS.md`; `SKILL.md` maps each area to its numbers.

## What people get wrong

Each of these is silent. The record renders, the digest is stable, and it is not the record that
was asked for.

1. **`sample_clock(n_out=)` is a record LENGTH, not a rate.** To store at a rate below the
   synthesis grid, use `acquire(AcquisitionProfile(sample_rate_hz=, record_length=, ...))`.
   Passing `n_out` with a real `ppm` truncates the record instead of resampling it — half the
   record silently disappears, and any defect in the discarded half becomes a label asserting a
   defect that is not there. The raw op's `ppm` is a rate *scaling* against the grid, not a small
   offset; see `REFERENCE.md`.
2. **`waveform()` returns normalised amplitude, about ±1 — not volts.** `Grid(v_full=)` is
   recorded in the recipe and does not scale the output. Convert with `x * 0.5 * v_full`.
3. **`Signal(seed=)` does not seed the pattern phase.** `Signal(seed=7)` and `Signal(seed=99)`
   give bit-identical waveforms unless you pass `carrier(..., seed=)`. A thousand records from
   one template otherwise share one PRBS phase, and a model learns the position. The same
   holds for `iq(..., prbs=)`: seeds 1 and 99 transmit identical symbols; vary `prbs_seed=`.
4. **Below about 8 samples across the transition you are measuring the grid, not the signal.**
   The delivered 10–90 % rise time is the one requested to within 1.2 % at k = 8 and 0.04 % at
   k = 32. Under `tr_frac × samples_per_ui = 2` the library clamps to two samples and warns, and
   from there down every rise time, jitter and slew figure is the grid's. Measure `tr` on the
   record rather than trusting the request.
5. **An op refuses a parameter it does not read**, naming the nearest key. Read the message. The
   habit it does not excuse: **assert the effect, never the call.**
6. **`carrier(pattern=)` takes only built-in sequences.** A registered name renders through
   `Signal.pattern(name, length=...)`; symbols you already hold go through `Signal.symbols([...])`.
   `carrier(symbols=...)` does not exist.
7. **Read an event's `t_s`, not its `sample`.** `Event.sample` indexes the grid the event was
   placed on, and anything that resamples leaves it pointing elsewhere — possibly past the end of
   the stored record. `int(e.t_s * fs_stored)` is the index, good to a few samples of front-end
   group delay.
8. **HDF5 `full_scale` must contain the record's own excursion**, which is wider than the
   transmitter's amplitude once a channel, a defect and a supply have added overshoot. It is not
   `v_full`. A window narrower than the record is refused rather than clipped.
9. **`pattern_period` returns *a* period, not the fundamental** — an integer multiple, scoring
   1.000 either way, because the autocorrelation ties exactly at every multiple and float noise
   breaks the tie. Take the period from the registry when you know the pattern.
10. **`BW × tr = 0.3497` (10–90 %) and `0.1348` (30–70 %) are single-pole constants.** 10–90 %
    holds within 0.2 % on the library's default Bessel-4 front end; 30–70 % is 0.149 there, 10 %
    off. Convert a 30–70 % specification with care.
11. **Index per-record data by record identity, never by row position.** One filter or reshard
    upstream and every record wears another record's labels.
12. **Measure with an instrument that can see the effect.** Sub-sample displacement read with
    integer sample counts returns exactly zero, so duty-cycle distortion measures as absent when
    it is present and correct. Calibrate on a known answer first.

13. **`eye_height` requires `levels` and has no default.** 2 for NRZ, 4 for PAM4, N for PAM-N.
    Reading a binary record as four levels measures an eye that is not there, and does it
    silently: 0.0017 against the 0.0432 one such record actually has. The level count is a
    property of the record rather than a preference, so there is nothing sensible to default to.
14. **`eye_contour` floors once the eye closes**, so it is not a health check on a closed eye:
    past closure it sits near zero whatever you do to the channel. `eye_sigma` goes negative
    there, which is the eye being shut rather than an error, and still separates one closed eye
    from another.
15. **`eye_density` returning zeros means the clock did not lock, not that the record is empty.**
    Check `meta['traces']`: zero, with `meta['clock']['reason']` one of `short`, `edges`,
    `nolock`, `nowindow`, `toofast` or `still`. The threshold is `eye.LOCK_RMS_UI = 0.25` against
    `clock['lockRmsUi']`, and on a failure the clock dict carries only five keys — every lock
    diagnostic, `residualRmsUi` included, is absent rather than zero. `reason == 'fromgrid'` is
    NOT a failure: the period was fitted to the edges but seeded by the grid's rate, so the
    picture is real and only the clock is partly the grid's. A mid-reach lossy chain failing to
    lock at the pad is ordinary. To see the impairment anyway, fold on nominal centres with
    `eye.density(x, centres, ui)` — the lower-level call that takes centres instead of recovering
    them — and say on the plot that it is a nominal-centre fold rather than a recovered eye.
16. **Exporting for a bench instrument means modelling that instrument first.** A record taken
    straight off the synthesis grid has a full-rate, full-bandwidth, infinite-resolution edge;
    loaded onto a scope it looks like nothing that scope could have captured, so any margin or
    rise time read off it describes the simulation. Put the probe, the front end, the sample rate
    and the converter in the chain before writing the file, and pass the STORED rate to the
    exporter. `REFERENCE.md` has the parameters.
17. **After `acquire()`, `trigger` or `downconvert(fs_out_hz=)`, `Signal.grid` is the SYNTHESIS
    grid — use `Signal.stored_grid(x)`.** `Signal.grid` is the rate and length the chain was
    built on, not the record in your hand, and handing it to a measurement raises nothing:
    `measure` folds at the wrong symbol period and returns a plausible number. MEASURED on an
    80 → 40 GSa/s acquisition, `eye_height` reads 0.6184 against the true 0.5896 — 4.9 % out,
    silently. The same rule for ops: the NAMED link and instrument ops (`scope`, `lossy`,
    `events`, ...) placed AFTER an acquisition still read the synthesis rate, so put them
    before it; `filter`, `law`, the joins and the I/Q impairments run at the stored rate.
18. **A unipolar source (`cmos`, and any future one) stays in real volts, not the ±1 the rest of
    `carrier` uses.** `x * 0.5 * v_full` is the wrong conversion once a chain contains one — the
    array already IS volts. `cmos`'s `tr_s` is also an absolute edge time in seconds, unlike
    `square`'s `tr_frac`: a real gate's edge does not shrink as it is clocked faster.
19. **`modulate(kind="ook", ...)` needs `suppressed=True` for a unipolar (0/1) message.**
    `(1 + depth * message)` never reaches 0 for a message that only goes 0..1; `depth * message`
    does. The same trap applies to any two-level message that is not centred on 0.
20. **`capture(path=...)` digests the sample VALUES, not the file's bytes**, at the moment
    `.capture()` is called — as long as the VALUES a different codec or dtype round-trips are
    unchanged, the digest still matches (a lossy dtype, e.g. float64 rounded through float32,
    changes the values and correctly fails to match). A file that has since changed is a named
    error at render time, not a silently different waveform under the same recipe. `embed=True`
    drops the file dependency entirely.
21. **`capture()`'s `fs_hz=` is provenance, not a rate for the rest of the chain.** It is what
    `resample=True` resamples FROM; it does not make `lossy(loss_at_ghz=...)`, `probe(bw_hz=...)`
    or any other Hz-denominated knob downstream mean anything real. Those read `grid.fs`, so a
    `capture()` chain needs its own `Grid(fs=..., n=...)` matching the file's rate — a
    `capture()`-only `Signal()` with no `Grid` renders against no real rate at all, silently.
22. **`open_drain`'s sink decision thresholds the incoming carrier at the MIDPOINT of its OWN
    excursion, not at an absolute level.** A `dc` carrier — any level, any sign — straddles a
    single value and never sinks; only a carrier that actually toggles (`nrz`, `square`, `cmos`,
    ...) drives the bus. The first device's on-resistance is the existing `r_sink_ohm` (default
    20.0); a second device (`second=...`) adds its own `r_sink_b_ohm` — there is no
    `r_sink_a_ohm`.
23. **An under-resolved `step`/`pulse`/`cmos` edge clamps to the 2-sample floor and WARNS**,
    the same visible clamp `physics.resolve_rise_time` gives every UI-fraction edge in this
    library (`carrier(tr_frac=...)`). `tr_s`/`tr_frac` here are absolute or a fraction of the
    RECORD, not of a UI, but the floor and the warning are the same mechanism.

24. **On a shared net, size the grid from the fastest MODE, not the bit rate.** A 60 ohm
    switch between two bus capacitances is a nanosecond redistribution on a microsecond bus —
    three decades apart, and a bit-rate-derived grid measures none of it. `Signal.net()` says
    so rather than returning a staircase. The same rule as #4, but the fast thing is no longer
    the edge you asked for.
25. **An under-sampled RING does not go missing, it ALIASES.** A decay the grid cannot show is
    simply absent from the record; a ring the grid cannot show comes back at a frequency that
    is not the circuit's and looks entirely plausible. With an inductance on the net, size the
    grid for 8 samples per ring period (`f0 = 1/(2*pi*sqrt(L*C))`), not just for the edge. The
    solver warns below that and says explicitly when the record's ring is an alias.

Composition and I/Q added these. Each renders, replays and digests cleanly, and is wrong.

26. **A builder method MUTATES the Signal and returns it.** `base.lossy(...)` then
    `base.rx_noise(...)` is one chain with both ops. Branch with `base.copy().lossy(...)`.
27. **A `Signal()` sub-chain is drawn under the PARENT's seed and namespace**, so it is not
    `that_signal.waveform()`; what was used is `sig.subchain("crosstalk/1/aggressor")`.
    `{"from": recipe}` is the opposite trap: pinned, unit included, so a loop that varies the
    parent's seed (or calls `unit()`) embeds the same lane in every record.
28. **`timing(rj_ps=)` is per sample, `carrier(jitter=dict(rj=))` is per edge.** The first draws
    a fresh offset for every sample, so an edge shows less than asked once a filter follows (0.5 ps
    asked read 0.32 ps through a 6 GHz scope). `carrier(jitter=)` is in SAMPLES and moves each
    edge once, sub-sample included; for "x ps rms per edge" ask it for `x_ps * fs / 1e12`.
29. **Randomness inside a SHARED chain is the same draw on every channel that uses it.** Right
    for a PLL, wrong for noise: put `rx_noise` on each channel.
30. **`by=` is the quantity itself.** A 3 % ripple is `gain(by=)` a sine of amplitude 0.03 with
    `offset=1.0`; without the offset the record is multiplied by a signal that crosses zero.
    `delay(by=)` is seconds. And `combine` ADDS: two drivers on one node are `Signal.net()`.
31. **Label from `events.on_record()`.** A loop over `events` also sees an aggressor's glitch,
    an enable's edge and each trigger firing, none a defect on this record.
32. **Split a unit dataset on `ws.unit_of(recipe)`**, never at random. And a tolerance is drawn
    when the op is ADDED: changing `sig.seed` later redraws nothing, `sig.unit(seed)` does.
33. **Raw EVM after any front end is a rotation, not distortion.** `rf.evm` fits nothing unless
    asked: name `correct=("gain", "phase")` (and `"frequency"`), and read `["removed"]`. A
    `reference="decided"` EVM reads LOW once decisions fail in noise.
34. **`awgn`'s reference power is the record as it reaches the op**, start-up, leak and spurs
    included: "Es/N0 = 25 dB" against a unit-power constellation needs `ref_power=1.0`.
35. **An I/Q file's `scale` is the value of ONE COUNT, and a wrong one cannot be detected.**
    Read with exactly what the writer returned.

The last round (OFDM, envelope channels, dwelling sources, recipes, the optical field) added
these.

36. **State `prbs_seed=` on `ofdm` (and `iq`).** The default LFSR state emits almost only
    zeros for its first few hundred bits, so the first OFDM symbols carry one constellation
    point on every subcarrier and are impulses: MEASURED 15.5 dB peak-to-average on 52 QPSK
    subcarriers with `prbs=31`, against 11.6 dB with a stated seed.
37. **`ofdm`'s `cp=` and `window=` are samples at the FFT rate** (`n_fft * scs_hz`), not
    seconds and not the grid's samples (a time is refused, with the count it comes to). And
    the `"equalizer"` correction is ONE coefficient per subcarrier for the whole record: on a
    channel that moves within it (fading), measure in blocks: `rf.evm(..., ofdm=, block=16)`.
38. **EVM of a gated or bursty record counts what was never sent.** MEASURED on an OFDM burst
    schedule: 76.5 % over every symbol against 5.6 % over the symbols inside an on interval.
    Select the symbols from the schedule's own intervals: `rf.evm(..., ofdm=, symbols=mask)`.
    And `dwell[i]` belongs to `levels[i]`, whose default is `[0.0, 1.0]`: `dwell=[a, b]` alone
    is OFF for `a`, on for `b`.
39. **A sub-chain that draws nothing is the SAME signal every time it is written.** Two
    `Signal().carrier(...).eo()` peers in a `combine` are one laser, fully coherent (4x the
    power, or none); two `recipes` paths of one transmitter are one transmission. Independence
    needs something drawn (`eo(linewidth_hz=)`, a fade) under its own role.
40. **`photodetect()` draws shot noise unless `shot=False`**, and a swept record through it is
    noisy before any device is in the chain.
41. **A deterministic recipe does not vary with the seed.** `hum`, `ripple`, `pickup`,
    `bounce`, `multitone` and `oscillator_startup` draw nothing, so a thousand records from
    one template carry the same hum at the same phase. Vary a number: `phase_rad=` on `hum`,
    `ripple` and `pickup`; `t_s=` on `bounce`; `phase="random", seed=` on `multitone`;
    `startup_s=` on `oscillator_startup`.
42. **A state source's cut intervals are not draws.** The interval in force at t = 0 and the
    last one carry `complete: False`; in a dwell histogram they bias it short. So does one
    that a `sequence` segment, a `trigger` / `acquire` window or a `delay` ended: it stops at
    the cut. After a moving `delay(by=<chain>)` every `dwell_s` is the delayed record's
    (stretched or squeezed with the samples), so none is the draw. After `trigger`, or in a restarting `sequence` segment, the state in force at
    the window's START is missing from the event list altogether.
43. **`recipes.fading` averages to unit power only over many Doppler periods**: MEASURED
    0.971 over 52 periods, and a first-path power of 1.34 over 10. Size the record from the
    Doppler, as from the pattern period.
44. **A mode hop moves the truth, and the reference interferometer cannot see it**: the
    fringe count misses a step of whole fringes, so `measure.swept_map` is wrong after the
    hop by about its size (MEASURED 28 pm for a 30 pm hop). That is the bench's failure
    reproduced, not a bug: read `swept.wavelength_map` for the truth and the `mode_hop` event
    for where.
45. **`filter` on a laser's field tracks the moving carrier**; it is not a fixed optical
    passband. `fiber` there still uses its own `wavelength_nm`.

A segmented acquisition (0.47) added this one.

46. **A chain moved into `ws.Segments` renders on the OCCURRENCE's grid, not the long one.**
    Anything the chain sizes from the grid's LENGTH rather than in seconds or samples comes
    out different there: an `events` op on a carrier with no symbol clock takes its width
    from a nominal 32 UI across the render. MEASURED: a glitch 703 samples wide on a
    90000-sample render is 5 wide on a 700-sample one, and nothing says so. State it
    (`events(..., width=8)` is 8 on both), and compare the event list before trusting a
    population first built on a long render.
47. **A stage holds the record's first and last samples; an impulse at index 0 is a step
    down.** Since 0.48.0 every linear stage takes the line to have been at `x[0]` before the
    record and to stay at `x[-1]` after it, so a record idling at 3.3 V stays at 3.3 V times the
    stage's DC gain (a record that starts and ends at exactly zero is unchanged). To read an
    impulse response, put the impulse past sample 0 or run the stage inside `with
    ws.physics.zero_edges():`; an impulse at index 0 otherwise returns the response plus the
    settling from a held 1 to 0. The same context zero-pads on purpose, for a transmission that
    STARTS at the first sample.
48. **`step` and `pulse` are bipolar about `offset`; only `exp` is one-sided.** They rest at
    `offset - amp` and go to `offset + amp` (an excursion of `2*amp`), as `sine` and `square`
    do. "Rest at 0, dip to -1.3" is `amp=-0.65, offset=-0.65`, not `amp=-1.3`; say it as
    `carrier("pulse", **ws.physics.levels(0.0, -1.3), ...)`.
49. **A record opens on a running link only where its history can be rendered.** By default (0.49)
    a record from a pattern carrier (`nrz`, `pam4`, `pam<N>`) is a window on a link that was
    already running, with the same symbols, events, stored samples and window noise it would
    otherwise have. Elsewhere it still opens as the link SWITCHING ON at sample 0, and a stage
    with memory answers that: 491 mV on the first pattern repeat of a 0.8 V link through 12 dB.
    That is an analog, CMOS or captured source, an explicit `symbols`/`coded` stream, an
    `iq`/`ofdm` burst or optical field, a chain in `ws.Channels`/`ws.Segments`, and a chain
    holding a sub-chain, a second-signal op (`crosstalk`, `hybrid_echo`, `multipair`, `pass_fet`,
    a second `open_drain` sink) or an op placed at an absolute time or sized per record
    (`reflect()` without `td_ps=`, `trigger`, `net`). Adding one of those to a chain turns its
    history OFF. `lead_plan()` is None there; `with_lead_in()` raises the reason;
    `with_lead_in(0)` asks for the switch-on. Replaying by hand, pass
    `lead_in=recipe.get("lead_in", 0)`: a recipe without the key means no history.
