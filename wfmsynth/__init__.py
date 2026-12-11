"""
wfmsynth — physics-informed synthetic waveform generation.

Generate realistic voltage-vs-time signals grounded in real signal-integrity physics:
frequency-dependent (causal) channels, transmission-line reflections, crosstalk,
decomposed jitter, AC-coupling, plus digital/RF carriers and full "deep-memory" scope
captures. Everything is validated (`wfmsynth.validate`) and depends only on numpy/scipy.

Modules / public API:
  physics       low-level primitives — lossy_channel, multi_reflection, crosstalk,
                ac_couple, inject_jitter, nrz, pam4, sine/square/triangle/sawtooth/dc,
                step/pulse/exp/chirp_sweep/two_tone/analog_noise, cmos, pass_fet,
                am_modulate/fm_modulate/pm_modulate, am, fm, psk, qam, chirp, ...
  iq            complex baseband: a constellation source with known symbols (map_bits, shape),
                upconvert / downconvert between I/Q and a real passband record, the stated
                low-pass (lowpass, lowpass_error), and the receiver (demodulate)
  domain        which domain ('real' | 'iq' | 'optical') each op accepts -- ACCEPTS is where
                an op opts in
  rf            what a transmitter, an oscillator and a channel do to an I/Q record, one op
                per effect: iq_imbalance, iq_offset, freq_offset, phase_noise, awgn, spur, dac
                -- and the measures that read a radio record back: spectrum / band_power /
                aclr, ccdf, and evm against the transmitted symbols (corrections opt-in, what
                they removed returned)
  capture       Signal.capture()'s file backend — load_values (.npy/.npz/.csv) and digest
                (a sha256 over sample VALUES, not file bytes)
  iqfile        I/Q recordings in open formats: read_iq() / capture(format=...) for
                interleaved binary, SigMF, CSV and MAT; to_sigmf() / to_interleaved() out;
                SigMF annotations <-> events; the byte-order check
  impairments   apply_impairment(name, x, rng), domain_randomize(x, rng), IMPAIRMENTS
  events        place_events / apply_events — localized needles + per-window labels
                (runt, glitch, ring, droop, slow_edge, clamped_exp, ...)
  eye           eye_density() — a record folded on the clock a CDR recovers from it
  grammar       carrier(), envelope(), sample(), generate() — compositional signals
  quinary       4D-PAM5 / 8B1Q4 — the four-pair quinary line code, its non-uniform symbol
                statistics, the transmit partial-response filter and the standard's
                transmitter test patterns
  pam4          deep_capture() — realistic segmented PAM4 scope captures with defects
  patterns      a NAME -> symbol-generator registry: register/resolve/describe/replay, a
                general arbitrary-polynomial LFSR and a block-repeat generator. Mechanisms live
                here; WHICH pattern a standard names is the caller's to register.
  stages        the two GENERAL stages behind Signal.law() and Signal.filter() -- a named
                transfer law (comparator, rectifier, dead zone, ...) and a stated linear
                filter (butter, cheby1, rrc, zpk, ...) for a shape that has no op of its own
  joins         where a second signal meets the chain: combine (sum, product, min, max of peer
                signals) and the signal-driven parameters gain/offset/gate/delay(by=)
  subchain      the ONE form of a signal held by an op's parameter -- a Signal, {"ops": [...]}
                or {"from": recipe} -- and its resolver, subchain.signal()
  sequence      chains joined in time or selected by a signal, behind Signal.sequence() and
                Signal.switch(): layout() of the segments, the join shape (ramp), splice, mux
  channels      several correlated channels from ONE recipe: Channels({name: chain}, shared=)
                and the `use(name)` op by which one chain refers to another
  network       a STATIC branched network with lossy lines, solved by nodal analysis in the
                frequency domain behind Signal.network(): net's vocabulary plus a `line`
  tolerance     unit-to-unit variation: tol() / corners() written where a number would go,
                Signal.unit(), unit_dataset(), unit_of()
  trigger       a triggered acquisition behind Signal.trigger(): render long, find an edge,
                pulse-width or runt condition, keep the window (or segments, or an average)
  segments      a segmented acquisition of a RARE event: Segments(chain, n=, arrival=,
                trigger=) renders each occurrence on its own short grid, with per-occurrence
                draws (tol(..., per="segment")), a trend() across them, variants and
                timestamps; segment_params() reads back what each occurrence used
  baseband      a channel stated at RF (lossy, sparam) applied to an I/Q record's envelope:
                the same response read at fc_hz + f
  ofdm          Signal.ofdm(): an OFDM source (an inverse FFT and a cyclic prefix per symbol)
                on an I/Q record, its resource grid, demodulate() and the EVM per element;
                register() for a caller's named parameter sets
  states        carrier("states"): a level that dwells in one of a few states for a time drawn
                from a stated distribution and jumps to the next -- burst noise, or an
                activity schedule for gate(by=) / switch(select=); intervals(), occupancy()
  recipes       useful ARRANGEMENTS as plain functions returning a chain: fading(),
                multipath() on an envelope; what a capture carries that is not the signal --
                flicker() (1/f noise from superposed two-state processes), hum(), ripple(),
                pickup(); a contact as an enable, bounce() and intermittent(); sources,
                oscillator_startup(), multitone() and buck() (a converter as one `net`);
                and mzi(), stray_reflection(), ring() and gas_cell() on a swept laser's
                field
  swept         Signal.laser(): a swept-wavelength laser, its field held in the frame of its
                own moving carrier; wavelength_map() is the ground-truth map from time to
                wavelength; Signal.resonator() is a ring solved in that frame (ring-down and
                all), steady() its response standing still. Read back with
                measure.swept_map / transmission / resonances
  validate      run as `python -m wfmsynth.validate` — hard physics-property assertions

A `Signal` chain is not just a serial link: `carrier()` also takes analog and CMOS/PWM
sources, `capture()` starts a chain from a real file, and `probe()`/`open_drain()`/`events()`
take a fuller instrument/bus pack (compensation, ground-lead ring, termination, AC coupling,
overload recovery; a wired-AND second sink; a pass-FET/analog switch; AM/FM/PM modulation via
`modulate()`) — every one of them the same op-chain, no second builder. See
`.claude/skills/wfmsynth/` (`SKILL.md` indexes `GUIDE.md`, `TRAPS.md` and `REFERENCE.md`).
"""
def _read_version(package_file=__file__):
    """The single source is `pyproject.toml`'s `version =`. GitHub #54: `__version__` and
    `pyproject.toml` were two independently-stated strings and had already drifted. GitHub #101:
    an editable install's metadata is written once, at install time, so after `git pull` it
    names an older release than the code in front of you and every recipe stamp was wrong.

    So the order is: a source checkout (a `pyproject.toml` of this project beside the package)
    reads that file; only a real wheel install, which has none, reads the installed metadata.
    A vendored copy inside another project is not mistaken for a checkout, because the file
    must name `wfmsynth`."""
    import re
    from pathlib import Path
    pyproject = Path(package_file).resolve().parent.parent / "pyproject.toml"
    try:
        # bytes, decoded by hand: a BOM or CRLF line ends (a checkout on Windows) must not hide
        # the line, and the quote may be either kind (TOML allows both)
        text = pyproject.read_bytes().decode("utf-8-sig", "replace").replace("\r\n", "\n")
    except OSError:
        text = ""
    if re.search(r"""^name\s*=\s*["']wfmsynth["']""", text, re.M):
        m = re.search(r"""^version\s*=\s*["']([^"']+)["']""", text, re.M)
        if m:
            return m.group(1)
    try:
        from importlib.metadata import version
        return version("wfmsynth")
    except Exception:                                      # not installed, or no metadata
        return "0.0.0+unknown"


__version__ = _read_version()


def _numpy_floor(version):
    """The warning for a numpy below the declared floor, or None. pip enforces the floor on an
    install; a source tree on PYTHONPATH gets no such check, so the import makes it."""
    try:
        major = int(str(version).split(".")[0])
    except ValueError:
        return None
    if major >= 2:
        return None
    return (f"wfmsynth needs numpy >= 2.0 and this is numpy {version}. Real-valued records "
            f"render as on numpy 2, but a complex record (I/Q or an optical field) does not "
            f"replay to the byte here, so its sample digest cannot be relied on. "
            f"Install numpy>=2.0 (and scipy>=1.13).")


def _warn_numpy_floor():
    import warnings
    import numpy
    msg = _numpy_floor(numpy.__version__)
    if msg:
        warnings.warn(msg, RuntimeWarning, stacklevel=3)


_warn_numpy_floor()

from . import (physics, impairments, events, grammar, pam4, grid, instrument, streams, compose,
               measure, sweep, cdr, eye, sparam, stream, simreal, rx, scene, optical, coding, bus,
               acquire, patterns, quinary, hdf5, capture, net, network, scenario, stages, iq, domain,
               tolerance, subchain, joins, sequence, channels, trigger, iqfile,
               rf, baseband, states, recipes, ofdm, swept, segments)
from .physics import (N, T, Jitter, response_cache, tx_ffe, carrier_symbols, from_symbols, resonant_reflection, de_emphasis_taps,
                      nominal_nonlinearity, crosstalk_matrix, crosstalk_sum, hybrid_echo,
                      single_pair_observation, db_to_coupling, differential_pair,
                      differential_mode, common_mode, supply_coupling)
from .grid import Grid
from .streams import Streams
from .impairments import (IMPAIRMENTS, apply_impairment, domain_randomize,
                          mix_at_constant_power, burst_gate, apply_gated, realistic_noise, drift,
                          electrical_idle)
from .events import (Event, EventList, place_events, apply_events, defect_symbols,
                     label_windows, windows_from_centers, nominal_ui_windows,
                     measure_window, ui_heights, eye_mask, slope_reversals,
                     step_overshoot_fraction, second_order_step, damped_sinusoid,
                     MECHANISMS, PLACEMENTS)
from .grammar import sample, generate, CARRIERS, ENVELOPES
from .pam4 import deep_capture, PATHOLOGIES
from .instrument import (interleave_adc, shaped_noise_floor, clip_adc, quantize_adc,
                         digitize as digitize_adc, scope_bandwidth, probe_loading, timebase_jitter,
                         store_record, quantisation_floor_db_per_hz,
                         sinad_noise_rms, converter_noise_rms)
from .compose import Signal, dataset, op_params, rederive_anchor, canonicalize, op_kind
from .measure import (eye_height, eye_width, best_phase, attributes, align_symbols, ground_truth,
                      pattern_period)
from .tolerance import tol, corners, select, trend, unit_dataset, unit_of
from .channels import Channels
from .segments import Segments, segment_params
from .iqfile import read_iq, to_sigmf, to_interleaved
from .sweep import hold_constant, realized_table, solve_monotonic
from .cdr import (recover_clock, jitter_transfer, tracked_out_fraction, ssc_phase,
                  apply_ssc, timing_source, apply_phase, phase_noise, recover_and_fold)
from .eye import eye_density, eye_recover, eye_crossings
from .sparam import (read_touchstone, write_touchstone, sparam_channel, touchstone_channel,
                     renormalize_s, check_response, read_mdif, MdifSweep, response_channel,
                     response_transfer)
from .stream import stream_convolve, stream_blocks, channel_fir
from .simreal import separability, feature_vector
from .rx import ctle, dfe, ffe
from .scene import Scene
from .optical import (to_optical, rin_noise, shot_noise, chromatic_dispersion, mpi, laser_chirp,
                      modulate_field, fiber, field_mpi, edfa, photodetect, tia)
from .coding import (dc_balanced, scramble_64b66b, running_disparity, max_run,
                     line_code, line_decode, coded_symbols, SCHEMES,
                     lfsr_keystream, scramble_additive, scramble_self_sync,
                     descramble_self_sync, scramble_64b66b_framed, descramble_64b66b,
                     scramble_128b130b, descramble_128b130b,
                     scramble_128b132b, descramble_128b132b,
                     encode_8b10b_words, decode_8b10b, code_8b10b,
                     pam4_gray_encode, pam4_gray_decode, pam4_gray_levels,
                     precode, precode_inverse, pam3_encode, pam3_decode,
                     GRAY_PAM4_BITS, PAM4_LEVELS_MV, PAM4_OUTER_MV,
                     PAM3_BLOCK_BITS, PAM3_BLOCK_SYMBOLS, PAM3_BITS_PER_SYMBOL)
from .patterns import (register_pattern, resolve_pattern, describe_pattern, replay_pattern,
                       PATTERNS)
from .quinary import (encode_8b1q4, quartet_subsets, quartet_constellation, quinary_volts,
                      partial_response, pam5_symbols, side_stream_bits, subset_indices,
                      test_mode_symbols, QUINARY_SYMBOLS, PARTIAL_RESPONSE_TAPS,
                      CLAUSE_40_BUDGET, SYMBOL_RATE_BD)
from .bus import open_drain, combine_drivers, uart_frame, uart_decode
# `scenario.schedule` is NOT re-exported at package level: `ws.schedule` reads as a verb
# with no object, and the word is already taken by the net op's own `schedule=`.
from .scenario import Hold, Agent, merge_holds, hold_windows
from .stages import LAW_KINDS, FILTER_KINDS
from .acquire import AcquisitionProfile, acquire_record, record_decimation

__all__ = [
    "physics", "impairments", "events", "grammar", "pam4", "grid", "instrument", "streams", "compose",
    "patterns", "register_pattern", "resolve_pattern", "describe_pattern", "replay_pattern",
    "PATTERNS",
    "measure", "sweep", "cdr", "eye", "sparam", "stream", "simreal", "rx", "scene", "optical", "coding", "bus", "acquire", "ctle", "dfe", "ffe", "Scene",
    # `capture` and `hdf5` are named as public modules in this file's own docstring, and
    # `resample` holds the interpolation kernel `physics` and `instrument` share. All three
    # were importable as `ws.<name>` but absent here, so `from wfmsynth import *` missed
    # them. (`opkeys` stays out on purpose: it is the generated parameter table.)
    "capture", "hdf5", "resample", "net", "network", "scenario", "stages", "iq", "domain", "joins",
    "trigger", "rf", "baseband", "recipes", "ofdm", "swept",
    "LAW_KINDS", "FILTER_KINDS",
    "iqfile", "read_iq", "to_sigmf", "to_interleaved",
    "Hold", "Agent", "merge_holds", "hold_windows",
    "AcquisitionProfile", "acquire_record", "record_decimation",
    "open_drain", "combine_drivers", "uart_frame", "uart_decode",
    "dc_balanced", "scramble_64b66b", "running_disparity", "max_run",
    "quinary", "encode_8b1q4", "quartet_subsets", "quartet_constellation", "quinary_volts",
    "partial_response", "pam5_symbols", "side_stream_bits", "subset_indices",
    "test_mode_symbols", "QUINARY_SYMBOLS", "PARTIAL_RESPONSE_TAPS", "CLAUSE_40_BUDGET",
    "SYMBOL_RATE_BD",
    "line_code", "line_decode", "coded_symbols", "SCHEMES",
    "lfsr_keystream", "scramble_additive", "scramble_self_sync", "descramble_self_sync",
    "scramble_64b66b_framed", "descramble_64b66b",
    "scramble_128b130b", "descramble_128b130b", "scramble_128b132b", "descramble_128b132b",
    "encode_8b10b_words", "decode_8b10b", "code_8b10b",
    "pam4_gray_encode", "pam4_gray_decode", "pam4_gray_levels",
    "precode", "precode_inverse", "pam3_encode", "pam3_decode",
    "GRAY_PAM4_BITS", "PAM4_LEVELS_MV", "PAM4_OUTER_MV",
    "PAM3_BLOCK_BITS", "PAM3_BLOCK_SYMBOLS", "PAM3_BITS_PER_SYMBOL",
    "to_optical", "rin_noise", "shot_noise", "chromatic_dispersion", "mpi", "laser_chirp",
    "modulate_field", "fiber", "field_mpi", "edfa", "photodetect", "tia",
    "stream_convolve", "stream_blocks", "channel_fir", "separability", "feature_vector",
    "eye_density", "eye_recover", "eye_crossings",
    "recover_clock", "jitter_transfer", "tracked_out_fraction", "ssc_phase", "apply_ssc",
    "timing_source", "apply_phase", "phase_noise", "recover_and_fold",
    "read_touchstone", "write_touchstone", "sparam_channel", "touchstone_channel",
    "renormalize_s", "check_response", "read_mdif", "MdifSweep", "response_channel", "response_transfer",
    "N", "T", "Grid", "Jitter", "Streams", "response_cache", "tx_ffe", "carrier_symbols", "from_symbols", "resonant_reflection", "de_emphasis_taps",
    "nominal_nonlinearity", "crosstalk_matrix", "crosstalk_sum", "hybrid_echo",
    "single_pair_observation", "db_to_coupling",
    "differential_pair", "differential_mode", "common_mode", "supply_coupling",
    "IMPAIRMENTS", "apply_impairment", "domain_randomize",
    "mix_at_constant_power", "burst_gate", "apply_gated", "realistic_noise", "drift", "electrical_idle",
    "Event", "EventList", "place_events", "apply_events", "defect_symbols",
    "label_windows", "windows_from_centers", "nominal_ui_windows",
    "measure_window", "ui_heights", "eye_mask", "slope_reversals",
    "step_overshoot_fraction", "second_order_step", "damped_sinusoid",
    "MECHANISMS", "PLACEMENTS",
    "sample", "generate", "CARRIERS", "ENVELOPES", "deep_capture", "PATHOLOGIES",
    "interleave_adc", "shaped_noise_floor", "clip_adc", "quantize_adc", "digitize_adc",
    "scope_bandwidth", "probe_loading", "timebase_jitter", "store_record",
    "sinad_noise_rms", "converter_noise_rms",
    "quantisation_floor_db_per_hz",
    "tol", "corners", "select", "trend", "unit_dataset", "unit_of", "tolerance", "subchain", "sequence",
    "Channels", "channels", "states", "Segments", "segments", "segment_params",
    "Signal", "dataset", "op_params", "rederive_anchor", "canonicalize", "op_kind",
    "eye_height", "eye_width", "best_phase", "attributes", "align_symbols", "ground_truth", "pattern_period",
    "hold_constant", "realized_table", "solve_monotonic", "__version__",
]
