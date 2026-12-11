"""
wfmsynth.compose — provenance-first composable synthesis.

Build a signal as an ordered graph of components, each recording its type and the exact
knob values used, so every waveform carries a complete, serializable **recipe**. The
recipe round-trips: `Signal.from_recipe(r).waveform()` reproduces the samples bit-for-bit
(a property asserted in `wfmsynth.validate`). That turns synthetic data into
ground-truth-to-arbitrary-depth training data — you know precisely what produced each
waveform — and makes datasets reproducible, diffable and auditable.

    g = Grid(fs=256e9, baud=112e9, n=1 << 14)
    sig = (Signal(seed=42, grid=g)
           .carrier("pam4", n_ui=g.n // 8, pattern="prbs13q", jitter=dict(rj=0.4))
           .lossy(loss_db=15.0, loss_at_ghz=26.0, causal=True)
           .reflect(td_ps=55.0, gamma_s=0.4, gamma_l=0.4)
           .digitize(snr_db=32.0, enob=5.5, interleave=dict(m_cores=4, offset_mm=0.01)))
    x, recipe = sig.waveform(), sig.recipe()        # samples + full provenance (JSON-able)
    assert (Signal.from_recipe(recipe).waveform() == x).all()   # exact round-trip

A record is a WINDOW ON A RUNNING LINK by default (0.49, #109): the chain is rendered with a
measured stretch of the same signal's history ahead of the record and only the window is handed
back, so no stage answers a turn-on at sample 0. The window holds the same symbols, events and
stored samples it would otherwise; `with_lead_in(0)` renders the link switching on instead, which
is byte-identical to a pre-0.49 render, and is what a recipe without a `lead_in` key means. Where
history cannot be rendered without inventing it the record renders as before; `lead_plan()` says
which (see `Signal.with_lead_in`).

Ops compose over the validated primitives (`physics`, `instrument`), so every knob is a
real, documented parameter — nothing is hidden or randomized-but-unrecorded. Randomness
(jitter, ADC noise) is driven by the Signal's single seed, threaded through the ops in
order, which is what makes the round-trip exact.
"""
from __future__ import annotations
import dataclasses
import difflib
from dataclasses import asdict as _asdict, dataclass, field
from typing import Optional
import warnings

import re

import math

import numpy as np
from scipy.signal import resample_poly

from . import physics as P
from . import baseband as BB
from . import opkeys as OPKEYS
from . import subchain as SUB
from . import tolerance as TOL
from . import channels as CH
from . import instrument as INST
from . import domain as DOMAIN
from . import trigger as TRIG
from . import events as EV
from .grid import Grid
from .streams import Streams
from .stages import LAW_KEYS as _LAW_KEYS, FILTER_KEYS as _FILTER_KEYS
from . import rf as RF
from .rf import AWGN_KEYS as _AWGN_KEYS, DAC_KEYS as _DAC_KEYS
from . import states as STATES
from .states import KEYS as _STATES_KEYS
from . import ofdm as OFDM
from .ofdm import KEYS as _OFDM_KEYS
from . import swept as SW
from .swept import LASER_KEYS as _LASER_KEYS, RESONATOR_KEYS as _RESONATOR_KEYS


def _resample_held(x, up, down):
    """`resample_poly` with the record's end samples held past its ends, not zeros: a record
    that idles at a level is resampled to that level from its first sample to its last."""
    return resample_poly(x, up, down, padtype="edge" if P._EDGE_HOLD else "constant")


# --------------------------------------------------------------- op executors
# Each executor takes (x, params, streams, grid, idx). Randomness is drawn from a named
# ROLE stream (`streams.role(...)`) keyed by factor + op index, never from a single
# shared rng — so re-rolling one factor leaves every other factor bit-identical.
def _grid_n(grid, p):
    return p.get("n", grid.n if grid is not None else None)


def _carrier(p, streams, grid, idx):
    j = p.get("jitter")
    jitter = P.Jitter(**j) if j else None
    common = dict(n_ui=p.get("n_ui", 32), tr_frac=p.get("tr_frac", 0.15),
                  seed=p.get("seed", 1), n=_grid_n(grid, p), causal=p.get("causal", False),
                  jitter=jitter, rng=streams.role(f"jitter/{idx}"))
    if p["kind"] == "pam4":
        return P.pam4(pattern=p.get("pattern", "legacy"), **common)
    if p["kind"] == "nrz":
        return P.nrz(pattern=p.get("pattern", "legacy"), **common)
    # pam<N> for any other N. 'pam4' is matched above and keeps its own map, so no PAM4
    # stream can reach the generic path.
    m = re.fullmatch(r"pam(\d+)", str(p["kind"]))
    if m:
        return P.pam(int(m.group(1)), pattern=p.get("pattern", "uniform"), **common)
    # a unipolar, VOLTS-NATIVE analog source (see physics.cmos): not on the +/-1 amp/offset
    # convention every other analog kind shares, so it gets its own small dispatch rather than
    # being squeezed through the generic kwarg map below.
    if p["kind"] in P.VOLTS_ANALOG_KINDS:
        kw = dict(n=_grid_n(grid, p), fs=getattr(grid, "fs", None))
        for k in ("v_lo", "v_hi", "duty", "f_hz", "cycles", "tr_s", "phase_rad", "causal"):
            if k in p:
                kw[k] = p[k]
        return {"cmos": P.cmos}[p["kind"]](**kw)
    # analog and arbitrary carriers. These are not data, so the symbol-oriented arguments in
    # `common` do not apply to them: they take a frequency and the grid.
    if p["kind"] in P.ANALOG_KINDS or p["kind"] == "arbitrary":
        kw = dict(n=_grid_n(grid, p), fs=getattr(grid, "fs", None))
        for k in ("f_hz", "cycles", "amp", "offset", "phase_rad", "duty", "symmetry",
                  "tr_frac", "level", "causal", "band_limit_tr",
                  "t_step_s", "t_step_frac", "tr_s", "t_start_s", "t_start_frac",
                  "width_s", "width_frac", "tau_s", "tau_frac", "decay",
                  "f0_hz", "f1_hz", "method", "amp1", "amp2", "phase1_rad", "phase2_rad",
                  "f2_hz", "rms", "df", "pink_frac", "band_lo_hz", "band_hi_hz"):
            if k in p:
                kw[k] = p[k]
        if p["kind"] == "arbitrary":
            fn = p.get("fn")
            if not callable(fn):
                raise ValueError("carrier kind 'arbitrary' needs a callable `fn(t)`; it is "
                                 "not serialisable, so a recipe carrying it cannot be "
                                 "replayed from JSON alone")
            return P.arbitrary(fn, **{k: v for k, v in kw.items()
                                      if k in ("n", "fs", "band_limit_tr", "causal")})
        fn = {"sine": P.sine, "square": P.square, "triangle": P.triangle,
              "sawtooth": P.sawtooth, "dc": P.dc, "step": P.step, "pulse": P.pulse,
              "exp": P.exp, "chirp": P.chirp_sweep, "two_tone": P.two_tone,
              "noise": P.analog_noise}[p["kind"]]
        import inspect
        ok = set(inspect.signature(fn).parameters)
        kw2 = {k: v for k, v in kw.items() if k in ok}
        if p["kind"] == "noise" and "rng" in ok:
            kw2["rng"] = streams.role(f"carrier_noise/{idx}")
        return fn(**kw2)
    if p["kind"] == "states":
        return STATES.run(streams, grid, idx)         # refused: a bare spec has no event list
    raise ValueError(f"unknown carrier kind {p['kind']!r} (use 'nrz', 'pam4', 'pam<N>', "
                     f"one of {P.ANALOG_KINDS}, one of {P.VOLTS_ANALOG_KINDS}, 'states', or "
                     f"'arbitrary')")


# ------------------------------------------------------------------ which roles an op draws
# `Signal.roles()` is this table. It has to say exactly what the executors above and below do:
# a role listed here that nothing draws makes `contrast()` return the record unchanged, which
# reads as "this factor does not matter"; a draw under a role not listed here is randomness
# that cannot be held or re-rolled by name. `tests/test_roles_complete.py` checks both
# directions against the generators themselves, on a chain per role.
def _warn_undrawn(who, st, listed):
    """A re-rolled role that an op was handed and drew nothing from. It was always accepted
    (the name is real), so it still is -- but the sibling is the record again, and that is
    said rather than left to read as "this factor does not matter"."""
    undrawn = st.undrawn()
    if undrawn:
        warnings.warn(
            f"{who}: {undrawn} is handed to its op, but with these parameters the op draws "
            f"nothing from it, so re-rolling it changed nothing and the sibling is this record "
            f"again. roles() lists what this record draws: {listed}",
            RuntimeWarning, stacklevel=3)


def _spec_roles(spec, tag, default_kind="nrz"):
    """The roles a BARE carrier spec draws (`aggressor=dict(n_ui=..., jitter=...)`), which is
    rendered by `_carrier` under `tag`. A sub-chain lists its own, under its namespace."""
    if not isinstance(spec, dict) or SUB.is_subchain(spec):
        return []
    kind = str(spec.get("kind", default_kind))
    out = []
    if (kind == "nrz" or re.fullmatch(r"pam\d+", kind)) and _rj(spec.get("jitter")):
        out.append(f"jitter/{tag}")
    if kind == "noise":
        out.append(f"carrier_noise/{tag}")
    return out


def _rj(jitter):
    """True when a `jitter=` dict draws: only `rj` is random (`pj` and `dcd` are stated)."""
    return isinstance(jitter, dict) and float(jitter.get("rj") or 0.0) > 0.0


def _op_roles(op, i):
    """The role names op `op` at index `i` draws from, in a fixed order."""
    name = op["op"]
    if name == "carrier":
        return [f"states/{i}"] if op.get("kind") == "states" else _spec_roles(op, i)
    if name in ("symbols", "coded"):
        return [f"jitter/{i}"] if _rj(op.get("jitter")) else []
    if name == "crosstalk":
        return _spec_roles(op.get("aggressor", {"n_ui": 32, "seed": 7}), f"xtalk{i}")
    if name == "modulate":
        return _spec_roles(op.get("message"), f"modulate_msg{i}", "sine")
    if name == "hybrid_echo":
        return _spec_roles(op.get("own", {"n_ui": 32, "seed": 7}), f"echo{i}")
    if name == "open_drain":
        return (_spec_roles(op.get("second"), f"open_drain_second{i}")
                + [r for j, e in enumerate(op.get("others") or ()) if isinstance(e, dict)
                   for r in _spec_roles(e.get("source"), f"open_drain_other{i}_{j}")])
    if name == "pass_fet":
        return _spec_roles(op.get("gate", {}), f"pass_fet_gate{i}", "square")
    if name == "net":
        return [r for d in op.get("drivers") or () if isinstance(d, dict)
                for r in _spec_roles(d.get("source"), f"net/{i}/{d.get('id')}/carrier", "")]
    if name == "trigger":
        return [f"trigger/{i}"] if op.get("jitter_s") else []
    if name == "digitize":
        out = [f"noise/{i}"] if ("snr_db" in op or op.get("noise_rms")) else []
        return out + ([f"interleave/{i}"] if op.get("interleave") else [])
    if name == "events":
        out = []
        if op.get("on", "symbols") not in ("times", "intervals") and op.get("indices") is None:
            out.append(f"events/{i}")
        if op.get("on") == "aggressor":
            out += _spec_roles(op.get("aggressor"), f"events_aggr{i}")
        return out
    if name == "probe":
        return [f"probe/{i}"] if op.get("noise_rms") else []
    if name == "timing":
        return [f"timing/{i}"] if (op.get("rj_ps") or op.get("phase_noise")) else []
    if name == "rx_noise":
        return [] if op.get("rms") == 0.0 else [f"rx_noise/{i}"]
    if name == "timebase":
        return [f"timebase/{i}"] if op.get("rms_ps", 0.5) else []
    if name in ("phase_noise", "awgn"):
        return [f"{name}/{i}"]
    if name == "nonlinearity":
        return [f"nl_noise/{i}"] if float(op.get("level_noise") or 0.0) > 0.0 else []
    if name == "optical":
        return ([f"rin/{i}"] if "rin_db_per_hz" in op else []) + \
               ([f"shot/{i}"] if op.get("shot") else [])
    if name == "eo":
        return [f"linewidth/{i}"] if op.get("linewidth_hz") else []
    if name == "edfa":
        return [f"ase/{i}"]
    if name == "photodetect":
        return [f"shot/{i}"] if op.get("shot", True) else []
    if name == "tia":
        return [f"tia/{i}"] if op.get("thermal_rms") else []
    if name == "store":
        return [f"store/{i}"] if op.get("dither_lsb") else []
    if name == "acquire":
        prof = op.get("profile") or {}
        converter = (prof.get("bits") is not None and prof.get("enob") is not None
                     and prof.get("clip_full_scale") is not None)
        draws = (prof.get("sample_clock_jitter_rms_s") or prof.get("noise_floor")
                 or converter or prof.get("interleave"))
        return [f"acquire/{i}"] if draws else []
    return []


def _op_carrier(x, p, streams, grid, idx):
    if p.get("kind") == "states":                 # a renewal process (`wfmsynth/states.py`)
        STATES.check(p)
        return STATES.run(streams, grid, idx, n=_grid_n(grid, p),
                          **{k: p[k] for k in _STATES_KEYS if k in p})
    _warn_default_n_ui(p, grid)
    return _carrier(p, streams, grid, idx)


def _warn_default_n_ui(p, grid):
    """`n_ui` defaults to 32 symbols stretched over the record, whatever the grid's baud. The
    default cannot follow the grid without moving every record that relied on it, so it stays
    -- and when the grid STATES a symbol rate and the 32 symbols come out at a different one,
    that is said, once, with both rates and the value that would agree."""
    if "n_ui" in p or grid is None or not getattr(grid, "baud", None):
        return
    if p.get("kind") != "nrz" and not re.fullmatch(r"pam\d+", str(p.get("kind"))):
        return
    n = _grid_n(grid, p)
    if not n:
        return
    default = 32
    want = n * grid.baud / grid.fs                      # UI in the record at the grid's baud
    if abs(want - default) <= 1e-9 * max(want, default):
        return
    got_baud = default * grid.fs / n
    whole = abs(want - round(want)) <= 1e-9 * max(want, 1.0)
    fix = (f"n_ui={int(round(want))} matches the grid" if whole and round(want) >= 1 else
           f"the grid's baud puts {want:.6g} UI in this record, not a whole number, so choose "
           f"n_ui and the grid's n or baud together")
    warnings.warn(
        f"carrier({p.get('kind')!r}): n_ui was not stated, so the record is the default "
        f"{default} symbols stretched over its {n} samples -- {got_baud:.6g} Bd, "
        f"{n / default:.6g} samples per UI -- while the grid states baud={grid.baud:.6g} "
        f"({grid.fs / grid.baud:.6g} samples per UI). Every op and measure that reads the "
        f"grid's baud will disagree with the samples. State n_ui: {fix}.",
        RuntimeWarning, stacklevel=2)


# The `symbols` op carries its symbols one of two ways, and the pair IS the reproducibility
# contract (see wfmsynth.patterns): a literal list -- data, replayable with no code at all -- or a
# `pattern` BLOCK naming a registered generator and recording its resolved parameters, which is
# readable and diffable against the document the sequence came from. When both are present the
# literal list is authoritative and the block is provenance, so a recipe can be self-describing AND
# need nothing installed. Order matters here: preferring the block would make an embedded recipe
# fail on the consumer who has no registry entry, which is the whole case embedding exists for.
def _source_symbols(p):
    if p.get("symbols") is not None:
        return np.asarray(p["symbols"], float)
    if p["op"] == "coded":
        # DERIVED, not stored: the coded symbols are a function of the recorded bit source and the
        # recorded code, so the recipe carries the code rather than its 10-bits-per-byte output.
        # (A literal list still wins above -- that is how the lead-in's cyclic extension is handed
        # back through this same door.)
        return _coded_symbols(p)
    block = p.get("pattern")
    if block is None:
        raise ValueError("a 'symbols' op needs either symbols=[...] or a pattern block "
                         "(Signal.pattern(name, length=...))")
    from . import patterns as PAT
    return np.asarray(PAT.replay(block), float)


def _source_n_ui(p):
    """The symbol count of a source op, WITHOUT rendering it -- the lead-in sizer needs the
    record's samples-per-UI before anything is generated. A pattern block always records `length`
    because every registered generator takes it, so the count is readable from the JSON."""
    if p["op"] == "carrier":
        return int(p.get("n_ui", 32))
    if p.get("symbols") is not None:
        return len(p["symbols"])
    if p["op"] == "coded":
        # The only source whose symbol count is NOT readable from the JSON: the code's framing
        # overhead and its truncation to whole blocks decide it (64 payload bits become 66), so the
        # count comes from coding it. Cheap -- bits, not samples -- and exact, which the arithmetic
        # would not be for a payload that is not a whole number of blocks.
        return len(_coded_symbols(p))
    return int((p.get("pattern") or {}).get("params", {})["length"])


# --------------------------------------------------------------- the coded source
# `bits -> [code] -> symbols`, recorded as ONE op. A line code transforms BITS and every other op
# in the chain transforms SAMPLES, so there is no mid-chain stage that could express one; folding
# the code into the source is what puts the scheme, the polynomial and the seed into the recipe,
# and therefore into the content digest, instead of leaving them in the caller's scratch code.
def _coded_bits(p):
    """The PAYLOAD bits, from a literal list or from a PRBS order + length. A literal list is data
    (replayable with nothing installed); `prbs=` is the compact route for the long payloads a
    scrambler is normally measured on, and both are fully recorded."""
    if p.get("bits") is not None:
        return np.asarray(p["bits"]).astype(int)
    if p.get("prbs") is None:
        raise ValueError("a 'coded' op needs the payload bits: bits=[...] or prbs=<order> with "
                         "n_bits=<count>")
    # `prbs_seed` / `prbs_phase`, not `seed` / `phase`: on this op `seed` is the SCRAMBLER's seed,
    # and the two are different knobs with the same word for a name.
    kw = {k[5:]: p[k] for k in ("prbs_seed", "prbs_phase") if k in p}
    return P.prbs(int(p["prbs"]), int(p["n_bits"]), **kw).astype(int)


def _coded_symbols(p):
    from . import coding as CODING
    kw = {k: p[k] for k in ("poly", "seed", "sync", "header", "rd", "lsb_first", "block")
          if k in p}
    if "poly" in kw:
        kw["poly"] = tuple(int(t) for t in kw["poly"])       # JSON round-trips a tuple as a list
    return CODING.coded_symbols(p["scheme"], _coded_bits(p),
                                **({"levels": tuple(p["levels"])} if "levels" in p else {}), **kw)


def _op_coded(x, p, streams, grid, idx):
    j = p.get("jitter")
    jitter = P.Jitter(**j) if j else None
    return P.from_symbols(_source_symbols(p), n=_grid_n(grid, p),
                          tr_frac=p.get("tr_frac", 0.15), causal=p.get("causal", False),
                          jitter=jitter, rng=streams.role(f"jitter/{idx}"))


def _op_symbols(x, p, streams, grid, idx):
    j = p.get("jitter")
    jitter = P.Jitter(**j) if j else None
    return P.from_symbols(_source_symbols(p), n=_grid_n(grid, p),
                          tr_frac=p.get("tr_frac", 0.15), causal=p.get("causal", False),
                          jitter=jitter, rng=streams.role(f"jitter/{idx}"))


def _op_capture(x, p, streams, grid, idx):
    from . import capture as CAP
    dom = DOMAIN.of(grid)
    if p.get("values") is not None:
        y = CAP.decode(p["values"], dom)
    else:
        if p.get("format") is not None:                 # an I/Q file format: wfmsynth/iqfile.py
            from . import iqfile as IQF
            if dom != DOMAIN.IQ:
                raise ValueError(CAP._COMPLEX_MSG.format(what=f"{p['path']!r} holds"))
            y = IQF.read(p["path"], p["format"], dtype=p.get("dtype"),
                         byteorder=p.get("byteorder"), scale=p.get("scale"),
                         columns=p.get("columns"), variable=p.get("variable"),
                         check=p.get("check", True))
        else:
            y = CAP.load_values(p["path"], dom)
        got = CAP.digest(y)
        want = p.get("sha256")
        if want is not None and got != want:
            raise ValueError(
                f"capture: {p['path']!r} does not match the recipe -- recorded sha256 "
                f"{want} over the sample values, file now digests to {got}. The file changed "
                f"since this recipe was made; re-embed it (capture(..., embed=True)) or point "
                f"the recipe at the file that produced it.")
    n_file = len(y)
    fs_hz = p.get("fs_hz")
    grid_fs = getattr(grid, "fs", None) if grid is not None else None
    if fs_hz is not None and grid_fs is None:
        # fs_hz is provenance and what resample=True resamples FROM; with no Grid.fs to
        # reconcile it against, a downstream Hz-denominated knob (lossy(loss_at_ghz=...),
        # probe(bw_hz=...)) has no real rate to mean anything against, silently.
        warnings.warn(
            "capture: fs_hz was given but this chain has no Grid(fs=...), so nothing "
            "downstream has a real sample rate to interpret Hz-denominated knobs against. "
            "Pass grid=Grid(fs=<fs_hz>, n=...) to Signal(...) if this chain uses any.",
            RuntimeWarning, stacklevel=2)
    if fs_hz is not None and grid_fs is not None and float(fs_hz) != float(grid_fs):
        if not p.get("resample"):
            raise ValueError(
                f"capture: the file's fs_hz={float(fs_hz):g} does not match the record's "
                f"fs={float(grid_fs):g}; pass resample=True to resample onto the record's rate")
        target = int(round(len(y) * float(grid_fs) / float(fs_hz)))
        y = _resample_held(y, target, len(y))
    n_target = _grid_n(grid, p)
    if n_target is not None and len(y) != n_target:
        if not p.get("resample"):
            raise ValueError(
                f"capture: {len(y)} samples do not match the record length {n_target} "
                f"(Grid.n or carrier n=); pass resample=True to resample onto it, or match "
                f"the Grid's n to the file's own length")
        y = _resample_held(y, n_target, len(y))
    if p.get("fc_hz") is not None or p.get("annotations"):
        from . import iqfile as IQF
        IQF.check_centre(p.get("fc_hz"), grid)
        # a file's annotations are ground truth it arrived with: they join the event list
        IQF.emit(p.get("annotations") or (), getattr(streams, "sink", None), n_file, len(y), grid)
    return y


# --------------------------------------------------------------- complex baseband (wfmsynth.iq)
def _iq_source(p):
    """Which ONE of symbols= / bits= / prbs= an `iq` op takes its symbols from, refusing a
    second source or a parameter that belongs to another: each would be recorded, change the
    digest, and change nothing."""
    given = [k for k in ("symbols", "bits", "prbs") if p.get(k) is not None]
    if len(given) != 1:
        raise ValueError(
            "an 'iq' op needs its symbols from exactly one source: prbs=<order> (bits from a "
            "PRBS, filling the record), bits=[...], or symbols=[...] (complex, any "
            f"constellation); got {' and '.join(k + '=' for k in given) or 'none of them'}."
            + (" One would win and the other be recorded and ignored." if given else ""))
    src = given[0]
    for k in ("prbs_seed", "prbs_phase", "n_bits"):
        if k in p and src != "prbs":
            does = ("sets how many PRBS bits are drawn" if k == "n_bits"
                    else "sets where the PRBS starts")
            raise ValueError(f"iq: {k}= goes with prbs= (it {does}), and this source is "
                             f"{src}=, which states every "
                             f"{'symbol' if src == 'symbols' else 'bit'} itself. Drop {k}=.")
    if src == "symbols" and p.get("constellation") is not None:
        raise ValueError("iq: pass a constellation (with bits= or prbs=) or symbols=, "
                         "not both -- the symbols would win and the name would be a "
                         "label on something it does not describe")
    return src


def _iq_symbols(p, grid):
    """The complex symbols an `iq` source transmits: a literal list, or bits mapped onto a
    constellation. This is the ground truth `Signal.transmitted()` hands back, resolved by the
    same function that renders, so the two cannot disagree."""
    from . import iq as IQ
    if _iq_source(p) == "symbols":
        return IQ.as_complex(p["symbols"])
    con = p.get("constellation")
    k = IQ.bits_per_symbol(con)
    q = p
    if p.get("bits") is None and "n_bits" not in p:
        # only what the caller passed is recorded; an unstated count is "fill the record"
        q = dict(p, n_bits=k * IQ.symbols_in_record(grid, _grid_n(grid, p)))
    return IQ.map_bits(con, _coded_bits(q))


def _constellations(ops, grid):
    """The named constellations a chain's source transmits on, through a `sequence`."""
    src = ops[0] if ops else {}
    if src.get("op") == "iq":
        return {src["constellation"]} if src.get("constellation") else set()
    if src.get("op") == "sequence":
        return set().union(*(_constellations(SUB.child(seg["chain"], grid).ops, grid)
                             for seg in src["segments"]))
    return set()


def _sent(ops, grid, who):
    """``(symbols, t_s)`` of the chain `ops` on `grid`: what `Signal.transmitted()` returns."""
    from . import iq as IQ
    from . import sequence as SEQ
    src = ops[0] if ops else {"op": None}
    if src["op"] == "iq":
        a = _iq_symbols(src, grid)
        return a, IQ.symbol_times(len(a), grid)
    if src["op"] == "ofdm":                          # a resource grid, a row per OFDM symbol
        rg = OFDM.resource_grid(src, grid, _grid_n(grid, src))
        return rg["grid"], rg["t_s"]
    if src["op"] == "sequence":
        sym, t_s = [], []
        for s, seg in zip(SEQ.layout(src["segments"], grid), src["segments"]):
            sub = SUB.child(seg["chain"], grid)
            a, t = _sent(sub.ops, sub.grid if sub.grid is not None else grid,
                         f"{who}: segment {s['segment']} of the sequence")
            if s["state"] != "continue":             # a restart counts from its own start
                t = t + s["t_start_s"]
            keep = (t >= s["t_start_s"]) & (t < s["t_stop_s"])
            if sub.ops and sub.ops[0]["op"] == "ofdm":
                # an OFDM symbol was sent only if its whole useful part is in the segment
                keep &= t + 1.0 / sub.ops[0]["scs_hz"] <= s["t_stop_s"] + 0.5 / grid.fs
            sym.append(a[keep]), t_s.append(t[keep])
        if len({a.shape[1:] for a in sym}) > 1:
            raise ValueError(f"{who}: the sequence's segments do not send one kind of symbol "
                             f"-- single symbols from `iq`, rows of a resource grid from "
                             f"`ofdm`, or grids of different active subcarriers -- so they "
                             f"are not one array. Ask each segment for its own: "
                             f"sig.subchains()[<namespace>].transmitted().")
        return np.concatenate(sym), np.concatenate(t_s)
    more = {
        "switch": " A `switch` chooses among its inputs sample by sample, so no one symbol "
                  "stream was sent; each input's own is sig.subchains()[<namespace>]"
                  ".transmitted().",
        "use": " Inside a several-channel record, ask the record: "
               "rec.signal(<channel>).transmitted().",
        "carrier": " A carrier's symbols are physics.carrier_symbols(kind, n_ui, seed, pattern).",
    }.get(src["op"], "")
    raise ValueError(f"{who}: the chain starts with `{src['op']}`, and transmitted symbols "
                     f"come from an `iq` or `ofdm` source, or a `sequence` of chains that "
                     f"start with one.{more}")


def _op_iq(x, p, streams, grid, idx):
    from . import iq as IQ
    return IQ.shape(_iq_symbols(p, grid), grid, n=_grid_n(grid, p), pulse=p.get("pulse", "rrc"),
                    beta=p.get("beta", IQ.RRC_BETA), span_ui=p.get("span_ui", IQ.RRC_SPAN_UI),
                    amp=p.get("amp", 1.0))


def _op_ofdm(x, p, streams, grid, idx):
    return OFDM.run({k: p[k] for k in _OFDM_KEYS if k in p}, grid, idx, n=_grid_n(grid, p),
                    sink=getattr(streams, "sink", None))


def _op_upconvert(x, p, streams, grid, idx):
    from . import iq as IQ
    fc = p.get("fc_hz", getattr(grid, "fc_hz", None))
    if fc is None:
        raise ValueError("upconvert needs the carrier: fc_hz=..., or a centre frequency on the "
                         "record (Grid(domain='iq', fc_hz=...))")
    return IQ.upconvert(x, fc, grid.fs, phase_rad=p.get("phase_rad", 0.0),
                        fold_db=p.get("fold_db", IQ.FOLD_DB))


def _op_downconvert(x, p, streams, grid, idx):
    from . import iq as IQ
    if "fc_hz" not in p:
        raise ValueError("downconvert needs fc_hz=, the frequency the I/Q is centred on")
    return IQ.downconvert(x, p["fc_hz"], grid.fs, p.get("lpf"), fs_out_hz=p.get("fs_out_hz"),
                          phase_rad=p.get("phase_rad", 0.0))


def _op_burst(x, p, streams, grid, idx):
    """Burst/idle on any carrier -- see `Signal.burst`. Promotes `impairments.burst_gate`
    (already used for localized-defect gating) to a first-class op so it lands in the recipe
    and can be composed after an ANALOG or a UNIPOLAR carrier just as easily as a digital one:
    the gate reads only the sample array, never the carrier's kind."""
    from . import impairments as IMP
    x = np.asarray(x, float)
    n = len(x)
    fs = grid.fs if grid is not None else p.get("fs")
    if fs is None:
        raise ValueError("burst needs a grid (period/phase are given in seconds) or fs=")
    t_on = float(p["t_on_s"]) * fs
    t_off = float(p["t_off_s"]) * fs
    if t_off <= 0:
        return x                    # no off time at all: nothing to gate, not "gate every UI"
    period = t_on + t_off
    phase = float(p.get("phase_s", 0.0)) * fs - float(p.get("_k0", 0))   # _k0: a lead-in
    intervals = []
    if t_on > 0:
        start = -(phase % period) if period > 0 else -phase
        while start < n:
            s, w = int(round(start)), int(round(t_on))
            if w > 0 and s + w > 0:
                intervals.append((s, w))
            if period <= 0:
                break
            start += period
    mask = (np.ones(n) if not intervals
            else IMP.burst_gate(n, intervals, edge_frac=float(p.get("edge_frac", 0.1))))
    off = p.get("off", "zero")
    if off == "zero":
        return x * mask
    if off == "hold":
        on = mask >= 0.999
        idx_arr = np.arange(n)
        on_idx = np.where(on, idx_arr, -1)
        ffill = np.maximum.accumulate(on_idx)
        ffill[ffill < 0] = 0                        # nothing on yet: hold the first sample
        held = x[ffill]
        return mask * x + (1.0 - mask) * held
    raise ValueError(f"burst: off must be 'zero' or 'hold', got {off!r}")


def _op_pass_fet(x, p, streams, grid, idx):
    """A pass-FET / analog switch -- see `physics.pass_fet`. `gate` is a nested carrier spec
    for the gate DRIVE (the same nested-spec shape `open_drain`'s `second` and `crosstalk`'s
    `aggressor` already use), thresholded at `vth` to decide the boolean `gate_on`."""
    from .physics import pass_fet
    g = SUB.signal(p, "gate", streams, grid, idx, n=len(x), default={}, carrier=lambda s: _carrier(
        {"kind": "square", **s}, streams, grid, f"pass_fet_gate{idx}"))
    gate_on = g > float(p.get("vth", 0.0))
    return pass_fet(x, gate_on, rds_on_ohm=p.get("rds_on_ohm", 5.0),
                    r_load_ohm=p.get("r_load_ohm", 1e6), v_rail_hi=p.get("v_rail_hi"),
                    v_rail_lo=p.get("v_rail_lo"), diode_drop=p.get("diode_drop", 0.6),
                    diode_on_ohm=p.get("diode_on_ohm", 1.0))


def _op_modulate(x, p, streams, grid, idx):
    """AM/ASK/OOK, FM/FSK, PM as one op -- `message` is a sub-chain (see `wfmsynth.subchain`)
    or a bare carrier spec, so a caller reaches every one of these by choosing what the message
    IS, not a new function per modulation.

    AM/ASK/OOK COMBINE with the upstream `x` (the already-rendered RF carrier -- build it with
    `carrier("sine", f_hz=fc, ...)` first). FM/FSK and PM GENERATE their own carrier at
    `fc_hz` and do not read `x`: frequency/phase modulation is not a per-sample transform of an
    already-rendered fixed-frequency carrier the way AM is (see `physics.fm_modulate`)."""
    from . import physics as P_
    kind = p.get("kind", "am")
    if "message" not in p:
        raise ValueError("modulate needs message=<a carrier spec dict>")
    msg = SUB.signal(p, "message", streams, grid, idx,
                     n=len(x) if x is not None else _grid_n(grid, p), carrier=lambda s: _carrier(
                         {"kind": "sine", **s}, streams, grid, f"modulate_msg{idx}"))
    if kind in ("am", "ask", "ook"):
        return P_.am_modulate(x, msg, depth=p.get("depth", 1.0),
                              suppressed=p.get("suppressed", False))
    if "fc_hz" not in p:
        raise ValueError(f"modulate(kind={kind!r}) needs fc_hz=")
    common = dict(n=_grid_n(grid, p), fs=getattr(grid, "fs", None),
                  amp=p.get("amp", 1.0), phase_rad=p.get("phase_rad", 0.0))
    if kind in ("fm", "fsk"):
        if "dev_hz" not in p:
            raise ValueError("modulate(kind='fm'/'fsk') needs dev_hz=")
        return P_.fm_modulate(msg, fc_hz=p["fc_hz"], dev_hz=p["dev_hz"], **common)
    if kind == "pm":
        return P_.pm_modulate(msg, fc_hz=p["fc_hz"], dev_rad=p.get("dev_rad", 1.0), **common)
    raise ValueError(f"modulate: unknown kind {kind!r} (use 'am'/'ask'/'ook'/'fm'/'fsk'/'pm')")


def _op_lossy(x, p, streams, grid, idx):
    # `linear` and `guard` are forwarded too (BACKLOG #53): without them a recipe could
    # not ask for the pinned CIRCULAR convolution, nor state an impulse-response length
    # it already knows, so the two convolution forms could not be compared from a recipe.
    kw = {k: p[k] for k in ("length_in", "tand", "eps_r", "skin_k", "causal",
                            "loss_db", "loss_at_ghz", "trend", "trend_floor_db",
                            "method", "linear", "guard") if k in p}
    if "trend" in kw and kw["trend"] is not None:
        kw["trend"] = tuple(float(t) for t in kw["trend"])   # JSON round-trips it as a list
    if np.iscomplexobj(x):                   # an envelope: the same law, read at fc + f
        return BB.lossy(x, grid.fs, grid.fc_hz, **kw)
    return P.lossy_channel(x, grid=grid, **kw)


def _op_reflect(x, p, streams, grid, idx):
    kw = {k: p[k] for k in ("td_frac", "td_samples", "td_ps", "gamma_s", "gamma_l",
                            "n_bounce", "node") if k in p}
    return P.multi_reflection(x, grid=grid, **kw)


def _op_crosstalk(x, p, streams, grid, idx):
    aggr = SUB.signal(p, "aggressor", streams, grid, idx, n=len(x),
                      default={"n_ui": 32, "seed": 7}, carrier=lambda s: _carrier(
                          {"kind": "nrz", **s}, streams, grid, f"xtalk{idx}"))
    return P.crosstalk(x, aggr, coupling=p.get("coupling", 0.1),
                       kind=p.get("kind", "fext"), td_frac=p.get("td_frac", 0.05))


def _op_ac_couple(x, p, streams, grid, idx):
    kw = {k: p[k] for k in ("fc_frac", "fc_hz") if k in p}
    return P.ac_couple(x, grid=grid, **kw)


def _op_tx_ffe(x, p, streams, grid, idx):
    spb = grid.samples_per_ui if grid is not None else p.get("spb")
    if spb is None:
        raise ValueError("tx_ffe needs a grid (for samples/UI) or an explicit spb=")
    return P.tx_ffe(x, p["taps"], spb, pre=p.get("pre", 1))


def _op_crosstalk_matrix(x, p, streams, grid, idx):
    kw = {k: p[k] for k in ("baud_offsets", "seeds", "kind", "synchronous") if k in p}
    if "aggressors" in p:
        made = sorted(k for k in kw if k != "kind")
        if made:
            raise ValueError(
                f"crosstalk_matrix: `aggressors` gives the aggressor waveforms, and {made} "
                f"describe the ones this op would otherwise MANUFACTURE, so nothing would read "
                f"them. An aggressor's pattern, seed and symbol rate are set on its own "
                f"carrier.")
        kw["aggressors"] = SUB.signals(p, "aggressors", streams, grid, idx, n=len(x))
    return P.crosstalk_matrix(x, grid, p["couplings"], **kw)


_MULTIPAIR_KEYS = ("echo_db", "echo_td_ps", "echo_f_hp_hz", "next_db", "next_td_ps", "fext_db")


def _multipair_lanes(p, grid, n, which, seed, role):
    """The three aggressor lanes (`which`) plus lane 0 of one transmitter, on this grid.

    All four come from the SAME octet stream at the same seed, because on a real four-pair PHY
    they do: the near-end aggressors are the other three coordinates of the victim's own
    transmitter's code word, and the far-end ones are the other three coordinates of the remote
    transmitter's. Generating them as independent random streams would throw away the one
    structural fact a four-pair link has.

    `role` is which END this transmitter is. The two ends of a real link run DIFFERENT scrambler
    polynomials, so master-vs-slave -- not a second seed -- is what makes the far-end lanes
    independent of the near-end ones: seeds of one 33-bit LFSR are PHASES of one sequence, and
    two lanes a few steps apart correlate at 0.58."""
    n_ui = int(p.get("n_ui") or round(n / grid.samples_per_ui))
    pat = p.get("pattern", "8b1q4")
    kw = dict(n=n, tr_frac=p.get("tr_frac", 0.15), causal=True)
    return [P.from_symbols(P.carrier_symbols(f"pam{p.get('levels', 5)}", n_ui, seed=seed,
                                             pattern=pat, pair=k, role=role), **kw)
            for k in which]


def _op_hybrid_echo(x, p, streams, grid, idx):
    """Own transmit leaking into own receive. The `own` spec is a carrier spec, same shape as
    `crosstalk`'s `aggressor`, because the echo's source is a stream the recipe has to name."""
    own = SUB.signal(p, "own", streams, grid, idx, n=len(x), default={"n_ui": 32, "seed": 7},
                     carrier=lambda s: _carrier({"kind": "nrz", **s}, streams, grid, f"echo{idx}"))
    kw = {k: p[k] for k in ("isolation_db", "td_ps", "td_samples", "f_hp_hz", "f_hp_frac")
          if k in p}
    return P.hybrid_echo(x, own, grid=grid, **kw)


def _op_multipair(x, p, streams, grid, idx):
    """The single-channel observation of a four-pair link: the chain so far is the WANTED signal
    (the far-end transmitter of this pair through the channel) and this op sums in the other seven
    streams a probe on that pair also sees."""
    if grid is None or grid.baud is None:
        raise ValueError("multipair needs grid=Grid(fs, baud, ...) -- the aggressor lanes are "
                         "generated at the link's own symbol rate, not at a fraction of the record")
    n = len(x)
    other = (1, 2, 3)
    local = _multipair_lanes(p, grid, n, (0,) + other, p.get("local_seed", 1), "master")
    remote = _multipair_lanes(p, grid, n, other, p.get("remote_seed", 1), "slave")
    kw = {k: p[k] for k in _MULTIPAIR_KEYS if k in p}
    return P.single_pair_observation(x, local[0], local[1:], remote, grid=grid, **kw)


def _op_nonlinearity(x, p, streams, grid, idx):
    kw = {k: p[k] for k in ("compression", "level_noise", "rise_fall_ratio", "a_base") if k in p}
    return P.nominal_nonlinearity(x, rng=streams.role(f"nl_noise/{idx}"), **kw)


def _op_resonant_reflect(x, p, streams, grid, idx):
    kw = {k: p[k] for k in ("td_ps", "td_frac", "f0_ghz", "f0_frac", "q", "gamma0",
                            "method", "linear", "guard") if k in p}
    return P.resonant_reflection(x, grid=grid, **kw)


def _op_supply_coupling(x, p, streams, grid, idx):
    kw = {k: p[k] for k in ("f_ripple_hz", "am_depth", "psij_ps", "supply") if k in p}
    return P.supply_coupling(x, grid, k0=p.get("_k0", 0), **kw)


def _op_open_drain(x, p, streams, grid, idx, win=None):
    """Re-derive the line voltage of an open-drain bus from a two-level carrier.

    The incoming carrier says WHEN a device is sinking; this says what the line then does. Low means
    sinking, so the carrier is thresholded at the midpoint of its own excursion rather than at zero,
    which keeps it correct for a carrier that has already been offset or scaled upstream.

    **This op changes the level domain, deliberately.** An open-drain bus is single-ended between
    ground and its supply, so the output is absolute volts in [V_OL, v_dd] -- unipolar, with a
    settled low that is a resistive DIVIDER above ground, not zero. A centred +/-1 carrier is the
    wrong shape for this bus and a model trained on one learns a driver that does not exist. Pass
    ``center=True`` to re-centre and rescale to the incoming excursion where a downstream stage
    genuinely needs that (it discards V_OL, which is the measurement that reveals a pull-up too
    strong for the sink)."""
    from .physics import open_drain_line
    xa = np.asarray(x, float)
    # the threshold, and `center`'s rescale below, are statistics of the DELIVERED window, not of
    # a lead-in's guard (the window-ranged ops, like `digitize`)
    ref = xa if win is None else xa[win]
    mid = 0.5 * (np.percentile(ref, 1) + np.percentile(ref, 99))
    sink = xa < mid
    v_dd = float(p.get("v_dd", 3.3))
    sink_b = None
    if p.get("second") is not None:
        # a SECOND driver on the same net, a sub-chain like `crosstalk`'s `aggressor` -- a
        # wired-AND second sink is just another composition of an existing mechanism, not a
        # new one.
        xb = SUB.signal(p, "second", streams, grid, idx, n=len(xa), carrier=lambda s: _carrier(
            {"kind": "nrz", **s}, streams, grid, f"open_drain_second{idx}"))
        mid_b = 0.5 * (np.percentile(xb, 1) + np.percentile(xb, 99))
        sink_b = xb < mid_b
    _check_open_drain_others(p)
    extra = []
    for j, e in enumerate(p.get("others") or ()):
        # each extra sink is rendered like `second`: a carrier spec, or a sub-chain under
        # `open_drain/<idx>/others/<j>/source`
        xo = SUB.render(e["source"], streams, grid, f"open_drain/{idx}/others/{j}/source",
                        len(xa), f"open_drain: `others[{j}].source`",
                        carrier=lambda s, j=j: _carrier(
                            {"kind": "nrz", **s}, streams, grid, f"open_drain_other{idx}_{j}"))
        if np.shape(xo) != np.shape(xa):
            raise ValueError(
                f"open_drain: others[{j}].source rendered {len(xo)} samples and the record has "
                f"{len(xa)}. Every sink's source must be on the record's grid: render it on the "
                f"same grid (the same n), and leave `n=` off a carrier spec or state "
                f"n={len(xa)}.")
        extra.append((xo < 0.5 * (np.percentile(xo, 1) + np.percentile(xo, 99)),
                      float(e.get("r_sink_ohm", p.get("r_sink_ohm", 20.0)))))
    if not sink.any() and (sink_b is None or not sink_b.any()) and not any(
            m.any() for m, _r in extra):
        # the sink decision thresholds the incoming carrier at the MIDPOINT of its OWN
        # excursion, so a carrier that never varies (a `dc` level, any sign) straddles
        # nothing and never sinks -- the line then does exactly nothing for the whole
        # record, which is the same silent-impairment failure mode
        # docs/ARCHITECTURE.md's "impairments can raise" rule exists to catch.
        warnings.warn(
            "open_drain: the incoming carrier(s) never sink (thresholded at their own "
            "midpoint) -- the line reads as released (v_dd) for the whole record. A "
            "constant carrier can never sink; use one that actually toggles.",
            RuntimeWarning, stacklevel=2)
    if extra:
        rs_a = float(p.get("r_sink_ohm", 20.0))
        sinks = [(sink, rs_a)]
        if sink_b is not None:
            sinks.append((sink_b, float(p["r_sink_b_ohm"]) if "r_sink_b_ohm" in p else rs_a))
        y = open_drain_line(None, grid.fs, r_pullup_ohm=float(p["r_pullup_ohm"]),
                            c_bus_f=float(p["c_bus_f"]), v_dd=v_dd, v0=p.get("v0"),
                            sinks=sinks + extra)
    else:
        y = open_drain_line(sink, grid.fs,
                            r_pullup_ohm=float(p["r_pullup_ohm"]), c_bus_f=float(p["c_bus_f"]),
                            v_dd=v_dd, r_sink_ohm=float(p.get("r_sink_ohm", 20.0)),
                            v0=p.get("v0"), sink_b_on=sink_b,
                            r_sink_b_ohm=(float(p["r_sink_b_ohm"]) if "r_sink_b_ohm" in p
                                          else None))
    if p.get("center"):
        yr = y if win is None else y[win]
        lo, hi = float(np.percentile(yr, 1)), float(np.percentile(yr, 99))
        span = max(hi - lo, 1e-30)
        keep = max(float(np.percentile(ref, 99)) - float(np.percentile(ref, 1)), 1e-30)
        y = (y - 0.5 * (lo + hi)) * (keep / span)
    return y


def _check_open_drain_others(p):
    """`open_drain(others=[dict(source=..., r_sink_ohm=...), ...])`: refuse what nothing would
    read, by name, where it is written (the builder) and where it is run (a hand-written recipe)."""
    others = p.get("others")
    if others is None:
        return
    entry_keys = ("source", "r_sink_ohm")
    if isinstance(others, (str, bytes, dict)) or not isinstance(others, (list, tuple)) \
            or not others:
        raise ValueError(f"open_drain: others is a non-empty list of dict(source=<a carrier "
                         f"spec or sub-chain>, r_sink_ohm=<its on-resistance>), one per extra "
                         f"sink; got {others!r}. A single second sink is `second=`.")
    for j, e in enumerate(others):
        if not isinstance(e, dict):
            raise ValueError(f"open_drain: others[{j}] is {type(e).__name__}; each entry is "
                             f"dict(source=..., r_sink_ohm=...).")
        for k in e:
            if k not in entry_keys:
                near = difflib.get_close_matches(k, entry_keys, n=1, cutoff=0.5)
                raise ValueError(f"open_drain: others[{j}] has {k!r}, which nothing reads"
                                 + (f" -- did you mean {near[0]!r}?" if near else
                                    f"; an entry takes {' and '.join(entry_keys)}."))
        if e.get("source") is None:
            raise ValueError(f"open_drain: others[{j}] needs source=<a carrier spec or "
                             f"sub-chain>: when that device pulls the line low.")
        r = e.get("r_sink_ohm", p.get("r_sink_ohm", 20.0))
        if isinstance(r, bool) or not isinstance(r, (int, float)) or not r > 0:
            raise ValueError(f"open_drain: others[{j}] r_sink_ohm must be a positive number of "
                             f"ohms, got {r!r}.")


def _op_intra_pair_skew(x, p, streams, grid, idx):
    # the differential-mode signal a receiver sees after intra-pair skew / gain imbalance
    _p, _n = P.differential_pair(x, grid=grid, skew_ps=p.get("skew_ps", 0.0),
                                 gain_imbalance=p.get("gain_imbalance", 0.0))
    return P.differential_mode(_p, _n)


def _op_ssc(x, p, streams, grid, idx):
    from . import cdr as CDR
    return CDR.apply_ssc(x, grid.fs, f_ssc=p.get("f_ssc", 32e3),
                         spread=p.get("spread", 0.005), profile=p.get("profile", "down"),
                         k0=p.get("_k0", 0))


def _op_drift(x, p, streams, grid, idx):
    from . import impairments as IMP
    kw = {k: p[k] for k in ("kind", "amount", "shape") if k in p}
    return IMP.drift(x, grid=grid, **kw)


def _op_timing(x, p, streams, grid, idx):
    from . import cdr as CDR
    kw = {k: p[k] for k in ("ssc", "pj", "wander", "rj_ps", "phase_noise") if k in p}
    ph = CDR.timing_source(len(x), grid, rng=streams.role(f"timing/{idx}"), k0=p.get("_k0", 0),
                           **kw)
    return CDR.apply_phase(x, ph)


def _op_optical(x, p, streams, grid, idx):
    from . import optical as OPT
    y = OPT.to_optical(x, er_db=p.get("er_db", 10.0), p_avg=p.get("p_avg", 1.0))
    if "rin_db_per_hz" in p:
        y = OPT.rin_noise(y, p["rin_db_per_hz"], p.get("bw_hz", 1e10), rng=streams.role(f"rin/{idx}"))
    if p.get("shot"):
        y = OPT.shot_noise(y, p.get("photons_per_unit", 1e4), rng=streams.role(f"shot/{idx}"))
    return y


def _op_dispersion(x, p, streams, grid, idx):
    from . import optical as OPT
    return OPT.chromatic_dispersion(x, strength=p.get("strength", 20.0))


def _op_eo(x, p, streams, grid, idx):                        # E->O: electrical drive -> complex field
    from . import optical as OPT
    return OPT.modulate_field(x, kind=p.get("kind", "mzm"), vpi=p.get("vpi", 1.0),
                              bias=p.get("bias", 0.5), er_db=p.get("er_db"), p_avg=p.get("p_avg", 1.0),
                              alpha=p.get("alpha", 0.0), adiabatic=p.get("adiabatic", 0.0),
                              linewidth_hz=p.get("linewidth_hz", 0.0), grid=grid,
                              rng=streams.role(f"linewidth/{idx}"))


def _op_laser(x, p, streams, grid, idx):
    """A swept laser: a field in the frame of its own carrier (`wfmsynth/swept.py`)."""
    if x is not None:
        raise ValueError("laser is a source and starts a chain; a waveform has already "
                         "arrived here.")
    return SW.laser({k: p[k] for k in _LASER_KEYS if k in p}, grid, idx,
                    sink=getattr(streams, "sink", None))


def _op_resonator(x, p, streams, grid, idx, carrier=None):
    """A resonator solved in the laser's frame; `by` moves its resonance in nm."""
    by = 0.0 if p.get("by") is None else _by(p, streams, grid, idx, len(_joined(x, p)))
    return SW.resonator(_joined(x, p), grid.fs, carrier,
                        {k: p[k] for k in _RESONATOR_KEYS if k in p}, shift_nm=by)


def _op_fiber(x, p, streams, grid, idx):                     # fibre CD (physical β2·L) + attenuation
    from . import optical as OPT
    return OPT.fiber(x, length_km=p.get("length_km", 1.0), D_ps_nm_km=p.get("D_ps_nm_km", 17.0),
                     wavelength_nm=p.get("wavelength_nm", 1550.0), atten_db_km=p.get("atten_db_km", 0.2),
                     gamma_per_w_km=p.get("gamma_per_w_km", 0.0), grid=grid)


def _op_optical_mpi(x, p, streams, grid, idx):               # coherent multipath on the optical field
    from . import optical as OPT
    return OPT.field_mpi(x, delay_samples=p["delay_samples"], reflectivity=p.get("reflectivity", 0.01))


def _op_edfa(x, p, streams, grid, idx):                      # optical amplifier + ASE
    from . import optical as OPT
    return OPT.edfa(x, gain_db=p.get("gain_db", 15.0), nf_db=p.get("nf_db", 5.0),
                    p_ase_scale=p.get("p_ase_scale", 1e-3), rng=streams.role(f"ase/{idx}"))


def _op_photodetect(x, p, streams, grid, idx):               # O->E: square-law detection (closes loop)
    from . import optical as OPT
    return OPT.photodetect(x, responsivity=p.get("responsivity", 1.0), shot=p.get("shot", True),
                           photons_per_unit=p.get("photons_per_unit", 1e4), rng=streams.role(f"shot/{idx}"))


def _op_tia(x, p, streams, grid, idx):                       # optical RX front end
    from . import optical as OPT
    return OPT.tia(x, gain=p.get("gain", 1.0), bw_hz=p.get("bw_hz"), thermal_rms=p.get("thermal_rms", 0.0),
                   grid=grid, rng=streams.role(f"tia/{idx}"))


def _op_de_emphasis(x, p, streams, grid, idx):
    spb = grid.samples_per_ui if grid is not None else p["spb"]
    return P.tx_ffe(x, P.de_emphasis_taps(p["db"]), spb, pre=0)


def _op_scope(x, p, streams, grid, idx):
    # `causal` is forwarded, and it has to be: it is the opt-out for the pre-fix zero-phase
    # front end, and an opt-out a recipe cannot carry is not an opt-out. It was omitted from
    # this dict when the flag was added, and the symptom was that `scope(causal=False)`
    # rendered the causal path and hashed identically to the default.
    kw = {k: p[k] for k in ("kind", "order", "causal") if k in p}
    return INST.scope_bandwidth(x, grid, p["bw_hz"], **kw)


def _op_probe(x, p, streams, grid, idx):
    return INST.probe(x, grid, c_load_f=p.get("c_load_f", 0.5e-12),
                      r_source=p.get("r_source", 50.0), bw_hz=p.get("bw_hz"),
                      kind=p.get("kind", "bessel"), order=p.get("order", 4),
                      noise_rms=p.get("noise_rms", 0.0), atten=p.get("atten", 1.0),
                      causal=p.get("causal"), rng=streams.role(f"probe/{idx}"),
                      r_term_ohm=p.get("r_term_ohm"), compensate=p.get("compensate", 1.0),
                      l_gnd_h=p.get("l_gnd_h", 0.0), coupling=p.get("coupling", "dc"),
                      ac_fc_hz=p.get("ac_fc_hz"), overload_range=p.get("overload_range"),
                      overload_tau_s=p.get("overload_tau_s", 1e-6))


def _op_store(x, p, streams, grid, idx, win=None):
    # `win`: range the EXPORT to the delivered window of a lead-in render, not to the guard.
    # `instrument.store_record(full_scale=None)` uses `headroom * max|x|`; this restates that
    # one expression on the window and passes it explicitly. win=None is bit-identical.
    full_scale = p.get("full_scale")
    if full_scale is None and win is not None:
        peak = float(np.max(np.abs(x[win])))
        if peak > 0.0:
            full_scale = float(p.get("headroom", 1.05)) * peak
    return INST.store_record(x, bits=p.get("bits", 11), full_scale=full_scale,
                             headroom=p.get("headroom", 1.05), clip=p.get("clip", True),
                             dither_lsb=p.get("dither_lsb", 0.0), rng=streams.role(f"store/{idx}"))


def _op_timebase(x, p, streams, grid, idx):
    return INST.timebase_jitter(x, grid, rms_ps=p.get("rms_ps", 0.5), rng=streams.role(f"timebase/{idx}"))


def _op_acquire(x, p, streams, grid, idx, t0_samples=0, win=None):
    from . import acquire as ACQ
    prof = ACQ.AcquisitionProfile(**p["profile"])
    taps = ACQ.acquire_record(x, grid, prof, rng=streams.role(f"acquire/{idx}"),
                              t0_samples=t0_samples)
    tap = p.get("tap", "stored")
    if win is not None and tap in ("simulated", "conditioned"):
        return taps[tap][win].copy()           # a synthesis-rate tap: the window of it
    return taps[tap]


def _events_on_window(x, p, streams, grid, idx, win, sink):
    """`events` inside a lead-in render: placed and applied on the DELIVERED WINDOW, so an anchor,
    a count, a density or a drawn position means what it means without a lead-in, and written back
    into the extended record ahead of the stages that follow. Realized events go to `sink` in the
    extended record's coordinates, which `_run` maps back onto the window at the end."""
    import dataclasses
    wgrid = None if grid is None else dataclasses.replace(grid, n=win.stop - win.start)
    placed = [] if sink is not None else None
    yw = (_op_events(x[win], p, streams, wgrid, idx, sink=placed) if placed is not None
          else _EXEC["events"](x[win], p, streams, wgrid, idx))
    y = np.array(x, copy=True)
    y[win] = yw
    if placed:
        for e in placed:
            e.sample += win.start
            if e.t_s is not None:
                e.t_s += win.start / float(grid.fs)
        sink.extend(placed)
    return y


def _op_trigger(x, p, streams, grid, idx, sink=None):
    """Cut the triggered window(s) out of the long render. `grid` is the grid the record is on
    NOW (after an `acquire`, the acquisition's)."""
    kw = {k: p[k] for k in ("pre_s", "post_s", "condition", "level", "slope", "hysteresis",
                            "width_s", "runt_level", "holdoff_s", "jitter_s", "n_segments",
                            "average") if k in p}
    # the condition is looked for on `on` when it is given -- the scope's trigger input is
    # another channel -- and the window is cut out of `x` either way
    on = SUB.signal(p, "on", streams, grid, idx, n=len(x)) if p.get("on") is not None else None
    return TRIG.apply(x, grid.fs, on=on, rng=streams.role(f"trigger/{idx}"), events=sink,
                      placement=f"trigger/{idx}", **kw)


_EVENT_SKIP = {"op"}


def _op_events(x, p, streams, grid, idx, sink=None):
    """Place + apply a localized mechanism. Optional ``sink`` collects realized events
    for ``Signal.realize()`` without changing the waveform path."""
    from .events import apply_events, place_events
    kw = {k: v for k, v in p.items() if k not in _EVENT_SKIP}
    if kw.get("on") == "aggressor" and isinstance(kw.get("aggressor"), dict):
        kw = dict(kw)
        kw["aggressor"] = SUB.signal(p, "aggressor", streams, grid, idx, n=len(x),
                                     carrier=lambda s: _carrier({"kind": "nrz", **s}, streams,
                                                                grid, f"events_aggr{idx}"))
    ev = place_events(len(x), grid=grid, rng=streams.role(f"events/{idx}"), x=x, **kw)
    y, _mask, ev = apply_events(x, ev, grid=grid)
    if sink is not None:
        sink.extend(ev.events)
    return y


def _op_ctle(x, p, streams, grid, idx):
    from . import rx as RX
    return RX.ctle(x, grid, p["fz_ghz"], p["fp1_ghz"], p["fp2_ghz"], dc_gain=p.get("dc_gain", 1.0))


def _op_rx_ffe(x, p, streams, grid, idx):
    from . import rx as RX
    spb = grid.samples_per_ui if grid is not None else p.get("spb")
    spacing = p.get("tap_spacing") or max(1, int(round(spb * p.get("spacing_ui", 0.5))))
    return RX.ffe(x, p["taps"], spacing, pre=p.get("pre", 0))


# A DFE's decision clock, as a fraction of the symbol rate. See `dfe_instants`.
DFE_LOOP_BW_UI = 1e-3


def dfe_instants(x, p, grid):
    """Where the DFE's decisions are taken, as fractional sample indices — the one thing that
    decides whether a decision-feedback equaliser works or diverges, exposed so it can be read
    and checked rather than inferred from the waveform that comes out.

    **A recovered clock is the DEFAULT**, because a receiver has no other kind. Clock recovery
    and equalisation are one loop in real hardware, and a decision-feedback equaliser is the
    op that cannot survive their being separated: it subtracts its OWN decision's echo from
    the next symbol, so a decision instant that has walked off the symbol centre feeds that
    error forward through the tap history and the equaliser diverges rather than degrading.

    Pass ``cdr={...}`` to set the loop's parameters, or ``cdr=False`` for the historical fixed
    stride — ``int(round(samples_per_ui))`` samples apart, phase chosen once for the whole
    record. That stride is only right while samples-per-UI is a whole number AND constant, so
    it is an opt-out for reproducing an old result, not a modelling choice.

    Measured on one chain, symbols known by construction, everything else held:

    ====================  ==============  ================
    condition             fixed stride    recovered clock
    ====================  ==============  ================
    unmodulated rate      0.0009          0.0018
    rate modulated 0.5%   **0.4279**      0.0017
    ====================  ==============  ================

    So the loop costs about 0.001 of symbol-error rate where there is nothing to track, and
    saves 0.43 where there is. A modulated symbol rate is the common case in serial links.

    ``DFE_LOOP_BW_UI`` is the default loop bandwidth as a fraction of the symbol rate — one
    thousandth, mid-range for serial-link clock recovery. Symbol-error rate is flat within
    0.001 from 3e-4 to 2e-3 and degrades above that, so the value is not delicate.
    """
    levels = np.asarray(p.get("levels", [-1.0, -1 / 3, 1 / 3, 1.0]), float)
    if p.get("cdr", True) is not False:
        from . import cdr as CDR
        c = dict(p["cdr"]) if isinstance(p.get("cdr"), dict) else {}
        if "loop_bw_hz" not in c and "loop_bw_ui" not in c:
            c["loop_bw_ui"] = DFE_LOOP_BW_UI
        spb_f = float(grid.samples_per_ui) if grid is not None else float(p["spb"])
        return CDR.recover_symbol_instants(x, grid=grid, spb=c.pop("spb", spb_f), **c)
    spb = int(round(grid.samples_per_ui)) if grid is not None else int(p["spb"])
    if "phase" in p:
        phase = int(p["phase"])
    else:                                                      # find the eye centre (clearest levels)
        phase, best = spb // 2, 1e9
        for off in range(spb):
            s = x[off::spb]; s = s / (np.percentile(np.abs(s), 99) + 1e-9)
            sep = float(np.mean(np.min(np.abs(s[:, None] - levels[None, :] / np.abs(levels).max()), axis=1)))
            if sep < best:
                best, phase = sep, off
    return np.arange(phase, len(x), spb, dtype=float)


def _dfe_core(x, p, grid):
    """``(instants, samples, scale, equalized, decisions)`` — everything the slicer saw."""
    from . import rx as RX
    levels = np.asarray(p.get("levels", [-1.0, -1 / 3, 1 / 3, 1.0]), float)
    inst = dfe_instants(x, p, grid)
    samples = (x[inst.astype(int)] if p.get("cdr", True) is False
               else np.interp(inst, np.arange(len(x), dtype=float), np.asarray(x, float)))
    if "scale" in p:                                           # a known full scale, e.g. an AGC's
        scale = float(p["scale"])
    else:                                                      # DFE taps/levels are in normalized units
        scale = np.percentile(np.abs(samples), 99) + 1e-9
    eq, dec = RX.dfe(samples / scale, np.asarray(p["taps"], float), levels)
    return inst, samples, scale, eq, dec


def dfe_decisions(x, p, grid):
    """``(instants, equalized, decisions)`` for a ``dfe`` op's parameters — the DFE's per-symbol
    decision path, which is what a symbol-error rate has to be computed from."""
    inst, _samples, _scale, eq, dec = _dfe_core(x, p, grid)
    return inst, eq, dec


def _op_dfe(x, p, streams, grid, idx):
    """The DFE's SUMMING NODE as a waveform — the node a real receiver's slicer looks at.

    A decision-feedback equaliser subtracts a few weighted past decisions from the incoming
    signal. In silicon that subtraction happens at an analog node, continuously, so the node
    carries the FULL bandwidth and the FULL noise of what arrived; what the feedback changes is
    the value AT the sampling instants, which is where the inter-symbol interference is
    cancelled. So this op returns ``x - feedback``, with the feedback held between decisions
    the way a feedback DAC holds it.

    THIS REPLACES A RE-RENDER, and the difference is not cosmetic. The op used to evaluate the
    equalised value once per symbol and rebuild a waveform from those values alone. Measured on
    one chain: the input's 100-120 GHz stop band sits at 23.3 dB, the summing node keeps it at
    23.3 dB, and the re-render dropped it to -7.5 dB. The old output DELETED 30.8 dB OF NOISE
    and every trace of the 15 samples in 16 that fall between decision instants, so a reader
    measuring noise, jitter or edge rate after a DFE was reading the model's pulse shaper
    rather than the signal. A DFE does not clean a waveform up: it cancels ISI and ENHANCES
    random noise through its own tap feedback — measured on the same chain, ISI spread
    0.6214 -> 0.5209 while random-noise spread went 0.0576 -> 0.2198.

    ``output="symbols"`` restores the old re-render for reproducing an earlier result.

    The feedback is carried between decisions as a first-order hold rather than an ideal step.
    An ideal step is not more faithful: a real feedback DAC is band-limited, and an infinitely
    fast step ADDS high-frequency energy the node does not have — measured, it lifted the
    100-120 GHz stop band 1.9 dB above the input's. The DAC's actual shaping is not modelled.
    """
    from . import physics as P
    inst, samples, scale, eq, _dec = _dfe_core(x, p, grid)
    if p.get("output", "node") == "symbols":
        return P.from_symbols(eq, n=len(x), causal=p.get("causal", False))
    x = np.asarray(x, float)
    fb_sym = samples / scale - np.asarray(eq, float)     # exactly what the slicer subtracted
    xi = np.arange(len(x), dtype=float)
    fb = np.interp(xi, inst, fb_sym, left=fb_sym[0], right=fb_sym[-1])
    return x / scale - fb


# ------------------------------------------------------------ DUTY-CYCLE DISTORTION (U-13)
# DCD IS A FIRST-CLASS TRANSMITTER IMPAIRMENT AND HAD NO DIRECT KNOB.
#
# The only way to reach it was `carrier(..., jitter=dict(dcd=<samples>))`, which routes through
# `physics._edge_disp`'s `(dcd/2)*sign(diff(levels))` and then through `_place_symbols`'s
# `searchsorted` on the INTEGER sample grid (until 0.48.0, which places edges at their own times;
# the sign and scale fault below remains). MEASURED on a 1024 UI clock pattern at
# fs=256e9/baud=16e9 (mean high pulse width minus mean low pulse width, which is the definition
# of DCD):
#
#     dcd= (samples)   stated      realised mean(high)-mean(low)   ratio to stated
#     0.256            1.000 ps    -7.672703 ps                    -7.67
#     1.024            4.000 ps    -7.672703 ps                    -1.92
#     2.000            7.813 ps   -15.338243 ps                    -1.96
#     4.000           15.625 ps   -30.656340 ps                    -1.96
#
# Two separate faults. The SIGN and SCALE are wrong -- displacing rising edges by +d/2 and
# falling by -d/2 makes the high pulse SHORTER by 2*d, so the realised DCD is -2x the number
# asked for. And the request WAS QUANTISED to whole samples (fixed in 0.48.0, #98; the table is
# what 0.47.0 measured): 0.256 and 1.024 samples produced the BIT-IDENTICAL record above, so
# any sub-sample DCD -- which is all of them, 1 ps is 0.256 samples here -- was
# unreachable. That defect lives in `physics.py`, which this unit does
# not own; it is logged in BACKLOG.md with these numbers.
#
# `_op_dcd` is the direct knob, in ps, on the waveform, with the standard definition:
#
#     dcd_ps == mean(high pulse width) - mean(low pulse width)
#
# and it is realised by displacing each threshold crossing: rising EARLIER by dcd/4, falling
# LATER by dcd/4, which makes each high pulse dcd/2 longer and each low pulse dcd/2 shorter.
# The displacement is applied as a time warp through `instrument.resample_at`, so it is
# sub-sample exact instead of quantised.
#
# THE ONE SUBTLETY, because getting it wrong costs 3 %: the displacement field cannot simply be
# interpolated between crossings. A field ramping from +d at a rising crossing to -d at the next
# falling one has slope s = 2d/T_ui THROUGH the crossing, and warping by a field with slope s
# moves the crossing by d/(1+s), not d -- 3.2 % short at 1 ps DCD on a 62.5 ps UI. So the field
# is held FLAT (a plateau) across each crossing and does its ramping in the middle of the bit,
# where the waveform is settled and warping it does nothing.


def _dcd_displacement(x, spb, dcd_samples, threshold=None, plateau_ui=0.25):
    """The time-warp displacement field for a stated DCD, in samples, one value per sample.
    Positive at rising crossings (which pulls them earlier) and negative at falling ones."""
    x = np.asarray(x, float)
    n = len(x)
    d = float(dcd_samples) / 4.0
    thr = 0.5 * (float(np.percentile(x, 1)) + float(np.percentile(x, 99))) \
        if threshold is None else float(threshold)
    s = x - thr
    up = (s[:-1] <= 0) & (s[1:] > 0)
    dn = (s[:-1] >= 0) & (s[1:] < 0)
    k = np.nonzero(up | dn)[0]
    k = k[(k >= 2) & (k < n - 2)]
    if len(k) == 0:
        return np.zeros(n)
    sign = np.where(up[k], 1.0, -1.0)
    # the crossing position, from a local CUBIC through four samples (t as a cubic in level).
    # A straight-line read is 12x worse HERE, not just in the measurement: it mis-centres the
    # plateau, so the displacement seen at the true crossing is no longer exactly the plateau's.
    c = k + _cubic_root_offset(s[k[:, None] + np.arange(-1, 3)])
    gap = np.diff(c, prepend=c[0] - spb, append=c[-1] + spb)
    w = np.minimum(float(plateau_ui) * spb, 0.4 * np.minimum(gap[:-1], gap[1:]))
    knots = np.empty(2 * len(c)); vals = np.empty(2 * len(c))
    knots[0::2] = c - w; knots[1::2] = c + w              # a FLAT plateau across each crossing,
    vals[0::2] = sign * d; vals[1::2] = sign * d          # ramping only where the signal is flat
    return np.interp(np.arange(n, dtype=float), knots, vals, left=vals[0], right=vals[-1])


def _cubic_root_offset(v):
    """Where a cubic through four samples crosses zero, for many crossings at once: row `r` of
    `v` is the level at offsets -1, 0, 1, 2, and the result is the offset at which `t` -- as
    a cubic in level through those four points -- reaches level 0.

    Four points and a cubic is exact interpolation, so this is Lagrange's form evaluated at 0,
    vectorised. It replaced one `np.polyfit` per crossing (#68): ~1e5 calls on a long record,
    seconds of it, for the same cubic -- agreeing to 4e-14 of a sample (tests/test_hot_paths.py)."""
    v = np.asarray(v, float)
    t = np.arange(-1.0, 3.0)
    out = np.zeros(len(v))
    with np.errstate(divide="ignore", invalid="ignore"):
        for j in range(4):
            w = np.ones(len(v))
            for m in range(4):
                if m != j:
                    w *= -v[:, m] / (v[:, j] - v[:, m])
            out += t[j] * w
    # two samples at the SAME level (a flat top that touches the threshold) make the cubic in
    # level undefined, and Lagrange divides by zero; the least-squares fit the loop used still
    # answers, so those few rows keep it
    bad = np.flatnonzero(~np.isfinite(out))
    for r in bad:
        out[r] = np.polyval(np.polyfit(v[r], t, 3), 0.0)
    return out


def _op_dcd(x, p, streams, grid, idx):
    """Duty-cycle distortion as a direct knob. ``ps`` (or ``frac_ui``) is the DCD by its
    standard definition: mean high pulse width minus mean low pulse width. Positive = high
    pulses longer. See the block comment above for the construction and for what the old
    indirect route realised instead.

    MEASURED, 1024 UI clock pattern, tr_frac=0.35, fs=256e9, baud=16e9:

        asked      realised mean(high)-mean(low)     error
        +0.125 ps  +0.12506918 ps                    +0.055 %
        +1.000 ps  +1.00048322 ps                    +0.048 %
        +4.000 ps  +4.00121205 ps                    +0.030 %
        -2.500 ps  -2.50102544 ps                    +0.041 %

    ``threshold`` defaults to the midpoint of the record's 1st and 99th percentile. On a record
    with heavy ISI the crossings are no longer one-per-edge at a fixed level and the realised
    DCD moves off the request; DCD is a TRANSMITTER impairment, so place it on the source."""
    from . import instrument as INST
    spb = grid.samples_per_ui
    if spb is None:
        raise ValueError("dcd needs baud set on the Grid (it is defined per unit interval)")
    if ("ps" in p) == ("frac_ui" in p):
        raise ValueError("dcd takes exactly one of ps= or frac_ui=")
    dcd_s = p["ps"] * 1e-12 if "ps" in p else float(p["frac_ui"]) / grid.baud
    if dcd_s == 0.0:
        return np.asarray(x, float)          # no impairment asked for == no resampling done
    disp = _dcd_displacement(x, spb, dcd_s * grid.fs, threshold=p.get("threshold"),
                             plateau_ui=p.get("plateau_ui", 0.25))
    n = len(np.asarray(x, float))
    return INST.resample_at(x, np.arange(n, dtype=float) + disp,
                            half_width=p.get("half_width", INST.RESAMPLE_HALF_WIDTH))


# ------------------------------------------------------------ receiver front end (U-12), clock (U-09)
def _op_agc(x, p, streams, grid, idx, win=None):
    """Receiver AGC: normalise to a stated level so everything downstream has a known full
    scale. Pair it with ``dfe(scale=<the same target>)``. See `rx.agc_gain`.

    ``win`` is the delivered window of a lead-in render: a BLOCK AGC's gain is measured on the
    samples the caller receives, not on the guard, because the guard is where the turn-on
    ringing lives and a gain set from it scales the whole record wrong. A TRACKING AGC
    (``tau_s=``) already produces a per-sample causal gain, which the window slices correctly
    on its own, so the window does not enter."""
    from . import rx as RX
    kw = dict(target=p.get("target", 1.0), metric=p.get("metric", "rms"), q=p.get("q", 99.0),
              tau_s=p.get("tau_s"), grid=grid, gain_limits=p.get("gain_limits"),
              on_limit=p.get("on_limit", "raise"))
    x = np.asarray(x, float)
    if win is not None and kw["tau_s"] is None:
        return x * RX.agc_gain(x[win], **kw)
    return RX.agc(x, **kw)


def _op_rx_noise(x, p, streams, grid, idx):
    """The RECEIVER's own input-referred noise, at the receiver input -- not the instrument's
    noise floor (`digitize(noise_rms=)`), and not in the same place in the chain. See
    `rx.input_noise`."""
    from . import rx as RX
    return RX.input_noise(x, grid=grid, rms=p.get("rms"), density=p.get("density"),
                          bw_hz=p.get("bw_hz"), rng=streams.role(f"rx_noise/{idx}"),
                          exact_rms=p.get("exact_rms", True))


def _op_sample_clock(x, p, streams, grid, idx):
    """An INDEPENDENT sampling clock: a ppm frequency offset from the link, an optional drift,
    an arbitrary starting phase. See `instrument.sample_clock` for why `resample_poly` cannot."""
    return INST.sample_clock(x, grid, ppm=p.get("ppm", 0.0),
                             drift_ppm_per_s=p.get("drift_ppm_per_s", 0.0),
                             phase0_s=p.get("phase0_s", 0.0), n_out=p.get("n_out"),
                             half_width=p.get("half_width", INST.RESAMPLE_HALF_WIDTH),
                             band_tol=p.get("band_tol", 0.01), span=p.get("span", "fit"))


def _sparam_response(p):
    """The response form's arguments to `sparam.response_channel` (#114), or None for a file or
    points. A key of one form given to another would be recorded and ignored, so the response
    forms, which are new, refuse it by name; the file and points forms predate this and keep
    accepting what they always did."""
    forms = [k for k in ("path", "freqs", "step", "pulse") if k in p]
    if not {"step", "pulse"} & set(forms):
        return None
    if len(forms) != 1:
        raise ValueError(f"sparam: give one channel -- path= (a file), freqs= + s21= (its "
                         f"points), step= or pulse= (a measured response); got {forms}")
    got = {k: p[k] for k in ("step", "pulse", "dt_s", "symbol_s", "t0_s",
                             "band", "band_tol", "linear", "guard", "method") if k in p}
    extra = sorted(k for k in p if k not in got and k != "op" and not k.startswith("_"))
    if extra:
        raise ValueError(f"sparam({forms[0]}=...) does not read {extra}; it takes dt_s, t0_s"
                         f"{', symbol_s' if forms[0] == 'pulse' else ''} and band, band_tol, "
                         f"linear, guard, method." + (" A response's transform starts at 0 Hz, "
                                                      "so there is no low band to extend or zero."
                                                      if "dc" in extra else ""))
    if "dt_s" not in got:
        raise ValueError(f"sparam({forms[0]}=...) needs dt_s=, the response's own sample spacing "
                         f"in seconds (the fit's grid, which need not be the record's)")
    return got


def _op_sparam(x, p, streams, grid, idx):
    from . import sparam as SP
    response = _sparam_response(p)
    if response is not None:
        if np.iscomplexobj(x):
            raise ValueError(
                "sparam(step=/pulse=): a measured time-domain response is applied to a real "
                "record, where it is evaluated exactly at the record's own frequencies. For an "
                "I/Q envelope, convert it yourself with sparam.response_transfer(..., df=) -- "
                "choosing a df fine enough for its delay -- and pass freqs= and s21=.")
        return SP.response_channel(x, grid=grid, **response)
    common = {k: p[k] for k in ("band", "dc", "band_tol", "linear", "guard", "method") if k in p}
    if np.iscomplexobj(x):                   # an envelope: the measured transfer at fc + f
        if "path" in p:
            kw = {k: p[k] for k in ("n_ports", "mode", "term", "check", "z0", "ports") if k in p}
            freqs, s21 = SP.touchstone_transfer(p["path"], **kw)
        else:
            freqs, s21 = p["freqs"], p["s21"]
        return BB.sparam(x, grid.fs, grid.fc_hz, freqs, s21, **common)
    if "path" in p:
        # `ports` is passed THROUGH, not coerced: a mixed-mode pairing can be a STRING
        # ("13_24") or a tuple of pairs, and `tuple(...)`-wrapping a string shreds it into
        # its individual characters (GitHub #57) instead of forwarding the pairing
        # `touchstone_channel` itself already documents and accepts.
        kw = {k: p[k] for k in ("n_ports", "mode", "term", "check", "z0") if k in p}
        if "ports" in p:
            kw["ports"] = p["ports"]
        return SP.touchstone_channel(x, p["path"], grid=grid, **kw, **common)
    return SP.sparam_channel(x, np.asarray(p["freqs"]), np.asarray(p["s21"], complex),
                             grid=grid, **common)


def _op_cascade(x, p, streams, grid, idx):
    from . import sparam as SP
    kw = {k: p[k] for k in ("method",) if k in p}
    return SP.cascade_channel(x, p["path"], grid=grid, node=p.get("node", "load"), **kw)


def _op_network(x, p, streams, grid, idx):
    from . import network as NW
    if x is None:
        raise ValueError("network: the arriving waveform is the driver's level, and this "
                         "network is the first op in the chain. Put a source before it.")
    # `rails` and `schedule` are read only to be refused by name (`network._NOT_HERE`)
    spec = {k: p[k] for k in ("nodes", "elements", "drivers", "rails", "schedule") if k in p}
    probe = p.get("probe")
    if probe is None:
        nodes = list(p.get("nodes", []))
        if len(nodes) != 1:
            raise ValueError(
                f"network: this chain carries ONE waveform, so `probe=` must name which node it "
                f"is. The network has {nodes}. For several probes off one description, build a "
                f"ws.Channels with one network op per probe, or call "
                f"`wfmsynth.network.transfer` directly.")
        probe = nodes[0]
    kw = {k: p[k] for k in ("method",) if k in p}
    return NW.network_channel(x, spec, probe, grid=grid, **kw)


_NO_VOLTS = object()


def _source_volts(volts, y, did, last_kind):
    """Apply a driver source's declared level domain, and refuse the ways it can be wrong.

    A net is in VOLTS. A carrier is normalised amplitude of about +/-1 (see `waveform`'s own
    docstring), so a source handed to a net as-is by mistake is a driver a thousand times too
    weak, the solve is perfectly correct about it, and nothing says so -- which is why `volts`
    is required rather than defaulted. `last_kind` is the carrier kind the spec ENDS on when
    that is knowable, and None when the chain's last op is something else and guessing its
    level domain would be worse than not checking.
    """
    if volts is _NO_VOLTS:
        raise ValueError(
            f"net: driver {did!r}'s `source` must say `volts`. A net is in volts and a carrier "
            f"returns normalised amplitude of about +/-1, so a source taken as-is by mistake is "
            f"a driver a thousand times too weak and the solve says nothing about it. Write "
            f"volts=[lo, hi] to map -1 and +1 onto those volts, or volts=True when the chain is "
            f"already volts (a {P.VOLTS_ANALOG_KINDS[0]!r} carrier, or anything ending in one).")
    native = last_kind in P.VOLTS_ANALOG_KINDS if last_kind is not None else None
    if volts is True:
        if native is False:
            raise ValueError(
                f"net: driver {did!r}'s source says volts=True but ends on a {last_kind!r} "
                f"carrier, which is the normalised +/-1 convention and not volts. Give it "
                f"volts=[lo, hi] -- the two levels its output stage drives -- or build it from "
                f"a volts-native kind {list(P.VOLTS_ANALOG_KINDS)}.")
        return y
    try:
        lo, hi = (float(v) for v in volts)
    except (TypeError, ValueError):
        raise ValueError(f"net: driver {did!r}'s source has volts={volts!r}; it is either True "
                         f"(already volts) or a [lo, hi] pair of volts that -1 and +1 map "
                         f"onto.") from None
    if native:
        raise ValueError(f"net: driver {did!r}'s source is a {last_kind!r} carrier, which is "
                         f"already in volts, so mapping it again with volts=[{lo!r}, {hi!r}] "
                         f"would rescale real levels. Set its own levels on the carrier and "
                         f"pass volts=True.")
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise ValueError(f"net: driver {did!r}'s source has volts=[{lo!r}, {hi!r}]; both are "
                         f"volts and have to be finite")
    if lo == hi:
        raise ValueError(f"net: driver {did!r}'s source maps every level onto {lo!r} V, so it "
                         f"has no swing at all. A driver that holds one level is `volts={lo!r}` "
                         f"in its description and needs no source.")
    # AFFINE, deliberately: -1 -> lo and +1 -> hi, extrapolating past them. Renormalising to the
    # rendered excursion instead would erase exactly what a source chain is for -- a tx_ffe's
    # amplitude, a compression, an overshoot -- by scaling it back out again.
    return lo + (y + 1.0) * (0.5 * (hi - lo))


def _driver_source(src, x, streams, grid, idx, did, n):
    """One driver's `source` spec -> its Thevenin level in VOLTS, one sample per record sample.

    Exactly one body, resolved by `wfmsynth.subchain.render` like every other parameter that
    holds a signal: `from="chain"` (the waveform arriving at this op -- this driver IS the
    chain), `ops=[...]` (its own chain, any ops, rendered on this grid), `from=<recipe>`
    (another record) or a bare carrier spec by `kind`. Plus `volts`, which says what level
    domain the result is in.
    """
    who = f"net: driver {did!r}'s `source`"
    if not isinstance(src, dict):
        raise ValueError(f"{who} is {src!r}; it is a spec dict -- {{'from': 'chain', ...}}, "
                         f"{{'ops': [...], ...}} or a carrier spec {{'kind': 'cmos', ...}} -- "
                         f"plus `volts`. An array does not belong in a recipe; call "
                         f"`wfmsynth.net.solve(sources=...)` for one.")
    spec = dict(src)
    volts = spec.pop("volts", _NO_VOLTS)
    if not any(spec.get(k) is not None for k in ("from", "ops", "kind")):
        raise ValueError(
            f"{who} needs exactly one of 'from' (the chain this op is in, or a recipe), 'ops' "
            f"(its own chain) or 'kind' (one carrier); it has none of them.")
    ops = spec.get("ops")
    last_kind = spec.get("kind")
    if ops and ops[-1].get("op") == "carrier":
        last_kind = ops[-1].get("kind")
    y = SUB.same_grid(
        SUB.render(spec, streams, grid, f"net/{idx}/{did}", n, who, chain=x,
                   carrier=lambda s: _carrier(s, streams, grid, f"net/{idx}/{did}/carrier")),
        n, who)
    return _source_volts(volts, y, did, last_kind)


def _flatten_driver(d, parent=None):
    """One driver description on the way into a recipe, with a `Signal` source chain flattened.

    `source={"ops": Signal(...)}` is the pleasant thing to write and is not JSON; a recipe is
    provenance only if it serialises, so the op list is taken here rather than left to fail in
    whatever writes the archive. A driver with no source, or one whose `ops` is already a list,
    passes through unchanged -- including identically, so no existing recipe moves.

    Only the Signal's OPS are taken. Its seed and grid are not: a driver's chain is part of
    this record, drawn under this record's seed and rendered on this record's grid. The
    generic sub-chain path refuses a Signal whose seed or grid would be dropped; this one has
    always accepted it, and refusing now would break calls that render. So where the dropped
    seed or grid DIFFERS from the record's -- the record is then not what was written -- it
    warns, naming what is ignored and the fix; where they are the record's own, or were left
    at their defaults, it is silent as before.
    """
    src = d.get("source")
    if not isinstance(src, dict):
        return d
    ops = src.get("ops")
    if isinstance(ops, Signal):
        if ops._lead_explicit():
            raise ValueError(
                f"net: driver {d.get('id')!r}'s source Signal sets a lead-in, which renders a "
                f"LONGER record and discards the guard. A driver's level has to be the same "
                f"length as the net it drives, so put the lead-in on the chain the net is in.")
        if parent is not None:
            _warn_dropped(ops, parent, d.get("id"))
        ops = TOL.stated(ops.ops)     # its tolerances are drawn by the record it joins
    elif ops is not None:
        ops = [dict(o) for o in ops]
    else:
        return d
    return {**d, "source": {**src, "ops": ops}}


def _warn_dropped(sig, parent, did):
    """Say what of a driver's source Signal is not used, when it is not the record's own."""
    who = f"net: driver {did!r}'s source"
    fix = (f"Pass {{'from': that_signal.recipe(), 'volts': ...}} to embed it as its own record, "
           f"with its own seed and grid.")
    if sig.seed not in (0, parent.seed):
        warnings.warn(
            f"{who} is a Signal with seed={sig.seed}, and that seed is IGNORED: a driver's "
            f"chain is part of this record and draws from this record's seed ({parent.seed}), "
            f"so its jitter and noise are not the ones that Signal renders by itself. Leave "
            f"the seed off the driver's chain. {fix}", RuntimeWarning, stacklevel=4)
    g, pg = sig.grid, parent.grid
    same = g is None or (pg is not None and dataclasses.replace(
        g, domain=pg.domain, fc_hz=pg.fc_hz) == pg)
    if not same:
        warnings.warn(
            f"{who} is a Signal on {SUB._grid_words(g)}, and that grid is IGNORED: a driver's "
            f"chain is rendered on this record's grid, {SUB._grid_words(pg)}, and nothing is "
            f"resampled, so its edges, rates and length are not the ones that Signal renders "
            f"by itself. Build it on this record's grid, or with no grid. {fix}",
            RuntimeWarning, stacklevel=4)


def _op_net(x, p, streams, grid, idx):
    """A shared net as one channel stage: several drivers, switched terminations, one solve.

    The incoming waveform drives the STATE of the driver named by `follow`, thresholded at the
    midpoint of its own excursion -- the rule `open_drain_line` already uses. A driver may also
    carry its OWN `source` chain, which becomes its per-sample Thevenin level: its levels, its
    edge rate, its timing impairments, injected through its own scheduled output conductance so
    that what it was holding when it let go decays through the net instead of being inherited by
    the next driver. See `wfmsynth/net.py`; what remains deferred is a time-varying
    CONDUCTANCE."""
    from . import net as NET, scenario as SC
    spec = {k: p[k] for k in ("nodes", "rails", "elements", "drivers") if k in p}
    n = len(x) if x is not None else (grid.n if grid is not None else None)
    if n is None:
        raise ValueError("net: this net is the first op in the chain, so its length comes from "
                         "the grid -- pass Signal(grid=Grid(fs=..., n=...)).")
    # A driver's `source` is a nested SPEC in the recipe and an array in the solve: the net
    # description has to stay JSON for the recipe to be provenance, and volts are numbers. So
    # the specs are rendered here and handed over separately.
    sources = None
    if any("source" in d for d in spec.get("drivers", ()) or ()):
        drivers, sources = [], {}
        for d in spec["drivers"]:
            if "source" not in d:
                drivers.append(d)
                continue
            did = d.get("id")
            if not did:
                raise ValueError(f"net: every driver needs an 'id'; this one has none: {d}")
            drivers.append({k: v for k, v in d.items() if k != "source"})
            sources[did] = _driver_source(d["source"], x, streams, grid, idx, did, n)
        spec = {**spec, "drivers": drivers}
    sched = list(p.get("schedule", []) or [])
    # `holds` + `agents` are the compact, authored form (see `wfmsynth/scenario.py`); the recipe
    # stores THEM rather than the events they expand to, so what is recorded is what was meant.
    # Precedence at one sample is follow, then scenario, then an explicit schedule -- and since
    # the solver applies same-sample events as one step, this only decides who wins a direct
    # contradiction on one id.
    if "holds" in p or "agents" in p:
        sched = SC.schedule(p.get("holds", ()), p.get("agents", {}),
                            rest=p.get("rest", True)) + sched
    follow = p.get("follow")
    if follow is not None:
        if x is None:
            raise ValueError(f"net: follow={follow!r} takes the driver's state from the waveform "
                             f"arriving at this op, but this net is the first op in the chain. "
                             f"Put a carrier before it, or schedule the driver.")
        sched = NET.schedule_from_waveform(x, follow, on_when=p.get("on_when", "high")) + sched
    probe = p.get("probe")
    if probe is None:
        nodes = list(spec.get("nodes", []))
        if len(nodes) != 1:
            raise ValueError(
                f"net: this chain carries ONE waveform, so `probe=` must name which node it is. "
                f"The net has {nodes}. For several probes off one solve -- related channels that "
                f"must share one truth -- call `wfmsynth.net.solve` directly.")
        probe = nodes[0]
    if not isinstance(probe, str):
        raise ValueError(f"net: probe must be one node name, got {probe!r}; a Signal chain "
                         f"carries one waveform. Use `wfmsynth.net.solve` for several.")
    return NET.solve(spec, fs=grid.fs, n=n, schedule=sched, probes=probe, sources=sources)


def _holder_ops(who, chan):
    """One holder's channel as given -> its op list, refusing what superposition cannot carry.

    A channel here is a STAGE: ops applied to the drive, never a source. Each must be linear and
    time-invariant -- the ops `_LEAD_LTI` names, the ones with an impulse response -- because the
    record is the SUM of every holder's drive through its own channel, and that sum is the bus
    only if each channel is linear. A noise, a nonlinearity or a schedule inside one would be
    applied to a drive that is zero most of the time, which is not the bus it describes."""
    ops = chan.get("ops") if isinstance(chan, dict) else None
    if not isinstance(chan, dict) or set(chan) != {"ops"} or not isinstance(ops, (list, tuple)):
        raise ValueError(f"holders: channel {who!r} is {chan!r}; a channel is a stage -- "
                         f"Signal().sparam(...).lossy(...) or {{'ops': [...]}} -- and "
                         f"{{'ops': []}} is the drive as it is.")
    for o in ops:
        if not isinstance(o, dict) or o.get("op") not in _LEAD_LTI:
            name = o.get("op") if isinstance(o, dict) else o
            raise ValueError(
                f"holders: channel {who!r} holds {name!r}. Each holder's channel must be "
                f"linear and time-invariant ({', '.join(sorted(_LEAD_LTI))}), because the bus "
                f"is the SUM of every holder's drive through its own channel. Put anything "
                f"else after this op, where it acts on the bus.")
        OPKEYS.check(o["op"], o)
    if list(SUB.walk(ops)):
        raise ValueError(f"holders: channel {who!r} has an op driven by a sub-chain, which "
                         f"makes it time-varying; a holder's channel must be LTI.")
    return [dict(o) for o in ops]


def _holders_idle(idle):
    """``(level, tau_s)`` from `idle`, refusing it absent or with a key nothing reads."""
    if not isinstance(idle, dict) or "level" not in idle:
        raise ValueError(f"holders: idle={idle!r}. Say what the bus does when nobody holds it: "
                         f"idle={{'level': v}} parks it at v volts the moment it is let go, "
                         f"and idle={{'level': v, 'tau_s': t}} relaxes it there with time "
                         f"constant t -- a high-Z bus decaying to its termination.")
    extra = sorted(set(idle) - {"level", "tau_s"})
    if extra:
        raise ValueError(f"holders: idle takes 'level' and 'tau_s'; it also has {extra}, which "
                         f"nothing would read.")
    return float(idle["level"]), float(idle.get("tau_s", 0.0))


def _op_holders(x, p, streams, grid, idx):
    """A channel per holder on a shared bus: see `Signal.holders` and `bus.holder_drives`."""
    from . import bus as BUS
    if x is None:
        raise ValueError("holders: splits the waveform arriving at it among the holders, and "
                         "this is the first op. Put the bus's drive before it.")
    if grid is None or getattr(grid, "fs", None) is None:
        raise ValueError("holders: holds are in seconds, so it needs a grid with fs")
    level, tau_s = _holders_idle(p.get("idle"))
    chans = dict(p["channels"])
    drives = BUS.holder_drives(x, p["holds"], grid.fs, level, tau_s)
    missing = sorted(set(drives) - set(chans))
    if missing:
        raise ValueError(f"holders: {missing} hold the bus and have no channel. Channels are "
                         f"given for {sorted(chans)}; the drive as it is is {{'ops': []}}.")
    y = np.full(len(x), level)
    for who, e in drives.items():
        ops = _holder_ops(who, chans[who])
        if ops:
            sub, st = SUB._chain({"ops": ops}, streams, grid, f"holders/{idx}/channels/{who}",
                                 f"holders: channel {who!r}")
            e = sub._run(st, _x=e)
        y += e
    return y


def _op_digitize(x, p, streams, grid, idx, win=None):
    # `win` is the delivered window of a lead-in render (see `Signal.lead_in`): the vertical
    # this stage sets must be ranged to the samples the CALLER receives, not to the discarded
    # guard -- the guard is where the turn-on and the still-circular stages' ringing live, and
    # letting it set the range would move the defect instead of removing it. win=None is the
    # default path and every reference below is then the whole record, bit-identically.
    n_out = p.get("n_out")
    if n_out and n_out != len(x):
        x = _resample_held(x, n_out, len(x))
    span = float(np.ptp(x if win is None else x[win])) + 1e-9
    if "noise_rms" in p:                      # absolute noise floor (signal-independent)
        x = x + streams.role(f"noise/{idx}").normal(0.0, p["noise_rms"], len(x))
    elif "snr_db" in p:                       # noise relative to the signal span
        x = x + streams.role(f"noise/{idx}").normal(0.0, span / 10 ** (p["snr_db"] / 20), len(x))
    if p.get("interleave"):
        x = INST.interleave_adc(x, rng=streams.role(f"interleave/{idx}"), **p["interleave"])
    if "bits" in p and "enob" in p:
        raise ValueError("digitize takes bits= (the converter's real depth) or enob= (the legacy "
                         "effective-bits lattice), not both")
    if "bits" in p:                           # the CONVERTER's real lattice, on its full scale
        fs = p.get("full_scale")
        fs = (float(np.max(np.abs(x if win is None else x[win]))) + 1e-12
              if fs is None else float(fs))
        lsb = 2.0 * fs / 2 ** int(p["bits"])
        x = lsb * np.round(x / lsb)
    elif "enob" in p:
        lsb = span / 2 ** p["enob"]
        x = lsb * np.round(x / lsb)
    return x


def _op_law(x, p, streams, grid, idx, sink=None):
    """A named transfer law (`wfmsynth/stages.py`). `sink` collects a comparator's transitions
    for `Signal.realize()`, the way `_op_events` collects placed events."""
    from . import stages as ST
    if x is None:
        raise ValueError("law: a transfer law acts on a waveform -- put a carrier before it.")
    return ST.apply_law(x, fs=None if grid is None else grid.fs, events=sink,
                        placement=f"law/{idx}", **{k: p[k] for k in _LAW_KEYS if k in p})


def _op_filter(x, p, streams, grid, idx):
    """A stated linear filter (`wfmsynth/stages.py`)."""
    from . import stages as ST
    if x is None or grid is None:
        raise ValueError("filter: a filter acts on a waveform at a known sample rate -- put a "
                         "carrier before it and give the Signal a grid (Grid(fs=...)).")
    return ST.apply_filter(x, grid.fs, grid_baud=grid.baud,
                           **{k: p[k] for k in _FILTER_KEYS if k in p})


def _by_given(op, by):
    if by is None or isinstance(by, (bool, str, bytes, list, tuple, np.ndarray)):
        got = by if by is None or isinstance(by, bool) else type(by).__name__
        raise ValueError(f"{op} needs by=: a number, or a sub-chain (a Signal, "
                         f"{{'ops': [...]}} or {{'from': <recipe>}}); got {got!r}. A measured "
                         f"waveform comes in through a `capture` op in a sub-chain.")
    return float(by) if isinstance(by, (int, float, np.integer, np.floating)) else by


def _by(p, streams, grid, idx, n, domain=DOMAIN.REAL):
    """A signal-driven parameter: `by` is a number, or a sub-chain rendered on this grid."""
    by = _by_given(p["op"], p.get("by"))
    if isinstance(by, float):
        return by
    return SUB.signal(p, "by", streams, grid, idx, n=n, domain=domain)


def _complex_by(by):
    """A complex gain as the recipe holds it: ``[re, im]``, two finite numbers. None for
    anything else."""
    if isinstance(by, (complex, np.complexfloating)):
        by = [by.real, by.imag]
    if (isinstance(by, (list, tuple)) and len(by) == 2 and all(
            isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
            for v in by)):
        return [float(by[0]), float(by[1])]
    return None


def _joined(x, p):
    if x is None:
        raise ValueError(f"{p['op']}: there is no waveform yet for it to act on -- put a "
                         f"carrier before it.")
    return x


def _op_combine(x, p, streams, grid, idx, carrier=None):
    """Peer signals joined sample by sample (`wfmsynth/joins.py`)."""
    from . import joins as JN
    x = _joined(x, p)
    JN.check_combine(p.get("how", "sum"), p.get("gains"), len(p.get("others") or ()))
    # on an envelope the peers are envelopes about the same centre; on a field, fields; on a
    # voltage, voltages
    dom = DOMAIN.held(x, grid)[0]
    JN.check_domain(p.get("how", "sum"), dom)
    if dom == DOMAIN.OPTICAL:                 # ... and fields about the SAME carrier
        SW.same_carrier(p.get("others") or (), carrier, grid, getattr(streams, "record", None))
    return JN.combine(x, SUB.signals(p, "others", streams, grid, idx, n=len(x), domain=dom),
                      how=p.get("how", "sum"), gains=p.get("gains"))


def _op_gain(x, p, streams, grid, idx):
    """On an I/Q record `by` may be complex: ``[re, im]``, or a sub-chain that renders an
    envelope (`wfmsynth/joins.py`). On an optical field the complex NUMBER is an arm's loss
    and phase; a factor that moves there is real, as it is on a voltage, since an I/Q
    sub-chain is not a field's."""
    from . import joins as JN
    x = _joined(x, p)
    pair = _complex_by(p.get("by"))
    if pair is not None:
        return JN.gain(x, complex(*pair))
    is_iq = DOMAIN.held(x, grid)[0] == DOMAIN.IQ
    return JN.gain(x, _by(p, streams, grid, idx, len(x),
                          domain=DOMAIN.BOTH if is_iq else DOMAIN.REAL))


def _op_offset(x, p, streams, grid, idx):
    from . import joins as JN
    return JN.offset(_joined(x, p), _by(p, streams, grid, idx, len(x)))


def _op_gate(x, p, streams, grid, idx):
    """An ideal switch on an enable. Its switching instants go to the event list a collecting
    render carries on its streams, as `switch`'s changes and a capture's annotations do."""
    from . import joins as JN
    return JN.gate(_joined(x, p), _by(p, streams, grid, idx, len(x)),
                   threshold=p.get("threshold", 0.5), off=p.get("off", "zero"),
                   fs=None if grid is None else grid.fs, events=getattr(streams, "sink", None),
                   placement=f"gate/{idx}")


def _op_delay(x, p, streams, grid, idx, carrier=None):
    """A delay moves the labels with the samples: every event already on the waveform is
    later by the delay AT that event, and one pushed past the end is gone with its samples.
    `carrier` is the laser a field is in the frame of (`wfmsynth/swept.py`)."""
    from . import joins as JN
    sink = getattr(streams, "sink", None)
    upstream = list(sink or ())               # before `by` renders: its own events stay put
    by = _by(p, streams, grid, idx, len(_joined(x, p)))
    y = JN.delay(x, by, None if grid is None else grid.fs,
                 max_rate=p.get("max_rate", JN.DELAY_MAX_RATE),
                 fc_hz=getattr(grid, "fc_hz", None), carrier=carrier)
    if upstream:
        gone = {id(e) for e in upstream}
        EV.shift(upstream, by, grid.fs, len(y))
        gone -= {id(e) for e in upstream}
        sink[:] = [e for e in sink if id(e) not in gone]
    return y


def _op_sequence(x, p, streams, grid, idx):
    """Chains joined in time (`wfmsynth/sequence.py`). A source: it starts the chain."""
    from . import sequence as SEQ
    SEQ.refuse_after(x, "sequence", "segments")
    return SEQ.run_sequence(streams, grid, idx,
                            **{k: p[k] for k in ("segments", "join", "t_join_s") if k in p})


def _op_switch(x, p, streams, grid, idx):
    """Chains selected by a signal (`wfmsynth/sequence.py`). A source: it starts the chain."""
    from . import sequence as SEQ
    SEQ.refuse_after(x, "switch", "inputs")
    return SEQ.run_switch(streams, grid, idx, **{
        k: p[k] for k in ("select", "inputs", "threshold", "t_switch_s") if k in p})


def _op_use(x, p, streams, grid, idx):
    return CH.use(x, p["name"], streams)


# --------------------------------------------------------------- I/Q impairments (wfmsynth.rf)
def _op_iq_imbalance(x, p, streams, grid, idx):
    return RF.iq_imbalance(x, **{k: p[k] for k in ("gain_db", "phase_deg") if k in p})


def _op_iq_offset(x, p, streams, grid, idx):
    return RF.iq_offset(x, **{k: p[k] for k in ("i", "q") if k in p})


def _op_freq_offset(x, p, streams, grid, idx):
    return RF.freq_offset(x, grid.fs, **{k: p[k] for k in ("f_hz", "drift_hz_per_s", "fold_db")
                                         if k in p})


def _op_phase_noise(x, p, streams, grid, idx):
    return RF.phase_noise(x, grid.fs, p.get("profile"), rng=streams.role(f"phase_noise/{idx}"))


def _op_awgn(x, p, streams, grid, idx):
    if x is None:                   # it starts the chain: noise with no signal under it
        x = RF.silence(getattr(grid, "n", None), p.get("ref_power"))
    return RF.awgn(x, grid.fs, grid.baud, rng=streams.role(f"awgn/{idx}"),
                   **{k: p[k] for k in _AWGN_KEYS if k in p})


def _op_spur(x, p, streams, grid, idx):
    if x is None:                   # it starts the chain: a tone with no signal under it
        x = RF.silence(getattr(grid, "n", None), p.get("ref_power"), "spur")
    return RF.spur(x, grid.fs, **{k: p[k] for k in ("f_hz", "dbc", "phase_rad", "ref_power")
                                  if k in p})


def _op_dac(x, p, streams, grid, idx):
    return RF.dac(x, **{k: p[k] for k in _DAC_KEYS if k in p})


_EXEC = {"carrier": _op_carrier, "symbols": _op_symbols, "coded": _op_coded,
         "capture": _op_capture, "lossy": _op_lossy, "reflect": _op_reflect,
         "crosstalk": _op_crosstalk, "ac_couple": _op_ac_couple, "digitize": _op_digitize,
         "tx_ffe": _op_tx_ffe, "sparam": _op_sparam, "cascade": _op_cascade,
         "network": _op_network,
         "resonant_reflect": _op_resonant_reflect, "nonlinearity": _op_nonlinearity,
         "crosstalk_matrix": _op_crosstalk_matrix,
         "hybrid_echo": _op_hybrid_echo, "multipair": _op_multipair, "ctle": _op_ctle, "rx_ffe": _op_rx_ffe, "dfe": _op_dfe,
         "ssc": _op_ssc,
         "intra_pair_skew": _op_intra_pair_skew, "supply_coupling": _op_supply_coupling,
         "open_drain": _op_open_drain, "net": _op_net, "holders": _op_holders,
         "timing": _op_timing, "optical": _op_optical, "dispersion": _op_dispersion,
         "eo": _op_eo, "fiber": _op_fiber, "optical_mpi": _op_optical_mpi, "edfa": _op_edfa,
         "photodetect": _op_photodetect, "tia": _op_tia,
         "laser": _op_laser, "resonator": _op_resonator,
         "drift": _op_drift, "scope": _op_scope, "timebase": _op_timebase, "store": _op_store,
         "de_emphasis": _op_de_emphasis, "acquire": _op_acquire, "probe": _op_probe,
         "events": _op_events,
         "dcd": _op_dcd, "agc": _op_agc, "rx_noise": _op_rx_noise,
         "sample_clock": _op_sample_clock, "burst": _op_burst, "pass_fet": _op_pass_fet,
         "modulate": _op_modulate, "law": _op_law, "filter": _op_filter,
         "iq": _op_iq, "upconvert": _op_upconvert, "downconvert": _op_downconvert,
         "ofdm": _op_ofdm,
         "combine": _op_combine, "gain": _op_gain, "offset": _op_offset, "gate": _op_gate,
         "delay": _op_delay,
         "sequence": _op_sequence, "switch": _op_switch, "use": _op_use,
         "trigger": _op_trigger,
         "iq_imbalance": _op_iq_imbalance, "iq_offset": _op_iq_offset,
         "freq_offset": _op_freq_offset, "phase_noise": _op_phase_noise, "awgn": _op_awgn,
         "spur": _op_spur, "dac": _op_dac}


# --------------------------------------------------------------- fabric: stage-kind homing
# Every op belongs to a stage KIND; the physical chain runs source -> shape -> supply -> channel
# -> instrument. `canonicalize` stable-sorts an op list into that order, so cross-kind authoring
# order commutes by construction (jitter-of-reflection vs reflection-of-jitter is resolved the same
# way regardless of the order they were added). This is OPT-IN via `Signal.canonical()`: the default
# `waveform()` still executes in insertion order, so no existing recipe changes. Order WITHIN a kind
# is preserved (a stable sort), because same-kind ops do not generally commute.
# A probe sits BETWEEN the channel and the instrument -- it is what the instrument observes
# through -- so it gets its own rank rather than sharing the instrument's.
# `law` and `filter` are GENERAL stages: a comparator belongs after the probe and a soft limiter
# inside the transmitter, so the op name does not say where it sits and they have no home kind.
KIND_RANK = {"source": 0, "shape": 1, "supply": 2, "channel": 3, "probe": 4, "instrument": 5}
OP_KIND = {
    "carrier": "source", "symbols": "source", "coded": "source", "capture": "source",
    "tx_ffe": "shape", "de_emphasis": "shape", "events": "shape", "nonlinearity": "shape",
    "timing": "shape", "ssc": "shape", "intra_pair_skew": "shape", "eo": "shape",
    "dcd": "shape", "open_drain": "shape", "net": "channel", "burst": "shape", "pass_fet": "shape",
    "modulate": "shape",
    "iq": "source", "upconvert": "shape", "downconvert": "instrument", "ofdm": "source",
    "supply_coupling": "supply", "drift": "supply",
    "lossy": "channel", "reflect": "channel", "resonant_reflect": "channel", "crosstalk": "channel",
    "cascade": "channel",
    "network": "channel",
    "crosstalk_matrix": "channel", "hybrid_echo": "channel", "multipair": "channel",
    "sparam": "channel", "dispersion": "channel", "ac_couple": "channel", "holders": "channel",
    "optical": "channel", "fiber": "channel", "optical_mpi": "channel", "edfa": "channel",
    "laser": "source", "resonator": "channel",
    "probe": "probe",
    "rx_noise": "instrument", "agc": "instrument",
    "ctle": "instrument", "dfe": "instrument", "rx_ffe": "instrument", "tia": "instrument",
    "sample_clock": "instrument",
    "photodetect": "instrument", "scope": "instrument", "digitize": "instrument",
    "timebase": "instrument", "acquire": "instrument", "store": "instrument",
    "law": "general", "filter": "general",
    "combine": "general", "gain": "general", "offset": "general", "gate": "general",
    "delay": "general",
    "sequence": "source", "switch": "source",
    "use": "general",
    "trigger": "instrument",
    # an I/Q impairment belongs to whichever end of the link it is written at -- imbalance
    # before a frequency offset is the transmitter's, after it the receiver's -- so, like
    # `law` and `filter`, where it sits is the meaning
    **{op: "general" for op in RF.OPS},
}
# `use` is whatever the named chain is -- a source, a timing source, a supply -- so, like the
# general stages, where it sits is its meaning and it has no home kind.


def op_kind(op_name):
    return OP_KIND.get(op_name, "channel")


def canonicalize(ops):
    """Stable-sort an op list into canonical stage-kind order (source->shape->supply->channel->
    instrument). Order within a kind is preserved. Returns a new list."""
    general = sorted({o["op"] for o in ops if op_kind(o["op"]) == "general"})
    if general:
        raise ValueError(
            f"canonical order: {' and '.join(repr(g) for g in general)} is a general stage with "
            f"no home in source -> shape -> supply -> channel -> probe -> instrument -- where "
            f"it sits is the meaning (a comparator after the probe is not one before the "
            f"channel), so it cannot be sorted. Keep this chain in the order it was written.")
    return sorted(ops, key=lambda o: KIND_RANK[op_kind(o["op"])])


# --------------------------------------------------------------- the rendered-and-discarded lead-in
# WHY A RECORD NEEDS A HEAD IT NEVER SHOWS YOU.
#
# Every frequency-domain stage applies a LINEAR convolution (U-16): the response to the record's
# last samples no longer wraps onto its first. That is the correct convolution, and it means the
# samples before index 0 are a QUIESCENT LINE -- so a record that begins mid-pattern begins with a
# turn-on edge, and every stage with memory answers that edge instead of answering the link. A real
# deep-memory capture is a window on a link that was already running and has no such edge.
#
# The fix is not to filter the edge, it is to not deliver it: render `lead` extra samples of the
# same pattern BEFORE the record and `tail` extra AFTER it, run the whole chain on that longer
# record, and hand back only the middle. Whatever the head does -- the turn-on, a zero-phase
# stage's pre-cursor reaching for samples that are not there, a still-circular stage's wrap --
# happens in samples the caller never receives.
#
# HOW LONG. Long enough that the chain's impulse response, started at the extended record's edge,
# is over before the window begins. That length is MEASURED, not assumed: `physics.response_extent`
# is handed the chain's own combined impulse response (the LTI ops applied to a unit impulse) and
# returns the width of the shortest arc holding everything at or above `rel` (1e-5, -100 dB) of its
# peak. The measurement is the same instrument the linear-convolution guard uses, on the same
# threshold, so the lead-in and the guard agree by construction.
#
# WHERE IT LIVES. On the Signal, not on the Grid and not on the render call. `Grid` states what the
# record IS (rate, length, full scale); the lead-in is a property of the CHAIN, because its length
# is a property of the chain's memory -- two Signals on the same Grid need different lead-ins. And
# it has to be in the recipe, or `from_recipe(r).waveform()` would not reproduce the samples.
#
# WHAT IT COSTS, AND WHAT IT CHANGES. The render is (n + lead + tail) / n longer. The delivered
# record is a DIFFERENT record from the same recipe without a lead-in -- necessarily so, since the
# head now has history -- in three ways worth stating plainly:
#   * `carrier` extends the pattern FORWARD, so the window holds symbols[lead_ui : lead_ui+n_ui] of
#     the same PRBS instead of symbols[0 : n_ui]. That is genuine history: those symbols really did
#     precede these. When `lead_ui` is a whole multiple of the pattern's period the window's symbols
#     are unchanged and ONLY the history is added -- which is what the constructed check below uses.
#     (The alternative -- prepending the record's own tail as a cyclic prefix -- would keep the
#     symbols identical for any length, but it would be inventing a history the link never had.)
#   * `symbols` is an explicit, repeating stream, so its own tail IS its history: the lead-in is the
#     cyclic prefix and the window holds exactly the stream the caller passed.
#   * anything whose phase is measured from the record's start (SSC, periodic jitter, a supply tone)
#     now starts mid-cycle, because the link was already running. Random draws are longer, so a
#     jittered or noisy chain draws different numbers.
# Default is OFF (`lead_in=None`) and the recipe carries no lead-in key, so every existing recipe
# renders and hashes exactly as before. Turning it on by default is a versioned change.
LEAD_IN_REL = P.RESPONSE_REL              # -100 dB below the peak: the same threshold as the guard

# THE SOURCE HAS MEMORY TOO, and the extent probe cannot see it: a carrier is not a filter of the
# record, it IS the record, so it contributes no impulse response to measure -- and its edge shaping
# (`physics._shape_edges`, a 4th-order Bessel run forwards AND backwards by `sosfiltfilt`) invents
# the samples past both ends. When a symbol transition falls at the record boundary the record's
# final edge is simply MISSING. MEASURED, as max |record - the same record's steady state|, on a
# constructed periodic pattern with a transition at the wrap, at tr_frac=0.15:
#
#   samples/UI   tr [samples]     no lead-in   1 UI      2 UI      3 UI      4 UI
#        8         2.0 (clamped)     0.76      5.1e-4    8.5e-6    3.5e-8    4.0e-12
#       16         2.4               0.80      3.4e-5    2.7e-9    2.7e-13   0
#       64         9.6               0.95      8.8e-6    4.9e-10   6.0e-14   0
#      256        38.4               0.99      8.0e-6    7.5e-10   8.2e-14   3.8e-14
#
# So the reach is ~13*tr for 1e-9 and ~27*tr to float64 exactness, i.e. it scales with the RISE
# TIME, not with the UI -- a caller who asks for tr_frac=0.5 needs three times the guard a
# tr_frac=0.15 caller does. `lead_in='auto'` therefore takes the LARGER of the measured chain extent
# and `LEAD_SOURCE_TR * tr`, and this floor is why `lead_in='auto'` is never zero on a chain whose
# ops are all memoryless.
LEAD_SOURCE_TR = 32.0                     # multiples of the source's rise time (measured: 27 is exact)
# The default: a lead-in whenever the chain can take one (see `Signal.with_lead_in`).
RUNNING = "running"
# Ops whose phase is counted from the record's first sample. Inside a lead-in render each is handed
# `_k0` (the guard's length) and counts from there instead, so the window's SSC, ripple, periodic
# jitter and burst cadence are exactly what the record without history has, whatever the guard.
_LEAD_ANCHORED = ("ssc", "supply_coupling", "timing", "burst")
# The least guard after the record, in samples: the band-limited resampler an `acquire` reads the
# window's last instants through reaches this far past them.
_LEAD_TAIL_MIN = 64

# The ops the extent probe runs: LTI, deterministic, length-preserving, real-valued. These are the
# ops that HAVE an impulse response, and they are exactly the ops that ring on a turn-on.
_LEAD_LTI = {"lossy", "reflect", "resonant_reflect", "ac_couple", "sparam", "cascade", "network",
             "tx_ffe",
             "de_emphasis", "ctle", "rx_ffe", "scope", "probe", "intra_pair_skew",
             # every `filter` kind is LTI; `integrate` alone has no end to its memory and is
             # refused in `_lead_check_ops`
             "filter",
             # a CONSTANT `delay` is a shift through a 32-tap interpolator, so it has an impulse
             # response and the guard is where it reads its history from. One driven by a
             # sub-chain never gets here: `SUB.refuse_lead_in` refuses any op holding one.
             "delay"}
# Ops that are skipped by the probe rather than rejected: memoryless (or a fraction of a UI of
# interpolation), so they do not lengthen the chain's memory, or nonlinear/stochastic, so they have
# no impulse response to measure. An OPTICAL chain is skipped because the field is complex and this
# probe is real -- size an optical chain's lead-in explicitly.
# `dcd` joins `timebase` here for the same reason: it is a sub-UI time WARP through a 64-tap
# interpolator, nonlinear (its displacement field comes from the input's own crossings), so it has
# no impulse response to probe and it does not lengthen the chain's memory. `rx_noise` is
# stochastic. `agc` is nonlinear and its block gain is a functional of the samples it sees, which
# is why it is also in `_LEAD_WINDOW_RANGED` below.
_LEAD_SKIP = {"carrier", "symbols", "coded", "nonlinearity", "digitize",
              "store", "timebase", "timing", "ssc", "supply_coupling", "dfe",
              "optical", "dispersion", "eo", "fiber", "optical_mpi", "edfa", "photodetect", "tia",
              "dcd", "rx_noise", "agc",
              # `burst`'s on/off cadence is periodic, measured from the record's own start --
              # same as `ssc`/`timing` above, it has no impulse response to size a guard from,
              # and the caveat is the same one they already carry: a lead-in changes WHERE in
              # the on/off cycle the delivered window begins, not what the cycle is.
              "burst",
              # `gain`, `offset` and `gate` by a NUMBER and are per-sample; with a sub-chain
              # they, and `combine` always, are refused by `SUB.refuse_lead_in` first.
              "combine", "gain", "offset", "gate",
              # every `law` is a per-sample curve; the comparator's one bit of state is set by
              # the guard's own samples, which is the history a running signal would have had
              "law",
              # `events` is placed and applied on the DELIVERED WINDOW of the extended render
              # (see `_run`), so its anchors, counts, densities and drawn positions mean exactly
              # what they mean without a lead-in; the history before it is untouched
              "events",
              # `acquire` samples the extended record from the window's first instant on
              # (`acquire_record(t0_samples=)`), so its front end has already settled on the
              # history when the stored record opens and the stored record IS the window. Ops
              # after it run on the stored record and are not probed (see `_lead_extent`).
              "acquire",
              # per-sample on the envelope (two rails mixed, a constant added) or stochastic
              "iq_imbalance", "iq_offset", "phase_noise"}
# Ops with REAL memory but no probeable impulse response, whose extent is known in closed form.
#
# This category exists because `open_drain` fits none of the other three and putting it in the wrong
# one is a silent error in both directions. It is not LTI -- both the time constant and the target
# switch with the sink state, so superposition fails and the extent probe cannot measure it. But it
# has the LONGEST memory of any stage here: an RC charge through a pull-up is hundreds of
# nanoseconds where every filter in `_LEAD_LTI` is tens of picoseconds. Filing it under `_LEAD_SKIP`
# ("has none") would be exactly the default into the safe-looking pile that `_lead_check_ops` was
# built to prevent, and every record would open on a turn-on transient nobody asked for.
#
# So: state the extent instead of probing for it. Each entry maps an op to a function of its own
# params and the grid, returning the memory extent in SAMPLES. 5 tau is 99.3 % settled, which is the
# same convergence the probe's 1e-5 relative threshold buys on an exponential.
# `hybrid_echo` and `multipair` once sat here too, sized in closed form, because their memory is a
# response to a DIFFERENT stream (their own transmitter), which an impulse through the record cannot
# probe. They are now refused (`_LEAD_SECOND_SIGNAL`): that other stream is rendered per record and
# a lead-in changes its rate (#110). Bring their closed-form reach back with them: the round trip
# plus 5 tau of the return-loss high-pass (1/(pi*f) samples for a corner `f` of Nyquist).
_LEAD_ANALYTIC = {
    "open_drain": lambda o, grid: int(math.ceil(
        5.0 * float(o["r_pullup_ohm"]) * float(o["c_bus_f"]) * float(grid.fs))),
}


def _lead_analytic_reach(ops, grid):
    """The largest closed-form memory extent among the ops that have one, in samples."""
    return max((_LEAD_ANALYTIC[o["op"]](o, grid) for o in ops if o["op"] in _LEAD_ANALYTIC),
               default=0)


# Ops a lead-in cannot host, each with the reason. Refusing is the honest answer: the alternative is
# to silently move where these land, and a fault placed at sample 5000 of the record is not the same
# fault at sample 5000 of the record-plus-guard.
_LEAD_REJECT = {
    "net": "its schedule places driver and termination changes at ABSOLUTE times in the record, "
           "and a lead-in moves the record's origin -- a termination that switches at 2 us is "
           "not the same termination switching 2 us into the guard. This is the same reason "
           "`events` is refused, and it is why the schedule is in seconds rather than a "
           "fraction: a fraction would silently rescale with the lengthened record instead",
    "holders": "its holds place each holder's turn on the bus at ABSOLUTE times in the record, "
               "which a lead-in moves -- the reason `net` is refused, and its channels are "
               "applied to drives that are zero outside those turns",
    "modulate": "AM is memoryless but FM/PM integrate the message across the WHOLE record "
               "(a cumulative phase), and the classification is per OP NAME, not per call -- "
               "extending the message backward for a lead-in would change that integral, so "
               "the op is refused uniformly rather than being silently right for one kind and "
               "wrong for another",
    "use": "the chain it names belongs to a several-channel record (`wfmsynth.channels`), "
           "whose chains are all rendered on the one grid a lead-in would lengthen for this "
           "chain alone",
    "capture": "a captured record has no synthesized pattern to extend backward in time -- "
               "unlike `carrier`, which renders more of the SAME periodic sequence for the "
               "guard, a lead-in here would have to invent history the capture never had",
    "iq": "its pulses are placed from the record's start and a burst has no earlier symbols to "
          "render; the record's head IS the transmitter turning on",
    "ofdm": "its symbols are placed from the record's start and a burst has no earlier symbols "
            "to render; the record's head IS the transmitter turning on",
    "laser": "its sweep is counted from the record's start, which a lead-in moves: the "
             "delivered window would open on another wavelength under the same recipe",
    "resonator": "it is solved against the laser's sweep, which is counted from the record's "
                 "start",
    "upconvert": "the carrier's phase is counted from the record's start, which a lead-in "
                 "moves -- the delivered window would open on a different carrier phase under "
                 "the same recipe",
    "downconvert": "the local oscillator's phase is counted from the record's start, which a "
                   "lead-in moves, and fs_out_hz changes the record length so the window cannot "
                   "be sliced back out",
    "sequence": "its segments are placed at absolute times in the record, which a lead-in "
                "moves; give the guard to a segment's own record and embed it with "
                "{'from': recipe}",
    "switch": "its selector and inputs are sub-chains on the record's own grid, which a "
              "lead-in lengthens without extending them",
    "trigger": "it already cuts its window out of a longer render, so the record it returns is "
               "not the extended render's length and a second window cannot be sliced out of "
               "it. It does not need one: a trigger past the turn-on leaves the turn-on in the "
               "part it discards",
    "freq_offset": "the offset's phase and its drift are counted from the record's start, "
                   "which a lead-in moves",
    "spur": "the tone's phase is counted from the record's start, which a lead-in moves, and "
            "its level is relative to the power of the record it is given",
    "awgn": "its noise level is relative to the power of the record it is given, and a guard "
            "is part of that record -- state ref_power= and the level no longer depends on it, "
            "but the classification is per op name",
    "dac": "its full scale is taken from the record it is given, and a guard is part of that "
           "record",
    "drift": "its profile is defined ACROSS the record ('0 to 1 over the capture'), so a longer "
             "render is a different drift",
    "sample_clock": "an independent clock covers a DIFFERENT SPAN of link time than the link's "
                    "own grid, so the guard's sample count is not the record's and the slip "
                    "moves the window's own boundaries; sample the clock after slicing the "
                    "window out, or render the whole thing on the clock's grid",
}
# Ops that render a SECOND SIGNAL on the record's own grid -- an aggressor, a far-end transmitter, a
# gate, a second sink -- from a spec that states its symbols or cycles PER RECORD, and a delay as a
# fraction of it. On a lead-in render that second signal runs at another rate and lands at another
# delay, so the window changes with the guard's length. MEASURED with a 4- against an 8-period guard
# (max difference over the window, as a fraction of its span): crosstalk 0.08-0.19,
# crosstalk_matrix 0.08, hybrid_echo 0.08-0.17, multipair 0.20-0.34, pass_fet 0.50, open_drain
# with a second sink 0.72-0.95. Rendering that second signal with its own aligned history is
# GitHub #110; until then a lead-in is refused, and by default these chains render as before.
_LEAD_SECOND_SIGNAL = {
    "crosstalk": "its aggressor is rendered on the record's grid with its symbols and delay "
                 "stated per record",
    "crosstalk_matrix": "its aggressors are rendered on the record's grid with their symbols "
                        "stated per record",
    "hybrid_echo": "its own transmitter is rendered on the record's grid with its symbols stated "
                   "per record",
    "multipair": "its other lanes are rendered on the record's grid with their symbols stated "
                 "per record",
    "pass_fet": "its gate is rendered on the record's grid with its cycles stated per record",
}
for _op, _why in _LEAD_SECOND_SIGNAL.items():
    _LEAD_REJECT[_op] = (_why + ", so a lead-in would change its rate and delay in the window "
                         "(#110)")
# (op, key) pairs whose value is a FRACTION OF THE RECORD -- a fraction is not a physical quantity,
# and a lead-in changes the record it is a fraction of. State these in absolute units instead.
_LEAD_RELATIVE = {
    ("reflect", "td_frac"): "state the round-trip delay as td_ps= or td_samples=",
    ("resonant_reflect", "td_frac"): "state the delay as td_ps=",
    ("resonant_reflect", "f0_frac"): "state the resonance as f0_ghz=",
    ("ac_couple", "fc_frac"): "state the corner as fc_hz=",
    ("digitize", "n_out"): "a resample changes the record length, so the window cannot be sliced "
                           "back out; resample before the chain instead",
    ("dfe", "phase"): "a fixed decision phase is an absolute sample offset into the record",
}
# The ops that SET THE RECORD'S VERTICAL. They must range to the delivered window: the guard is
# where the ringing lives, and a vertical ranged to the guard would spend the record's codes on
# samples the caller never sees -- which is the very defect the lead-in exists to remove. A BLOCK
# `agc` belongs here for the same reason and it is the sharper case: it does not merely allocate
# codes, it MULTIPLIES the record, so a gain set from the guard's turn-on ringing puts the whole
# record at the wrong level and every stated full scale downstream is then wrong.
# `open_drain` sets its sink threshold and its `center` rescale from the same kind of statistic.
_LEAD_WINDOW_RANGED = {"digitize", "store", "agc", "open_drain"}


def _lead_source_geometry(ops, grid):
    """``(n, n_ui, p, q)`` for the source op: the record's sample count, its symbol count, and
    ``n/n_ui`` in lowest terms.

    A lead-in must not change samples-per-UI -- that would re-time the whole record, not add
    history to its head -- and the source's samples-per-UI is exactly ``n / n_ui``. So the lead-in
    is quantized to a whole number of UI: with ``n/n_ui == p/q`` in lowest terms, adding ``k*q``
    symbols and ``k*p`` samples leaves the ratio EXACTLY equal (``(n+kp)/(n_ui+kq) == p/q``), which
    is rational arithmetic, not a tolerance. ``p`` is therefore the lead-in's quantum in samples."""
    from fractions import Fraction
    if not ops:
        raise ValueError("a lead-in needs a source op (add a carrier first)")
    src = ops[0]
    if src["op"] not in ("carrier", "symbols", "coded"):
        if src["op"] in ("sequence", "switch", "iq", "ofdm", "laser"):   # cannot extend
            raise ValueError(f"lead_in: the {src['op']!r} op cannot be rendered with a "
                             f"lead-in because {_LEAD_REJECT[src['op']]}")
        raise ValueError(f"a lead-in needs the first op to be the source; ops[0] is "
                         f"{src['op']!r}. The lead-in is rendered BY the source.")
    if src.get("kind") == "states":
        raise ValueError(
            "lead_in: a 'states' source has no pattern for a lead-in to extend, and the "
            "interval in force when the record starts would lose its event. With "
            "start='stationary' (the default) the process is already running at t = 0; for "
            "the stages after it, render a longer record and discard its head.")
    n = _grid_n(grid, src)
    if n is None:
        raise ValueError("a lead-in needs the record length: pass grid=Grid(n=...) or n= on the "
                         "source op")
    n_ui = _source_n_ui(src)
    if n_ui < 1:
        raise ValueError("a lead-in needs at least one symbol in the source")
    fr = Fraction(int(n), int(n_ui))
    return int(n), int(n_ui), fr.numerator, fr.denominator


def _lead_check_ops(ops):
    """Refuse, with the reason, any op whose meaning a lead-in would silently change -- and refuse
    an op that has not been CLASSIFIED at all. Every op in `_EXEC` is in exactly one of
    `_LEAD_LTI` (it has an impulse response, so it sizes the guard), `_LEAD_SKIP` (memoryless,
    nonlinear or stochastic, so it does not) or `_LEAD_REJECT` (a lead-in would change what it
    means). A new op therefore has to be reasoned about before it can be rendered with a lead-in,
    rather than defaulting into the safe-looking pile."""
    SUB.refuse_lead_in(ops)
    for o in ops:
        if (o["op"] not in _LEAD_LTI and o["op"] not in _LEAD_SKIP
                and o["op"] not in _LEAD_REJECT and o["op"] not in _LEAD_ANALYTIC):
            raise ValueError(f"lead_in: the {o['op']!r} op has no lead-in classification -- add it "
                             f"to _LEAD_LTI (it has an impulse response), _LEAD_SKIP (it has none), "
                             f"_LEAD_ANALYTIC (it has memory but no probeable impulse response, so "
                             f"state the extent) or _LEAD_REJECT (a lead-in changes what it means) "
                             f"in compose.py")
        why = _LEAD_REJECT.get(o["op"])
        if why is not None:
            raise ValueError(f"lead_in: the {o['op']!r} op cannot be rendered with a lead-in "
                             f"because {why}")
        for key, fix in _LEAD_RELATIVE.items():
            if o["op"] == key[0] and o.get(key[1]) is not None:
                raise ValueError(f"lead_in: {o['op']}({key[1]}=...) is relative to the record, "
                                 f"which a lead-in lengthens -- {fix}")
        if o["op"] == "filter" and o.get("kind") == "integrate":
            raise ValueError("lead_in: filter('integrate') is the running integral FROM THE "
                             "RECORD'S FIRST SAMPLE, and a lead-in moves that origin -- the "
                             "guard's own area would be delivered as an offset. Integrate "
                             "without a lead-in.")
        if o["op"] == "open_drain" and (o.get("second") is not None or o.get("others")):
            raise ValueError("lead_in: open_drain's other sinks are rendered on the record's grid "
                             "with their symbols stated per record, so a lead-in would change "
                             "their rate in the window (#110)")
        if o["op"] == "reflect" and o.get("td_ps") is None and o.get("td_samples") is None:
            raise ValueError("lead_in: reflect() without td_ps= or td_samples= takes its round "
                             "trip as td_frac=0.12 OF THE RECORD, which a lead-in lengthens -- "
                             "state the delay as td_ps= or td_samples=")
        if o["op"] == "resonant_reflect" and (o.get("td_ps") is None or o.get("f0_ghz") is None):
            raise ValueError("lead_in: resonant_reflect() without td_ps= and f0_ghz= takes its "
                             "delay and resonance as fractions of the record (td_frac=0.12, "
                             "f0_frac=0.25), which a lead-in lengthens -- state td_ps= and f0_ghz=")
        if o["op"] == "crosstalk" and o.get("kind", "fext") == "next":
            raise ValueError("lead_in: crosstalk(kind='next') delays the aggressor by td_frac, a "
                             "fraction of the record, which a lead-in lengthens")


def _lead_extent(ops, grid, seed, n, rel=LEAD_IN_REL):
    """MEASURE how many samples of history this chain needs (see `_lead_reach`)."""
    return _lead_reach(ops, grid, seed, n, rel)[0]


# The probe is the costly part of a lead-in plan (MEASURED: 40 ms of a 53 ms render of a 12 dB
# channel, because the probe doubles to 131 k samples and runs the channel at every length), and it
# depends only on the probed ops, the rate and the record length -- not on the seed or the source.
# A dataset renders one chain many times, so the answer is kept, keyed on a CONTENT hash of those
# inputs (arrays by their bytes, never by `repr`, which elides). Anything that cannot be hashed
# that way is simply not cached.
_REACH_CACHE = {}
_REACH_CACHE_MAX = 256


def _content_key(obj):
    import hashlib
    if isinstance(obj, dict):
        return ("d",) + tuple((str(k), _content_key(v)) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0])))
    if isinstance(obj, (list, tuple)):
        return ("l",) + tuple(_content_key(v) for v in obj)
    if isinstance(obj, np.ndarray):
        a = np.ascontiguousarray(obj)
        return ("a", a.dtype.str, a.shape, hashlib.sha1(a.tobytes()).hexdigest())
    if obj is None or isinstance(obj, (bool, int, float, complex, str, np.generic)):
        return ("s", type(obj).__name__, repr(obj))
    raise TypeError(type(obj).__name__)


def _lead_reach(ops, grid, seed, n, rel=LEAD_IN_REL):
    first_acq = next((i for i, o in enumerate(ops) if o["op"] == "acquire"), len(ops))
    todo = [o for o in ops[:first_acq] if o["op"] in _LEAD_LTI]
    try:
        key = _content_key([todo, None if grid is None else (grid.fs, getattr(grid, "baud", None),
                                                               DOMAIN.of(grid)), int(n), rel])
    except TypeError:
        return _lead_reach_measured(ops, grid, seed, n, rel)
    got = _REACH_CACHE.get(key)
    if got is None:
        got = _lead_reach_measured(ops, grid, seed, n, rel)
        if len(_REACH_CACHE) >= _REACH_CACHE_MAX:
            _REACH_CACHE.pop(next(iter(_REACH_CACHE)))
        _REACH_CACHE[key] = got
    return got


def _lead_reach_measured(ops, grid, seed, n, rel=LEAD_IN_REL):
    """MEASURE how many samples of history this chain needs, in samples.

    The chain's LTI ops are applied to a unit impulse at index 0 on a probe grid; the transform of
    that is the chain's combined response on the probe's rfft grid, which is exactly what
    `physics.response_extent` consumes -- so the doubling-until-it-fits logic, the shortest-arc
    support rule and the -100 dB threshold are the audited ones, not a second estimator.

    The impulse goes at index 0 deliberately. Placed anywhere else, a causal response fills the
    buffer from the impulse to the end, the longest quiet run is the part BEFORE it, and
    `response_extent`'s "does it fit in half the probe" test passes at every probe length while
    reporting half of it -- measured 2048 / 4096 / 8192 / 21025 for one lossy channel at probe
    lengths 4096 / 8192 / 16384 / 65536, against 21025 from every probe length with the impulse at 0.

    Returns ``(extent, pre)``: the response's whole extent, and how far it reaches FORWARD -- its
    pre-cursor, in samples, which is what the guard AFTER the record has to cover. A causal chain
    has none. Only the ops before the first `acquire` are probed: they run on the synthesis grid
    the guard is measured on, and the ones after it run on the stored record."""
    import dataclasses
    first_acq = next((i for i, o in enumerate(ops) if o["op"] == "acquire"), len(ops))
    todo = [o for o in ops[:first_acq] if o["op"] in _LEAD_LTI]
    if not todo:
        return 0, 0
    st = Streams(int(seed))

    def make_H(nfft):
        nfft = int(nfft)
        d = np.zeros(nfft); d[0] = 1.0
        g = None if grid is None else dataclasses.replace(grid, n=nfft, segments=None)
        for i, o in enumerate(todo):
            if o["op"] == "probe" and (o.get("noise_rms") or o.get("overload_range") is not None):
                # noise is not a response, and overload recovery is nonlinear/stateful (a unit
                # impulse never approaches the overload range, so it would probe as a no-op
                # rather than the op's real behaviour) -- strip both before measuring the
                # impulse response, the same reason `noise_rms` is already stripped here.
                o = {k: v for k, v in o.items() if k not in ("noise_rms", "overload_range")}
            d = _EXEC[o["op"]](d, o, st, g, i)
        return np.fft.rfft(d)

    cap = int(min(P.PROBE_MAX, max(4 * n, 4 * P.PROBE_N0)))
    with P.zero_edges():          # an impulse at index 0 is not a step down from a held level
        extent, lag_min = P._response_arc(make_H, rel=rel, n0=min(P.PROBE_N0, max(8, n)),
                                          probe_max=cap, warn=False)
    return int(extent), int(max(0, -lag_min))


def _lead_source_reach(src, n, n_ui):
    """The source's OWN settling reach in samples: `LEAD_SOURCE_TR` times its rise time, with the
    same clamp `physics.resolve_rise_time` applies (warn=False -- the render itself warns about a
    clamped rise time; the sizer must not warn a second time for the same recipe)."""
    tr, _ = P.resolve_rise_time(float(src.get("tr_frac", 0.15)), n / n_ui, warn=False)
    return int(np.ceil(LEAD_SOURCE_TR * float(tr)))


# ------------------------------------------------- what the source was doing before the record
# A lead-in is only as good as the history it renders, and two things about that history decide
# whether the delivered record is a window on a RUNNING link.
#
# 1. THE SYMBOLS THE WINDOW HOLDS DO NOT CHANGE. The window is rendered from exactly the symbols
#    the same recipe sends without a lead-in, and the guard holds the symbols that PRECEDED them in
#    the same sequence: for a periodic pattern whose record holds a whole period, the window's own
#    cyclic continuation (which IS the preceding symbols); for a shift-register pattern longer than
#    the record, the generator run from `lead_ui` symbols earlier (`phase=`, a matrix power, so a
#    PRBS31 costs nothing). Either is checked against the window before it is used. So
#    `ground_truth()`, an event's symbol anchor and a bit-error count against `carrier_symbols`
#    all mean what they meant. Only a pattern with no recoverable history (a rejection-sampled
#    PAM-N, a line code) falls back to the window's own cyclic continuation -- the right symbol
#    statistics, but not the preceding symbols -- and `LeadPlan.history` says which.
#    (Before 0.49 a carrier's lead-in extended the pattern FORWARD, so the window held different
#    symbols from the record without one, and `ground_truth()` disagreed with it.)
#
# 2. THE LINE STARTS AT THE PATTERN'S DC LEVEL. Every stage holds its input's first sample as the
#    history before it (#100), and a guard opening on a symbol is a line that sat at a rail for
#    ever and then started. A channel's sqrt(f) loss has an ALGEBRAIC tail -- MEASURED on 12 dB at
#    8 GHz: 1 % of a step still to come at 30 ns, 0.3 % at 100 ns, 0.09 % at 300 ns -- so that
#    rail-to-mean step is still settling long after any affordable guard, and only the DC content
#    rides the tail. So the guard OPENS at the pattern's mean level: the DC a running link has,
#    which each stage's held history then carries forward by its own DC gain.
#    MEASURED on that channel (16 GBd PRBS7, first 4 periods against the last 4, mV on 0.8 V):
#
#        history before the record      starting at a rail    starting at the DC level
#        none                              430                     48
#        1 period   (8 ns)                  12.3                    2.7
#        4 periods (32 ns)                   3.7                    0.02
#        8 periods (64 ns)                   2.1                    0.01
#
#    The DC level is set on the source's SAMPLES, not its symbols -- a DC symbol would be an edge
#    the source then shapes into the history -- over one quantum (a UI, or the few UI that keep
#    samples-per-UI exact) added AHEAD of the history the guard was sized for. Every deviation
#    from the true history is then confined to before the sized history, which the measured
#    guard covers by construction, and a guard sized to exactly a stage's reach still holds all
#    of it. The guard's END gets the same treatment, because a zero-phase stage holds the
#    record's last sample as the line's future just as every stage holds its first as the past.
#    Both are discarded with the guard.
_DATA_KINDS = ("nrz", "pam4")


def _is_data_carrier(src):
    k = str(src.get("kind"))
    return src["op"] == "carrier" and (k in _DATA_KINDS or re.fullmatch(r"pam\d+", k) is not None)


def _pattern_period(kind, pattern):
    """The symbol period of a carrier's pattern, or None when it has none this module can state.
    Every use is checked against the generated symbols, so a wrong entry costs a fallback, not a
    wrong record."""
    kind, pattern = str(kind), str(pattern)
    if kind == "nrz":
        if pattern in ("legacy", "prbs7"):
            return 127
        if pattern == "clock":
            return 2
        order = P.NRZ_PRBS_PATTERNS.get(pattern)
        return None if order is None else (1 << order) - 1
    if kind == "pam4":
        return {"legacy": 127 * 511, "prbs13q": 8191, "prbs31q": (1 << 31) - 1}.get(pattern)
    if pattern == "clock":
        return 2
    return None


# The patterns whose generator honours `phase=` (an LFSR, advanced by a matrix power), so the
# symbols before the record can be generated even when the record is shorter than the period.
def _phaseable(kind, pattern):
    kind, pattern = str(kind), str(pattern)
    if kind == "nrz":
        return pattern in ("legacy", "prbs7") or pattern in P.NRZ_PRBS_PATTERNS
    return kind == "pam4" and pattern == "legacy"


def _carrier_pattern(src):
    kind = src["kind"]
    return src.get("pattern", "uniform" if re.fullmatch(r"pam\d+", str(kind)) and kind != "pam4"
                   else "legacy")


def _history_known(src, n_ui):
    """Whether the symbols before the record can be RECOVERED for this carrier -- decided from the
    pattern, without generating it (the default asks this on every render and every recipe).
    `_lead_history` still checks what it generates against the window."""
    if not _is_data_carrier(src):
        return False
    kind, pattern = src["kind"], _carrier_pattern(src)
    per = _pattern_period(kind, pattern)
    return per is not None and (per <= n_ui or _phaseable(kind, pattern))


# A pattern's DC level over a whole period does not depend on the seed (which is its phase).
_DC_CACHE = {}


def _pattern_dc(kind, pattern, per, seed):
    key = (str(kind), str(pattern))
    dc = _DC_CACHE.get(key)
    if dc is None:
        order = P.NRZ_PRBS_PATTERNS.get(str(pattern)) if kind == "nrz" else None
        if kind == "nrz" and (pattern in ("legacy", "prbs7") or order is not None):
            dc = 1.0 / per         # a maximal LFSR: 2**(N-1) ones against 2**(N-1) - 1 zeros
        elif per <= (1 << 20):
            dc = float(np.asarray(P.carrier_symbols(kind, per, seed, pattern)).mean())
        else:
            return None
        _DC_CACHE[key] = dc
    return dc


def _lead_history(src, n_ui, lead_ui, tail_ui):
    """``(symbols, how, dc)`` for a lead-in render of the source op `src`: the symbols to render
    over ``lead_ui + n_ui + tail_ui`` UI, of which ``[lead_ui : lead_ui + n_ui]`` are EXACTLY the
    symbols the record holds without a lead-in; `how` is ``'true'`` when the guard holds the
    symbols that really preceded them and ``'wrapped'`` when it holds the window's own cyclic
    continuation; `dc` is the pattern's DC level, which `_run` sets on the guard's outermost
    samples (`LeadPlan.pad`). See the block above."""
    j = np.arange(-int(lead_ui), int(n_ui) + int(tail_ui))
    if src["op"] != "carrier":
        # an explicit stream repeats by definition, so its own continuation IS its history
        win = np.asarray(_source_symbols(src), float)
        ext, how, dc = win[j % n_ui], "true", float(win.mean())
    else:
        kind, seed = src["kind"], src.get("seed", 1)
        pattern = _carrier_pattern(src)
        win = np.asarray(P.carrier_symbols(kind, n_ui, seed, pattern), float)
        per = _pattern_period(kind, pattern)
        if per is not None and per <= n_ui and np.array_equal(win[per:], win[:n_ui - per]):
            ext, how, dc = win[j % per], "true", float(win[:per].mean())
        else:
            ext = None
            if per is not None and _phaseable(kind, pattern):
                gen = np.asarray(P.carrier_symbols(kind, len(j), seed, pattern,
                                                   phase=(-int(lead_ui)) % per), float)
                if np.array_equal(gen[lead_ui:lead_ui + n_ui], win):
                    ext, how = gen, "true"
                    dc = _pattern_dc(kind, pattern, per, seed)
                    if dc is None:
                        dc = float(gen.mean())
            if ext is None:
                ext, how, dc = win[j % n_ui], "wrapped", float(win.mean())
    return np.array(ext, float), how, dc


def _scaled_jitter(src, n_ui, n_ui_ext, ui0=0):
    """The source's jitter spec for the extended render. `f_pj` is in cycles PER RECORD, so it is
    scaled with the record to keep the same physical frequency, and its phase is counted from the
    window's first UI (`ui0`, the lead-in in UI); the other terms are per edge."""
    j = src.get("jitter")
    if not j or not j.get("pj"):
        return j
    j = dict(j)
    j["f_pj"] = float(j.get("f_pj", 5.0)) * n_ui_ext / n_ui
    j["ui0"] = float(j.get("ui0", 0.0)) + ui0
    return j


def _lead_quantum(req, p_quantum):
    """Round a requested guard UP to a whole number of UI (a multiple of `p_quantum` samples)."""
    req = int(max(0, req))
    if req == 0:
        return 0, 0
    k = -(-req // int(p_quantum))                       # ceil
    return k * int(p_quantum), k


def _lead_smooth_tail(n, lead, kt, p_quantum, tries=64):
    """The smallest tail (in quanta, at least `kt`) that makes the extended render a 5-smooth
    length, or `kt` when none is near. The guard is ours to size, the record is not: a stage that
    transforms at the render's own length (`probe_loading`, a brickwall scope) is several times
    slower at a length with a large prime factor, and a guard of whole UI added to a friendly
    record is rarely friendly itself. A few more samples of tail are free by comparison."""
    q = int(p_quantum)
    n_ext = lead + n + kt * q
    c = n_ext
    for _ in range(tries):
        c = P.next_smooth_length(c)
        if c > n_ext + max(n_ext // 16, q):        # never more than ~6 % for a friendly length
            break
        if (c - lead - n) % q == 0:
            return (c - lead - n) // q
        c += 1
    return kt


def _lead_size(spec, ops, grid, seed, n, p_quantum, measured=None, floor=0, warn=True):
    """Resolve a lead-in spec to ``(samples, k_ui_multiples, measured_or_None)``.

    ``None``/``False``/``0`` -> off. ``True``/``'auto'`` -> the measured chain extent, CAPPED at
    one record: a response still above 1e-5 of its peak a whole record later is one whose level
    THERE bounds what the cap leaves behind, and past that cap each further doubling of the render
    buys less than the last. An explicit integer is honoured as given (the caller has said so),
    rounded up to a whole UI."""
    if spec is None or spec is False or spec == 0:
        return 0, 0, measured
    if spec is True or spec == "auto":
        if measured is None:
            measured = _lead_extent(ops, grid, seed, n)
        req = max(measured, int(floor))          # the source's own settling, which no probe sees
        if req > n:
            if not warn:          # the default mode, or the tail of a lead-in that already warned
                return _lead_quantum(n, p_quantum) + (measured,)
            warnings.warn(
                f"lead_in='auto': the chain's measured impulse-response extent is {req} samples, "
                f"longer than the {n}-sample record; capping the lead-in at one record. The "
                f"response is at or below {LEAD_IN_REL:g} of its peak past that point, which "
                f"bounds the residual; pass lead_in={req} to render it in full.",
                RuntimeWarning, stacklevel=3)
            req = n
    else:
        req = int(spec)
        if req < 0:
            raise ValueError("lead_in must be a non-negative number of samples, True/'auto', or None")
    L, k = _lead_quantum(req, p_quantum)
    return L, k, measured


# the ops that store the record at another rate or length: what `_stored_rate` walks
_RESTORES = ("acquire", "digitize", "sample_clock", "downconvert")


def _stored_rate(ops, fs, n, peak_ok=False):
    """``(fs, n)`` of the record after `ops`, starting from a grid of `fs` and `n`: the ops
    that store at their own rate, resample or shorten the record, walked in order. `peak_ok`
    lets a peak-hold acquisition through as the rate of its (min, max) pairs, which is what an
    event's sample index needs; a timebase for a measurement it is not."""
    for op in ops:
        name = op["op"]
        if name == "acquire":
            prof = op.get("profile", {})
            fs, n = float(prof["sample_rate_hz"]), int(prof["record_length"])
            dec = prof.get("decimation") or {}
            if dec.get("depth"):
                if dec.get("mode", "sample") == "peak_hold" and not peak_ok:
                    raise ValueError(
                        "stored_grid: acquire(decimation=peak_hold) returns a (2, depth) "
                        "min/max record, not a waveform on a timebase, so there is no grid "
                        "for it. Measure the two channels yourself.")
                depth = int(dec["depth"])
                fs, n = fs * depth / n, depth
        elif name == "digitize" and op.get("n_out"):
            n_out = int(op["n_out"])                  # a genuine resample_poly
            fs, n = fs * n_out / n, n_out
        elif name == "sample_clock" and op.get("n_out"):
            n = int(op["n_out"])                      # a TRUNCATION, not a resample
        elif name == "downconvert" and op.get("fs_out_hz"):
            step = int(round(fs / float(op["fs_out_hz"])))   # keeps every step-th sample
            fs, n = float(op["fs_out_hz"]), len(range(0, n, step))
        elif name == "trigger":
            n = TRIG.record_length(op, fs)                # the window(s), at the rate it is on
    return fs, n


# The ops that are stated in Hz or seconds, or render a sub-chain beside the record, and so run
# on the grid the record is on NOW (`_grid_now`) rather than the one the chain started on. The
# general stages and the I/Q impairments; the named link and instrument ops are placed before
# an acquisition and keep the synthesis grid.
_RATE_NOW = RF.RATE_AWARE + ("filter", "law", "delay", "gate", "gain", "offset", "combine",
                             "resonator")
# ... of which these, on an optical field, are handed the carrier it is an envelope about
_CARRIER_NOW = DOMAIN.READS_CARRIER + ("combine",)
# ... and the channel ops that, on an ENVELOPE, are read about its centre frequency
_CENTRE_NOW = ("lossy", "sparam")


def _grid_now(ops, grid, x, dom, fc):
    """The grid describing the record `x` after `ops`: its rate and length as they are at that
    point, not as the chain started, in the domain and about the centre (`dom`, `fc`) the
    chain has reached there."""
    if grid is None:
        raise ValueError("upconvert/downconvert need a sample rate: Signal(grid=Grid(fs=...))")
    fs, n = _stored_rate(ops, float(grid.fs), int(grid.n))
    if fs == grid.fs:
        fs = grid.fs                         # untouched: the number the chain was given
    import dataclasses
    return dataclasses.replace(grid, fs=fs, n=n if x is None else len(x), domain=dom,
                               fc_hz=fc if dom == DOMAIN.IQ else None)


class _WindowedRNG:
    """A role's generator inside a lead-in render, so the WINDOW's randomness is the record's own.

    A lead-in render is longer, and a per-sample draw over it would otherwise hand the window a
    different slice of the role's stream than the same record without history -- and the guard's
    length is measured from the channel, so turning a channel knob would re-roll every noise
    realization with it, and a contrastive pair would no longer differ in one factor. So a draw
    whose last axis is the extended record's length is assembled from three streams: the guard
    before the window from one derived for it, the WINDOW from the role's own stream (consuming
    exactly what the record without history consumes), and the guard after from another derived
    one. Location and scale arrays of that length are cut the same way. White per-sample noise in
    the window is therefore identical to the record without history, bit for bit. Any other draw
    (per-edge jitter, a handful of core offsets, a stored record after `acquire`) goes to the
    role's stream unchanged."""

    _SIZE_AT = {"normal": 2, "standard_normal": 0, "uniform": 2, "integers": 2, "random": 0,
                "exponential": 1, "standard_t": 1}

    def __init__(self, main, lead, n, tail):
        self._main, self._lead, self._n, self._tail = main, int(lead), int(n), int(tail)
        self._N = self._lead + self._n + self._tail
        self._side = {}

    def _derived(self, k):
        g = self._side.get(k)
        if g is None:
            ss = self._main.bit_generator.seed_seq
            g = np.random.default_rng(np.random.SeedSequence(
                entropy=ss.entropy, spawn_key=tuple(ss.spawn_key) + (0x4C454144, k)))
            self._side[k] = g
        return g

    def __getattr__(self, attr):
        f = getattr(self._main, attr)
        at = self._SIZE_AT.get(attr)
        if at is None:
            return f

        def draw(*args, **kw):
            args = list(args)
            size = kw["size"] if "size" in kw else (args[at] if len(args) > at else None)
            shape = ((int(size),) if isinstance(size, (int, np.integer))
                     else tuple(size) if size is not None else ())
            if not shape or shape[-1] != self._N:
                return f(*args, **kw)
            parts = []
            for gen, a, b in ((self._derived(0), 0, self._lead),
                              (self._main, self._lead, self._lead + self._n),
                              (self._derived(1), self._lead + self._n, self._N)):
                if b == a:
                    continue
                cut = [v[..., a:b] if isinstance(v, np.ndarray) and v.ndim
                       and v.shape[-1] == self._N else v for v in args]
                kcut = {k: (v[..., a:b] if isinstance(v, np.ndarray) and v.ndim
                            and v.shape[-1] == self._N else v) for k, v in kw.items()}
                sub = shape[:-1] + (b - a,)
                if "size" in kcut or len(cut) <= at:
                    kcut["size"] = sub
                else:
                    cut[at] = sub
                parts.append(getattr(gen, attr)(*cut, **kcut))
            return np.concatenate(parts, axis=-1)
        return draw


class _WindowedStreams:
    """The render's `Streams`, handing out `_WindowedRNG`s; everything else passes through."""

    def __init__(self, st, plan):
        self._st, self._plan, self._made = st, plan, {}

    def role(self, name):
        g = self._made.get(name)
        if g is None:
            p = self._plan
            g = self._made[name] = _WindowedRNG(self._st.role(name), p.lead, p.n, p.tail)
        return g

    def __getattr__(self, attr):
        return getattr(self._st, attr)


@dataclass
class LeadPlan:
    """What a lead-in render will do, resolved and reportable BEFORE it is rendered: the guard
    lengths in samples and UI, the measured extent they came from, the extended geometry, and the
    op list and grid the extended render uses. `Signal.lead_plan()` returns it."""
    lead: int
    tail: int
    lead_ui: int
    tail_ui: int
    measured: object
    floor: int
    n: int
    n_ui: int
    n_ext: int
    quantum: int
    ops: list
    grid: object
    # 'true' when the guard holds the symbols that really preceded the window, 'wrapped' when it
    # holds the window's own cyclic continuation (see `_lead_history`), None for a source that is
    # not a symbol stream
    history: object = None
    dc: object = None                  # the level the guard opens on: the pattern's mean
    pad: int = 0                       # samples at each end of the guard held at `dc`

    @property
    def window(self):
        return slice(self.lead, self.lead + self.n)

    def summary(self):
        return (f"lead {self.lead} + record {self.n} + tail {self.tail} = {self.n_ext} samples "
                f"({self.n_ext / self.n:.3f}x the render), guard measured "
                f"{'n/a' if self.measured is None else self.measured} samples against the "
                f"source's own {self.floor}-sample settling, quantised to {self.quantum} (1 UI)"
                + ("" if self.history is None else f"; {self.history} symbol history"))


def _stated(params):
    """An op's parameters without its annotations (`_unit`, `_prov`)."""
    return {k: v for k, v in params.items() if not k.startswith("_")}


# --------------------------------------------------------------- the Signal builder
@dataclass
class Signal:
    seed: int = 0
    grid: Optional[Grid] = None
    ops: list = field(default_factory=list)
    # A RENDERED-AND-DISCARDED LEAD-IN (see `with_lead_in` and the block above `LEAD_IN_REL`).
    # RUNNING (the default) = measure one whenever this chain can take one, else render as before.
    # True/"auto" = require one (raise, with the reason, when the chain cannot take one). An integer
    # = that many samples. None/0/False = off: the record is the link switching on at sample 0,
    # byte-identical to a pre-0.49 render. `lead_out` is the guard after the record: by default
    # as far as the chain reaches FORWARD (a zero-phase stage's pre-cursor, the source's own edge
    # shaping), and nothing more for a causal chain.
    lead_in: object = RUNNING
    lead_out: object = None
    # ``(record, chain name)`` for a chain handed out by `Channels.signal(name)`: it renders
    # as that channel does inside its record -- the record's seed and the chain's namespace --
    # and its recipe is the record's.
    within: object = field(default=None, repr=False, compare=False)

    def copy(self):
        """An independent Signal with the same seed, grid and ops: the way to BRANCH a chain.

        A builder method appends to the Signal it is called on and returns that same Signal,
        so `base.lossy(...)` followed by `base.rx_noise(...)` is ONE chain holding both ops,
        not two variants. Branch from a copy:

            base = Signal(seed=1, grid=g).carrier("nrz", n_ui=1024)
            short = base.copy().lossy(loss_db=3, loss_at_ghz=8)
            long = base.copy().lossy(loss_db=12, loss_at_ghz=8)       # base still has one op

        The copy renders and digests exactly as the original does at the moment of copying
        (same recipe, same samples, toleranced parts as drawn), and nothing done to either
        afterwards reaches the other."""
        import copy as _copy
        return dataclasses.replace(self, ops=_copy.deepcopy(self.ops))

    def _streams(self, collect=False):
        """The streams this chain draws from when none are handed in."""
        if self.within is None:
            return Streams(self.seed)
        rec, name = self.within
        return CH._Render(rec, None, collect).view(name)

    def _alone(self, what, instead):
        if self.within is not None:
            rec, name = self.within
            raise ValueError(
                f"{what}: this Signal is channel {name!r} of a several-channel record, and "
                f"renders under that record's seed and names. {instead}")

    def _add(self, op, /, **params):
        """Append one op, rejecting a parameter this op does not read.

        An op takes its parameters as a dict, so an invented or misspelled name would otherwise
        be accepted and do nothing: the record renders, the digest is stable, and it is not the
        record that was asked for.

        A recipe op is FLAT -- `{"op": ..., <parameters>, "_prov": {...}}` -- so the namespace is
        shared and the rule is: `op` is reserved, anything beginning with an underscore is
        annotation, and everything else is a parameter this op has to read.
        """
        if "op" in params:
            raise TypeError(f"op {op!r} does not take 'op': that key is the op's own name in "
                            f"the recipe, and the builder writes it.")
        params = SUB.flatten(op, params, self)                   # a sub-chain -> data
        new = TOL.resolve(len(self.ops), {"op": op, **params}, self.seed)   # a tolerance -> its number
        OPKEYS.check(op, new)
        if not self.ops:                              # the source: a grid that did not state
            self.grid = DOMAIN.follow(self.grid, new)     # its domain takes the source's
        DOMAIN.trace(self.ops + [new], self.grid)     # refuse the wrong domain where it is written
        TRIG.check_chain(self.ops + [new])
        self.ops.append(new); return self

    def _drawn(self, params):
        """`params` with any toleranced value drawn, as `_add` will draw it for the op about to
        be added -- for a builder that checks a design, which needs the unit's number."""
        return TOL.resolve(len(self.ops), params, self.seed)

    def _rate_at(self, i):
        """The sample rate the record is at when op `i` runs: the grid's, unless an op before
        it stored or decimated the record (`acquire`, `downconvert(fs_out_hz=)`)."""
        return _stored_rate(self.ops[:i], self.grid.fs, int(self.grid.n))[0]

    def unit(self, seed):
        """The same design as ANOTHER UNIT: every toleranced parameter (`ws.tol`, `ws.corners`)
        drawn again under `seed`, everything else -- ops, seed, noise -- the same. Returns a
        Signal, so the new unit's values are in its recipe. See `wfmsynth.tolerance`.

        A `{"from": recipe}` sub-chain is a pinned record and stays pinned: `unit()` does not
        move its toleranced parts, and `roles()` does not list them."""
        self._alone("unit()", "Another unit is another record: rec.unit(seed).signal(<name>).")
        return TOL.as_unit(self, seed)

    def held(self, hold):
        """The same record with a FAMILY of unit-to-unit variation fixed -- one arm of an
        ablation by cause -- and every other part, the seed and the noise unchanged:

            sig.held("unit/termination")                  # at its nominal
            sig.held({"unit/line": "nominal", "unit/2/*": 7, "unit/process": "typ"})

        A name is a role as `roles()` prints it, or a pattern over them (`unit/*` is every
        part). A hold is "nominal", a corner's name (a corner set has no nominal), or a seed:
        the draw that seed gives, the SAME for every unit. Each held part's `_unit` entry says
        what it is held at, so the record describes itself; `unit(seed)` and
        `contrast("unit/*")` move every other part and leave the held ones. A name that covers
        no unit part is refused. See `wfmsynth.tolerance`."""
        self._alone("held()", "Hold through the record: rec.held(...).")
        new = TOL.hold_chains({None: self.ops}, hold, "held()")[None]
        return TOL.recalibrated(dataclasses.replace(self, ops=new))

    def calibrated(self):
        """The unit with every `ws.select(...)` setting CHOSEN on its own channel: each
        combination of options rendered under this record's seed (so every option sees the same
        noise), the named merit measured off it, and one kept by the stated rule -- the best, or
        one drawn per unit among those within `frac` of the best. The op then holds the chosen
        number, and its `_selected` entry says what it was chosen from and every option's merit,
        so a reader can tell the setting was selected, not drawn. `unit()` and `held()` choose
        again on the new channel; a replayed recipe chooses nothing. See `wfmsynth.tolerance`."""
        self._alone("calibrated()", "Calibrate the Signal before it joins the record.")
        return TOL.calibrate(self)

    def use(self, name):
        """The chain called `name` in the several-channel record this chain belongs to
        (`ws.Channels`), at this point: as the first op it IS that chain's waveform (a shared
        bit stream, another channel); after a source it is that chain's ops APPLIED here (a
        shared timing source, a shared supply). Its randomness is drawn under ITS name, not
        this channel's, so every channel that uses it sees the same realisation."""
        return self._add("use", name=name)

    def annotate(self, **prov):
        """Attach provenance metadata (e.g. ``stage="channel", node="TP2"``) to the most
        recently added op. Stored under a reserved ``_prov`` key that executors ignore, so it
        round-trips in the recipe but leaves the samples bit-identical. This is the hook the
        higher-level authoring layer uses to tag where/what an op is without touching physics."""
        if not self.ops:
            raise ValueError("annotate() called before any op was added")
        self.ops[-1].setdefault("_prov", {}).update(prov)
        return self

    def symbols(self, symbols, **params):
        """First op: a carrier built from an ARBITRARY per-UI symbol sequence (e.g. a coded /
        scrambled stream from wfmsynth.coding). params: n, tr_frac, causal, jitter.

        SYMBOLS-AS-DATA: the sequence is embedded in the recipe, so the record is reproducible
        with no generator code at all. That is the fallback that always works, and the cost is one
        number per symbol in the JSON. `pattern()` is the same op with a NAME attached."""
        # `list(...)` and not a float cast: every recipe this op has ever produced recorded the
        # caller's own numbers, and coercing them would move the content address of all of them.
        return self._add("symbols", symbols=list(symbols), **params)

    def pattern(self, name, length, tr_frac=None, causal=None, jitter=None, n=None,
                embed=False, **pattern_kw):
        """First op: a carrier built from a NAMED pattern out of the registry
        (`wfmsynth.patterns`) -- the reproducible route for a standard test sequence.

            Signal(...).pattern("prbs13", length=8191, seed=9)
            Signal(...).pattern("lfsr", length=1023, taps=[10, 7])      # any polynomial

        The recipe records the NAME **and** the RESOLVED PARAMETERS (the polynomial, the block, the
        seed, the length), so the JSON is readable by a person and replayable by a consumer who has
        this library but not the registry entry. `embed=True` additionally writes the resolved
        symbols into the recipe, which makes it replayable with no generator code at all -- use it
        when handing a record to someone who will never have the entry.

        `length` is the symbol count. `tr_frac`/`causal`/`jitter`/`n` are the carrier's, and every
        other keyword goes to the PATTERN's generator (`seed=`, `taps=`, `phase=`, ...). The split
        is by name and it is deliberate: the two sets end up in different places in the JSON, one
        describing the sequence and one describing the waveform built from it.

        This is the `symbols` op, not a new one -- which is why it is already a `source` for
        stage-kind homing and already classified for the lead-in. A named pattern and a literal
        symbol list are the same physics (`physics.from_symbols`); they differ only in how the
        recipe says where the symbols came from.
        """
        from . import patterns as PAT
        block = PAT.describe(name, length=length, **pattern_kw)
        params = {}
        if embed:
            params["symbols"] = [float(v) for v in PAT.replay(block)]
        # Only what the caller passed: a restated default would move this recipe's content address
        # the day that default changed.
        for key, val in (("tr_frac", tr_frac), ("causal", causal), ("jitter", jitter), ("n", n)):
            if val is not None:
                params[key] = val
        return self._add("symbols", pattern=block, **params)

    def coded(self, scheme, **params):
        """First op: a carrier built from a LINE-CODED / SCRAMBLED bit stream
        (`wfmsynth.coding`) — the composable form of `bits -> [code] -> symbols`.

            Signal(...).coded("64b66b", prbs=13, n_bits=1 << 15)      # IEEE 802.3 Clause 49
            Signal(...).coded("128b130b", prbs=31, n_bits=1 << 15)    # PCI Express Rev 4.0
            Signal(...).coded("8b10b", bits=[...])

        `scheme` is a key of `coding.SCHEMES`. The payload is `bits=[...]` (a literal list, so the
        record replays with nothing installed) or `prbs=<order>` with `n_bits=<count>` (the compact
        route for the long payloads a scrambler is measured on, with `prbs_seed=` / `prbs_phase=`
        for the starting position). The code's own knobs go straight through: a scrambler's
        `poly=`/`seed=`, 128b/130b's `sync=`, 128b/132b's `header=`, 8b/10b's `rd=`/`lsb_first=`,
        `dc_balanced`'s `block=`, plus `levels=(lo, hi)` for the symbol mapping.
        `tr_frac`/`causal`/`jitter`/`n` are the carrier's, as on `symbols`.

        WHY A SOURCE AND NOT A STAGE: every other op transforms samples and a line code transforms
        bits, so nothing mid-chain can express one. Recording it here is what makes the scheme, the
        polynomial and the seed part of the recipe — and therefore part of the content digest, so
        two records scrambled from different seeds no longer share an address.

        The standard's defaults live in `wfmsynth.coding`, never here: only what the caller passed
        is recorded, so the day a default is corrected every record moves with it."""
        return self._add("coded", scheme=scheme, **params)

    def capture(self, path=None, values=None, fs_hz=None, n=None, resample=False, embed=False,
                format=None, fc_hz=None, **layout):
        """First op: import a REAL capture from disk (or literal samples) as the start of a
        chain, so it can take the same later ops a synthesized carrier takes --
        `lossy`/`probe`/`events`/`scope`, anything downstream of a source.

            Signal(seed=1).capture(path="scope.npy")                       # read at render time
            Signal(seed=1).capture(values=[...], fs_hz=1e9)                # embedded, no file
            Signal(seed=1).capture(path="scope.npy", embed=True)           # read now, then embed

        `path=` (``.npy`` / ``.npz`` with a ``'values'`` array / a two-column ``.csv``) is read
        each time the chain renders, and the recipe records the path plus a sha256 DIGEST OVER
        THE SAMPLE VALUES (not the file's bytes -- the same numbers re-saved through a
        different codec or dtype still match). A file that no longer matches that digest is a
        named error at replay time; a missing file is a named error, not zeros.

        `values=[...]` is the always-replayable route -- literal samples embedded in the
        recipe, the same trade `symbols()` makes for a synthesized source. `embed=True` reads
        a `path=` capture NOW and stores its values inline instead of the path, for a record
        that must not depend on the file still being there later.

        `fs_hz` is provenance (and what `resample=True` resamples FROM); it does not change
        the array length on its own, and by itself it does NOT make a downstream Hz-denominated
        knob (`lossy(loss_at_ghz=...)`, `probe(bw_hz=...)`) mean anything real -- those read
        `grid.fs`. Pass a `grid=Grid(fs=..., n=...)` matching the file's own rate; `fs_hz=` with
        no such `Grid` warns, since nothing downstream then has a real rate to interpret against.
        If the loaded length does not match the Grid's `n` (or an explicit `n=`), that is a
        named error unless `resample=True` is passed -- silently truncating or padding a
        captured record is exactly the failure mode `sample_clock`'s `n_out` warning exists to
        prevent, and a capture gets the same refusal instead.

        I/Q: on a `Grid(domain="iq", fc_hz=...)` the same call starts a COMPLEX BASEBAND chain
        -- `values=<complex array>` (recorded as ``[[re, im], ...]``), a complex ``.npy`` /
        ``.npz``, or a three-column ``.csv`` (time, I, Q). Complex samples offered to a real
        record are refused by name; nothing takes the real part for you. On a
        `Grid(domain="optical")` complex samples are an OPTICAL FIELD instead (one rendered
        elsewhere, or by a chain that ended before `photodetect`), and the field ops follow.

        An I/Q RECORDING in an exchange format is read with `format=`:

            capture(path="rec.iq", format="iq_interleaved", dtype="int16", fs_hz=250e6, fc_hz=1e9)
            capture(path="rec", format="sigmf")     # rate, centre and annotations from the metadata
            capture(path="rec.csv", format="csv", columns=("I", "Q"))
            capture(path="rec.mat", format="mat", variable="x")

        `ws.read_iq(path, format=...)` is the same call on a grid taken from the file, and is
        the one-line route. The layout parameters (`dtype`, `byteorder`, `scale`, `columns`,
        `variable`, `check`), the byte-order check and what a SigMF annotation becomes are in
        `wfmsynth/iqfile.py`. `fc_hz` states the file's centre frequency and must be the
        grid's. The digest and `embed=True` behave exactly as above; a file's annotations are
        copied into the recipe and come back from `realize()` as events."""
        from . import capture as CAP
        # a grid that did not state its domain takes the file's: complex samples make the
        # record complex baseband, centred where the file says it is
        follows = (self.grid is not None and not self.grid.domain_stated and not self.ops)
        if format is not None or fc_hz is not None or layout:
            from . import iqfile as IQF
            if path is None or values is not None or format is None:
                raise ValueError(
                    "capture: format=, fc_hz= and the layout parameters "
                    f"({', '.join(IQF._LAYOUT)}) describe an I/Q FILE: pass path= with "
                    "format= (one of " + ", ".join(IQF.FORMATS) + "), and not values=.")
            params = IQF.capture_params(self.grid, path, format, fs_hz=fs_hz, fc_hz=fc_hz,
                                        embed=embed, **layout)
            if follows:
                self.grid = dataclasses.replace(self.grid, domain=DOMAIN.IQ,
                                                fc_hz=params.get("fc_hz"))
            if n is not None:
                params["n"] = n
            if resample:
                params["resample"] = True
            return self._add("capture", **params)
        if follows:
            self.grid = DOMAIN.follow(self.grid, {"op": "capture", "path": path} if values is None
                                      else {"op": "capture", "values": [[0, 0]]
                                            if np.iscomplexobj(np.asarray(values)) else [0]})
        dom = DOMAIN.of(self.grid)
        if values is not None:
            params = {"values": CAP.encode(values, dom)}
            if fs_hz is not None:
                params["fs_hz"] = fs_hz
            if n is not None:
                params["n"] = n
            if resample:
                params["resample"] = True
            return self._add("capture", **params)
        if path is None:
            raise ValueError("capture needs path=... or values=[...]")
        if embed:
            y = CAP.load_values(path, dom)
            params = {"values": CAP.encode(y, dom), "sha256": CAP.digest(y)}
        else:
            params = {"path": str(path), "sha256": CAP.digest(CAP.load_values(path, dom))}
        if fs_hz is not None:
            params["fs_hz"] = fs_hz
        if n is not None:
            params["n"] = n
        if resample:
            params["resample"] = True
        return self._add("capture", **params)

    def iq(self, constellation=None, **params):
        """First op of a COMPLEX BASEBAND chain: symbols on a constellation, pulse-shaped.
        Needs `Grid(fs=..., baud=..., n=...)`; the record is I/Q because this is its source,
        so the grid need not say `domain="iq"` (one that says `domain="real"` is refused).
        `fc_hz=` on the grid states the centre frequency, for `upconvert` and for files.

            Signal(seed=1, grid=g).iq("qpsk", prbs=9)             # PRBS bits, fills the record
            Signal(seed=1, grid=g).iq("qam16", bits=[...])        # your bits
            Signal(seed=1, grid=g).iq(symbols=[1+0j, 1j, ...])    # your symbols, any alphabet

        `constellation` is 'bpsk' | 'qpsk' | 'qam16' | 'qam64' -- Gray-mapped, unit average
        power (`wfmsynth.iq.map_bits` states the mapping). The bits come from `prbs=<order>`
        (with `prbs_seed=` / `prbs_phase=`, and `n_bits=` if the record should not be filled)
        or a literal `bits=[...]`, exactly as on `coded`. `symbols=[...]` skips the mapping:
        complex values, recorded as ``[[re, im], ...]``.

        The pulse is a ROOT-RAISED-COSINE: `beta=` (roll-off, default 0.35), `span_ui=` (its
        truncated length in symbols, default 16); `amp=` scales the envelope. Symbol k is
        centred at ``(k + 0.5) / baud`` and samples-per-symbol need not be an integer. A grid
        too slow for the pulse's bandwidth, and symbols that do not fit the record, are
        refused.

        GROUND TRUTH is `Signal.transmitted()`: the symbols and their centre times."""
        from . import iq as IQ
        OPKEYS.check("iq", params)
        if params.get("symbols") is not None:
            params = dict(params, symbols=IQ.as_pairs(params["symbols"]))
        if constellation is not None:
            params = dict(constellation=constellation, **params)
        if params.get("symbols") is None and constellation is None:
            raise ValueError("iq needs a constellation ('bpsk'/'qpsk'/'qam16'/'qam64') with "
                             "prbs= or bits=, or literal symbols=[...]")
        if _iq_source(params) != "symbols":
            IQ.bits_per_symbol(constellation)
        return self._add("iq", **params)

    def ofdm(self, name=None, **params):
        """First op of a COMPLEX BASEBAND chain: OFDM symbols -- an inverse FFT of each row
        of a resource grid, a cyclic prefix in front of it. Needs `Grid(fs=..., n=...)` with
        ``fs = n_fft * scs_hz`` or a whole multiple of it (any other rate is refused, naming
        the rate; nothing is resampled).

            Signal(seed=1, grid=g).ofdm(n_fft=64, scs_hz=312.5e3, cp=16, active=52,
                                        constellation="qam16", prbs=15)
            Signal(seed=1, grid=g).ofdm("my_20mhz", constellation="qpsk", prbs=15)   # a named set

        `n_fft` subcarriers `scs_hz` apart; `cp` the cyclic prefix and `window` a
        raised-cosine edge inside it, both in samples at the FFT rate (`cp` may be a list,
        cycled over the symbols); `active` a count of subcarriers about the centre (the
        centre left out) or a list of signed subcarrier numbers; `pilots` the known elements
        (a list of subcarriers, or dicts of `subcarriers` / `values` / `every` / `first`);
        `constellation` that of the data elements ('bpsk' | 'qpsk' | 'qam16' |
        'qam64'), filled from `prbs=<order>` (`prbs_seed=`, `prbs_phase=`) or `bits=[...]`;
        `n_symbols` how many symbols (default: as many as fit); `amp` scales the envelope,
        whose mean power is otherwise one.

        `name` is a parameter set registered with `wfmsynth.ofdm.register`: the recipe then
        holds the name AND its numbers. Conventions, and what composes instead of being a
        parameter (frames, gaps, a preamble, per-subcarrier constellations):
        `wfmsynth/ofdm.py`.

        GROUND TRUTH is `Signal.transmitted()`: the resource grid ``[symbol, subcarrier]``
        and the time each symbol's useful part starts; `wfmsynth.ofdm.resource_grid` adds
        which elements are pilots and the data bits. Each symbol boundary is an
        ``ofdm_symbol`` event. `wfmsynth.ofdm.demodulate` is the receiver and
        `rf.evm(..., ofdm=sig.ops[0])` the error per resource element."""
        OPKEYS.check("ofdm", params)
        if name is not None:
            params = OFDM.named(name, params)
        params = OFDM.jsonable(params)
        OFDM.check(_stated(self._drawn(params)))     # refused where it is written
        return self._add("ofdm", **params)

    def upconvert(self, **params):
        """Complex baseband -> a REAL PASSBAND record: ``Re{x * exp(j*2*pi*fc_hz*t)}``, on the
        same grid. After this the record is an ordinary voltage, so `probe`, `scope`,
        `acquire`, `digitize` and every other op model an instrument looking at RF.

            .upconvert()                    # at the grid's own fc_hz
            .upconvert(fc_hz=2.4e9)         # or state the carrier

        params: `fc_hz` (default: the record's centre frequency), `phase_rad` (carrier phase
        at t = 0), `fold_db` (default -40). The grid must be fast enough for the carrier and
        the envelope together; one that is not is REFUSED with the numbers, never resampled
        -- see `wfmsynth.iq.upconvert`."""
        return self._add("upconvert", **params)

    def downconvert(self, **params):
        """A real passband record -> COMPLEX BASEBAND about `fc_hz`: mix down, then a STATED
        low-pass. The receiver, or the analysis an instrument does on what it captured.

            .downconvert(fc_hz=2.4e9, lpf=dict(pass_hz=20e6))                  # passband edge
            .downconvert(fc_hz=2.4e9, lpf=dict(pass_hz=20e6, stop_hz=45e6, atten_db=70),
                         fs_out_hz=250e6)

        `lpf` is required: a dict of `pass_hz` and, where twice that and 80 dB are not what
        is meant, `stop_hz` and `atten_db`. `wfmsynth.iq.lowpass_error(lpf, fs)` returns the
        passband error and stopband those numbers actually deliver. `fs_out_hz` decimates by
        a whole number (the same filter is the anti-alias filter); `phase_rad` is the local
        oscillator's phase at t = 0. A filter that would pass the mixing image, or alias on
        decimation, is refused -- see `wfmsynth.iq.downconvert`. It reads the rate the record
        is ACTUALLY at, so it is correct after `acquire`. `fc_hz` may be left off on a chain
        whose grid states the centre (`Grid(domain="iq", fc_hz=)`): it is then that one, and
        is written into the recipe."""
        from . import iq as IQ
        if "fc_hz" not in params:
            fc = getattr(self.grid, "fc_hz", None)
            if fc is None:
                raise ValueError("downconvert needs fc_hz=, the frequency the I/Q is centred "
                                 "on: this chain's grid states no centre to take it from.")
            params = dict(fc_hz=fc, **params)
        IQ.lowpass_spec(_stated(self._drawn(params)).get("lpf"))   # refused where it is written
        return self._add("downconvert", **params)

    def transmitted(self):
        """``(symbols, t_s)`` -- the complex symbols this chain's source sent and the time of
        each one's centre, in seconds from sample 0. The ground truth for a demodulator, an
        EVM or a bit-error count, resolved by the same code that renders the record.

        The source is an `iq` op, or a `sequence` of chains that each start with one (a
        preamble, then a payload): then every segment's symbols whose centres fall inside it,
        in time order, on the record's clock. For an `ofdm` source `symbols` is the RESOURCE
        GRID, complex ``[symbol, subcarrier]`` over the active subcarriers in ascending
        order, and `t_s` the start of each symbol's useful part (where a receiver's FFT
        opens); in a `sequence`, the symbols whose useful part lies wholly inside their
        segment. `wfmsynth.sequence.layout` gives each segment's
        `t_start_s` / `t_stop_s`, so `t_s` says which segment a symbol belongs to.

        Times are the transmitter's: anything downstream with group delay (a channel, a
        front end) moves the record against them, and nothing here estimates that."""
        ops = self.ops
        if self.within is not None:                  # a channel: its `use`s stand for chains
            ops = self.within[0].expand(self.within[1])[1]
        return _sent(ops, self.grid, "transmitted()")

    # ---- I/Q impairments: one op per effect, conventions in `wfmsynth/rf.py` ----
    def iq_imbalance(self, **params):
        """The modulator's two rails do not match: the Q rail has gain `gain_db` and sits
        `phase_deg` off quadrature, relative to the I rail. Every component at +f gains an
        IMAGE at -f.

            .iq_imbalance(gain_db=0.5, phase_deg=3.0)
            .iq_imbalance(**ws.rf.imbalance_for(30))     # the gain error with a 30 dB image

        `rf_report()` gives the image rejection the two numbers come to."""
        return self._add("iq_imbalance", **params)

    def iq_offset(self, **params):
        """A DC term on each rail, `i` and `q` in the record's units: at RF, the carrier
        leaking through.

            .iq_offset(i=0.02, q=-0.01)

        `rf_report()` gives the leak in dBc. For a leak STATED in dBc: `spur(f_hz=0, dbc=)`."""
        return self._add("iq_offset", **params)

    def freq_offset(self, **params):
        """The two ends' oscillators disagree: the envelope turns at `f_hz`, drifting by
        `drift_hz_per_s`. Positive moves the spectrum up.

            .freq_offset(f_hz=12e3)
            .freq_offset(f_hz=12e3, drift_hz_per_s=5e6)

        An offset that would wrap content past Nyquist is refused (`fold_db`, default -40, is
        how much may). `lo_phase()` is the phase it added at every sample."""
        return self._add("freq_offset", **params)

    def phase_noise(self, profile, **params):
        """The oscillator's PHASE NOISE: the envelope is rotated by a Gaussian phase whose
        spectrum is `profile`, a list of (offset in Hz, L(f) in dBc/Hz) points joined by
        straight lines on a log-frequency axis.

            .phase_noise(profile=[(1e4, -80), (1e5, -100), (1e6, -120)])

        Nothing is drawn outside the stated offsets, and an offset the record cannot resolve
        (below 1/duration, above Nyquist) is refused. Its role is `phase_noise/<op index>`;
        `lo_phase()` is the phase at every sample and `rf_report()` its rms."""
        from .stages import plain
        return self._add("phase_noise", profile=plain(profile), **params)

    def awgn(self, **params):
        """White Gaussian noise on both rails, at ONE stated ratio to the signal:

            .awgn(es_n0_db=20)                    # per symbol, against the grid's baud
            .awgn(eb_n0_db=8)                      # per bit; bits/symbol from the iq source
            .awgn(snr_db=25, bw_hz=30e6)          # in a stated bandwidth -- bw_hz is required

        The signal power is the record's mean |x|**2 where the op sits, or `ref_power=` to
        state it (a burst's idle time, or noise already added, would otherwise count). Role
        `awgn/<op index>`. `rf_report()` gives the reference power and noise density used.

        As the FIRST op it is a complex Gaussian noise SOURCE, with `ref_power` required:
        `Signal().awgn(snr_db=0, bw_hz=B, ref_power=1.0)` has unit power in a band B."""
        if params.get("eb_n0_db") is not None and "bits_per_symbol" not in params:
            from . import iq as IQ
            cons = _constellations(self.ops, self.grid)
            if len(cons) == 1:                     # several (a QPSK preamble, a QAM payload)
                params["bits_per_symbol"] = IQ.bits_per_symbol(cons.pop())   # have no one Eb
        return self._add("awgn", **params)

    def spur(self, **params):
        """One unwanted tone, `f_hz` from the centre frequency (negative is below) and `dbc`
        relative to the signal's power.

            .spur(f_hz=3.1e6, dbc=-45)

        params: `phase_rad` (at t = 0), `ref_power` (as for `awgn`).

        As the FIRST op it is an unmodulated carrier, with `ref_power` required:
        `Signal().spur(f_hz=1e6, dbc=0, ref_power=1.0)` is a unit-power tone 1 MHz above the
        centre, and a row of them is a multitone (`wfmsynth.recipes.multitone`)."""
        return self._add("spur", **params)

    def dac(self, bits, **params):
        """The transmit converter: each rail rounded onto 2**`bits` codes and limited to its
        full scale.

            .dac(bits=12)                         # full scale at the record's rail peak
            .dac(bits=12, headroom_pct=10)        # 10 % above it
            .dac(bits=8, headroom_pct=-30, clip="hard")     # driven 30 % into clipping
            .dac(bits=12, full_scale=2.0)         # or state the range

        A record beyond full scale is refused unless `clip="hard"`. `rf_report()` gives the
        crest factor, back-off, LSB, clipped fraction and the quantisation SNR."""
        return self._add("dac", bits=bits, **params)

    def rf_report(self):
        """What each I/Q impairment op came to on THIS record: one dict per op, in chain
        order, ``{"op": index, "name": op name, ...}`` with

            iq_imbalance  image_rejection_db
            iq_offset     leak_dbc
            freq_offset   f_start_hz, f_end_hz
            phase_noise   rms_rad (the profile's), realised_rms_rad (this draw's)
            awgn          ref_power, n0 (per Hz), noise_power, snr_db (over the whole record
                          band), es_n0_db
            spur          ref_power, amplitude
            dac           full_scale, lsb, rail_peak, crest_factor_db (envelope peak over mean
                          power), backoff_db, clipped_fraction, sqnr_db (signal over the
                          uniform-step noise of both rails)

        Powers are measured on the record as it reaches the op. For a channel of a
        several-channel record (`rec.signal(name)`) the impairments of the chains it `use`s
        are listed too, each with ``"chain": <that chain's name>``."""
        return RF.report(self)

    def lo_phase(self, streams=None):
        """The oscillator's phase at every sample, in rad: what `freq_offset` and
        `phase_noise` multiplied the envelope by, summed over those ops. The ground truth for
        a carrier-recovery loop."""
        return RF.lo_phase(self, streams)

    def carrier(self, kind, **params):
        """First op: a carrier ('nrz'|'pam4'). params: n_ui, n, seed, tr_frac, causal,
        pattern, jitter=dict(rj,pj,f_pj,dcd) for source jitter (in samples; each edge is
        placed at its own time, so a symbol rate that does not divide the sample rate and a
        jitter under one sample are both exact, to the edge shaper's resolution).

        STATE `n_ui`. It is the number of symbols in the record and it defaults to 32,
        stretched over the whole record whatever `Grid(baud=)` says: the symbol rate of the
        samples is ``n_ui * fs / n``, and the grid's `baud` is what every later op and measure
        ASSUMES it is. `n_ui = n * baud / fs` makes the two agree. Leaving it out on a grid
        that states a baud the 32 symbols do not come out at warns once, with both rates and
        that value; the default itself is unchanged, since records rely on it.

        pattern is carrier-specific and defaults to 'legacy' for both: NRZ takes
        'legacy' (== 'prbs7'), 'prbs7'/'prbs9'/'prbs11'/'prbs13'/'prbs15'/'prbs23'/
        'prbs31' and 'clock'; PAM4 takes 'legacy', 'prbs13q', 'prbs31q'. Crossing them
        raises rather than coercing -- see physics.carrier_symbols for why the order
        matters to channel ISI.

        Analog sources are the same op with a different `kind`, not a second builder:
        'sine'/'square'/'triangle'/'sawtooth'/'dc' (params: f_hz or cycles, amp, offset,
        phase_rad, duty/symmetry, tr_frac), plus 'step'/'pulse'/'exp' (a band-limited step, a
        one-shot pulse, a single-pole RC step response -- t_step_s/t_start_s/tau_s in seconds,
        or their _frac equivalents as a fraction of the record; `step` and `pulse` are BIPOLAR
        about `offset` like sine/square -- they rest at offset - amp and go to offset + amp, an
        excursion of 2*amp -- while `exp` goes from offset toward offset + amp; for "rest at X,
        go to Y" pass `**physics.levels(X, Y)` as amp/offset), 'chirp' (f0_hz/f1_hz, a REAL
        Hz sweep -- see physics.chirp_sweep; physics.chirp is the legacy normalised one and is
        untouched), 'two_tone' (f1_hz/f2_hz), and 'noise' (rms, df, pink_frac, band_lo_hz/
        band_hi_hz). 'cmos' is the one UNIPOLAR kind: v_lo/v_hi/duty/f_hz/tr_s, in real volts,
        not the +/-1 amp/offset the rest of these share (tr_s is an absolute edge time in
        seconds, unlike every tr_frac above -- a real gate's edge does not shrink with
        frequency). Compose `probe(r_source=..., c_load_f=...)` after it for a loaded-output
        RC pole rather than reaching for a knob here.

        'states' is a level that dwells in one of a few states and jumps between them -- burst
        noise when added with `combine`, an activity schedule as `gate(by=)` or
        `switch(select=)`: levels, dwell (seconds: a mean, or a named distribution per state),
        transitions, start, tr_s. Its intervals are `state` events. See `wfmsynth.states`."""
        if kind == "states":
            STATES.check(_stated(self._drawn(params)))
        return self._add("carrier", kind=kind, **params)

    def nonlinearity(self, **params):
        """Nominal (always-on) transmitter imperfections so the unfaulted class isn't
        suspiciously perfect. params: compression, level_noise, rise_fall_ratio, a_base."""
        return self._add("nonlinearity", **params)

    def sequence(self, segments, join="cut", t_join_s=None, **params):
        """Chains joined in TIME: a preamble then a payload, power-up then steady state.

            pre  = Signal(grid=g).carrier("sine", f_hz=1e6)
            data = Signal(grid=g).carrier("nrz", n_ui=400)
            Signal(seed=1, grid=g).sequence([{"chain": pre, "duration_s": 2e-6}, {"chain": data}])

        segments: [{"chain": <sub-chain>, "duration_s": <seconds>,
                    "state": "restart"|"continue"}, ...] in order. A chain is a Signal, {"ops": [...]} or {"from": recipe} (see
                  `crosstalk`). Durations must land on the grid and fill the record exactly;
                  the last segment may leave `duration_s` off to take the rest. A segment
                  may add "label": a few words for what it is, kept in its `segment` event
                  and quoted by a refusal about it.
        state:    "restart" (default) -- the segment is its chain from the chain's own t=0;
                  nothing is carried in. "continue" -- the segment is the chain as it would be
                  at that time had it run since the record began: phase, pattern position and
                  filter memory all run on.
        join:     "cut" | "crossfade" | "hold", over the `t_join_s` after each boundary: a
                  raised-cosine move from the outgoing chain (which runs on) to the incoming,
                  or the outgoing segment's last value held.

        A SOURCE: ops after it act on the joined record. Outside the join windows the record is
        exactly the segments spliced. Each boundary comes back from `realize()` /
        `event_list()` as a `segment` event; `wfmsynth.sequence.layout` gives every segment's
        samples. See `wfmsynth.sequence`."""
        from . import sequence as SEQ
        OPKEYS.check("sequence", params)
        SEQ.refuse_after(self.ops, "sequence", "segments")
        if self.grid is not None:        # a chain of a `Channels` record is checked on ITS grid
            SEQ.check_sequence(segments, join, t_join_s, self.grid)
        return self._add("sequence", segments=segments, join=join,
                         **({} if t_join_s is None else {"t_join_s": t_join_s}))

    def switch(self, select, inputs, threshold=0.5, t_switch_s=0.0, **params):
        """Chains selected by a SIGNAL, sample by sample: an analog multiplexer.

            Signal(seed=1, grid=g).switch(select=gate, inputs=[idle, data], threshold=0.5)

        `inputs[k]` is on the line while `select` is above k of the thresholds: one `threshold`
        for two inputs (0.5 unless stated, as for `gate`: right for a 0/1 selector and a +/-1
        one alike), an ascending list of N-1 for N. A change of selection takes
        `t_switch_s`, a raised-cosine move from what the line was carrying to the new input (0
        is an ideal switch). `select` and each input are sub-chains (see `crosstalk`), all
        running for the whole record.

        A SOURCE: ops after it act on the multiplexed record. Each change comes back from
        `realize()` / `event_list()` as a `switch` event whose `t_s` is when `select` crossed
        the threshold, between two samples. There is no hysteresis: end a noisy `select` chain
        on `law("comparator", hysteresis=...)`. See `wfmsynth.sequence`."""
        from . import sequence as SEQ
        OPKEYS.check("switch", params)
        SEQ.refuse_after(self.ops, "switch", "inputs")
        if not isinstance(inputs, (list, tuple)):
            raise ValueError("switch: `inputs` is a list of sub-chains to choose between.")
        if self.grid is not None:        # a chain of a `Channels` record is checked on ITS grid
            SEQ.check_switch(len(inputs), threshold, t_switch_s, self.grid)
        return self._add("switch", select=select, inputs=inputs, threshold=threshold,
                         t_switch_s=t_switch_s)

    def law(self, kind, **params):
        """A named TRANSFER LAW, for a nonlinear shape that has no op of its own.

            .law("comparator", threshold=1.65, hysteresis=0.2, v_lo=0.0, v_hi=3.3)

        kind: tanh (gain, sat) | poly (coeffs) | limiter (lo, hi) | deadzone (width, center) |
              rectify (mode) | quantize (bits, lo, hi) | comparator (threshold, hysteresis,
              v_lo, v_hi, initial) | diode (r_load_ohm, i_sat, ideality, v_thermal)
        on an I/Q record, an amplifier's AM/AM and AM/PM acting on the envelope's magnitude:
              saleh (alpha_a, beta_a, alpha_phi_rad, beta_phi) | rapp (gain, sat, smoothness)

        A kind is a name with parameters, never a callable, so the recipe stays data. Every
        kind is memoryless except `comparator`, whose state is the level it is holding; its
        transitions come back from `realize()` / `event_list()` as `transition` events with
        the sub-sample time of each crossing -- the bridge from an analog signal to a digital
        one. `nonlinearity`, `digitize` and `pass_fet` stay the named ops for a transmitter,
        a converter and a switch; see `wfmsynth.stages` for each curve and which is which."""
        from . import stages as ST
        params = self._drawn(ST.plain(params))
        ST.check_law(kind, **_stated(params))
        # a voltage law on a voltage, an envelope law on I/Q; on an optical field no law
        # applies, which the domain trace says in `_add`. A chain not yet on a record whose
        # ops do not say (it starts with `use`, or is a stage of filters) cannot know:
        # `stages.apply_law` refuses the wrong kind when it renders
        if self.ops and (self.grid is not None or DOMAIN.needs(self.ops) is not None):
            dom = DOMAIN.trace(self.ops, self.grid)[-1][0]
            if dom in DOMAIN.BOTH and (kind in ST.ENVELOPE_LAWS) != (dom == DOMAIN.IQ):
                raise ValueError(ST.refuse_law(kind, dom))
        return self._add("law", kind=kind, **params)

    def filter(self, kind, **params):
        """A stated LINEAR FILTER, for a response that has no op of its own.

            .filter("butter", f_hz=20e6, order=3)

        kind: butter | bessel | cheby1 (ripple_db) | elliptic (ripple_db, stop_db) -- each
              with f_hz, order=4, btype="low"|"high"|"bandpass"|"bandstop";
              rrc (beta, span_ui=16, baud) | fir (taps) | sos (sos) | zpk (zeros, poles, gain) |
              integrate (tau_s) | differentiate (tau_s) |
              doppler (f_hz, shape="jakes"|"flat") -- a fading process's spectrum, for noise

        Causal by default, and a causal filter DELAYS: `filter_delays()` reports by how much
        (a slow feature by its group delay, a fast edge by its step delay), so the time of an
        event placed upstream can be corrected. `zero_phase=True` is the
        opt-in, recorded in the recipe, and keeps the stated magnitude. A design that is
        unstable or not resolved on the grid is refused here, on the line that wrote it.
        `scope`, `probe`, `ctle` and `ac_couple` stay the named ops for the instrument, the
        equaliser and a coupling capacitor; see `wfmsynth.stages`."""
        from . import stages as ST
        params = self._drawn(ST.plain(params))
        if self.grid is None:
            ST.check_filter(kind, **_stated(params))
        else:
            ST.design_filter(self._rate_at(len(self.ops)), kind, grid_baud=self.grid.baud,
                             **_stated(params))
        return self._add("filter", kind=kind, **params)

    def filter_delays(self):
        """The delay of every `filter` op in this chain, in order: a list of
        `{"op": index, "kind", "zero_phase", "group_delay_s", "at_hz", "step_delay_s"}`.
        `group_delay_s` is how much later a feature SLOW against the filter arrives (a ramp,
        an envelope); `step_delay_s` how much later the midpoint of an edge FAST against it
        does -- a different number, None for a filter that blocks DC. An event placed before
        op `i` is delivered later by the sum, over the filters after it, of the one that
        matches the edge that carried it. Only `filter` ops report here -- the named channel
        and instrument ops have delays of their own. See `stages.describe_filter`."""
        from . import stages as ST
        if self.grid is None:
            raise ValueError("filter_delays: a delay in seconds needs the sample rate -- give "
                             "the Signal a grid (Grid(fs=...)).")
        return [{"op": i, **ST.describe_filter(self._rate_at(i), grid_baud=self.grid.baud,
                                               **{k: o[k] for k in _FILTER_KEYS if k in o})}
                for i, o in enumerate(self.ops) if o["op"] == "filter"]

    def combine(self, others=None, how="sum", gains=None, **params):
        """Join this chain with other signals, sample by sample.

            hum = Signal(grid=g).carrier("sine", f_hz=50.0, amp=0.02)
            sig.combine(hum)                                   # superposition
            sig.combine([lo], how="product")                   # an ideal mixer
            sig.combine([a, b], how="max", gains=[1.0, 0.5])   # an ideal diode-OR

        others: one sub-chain or a list of them -- a Signal, {"ops": [...]} or
                {"from": recipe} (see `Signal.crosstalk` for the three forms). Each is rendered
                on this record's grid; one on another grid, or a complex one, is refused.
        how:    "sum" | "product" | "min" | "max".
        gains:  one number per entry of `others`, applied before the join. The chain itself is
                taken as it stands.

        Each sub-chain's randomness and events sit under `combine/<op index>/others/<k>`, so
        `roles()`, `contrast()`, `subchain()` and the event list reach inside.

        A SUM IS SUPERPOSITION, which is true where the sources do not load one another: a
        coupled ripple, an interferer, a tone on a supply. Two drivers fighting on one node is
        not a sum -- each loads the other -- and is `net`. `crosstalk` (a coupled sum) and
        `modulate` (AM/OOK is a product) stay the named ops for those effects. See
        `wfmsynth.joins`."""
        from . import joins as JN
        OPKEYS.check("combine", params)
        if SUB.is_subchain(others) or isinstance(others, Signal):
            others = [others]
        if isinstance(others, (str, bytes, dict, np.ndarray)) or not hasattr(others, "__len__"):
            raise ValueError(f"combine: others is a sub-chain or a list of them (a Signal, "
                             f"{{'ops': [...]}} or {{'from': recipe}}), got "
                             f"{type(others).__name__}.")
        gains = JN.check_combine(how, gains, len(others))
        if self.ops:                                # on an I/Q record a combine is a sum
            JN.check_domain(how, DOMAIN.trace(self.ops, self.grid)[-1][0])
        for k, o in enumerate(others):
            if not isinstance(o, (Signal, dict)):
                raise ValueError(f"combine: others[{k}] is {type(o).__name__}; each entry is a "
                                 f"sub-chain. A measured waveform comes in through a `capture` "
                                 f"op: Signal(grid=g).capture(values=...).")
        return self._add("combine", others=list(others), how=how,
                         **({} if gains is None else {"gains": gains}))

    def gain(self, by=None, **params):
        """Multiply by `by`: a number, or a sub-chain for a gain that moves.

            ripple = Signal(grid=g).carrier("sine", f_hz=120.0, amp=0.03, offset=1.0)
            sig.gain(by=ripple)                    # a gain riding on a supply ripple

        `by` is the factor itself, so 1 leaves the signal alone. `drift(kind="gain")` is this
        with a ramp or half-sine across the record.

        On an I/Q record `by` may be COMPLEX -- `gain(by=0.5j)`, or an I/Q sub-chain -- and
        then turns the envelope as well as scaling it: a path's amplitude and phase, or a
        fade (`wfmsynth.recipes.fading`). On an optical field the complex number is an arm's
        loss and phase (`gain(by=1j)` before a `combine` is a quarter-wave arm). See
        `wfmsynth.joins`."""
        OPKEYS.check("gain", params)
        pair = _complex_by(by) if isinstance(by, (complex, np.complexfloating)) else None
        if pair is not None:
            if not all(np.isfinite(pair)):
                raise ValueError(f"gain: by={by!r} is not a finite number.")
            # a chain not yet on a record whose ops do not say (it starts with `use`) cannot
            # know; `joins.gain` refuses a voltage when it renders
            known = self.grid is not None or DOMAIN.needs(self.ops) is not None
            if self.ops and known and \
                    DOMAIN.trace(self.ops, self.grid)[-1][0] not in DOMAIN.COMPLEX:
                raise ValueError(
                    f"gain: by={by!r} is complex and the record is a real voltage here, which "
                    f"has no phase to turn. A complex gain acts on an I/Q record or an optical "
                    f"field; on a voltage give a real factor.")
            return self._add("gain", by=pair)
        return self._add("gain", by=_by_given("gain", by))

    def offset(self, by=None, **params):
        """Add `by`, in the waveform's own units: a number, or a sub-chain for a baseline that
        moves. `drift(kind="dc")` is this with a ramp scaled to the signal's swing; a second
        signal in its own right is `combine`. See `wfmsynth.joins`."""
        OPKEYS.check("offset", params)
        return self._add("offset", by=_by_given("offset", by))

    def gate(self, by=None, threshold=0.5, off="zero", **params):
        """Let the signal through where `by > threshold`: an ideal switch on an enable.

            enable = Signal(grid=g).carrier("square", f_hz=1e3, amp=0.5, offset=0.5)
            sig.gate(by=enable)

        off: "zero" (0 while closed) or "hold" (the last value let through). Each switching
        instant comes back from `realize()` / `event_list()` as a `transition` event with the
        sub-sample time `by` crossed the threshold. `burst` is the named op for a periodic
        cadence with ramped edges. See `wfmsynth.joins`."""
        from . import joins as JN
        OPKEYS.check("gate", params)
        JN.check_gate(threshold, off)
        return self._add("gate", by=_by_given("gate", by), threshold=threshold, off=off)

    def delay(self, by=None, max_rate=0.5, **params):
        """Delay by `by` SECONDS: a number, or a sub-chain for a delay that moves.

            wobble = Signal(grid=g).carrier("sine", f_hz=1e6, amp=5e-12, offset=20e-12)
            sig.delay(by=wobble)                   # 5 ps of periodic jitter on a 20 ps delay

        Causal and band-limited: `by` is never negative, changes by less than `max_rate`
        seconds per second (default 0.5), and the interpolation error is stated by
        `delay_errors()`. Each of those is refused by name when it does not hold. `timing` is
        the named op for clock jitter about zero.

        On an I/Q record the envelope is shifted AND the carrier turned by
        -2*pi*fc_hz*by, as delaying the passband signal would: a constant delay is also a
        phase, and a moving one a Doppler shift of -fc_hz * d(by)/dt. See `wfmsynth.joins`.

        On the field of a `laser` the same holds with the laser's own moving carrier: the
        field is turned by the integral of nu(t) over the delay, so a delayed copy beats
        against the direct path at (sweep rate) x delay. See `wfmsynth.swept`."""
        from . import joins as JN
        OPKEYS.check("delay", params)
        JN.check_delay(max_rate)
        return self._add("delay", by=_by_given("delay", by), max_rate=max_rate)

    def delay_errors(self):
        """What every `delay` op in this chain promises, in order: a list of
        `{"op": index, "taps", "error", "below_hz", "max_rate"}`. A tone below `below_hz` comes
        out within `error` times its amplitude of the exact delayed tone; for one frequency
        ask `wfmsynth.joins.delay_error(f_hz, fs)`."""
        from . import joins as JN
        if self.grid is None:
            raise ValueError("delay_errors: the error is stated against the sample rate -- "
                             "give the Signal a grid (Grid(fs=...)).")
        return [{"op": i, **JN.describe_delay(self._rate_at(i),
                                              o.get("max_rate", JN.DELAY_MAX_RATE))}
                for i, o in enumerate(self.ops) if o["op"] == "delay"]

    def tx_ffe(self, taps, pre=1, **params):
        """Transmitter FFE pre-emphasis (place after carrier, before the channel). `taps`
        are per-UI weights, `pre` the number of pre-cursor taps. Puts a deliberate
        pre-cursor in the pulse response and de-emphasizes post-cursor ISI."""
        return self._add("tx_ffe", taps=list(taps), pre=pre, **params)

    def optical(self, **params):
        """Map to optical intensity with finite extinction ratio (+ optional RIN / shot noise).
        params: er_db, p_avg, rin_db_per_hz, bw_hz, shot, photons_per_unit."""
        return self._add("optical", **params)

    def dispersion(self, **params):
        """Chromatic dispersion (pulse spreading). params: strength (~ D*L)."""
        return self._add("dispersion", **params)

    def eo(self, **params):
        """Electro-optic modulation: electrical drive -> COMPLEX optical field (start of an E/O/E link).
        The record is in domain 'optical' from here to `photodetect` (`wfmsynth.domain`): the
        field ops and the general stages that mean something on a field (`filter`, `gain`,
        `gate`, `combine`, `use`) act on it, and an electrical op is refused by name.
        params: kind('mzm'|'dml'), vpi, bias, er_db, p_avg, alpha (chirp), adiabatic. Follow with
        `fiber`/`edfa`/`photodetect` — NOT the real-valued electrical ops."""
        return self._add("eo", **params)

    def laser(self, **params):
        """First op of a SWEPT-WAVELENGTH chain: a tunable laser, as an optical field held in
        the frame of its own moving carrier (`wfmsynth.swept`).

            Signal(grid=Grid(fs=1e6, n=1 << 17)).laser(start_nm=1549.0, stop_nm=1551.0)
            Signal(grid=g).laser(start_nm=1550.0)                     # standing still
            Signal(grid=g).laser(start_nm=1549.0, speed_nm_per_s=40.0, ripple_nm=2e-3,
                                 ripple_hz=300.0, hops=[{"t_s": 0.02, "by_nm": 0.05}])

        `start_nm` is the wavelength at the record's start. `stop_nm` is reached at its end,
        or state `speed_nm_per_s`; with both the laser parks at `stop_nm`. `bow_nm` (a bow
        that peaks at mid-sweep) and `ripple_nm` with `ripple_hz` (a periodic wobble) are the
        sweep's nonlinearity; `hops` its mode hops, each a step in wavelength at a stated
        time and a `mode_hop` event. `power` is |E|^2 (default 1). It draws nothing.

        The samples are a constant: everything is in the carrier nu(t), which
        `ws.swept.wavelength_map(sig)` returns as the ground-truth map from time to wavelength. On
        this field `delay` turns the carrier by its integral over the delay, so a delayed
        copy beats against the direct path (`ws.recipes.mzi`, `stray_reflection`), and
        `resonator` is solved in the same frame. `photodetect` is the bridge out."""
        if self.ops:
            raise ValueError("laser is a source and starts a chain; this one already has "
                             f"{self.ops[0]['op']!r}. A second laser is a second chain.")
        if self.grid is not None:
            SW.Carrier(_stated(self._drawn(params)), self.grid.fs, self.grid.n)
        return self._add("laser", **params)

    def resonator(self, by=None, **params):
        """A resonator coupled to the bus -- a ring, a disc, an absorption line -- on the
        field of a `laser`, solved in the laser's frame by coupled-mode theory
        (`wfmsynth.swept`).

            laser.resonator(wavelength_nm=1550.0, intrinsic_hz=1e9, coupling_hz=1e9)

        `intrinsic_hz` and `coupling_hz` are its two loss rates as linewidths: the dip is
        their sum wide (full width at half depth) and reaches
        ((intrinsic - coupling)/(intrinsic + coupling))**2, zero when they are equal.
        `fsr_hz` repeats it every free spectral range; `split_hz` splits each resonance in
        two (backscatter). `by` moves the resonance while the sweep runs, in nm: a number, or
        a sub-chain (a ring warming up). A slow sweep traces the Lorentzian; a fast one
        leaves light in the ring, and the record shows the ring-down beating with the laser.
        From a Q and an extinction: `ws.recipes.ring`."""
        SW.check_resonator(_stated(self._drawn(params)))
        if by is not None:
            params["by"] = _by_given("resonator", by)
        return self._add("resonator", **params)

    def fiber(self, **params):
        """Single-mode fibre on the optical field: physical chromatic dispersion (β2·L) + attenuation.
        params: length_km, D_ps_nm_km (17 @1550nm), wavelength_nm, atten_db_km (0.2)."""
        return self._add("fiber", **params)

    def optical_mpi(self, **params):
        """Coherent optical multipath interference on the field: a delayed, attenuated copy (double
        reflection) that beats with the signal — the field-domain source of the MPI penalty. params:
        delay_samples (required), reflectivity. Place on the field before `photodetect`."""
        return self._add("optical_mpi", **params)

    def edfa(self, **params):
        """Optical amplifier (EDFA): field gain + ASE noise. params: gain_db, nf_db, p_ase_scale."""
        return self._add("edfa", **params)

    def photodetect(self, **params):
        """Square-law photodetector (O->E) — closes the electrical->optical->electrical loop.
        params: responsivity, shot, photons_per_unit. Output is real photocurrent."""
        return self._add("photodetect", **params)

    def tia(self, **params):
        """Transimpedance amplifier (optical RX front end): photocurrent -> voltage, band-limit, noise.
        params: gain, bw_hz, thermal_rms."""
        return self._add("tia", **params)

    def de_emphasis(self, **params):
        """Tx de-emphasis preset. params: db -- NEGATIVE is de-emphasis, quoted the way every
        spec quotes it (PCIe Gen1/Gen2: "-3.5 dB"); see `physics.de_emphasis_taps`."""
        return self._add("de_emphasis", **params)

    def scope(self, **params):
        """Scope acquisition bandwidth. params: bw_hz, kind, order, causal.

        ``kind`` picks WHERE in the instrument the band limit sits, and the two places are not
        the same operator: ``'bessel'``/``'gaussian'`` are the ANALOG front end, causal and
        single-pass by default, realising the corner they are given and delaying by it;
        ``'brickwall'`` is the DIGITAL selected-bandwidth filter AFTER the converter, which is
        legitimately zero-phase. ``causal=False`` is the opt-out for the pre-fix zero-phase
        analog path, which realised HALF the stated bandwidth -- see
        `instrument.scope_bandwidth`."""
        return self._add("scope", **params)

    def input_bandwidth(self, **params):
        """Analog input-stage bandwidth limit (general-purpose alias of `scope`). params: bw_hz."""
        return self._add("scope", **params)

    analog_front_end = input_bandwidth

    def timebase(self, **params):
        """Timebase / sample-clock jitter (smears the eye horizontally). params: rms_ps."""
        return self._add("timebase", **params)

    def sample_clock_jitter(self, **params):
        """Sample-clock jitter (general-purpose alias of `timebase`). params: rms_ps."""
        return self._add("timebase", **params)

    def acquire(self, profile, tap="stored"):
        """Generalized two-rate acquisition: run the analog front end + digitizer + optional
        record decimation described by an ``AcquisitionProfile`` (or its dict), sampling the
        simulated waveform onto the acquisition grid. ``tap`` selects which stage to emit
        ('simulated' | 'conditioned' | 'digitized' | 'stored'). Carrier-agnostic."""
        prof = profile if isinstance(profile, dict) else _asdict(profile)
        return self._add("acquire", profile=prof, tap=tap)

    def acquire_taps(self, profile):
        """Build the simulated waveform from the current chain (no acquire op), then run the
        acquisition and return ALL taps as a dict: simulated / conditioned / digitized / stored /
        info (realized simulation vs acquisition rates)."""
        from .acquire import AcquisitionProfile, acquire_record
        prof = profile if isinstance(profile, AcquisitionProfile) else AcquisitionProfile(**profile)
        return acquire_record(self.waveform(), self.grid, prof, rng=np.random.default_rng(self.seed))

    def ctle(self, **params):
        """Receiver CTLE (high-frequency-peaking analog EQ), placed after the channel.
        params: fz_ghz, fp1_ghz, fp2_ghz, dc_gain."""
        return self._add("ctle", **params)

    def rx_ffe(self, taps, spacing_ui=0.5, pre=0, **params):
        """Receiver feed-forward equalizer — a trainable FIR on the waveform, post-channel. `spacing_ui`
        = 0.5 is fractionally (T/2) spaced (the usual, sampling-phase-robust form); 1.0 is T-spaced.
        `pre` = number of pre-cursor taps. The RX-side companion to `tx_ffe`."""
        return self._add("rx_ffe", taps=list(taps), spacing_ui=spacing_ui, pre=pre, **params)

    def dfe(self, taps, levels=None, **params):
        """Receiver decision-feedback equalizer: samples the symbol centres, cancels post-cursor ISI
        by subtracting `taps · [past decisions]` before slicing, and returns the equalized waveform
        (reconstructed from the per-symbol equalized values). `taps[j]` = post-cursor weight at lag j+1
        (set to the channel's post-cursors to cancel them); `levels` = constellation (default PAM4; pass
        [-1, 1] for NRZ).

        WHERE it decides is the parameter that matters, because a DFE feeds its own decisions back:
        one wrong decision enters the tap history and corrupts the next, so a decision instant that
        drifts makes it DIVERGE rather than degrade.

          cdr=dict(loop_bw_ui=..., order=2, damping=0.707, phase0=..., spb=...)
              take the decisions on a RECOVERED clock (`cdr.recover_symbol_instants`) — a closed
              timing loop whose instants follow a symbol rate that moves. `loop_bw_hz=` may be used
              instead of `loop_bw_ui=` when the Grid carries `baud`. Required for any record whose
              symbol rate is modulated, and for any record whose samples-per-UI is not a whole number.
          scale=  the amplitude the taps and levels are normalized against (e.g. 1.0 for a unit-
              amplitude signal, an AGC's full scale otherwise). Default: the 99th percentile of the
              sampled magnitudes, which an ISI-corrupted record inflates.
          phase=  a fixed starting sample offset for the fixed-stride path.

        DEFAULT (no `cdr=`) is the historical fixed stride: `int(round(samples_per_ui))` samples
        apart, phase chosen once. That stride is right only while samples-per-UI is a whole number
        AND constant; otherwise it walks off the symbol centres for the whole record.
        `compose.dfe_instants` / `compose.dfe_decisions` expose where it decided and what it decided."""
        p = {"taps": list(taps)}
        if levels is not None:
            p["levels"] = list(levels)
        p.update(params)
        return self._add("dfe", **p)

    def probe(self, **params):
        """The probe the measurement is made THROUGH — placed between the channel and the front
        end. Without it a chain models a perfect tap, which does not exist.

        params: c_load_f (input capacitance, F — an RC pole at 1/(2*pi*R*C) against r_source),
        r_source (ohms), bw_hz + kind/order/causal (the probe's OWN bandwidth — the "bandwidth
        limiter" switch on a real instrument is exactly this at a stated corner, e.g.
        bw_hz=20e6; there is no separate knob for it), noise_rms (its own input-referred noise,
        added at the tip), atten (divider ratio as a gain, 0.1 = 10:1).

        The probe pack: r_term_ohm (the probe's own input resistance -- 1e6 for a classic
        high-Z passive probe, 50.0 for a 50-Ohm-terminated input; default None is the original
        implicitly-infinite termination), compensate (a compensation trimmer's adjustment,
        1.0 = correctly compensated = no change, <1 rounds off, >1 peaks -- see
        `instrument._compensation_and_ground_lead_H`), l_gnd_h (ground-lead inductance forming
        a real second-order ring with c_load_f), coupling ('dc' default or 'ac', the latter
        applying `ac_couple` at ac_fc_hz), overload_range/overload_tau_s (a stated linear range
        past which the probe hard-clips and slowly recovers -- default None is off; this stage
        is nonlinear/stateful, unlike everything else here).

        Defaults are the bare loading pole: no bandwidth limit, no noise, no division, and every
        probe-pack knob above at its identity, so existing recipes render bit-identically."""
        return self._add("probe", **params)

    def modulate(self, **params):
        """AM/ASK/OOK, FM/FSK, or PM -- one op, `kind` and what the message is picking which.
        `message` is a bare carrier spec (``message=dict(kind="sine", f_hz=1e3)`` for analog,
        or a `cmos`/digital carrier for ASK/OOK/FSK's two-level message) or a SUB-CHAIN, when
        the message has a chain of its own -- band-limited noise, a filtered data stream:
        ``message=Signal().carrier("noise", rms=0.3).scope(bw_hz=2e4)``. A sub-chain is used at
        the level it renders (see `crosstalk` for the form).

        params: kind ('am' default, or 'ask'/'ook' -- the same physics, a two-level message;
        'fm'/'fsk'; 'pm'), message (required), depth/suppressed (AM), fc_hz/dev_hz (FM/FSK,
        both required), fc_hz/dev_rad (PM, fc_hz required).

        OOK with a UNIPOLAR message (a `cmos` carrier, 0..1) needs ``suppressed=True``:
        ``(1 + depth*message)`` never reaches 0 for a message that only goes 0..1, while
        ``depth*message`` does -- full suppression at message=0, full amplitude at message=1.

        AM/ASK/OOK COMBINE with the upstream carrier (build it with `carrier("sine", f_hz=fc,
        ...)` first). FM/FSK/PM GENERATE their own carrier at `fc_hz` and do not read the
        upstream signal -- frequency/phase modulation is not a per-sample transform of an
        already-rendered fixed-frequency carrier the way AM is."""
        return self._add("modulate", **params)

    def pass_fet(self, **params):
        """A gate-controlled series element -- a pass-FET or analog switch. `gate` is a nested
        carrier spec for the gate DRIVE (the same shape `open_drain`'s `second` and
        `crosstalk`'s `aggressor` take, e.g. ``gate=dict(kind="square", f_hz=1e6, duty=0.5)``),
        compared against `vth` (default 0.0) to decide on/off.

        params: gate, vth, rds_on_ohm (the ON channel resistance, a divider against
        r_load_ohm), r_load_ohm, v_rail_hi/v_rail_lo (default None each = that side's body
        diode never conducts), diode_drop, diode_on_ohm.

        OFF is HIGH-Z (reads as 0) unless the signal has pushed past a stated rail, in which
        case the body diode clamps it there -- see `physics.pass_fet`."""
        return self._add("pass_fet", **params)

    def burst(self, **params):
        """Burst/idle on ANY carrier -- periodic on/off gating, applied to whatever samples
        arrive so it composes after an analog carrier, a `cmos` clock, or a digital one alike.

        params: t_on_s, t_off_s (the cadence, in seconds -- needs a Grid), off ('zero', the
        default, or 'hold': sample-and-hold the last on-value through the gap, e.g. a squelched
        idle level rather than a return to 0), edge_frac (the on/off transition as a fraction of
        the shorter of t_on_s/t_off_s, so the gate's own edges do not read as signal edges --
        see `impairments.burst_gate`), phase_s (shifts where the first on/off boundary falls).

        The cadence is periodic and its phase is measured from the record's own start, the same
        as `ssc`/`timing`: a lead-in changes WHERE in the on/off cycle the delivered window
        begins, not what the cycle is."""
        return self._add("burst", **params)

    def drift(self, **params):
        """Slow sub-record drift (thermal/VGA/DC). params: kind('gain'|'amplitude'|'dc'),
        amount, shape('linear'|'sine')."""
        return self._add("drift", **params)

    def dcd(self, **params):
        """Duty-cycle distortion as a DIRECT knob, at the transmitter. ``ps=`` (or
        ``frac_ui=``) is DCD by its standard definition -- mean high pulse width minus mean low
        pulse width -- so ``dcd(ps=4.0)`` makes the high pulses 4 ps wider than the low ones and
        nothing else. Realised to 0.05 % (see `_op_dcd`), sub-sample.

        The old route, ``carrier(..., jitter=dict(dcd=<samples>))``, is off by -2x (the numbers are in the block
        comment above `_dcd_displacement`); since 0.48.0 it is no longer quantised to whole
        samples.
        params: ps | frac_ui, threshold, plateau_ui."""
        return self._add("dcd", **params)

    def agc(self, **params):
        """Receiver AGC -- normalise to a stated level BEFORE equalising, which is what a
        receiver does and which is what makes an absolute level downstream mean anything.
        params: target, metric('rms'|'peak'|'amplitude'|'p99'), tau_s (a tracking loop instead
        of a block gain), gain_limits=(lo,hi), on_limit('raise'|'clip'). Pair with
        ``dfe(..., scale=<the same target>)``."""
        return self._add("agc", **params)

    def rx_noise(self, **params):
        """The RECEIVER's own input-referred noise, added at the receiver input -- i.e. BEFORE
        the CTLE/DFE, where an equaliser's peaking amplifies it. Distinct from the INSTRUMENT's
        noise floor (`digitize(noise_rms=)`), in mechanism and in position.
        params: rms, or density (units/sqrt(Hz)) + bw_hz (the receiver's noise bandwidth)."""
        return self._add("rx_noise", **params)

    def sample_clock(self, **params):
        """Sample the record on an INDEPENDENT timebase: the instrument's clock is a different
        oscillator from the link's. params: ppm (frequency offset), drift_ppm_per_s, phase0_s,
        n_out, span('fit'|'strict'), band_tol.

        `timebase(rms_ps=)` is the sample clock's random JITTER about its nominal times; this is
        its systematic OFFSET from them, which accumulates. 300 ppm over 3 M UI at 16 samples/UI
        is 14,400 samples of slip; the `digitize(n_out=)` path realises 0."""
        return self._add("sample_clock", **params)

    def timing(self, **params):
        """Compose arbitrary clock timing into the carrier (the timing-modulation enabler).
        params: ssc, pj, wander, rj_ps, phase_noise (see cdr.timing_source).

        `rj_ps` draws a fresh offset for every SAMPLE, not every edge, so the jitter an edge
        shows depends on the filtering after it: 0.5 ps asked reads 0.32 ps per edge through a
        6 GHz scope at 20 GSa/s. For "x ps rms per edge" ask the source instead,
        `carrier(..., jitter=dict(rj=x_ps * fs / 1e12))` (in samples), which moves each edge once
        before the edge shaper."""
        return self._add("timing", **params)

    def ssc(self, **params):
        """Spread-spectrum clocking — triangular clock-frequency modulation (EMI reduction).
        params: f_ssc (Hz), spread (fraction), profile('down'|'up'|'center')."""
        return self._add("ssc", **params)

    def supply_coupling(self, **params):
        """Power-supply / PDN coupling — correlated AM + PSIJ from a supply rail. params:
        f_ripple_hz, am_depth, psij_ps, supply(optional array)."""
        return self._add("supply_coupling", **params)

    def intra_pair_skew(self, **params):
        """Differential-mode signal after intra-pair (P/N) skew / gain imbalance — closes the
        differential eye. params: skew_ps, gain_imbalance. (For the full P/N pair and
        common-mode, use physics.differential_pair.)"""
        return self._add("intra_pair_skew", **params)

    def open_drain(self, **params):
        """The line voltage of an open-drain bus: a driven fall to a resistive divider, and an RC
        rise through the pull-up. Place it directly after the carrier -- it is what the bus does to
        the driver's intent, before anything else acts on the line.

        params: r_pullup_ohm, c_bus_f (both required), v_dd, r_sink_ohm, v0, center.

        The rise is the edge such a bus specifies, and it follows from R and C rather than from a
        rise-time knob: tr(30-70 %) = 0.8473 * Rp * Cb. `physics.rc_tau_for_rise_time` inverts that
        if you have the specified rise time and want the resistor. Raise Cb far enough and the line
        stops reaching the input-high threshold inside a bit, which is how these buses actually
        fail and which a symmetric slow-edge model cannot produce.

        `second=` adds a SECOND driver sharing this net -- a bare carrier spec (e.g.
        ``second=dict(kind="nrz", n_ui=32, seed=9)``) or a sub-chain (a `Signal`; see
        `crosstalk` for the form), with its own on-resistance `r_sink_b_ohm`
        (defaults to `r_sink_ohm`). This resolves the wired-AND at the ANALOG level: when both
        devices sink together the target is the divider against their PARALLEL on-resistance, an
        analog mid-level dominated by whichever sink is stronger -- not the logic-level OR
        `bus.open_drain`/`combine_drivers` give a boolean carrier.

        The sink decision thresholds each incoming carrier at the MIDPOINT of its OWN
        excursion, so a `dc` carrier -- any level, any sign -- straddles nothing and never
        sinks; only a carrier that actually toggles drives the bus. If NEITHER device ever
        sinks the op warns, since the line then does exactly nothing for the whole record.

        `others=[dict(source=..., r_sink_ohm=...), ...]` adds any number of further sinks beside
        `second=`, each with its own source (a carrier spec or a sub-chain, as `second`) and its
        own on-resistance (default `r_sink_ohm`). The line resolves every device that is pulling
        as parallel conductances against the pull-up, so each device has its own settled low,
        v_dd * r_k / (r_k + r_pullup) (`physics.open_drain_low_v`), two at once give the lower
        parallel level, and the rise after the last release is Rp * Cb. That is the shape of a
        shared bus with a controller and several targets, or a target stretching the clock; see
        the I2C-like bus in docs/COOKBOOK.md."""
        _check_open_drain_others(params)
        return self._add("open_drain", **params)

    def lossy(self, **params):
        """Lossy channel. params: length_in, tand, causal, loss_db+loss_at_ghz (real units), or
        trend=(a,b,c) -- the whole fitted |S21| curve rather than one anchor point, which is what
        a real board's loss SHAPE needs (see `physics.lossy_channel`).

        `method="auto"|"overlap"` applies the channel in BLOCKS instead of one whole-record
        transform: measured at 1 M samples, peak memory falls from about 4.6x the record to
        1.2x, which is what decides whether a deep record renders in a GUI at all. It is not the
        default because the two paths differ by about 1e-5 of peak-to-peak -- a behaviour change
        by this repo's own gate, not round-off -- so it is recorded in the recipe and replays on
        the path it was rendered with. See `physics.apply_transfer`.

        On an I/Q record the same law is read at fc_hz + f -- the channel's baseband
        equivalent, so `loss_at_ghz` still means RF and the grid need not hold the carrier
        (`wfmsynth.baseband`; `method` is then refused).

        The record's first and last samples are HELD: the line was at the first sample's value
        before the record and stays at the last one after it, so a record idling at a level
        comes out at that level times the channel's DC gain, with no false edge at either end
        (0.48.0; `physics.zero_edges()` pads with zeros instead)."""
        return self._add("lossy", **params)

    def sparam(self, **params):
        """Measured S-parameter channel. params: path=<.sNp file> (+ ports=(2,1), or a
        mixed-mode pairing -- ports="13_24"/"12_34" or ports=((1,3),(2,4)), passed through
        exactly as `sparam.touchstone_channel` documents; plus n_ports, mode, term, check, and
        z0 -- renormalize the file's own reference impedance to a stated system impedance
        first, if they differ; default None is the file's own, unchanged), or
        freqs=[Hz] + s21=[complex]. band/dc/band_tol/linear/guard forward to either form.
        Reproduces resonances/structure the analytic model can't.

        A MEASURED TIME-DOMAIN RESPONSE is a channel too: step=[...] (the response to a unit
        step) or pulse=[...] + symbol_s= (to one rectangular symbol), sampled every dt_s
        seconds -- the fit's grid, which need not be the record's -- with its first sample at
        t0_s from the edge (negative for a precursor). A pulse becomes a step by its running
        sum at the symbol's spacing, never by dividing by the symbol's spectrum, whose zeros
        would put a fake echo one symbol late. The step holds its last value past the window
        (that sets the DC gain) and warns if it had not settled. Its fit quality is provenance:
        `.annotate(fit_rms=..., split_half=...)`. See `sparam.response_channel`.

        `method="auto"|"overlap"` trades a ~1e-5 behaviour change for a large cut in peak
        memory -- see `Signal.lossy` and `physics.apply_transfer`.

        On an I/Q record the file is read at fc_hz + f: a transfer measured around the
        carrier is applied to the envelope as it is (`wfmsynth.baseband`)."""
        for k in ("step", "pulse"):            # a response is a list of numbers in the recipe
            if k in params and not isinstance(params[k], list):
                params[k] = [float(v) for v in np.asarray(params[k], float).ravel()]
        return self._add("sparam", **params)

    def cascade(self, path, **params):
        """A CASCADED channel: `path` is a list of `{"line": {...}}` / `{"disc": {"gamma": g}}` /
        `{"file": {"path": "x.s2p"}}` sections in physical order from driver to receiver, so each
        reflection is generated where it sits and its echo is attenuated by the segment it
        actually traverses. Replaces `lossy` + `reflect` for a path with structure — do not stack
        it on them. params: node ('load' far-end, 'source' driver-plane reverse wave), and
        method ('auto'/'overlap' for the block path -- see `physics.apply_transfer`).
        See `wfmsynth.sparam.cascade_channel`."""
        return self._add("cascade", path=path, **params)

    def network(self, **params):
        """A STATIC BRANCHED NETWORK with lossy lines, solved in the frequency domain and probed
        at one node: the arriving waveform is the one driver's Thevenin level, and the op
        returns the voltage at `probe`. `net`'s vocabulary (nodes, `r`/`c`/`l` elements,
        drivers) plus a `line` element, so a description moves between the two solvers:

            .network(nodes=["tx", "j", "a", "b"],
                     elements=[{"id": "t0", "kind": "line", "a": "tx", "b": "j",
                                "z0_ohm": 50.0, "length_in": 3.0},
                               {"id": "ta", "kind": "line", "a": "j", "b": "a",
                                "z0_ohm": 50.0, "length_in": 1.5},
                               {"id": "tb", "kind": "line", "a": "j", "b": "b",
                                "z0_ohm": 50.0, "length_in": 0.4},       # a stub
                               {"id": "ra", "kind": "r", "a": "a", "b": "gnd", "ohm": 50.0},
                               {"id": "cb", "kind": "c", "a": "b", "b": "gnd", "farad": 2e-12}],
                     drivers=[{"id": "tx", "node": "tx", "ohm": 50.0}],
                     probe="a")

        A line takes `z0_ohm`, `td_ps` or `length_in`, and the loss of `sparam.line` -- its
        propagation IS that section's, so one matched line is `cascade` to round-off. LTI: it
        sizes a lead-in like any channel. A node held only by capacitors, a loop with no DC
        resistance, rails, a second driver and a schedule are refused by name. params: nodes,
        elements, drivers, probe, method. See `wfmsynth.network`."""
        return self._add("network", **params)

    def net(self, **params):
        """A SHARED NET as one channel stage -- several drivers, switched terminations, one
        solve. A `cascade` is a series 2-port chain with one source and one probe; a real shared
        net is not that, and turnaround, contention and a weaker driver holding a level against
        a stronger one have no expression as a chain.

            .net(nodes=["bus"], rails={"vdd": 3.3},
                 elements=[{"id": "rp", "kind": "r", "a": "bus", "b": "vdd", "ohm": 885.0},
                           {"id": "cb", "kind": "c", "a": "bus", "b": "gnd", "farad": 400e-12}],
                 drivers=[{"id": "d0", "node": "bus", "volts": 0.0, "ohm": 20.0, "state": "hiz"}],
                 follow="d0")                       # the carrier drives d0's state

        params: nodes, rails, elements, drivers, schedule, holds, agents, rest, probe, follow,
        on_when.

        `follow` names the driver whose STATE the incoming waveform sets, thresholded at the
        midpoint of its own excursion -- `open_drain_line`'s rule, and with one node and one
        driver this op reproduces that function to 2.2e-15 (pinned in `tests/test_net.py`).
        `schedule` is a plain list of `{"t_s", "id", "state"}` events in ABSOLUTE seconds, so a
        protocol, traffic or fault generator can produce one without this op knowing about it.
        An event may also carry `g` (conductance, siemens) or `src` (a driver's level, volts).

        `holds` + `agents` are that schedule's AUTHORED form -- "who held the net when", and
        what holding it does -- compiled by `wfmsynth.scenario.schedule`. The recipe stores the
        compact pair rather than the events, so what is recorded is what was meant, and the
        same hold list is the label (`scenario.hold_windows`). Several parties holding at once
        need no special case: they are parallel drivers, which the solve already resolves.

        A DRIVER MAY BRING ITS OWN CHAIN. `source=` on a driver makes its Thevenin level a
        waveform rather than the fixed `volts` -- its own levels, edge rate and timing
        impairments, rendered on this grid and injected through its own scheduled output
        conductance:

            .net(..., drivers=[
                   {"id": "host", "node": "sda", "ohm": 60.0, "state": "hiz",
                    "source": {"ops": Signal(grid=g).carrier("cmos", v_lo=0.0, v_hi=3.3,
                                                             f_hz=4e5, duty=0.5, tr_s=8e-9),
                               "volts": True}},
                   {"id": "tgt", "node": "sda", "ohm": 30.0, "state": "hiz",
                    "source": {"kind": "nrz", "n_ui": 64, "seed": 5, "volts": [0.0, 1.8]}}])

        A source body is exactly one of `from="chain"` (the waveform arriving at this op, so
        this driver IS the chain), `ops=` (its own op list, or a `Signal` to take it from),
        `from=<recipe>` (another record, with its own seed) or a carrier spec by `kind=` -- the
        sub-chain form every parameter that holds a signal takes (see `crosstalk`). `volts` is
        REQUIRED and says the level domain: `True` for a chain already in volts, or `[lo, hi]`
        to map the +/-1 carrier convention onto those two volts. Without it a normalised carrier
        would make a driver a thousand times too weak and the solve would be perfectly correct
        about it. Each driver's randomness is namespaced by its id, so one `Signal(seed=)` moves
        the whole record and no two drivers share a draw.

        With every driver carrying its own source the net can be the FIRST op -- nothing has to
        arrive at it, and its length comes from the grid.

        Exact, not integrated: between events the network is constant and is solved in closed
        form, so there is no step size and no accuracy that decays over a long record. A moving
        source does not change that -- only `b` moves, carried through the same eigenbasis by a
        zero-order-hold recurrence, and an interval across which nothing moves is routed back to
        the closed form so a constant source equals a constant `volts` bit-for-bit. Lumped R and
        C only in this tier -- see `wfmsynth/net.py` for what is deferred and why."""
        # `Hold`, `Agent` and a `Signal` used as a driver's source chain are convenient to
        # author and are not JSON. A recipe is provenance only if it serialises, so they are
        # flattened HERE, on the way in, rather than left to fail at `json.dumps` time in
        # whatever wrote the archive.
        from . import scenario as SC
        if "drivers" in params:
            params["drivers"] = [_flatten_driver(d, self) for d in params["drivers"]]
        if "holds" in params:
            params["holds"] = [SC.Hold.from_dict(h).to_dict() for h in params["holds"]]
        if "agents" in params:
            params["agents"] = {str(k): SC.Agent.from_dict(v).to_dict()
                                for k, v in dict(params["agents"]).items()}
        return self._add("net", **params)

    def holders(self, holds, channels, idle):
        """A CHANNEL PER HOLDER on a shared bus: each driver's turns through its own channel,
        and the parked bus with its own physics.

            bus = (Signal(seed=1, grid=g).carrier("nrz", n_ui=4096)
                   .holders(holds=[Hold("host", 0.2e-6, 1.1e-6), Hold("dev", 1.4e-6, 2.0e-6)],
                            channels={"host": Signal().sparam(path="host.s2p"),
                                      "dev": Signal().cascade(path=[...]).lossy(loss_db=3.0,
                                                                              loss_at_ghz=4)},
                            idle={"level": 0.0, "tau_s": 2e-9}))

        The waveform arriving here is the bus's drive -- whoever is driving it. `holds` says who
        held the bus when (`scenario.Hold`, the same list `scenario.hold_windows` labels from),
        and each holder's turns, taken relative to the idle level, go through that holder's
        own channel; the bus is their sum plus the idle level. So a reflection that belongs to
        one driver's channel appears in that driver's bursts and nowhere else, and a holder's
        ringing tail runs on past its hold into whatever comes next, as it does on the wire.

        `channels` maps every holder to a STAGE: a `Signal` with no source, or ``{"ops":
        [...]}``, made of linear time-invariant ops (`sparam`, `cascade`, `lossy`, `reflect`,
        `filter`, ...) -- superposition is only the bus if each channel is linear. ``{"ops":
        []}`` is the drive as it is. A channel for a holder that never holds in this record is
        allowed: the bus's parties need not all speak in every record.

        `idle` is required, because a parked bus has its own physics rather than a driver's:
        ``{"level": v}`` is the level the bus sits at when nobody holds it, and ``"tau_s"``
        the time constant it relaxes there with once let go (0, the default, is at once; a
        high-Z bus decaying to its termination is its R*C). The relaxation goes through the
        releasing holder's channel and stops when anyone takes the bus.

        With one holder holding the whole record and ``idle={"level": 0.0}`` this is that
        holder's channel applied to the record, bit for bit (tests/test_holders.py). Two
        parties holding at once is contention, which a sum would add rather than resolve:
        it is refused, and a `net` solves it. Holds are absolute times, so this op takes no
        lead-in, like `net`. See `wfmsynth.bus.holder_drives`."""
        from . import scenario as SC
        holds = [SC.Hold.from_dict(h).to_dict() for h in holds]
        if not isinstance(channels, dict):
            raise ValueError(f"holders: channels maps each holder to its channel, "
                             f"{{'host': Signal().sparam(...), ...}}; got "
                             f"{type(channels).__name__}")
        chans = {}
        for who, c in channels.items():
            if isinstance(c, Signal):
                c = {"ops": SUB._signal_ops(c, self, f"holders: channel {who!r}")}
            chans[str(who)] = {"ops": _holder_ops(who, c)}
        _holders_idle(idle)
        return self._add("holders", holds=holds, channels=chans, idle=dict(idle))

    def reflect(self, **params):
        """Multi-reflection, LUMPED: one round-trip delay, one Gamma, no positional structure —
        every echo pays whatever loss was applied before this op, once. Correct for a line
        mismatched at both ends and nowhere else; for a path with discontinuities at different
        distances use `cascade`. params: td_frac | td_samples | td_ps, gamma_s, gamma_l,
        n_bounce, node.

        READ `gamma_s` AS "SOURCE", NOT AS "SECONDS". It is the reflection coefficient at the
        SOURCE (driver) end and `gamma_l` the one at the LOAD (receiver) end — both
        dimensionless, between -1 and 1. Everywhere else in this library a `_s` suffix means
        seconds (`tr_s`, `tau_s`, `width_s`), and these two are the exception, sitting next to
        a `td_ps` that really is a time. A reflection coefficient has no units."""
        return self._add("reflect", **params)

    def resonant_reflect(self, **params):
        """A resonant discontinuity (frequency-dependent Γ, a stub/open that resonates).
        params: td_ps + f0_ghz (with grid) or td_frac + f0_frac, q, gamma0."""
        return self._add("resonant_reflect", **params)

    def crosstalk(self, **params):
        """Crosstalk from one aggressor. params: coupling, kind('fext'|'next'), td_frac,
        aggressor.

        `aggressor` is a bare carrier spec (``aggressor=dict(n_ui=512, seed=9)``, an `nrz` unless
        it names a `kind`) -- or a SUB-CHAIN, when the aggressor is a signal with a chain of
        its own, "the neighbouring lane after its own channel":

            lane = (Signal(grid=g).carrier("nrz", n_ui=512, seed=9)
                    .lossy(loss_db=6.0, loss_at_ghz=8.0))
            sig = Signal(seed=1, grid=g).carrier("nrz", n_ui=512).crosstalk(aggressor=lane)

        Every parameter that takes a signal takes the same three things (`wfmsynth.subchain`):

          a Signal            its chain becomes PART OF THIS RECORD -- rendered on this grid and
                              drawing from this record's seed, so one seed moves everything.
                              Stored in the recipe as ``{"ops": [...]}``.
          {"ops": [...]}      the same, written as data.
          {"from": recipe}    ANOTHER RECORD as recorded, with its own seed (a `Signal.recipe()`,
                              a `Signal`, or the path of a saved recipe, which is read and
                              embedded so the record still replays with no extra files).

        Nothing is resampled or cut to fit: a sub-chain that does not render this record's
        length at this record's sample rate is refused by name. Its randomness is namespaced by
        the parameter holding it -- ``crosstalk/1/aggressor/jitter/0`` -- which `roles()` lists
        and `contrast()` re-rolls; `summary()` prints the tree and `subchain(namespace)` returns
        the sub-chain's waveform exactly as it was used."""
        return self._add("crosstalk", **params)

    def crosstalk_matrix(self, **params):
        """Multiple aggressors from a coupling vector, ASYNCHRONOUS by default. params:
        couplings=[...], kind, baud_offsets, seeds, synchronous, aggressors.

        By default it MANUFACTURES its aggressors -- one `nrz` per coupling, at a seed and a
        baud offset -- which is right when the neighbours are unknown traffic. When they are
        known, give them: `aggressors=[...]` is one sub-chain per coupling (a `Signal`,
        ``{"ops": [...]}`` or ``{"from": recipe}``; see `crosstalk`), each coupled exactly as a
        manufactured one would be. Their timing is then their own, so `baud_offsets`, `seeds`
        and `synchronous` are refused alongside it. The four lanes of one transmitter with a
        cabling standard's coupling budget are `multipair`."""
        return self._add("crosstalk_matrix", **params)

    def hybrid_echo(self, **params):
        """Own transmit leaking into own receive on a bidirectional pair: a scaled, delayed,
        filtered copy of a DIFFERENT stream. NOT a reflection of the received signal, which is
        why `reflect` cannot express it -- `reflect` of silence is silence.
        params: isolation_db, td_ps, f_hp_hz | f_hp_frac, own=dict(carrier spec)."""
        return self._add("hybrid_echo", **params)

    def multipair(self, **params):
        """ONE observed channel of a four-pair link: the chain so far is the wanted signal and
        this sums in the seven other streams a probe on that pair also sees -- own transmit
        through the hybrid, near-end crosstalk from the three local lanes, far-end crosstalk
        from the three remote ones. That is not an approximation of the measurement; it is what
        a differential probe on one pair of a live link measures.

        params: echo_db, echo_td_ps, echo_f_hp_hz, next_db, next_td_ps, fext_db (each a LOSS in
        dB, amplitude convention; omitted or inf switches that mechanism off and the op is then
        the identity), plus pattern/levels/n_ui/tr_frac/local_seed/remote_seed for the aggressor
        lanes. `wfmsynth.quinary.CLAUSE_40_BUDGET` is a worked budget with its provenance."""
        return self._add("multipair", **params)

    def ac_couple(self, **params):
        """AC-coupling. params: fc_frac | fc_hz."""
        return self._add("ac_couple", **params)

    def digitize(self, **params):
        """Scope digitization -- the CONVERTER. params: n_out, snr_db (noise vs signal span) |
        noise_rms (absolute noise floor), bits + full_scale (the converter's real depth and
        range), interleave=dict(m_cores, gain_mm, ...), enob (legacy).

        `bits` and `noise_rms` are the two mechanisms, and they are not the same thing: `bits`
        is the converter's discrete lattice, `noise_rms` the continuous noise+distortion that
        sets its SINAD. A published ENOB is the second, not the first -- turn one into the
        other with `instrument.converter_noise_rms`. `enob` is the old single knob that does
        both jobs at once and gets the record's structure wrong; it still works."""
        return self._add("digitize", **params)

    def store(self, **params):
        """The instrument's EXPORT step: write the record as integer codes. params: bits,
        full_scale (omit to range the vertical to this acquisition), headroom, clip.

        This is not `digitize` twice. `digitize` is the converter, in the middle of the chain;
        every DSP stage after it (the selected-bandwidth filter above all) smears its lattice
        back into a continuum. `store` is the lattice the FILE is on, and it is what gives a
        real capture its noise floor -- see `instrument.store_record`."""
        return self._add("store", **params)

    def trigger(self, **params):
        """A triggered acquisition: find a condition on the record so far and keep the window a
        scope would, `pre_s` before the trigger to `post_s` after it.

            Signal(seed=1, grid=long_grid).carrier("nrz").lossy(loss_db=6).trigger(
                pre_s=1e-9, post_s=4e-9)

        The grid is the LONG render; this op shortens the record to the window. Each window is
        a slice of the long render, unresampled, so the crossing sits at `pre_s` to within half
        a sample and `realize()` reports exactly where.

        params: pre_s, post_s (required, seconds);
                condition "edge" (default) | "width" | "runt";
                level (default: midway between the record's extremes), slope "rising" |
                "falling" | "either", hysteresis;
                width_s=[min, max] for "width"; runt_level for "runt";
                holdoff_s; jitter_s (rms trigger jitter, role `trigger/<i>`);
                n_segments (windows laid end to end: `x.reshape(n_segments, -1)`);
                average (triggers averaged into each window);
                on (a sub-chain: the waveform the condition is looked for ON when the trigger
                input is another channel -- `on=clock` cuts this record where the clock
                fires. In a `Channels` record, a shared stage holding
                `trigger(on=Signal().use("clk"), ...)` gives every channel that uses it the
                same windows).

        Refused, with the render length that would do: no trigger found, or too few for
        `n_segments * average`. After an `acquire` it triggers on the acquired record, as a
        digital-trigger scope does. See `wfmsynth.trigger` for the arming rules and the ground
        truth each trigger emits."""
        return self._add("trigger", **params)       # checked there, by `TRIG.check_chain`

    def events(self, kind, on="symbols", **params):
        """Place a localized mechanism on the current waveform (a needle, not a
        systemic LTI stage). ``kind`` is the mechanism, ``on`` is the targeting
        policy — they are independent. See ``wfmsynth.events``.

        kind: runt | glitch | ring | overshoot | undershoot | nonmonotonic |
              droop | slow_edge
        on:   symbols | edges | pattern | aggressor | intervals | poisson | times

        Placement knobs: indices, count, fraction, every, which ('rising'|
        'falling'|'both'), min_run, motif, intervals, rate_hz, times, samples,
        aggressor (array or carrier dict), n_ui, symbols, transitions_only.
        Mechanism knobs: severity, amp, floor, hold_frac, f0_hz, tau_s, q, zeta,
        cycles, depth, polarity, tr_factor, width.

        Drawn placements use role stream ``events/{i}`` so they are reproducible
        and contrast-re-rollable. Realized times come from ``realize()`` /
        ``event_list()``, not from this spec."""
        if "n_ui" not in params:
            car = next((o for o in self.ops if o["op"] in ("carrier", "symbols", "coded")), None)
            if car is not None:
                # the source's symbol count, whether it is a carrier's `n_ui`, a literal symbol
                # list, or a named pattern's recorded `length`
                params = dict(params, n_ui=_source_n_ui(car))
        return self._add("events", kind=kind, on=on, **params)

    def with_lead_in(self, lead_in=True, lead_out=None):
        """Choose how much history the record has before its first sample. Chainable; returns self.

        A RECORD IS A WINDOW ON A SIGNAL THAT WAS ALREADY RUNNING, and by default (0.49) that is
        what you get: the chain is rendered with a measured stretch of the same signal's history
        ahead of the record (and as much after it as the chain reaches forward), and only the
        window is handed back. Without it every stage with memory answers a turn-on at sample 0
        -- MEASURED on a 12 dB, 16 GBd PRBS7 link acquired at 80 GSa/s, the first pattern repeat
        was 491 mV off the later ones on a 0.8 V swing, and the third repeat still 8.5 mV off.
        You do not need to call this to get that; call it to change it.

          (not called)           RUNNING: a measured lead-in whenever this chain can take one;
                                 otherwise the record renders exactly as before 0.49, and
                                 `lead_plan()` is None. The recipe stores what was resolved.
          lead_in=True / "auto"  REQUIRE one: measured, and a ValueError naming the reason when
                                 this chain cannot take one.
          lead_in=<int>          that many samples, honoured as given (rounded up to a whole UI).
          lead_in=0 / None       none: the record is the link SWITCHING ON at sample 0 -- the
                                 right model of a power-up, and byte-identical to a pre-0.49
                                 render of the same recipe.
          lead_out=None          as far as the chain reaches forward; an integer overrides.

        HOW LONG. The larger of `physics.response_extent` on the chain's own combined impulse
        response (-100 dB below its peak) and the SOURCE's own settling, `LEAD_SOURCE_TR * tr`,
        which no impulse probe can see. Capped at one record (an explicit "auto" warns when the
        cap bites). `lead_plan()` reports the lengths, the measurement behind them and what the
        render costs, without rendering.

        WHAT DOES NOT CHANGE. The window holds exactly the symbols the record holds without a
        lead-in, and the guard holds the symbols that preceded them (`LeadPlan.history`), so
        `ground_truth()`, event anchors and a bit-error count against `carrier_symbols` are
        unchanged. Events are placed on the window, and `acquire()` stores exactly the window.
        The line before the guard sits at the pattern's DC level, which is what makes a short
        guard enough against a channel's slow tail (see `_lead_history`).

        WHAT DOES. The samples near the record's head (that is the point), and every random draw,
        because the render is longer: a jittered or noisy record draws different numbers than it
        did before 0.49. Anything whose phase is counted from the record's start (SSC, periodic
        jitter, a supply tone) starts mid-cycle, because the link was already running.

        WHERE THE DEFAULT DOES NOT APPLY, nothing is invented and the record renders exactly as
        before 0.49 (`lead_plan()` is None): the default renders history only where it is KNOWN
        and the guard can be MEASURED -- a pattern carrier (`nrz`, `pam4`, `pam<N>`) whose
        preceding symbols are recoverable, on a chain that stays real-valued. So not an analog,
        CMOS or captured source, an explicit `symbols`/`coded` stream (whose history is the
        caller's), an `iq`/`ofdm` burst or an optical field, a chain inside a multi-channel record
        or a segment, or a chain holding an op placed at an absolute time or sized as a fraction of
        the record (`_LEAD_REJECT` / `_LEAD_RELATIVE`). `with_lead_in()` on those either applies
        the explicit form (an explicit stream is then taken to repeat; `LeadPlan.history` says so)
        or raises the reason."""
        self.lead_in = 0 if lead_in is None else lead_in
        self.lead_out = lead_out
        return self

    def _lead_explicit(self):
        """True when a lead-in was ASKED FOR (not the default), which is what a sub-chain, a
        multi-channel record and a segment refuse."""
        return (bool(self.lead_in) and self.lead_in != RUNNING) or self.lead_out is not None

    def lead_plan(self):
        """The resolved `LeadPlan` for this Signal's lead-in, or None when the record has none --
        either because it was turned off or because, by default, this chain cannot take one.
        Reports the guard lengths, the measurement behind them, the extended geometry and which
        history was rendered WITHOUT rendering, so a caller can see (and a dataset can record)
        what a render is about to pay for."""
        return self._lead_resolve()[0]

    def _lead_resolve(self):
        """``(plan or None, reason or None)``. In the default RUNNING mode a chain that cannot
        take a lead-in resolves to ``(None, why)`` instead of raising."""
        soft = self.lead_in == RUNNING
        if soft:
            why = self._lead_refusal()
            if why is not None:
                return None, why
            spec_in = "auto"
        else:
            spec_in = self.lead_in
        if not spec_in and not self.lead_out:
            return None, "off"
        n, n_ui, quantum, q_ui = _lead_source_geometry(self.ops, self.grid)
        if self.grid is not None and getattr(self.grid, "segments", None):
            raise ValueError("lead_in: a segmented grid's anchors are resolved from the record's "
                             "start, which a lead-in moves; not supported")
        _lead_check_ops(self.ops)
        src0 = self.ops[0]
        reach_src = _lead_source_reach(src0, n, n_ui)
        # The floor is what no probe can see: the source's own settling, and any op whose memory is
        # known in closed form rather than measurable.
        floor = max(reach_src, _lead_analytic_reach(self.ops, self.grid))
        meas = pre = None
        if spec_in in (True, "auto") or self.lead_out in (True, "auto"):
            meas, pre = _lead_reach(self.ops, self.grid, self.seed, n)     # ONE probe for both
        L, kl, meas = _lead_size(spec_in, self.ops, self.grid, self.seed, n, quantum,
                                 measured=meas, floor=floor, warn=not soft)
        if self.lead_out is not None:
            T, kt, _ = _lead_size(self.lead_out, self.ops, self.grid, self.seed, n, quantum,
                                  measured=meas, floor=floor, warn=False)
        elif spec_in in (True, "auto"):
            # FORWARD reach only: the chain's measured pre-cursor, and the source's own edge
            # shaping when it is zero-phase. A causal chain needs no guard after the record, so
            # it does not pay for one.
            fwd = max(pre, 0 if src0.get("causal") else reach_src, _LEAD_TAIL_MIN)
            T, kt = _lead_quantum(min(fwd, n), quantum)
        else:
            T, kt = L, kl                    # an explicit length: the same after as before
        if L == 0 and T == 0:
            return None, "off"
        stream = src0["op"] in ("symbols", "coded") or _is_data_carrier(src0)
        if stream:
            # one quantum AHEAD of the history the guard was sized for, at each end, whose
            # SAMPLES are set to the pattern's DC level once the source has rendered it (`_run`):
            # the line every stage takes as the past (and future) is then the running link's DC,
            # and the sized history is all real (see `_lead_history`)
            kl, kt = kl + (1 if kl else 0), kt + (1 if kt else 0)
            L, T = kl * quantum, kt * quantum
        if self.lead_out is None:
            kt = _lead_smooth_tail(n, L, kt, quantum)
            T = kt * quantum
        lead_ui, tail_ui = kl * q_ui, kt * q_ui
        n_ext = L + n + T
        src = dict(src0)
        src["n"] = n_ext
        history = dc = None
        if stream:
            sym, history, dc = _lead_history(src0, n_ui, lead_ui, tail_ui)
            if soft and history != "true":
                return None, "the symbols before the record could not be recovered"
            src = {k: v for k, v in src0.items()
                   if k in ("tr_frac", "causal", "jitter", "_unit", "_prov")}
            src.update(op="symbols", symbols=list(sym), n=n_ext)
            src["jitter"] = _scaled_jitter(src0, n_ui, n_ui + lead_ui + tail_ui, ui0=lead_ui)
            if src["jitter"] is None:
                del src["jitter"]
        elif src0["op"] == "carrier":
            # an analog carrier asked for explicitly: the record is extended forward, as before
            src["n_ui"] = n_ui + lead_ui + tail_ui
        ops = [src] + [dict(o) for o in self.ops[1:]]
        for o in ops[1:]:
            if o["op"] in _LEAD_ANCHORED:
                o["_k0"] = L          # its phase is counted from the window's first sample
        import dataclasses
        grid = None if self.grid is None else dataclasses.replace(self.grid, n=n_ext)
        return LeadPlan(lead=L, tail=T, lead_ui=lead_ui, tail_ui=tail_ui, measured=meas,
                        floor=floor, n=n, n_ui=n_ui, n_ext=n_ext, quantum=quantum, ops=ops,
                        grid=grid, history=history, dc=dc,
                        pad=quantum if stream else 0), None

    def _lead_refusal(self):
        """Why this chain cannot be rendered with a lead-in BY DEFAULT, or None when it can. The
        default is narrower than an explicit request: it renders only history it KNOWS (a pattern
        carrier whose preceding symbols are recoverable) on a chain whose guard it can MEASURE
        (one that stays real-valued), and never invents either."""
        if not self.ops:
            return "no source"
        src = self.ops[0]
        if src["op"] in ("symbols", "coded"):
            return ("the source is an explicit symbol stream, whose history is not known -- "
                    "with_lead_in() renders it as repeating (its own tail as its history)")
        if not _is_data_carrier(src):
            return (f"the source is {src['op']}({src.get('kind', '')!r}), whose timing is counted "
                    f"from the record's start; only a pattern's history is rendered by default "
                    f"(an explicit with_lead_in() still applies to an analog carrier)")
        if self.within is not None:
            return "a chain inside a multi-channel record is rendered on that record's grid"
        try:
            n, n_ui, _, _ = _lead_source_geometry(self.ops, self.grid)
            if self.grid is not None and getattr(self.grid, "segments", None):
                return "a segmented grid's anchors are counted from the record's start"
            _lead_check_ops(self.ops)
            doms = DOMAIN.trace(self.ops, self.grid)
        except ValueError as e:
            return str(e)
        if any(d[0] != DOMAIN.REAL for d in doms):
            return ("the chain leaves the real domain, and the guard is measured on a real "
                    "record -- size an I/Q or optical chain's lead-in explicitly")
        if not _history_known(src, n_ui):
            return (f"the symbols before the record cannot be recovered for pattern "
                    f"{src.get('pattern')!r}; with_lead_in() renders the window's own "
                    f"continuation instead")
        return None

    def rendered_lead(self, streams=None):
        """``(x_extended, plan)`` — the WHOLE lead-in render, guard included, and the plan that
        sized it; ``(waveform(), None)`` when no lead-in is set.

        This is the audit hook: `waveform()` hands back ``x_extended[plan.window]`` and throws the
        rest away, and the rest is where the turn-on, a zero-phase stage's missing pre-cursor and
        any still-circular stage's wrap live. Look at it rather than taking the mechanism's word
        for it -- and range nothing to it."""
        plan = self.lead_plan()
        if plan is None:
            return self._run(streams, _top=True), None
        if streams is not None:
            self = TOL.redrawn(self, streams)     # as `_run` does; the plan is the sibling's
            plan = self.lead_plan()
        return self._run(streams, _extended=True, _plan=plan), plan

    def _run(self, streams=None, collect_events=False, _extended=False, _plan=None, _x=None,
             _events=(), _carrier=None, _delay_s=0.0, _top=False):
        # `_top` is set only by the PUBLIC renders (`waveform`, `realize`, `rendered_lead`): the
        # default RUNNING lead-in applies to a record, never to a chain rendered inside another
        # one (a sub-chain, a channel, a segment), which keeps that chain's own grid.
        # `_delay_s` delays the SOURCE's output (op 0) by a fraction of a sample: where a
        # `ws.Segments` occurrence falls between the scope's samples (`wfmsynth.segments`)
        from .events import EventList
        if streams is not None and _plan is None:
            self = TOL.redrawn(self, streams)     # a re-rolled unit/* role is a sibling record
        st = streams if streams is not None else self._streams(collect_events)
        if _plan is not None:
            plan = _plan
        elif (_top or getattr(self, "_record", False)
              or (self.lead_in != RUNNING and self._lead_explicit())):
            plan = self.lead_plan()
        else:
            plan = None
        ops = self.ops if plan is None else plan.ops
        grid = self.grid if plan is None else plan.grid
        win = None if plan is None else plan.window
        if plan is not None:
            st = _WindowedStreams(st, plan)     # the window draws what the record without history draws
            if self.ops[0]["op"] == "carrier" and plan.ops[0]["op"] == "symbols":
                _warn_default_n_ui(self.ops[0], self.grid)   # the carrier op it replaced would have
        x = _x                                  # a shared chain applied by `use` starts from one
        # `_events` are those already on the waveform `_x` arrives with, so that an op here
        # which re-times events (a `trigger`) moves or drops them with its own
        sink = list(_events) if collect_events else None
        if collect_events:
            st = SUB.Namespaced(st, "", sink)       # so a sub-chain's events reach this list
        # where the chain starts: on its grid's domain, or -- a shared stage applied by `use`
        # -- on whatever the waveform it is handed is; a `use` in it is whatever it names
        was = None if _x is None else DOMAIN.held(_x, grid)
        if _carrier is not None:                # ... a field, about the carrier it came with
            was = (was[0], _carrier)
        rec = getattr(st, "record", None)
        doms = DOMAIN.trace(ops, grid, start=was,
                            expand=None if rec is None else rec.rec.expand)
        TRIG.check_chain(ops)
        TOL.refuse_per_segment(ops)
        TOL.refuse_pending_select(ops)
        for i, op in enumerate(ops):
            if i:
                was = doms[i - 1]
            elif was is None:
                was = (DOMAIN.of(grid), getattr(grid, "fc_hz", None))
            name = op["op"]
            # a channel stated at RF needs the centre the envelope has reached (`baseband`)
            at_now = (name in DOMAIN.MIXERS or name in _RATE_NOW
                      or (name in _CENTRE_NOW and was[0] == DOMAIN.IQ))
            if at_now or name == "trigger":
                # the rate the record is at NOW, which after an `acquire` or a decimating
                # `downconvert` is not the synthesis grid's: what a mixer needs, and anything
                # stated in Hz or seconds (a corner, a delay, a crossing's time)
                now = (None if grid is None and name in _RATE_NOW
                       else _grid_now(ops[:i], grid, x, *was))
            if name == "trigger":
                x = _op_trigger(x, op, st, now, i, sink=sink)
            elif name == "law":
                x = _op_law(x, op, st, now, i, sink=sink)
            elif name in _CARRIER_NOW and was[0] == DOMAIN.OPTICAL:
                x = _EXEC[name](x, op, st, now, i, carrier=was[1])
            elif at_now:
                x = _EXEC[name](x, op, st, now, i)
            elif name == "use":                # a stage it names acts in the domain reached
                x = CH.use(x, op["name"], st, dom=was[0], carrier=was[1])
            elif win is not None and name == "events":
                x = _events_on_window(x, op, st, grid, i, win, sink)
            elif win is not None and name == "acquire":
                # the stored record IS the window: sampled from the window's first instant, with
                # the front end run over the history ahead of it
                if sink:
                    from .stages import window_events
                    sink[:] = window_events(sink, win, grid.fs)
                x = _op_acquire(x, op, st, grid, i, t0_samples=win.start, win=win)
                win = None                       # already delivered; nothing left to slice
            elif collect_events and name == "events":
                x = _op_events(x, op, st, grid, i, sink=sink)
            elif win is not None and name in _LEAD_WINDOW_RANGED:
                x = _EXEC[name](x, op, st, grid, i, win=win)   # range the vertical to the window
            else:
                x = _EXEC[name](x, op, st, grid, i)
            if i == 0 and plan is not None and plan.pad:
                x = np.array(x, copy=True)             # the line's DC, ahead of the history
                if plan.lead:
                    x[:plan.pad] = plan.dc
                if plan.tail:
                    x[-plan.pad:] = plan.dc
            if i == 0 and _delay_s:
                from . import joins as JN
                x = JN.delay(x, _delay_s, grid.fs, fc_hz=getattr(grid, "fc_hz", None))
                if sink:
                    EV.shift(sink, _delay_s, grid.fs, len(x))
            if sink and name in _RESTORES:
                # the labels follow the samples onto the stored record: its rate, its length
                was_fs, now_fs = (_stored_rate(ops[:k], float(grid.fs), int(grid.n),
                                               peak_ok=True)[0] for k in (i, i + 1))
                EV.rescale(sink, now_fs / was_fs, x.shape[-1], now_fs)
            if doms[i][0] in DOMAIN.COMPLEX and not np.iscomplexobj(x):
                raise ValueError(f"{op['op']} (op {i}) returned a real array for a complex "
                                 f"baseband record: it dropped the imaginary part. An op "
                                 f"listed in wfmsynth.domain.ACCEPTS for 'iq' or 'optical' "
                                 f"must return complex samples.")
        if x is None:
            raise ValueError("empty Signal: add a carrier first")
        if win is not None:
            if len(x) != plan.n_ext:
                raise ValueError(f"lead_in: the chain returned {len(x)} samples for a "
                                 f"{plan.n_ext}-sample render, so the window cannot be sliced out")
            if not _extended:
                x = x[win].copy()
                if sink:                                   # a comparator's transitions, on
                    from .stages import window_events      # the delivered window's own clock
                    sink = window_events(sink, win, grid.fs)
        if collect_events:
            return x, EventList(sink, n=len(x), grid=self.grid)
        return x

    def waveform(self, streams=None):
        """Execute the recipe -> samples. Deterministic given (seed, ops, grid). Pass a
        `Streams` (e.g. from `Streams(seed).reroll(...)`) to re-roll selected factors
        while holding all others bit-identical — `contrast()` wraps the common case."""
        return self._run(streams, _top=True)

    def stored_grid(self, x):
        """The `Grid` that describes what `waveform()` actually RETURNED, which is not always
        `self.grid`.

            x = sig.waveform()
            ws.eye_height(x, sig.stored_grid(x), levels=2)       # not sig.grid

        `self.grid` is the SYNTHESIS grid: the rate and length the chain was built on. An
        `acquire` stores at its own rate, and `digitize(n_out=)` resamples, so after either of
        those the synthesis grid no longer describes the record in your hand. Handing it to a
        measurement is not an error anyone sees -- `measure` reads `samples_per_ui` off it, so
        the fold happens at the wrong symbol period and returns a plausible number. MEASURED on
        an 80 -> 40 GSa/s acquisition: `eye_height` reads 0.6184 against the true 0.5896, a
        4.9 % error, silently. That is what this exists to remove, and why it takes the rendered
        record rather than being a property: it CHECKS.

        The length it derives from the ops must equal the length you hand it. If it does not,
        this raises rather than returning a grid it cannot justify -- an op whose effect on the
        rate is not modelled here must fail loudly, since the whole point is to stop a wrong
        timebase from travelling silently into a measurement."""
        n_have = len(x) if hasattr(x, "__len__") else int(x)
        fs, n = _stored_rate(self.ops, float(self.grid.fs), int(self.grid.n))
        if n != n_have:
            raise ValueError(
                f"stored_grid: derived {n} samples from this chain's ops but the record has "
                f"{n_have}. An op here changes the record length in a way stored_grid does not "
                f"model, so it cannot state the rate either. Build the grid explicitly: "
                f"Grid(fs=<stored rate>, baud={self.grid.baud!r}, n={n_have}).")
        # the domain and centre frequency the record ENDS in, which a mixer may have changed
        dom, fc = DOMAIN.trace(self.ops, self.grid)[-1] if self.ops else (DOMAIN.REAL, None)
        return Grid(fs=fs, baud=self.grid.baud, n=n_have, domain=dom, fc_hz=fc)

    def realize(self, streams=None):
        """One-pass ``(waveform, EventList)`` — use this when an external segmenter
        needs both the samples and the realized event times."""
        return self._run(streams, collect_events=True, _top=True)

    def event_list(self, streams=None):
        """Realized events (sample / UI / seconds) for every ``.events()`` op."""
        return self.realize(streams)[1]

    def event_mask(self, streams=None):
        """Per-sample support of every realized event (1 = modified)."""
        return self.realize(streams)[1].mask()

    def roles(self):
        """The re-rollable random factors in this signal, as role names — the valid
        arguments to `contrast()`. Deterministic channel/reflection ops draw no
        randomness and so contribute none. A toleranced parameter (`ws.tol`, `ws.corners`)
        contributes `unit/<op index>/<parameter>`, or `unit/<group>` when it is grouped.

        The list is EXACTLY what this record draws from: a role is listed only when the op's
        parameters make it draw (`store` with a `dither_lsb`, `acquire` with a noise floor,
        clock jitter or interleave, `tia` with a `thermal_rms`, a carrier with `rj` jitter),
        so every name here moves samples when re-rolled and nothing is drawn under a name that
        is not here. A `{"from": recipe}` sub-chain is a pinned record: its noise is listed and
        can be re-rolled by name; its toleranced parts are not listed, because `unit()` and
        `contrast("unit/*")` do not move a pinned record."""
        out = []
        for i, op in enumerate(self.ops):
            out.extend(_op_roles(op, i))
        return out + SUB.roles(self) + TOL.roles(self.ops)

    def summary(self):
        """The chain as text, one op per line with its parameters -- and each SUB-CHAIN indented
        under the parameter that holds it, headed by its namespace:

            Signal  seed=1  fs=6.4e+10 Hz, baud=1.6e+10, n=4096
              0  carrier    kind='nrz', n_ui=1024
              1  crosstalk  coupling=0.1
                   aggressor  [crosstalk/1/aggressor]
                     0  carrier  kind='nrz', n_ui=1024, seed=9
                     1  lossy    loss_db=6.0, loss_at_ghz=8.0

        The namespace is the prefix of that sub-chain's role names in `roles()` and the argument
        `subchain()` takes. A long value prints as its size and a long number to six figures;
        the recipe has the values. A toleranced parameter (`ws.tol`) prints the value this unit
        drew, followed by its role: `r_source=1043.7 (unit/1/r_source)`."""
        return SUB.tree(self)

    def subchains(self):
        """``{namespace: Signal}`` for every sub-chain this signal holds, nested ones included."""
        return SUB.children(self)

    def subchain(self, path, streams=None):
        """The waveform of the sub-chain at namespace `path` EXACTLY as it is rendered inside
        this record -- the aggressor that was coupled, the message that modulated -- so the
        second signal is ground truth too rather than something to re-derive. Pass the same
        `streams` as `waveform()` to follow a re-roll. For a `net` driver (`net/<idx>/<id>`)
        this is its chain's own output, before the driver's `volts` maps it."""
        return SUB.render_at(self, path, streams)

    def contrast(self, *factors, seed=None):
        """A sibling waveform with ONLY the named factors re-rolled and every other
        factor bit-identical — a valid contrastive pair / clean ablation. `factors` are
        role names from `roles()`; `seed` makes the re-roll reproducible. `"unit/*"` is every
        toleranced parameter at once: another unit under the same noise (`unit(seed)` returns
        that unit as a Signal, with its values in the recipe).

        A name that matches no randomness in this record is refused: re-rolling it would
        return the record unchanged, which reads as "this factor does not matter". A name
        that IS an op's role, on an op whose parameters draw nothing from it (`jitter/0` on a
        carrier with no `rj`, `store/2` without dither), is accepted as it always was and
        warns that the sibling is the record again; `roles()` does not list it."""
        self._alone("contrast()", "Re-roll through the record: rec.contrast('<chain>/<role>').")
        st = Streams(self.seed).reroll(*factors, seed=seed)
        x = self.waveform(streams=st)
        idle = st.idle(self.roles())
        if idle:
            raise ValueError(f"contrast: {idle} names no randomness this record draws, so the "
                             f"sibling would be this record again. roles() lists what can be "
                             f"re-rolled: {self.roles()}")
        _warn_undrawn("contrast", st, self.roles())
        return x

    def ground_truth(self, levels=None):
        """Ground-truth labels MEASURED from this signal's waveform (never read off the
        knobs): eye height under both definitions, the realized sampling phase, and the
        realized integer-symbol alignment — reconstructing the transmitted stream from the
        recipe so per-symbol statistics compare the right pairs across a channel's group
        delay. `levels` defaults from the carrier: 2 for NRZ, N for pam<N>."""
        from .measure import ground_truth as _gt
        car = next((o for o in self.ops if o["op"] == "carrier"), None)
        tx = None
        if car is not None:
            tx = P.carrier_symbols(car["kind"], car.get("n_ui", 32),
                                   car.get("seed", 1), car.get("pattern", "legacy"))
            if levels is None:
                mk = re.fullmatch(r"pam(\d+)", str(car["kind"]))
                levels = int(mk.group(1)) if mk else 2
        return _gt(self.waveform(), self.grid, tx=tx, levels=levels or 4)

    def recipe(self):
        """A JSON-serializable dict: engine version, seed, grid, and the ordered ops
        with their exact knob values. This IS the ground truth for the waveform."""
        from wfmsynth import __version__
        self._alone("recipe()", "The recipe that reproduces it is the record's: rec.recipe().")
        r = {"wfmsynth_version": __version__, "seed": int(self.seed),
             "ops": [dict(o) for o in self.ops]}
        # The RESOLVED lead-in, and only when there is one: the default is stored as "running"
        # when this chain takes a lead-in and not at all when it does not, so a recipe without
        # the key always means "no lead-in" -- which is what every recipe written before 0.49
        # means, and why those replay (and hash) exactly as they did. "running" replays through
        # the same default path, so a replay says exactly what the original render said.
        if self.lead_in == RUNNING:
            if self._lead_refusal() is None:
                r["lead_in"] = RUNNING
        elif self.lead_in:
            r["lead_in"] = self.lead_in
        if self.lead_out is not None:
            r["lead_out"] = self.lead_out
        if self.grid is not None:
            g = self.grid
            r["grid"] = {"fs": g.fs, "baud": g.baud, "n": g.n, "v_full": g.v_full}
            # only for a complex baseband record, so a real record's JSON -- and its sha256 --
            # is byte-identical to what it was before the domain existed
            if g.domain != DOMAIN.REAL:
                r["grid"]["domain"] = g.domain
                r["grid"]["fc_hz"] = g.fc_hz
        return r

    def stage_kinds(self, domains=False):
        """The stage kind of each op, in order (source/shape/supply/channel/instrument).

        `domains=True` returns ``(kind, domain)`` pairs instead, the domain being what the
        record is AFTER that op -- 'real', 'iq' or 'optical' -- so a chain's mixers show as
        the points where it changes: ``[('source', 'iq'), ('shape', 'real'), ...,
        ('instrument', 'iq')]``, and an optical link reads ``[('source', 'real'),
        ('shape', 'optical'), ('channel', 'optical'), ('instrument', 'real')]`` from `eo` to
        `photodetect`. The last pair's domain is what `waveform()` returns."""
        kinds = [op_kind(o["op"]) for o in self.ops]
        if self.ops and self.ops[0]["op"] in ("awgn", "spur"):
            kinds[0] = "source"               # with no signal under it, it is one
        if not domains:
            return kinds
        return [(k, d) for k, (d, _) in zip(kinds, DOMAIN.trace(self.ops, self.grid))]

    def canonical(self):
        """A new Signal with the ops homed into canonical stage-kind order (a stable sort). The
        default `waveform()` runs in insertion order and is unchanged; this is the opt-in Fabric
        view where cross-kind authoring order commutes by construction."""
        s = Signal(seed=self.seed, grid=self.grid, lead_in=self.lead_in, lead_out=self.lead_out)
        s.ops = canonicalize(self.ops)
        return s

    def to_json(self):
        """Canonical, key-sorted JSON string of the recipe — a stable serialization for
        hashing, diffing and content-addressing. Two Signals with the same ops/grid/seed
        (regardless of construction order) produce byte-identical JSON."""
        import json
        return json.dumps(self.recipe(), sort_keys=True)

    def sha256(self):
        """Stable content hash of the recipe: the identity of this synthesis program. Because
        `(recipe, seed) -> waveform` is deterministic, equal hashes guarantee equal samples."""
        import hashlib
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    @classmethod
    def from_recipe(cls, r):
        """Reconstruct a Signal from a recipe; `.waveform()` reproduces bit-for-bit.

        A recipe may be WRITTEN with tolerances in place of numbers (`wfmsynth.tolerance`);
        they are drawn here under the recipe's seed. One whose values are already resolved --
        anything `recipe()` returned -- draws nothing.

        WARNS if the recipe was written by a version whose numerics differ for an op it
        contains. `recipe()` has always recorded `wfmsynth_version`, and this never read it,
        which made the record write-only provenance -- see `NUMERIC_CHANGES`."""
        if "channels" in r and "ops" not in r:
            raise ValueError("Signal.from_recipe: this recipe has several channels, so it is "
                             "not one Signal. ws.Channels.from_recipe(recipe).waveforms() "
                             "renders all of them.")
        if "segments" in r and "ops" not in r:
            raise ValueError("Signal.from_recipe: this recipe is a segmented acquisition of "
                             "many occurrences, not one Signal. "
                             "ws.Segments.from_recipe(recipe).waveform() renders it.")
        grid = Grid(**r["grid"]) if r.get("grid") else None
        s = cls(seed=r["seed"], grid=grid, lead_in=r.get("lead_in"), lead_out=r.get("lead_out"))
        ops = TOL.resolve_ops([dict(o) for o in r["ops"]], r["seed"])
        for o in ops:                       # the same gate the builders go through: a recipe
            OPKEYS.check(o.get("op"), o)    # carrying a dead parameter says what it is not
        # a recipe that ASKED for a guard before 0.49 renders a different one now; "running"
        # cannot appear in a recipe that old, so it is no evidence of drift
        asked = r.get("lead_in") not in (None, 0, RUNNING) or bool(r.get("lead_out"))
        _warn_on_numeric_drift(r.get("wfmsynth_version"), ops,
                               extra=("lead_in",) if asked else ())
        if ops:                             # a hand-written recipe may leave the domain to
            s.grid = DOMAIN.follow(s.grid, ops[0])        # its source, as a builder may
        s.ops = ops
        return s


def rederive_anchor(anchor, grid):
    """Resolve a symbolic time-anchor to an absolute sample index on a (single-segment) grid —
    the one function that lowering and rendering both call to turn a fault's *when* into a
    sample. `anchor` is a dict with exactly one of: ``sample`` (index), ``t`` (seconds),
    ``frac`` (fraction of the record), or ``ui`` (unit intervals; needs baud). The
    piecewise/aperiodic generalization (named segments, landmarks) extends this later without
    changing the single-segment result."""
    if grid is None:
        raise ValueError("rederive_anchor needs a grid")
    if "sample" in anchor:
        return int(round(anchor["sample"]))
    if "t" in anchor:
        return int(round(grid.to_samples(anchor["t"])))
    if "frac" in anchor:
        return int(round(anchor["frac"] * grid.n))
    if "ui" in anchor:
        spu = grid.samples_per_ui
        if spu is None:
            raise ValueError("a 'ui' anchor needs baud set on the grid")
        return int(round(anchor["ui"] * spu))
    raise ValueError(f"unknown anchor spec {anchor!r} (use sample/t/frac/ui)")


# A recipe is this project's central claim: "a record's ground truth is not its samples, it is
# the ordered list of ops that produced them." That claim is only as good as an op's numerics
# staying put -- and once, they did not.
#
# 0.41.0 (#53) inverted `de_emphasis_taps`' sign convention, because every specification quotes
# de-emphasis as a NEGATIVE dB and this library had it positive. That was the right fix for a
# caller. It is silent for a stored recipe: `de_emphasis(db=3.5)` rendered as de-emphasis under
# 0.40.0 and as PRE-emphasis under 0.41.0 -- the transmitter shaping of that record inverted,
# and it replays without complaint.
#
# `recipe()` has recorded `wfmsynth_version` all along and nothing ever read it, which made the
# field write-only provenance. This table is what reads it. Each entry is the version in which
# an op's numerics CHANGED, so a recipe written before that version, containing that op, is
# warned about by name.
#
# ADD AN ENTRY whenever a change moves an op's output beyond the byte-identity band. That is the
# running cost of the guarantee, and it is small beside a record that silently means something
# else than it says.
NUMERIC_CHANGES = (
    ("0.41.0", "de_emphasis",
     "the sign convention was inverted so that NEGATIVE db means de-emphasis, matching how "
     "every specification quotes it (#53). A recipe written before 0.41.0 with a positive `db` "
     "asked for de-emphasis and now renders as PRE-emphasis; negate it to preserve the intent."),
    ("0.43.0", "net",
     "a schedule event is placed by snapping its time onto a sample boundary it is within a "
     "billionth of a sample of, instead of a bare ceil (#73). A GENERATED schedule -- `t0 + "
     "i*dt`, the normal case -- has times like 250.00000000000003 samples, which the old rule "
     "put one sample late depending on how the generator accumulated. Affected recipes shift "
     "the odd switching instant by one sample; `net` was never in a tagged release, so this "
     "can only reach a recipe rendered from main between 2026-10-19 and 0.43.0."),
    ("0.46.0", "carrier/square",
     "each edge is placed at its own time to a fraction of a sample, instead of on the next "
     "sample after it. A square whose period or duty is not a whole number of samples had "
     "every edge late by a different amount, one sample peak to peak, and one whose edges "
     "are all on samples had the odd edge one sample late through rounding of the phase. "
     "Affected recipes move by up to one sample at each such edge; a record whose edges were "
     "all on samples and correctly placed is unchanged bit for bit."),
    ("0.46.0", "carrier/cmos",
     "each edge is placed at its own time to a fraction of a sample, instead of on the next "
     "sample after it, exactly as for `square` in the same release. Affected recipes move by "
     "up to one sample at each edge that is not on a sample, or that rounding had put one "
     "sample late; a record whose edges were all on samples and correctly placed is unchanged "
     "bit for bit."),
    *(("0.48.0", op,
       "each symbol edge is placed at its own time to a fraction of a sample, instead of on "
       "a whole sample. A record whose samples per UI is not a whole number had the grid's "
       "rounding as up to one sample of sawtooth timing error (14.4 ps rms at 20 GSa/s and "
       "40.00061 samples per UI), and `jitter=` under a sample was quantised to whole "
       "samples (a floor of about half a sample rms, 25 ps at 20 GSa/s). A record with a "
       "whole number of samples per UI and no `jitter=`, or whose displaced edges all fall "
       "on samples, is unchanged bit for bit.")
      for op in ("carrier/nrz", "carrier/pam4", "carrier/pam3", "carrier/pam5", "carrier/pam8",
                 "symbols", "coded")),
    *(("0.50.0", op,
       "a down spread now slows the clock and an up spread speeds it, as their names say (#71). "
       "The accumulated phase advance was applied as a delay, so 'down' (0 to -spread) moved "
       "every edge EARLY -- a clock 0.25 % fast at 0.5 % -- and 'up' the reverse. A recipe with "
       "profile='down' or 'up' renders the opposite drift now; 'center' moves only by the sign "
       "of its zero-mean wander; a `timing` op without `ssc=` is unchanged.")
      for op in ("ssc", "timing")),
)

# 0.48.0: a record that idles at a level starts there (#100). One text, one entry per op it
# reaches, so a recipe is warned about exactly the ops it holds.
_STEADY_START = (
    "a record that idles at a level no longer opens on a false edge. The stage used to start as "
    "if the input before the record were zero: a ring, a sag at BOTH ends (a zero-phase channel), "
    "an echo that had not arrived, a filter charging up from zero. It now takes the line to have "
    "been at the first sample's value before the record and to stay at the last one after it. A "
    "record that starts and ends at exactly zero is unchanged bit for bit; any other moves in "
    "the first and last samples (by the whole level at the worst) and, for a response with a long "
    "tail, by a small and falling amount further in (see docs/COMPATIBILITY.md).")
NUMERIC_CHANGES += tuple(
    ("0.48.0", op, _STEADY_START) for op in (
        "lossy", "sparam", "cascade", "reflect", "resonant_reflect", "probe", "ctle", "tx_ffe",
        "de_emphasis", "rx_ffe", "hybrid_echo", "multipair", "crosstalk/next",
        "crosstalk_matrix/next", "scope/gaussian"))
NUMERIC_CHANGES += (
    ("0.51.0", "cascade",
     "a `line` section stated by its delay (`td_ps=`) with a pinned loss (`loss_db=` at "
     "`loss_at_ghz=`) now carries that loss. With no length the law's length was zero, so the "
     "section was lossless and the pinned loss was silently ignored; a pinned loss does not "
     "depend on length, so none is needed. A section with `length_in=` or `loss_length_in=`, "
     "or without `loss_db=`, is unchanged."),)
NUMERIC_CHANGES += (
    ("0.48.0", "digitize",
     "`n_out=` resamples with the record's end samples held past its ends, not zeros (#100). "
     "A record that idles at a nonzero level no longer gets a false edge at its first and last "
     "samples; a record that starts and ends at exactly zero is unchanged. Without `n_out=` "
     "the op is unchanged."),
    ("0.48.0", "capture",
     "`resample=True` resamples with the record's end samples held past its ends, not zeros "
     "(#100). A capture that idles at a nonzero level no longer gets a false edge at its first "
     "and last samples; one that starts and ends at exactly zero is unchanged. Without "
     "`resample=True` the op is unchanged."),
    ("0.48.1", "delay",
     "a CONSTANT fractional `by` is applied as one fixed FIR (#104) instead of a kernel rebuilt "
     "at every sample from `arange(n) - d*fs`, whose rounding grew with the sample index. Same "
     "taps, same held ends, same stated error; the samples differ by that rounding, up to "
     "about 2e5 eps of the record's peak at 70 000 samples (4e-11 for a record near 4), and by "
     "a few eps where the fraction is a dyadic one (0.25, 0.5). A whole-sample delay and a "
     "signal-valued `by` are bit-identical."),
    # Keyed on the recipe's own `lead_in`/`lead_out`, not on an op: a recipe WITHOUT them means
    # "no lead-in" now as it always did, and replays bit for bit.
    ("0.49.0", "lead_in",
     "a recipe that asked for a lead-in renders it differently (#109). A carrier's guard now holds "
     "the symbols that PRECEDED the window instead of extending the pattern forward, so the "
     "window holds the same symbols as the record without a lead-in (before, it held "
     "symbols[lead_ui:]); the guard opens and closes at the pattern's DC level; an 'auto' guard "
     "after the record is only as long as the chain reaches forward; and `Jitter.f_pj` keeps its "
     "physical frequency. Render with 0.48.x to reproduce the original record."),
)


def _version_tuple(v):
    """``(major, minor, patch)`` from a version string, ignoring any suffix. ``None`` when it
    cannot be parsed, which is treated as "cannot tell" rather than as "old"."""
    if not v:
        return None
    parts = []
    for chunk in str(v).split(".")[:3]:
        # the LEADING run of digits, not every digit in the chunk: "0rc1" is release candidate 1
        # of patch 0, and collecting all its digits would read it as patch 1 -- which would make
        # a release candidate compare as NEWER than the release it precedes.
        digits = ""
        for c in chunk:
            if not c.isdigit():
                break
            digits += c
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) if parts else None


def _ops_present(ops):
    """What a `NUMERIC_CHANGES` entry can name: every op at any depth, ``<op>/<kind>`` for one that
    states a kind, and ``carrier/<kind>`` for every carrier of that kind ANYWHERE in the recipe -- the source, a sub-chain, a bare
    carrier spec (``gate=dict(kind="square", ...)``), a `net` driver's source. A change to
    one kind of carrier must not warn every recipe that has a carrier at all."""
    present = set()

    def walk(v):
        if isinstance(v, dict):
            kind = v.get("kind")
            name = v.get("op")
            if isinstance(name, str):
                # every op at ANY depth -- a sub-chain held by a parameter included -- and, for
                # one that states a kind (`crosstalk(kind="next")`), `<op>/<kind>`
                present.add(name)
                if isinstance(kind, str):
                    present.add(f"{name}/{kind}")
            if isinstance(kind, str) and (v.get("op") == "carrier" or "op" not in v):
                present.add(f"carrier/{kind}")
            if v.get("op") == "pass_fet":
                # its gate is a square whether or not the spec says so, or is there at all
                gate = v.get("gate") or {}
                if isinstance(gate, dict) and "ops" not in gate and "from" not in gate:
                    present.add(f"carrier/{gate.get('kind', 'square')}")
            for w in v.values():
                walk(w)
        elif isinstance(v, (list, tuple)):
            for w in v:
                walk(w)

    walk(list(ops))
    return present


def _warn_on_numeric_drift(recipe_version, ops, extra=()):
    """Warn when a recipe predates a change to the numerics of an op it contains.

    Silent when the recipe records no version -- recipes predating the field are not evidence of
    anything, and warning on every one of them would teach people to filter this out -- when the
    version cannot be parsed, and when the recipe is already at or past the change."""
    from wfmsynth import __version__
    have = _version_tuple(recipe_version)
    if have is None:
        return
    present = _ops_present(ops) | set(extra)
    running = _version_tuple(__version__)
    for changed_in, op, what in NUMERIC_CHANGES:
        # a build older than the change cannot have rendered it differently: an entry for a
        # version not yet reached (an unreleased one, or an install whose metadata lags) is silent
        if running is not None and _version_tuple(changed_in) > running:
            continue
        if op in present and have < _version_tuple(changed_in):
            warnings.warn(
                f"this recipe was written by wfmsynth {recipe_version} and contains {op!r}, "
                f"whose numerics changed in {changed_in}: {what} Rendering it with "
                f"{__version__} will not reproduce the original record.",
                RuntimeWarning, stacklevel=3)


def op_params(recipe, op, which=None, chain=None):
    """The parameters of one op in a recipe -- the labelling route for `dataset()`.

        y = np.array([op_params(r, "lossy")["loss_db"] for r in recipes])
        op_params(rec.recipe(), "lossy", chain="data")      # a several-channel recipe

    This is a one-liner by hand (`[o for o in r["ops"] if o["op"] == "lossy"][0]`) and it is
    worth a function for one reason: that `[0]` silently takes the FIRST match. A chain with two
    `lossy` stages -- a package and a board, which is an ordinary thing to model -- would label
    every record from whichever happened to come first, and the labels would look fine. Here
    that is an error naming the count, and `which=` resolves it deliberately. A `Channels`
    recipe has several chains: `chain=` names the one, and may be left off when only one of
    them holds the op.

    Raises `KeyError` when the op is absent, rather than returning None for a caller to index
    into: a missing label should stop a dataset build, not become a null in a training set."""
    if "channels" in recipe and "ops" not in recipe:
        named = {**recipe["channels"], **recipe.get("shared", {})}
        holds = [n for n, c in named.items() if any(o.get("op") == op for o in c["ops"])]
        if chain is None and len(holds) > 1:
            raise ValueError(
                f"this recipe has several chains and {holds} each hold a {op!r} op. Pass "
                f"chain=<name> to say which.")
        if chain is not None and chain not in named:
            raise KeyError(f"no chain {chain!r} in this recipe; it has: {list(named)}")
        if chain is None and not holds:
            raise KeyError(f"no {op!r} op in any chain of this recipe; its chains are: "
                           + ", ".join(f"{n} ({sorted({o.get('op') for o in c['ops']})})"
                                       for n, c in named.items()))
        recipe = named[chain if chain is not None else holds[0]]
    elif chain is not None:
        raise ValueError(f"chain={chain!r} names a chain of a several-channel recipe, and "
                         f"this recipe is one Signal's.")
    ops = [o for o in recipe.get("ops", []) if o.get("op") == op]
    if not ops:
        present = sorted({o.get("op") for o in recipe.get("ops", [])})
        raise KeyError(f"no {op!r} op in this recipe; it has: {present}")
    if which is None:
        if len(ops) > 1:
            raise ValueError(
                f"this recipe has {len(ops)} {op!r} ops, so {op!r} does not name one set of "
                f"parameters. Pass which=0..{len(ops) - 1} to say which.")
        which = 0
    return dict(ops[which])


def dataset(build, n, seed=0):
    """Ground-truth dataset builder. `build(rng)` returns a Signal (sample its knobs from
    `rng` however you like — the SAMPLED values are baked into the Signal's ops, hence
    recorded). Returns (X, recipes): X is (n, L) stacked waveforms, recipes is a list of n
    per-sample recipes. Each waveform is exactly reproducible from its recipe. An I/Q record
    is stacked as complex64; a builder that returns a `ws.Channels` gives ``{name: (n, L)}``,
    one stack per channel, and one recipe per record.

    WHERE `y` COMES FROM: the recipe, not a list you keep alongside. There is deliberately no
    label argument, because the sampled knob values are already baked into the ops — so the
    label is READ BACK from the same artifact that reproduces the record, and cannot drift out
    of alignment with it:

        def build(rng):
            loss = float(rng.uniform(4.0, 16.0))            # the knob IS the label
            return (Signal(seed=int(rng.integers(1 << 30)), grid=g)
                    .carrier("nrz", n_ui=n_ui, pattern="prbs13", causal=True,
                             seed=int(rng.integers(1 << 30)))
                    .lossy(loss_db=loss, loss_at_ghz=12.5, causal=True))

        X, recipes = dataset(build, 200, seed=0)
        y = np.array([op_params(r, "lossy")["loss_db"] for r in recipes])

    The tempting alternative — appending to a list inside `build` — is order-dependent and
    silently misaligns the day anything filters, reshards or reorders the set. `X[i]` and
    `recipes[i]` are the same record by construction; a side list is only the same record by
    habit. See `op_params`.

    For a label that is a MEASURED property rather than a requested one (a realised eye height,
    a realised rise time), measure it from `X[i]` — `measure.attributes` — rather than reading
    the knob. The two differ, and that difference is exactly where silent label noise comes
    from; `examples/ground_truth.py` is about that distinction.

    Each waveform is written into `X` as it is rendered rather than collected first. The
    collected form held every record at float64 AND the float32 copy -- 12 bytes per sample at
    peak where 4 will do -- so a dataset large enough to be worth building was the case it
    handled worst. MEASURED at 64 records of 131072 samples: peak falls from 100 MB to 35 MB,
    and the records themselves are identical (the rendering order, and therefore every RNG
    draw, is unchanged)."""
    if int(n) < 1:
        raise ValueError(f"dataset: n must be at least 1, got {n}")
    rng = np.random.default_rng(seed)
    sigs = [build(rng) for _ in range(n)]
    X = None
    # A dataset is many records through (usually) the same channel, which is exactly the case
    # `physics.response_cache` exists for -- bit-exact, and bounded to this loop so the storage
    # it costs is released with it. See the comment above `_RESPONSE_CACHE`.
    with P.response_cache():
        for i, s in enumerate(sigs):
            several = isinstance(s, CH.Channels)
            got = s.waveforms() if several else {None: s.waveform()}
            if X is None:
                X = {k: np.empty((n, len(w)), np.complex64 if np.iscomplexobj(w) else np.float32)
                     for k, w in got.items()}
            for k, w in got.items():
                L = X[k].shape[1]
                X[k][i] = w[:L] if len(w) >= L else np.pad(w, (0, L - len(w)))
            del got
    X = X if several else X[None]
    return X, [s.recipe() for s in sigs]
