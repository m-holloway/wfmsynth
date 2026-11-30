"""A record is a window on a signal that was already running (GitHub #109).

Before 0.49 every record began as the link switching on at sample 0: each stage held the first
sample as the line's history, so a stage with memory answered a step no running link has. On a
12 dB, 16 GBd PRBS7 link acquired at 80 GSa/s the first pattern repeat was 491 mV off the later
ones on a 0.8 V swing -- and `with_lead_in()`, the existing cure, refused any chain with
`acquire()` or `events()` in it, which is most of them.

These tests pin the cure as the DEFAULT, and pin what it must not change: the symbols in the
window, where events land, what a recipe without a lead-in key means, and what happens where a
lead-in cannot apply.
"""
from __future__ import annotations

import numpy as np
import pytest

import wfmsynth as ws
from wfmsynth import compose as C
from wfmsynth import physics as P

# ---------------------------------------------------------------- the trial from the issue
BAUD, TR_S = 16e9, 20e-12
FS = 10 / TR_S                       # 500 GSa/s synthesis grid
FS_STORE = 80e9
REPS = 16
N_UI = 127 * REPS
N = int(round(N_UI * FS / BAUD))     # 63,500
L = int(round(N * FS_STORE / FS))    # 10,160 stored samples
SPP = L // REPS                      # 635 stored samples per pattern period
G = ws.Grid(fs=FS, baud=BAUD, n=N, v_full=0.8)


def _link(**acq):
    return (ws.Signal(seed=7, grid=G)
            .carrier("nrz", pattern="prbs7", n_ui=N_UI, tr_frac=0.35, causal=True, seed=11)
            .lossy(loss_db=12.0, loss_at_ghz=8.0, causal=True)
            .acquire(ws.AcquisitionProfile(sample_rate_hz=FS_STORE, record_length=L,
                                           input_bandwidth_hz=33e9, **acq)))


def _repeat_error_v(x):
    """Largest |repeat k - last repeat| over the record, in volts, per repeat."""
    r = (np.asarray(x, float) * 0.4)[:SPP * REPS].reshape(REPS, SPP)
    return np.abs(r - r[-1]).max(axis=1)


def test_by_default_the_first_repeat_matches_the_last():
    err = _repeat_error_v(_link().waveform())
    assert err[0] < 50e-6, f"first repeat {err[0] * 1e3:.3f} mV off the last"
    assert err[:-1].max() < 50e-6


def test_power_on_is_still_available_and_is_what_the_trial_saw():
    err = _repeat_error_v(_link().with_lead_in(0).waveform())
    assert err[0] > 0.4, "the switch-on record should open with the measured 491 mV transient"


def test_power_on_is_byte_identical_to_a_pre_0_49_render():
    """`lead_in=0` is the old code path, untouched: a recipe without a lead-in key replays it."""
    r = _link().recipe()
    r.pop("lead_in")
    old = ws.Signal.from_recipe(r)
    assert np.array_equal(old.waveform(), _link().with_lead_in(0).waveform())


def test_the_plan_reports_true_history_and_no_tail_for_a_causal_chain():
    plan = _link().lead_plan()
    assert plan is not None and plan.history == "true"
    assert plan.lead >= plan.measured
    # a causal chain reaches nothing forward, so its tail is the minimum (one quantum of DC pad
    # and the floor) plus at most what makes the whole render an FFT-friendly length
    least = max(C._LEAD_TAIL_MIN, plan.quantum) + plan.quantum
    assert plan.tail - least <= plan.n_ext // 16, "the tail paid for more than a friendly length"
    assert P.next_smooth_length(plan.n_ext) == plan.n_ext


def test_the_guarded_render_is_a_friendly_length_so_whole_record_stages_stay_fast():
    """A guard of whole UI on a 2**k record is rarely 5-smooth, and a stage that transforms at
    the render's own length (`probe_loading`) is several times slower, and warns, at a length with
    a large prime factor. The tail absorbs the difference; the window is unchanged."""
    import warnings
    s = _link().probe(c_load_f=0.5e-12)
    plan = s.lead_plan()
    assert P.next_smooth_length(plan.n_ext) == plan.n_ext
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        y = s.waveform()
    assert y.shape == s.with_lead_in(0).waveform().shape
    assert plan.dc == pytest.approx(1 / 127)          # PRBS7: 64 ones, 63 zeros


def test_the_recipe_stores_what_was_resolved_and_replays_exactly():
    s = _link()
    r = s.recipe()
    assert r["lead_in"] == "running"
    assert np.array_equal(ws.Signal.from_recipe(r).waveform(), s.waveform())


# ---------------------------------------------------------------- what must not change
G2 = ws.Grid(fs=160e9, baud=10e9, n=16 * 127 * 4)      # 16 samples/UI, 4 PRBS7 periods


def _src(pattern="prbs7", kind="nrz", n_ui=127 * 4, grid=G2, **kw):
    return ws.Signal(seed=3, grid=grid).carrier(kind, pattern=pattern, n_ui=n_ui, seed=5,
                                                tr_frac=0.3, **kw)


@pytest.mark.parametrize("pattern", ["prbs7", "prbs9", "prbs31"])
def test_the_window_holds_the_same_symbols_as_a_record_without_a_lead_in(pattern):
    """The guard is HISTORY, not a different record: away from the head the two renders agree
    sample for sample, so `ground_truth()` and any count against `carrier_symbols` are unchanged.
    prbs9 and prbs31 are longer than the record, so their history comes from the generator."""
    a = _src(pattern).waveform()
    b = _src(pattern).with_lead_in(0).waveform()
    assert _src(pattern).lead_plan().history == "true"
    head = 16 * 8
    assert np.allclose(a[head:-head], b[head:-head], atol=1e-12)


def test_a_pattern_without_recoverable_history_is_left_alone_unless_asked():
    """The default renders only history it KNOWS. A rejection-sampled PAM3 has none it can
    recover, so it renders as before; asked for explicitly, it gets the window's own continuation
    and the plan says so."""
    s = _src("uniform", kind="pam3")
    assert s.lead_plan() is None
    assert s.copy().with_lead_in().lead_plan().history == "wrapped"


def test_an_explicit_symbol_stream_is_the_callers_and_is_not_extended_by_default():
    step = ws.Signal(seed=3, grid=G2).symbols([-1.0] * 254 + [1.0] * 254, tr_frac=0.3)
    assert step.lead_plan() is None
    assert np.array_equal(step.waveform(), step.copy().with_lead_in(0).waveform())


def test_an_explicit_symbol_stream_asked_to_repeat_is_its_own_history():
    syms = list(P.carrier_symbols("nrz", 127, 5, "prbs7")) * 4
    s = ws.Signal(seed=3, grid=G2).symbols(syms, tr_frac=0.3).lossy(loss_db=6.0, loss_at_ghz=5.0,
                                                                    causal=True).with_lead_in()
    plan = s.lead_plan()
    assert plan.history == "true"
    x = np.asarray(s.waveform())
    per = 16 * 127
    # The guard is capped at one record here (the channel's measured extent is longer than this
    # 8,128-sample record), so a residual of the slow tail is left: MEASURED 1.5e-4 of span. The
    # switch-on record, for scale, is off by 0.1 of span.
    assert np.abs(x[:per] - x[-per:]).max() < 3e-4 * np.ptp(x)
    y = np.asarray(s.copy().with_lead_in(0).waveform())
    assert np.abs(y[:per] - y[-per:]).max() > 30 * np.abs(x[:per] - x[-per:]).max()


def test_periodic_jitter_keeps_its_physical_frequency():
    """`Jitter.f_pj` is in cycles PER RECORD, so the extended render must scale it."""
    src = {"op": "carrier", "jitter": {"pj": 0.5, "f_pj": 3.0}}
    assert C._scaled_jitter(src, 100, 250)["f_pj"] == pytest.approx(7.5)
    assert C._scaled_jitter({"op": "carrier"}, 100, 250) is None


# ---------------------------------------------------------------- events and acquire
def _labelled():
    return (_src().lossy(loss_db=8.0, loss_at_ghz=5.0, causal=True)
            .events("glitch", severity=1.0, indices=[100, 300]))


def test_events_land_where_they_land_without_a_lead_in():
    _, ev = _labelled().realize()
    _, ev0 = _labelled().with_lead_in(0).realize()
    got = [(e.sample, round(e.t_s, 15)) for e in ev.events]
    want = [(e.sample, round(e.t_s, 15)) for e in ev0.events]
    assert got == want and len(got) == 2


def test_an_event_is_applied_inside_the_window_not_in_the_guard():
    x, ev = _labelled().realize()
    clean = _src().lossy(loss_db=8.0, loss_at_ghz=5.0, causal=True).waveform()
    moved = np.flatnonzero(np.abs(np.asarray(x) - np.asarray(clean)) > 1e-9)
    assert moved.size and moved.min() >= ev.events[0].sample - 16


def test_events_through_an_acquisition_are_rescaled_onto_the_stored_record():
    prof = ws.AcquisitionProfile(sample_rate_hz=40e9, record_length=len(range(0, G2.n, 4)),
                                 input_bandwidth_hz=15e9)
    _, ev = _labelled().acquire(prof).realize()
    _, ev0 = _labelled().acquire(prof).with_lead_in(0).realize()
    assert [e.sample for e in ev.events] == [e.sample for e in ev0.events]


def test_an_acquired_tap_at_the_synthesis_rate_is_the_window():
    prof = ws.AcquisitionProfile(sample_rate_hz=40e9, record_length=G2.n // 4)
    s = _src().lossy(loss_db=8.0, loss_at_ghz=5.0, causal=True)
    sim = s.copy().acquire(prof, tap="simulated").waveform()
    assert len(sim) == G2.n
    assert np.array_equal(sim, s.waveform())


# ---------------------------------------------------------------- where it cannot apply
def test_an_analog_source_renders_as_before_by_default():
    s = ws.Signal(seed=1, grid=G2).carrier("sine", f_hz=1e9).lossy(loss_db=3.0, loss_at_ghz=1.0)
    assert s.lead_plan() is None
    assert "lead_in" not in s.recipe()
    assert np.array_equal(s.waveform(), s.copy().with_lead_in(0).waveform())


def test_a_refused_op_falls_back_by_default_and_raises_when_asked_for():
    s = _src().reflect(gamma_s=0.3, gamma_l=0.4)          # td_frac: a fraction of the record
    assert s.lead_plan() is None
    assert np.array_equal(s.waveform(), s.copy().with_lead_in(0).waveform())
    with pytest.raises(ValueError, match="td_frac=0.12 OF THE RECORD"):
        s.copy().with_lead_in().waveform()
    ok = _src().reflect(gamma_s=0.3, gamma_l=0.4, td_ps=200.0)
    assert ok.lead_plan() is not None


def test_a_default_signal_is_still_a_valid_sub_chain():
    """The default is not an explicit lead-in, so nothing that refuses one refuses it."""
    agg = ws.Signal().carrier("nrz", n_ui=127 * 4, seed=9)
    s = _src().gain(by=agg)
    assert len(s.waveform()) == G2.n


def test_with_lead_in_none_means_off():
    assert _src().with_lead_in(None).lead_plan() is None


# ---------------------------------------------------------------- the audit
# Every op a lead-in accepts must mean the same thing on the longer render. One that is secretly
# sized by the record (a default `td_frac`, a per-record rate, a phase counted from sample 0) gives a
# DIFFERENT window for a different guard length -- so every configuration in the composer's own
# knob table is rendered with two guards, both at least what the chain needs, and the windows must
# agree. An op that cannot mean the same thing must be REFUSED (and then the default renders the
# chain as before). Chains that draw randomness are covered by the noise tests below instead.
def _knob_rows():
    from test_composition import KNOBS
    seen, rows = set(), []
    for op, base, knob, alt in KNOBS:
        for kw in (base, {**base, knob: alt}):
            key = (op, repr(sorted(kw.items(), key=str)))
            if key not in seen:
                seen.add(key)
                rows.append((op, kw))
    return rows


EXTRA = [                      # ops the knob table excuses, and the phase-from-start family
    ("burst", dict(t_on_s=20e-9, t_off_s=5e-9)),
    ("open_drain", dict(r_pullup_ohm=200.0, c_bus_f=1e-12)),
    ("ssc", dict(spread=0.005, f_ssc=100e6)),
    ("timing", dict(pj=dict(amp_ps=2.0, f_hz=1e9), wander=dict(amp_ps=3.0, f_hz=2e8))),
    ("supply_coupling", dict(f_ripple_hz=1e9, psij_ps=4.0, am_depth=0.05)),
    ("crosstalk_matrix", dict(couplings=[0.1, 0.05], baud_offsets=[0.0, 0.01], seeds=[3, 4])),
    ("pass_fet", dict()),
]
ROWS = _knob_rows() + EXTRA


@pytest.mark.parametrize("op,kw", ROWS, ids=[f"{o}-{i}" for i, (o, _) in enumerate(ROWS)])
def test_an_accepted_op_means_the_same_thing_whatever_the_guard(op, kw):
    from test_composition import _base
    import warnings

    def build():
        s = _base()
        getattr(s, op)(**kw)
        return s

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if build().roles():
            pytest.skip("draws randomness: see the window-noise tests")
        try:
            need = build().with_lead_in().lead_plan()
        except ValueError:
            # refused, with a reason; by default it then renders exactly as before
            assert build().lead_plan() is None
            assert np.array_equal(build().waveform(), build().with_lead_in(0).waveform())
            return
        q = int(round(127 * need.n / need.n_ui))                 # one PRBS7 period
        first = max(4 * q, int(need.measured or 0) + need.quantum)    # past the one-record cap
        a = np.asarray(build().with_lead_in(first).waveform())
        b = np.asarray(build().with_lead_in(first + 4 * q).waveform())
    # of the LINE's swing (the source is +/-1): a channel that leaves 4 % of it must not be held
    # to a fraction of what is left, which its probe-capped slow tail reaches (-40 dB fit: 1.8e-5)
    span = max(np.ptp(b), 2.0)
    assert np.abs(a - b).max() < 1e-4 * span, f"{op}{kw}: {np.abs(a - b).max() / span:.2e} of span"


def test_phase_from_start_ops_and_periodic_jitter_keep_the_records_phase():
    """SSC, ripple, periodic jitter and a burst's cadence are counted from the WINDOW's first
    sample, so away from the head the window is the record without history."""
    for add in (lambda s: s.ssc(spread=0.005, f_ssc=100e6),
                lambda s: s.timing(pj=dict(amp_ps=2.0, f_hz=1e9)),
                lambda s: s.supply_coupling(f_ripple_hz=1e9, psij_ps=4.0),
                lambda s: s.burst(t_on_s=20e-9, t_off_s=5e-9)):
        a = np.asarray(add(_src()).waveform())
        b = np.asarray(add(_src()).with_lead_in(0).waveform())
        mid = slice(16 * 40, -16 * 40)
        assert np.abs(a - b)[mid].max() < 1e-9 * np.ptp(b)
    j = dict(pj=0.5, f_pj=3.0)
    a = np.asarray(_src(jitter=j).waveform())
    b = np.asarray(_src(jitter=j).with_lead_in(0).waveform())
    assert np.abs(a - b)[16 * 40:-16 * 40].max() < 1e-9 * np.ptp(b)


# ---------------------------------------------------------------- randomness
def test_the_windows_noise_is_the_records_own_draw():
    """A per-sample draw in a lead-in render takes the WINDOW's part from the role's own stream,
    exactly as the record without history does -- so the noise does not depend on the guard,
    and a contrast that moves the channel (and so the guard) leaves the noise alone."""
    want = ws.Streams(3).role("noise/2").normal(0.0, 0.01, G2.n)
    leads = set()
    for loss in (4.0, 14.0):
        s = _src().lossy(loss_db=loss, loss_at_ghz=5.0, causal=True).digitize(noise_rms=0.01)
        clean = ws.Signal.from_recipe(s.recipe())
        clean.ops[-1] = {k: v for k, v in clean.ops[-1].items() if k != "noise_rms"}
        assert np.array_equal(s.waveform(), clean.waveform() + want)
        leads.add(s.lead_plan().lead)
    assert len(leads) == 2, "the two channels should need different guards for this to bite"


def test_a_reroll_of_a_role_still_moves_the_window():
    s = _src().digitize(noise_rms=0.01)
    assert not np.array_equal(s.contrast("noise/1", seed=4), s.waveform())


# ---------------------------------------------------------------- old recipes
def test_an_old_recipe_without_a_lead_in_replays_silently_and_one_with_it_warns():
    import warnings
    r = _src().lossy(loss_db=6.0, loss_at_ghz=5.0, causal=True).with_lead_in(0).recipe()
    r["wfmsynth_version"] = "0.48.1"
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        old = ws.Signal.from_recipe(r)
    assert not [x for x in w if "'lead_in'" in str(x.message)]
    assert old.lead_plan() is None                         # absent means no history
    # a recipe stamped old that holds "running" cannot have come from an old build: no warning
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ws.Signal.from_recipe(dict(r, lead_in="running"))
    assert not [x for x in w if "'lead_in'" in str(x.message)]
    asked = dict(r, lead_in="auto")
    with pytest.warns(RuntimeWarning, match="'lead_in', whose numerics changed in 0.49.0"):
        ws.Signal.from_recipe(asked)
