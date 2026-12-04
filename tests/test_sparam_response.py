"""A measured pulse or step response as a channel (#114): `sparam(step=/pulse=)`.

The response is the one a least-squares fit over random data produces,

    y(t) = c + sum_k a_k p(t - kT),

and the checks are the issue's: a known channel rendered, fitted back to a pulse response and
re-applied reproduces the record to the fit's own split-half floor; the pulse route puts nothing
spurious at multiples of the symbol rate; an unsettled response warns naming its drift.
"""
import json
import warnings

import numpy as np
import pytest

import wfmsynth as ws
from wfmsynth import physics as P
from wfmsynth import sparam as SP

FS, SPB = 20e9, 4                     # 5 GBd, the fit on the record's own grid
DT, T = 1.0 / FS, SPB / FS
N_UI = 4096
N = N_UI * SPB
G = ws.Grid(fs=FS, n=N)
PRE, L = 16, 512                      # the fit window: 4 UI ahead of the edge, 128 UI long


def _channel(x, grid=G):
    """The known channel: loss, then a line mismatched at both ends, 600 ps one way."""
    y = P.lossy_channel(x, grid=grid, loss_db=5.0, loss_at_ghz=5.0, causal=True)
    return P.multi_reflection(y, grid=grid, td_ps=600.0, gamma_s=0.25, gamma_l=0.3, n_bounce=3)


def _symbols(seed, n_ui=N_UI):
    return np.random.default_rng(seed).integers(0, 2, n_ui) * 2.0 - 1.0


def _rect(a):
    return np.repeat(a, SPB)


def _fit(y, a, rows):
    """The pulse response of one rectangular symbol, fitted on the record grid. Unknowns are the
    pulse at every sample offset within the window: y[n] = c + sum_k a_k p[n - k*SPB + PRE]."""
    rows = np.asarray(rows)
    A = np.zeros((len(rows), L + 1))
    A[:, -1] = 1.0
    for kk in range(-(PRE // SPB) - 2, L // SPB + 2):
        # the symbol kk before sample n's own, k = n // SPB - kk, is at pulse index n - k*SPB + PRE
        k = rows // SPB - kk
        j = rows - k * SPB + PRE
        ok = (k >= 0) & (k < len(a)) & (j >= 0) & (j < L)
        A[np.flatnonzero(ok), j[ok]] += a[k[ok]]
    sol, *_ = np.linalg.lstsq(A, y[rows], rcond=None)
    return sol[:-1]


@pytest.fixture(scope="module")
def measured():
    a = _symbols(3)
    x = _rect(a)
    rng = np.random.default_rng(11)
    y = _channel(x) + rng.normal(0.0, 2e-3, N)            # a capture: the channel plus noise
    inner = np.arange(2 * L, N - 2 * L)
    half = len(inner) // 2
    return dict(a=a, x=x, y=y, clean=_channel(x),
                p=_fit(y, a, inner), p1=_fit(y, a, inner[:half]), p2=_fit(y, a, inner[half:]))


def _apply(x, p):
    return SP.response_channel(x, dt_s=DT, pulse=p, symbol_s=T, t0_s=-PRE * DT, grid=G)


def test_round_trip_reproduces_the_record_to_the_fits_own_split_half_floor(measured):
    m = measured
    k = slice(2 * L, N - 2 * L)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                   # the whole record's fit is settled
        err = np.sqrt(np.mean((_apply(m["x"], m["p"]) - m["clean"])[k] ** 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                  # a half is noisier, and may say so
        floor = np.sqrt(np.mean((_apply(m["x"], m["p1"]) - _apply(m["x"], m["p2"]))[k] ** 2))
    assert err <= floor, f"re-applied fit misses the record by {err:.3e} rms, floor {floor:.3e}"
    assert err < 2e-3 * np.ptp(m["clean"])


def test_a_fit_on_one_record_predicts_another_through_the_op(measured):
    """The fitted response IS the channel: carried by a Signal, it renders a different pattern
    through the known channel to the same floor."""
    a = _symbols(4)
    sig = ws.Signal(seed=1, grid=G, lead_in=None).symbols(list(a), tr_frac=0.0001)
    x = sig.waveform()
    y = sig.sparam(pulse=measured["p"], dt_s=DT, symbol_s=T, t0_s=-PRE * DT).waveform()
    k = slice(2 * L, N - 2 * L)
    assert np.sqrt(np.mean((y - _channel(x))[k] ** 2)) < 2e-3 * np.ptp(y)


def _smooth_channel():
    """A response that settles inside the window: a main cursor and an echo six UI later."""
    t = np.arange(L, dtype=float)
    h = np.exp(-((t - 40) / 6.0) ** 2) + 0.2 * np.exp(-((t - 64) / 6.0) ** 2)
    return h / h.sum()


def test_no_spurious_comb_at_multiples_of_the_symbol_rate():
    """At the symbol rate's multiples a rectangular symbol's spectrum is zero, so P/R is 0/0 and
    a division puts whatever it likes there. The running sum does not divide: from an exact
    pulse it gives the channel there to round-off, the same as the step route."""
    h = _smooth_channel()
    p = np.convolve(np.ones(SPB), h)[:L]
    df = 1.0 / (64 * T)
    f, true = SP.response_transfer(DT, step=np.cumsum(h), df=df)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                   # an exact pulse ends on one level
        _, got = SP.response_transfer(DT, pulse=p, symbol_s=T, df=df)
    mult = np.flatnonzero(np.isclose(f * T, np.round(f * T)))[1:]
    assert len(mult) == 2                                # 5 and 10 GHz, below Nyquist
    assert np.max(np.abs(got - true)[mult]) < 1e-12
    R = np.array([np.sum(np.exp(-2j * np.pi * ff * np.arange(SPB) * DT)) for ff in f[mult]])
    assert np.all(np.abs(R) < 1e-12)                     # ... where a quotient has nothing


def test_a_pulse_whose_noise_walks_at_the_symbol_rate_warns():
    """What a pulse cannot carry -- its content at the symbol rate's multiples -- is measured
    where its running sum ends, and named."""
    h = _smooth_channel()
    p = np.convolve(np.ones(SPB), h)[:L] + np.random.default_rng(0).normal(0.0, 1e-3, L)
    with pytest.warns(RuntimeWarning, match=r"ends on 4 levels.*Fit the step response"):
        SP.response_step(DT, pulse=p, symbol_s=T)
    assert SP.phase_spread(np.cumsum(h), SPB) < 1e-15


def test_the_pulse_route_and_the_step_route_are_one_channel():
    rng = np.random.default_rng(5)
    h = rng.normal(size=200) * np.exp(-np.arange(200) / 30.0)
    s = np.r_[np.cumsum(h), np.full(3 * SPB, np.sum(h))]
    p = s - np.r_[np.zeros(SPB), s[:-SPB]]
    x = _rect(_symbols(6, 512))
    g = ws.Grid(fs=FS, n=len(x))
    a = SP.response_channel(x, dt_s=DT, step=s, grid=g)
    b = SP.response_channel(x, dt_s=DT, pulse=p, symbol_s=T, grid=g)
    assert np.max(np.abs(a - b)) < 1e-12 * np.ptp(a)


def test_a_finite_response_is_applied_exactly_whatever_the_fit_grid():
    """A FIR channel's own step reproduces the FIR; and a smooth response sampled on a grid 3x
    finer than the record matches the same response sampled on the record's grid."""
    rng = np.random.default_rng(2)
    x = np.r_[np.zeros(500), _rect(_symbols(7, 900)), np.zeros(500)]
    g = ws.Grid(fs=FS, n=len(x))
    taps = rng.normal(size=300) * np.exp(-np.arange(300) / 40.0)
    y = SP.response_channel(x, dt_s=DT, step=np.r_[np.cumsum(taps), np.full(40, taps.sum())],
                            grid=g)
    ref = np.convolve(x, taps)[:len(x)]
    assert np.max(np.abs(y - ref)) < 1e-12 * np.ptp(ref)

    up = 3
    h = lambda t: np.exp(-((t - 2e-9) / 0.3e-9) ** 2)
    tf = np.arange(-60, 300 * up) * DT / up
    yf = SP.response_channel(x, dt_s=DT / up, step=np.cumsum(h(tf)) * DT / up, t0_s=tf[0],
                             grid=g)
    tr = np.arange(-20, 300) * DT
    ref = np.convolve(x, h(tr) * DT)[20:20 + len(x)]
    assert np.max(np.abs(yf - ref)) < 1e-11 * np.ptp(ref)


def test_the_dc_gain_is_where_the_step_settled():
    s = np.r_[np.linspace(0.0, 0.8, 50), np.full(200, 0.8)]
    f, h = SP.response_transfer(DT, step=s)
    assert f[0] == 0.0 and abs(h[0] - 0.8) < 1e-12
    x = np.full(1024, 1.5)
    y = SP.response_channel(x, dt_s=DT, step=s, grid=ws.Grid(fs=FS, n=1024))
    np.testing.assert_allclose(y, 1.2, atol=1e-12)


def test_an_unsettled_response_warns_naming_its_drift():
    t = np.arange(400) * DT
    s = 1.0 - np.exp(-t / (150 * DT))                    # still rising at the window's end
    with pytest.warns(RuntimeWarning, match=r"has not settled -- it is still moving by \+"):
        SP.response_transfer(DT, step=s)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        settled = 1.0 - np.exp(-t / (20 * DT))
        noisy = settled + np.random.default_rng(0).normal(0.0, 2e-3, len(t))
        SP.response_transfer(DT, step=noisy)             # fit noise is not drift


@pytest.mark.parametrize("kw,msg", [
    (dict(step=[0, 1], pulse=[0, 1], symbol_s=T), "exactly one of"),
    (dict(pulse=[0, 1, 1]), "needs symbol_s"),
    (dict(step=[0, 1], symbol_s=T), "a step has none"),
    (dict(pulse=[0, 1, 1], symbol_s=2.5 * DT), "not a whole number"),
])
def test_response_refusals_name_the_problem(kw, msg):
    with pytest.raises(ValueError, match=msg):
        SP.response_step(DT, **kw)


def test_the_op_refuses_what_a_response_does_not_read():
    sig = ws.Signal(seed=1, grid=G, lead_in=None).carrier("nrz", n_ui=N_UI)
    with pytest.raises(ValueError, match="no low band"):
        sig.sparam(step=[0.0, 1.0], dt_s=DT, dc="zero").waveform()
    with pytest.raises(ValueError, match="needs dt_s"):
        ws.Signal(seed=1, grid=G).carrier("nrz", n_ui=N_UI).sparam(step=[0.0, 1.0]).waveform()
    with pytest.raises(ValueError, match="give one channel"):
        ws.Signal(seed=1, grid=G).carrier("nrz", n_ui=N_UI).sparam(
            step=[0.0, 1.0], dt_s=DT, freqs=[0.0, 1e9], s21=[1, 1]).waveform()


def test_a_fit_grid_coarser_than_the_record_is_refused_by_band():
    x = _rect(_symbols(8, 256))
    with pytest.raises(ValueError, match="fit the response on a grid finer"):
        SP.response_channel(x, dt_s=4 * DT, step=np.r_[0.5, np.ones(40)],
                            grid=ws.Grid(fs=FS, n=len(x)))


def test_the_recipe_carries_the_response_and_replays_it():
    s = np.r_[np.linspace(0.0, 1.0, 30), np.ones(60)]
    sig = (ws.Signal(seed=2, grid=G).carrier("nrz", n_ui=N_UI)
           .sparam(step=s, dt_s=DT, t0_s=-5 * DT).annotate(fit_rms=1.1e-3, split_half=8e-4))
    r = json.loads(json.dumps(sig.recipe()))
    op = r["ops"][1]
    assert op["step"] == [float(v) for v in s] and op["dt_s"] == DT
    assert op["_prov"] == {"fit_rms": 1.1e-3, "split_half": 8e-4}
    np.testing.assert_array_equal(ws.Signal.from_recipe(r).waveform(), sig.waveform())
    assert sig.lead_plan() is not None               # an LTI channel: the default lead-in holds
