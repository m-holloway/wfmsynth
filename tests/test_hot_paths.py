"""Hot paths made fast without moving the record (#66, #67, #68, #70), and the SSC direction
(#71). Each speed-up is pinned against the code it replaced, and each scaling claim is a ratio
-- the work at twice the record with the same events -- so the gate divides the machine out.
"""
import time

import numpy as np
import pytest

import wfmsynth as ws
from wfmsynth import events as EV
from wfmsynth import physics as P
from wfmsynth.compose import _cubic_root_offset


def _nrz(n_ui, spb=8, seed=0):
    return np.repeat(np.random.default_rng(seed).integers(0, 2, n_ui) * 2.0 - 1.0, spb)


def _events(kind, x, count, n_ui):
    return EV.place_events(len(x), kind, on="symbols", x=x, n_ui=n_ui, count=count,
                           rng=np.random.default_rng(1), severity=0.6)


@pytest.mark.parametrize("factor", [1.0, 1.7, 4.0, 0.6])
def test_the_windowed_stretch_reads_what_the_whole_record_read(factor):
    """#66: the interpolation over only the reachable samples, against the whole-record one it
    replaced, at the record's ends as well as inside it."""
    y = np.random.default_rng(2).normal(size=500)
    for t0, lo, hi in ((250, 230, 270), (3, 0, 23), (497, 477, 500), (0, 0, 10), (499, 489, 500)):
        idx = np.arange(lo, hi, dtype=float)
        want = np.interp(t0 + (idx - t0) / factor, np.arange(len(y)), y, left=y[0], right=y[-1])
        np.testing.assert_array_equal(EV._stretch(y, t0, factor, lo, hi), want)


@pytest.mark.parametrize("kind", ["glitch", "ring", "overshoot", "nonmonotonic", "clamped_exp"])
def test_the_span_measured_once_is_the_span_measured_per_event(kind, monkeypatch):
    """#70: every event in one call is sized against the same unmodified record, so measuring
    its peak-to-peak once is the same number, bit for bit."""
    x = _nrz(2048)
    got, _, _ = EV.apply_events(x, _events(kind, x, 300, 2048))

    def per_event(span, ev, frac):                     # the original: the record, every event
        if "amp" in ev.params:
            return float(ev.params["amp"])
        return ev.severity * frac * (np.ptp(x) + 1e-12)
    monkeypatch.setattr(EV, "_edge_amp", per_event)
    want, _, _ = EV.apply_events(x, _events(kind, x, 300, 2048))
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("kind", ["slow_edge", "glitch"])
def test_event_cost_does_not_grow_with_the_record(kind):
    """The same events on a record eight times longer: the per-event work used to be O(n), so
    this ratio was ~8; it is now the cost of copying the record, a small fraction of it."""
    def t(n_ui):
        x = _nrz(n_ui)
        evs = _events(kind, x[:2048 * 8], 1500, 2048)        # same events, near the start
        best = np.inf
        for _ in range(3):
            t0 = time.perf_counter()
            EV.apply_events(x, evs)
            best = min(best, time.perf_counter() - t0)
        return best
    ratio = t(8 * 16384) / t(16384)
    assert ratio < 3.0, f"{kind}: 8x the record cost {ratio:.2f}x"


def test_batched_crossing_cubic_is_the_per_crossing_polyfit():
    rng = np.random.default_rng(0)
    v = np.cumsum(rng.uniform(0.1, 1.0, (4000, 4)), axis=1)
    v -= v[:, [1]] + rng.uniform(0.0, 1.0, (4000, 1)) * (v[:, [2]] - v[:, [1]])
    want = np.array([np.polyval(np.polyfit(r, np.arange(-1.0, 3.0), 3), 0.0) for r in v])
    assert np.max(np.abs(_cubic_root_offset(v) - want)) < 1e-13


def test_the_asymmetric_one_pole_is_the_loop_it_always_was():
    rng = np.random.default_rng(4)
    x = _nrz(4096) + rng.normal(0.0, 0.02, 4096 * 8)
    a_base, ratio = 0.4, 1.3
    a_r = min(0.95, a_base * np.sqrt(ratio))
    a_f = min(0.95, a_base / np.sqrt(ratio))
    y = x - 0.05 * np.sign(x) * x ** 2
    z = np.empty_like(y)
    z[0] = y[0]
    for k in range(1, len(y)):                         # the #67 original, numpy scalars
        d = y[k] - z[k - 1]
        z[k] = z[k - 1] + (a_r if d > 0 else a_f) * d
    np.testing.assert_array_equal(P.nominal_nonlinearity(x, rise_fall_ratio=ratio), z)


@pytest.mark.parametrize("how", ["ssc", "timing"])
def test_a_down_spread_slows_the_clock_and_an_up_spread_speeds_it(how):
    """#71's reproduction: the mean spacing of mean-level crossings moves by spread/2 -- larger
    for 'down', smaller for 'up' -- and 'center' leaves it alone."""
    baud, spu, n_ui, spread = 1e9, 32, 100_000, 0.005
    g = ws.Grid(fs=spu * baud, baud=baud, n=n_ui * spu)

    def spacing(profile):
        s = ws.Signal(seed=1, grid=g, lead_in=None).carrier("nrz", pattern="prbs7", n_ui=n_ui)
        if profile is not None:
            kw = dict(f_ssc=32e3, spread=spread, profile=profile)
            s = s.ssc(**kw) if how == "ssc" else s.timing(ssc=kw)
        z = s.waveform()
        z = z - z.mean()
        k = np.nonzero(np.signbit(z[1:]) != np.signbit(z[:-1]))[0]
        return np.mean(np.diff(k))
    base = spacing(None)
    for profile, sign in (("down", +1), ("up", -1), ("center", 0)):
        rel = spacing(profile) / base - 1.0
        assert abs(rel - sign * spread / 2) < 0.1 * spread, (profile, rel)


def test_a_crossing_with_two_samples_at_one_level_keeps_the_fit_it_had():
    """A flat top touching the threshold puts two of the four samples at one level: Lagrange
    divides by zero there, and those rows keep the least-squares answer the loop gave."""
    v = np.array([[-1.0, -0.5, 0.5, 0.5], [-1.0, -0.2, 0.3, 1.1]])
    with np.errstate(all="ignore"), pytest.warns(np.exceptions.RankWarning):
        want = np.array([np.polyval(np.polyfit(r, np.arange(-1.0, 3.0), 3), 0.0) for r in v])
    with pytest.warns(np.exceptions.RankWarning):
        got = _cubic_root_offset(v)
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-13)
