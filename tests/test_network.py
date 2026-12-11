"""GitHub #117: a static branched network with lossy lines, solved in the frequency domain.

Each check is against something independent of the nodal solve: a closed form, `cascade` (a
different formulation -- cascaded scattering matrices -- of the same lines), or `net` (a
time-domain state solve of the same lumped description).
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

import wfmsynth as ws
from wfmsynth import net as NET
from wfmsynth import network as NW
from wfmsynth import sparam as SP

FS = 64e9
DT = 1.0 / FS
F = np.fft.rfftfreq(8192, DT)
DRV = [{"id": "d", "node": "s", "ohm": 50.0}]


def _line(eid, a, b, z0=50.0, **kw):
    return {"id": eid, "kind": "line", "a": a, "b": b, "z0_ohm": z0, **kw}


def _r(eid, a, ohm, b="gnd"):
    return {"id": eid, "kind": "r", "a": a, "b": b, "ohm": ohm}


def _matched(**line):
    return dict(nodes=["s", "l"], elements=[_line("t", "s", "l", **line), _r("rl", "l", 50.0)],
                drivers=DRV)


def test_a_resistive_divider_is_its_ratio_at_every_frequency():
    spec = dict(nodes=["a"], elements=[_r("r2", "a", 176.5)],
                drivers=[{"id": "d", "node": "a", "ohm": 50.0}])
    H = NW.transfer(spec, F, "a")
    assert np.max(np.abs(H - 176.5 / 226.5)) < 1e-15          # 0.7792, the issue's ratio


@pytest.mark.parametrize("line", [
    dict(td_ps=400.0),
    dict(length_in=3.0, tand=0.02, eps_r=4.0),
    dict(td_ps=250.0, loss_db=6.0, loss_at_ghz=8.0),
    dict(length_in=2.0, causal=False, skin_k=0.5),
])
def test_one_matched_line_is_cascade_halved_by_its_source(line):
    """A matched source halves the launch; past that the network IS `cascade`'s line."""
    H = NW.transfer(_matched(**line), F, "l")
    C = SP.cascade([{"line": line}], F).s21
    assert np.max(np.abs(2.0 * H - C)) < 1e-13


def test_a_matched_source_launches_half_and_sees_no_reflection():
    for line in (dict(td_ps=400.0), dict(length_in=4.0, tand=0.03)):
        H = NW.transfer(_matched(**line), F, "s")
        assert np.max(np.abs(H - 0.5)) < 1e-14


@pytest.mark.parametrize("end", ["open", "short"])
def test_a_stub_at_a_junction_is_cascades_stub_section(end):
    stub_far = "e" if end == "open" else "gnd"
    spec = dict(nodes=["s", "j", "l"] + (["e"] if end == "open" else []), elements=[
        _line("t1", "s", "j", td_ps=200.0), _line("st", "j", stub_far, z0=40.0, td_ps=60.0),
        _line("t2", "j", "l", td_ps=300.0), _r("rl", "l", 50.0)], drivers=DRV)
    H = NW.transfer(spec, F, "l")
    C = SP.cascade([{"line": {"td_ps": 200.0}},
                    {"stub": {"td_ps": 60.0, "z0": 40.0, "end": end}},
                    {"line": {"td_ps": 300.0}}], F).s21
    assert np.max(np.abs(2.0 * H - C)) < 1e-13


def _cross(y, level):
    k = int(np.flatnonzero(y >= level)[0])
    return k - 1 + (level - y[k - 1]) / (y[k] - y[k - 1])


def test_the_flight_time_is_the_stated_delay():
    g = ws.Grid(fs=FS, n=8192)
    t = np.arange(g.n) * DT
    x = 0.5 * (1.0 + np.tanh((t - 5e-9) / 60e-12))
    ref = NW.network_channel(x, dict(nodes=["s"], elements=[_r("rl", "s", 50.0)], drivers=DRV),
                             "s", grid=g)
    y = NW.network_channel(x, _matched(td_ps=677.8), "l", grid=g)
    got_ps = (_cross(y, 0.25) - _cross(ref, 0.25)) * DT * 1e12
    assert abs(got_ps - 677.8) < 0.05


def test_loss_scales_with_length_and_the_dielectric_term_with_tand():
    k = int(np.argmin(np.abs(F - 5e9)))

    def db(**line):
        return -20.0 * np.log10(np.abs(2.0 * NW.transfer(_matched(**line), F, "l")[k]))

    a, b = db(length_in=2.0, tand=0.02), db(length_in=4.0, tand=0.02)
    assert abs(b - 2.0 * a) < 1e-9
    dd = db(length_in=2.0, tand=0.04) - a
    assert abs(dd - 2.3 * np.sqrt(4.0) * 0.02 * (F[k] / 1e9) * 2.0) < 1e-9


def test_a_lumped_network_agrees_with_nets_time_domain_solve():
    """The same description through both solvers. `net` holds each source sample across a
    sample interval (a zero-order hold), which a band-limited solve does not, so they are
    compared half a sample apart; what remains falls as the edge slows (2nd order)."""
    n = 8192
    g = ws.Grid(fs=100e9, n=n)
    t = np.arange(n) / g.fs
    els = [{"id": "l1", "kind": "l", "a": "s", "b": "m", "henry": 5e-9, "ohm": 2.0},
           {"id": "c1", "kind": "c", "a": "m", "b": "gnd", "farad": 2e-12},
           _r("r1", "m", 200.0), {"id": "cs", "kind": "c", "a": "s", "b": "gnd", "farad": 5e-13}]
    spec = dict(nodes=["s", "m"], elements=els, drivers=[{"id": "d", "node": "s", "ohm": 25.0}])
    tdn = {**spec, "drivers": [{"id": "d", "node": "s", "ohm": 25.0, "state": "driving"}]}
    err = []
    for w in (1e-9, 3e-9):
        x = 0.5 * (1.0 + np.tanh((t - 20e-9) / w))
        y = NW.network_channel(x, spec, "m", grid=g, guard=n)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")              # a fast mode the grid under-resolves
            z = np.asarray(NET.solve(tdn, fs=g.fs, n=n, probes="m", sources={"d": x})).ravel()
        err.append(np.max(np.abs(np.interp(t + 0.5 / g.fs, t, y) - z)) / np.ptp(y))
    assert err[0] < 1e-5 and err[1] < err[0] / 5
    assert abs(NW.transfer(spec, [0.0], "m")[0] - 200.0 / 227.0) < 1e-15


def test_nets_ladder_approaches_the_line_in_the_same_vocabulary():
    """`net.line_ladder`'s elements drop straight into a network: the two solvers share it."""
    f = F[F < 6e9]
    want = NW.transfer(_matched(td_ps=300.0, causal=False), f, "l")
    errs = []
    for sections in (8, 32):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nodes, els = NET.line_ladder("s", "l", 50.0, 300e-12, 60e-12, sections=sections)
        spec = dict(nodes=["s", "l", *nodes], elements=[*els, _r("rl", "l", 50.0)], drivers=DRV)
        errs.append(np.max(np.abs(NW.transfer(spec, f, "l") - want)))
    assert errs[1] < errs[0] / 4


def test_a_branched_net_through_the_op_replays_from_its_recipe():
    g = ws.Grid(fs=FS, n=16384)
    els = [_line("t0", "s", "j", length_in=3.0), _line("ta", "j", "a", length_in=1.5),
           _line("tb", "j", "b", length_in=0.4), _r("ra", "a", 50.0),
           {"id": "cb", "kind": "c", "a": "b", "b": "gnd", "farad": 2e-12},
           _r("rb", "b", 10e3)]
    sig = (ws.Signal(seed=1, grid=g).carrier("nrz", n_ui=4096, tr_frac=0.5)
           .network(nodes=["s", "j", "a", "b"], elements=els, drivers=DRV, probe="a"))
    r = json.loads(json.dumps(sig.recipe()))
    y = sig.waveform()
    np.testing.assert_array_equal(ws.Signal.from_recipe(r).waveform(), y)
    assert sig.lead_plan() is not None                   # LTI: the default lead-in holds
    spec = {k: sig.ops[1][k] for k in ("nodes", "elements", "drivers")}
    rl = 1.0 / (1.0 / 50.0 + 1.0 / 10e3)                   # at DC the lines are wire
    # 1e-11, not round-off: a causal line's minimum-phase |H(0)| is 1 + 1e-12 (`sparam.line`)
    assert abs(NW.transfer(spec, F, "a")[0] - rl / (rl + 50.0)) < 1e-11


@pytest.mark.parametrize("spec,msg", [
    (dict(nodes=["s", "f"], elements=[_r("r", "s", 50.0),
                                      {"id": "c", "kind": "c", "a": "s", "b": "f", "farad": 1e-12}],
          drivers=DRV), r"\['f'\] has no DC path"),
    (dict(nodes=["s", "l"], elements=[_line("t1", "s", "l", td_ps=10.0),
                                      _line("t2", "s", "l", td_ps=20.0), _r("r", "l", 50.0)],
          drivers=DRV), "no DC resistance"),
    ({**_matched(td_ps=10.0), "rails": {"vtt": 0.6}}, "'rails'.*offset"),
    ({**_matched(td_ps=10.0), "schedule": []}, "'schedule'"),
    ({**_matched(td_ps=10.0), "drivers": DRV + [{"id": "e", "node": "l", "ohm": 50.0}]},
     "exactly ONE driver"),
    ({**_matched(td_ps=10.0), "drivers": [{**DRV[0], "volts": 1.0}]}, "'volts'"),
    (dict(nodes=["s"], elements=[{"id": "x", "kind": "line", "a": "s", "b": "gnd",
                                  "z0_ohm": 50.0}], drivers=DRV), "td_ps= or length_in="),
    (_matched(td_ps=10.0, loss_db=3.0), "give both"),
    (dict(nodes=["s"], elements=[_r("r", "s", 0.0)], drivers=DRV), "ohm > 0"),
])
def test_refusals_name_the_problem(spec, msg):
    with pytest.raises(ValueError, match=msg):
        NW.transfer(spec, F, spec["nodes"][0])


def test_the_op_needs_a_probe_when_there_are_several_nodes():
    g = ws.Grid(fs=FS, n=1024)
    with pytest.raises(ValueError, match="`probe=` must name"):
        ws.Signal(seed=1, grid=g).carrier("nrz", n_ui=256).network(**_matched(td_ps=10.0)).waveform()


def test_a_delay_only_line_with_a_pinned_loss_carries_it():
    """Pre-0.51.0 `sparam.line(td_ps=, loss_db=, loss_at_ghz=)` dropped the loss silently."""
    k = int(np.argmin(np.abs(F - 8e9)))
    s21 = SP.line(F, td_ps=250.0, loss_db=6.0, loss_at_ghz=8.0).s21
    assert abs(20.0 * np.log10(np.abs(s21[k])) + 6.0) < 0.05


def test_every_knob_moves_the_samples_and_the_digest():
    g = ws.Grid(fs=FS, n=4096)
    base = dict(nodes=["s", "j", "a", "b"], drivers=[{"id": "d", "node": "s", "ohm": 40.0}],
                elements=[_line("t0", "s", "j", length_in=1.0), _line("ta", "j", "a", td_ps=150.0),
                          _line("tb", "j", "b", z0=45.0, td_ps=80.0), _r("ra", "a", 60.0),
                          {"id": "cb", "kind": "c", "a": "b", "b": "gnd", "farad": 1e-12},
                          _r("rb", "b", 1e3)])

    def sig(spec, probe="a"):
        return (ws.Signal(seed=1, grid=g).carrier("nrz", n_ui=1024, tr_frac=0.5)
                .network(**spec, probe=probe))

    def moved(i, k, v):
        els = [dict(e) for e in base["elements"]]
        els[i][k] = v
        return {**base, "elements": els}

    ref = sig(base)
    variants = [sig(moved(0, "length_in", 2.0)), sig(moved(0, "tand", 0.04)),
                sig(moved(1, "z0_ohm", 60.0)), sig(moved(2, "td_ps", 120.0)),
                sig(moved(3, "ohm", 45.0)), sig(moved(4, "farad", 3e-12)),
                sig({**base, "drivers": [{"id": "d", "node": "s", "ohm": 25.0}]}),
                sig(base, probe="b")]
    x = ref.waveform()
    for v in variants:
        assert np.max(np.abs(v.waveform() - x)) > 1e-4 * np.ptp(x)
        assert v.sha256() != ref.sha256()
