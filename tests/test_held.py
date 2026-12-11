"""GitHub #119: hold a family of unit-to-unit variation fixed across a population.

An ablation by cause is the same population with one family held and everything else drawn as
usual. What is established here:

  * with no hold the dataset is the one built without the argument, bit for bit;
  * a held part is the same in every unit, at what it was held at (nominal, a corner, a seed);
  * every OTHER part draws exactly the value it draws without the hold -- a draw is a pure
    function of (seed, role), so this is an equality, not a statistic;
  * the hold is in the recipe, survives `unit()`, `contrast("unit/*")`, a replay and a
    sub-chain, and `unit_of` still reads the unit;
  * a hold that holds nothing, or names noise, is refused.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

import wfmsynth as ws
from wfmsynth import tolerance as TOL
from wfmsynth.compose import Signal
from wfmsynth.grid import Grid

G = Grid(fs=100e9, n=4000)


def design(seed=1):
    return (Signal(seed=seed, grid=G)
            .carrier("cmos", v_lo=0.0, v_hi=3.3, f_hz=25e6, duty=0.5, tr_s=1e-10)
            .probe(r_source=ws.tol(1e3, 20, group="termination"),
                   c_load_f=ws.tol(2e-12, 20, dist="normal"), noise_rms=1e-3)
            .gain(by=ws.corners({"slow": 0.9, "typ": 1.0, "fast": 1.1}, group="process")))


def values(sig):
    return {r["role"]: r["value"] for r in TOL.resolved(sig.recipe())}


def build(rng):
    return design(int(rng.integers(1 << 30)))


def test_no_hold_is_the_dataset_without_the_argument():
    X0, r0 = ws.unit_dataset(build, 3, 2, seed=4)
    X1, r1 = ws.unit_dataset(build, 3, 2, seed=4, hold=None)
    np.testing.assert_array_equal(X0, X1)
    assert r0 == r1


def test_held_parts_are_constant_and_the_others_are_untouched():
    _, plain = ws.unit_dataset(build, 6, 2, seed=4)
    _, arm = ws.unit_dataset(build, 6, 2, seed=4,
                             hold={"unit/termination": "nominal", "unit/process": "typ"})
    for p, a in zip(plain, arm):
        vp = {r["role"]: r["value"] for r in TOL.resolved(p)}
        va = {r["role"]: r["value"] for r in TOL.resolved(a)}
        assert va["unit/termination"] == 1e3 and va["unit/process"] == 1.0
        assert va["unit/1/c_load_f"] == vp["unit/1/c_load_f"]     # same seed, same role
        assert ws.unit_of(a) == ws.unit_of(p)                      # still the unit it was
    assert len({values(Signal.from_recipe(p))["unit/1/c_load_f"] for p in plain}) == 6


def test_a_seed_hold_is_one_fixed_draw_shared_by_every_unit():
    sig = design()
    want = sig.unit(7).recipe()
    held = [sig.unit(u).held({"unit/1/*": 7}) for u in (11, 12, 13)]
    got = {values(h)["unit/1/c_load_f"] for h in held}
    assert got == {values(Signal.from_recipe(want))["unit/1/c_load_f"]}
    assert len({values(h)["unit/termination"] for h in held}) == 3


def test_the_hold_is_recorded_and_survives_unit_contrast_and_replay():
    h = design().held("unit/termination")
    e = h.recipe()["ops"][1]["_unit"]["r_source"]
    assert e["held"] == "nominal" and h.ops[1]["r_source"] == 1e3
    u = h.unit(99)
    assert u.ops[1]["r_source"] == 1e3 and u.ops[1]["c_load_f"] != h.ops[1]["c_load_f"]
    r = json.loads(json.dumps(h.recipe()))
    np.testing.assert_array_equal(Signal.from_recipe(r).waveform(), h.waveform())
    x = h.waveform()
    y = h.contrast("unit/*", seed=5)
    assert not np.array_equal(x, y)
    with pytest.raises(ValueError, match="is held"):
        h.contrast("unit/termination", seed=5)


def test_a_hold_inside_a_sub_chain_belongs_to_the_outer_unit():
    agg = Signal(grid=G).carrier("nrz", n_ui=64).lossy(loss_db=ws.tol(6.0, 20), loss_at_ghz=5)
    sig = (Signal(seed=2, grid=G).carrier("nrz", n_ui=64)
           .crosstalk(aggressor=agg, coupling=0.1))
    role = next(r for r in sig.roles() if r.endswith("loss_db"))
    h = sig.held(role)
    assert values(h)[role] == 6.0 and values(h.unit(3))[role] == 6.0


def test_channels_hold_a_shared_group_across_chains():
    a = Signal(grid=G).carrier("nrz", n_ui=64).gain(by=ws.tol(1.0, 10, group="supply"))
    b = (Signal(grid=G).carrier("nrz", n_ui=64, seed=3)
         .gain(by=ws.tol(1.0, 10, group="supply")).gain(by=ws.tol(1.0, 10)))
    rec = ws.Channels({"a": a, "b": b}, seed=1, grid=G).held("unit/supply").unit(8)
    got = {(r["chain"], r["role"]): r["value"] for r in TOL.resolved(rec.recipe())}
    assert got[("a", "unit/supply")] == got[("b", "unit/supply")] == 1.0
    assert got[("b", "b/unit/2/by")] != 1.0


@pytest.mark.parametrize("hold,msg", [
    ("unit/nothing", "no unit part"),
    ("rx_noise/1", "noise or pattern role"),
    ({"unit/process": "nominal"}, "has no nominal"),
    ({"unit/termination": "typ"}, "is 'nominal' or a seed"),
    ([], "names nothing"),
])
def test_refusals_name_the_problem(hold, msg):
    with pytest.raises(ValueError, match=msg):
        design().held(hold)


def test_a_corner_tolerance_has_no_nominal_to_hold():
    sig = Signal(seed=1, grid=G).carrier("nrz", n_ui=64).gain(by=ws.tol(1.0, 5, dist="corner"))
    with pytest.raises(ValueError, match="no unit takes"):
        sig.held("unit/1/by")
    assert sig.held({"unit/1/by": 3}).ops[1]["by"] in (0.95, 1.05)


def test_a_record_with_nothing_toleranced_has_nothing_to_hold():
    with pytest.raises(ValueError, match="nothing to hold"):
        Signal(seed=1, grid=G).carrier("nrz", n_ui=64).held("unit/*")
