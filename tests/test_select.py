"""GitHub #118: settings a unit CHOOSES by calibrating on its own channel, not draws.

  * with one option the result is that option;
  * with keep="best" on a channel whose best option is known in closed form -- a source
    series-terminated into its line -- that option is chosen, by eye height and eye width;
  * a replayed recipe chooses nothing and renders bit for bit; `unit()` chooses again;
  * across a population a lossier channel picks a stronger de-emphasis;
  * `eye_width` is 1 - 2J/UI exactly for crossings at +/-J;
  * an unmade selection is refused when rendered, and every malformed rule is refused.
"""
from __future__ import annotations

import dataclasses
import json
import warnings

import numpy as np
import pytest
from scipy import stats

import wfmsynth as ws
from wfmsynth import tolerance as TOL

G = ws.Grid(fs=64e9, baud=16e9, n=8192)
DRV = [{"id": "d", "node": "s", "ohm": 10.0}]


def _sst(series, merit="eye_height", **kw):
    """A 10-ohm driver, a series resistor to choose, a 50-ohm line into a high-impedance load:
    the line is matched at its source when the two resistors make 50 ohms, and only then does
    the reflection from the open end die at the source instead of ringing."""
    els = [{"id": "rs", "kind": "r", "a": "s", "b": "s2",
            "ohm": ws.select(series, merit=merit, **kw)},
           {"id": "t", "kind": "line", "a": "s2", "b": "l", "z0_ohm": 50.0, "td_ps": 300.0},
           {"id": "rl", "kind": "r", "a": "l", "b": "gnd", "ohm": 10e3}]
    return (ws.Signal(seed=1, grid=G).carrier("nrz", n_ui=2048, tr_frac=0.3)
            .network(nodes=["s", "s2", "l"], elements=els, drivers=DRV, probe="l"))


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


@pytest.mark.parametrize("merit", ["eye_height", "eye_width"])
def test_the_matched_series_termination_is_chosen(merit):
    c = _sst([10.0, 25.0, 40.0, 60.0, 90.0], merit=merit).calibrated()
    assert c.ops[1]["elements"][0]["ohm"] == 40.0                     # 10 + 40 = Z0
    e = c.ops[1]["_selected"]["elements.0.ohm"]
    assert e["index"] == 2 and e["merit_value"] == e["best"] == max(e["merits"])
    assert len(e["merits"]) == 5


def test_one_option_is_that_option():
    c = _sst([25.0]).calibrated()
    assert c.ops[1]["elements"][0]["ohm"] == 25.0


def test_an_unmade_selection_is_refused_when_rendered():
    with pytest.raises(ValueError, match="nothing has chosen yet.*calibrated"):
        _sst([10.0, 40.0]).waveform()


def test_a_replay_chooses_nothing_and_unit_chooses_again():
    c = _sst([10.0, 40.0, 90.0]).calibrated()
    r = json.loads(json.dumps(c.recipe()))
    again = ws.Signal.from_recipe(r)
    np.testing.assert_array_equal(again.waveform(), c.waveform())
    assert again.sha256() == c.sha256()
    # a different unit is a different channel, and is chosen on
    sig = (ws.Signal(seed=1, grid=G).carrier("nrz", n_ui=2048, tr_frac=0.3)
           .lossy(loss_db=ws.tol(10.0, 60), loss_at_ghz=8.0)
           .de_emphasis(db=ws.select([0.0, -2.0, -4.0, -6.0, -9.0])))
    a = sig.unit(1).calibrated()
    b = a.unit(2)
    assert "_selected" in b.ops[2]
    assert b.ops[2]["_selected"]["db"]["merits"] != a.ops[2]["_selected"]["db"]["merits"]


def test_a_lossier_unit_picks_a_stronger_de_emphasis():
    def build(rng):
        return (ws.Signal(seed=int(rng.integers(1 << 30)), grid=G)
                .carrier("nrz", n_ui=2048, tr_frac=0.3)
                .lossy(loss_db=ws.tol(10.0, 80), loss_at_ghz=8.0)
                .de_emphasis(db=ws.select([0.0, -1.5, -3.0, -4.5, -6.0, -7.5, -9.0])))

    _, recs = ws.unit_dataset(build, 12, 1, seed=2)
    loss = [r["ops"][1]["loss_db"] for r in recs]
    deemph = [-r["ops"][2]["db"] for r in recs]
    rho = stats.spearmanr(loss, deemph).statistic
    assert rho > 0.8, (loss, deemph)


def test_within_draws_one_of_the_kept_per_unit():
    sig = _sst([30.0, 35.0, 40.0, 45.0, 50.0], keep="within", frac=0.2)
    picks = {dataclasses.replace(sig, seed=s).calibrated().ops[1]["elements"][0]["ohm"]
             for s in range(12)}
    e = sig.calibrated().ops[1]["_selected"]["elements.0.ohm"]
    kept = [o for o, m in zip([30.0, 35.0, 40.0, 45.0, 50.0], e["merits"])
            if m >= e["best"] * 0.8]
    assert picks <= set(kept) and len(picks) > 1 and e["kept"] == len(kept)


def test_a_group_is_chosen_by_one_index():
    els = [{"id": "rs", "kind": "r", "a": "s", "b": "s2",
            "ohm": ws.select([10.0, 40.0, 90.0], group="drive")},
           {"id": "t", "kind": "line", "a": "s2", "b": "l", "z0_ohm": 50.0, "td_ps": 300.0},
           {"id": "rl", "kind": "r", "a": "l", "b": "gnd",
            "ohm": ws.select([5e3, 10e3, 20e3], group="drive")}]
    c = (ws.Signal(seed=1, grid=G).carrier("nrz", n_ui=2048, tr_frac=0.3)
         .network(nodes=["s", "s2", "l"], elements=els, drivers=DRV, probe="l")).calibrated()
    sel = c.ops[1]["_selected"]
    assert sel["elements.0.ohm"]["index"] == sel["elements.2.ohm"]["index"] == 1
    assert len(sel["elements.0.ohm"]["merits"]) == 3                 # one axis, not 3 x 3


def test_eye_width_is_one_less_the_crossing_spread():
    """Linear edges two samples long, each centred on its edge instant, the instants at +/-J
    around the unit-interval boundaries: every crossing is exactly its instant."""
    spb, n_ui, J = 16, 512, 3
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, n_ui) * 2.0 - 1.0
    edges = np.arange(1, n_ui) * spb + rng.choice([-J, J], n_ui - 1)
    times = np.r_[0.0, np.ravel(np.c_[edges - 1.0, edges + 1.0]), spb * n_ui]
    vals = np.r_[bits[0], np.ravel(np.c_[bits[:-1], bits[1:]]), bits[-1]]
    x = np.interp(np.arange(spb * n_ui, dtype=float), times, vals)
    g = ws.Grid(fs=spb * 1e9, baud=1e9, n=len(x))
    assert abs(ws.eye_width(x, g, levels=2) - (1.0 - 2 * J / spb)) < 1e-12
    with pytest.raises(ValueError, match="two levels"):
        ws.eye_width(x, g, levels=4)


@pytest.mark.parametrize("kw,msg", [
    (dict(options=[]), "non-empty"),
    (dict(options=[1, "a"]), "not real numbers"),
    (dict(options=[1, 2], merit="snr"), "named measures"),
    (dict(options=[1, 2], keep="within"), "frac="),
    (dict(options=[1, 2], frac=0.1), "frac="),
    (dict(options=[1, 2], keep="within", frac=1.5), r"in \(0, 1\)"),
])
def test_malformed_selections_are_refused(kw, msg):
    with pytest.raises(ValueError, match=msg):
        ws.select(**kw)


def test_one_calibration_has_one_rule():
    sig = (ws.Signal(seed=1, grid=G).carrier("nrz", n_ui=512)
           .gain(by=ws.select([0.5, 1.0])).offset(by=ws.select([0.0, 0.1], merit="eye_width")))
    with pytest.raises(ValueError, match="one rule"):
        sig.calibrated()


def test_too_many_combinations_are_refused_not_sampled():
    sig = ws.Signal(seed=1, grid=G).carrier("nrz", n_ui=512)
    for _ in range(3):
        sig = sig.gain(by=ws.select(list(np.linspace(0.5, 1.5, 7))))
    with pytest.raises(ValueError, match="343 combinations.*not sampled"):
        sig.calibrated()


def test_nothing_to_select_is_refused():
    with pytest.raises(ValueError, match="nothing to choose"):
        ws.Signal(seed=1, grid=G).carrier("nrz", n_ui=512).calibrated()


def test_a_several_channel_record_does_not_keep_a_choice_made_on_another_channel():
    """A Signal joining a `Channels` record is re-stated -- its unit is drawn by the record --
    so a choice it made on its own is not kept, and calibrating there is not built yet."""
    a = (ws.Signal(grid=G).carrier("nrz", n_ui=512).gain(by=ws.tol(1.0, 10))
         .de_emphasis(db=ws.select([0.0, -3.0])))
    rec = ws.Channels({"a": a.unit(3).calibrated()}, seed=1, grid=G)
    with pytest.raises(ValueError, match="nothing has chosen yet.*cannot calibrate yet"):
        rec.waveforms()
