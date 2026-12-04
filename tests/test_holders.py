"""A channel per holder on a shared bus (#113): `Signal.holders`.

Each holder's turns, relative to the idle level, go through that holder's own channel, and the
bus is their sum plus the idle level. The checks are the issue's: one holder and one channel is
that channel as it is applied today; two holders and two channels is the sum of each one's drive
(zero outside its hold) through its own channel, to float precision; a reflection that is only in
one holder's channel appears in that holder's bursts and nowhere else, and idle stays flat to its
stated settle. This file is also the op's knob sweep (`tests/test_composition.py` excuses it).
"""
import json

import numpy as np
import pytest

import wfmsynth as ws
from wfmsynth import physics as P
from wfmsynth.scenario import Hold, hold_windows

FS = 20e9
N_UI = 2048
N = N_UI * 8                                    # 2.5 GBd, 8 samples per UI: 819.2 ns
G = ws.Grid(fs=FS, n=N)
NS = 1e-9
HOLDS = [Hold("host", 40 * NS, 240 * NS, field="cmd"), Hold("dev", 300 * NS, 500 * NS, field="rsp"),
         Hold("host", 560 * NS, 700 * NS, field="ack")]
HOST = ws.Signal().lossy(loss_db=4.0, loss_at_ghz=2.0)
DEV = ws.Signal().reflect(td_ps=2000.0, gamma_s=0.4, gamma_l=0.5, n_bounce=4)


def _src(**kw):
    return ws.Signal(seed=3, grid=G, lead_in=None).carrier("nrz", n_ui=N_UI, **kw)


def _gate(x, who, level=0.0):
    """`who`'s drive with idle tau 0: x - level inside its holds, zero elsewhere."""
    e = np.zeros_like(x)
    for w in hold_windows(HOLDS, FS, N):
        if w["who"] == who:
            e[w["start"]:w["stop"]] = x[w["start"]:w["stop"]] - level
    return e


def test_one_holder_holding_everything_is_that_channel_bit_for_bit():
    want = _src().lossy(loss_db=4.0, loss_at_ghz=2.0).waveform()
    got = _src().holders(holds=[Hold("host", 0.0, N / FS)], channels={"host": HOST},
                         idle={"level": 0.0}).waveform()
    np.testing.assert_array_equal(got, want)


def test_two_holders_are_the_sum_of_each_drive_through_its_own_channel():
    x = _src().waveform()
    got = _src().holders(holds=HOLDS, channels={"host": HOST, "dev": DEV},
                         idle={"level": 0.0}).waveform()
    want = (P.lossy_channel(_gate(x, "host"), grid=G, loss_db=4.0, loss_at_ghz=2.0)
            + P.multi_reflection(_gate(x, "dev"), grid=G, td_ps=2000.0, gamma_s=0.4,
                                 gamma_l=0.5, n_bounce=4))
    assert np.max(np.abs(got - want)) < 1e-13 * np.ptp(want)


def test_a_reflection_only_in_one_holders_channel_stays_in_its_bursts():
    """The host's channel is the drive as it is; the device's carries a 2 ns echo. The host's
    bursts are the drive exactly, the device's carry the echo, its tail rings on for a few round
    trips past its release, and after that the parked bus is flat at its level."""
    level = -0.2
    x = _src().waveform()
    y = _src().holders(holds=HOLDS, channels={"host": {"ops": []}, "dev": DEV},
                       idle={"level": level}).waveform()
    w = {h["field"]: slice(h["start"], h["stop"]) for h in hold_windows(HOLDS, FS, N)}
    np.testing.assert_allclose(y[w["cmd"]], x[w["cmd"]], rtol=0, atol=1e-15)   # (x-v)+v: an ULP
    np.testing.assert_allclose(y[w["ack"]], x[w["ack"]], rtol=0, atol=1e-15)
    assert np.max(np.abs(y[w["rsp"]] - x[w["rsp"]])) > 0.1          # the echo is in the response
    ring = int(4 * 2 * 2 * NS * FS)                     # four round trips of 2*td: the last echo
    after = slice(w["rsp"].stop + ring, w["ack"].start)
    np.testing.assert_allclose(y[after], level, atol=1e-12)
    np.testing.assert_array_equal(y[:w["cmd"].start], level)            # parked before anyone


def test_a_released_bus_relaxes_to_its_level_with_the_stated_time_constant():
    level, tau = 0.3, 5 * NS
    x = _src().waveform()
    y = _src().holders(holds=HOLDS, channels={"host": {"ops": []}, "dev": {"ops": []}},
                       idle={"level": level, "tau_s": tau}).waveform()
    w = hold_windows(HOLDS, FS, N)
    end, nxt = w[0]["stop"], w[1]["start"]
    k = np.arange(1, nxt - end + 1)
    want = level + (x[end - 1] - level) * np.exp(-k / (tau * FS))
    np.testing.assert_allclose(y[end:nxt], want, rtol=0, atol=1e-15)
    np.testing.assert_allclose(y[nxt:w[1]["stop"]], x[nxt:w[1]["stop"]], rtol=0, atol=1e-15)


def test_the_tail_of_one_holder_overlaps_the_next():
    """Superposition keeps a holder's ringing past its hold: back-to-back holds, and the second
    holder's first samples carry the first one's echo."""
    holds = [Hold("host", 0.0, 200 * NS), Hold("dev", 200 * NS, N / FS)]
    x = _src().waveform()
    echo = ws.Signal().reflect(td_ps=2000.0, gamma_s=0.4, gamma_l=0.5, n_bounce=4)
    y = _src().holders(holds=holds, channels={"host": echo, "dev": {"ops": []}},
                       idle={"level": 0.0}).waveform()
    k = int(200 * NS * FS)
    assert np.max(np.abs(y[k:k + 200] - x[k:k + 200])) > 0.05


@pytest.mark.parametrize("change", ["level", "tau_s", "hold", "channel"])
def test_every_knob_moves_the_output(change):
    kw = dict(holds=HOLDS, channels={"host": HOST, "dev": DEV},
              idle={"level": 0.0, "tau_s": 2 * NS})
    alt = dict(kw)
    if change == "level":
        alt["idle"] = {"level": 0.25, "tau_s": 2 * NS}
    elif change == "tau_s":
        alt["idle"] = {"level": 0.0, "tau_s": 8 * NS}
    elif change == "hold":
        alt["holds"] = [HOLDS[0], Hold("dev", 320 * NS, 500 * NS), HOLDS[2]]
    else:
        alt["channels"] = {"host": HOST, "dev": ws.Signal().reflect(
            td_ps=2000.0, gamma_s=0.4, gamma_l=0.2, n_bounce=4)}
    a, b = _src().holders(**kw), _src().holders(**alt)
    assert a.recipe() != b.recipe()
    assert np.sqrt(np.mean((a.waveform() - b.waveform()) ** 2)) > 1e-4


def test_the_recipe_is_json_and_replays_bit_identically():
    sig = _src().holders(holds=HOLDS, channels={"host": HOST, "dev": DEV},
                         idle={"level": 0.1, "tau_s": 2 * NS})
    r = json.loads(json.dumps(sig.recipe()))
    assert r["ops"][1]["holds"][1] == {"who": "dev", "t0": 300 * NS, "t1": 500 * NS,
                                       "field": "rsp"}
    assert r["ops"][1]["channels"]["dev"]["ops"][0]["op"] == "reflect"
    np.testing.assert_array_equal(ws.Signal.from_recipe(r).waveform(), sig.waveform())


def test_it_takes_no_lead_in_and_the_default_renders_without_one():
    sig = (ws.Signal(seed=3, grid=G).carrier("nrz", n_ui=N_UI)
           .holders(holds=HOLDS, channels={"host": HOST, "dev": DEV}, idle={"level": 0.0}))
    assert sig.lead_plan() is None
    with pytest.raises(ValueError, match="holders.*ABSOLUTE times"):
        sig.with_lead_in("auto").waveform()


@pytest.mark.parametrize("kw,msg", [
    (dict(idle=None), "Say what the bus does when nobody holds it"),
    (dict(idle={"level": 0.0, "settle": 1e-9}), "nothing would read"),
    (dict(channels={"host": HOST}), r"\['dev'\] hold the bus and have no channel"),
    (dict(channels={"host": HOST, "dev": ws.Signal().rx_noise(rms=0.01)}),
     "must be linear and time-invariant"),
    (dict(channels={"host": HOST, "dev": [{"op": "lossy"}]}), "a channel is a stage"),
    (dict(holds=[Hold("host", 0.0, 100 * NS), Hold("dev", 90 * NS, 200 * NS)]),
     "before 'host' let go.*contention"),
])
def test_refusals_name_the_problem(kw, msg):
    base = dict(holds=HOLDS, channels={"host": HOST, "dev": DEV}, idle={"level": 0.0})
    with pytest.raises(ValueError, match=msg):
        _src().holders(**{**base, **kw}).waveform()


def test_a_channel_for_a_holder_that_never_speaks_is_allowed():
    a = _src().holders(holds=HOLDS, channels={"host": HOST, "dev": DEV}, idle={"level": 0.0})
    b = _src().holders(holds=HOLDS, channels={"host": HOST, "dev": DEV, "spare": HOST},
                       idle={"level": 0.0})
    np.testing.assert_array_equal(a.waveform(), b.waveform())
