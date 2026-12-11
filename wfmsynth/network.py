"""
wfmsynth.network -- a STATIC branched network with lossy lines, solved in the frequency domain.

`cascade` is a series chain: one source, one load, no junction. `net` solves a branched topology
that SWITCHES, exactly, in the time domain -- but its lines are lumped L-C ladders with DC loss
only, an approximation with a cutoff. A probe on a multi-drop or branched board sees neither:
the loss of every segment it is fed through, the reflection from every termination and every
lightly loaded stub, the capacitance at every node. This module is that case (#117), which is
#72's deferred "transmission lines inside a net", for a network that does not switch.

WHAT A NETWORK IS HERE
----------------------
`net`'s vocabulary, so a description moves between the two solvers, plus a line:

    spec = {
      "nodes": ["tx", "j", "a", "b"],
      "elements": [
        {"id": "t0", "kind": "line", "a": "tx", "b": "j", "z0_ohm": 50.0, "length_in": 3.0},
        {"id": "ta", "kind": "line", "a": "j",  "b": "a", "z0_ohm": 50.0, "length_in": 1.5},
        {"id": "tb", "kind": "line", "a": "j",  "b": "b", "z0_ohm": 50.0, "length_in": 0.4},
        {"id": "ra", "kind": "r", "a": "a", "b": "gnd", "ohm": 50.0},
        {"id": "ca", "kind": "c", "a": "a", "b": "gnd", "farad": 1.5e-12},
        {"id": "cb", "kind": "c", "a": "b", "b": "gnd", "farad": 2e-12},     # a stub, lightly loaded
      ],
      "drivers": [{"id": "tx", "node": "tx", "ohm": 50.0}],
    }

Elements are `r` (`ohm`), `c` (`farad`), `l` (`henry`, optional series `ohm`) as in `net`, and

    {"kind": "line", "a", "b", "z0_ohm", "td_ps" | "length_in", ...the loss of `sparam.line`}

a uniform line between two nodes, its return the reference. Its propagation IS `sparam.line`'s
S21 -- the one loss law of `lossy` and `cascade` (`physics.insertion_loss_db`: skin effect and
dielectric loss from `tand`/`eps_r`/`skin_k`, or pinned by `loss_db` at `loss_at_ghz`, or a fitted
`trend`), with its minimum-phase dispersion when `causal` (the default). So one matched line here
is `cascade`'s line to round-off, not approximately. `b` may be "gnd": a shorted stub.

The ONE driver is the arriving waveform, as a Thevenin level behind its `ohm` (0 is an ideal
source), and the op returns the voltage at `probe`. The record's units go straight through: a
network is linear, so a +/-1 carrier comes out as +/-1 times the network's response.

HOW IT IS SOLVED, AND WHY IT IS WELL CONDITIONED AT EVERY FREQUENCY
------------------------------------------------------------------
Modified nodal analysis at each frequency of the transform: the node voltages, plus a branch
current for the driver and for each inductor, plus TWO for each line. A line is written in its
travelling waves rather than its admittance matrix,

    V_b - Z0 I_b = P (V_a + Z0 I_a)          V_a - Z0 I_a = P (V_b + Z0 I_b)

(`I_a`, `I_b` the currents INTO the line at each end, `P = exp(-gamma l)` its propagation), whose
coefficients stay bounded for every P from 1 to 0. The admittance form `coth(gamma l) / Z0`
divides by zero at DC, where a line is a short; the ABCD form `cosh`, `sinh` overflows where it
is lossy. This form is exact at both: at DC it says `V_a = V_b, I_a = -I_b`, and fully lossy it
says each end looks like Z0. An inductor and the driver are branch equations for the same
reason, so neither an ideal source nor a resistance-free inductor needs a number nobody stated.

It is applied as every other LTI stage is -- `physics.apply_transfer`, a LINEAR convolution
padded past the network's own measured response, the record's ends held -- so the guard-time
question has the library's one answer, and the op sizes a lead-in like any channel.

WHAT IS REFUSED, so nothing is silently not modelled
----------------------------------------------------
  * a node with no DC path to the reference (only capacitors hold it): its level at DC is
    undefined. Give it the leakage or termination it really has.
  * a loop of zero-resistance branches (lines, `l` with no `ohm`, an ideal driver): the DC
    current around it is undefined.
  * `rails`, a driver `volts`, `state` or `source`, a second driver, a `schedule`: this op is
    LINEAR in the one arriving waveform, which is what lets it be a channel with a lead-in. A
    fixed level is an `offset` after it; a switched network is `net`.

WHAT IS DEFERRED, stated so nobody infers it
--------------------------------------------
Several drivers and DC rails (superposition is exact, but a level is not LTI and the lead-in
rules care); the join with `net`'s schedule (a static network between events, reduced to a
Thevenin model at the switched nodes); a Touchstone N-port block inside the network (measured
data outside its band raises passivity and extrapolation questions of its own); a
Djordjevic-Sarkar dielectric, which belongs in `insertion_loss_db` so that `lossy`, `cascade`
and this op get it at once; coupled lines.
"""
from __future__ import annotations

import numpy as np

GND = "gnd"

_LINE_LOSS = ("eps_r", "ps_per_in", "causal", "tand", "skin_k", "loss_db", "loss_at_ghz",
              "trend", "trend_floor_db", "loss_length_in")
_ELEMENT_KEYS = {"r": frozenset({"id", "kind", "a", "b", "ohm"}),
                 "c": frozenset({"id", "kind", "a", "b", "farad"}),
                 "l": frozenset({"id", "kind", "a", "b", "henry", "ohm"}),
                 "line": frozenset({"id", "kind", "a", "b", "z0_ohm", "td_ps", "length_in",
                                    *_LINE_LOSS})}
_DRIVER_KEYS = frozenset({"id", "node", "ohm"})
_SPEC_KEYS = frozenset({"nodes", "elements", "drivers"})

# Named rather than "unknown key": each is a real thing to reach for, and absent for a reason.
_NOT_HERE = {
    "rails": "a rail is a fixed LEVEL, and this op is linear in the one arriving waveform -- "
             "that is what makes it a channel that takes a lead-in. Terminate to gnd and add the "
             "level after it with offset(), or solve a switched net with net(). Several sources "
             "and rails are deferred (see wfmsynth.network)",
    "schedule": "a static network does not switch. A network that switches is net(), and joining "
                "the two (a static network per state of the schedule) is deferred",
    "volts": "the driver's level IS the arriving waveform; a fixed level is not LTI. Add it "
             "after the op with offset()",
    "state": "a static network does not switch; net() switches",
    "source": "the driver's level is the waveform arriving at this op. A second, independently "
              "driven source is deferred (see wfmsynth.network)",
}

# Frequencies per batched solve: the working set is BLOCK * M * M complex numbers.
_BLOCK = 4096


def _real_pos(e, k, eid, zero_ok=False):
    v = e.get(k)
    try:
        f = float(v)
    except (TypeError, ValueError):
        f = float("nan")
    if not np.isfinite(f) or f < 0 or (f == 0 and not zero_ok):
        raise ValueError(f"network: {eid!r} needs {k} {'>= 0' if zero_ok else '> 0'}, got {v!r}")
    return f


def check(spec):
    """Validate a network description; return ``(index, elements, driver)``. Every refusal
    names the thing it refuses."""
    for k in spec:
        if k in _NOT_HERE:
            raise ValueError(f"network: {k!r} -- {_NOT_HERE[k]}.")
    unknown = sorted(k for k in spec if k not in _SPEC_KEYS and not str(k).startswith("_"))
    if unknown:
        raise ValueError(f"network: unknown key(s) {unknown}; a network is {sorted(_SPEC_KEYS)}")
    nodes = list(spec.get("nodes", []))
    if not nodes:
        raise ValueError("network: 'nodes' is empty; there is nothing to solve for")
    if len(set(nodes)) != len(nodes):
        raise ValueError(f"network: duplicate node names in {nodes}")
    if GND in nodes:
        raise ValueError(f"network: {GND!r} is the implicit 0 V reference, not a solved node")
    index = {nm: i for i, nm in enumerate(nodes)}
    known = set(nodes) | {GND}
    drivers = list(spec.get("drivers", []))
    if len(drivers) != 1:
        raise ValueError(f"network: takes exactly ONE driver -- the arriving waveform, behind "
                         f"its source resistance -- got {len(drivers)}. {_NOT_HERE['source']}.")
    ids, elements = set(), []
    for e, what in ([(e, "element") for e in spec.get("elements", [])]
                    + [(d, "driver") for d in drivers]):
        eid = e.get("id")
        if not eid:
            raise ValueError(f"network: every element and driver needs an 'id'; this one has "
                             f"none: {e}")
        if eid in ids:
            raise ValueError(f"network: duplicate id {eid!r}")
        ids.add(eid)
        if what == "driver":
            ok = _DRIVER_KEYS
            if "node" not in e:
                raise ValueError(f"network: driver {eid!r} has no 'node'")
        else:
            kind = str(e.get("kind", "")).lower()
            if kind not in _ELEMENT_KEYS:
                raise ValueError(f"network: element {eid!r} has kind {e.get('kind')!r}; this op "
                                 f"takes {sorted(_ELEMENT_KEYS)}")
            ok = _ELEMENT_KEYS[kind]
        for k in sorted(set(e) - ok):
            if str(k).startswith("_"):
                continue
            if k in _NOT_HERE:
                raise ValueError(f"network: {what} {eid!r} carries {k!r} -- {_NOT_HERE[k]}.")
            raise ValueError(f"network: {what} {eid!r} has unknown key {k!r}; it accepts "
                             f"{sorted(ok)}")
        for key in ("a", "b", "node"):
            if key in e and e[key] not in known:
                raise ValueError(f"network: {eid!r} references node {e[key]!r}, which is not a "
                                 f"listed node or {GND!r}. Known: {sorted(known)}")
        if what == "driver":
            if e["node"] == GND:
                raise ValueError(f"network: driver {eid!r} drives {GND!r}, the reference")
            _real_pos(e, "ohm", eid, zero_ok=True)
            continue
        if e["a"] == e["b"]:
            raise ValueError(f"network: {eid!r} connects {e['a']!r} to itself")
        if kind == "r":
            _real_pos(e, "ohm", eid)
        elif kind == "c":
            _real_pos(e, "farad", eid)
        elif kind == "l":
            _real_pos(e, "henry", eid)
            if "ohm" in e:
                _real_pos(e, "ohm", eid, zero_ok=True)
        else:
            _real_pos(e, "z0_ohm", eid)
            if "td_ps" not in e and "length_in" not in e:
                raise ValueError(f"network: line {eid!r} needs td_ps= or length_in=")
            for k in ("td_ps", "length_in"):
                if k in e:
                    _real_pos(e, k, eid)
            if ("loss_db" in e) != ("loss_at_ghz" in e):
                raise ValueError(f"network: line {eid!r} gives one of loss_db / loss_at_ghz; "
                                 f"the loss is pinned by the pair, so give both")
        elements.append({**e, "kind": kind})
    _check_dc(nodes, elements, drivers[0])
    return index, elements, drivers[0]


def _check_dc(nodes, elements, drv):
    """Refuse a node whose DC level is undefined, and a loop whose DC current is."""
    parent = {n: n for n in [*nodes, GND]}

    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    dc = [(e["a"], e["b"], e) for e in elements if e["kind"] != "c"]
    dc.append((drv["node"], GND, drv))
    for a, b, _e in dc:
        parent[find(a)] = find(b)
    floating = [n for n in nodes if find(n) != find(GND)]
    if floating:
        raise ValueError(
            f"network: {floating} {'has' if len(floating) == 1 else 'have'} no DC path to the "
            f"reference -- only capacitors hold {'it' if len(floating) == 1 else 'them'} -- so "
            f"the level at DC is undefined. Give each the leakage or termination it really has "
            f"(an 'r' to gnd or to a driven node).")
    parent = {n: n for n in [*nodes, GND]}
    for a, b, e in dc:
        short = (e.get("kind") in ("line",) or (e.get("kind") == "l" and not e.get("ohm"))
                 or (e is drv and float(e["ohm"]) == 0.0))
        if not short:
            continue
        ra, rb = find(a), find(b)
        if ra == rb:
            raise ValueError(
                f"network: {e['id']!r} closes a loop of branches with no DC resistance (lines, "
                f"inductors without 'ohm', an ideal driver), so the DC current around it is "
                f"undefined. Give one of them its series resistance.")
        parent[ra] = rb


def _line_P(e, freqs):
    """A line's propagation exp(-gamma l): `sparam.line`'s S21, the library's one loss law."""
    from . import sparam as SP
    kw = {k: e[k] for k in _LINE_LOSS if k in e}
    if "trend" in kw:
        kw["trend"] = tuple(kw["trend"])
    return SP.line(freqs, td_ps=e.get("td_ps"), length_in=e.get("length_in"), **kw).s21


def transfer(spec, freqs, probe):
    """The network's response from the driver's level to the voltage at `probe`, on `freqs` (Hz).

    A causal line (the default) needs a uniform DC-to-Nyquist axis, as `sparam.line` does; on
    any other axis give each line `causal=False`."""
    index, elements, drv = check(spec)
    if probe not in index:
        raise ValueError(f"network: probe {probe!r} is not a node; the nodes are {list(index)}")
    freqs = np.asarray(freqs, float)
    w = 2.0 * np.pi * freqs
    N = len(index)
    lines = [e for e in elements if e["kind"] == "line"]
    inds = [e for e in elements if e["kind"] == "l"]
    M = N + 1 + len(inds) + 2 * len(lines)
    A0 = np.zeros((M, M), complex)            # frequency-independent coefficients
    Aw = np.zeros((M, M), complex)            # coefficients of j*omega
    Ap = []                                   # per line: (rows, coefficients of P)

    def node(n):
        return index.get(n)                   # None for gnd

    def g_stamp(A, a, b, y):
        ia, ib = node(a), node(b)
        if ia is not None:
            A[ia, ia] += y
        if ib is not None:
            A[ib, ib] += y
        if ia is not None and ib is not None:
            A[ia, ib] -= y
            A[ib, ia] -= y

    def kcl(n, col, sign):
        i = node(n)
        if i is not None:
            A0[i, col] += sign

    for e in elements:
        if e["kind"] == "r":
            g_stamp(A0, e["a"], e["b"], 1.0 / float(e["ohm"]))
        elif e["kind"] == "c":
            g_stamp(Aw, e["a"], e["b"], 1j * float(e["farad"]))
    # the driver: V_node + R I = Vs (= 1), its current I injected INTO the node
    d = N
    A0[d, node(drv["node"])] = 1.0
    A0[d, d] = float(drv["ohm"])
    kcl(drv["node"], d, -1.0)
    k = N + 1
    for e in inds:                            # V_a - V_b - (R + jwL) I = 0, I from a to b
        ia, ib = node(e["a"]), node(e["b"])
        if ia is not None:
            A0[k, ia] = 1.0
        if ib is not None:
            A0[k, ib] = -1.0
        A0[k, k] = -float(e.get("ohm", 0.0) or 0.0)
        Aw[k, k] = -1j * float(e["henry"])
        kcl(e["a"], k, 1.0)
        kcl(e["b"], k, -1.0)
        k += 1
    for e in lines:                           # the travelling-wave form (module docstring)
        z0 = float(e["z0_ohm"])
        ia, ib = node(e["a"]), node(e["b"])
        r1, r2 = k, k + 1                     # rows; also the columns of I_a, I_b
        P = np.zeros((M, M), complex)
        # V_b - Z0 I_b - P (V_a + Z0 I_a) = 0
        if ib is not None:
            A0[r1, ib] = 1.0
        A0[r1, r2] = -z0
        if ia is not None:
            P[r1, ia] = -1.0
        P[r1, r1] = -z0
        # V_a - Z0 I_a - P (V_b + Z0 I_b) = 0
        if ia is not None:
            A0[r2, ia] = 1.0
        A0[r2, r1] = -z0
        if ib is not None:
            P[r2, ib] = -1.0
        P[r2, r2] = -z0
        kcl(e["a"], r1, 1.0)
        kcl(e["b"], r2, 1.0)
        Ap.append((_line_P(e, freqs), P))
        k += 2
    b = np.zeros(M, complex)
    b[d] = 1.0
    H = np.empty(len(freqs), complex)
    for s in range(0, len(freqs), _BLOCK):
        sl = slice(s, s + _BLOCK)
        A = A0 + w[sl, None, None] * Aw
        for p, Pm in Ap:
            A = A + p[sl, None, None] * Pm
        H[sl] = np.linalg.solve(A, np.broadcast_to(b, (A.shape[0], M))[..., None])[:, index[probe], 0]
    return H


def network_channel(x, spec, probe, grid=None, dt=None, linear=True, guard=None, method="fft"):
    """Apply a static network to `x`: the voltage at `probe` when `x` is the driver's level.
    See the module docstring; the convolution is `physics.apply_transfer`'s."""
    from . import physics as P
    x = np.asarray(x, float)
    if dt is None:
        if grid is None:
            raise ValueError("network_channel needs grid=Grid(...) or dt=")
        dt = grid.dt
    check(spec)                                # refuse before any transform is sized

    def make_H(nfft):
        return transfer(spec, np.fft.rfftfreq(nfft, d=dt), probe)

    return P.apply_transfer(x, make_H, linear=linear, guard=guard, method=method)


__all__ = ["check", "transfer", "network_channel", "GND"]
