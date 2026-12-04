"""
wfmsynth.bus — low-speed bus signaling primitives.

A scope measures far more than multi-gigabit serial: embedded buses (I2C, SPI, UART, CAN,
RS-485) at kHz–MHz rates, with their own signaling. Two things distinguish them from the
push-pull NRZ/PAM4 carriers:

  * open-drain / wired-AND (I2C, 1-Wire, CAN's dominant bit) — the line is pulled HIGH and any
    driver can only pull it LOW, so the bus is the logical AND of all drivers (a low anywhere
    wins). Bus contention and arbitration fall out of this.
  * framed slow signaling (UART) — an idle-high line with per-byte start/stop framing.

These are the primitives; a full protocol capture composes them (framing + open-drain + the
channel/probe effects the fast carriers already use).

A bus whose parties each see a DIFFERENT long-line channel -- its own output impedance, its own
termination -- is `holder_drives` below, which `Signal.holders` applies (#113).
"""
from __future__ import annotations

import numpy as np


def open_drain(drivers, high=1.0, low=0.0):
    """Open-drain / wired-AND bus. ``drivers`` is a list of 0/1 waveforms (1 = released/
    high-Z, 0 = actively pulling the line low). The line is ``high`` only where EVERY driver
    is released and ``low`` wherever any driver pulls — so a dominant (low) bit always wins,
    which is exactly bus contention / CAN arbitration."""
    d = np.stack([np.asarray(a) for a in drivers])
    released = np.all(d == 1, axis=0)
    return np.where(released, high, low)


def combine_drivers(drivers, law="wired_and", high=1.0, low=0.0):
    """Resolve N drivers sharing ONE net by a declared combine LAW — the multi-driver physics
    behind I2C multi-master, CAN arbitration and full-duplex/multi-drop buses. This is the Fabric's
    driver-set: several sources on a node, resolved to one line.

      wired_and    : the line is `high` only where EVERY driver is released (1); any driver pulling
                     (0) wins -> `low` (I2C / open-drain; identical to `open_drain`).
      dominant_min : the most-dominant (lowest) analog level present wins pointwise (CAN
                     dominant/recessive, where the dominant state pulls the differential one way).
      superpose    : the drivers add linearly (co-propagating waves on a shared medium).

    The loser of an arbitration is detectable where it drove a released/recessive level but read the
    combined line as pulled/dominant — that comparison is how a contention/arbitration label is placed."""
    d = np.stack([np.asarray(a, float) for a in drivers])
    if law == "wired_and":
        return np.where(np.all(d == 1, axis=0), high, low)
    if law == "dominant_min":
        return d.min(axis=0)
    if law == "superpose":
        return d.sum(axis=0)
    raise ValueError(f"unknown combine law {law!r} (use wired_and | dominant_min | superpose)")


def uart_frame(data_bytes, samples_per_bit=16, idle=1.0):
    """UART framing: an idle-high line with, per byte, a start bit (0), 8 LSB-first data bits,
    and a stop bit (1). Returns the bit-level waveform (``samples_per_bit`` samples per bit)."""
    bits = []
    for b in data_bytes:
        bits.append(0)                                  # start
        bits.extend((int(b) >> i) & 1 for i in range(8))   # 8 data bits, LSB first
        bits.append(1)                                  # stop
    return np.repeat(np.array(bits, float), int(samples_per_bit))


def uart_decode(wave, samples_per_bit=16):
    """Recover bytes from a UART waveform (inverse of `uart_frame`) — sample the middle of
    each bit of each 10-bit frame. Assumes the waveform starts at a frame."""
    spb = int(samples_per_bit)
    nbytes = len(wave) // (10 * spb)
    out = []
    for j in range(nbytes):
        base = j * 10 * spb
        b = 0
        for i in range(8):
            if wave[base + (1 + i) * spb + spb // 2] > 0.5:   # skip start bit, LSB first
                b |= (1 << i)
        out.append(b)
    return out


# ------------------------------------------------------------------ a channel per holder (#113)
# On a shared bus the channel is linear while one party drives it, but WHICH linear channel
# depends on who: a driver's output impedance terminates one end only while it drives, and a
# receiver may switch its termination per transaction, so the response to one symbol -- and its
# reflections -- differs from one driver to the next on a real capture. One channel over the
# whole record gets every driver but one wrong, and gets the parked bus wrong as well: a
# reflection that is right during a burst adds structure where nobody drives.
#
# So the record is split into each holder's DRIVE and each drive goes through that holder's own
# channel; the bus is the superposition. Every drive is stated relative to the bus's idle
# level, which is the Thevenin superposition of a termination to that level and a driver
# against it: a resistive divider gives `level + k*(v_driver - level)`, and so does this with a
# channel of DC gain k. A holder's tail -- its reflections still ringing after it let go --
# runs on past its hold and overlaps the next holder, because superposition says it does.
#
# WHAT IS ASSUMED, stated: each holder's channel is linear and time-invariant while it drives
# (`compose` refuses any other op in one); a holder letting go relaxes toward the idle level
# with ONE time constant, through its own channel, until someone else takes the bus; and at
# most one party holds at a time. Two holding at once is contention, which superposed linear
# channels would ADD rather than resolve, so it is refused -- a `net` resolves it.


def holder_spans(holds, fs, n):
    """``{who: [(lo, hi), ...]}``: each holder's merged holds as sample spans inside ``[0, n)``,
    by the same sample-boundary rule `scenario.hold_windows` and `net.solve` use, in the order
    holders first hold. Holders with no sample in the record are left out. Raises if two
    holders' spans overlap."""
    from .net import sample_at
    from .scenario import Hold, _spans
    hs = sorted((Hold.from_dict(h) for h in holds), key=lambda h: (h.t0, h.who))
    out = {}
    for who in dict.fromkeys(h.who for h in hs):
        sp = [(max(0, sample_at(a, fs)), min(int(n), sample_at(b, fs)))
              for a, b in _spans(hs, who)]
        sp = [(lo, hi) for lo, hi in sp if hi > lo]
        if sp:
            out[who] = sp
    flat = sorted((lo, hi, who) for who, sp in out.items() for lo, hi in sp)
    for (lo0, hi0, a), (lo1, hi1, b) in zip(flat, flat[1:]):
        if lo1 < hi0:
            raise ValueError(
                f"holders: {a!r} holds samples [{lo0}, {hi0}) and {b!r} takes the bus at "
                f"{lo1}, before {a!r} let go. Two parties driving at once is contention, which "
                f"a sum of each one's linear channel would ADD rather than resolve. Hand over "
                f"in the holds, or solve the contention as a `net`.")
    return out


def holder_drives(x, holds, fs, level, tau_s=0.0):
    """``{who: drive}``: the record `x` split into each holder's contribution, relative to the
    idle `level`, as the comment above `holder_spans` describes.

    A holder's drive is ``x - level`` while it holds. When it lets go, its drive relaxes from
    the last value it held toward zero (the bus toward `level`) as ``exp(-t/tau_s)`` -- at once
    for ``tau_s=0`` -- until anyone takes the bus again, and is zero after that. So
    ``level + sum(drives)`` is `x` where someone holds and the relaxing idle bus elsewhere:
    the record each holder's channel is then applied to.
    """
    x = np.asarray(x, float)
    n, fs, tau_s = len(x), float(fs), float(tau_s)
    if not (np.isfinite(tau_s) and tau_s >= 0):
        raise ValueError(f"holders: idle tau_s is a time constant and cannot be negative, got "
                         f"{tau_s!r}; 0 means the bus is at its idle level the moment it is "
                         f"let go")
    spans = holder_spans(holds, fs, n)
    starts = np.array(sorted(lo for sp in spans.values() for lo, _ in sp), dtype=np.int64)
    d = x - float(level)
    out = {}
    for who, sp in spans.items():
        e = np.zeros(n)
        for lo, hi in sp:
            e[lo:hi] = d[lo:hi]
            if tau_s > 0.0 and hi < n:
                j = int(np.searchsorted(starts, hi))
                end = int(starts[j]) if j < len(starts) else n
                e[hi:end] = d[hi - 1] * np.exp(-np.arange(1, end - hi + 1) / (tau_s * fs))
        out[who] = e
    return out
