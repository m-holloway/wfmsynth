"""The parameter names each op accepts. GENERATED -- see tools/derive_op_keys.py.

Regenerate with:  python tools/derive_op_keys.py > wfmsynth/opkeys.py
"""
from __future__ import annotations

import difflib
import os

# Keys that are structure rather than parameters. Anything else beginning with an
# underscore is the annotation namespace and is also allowed through.
STRUCTURAL = frozenset({"op"})

# The word ANOTHER op uses for the same idea, where the nearest-spelling hint cannot
# find it: (op, what was passed) -> what this op calls it.
SAID_AS = {
    ("awgn", "ebn0_db"): 'eb_n0_db= (spelled as es_n0_db= is)',
    ("awgn", "esn0_db"): 'es_n0_db=',
    ("carrier", "prbs"): "pattern='prbs7' (also 'prbs15', 'clock', ...), with seed= for its phase; prbs=<order> is how `iq` and `coded` say it",
    ("carrier", "transition_s"): 'tr_s= (the 10-90 % time of an edge, in seconds)',
    ("combine", "by"): 'others= (the peer signals); by= is the one signal of gain / offset / gate / delay',
    ("combine", "kind"): "how= ('sum' | 'product' | 'min' | 'max')",
    ("delay", "delay_s"): 'by= (seconds: a number, or a sub-chain)',
    ("delay", "t_s"): 'by= (seconds: a number, or a sub-chain)',
    ("downconvert", "fs_hz"): 'fs_out_hz= (the decimated rate, in Sa/s)',
    ("downconvert", "fs_out"): 'fs_out_hz= (the decimated rate, in Sa/s)',
    ("downconvert", "lpf_hz"): 'lpf=dict(pass_hz=..., stop_hz=..., atten_db=...): the filter is a spec, and each number in it carries its unit',
    ("gate", "level"): "threshold= (the crossing level; `trigger` calls it level=, a scope's word)",
    ("iq", "pattern"): 'prbs=<order>, e.g. prbs=15 (with prbs_seed= / prbs_phase=); pattern= names a sequence on `carrier`',
    ("iq", "seed"): "prbs_seed= (the PRBS's starting state, which is its phase)",
    ("laser", "speed_nm_s"): 'speed_nm_per_s=',
    ("laser", "wavelength_nm"): 'start_nm= (alone it is a laser standing still; with stop_nm= or speed_nm_per_s= a sweep)',
    ("law", "level"): "threshold= (the crossing level; `trigger` calls it level=, a scope's word)",
    ("ofdm", "pattern"): 'prbs=<order>, e.g. prbs=15 (with prbs_seed= / prbs_phase=)',
    ("ofdm", "seed"): "prbs_seed= (the PRBS's starting state, which is its phase)",
    ("ofdm", "symbols"): 'n_symbols= (how many OFDM symbols); the values on the resource grid come from constellation= with prbs= or bits=, and pilots=',
    ("resonator", "fsr_nm"): 'fsr_hz= (ws.recipes.ring takes fsr_nm=)',
    ("resonator", "q"): 'intrinsic_hz= and coupling_hz= (its two linewidths); from a Q and an extinction, ws.recipes.ring(chain, wavelength_nm=, q=, extinction_db=)',
    ("switch", "level"): "threshold= (the crossing level; `trigger` calls it level=, a scope's word)",
    ("trigger", "threshold"): "level= (a scope's word; `gate`, `switch` and law('comparator') call it threshold=)",
}

OP_KEYS = {
    "ac_couple": frozenset({"fc_frac", "fc_hz"}),
    "acquire": frozenset({"profile", "tap"}),
    "agc": frozenset({"gain_limits", "metric", "on_limit", "q", "target", "tau_s"}),
    "awgn": frozenset({"bits_per_symbol", "bw_hz", "eb_n0_db", "es_n0_db", "ref_power", "snr_db"}),
    "burst": frozenset({"edge_frac", "fs", "off", "phase_s", "t_off_s", "t_on_s"}),
    "capture": frozenset({"annotations", "byteorder", "check", "columns", "dtype", "fc_hz", "format", "fs_hz", "n", "path", "resample", "scale", "sha256", "values", "variable"}),
    "carrier": frozenset({"amp", "amp1", "amp2", "band_hi_hz", "band_limit_tr", "band_lo_hz", "causal", "cycles", "decay", "df", "duty", "dwell", "f0_hz", "f1_hz", "f2_hz", "f_hz", "fn", "jitter", "kind", "level", "levels", "method", "n", "n_ui", "offset", "pattern", "phase1_rad", "phase2_rad", "phase_rad", "pink_frac", "rms", "seed", "start", "symmetry", "t_start_frac", "t_start_s", "t_step_frac", "t_step_s", "tau_frac", "tau_s", "tr_frac", "tr_s", "transitions", "v_hi", "v_lo", "width_frac", "width_s"}),
    "cascade": frozenset({"method", "node", "path"}),
    "coded": frozenset({"bits", "block", "causal", "header", "jitter", "levels", "lsb_first", "n", "n_bits", "pattern", "poly", "prbs", "prbs_phase", "prbs_seed", "rd", "scheme", "seed", "symbols", "sync", "tr_frac"}),
    "combine": frozenset({"gains", "how", "others"}),
    "crosstalk": frozenset({"aggressor", "amp", "amp1", "amp2", "band_hi_hz", "band_limit_tr", "band_lo_hz", "causal", "coupling", "cycles", "decay", "df", "duty", "f0_hz", "f1_hz", "f2_hz", "f_hz", "fn", "jitter", "kind", "level", "method", "n", "n_ui", "offset", "pattern", "phase1_rad", "phase2_rad", "phase_rad", "pink_frac", "rms", "seed", "symmetry", "t_start_frac", "t_start_s", "t_step_frac", "t_step_s", "tau_frac", "tau_s", "td_frac", "tr_frac", "tr_s", "v_hi", "v_lo", "width_frac", "width_s"}),
    "crosstalk_matrix": frozenset({"aggressors", "baud_offsets", "couplings", "echo_db", "echo_f_hp_hz", "echo_td_ps", "fext_db", "kind", "next_db", "next_td_ps", "seeds", "synchronous"}),
    "ctle": frozenset({"dc_gain", "fp1_ghz", "fp2_ghz", "fz_ghz"}),
    "dac": frozenset({"bits", "clip", "full_scale", "headroom_pct"}),
    "dcd": frozenset({"frac_ui", "half_width", "plateau_ui", "ps", "threshold"}),
    "de_emphasis": frozenset({"db", "spb"}),
    "delay": frozenset({"by", "max_rate"}),
    "dfe": frozenset({"causal", "cdr", "levels", "output", "scale", "taps"}),
    "digitize": frozenset({"bits", "enob", "full_scale", "interleave", "n_out", "noise_rms", "snr_db"}),
    "dispersion": frozenset({"strength"}),
    "downconvert": frozenset({"fc_hz", "fs_out_hz", "lpf", "phase_rad"}),
    "drift": frozenset({"amount", "kind", "shape"}),
    "edfa": frozenset({"gain_db", "nf_db", "p_ase_scale"}),
    "eo": frozenset({"adiabatic", "alpha", "bias", "er_db", "kind", "linewidth_hz", "p_avg", "vpi"}),
    "events": frozenset({"aggressor", "amp", "amp1", "amp2", "band_hi_hz", "band_limit_tr", "band_lo_hz", "causal", "count", "cycles", "decay", "depth", "df", "duty", "every", "f0_hz", "f1_hz", "f2_hz", "f_hz", "floor", "fn", "fraction", "hold_frac", "indices", "intervals", "jitter", "kind", "level", "method", "min_run", "motif", "n", "n_ui", "offset", "on", "pattern", "phase1_rad", "phase2_rad", "phase_rad", "pink_frac", "polarity", "q", "rate_hz", "rms", "samples", "seed", "severity", "symbols", "symmetry", "t_start_frac", "t_start_s", "t_step_frac", "t_step_s", "tau_frac", "tau_s", "times", "tr_factor", "tr_frac", "tr_s", "transitions_only", "v_clamp", "v_hi", "v_lo", "which", "width", "width_frac", "width_s", "zeta"}),
    "fiber": frozenset({"D_ps_nm_km", "atten_db_km", "gamma_per_w_km", "length_km", "wavelength_nm"}),
    "filter": frozenset({"baud", "beta", "btype", "f_hz", "gain", "kind", "order", "poles", "ripple_db", "shape", "sos", "span_ui", "stop_db", "taps", "tau_s", "zero_phase", "zeros"}),
    "freq_offset": frozenset({"drift_hz_per_s", "f_hz", "fold_db"}),
    "gain": frozenset({"by"}),
    "gate": frozenset({"by", "off", "threshold"}),
    "holders": frozenset({"channels", "holds", "idle"}),
    "hybrid_echo": frozenset({"amp", "amp1", "amp2", "band_hi_hz", "band_limit_tr", "band_lo_hz", "causal", "cycles", "decay", "df", "duty", "f0_hz", "f1_hz", "f2_hz", "f_hp_frac", "f_hp_hz", "f_hz", "fn", "isolation_db", "jitter", "kind", "level", "method", "n", "n_ui", "offset", "own", "pattern", "phase1_rad", "phase2_rad", "phase_rad", "pink_frac", "rms", "seed", "symmetry", "t_start_frac", "t_start_s", "t_step_frac", "t_step_s", "tau_frac", "tau_s", "td_ps", "td_samples", "tr_frac", "tr_s", "v_hi", "v_lo", "width_frac", "width_s"}),
    "intra_pair_skew": frozenset({"gain_imbalance", "skew_ps"}),
    "iq": frozenset({"amp", "beta", "bits", "constellation", "n", "n_bits", "prbs", "prbs_phase", "prbs_seed", "pulse", "span_ui", "symbols"}),
    "iq_imbalance": frozenset({"gain_db", "phase_deg"}),
    "iq_offset": frozenset({"i", "q"}),
    "laser": frozenset({"bow_nm", "hops", "power", "ripple_hz", "ripple_nm", "speed_nm_per_s", "start_nm", "stop_nm"}),
    "law": frozenset({"alpha_a", "alpha_phi_rad", "beta_a", "beta_phi", "bits", "center", "coeffs", "gain", "hi", "hysteresis", "i_sat", "ideality", "initial", "kind", "lo", "mode", "r_load_ohm", "sat", "smoothness", "threshold", "v_hi", "v_lo", "v_thermal", "width"}),
    "lossy": frozenset({"causal", "eps_r", "guard", "length_in", "linear", "loss_at_ghz", "loss_db", "method", "skin_k", "tand", "trend", "trend_floor_db"}),
    "modulate": frozenset({"amp", "amp1", "amp2", "band_hi_hz", "band_limit_tr", "band_lo_hz", "causal", "cycles", "decay", "depth", "dev_hz", "dev_rad", "df", "duty", "f0_hz", "f1_hz", "f2_hz", "f_hz", "fc_hz", "fn", "jitter", "kind", "level", "message", "method", "n", "n_ui", "offset", "pattern", "phase1_rad", "phase2_rad", "phase_rad", "pink_frac", "rms", "seed", "suppressed", "symmetry", "t_start_frac", "t_start_s", "t_step_frac", "t_step_s", "tau_frac", "tau_s", "tr_frac", "tr_s", "v_hi", "v_lo", "width_frac", "width_s"}),
    "multipair": frozenset({"echo_db", "echo_f_hp_hz", "echo_td_ps", "fext_db", "levels", "local_seed", "n_ui", "next_db", "next_td_ps", "pattern", "remote_seed", "tr_frac"}),
    "net": frozenset({"agents", "drivers", "elements", "follow", "holds", "nodes", "on_when", "probe", "rails", "rest", "schedule"}),
    "network": frozenset({"drivers", "elements", "method", "nodes", "probe", "rails", "schedule"}),
    "nonlinearity": frozenset({"a_base", "compression", "level_noise", "rise_fall_ratio"}),
    "ofdm": frozenset({"active", "amp", "bits", "constellation", "cp", "n", "n_fft", "n_symbols", "name", "pilots", "prbs", "prbs_phase", "prbs_seed", "scs_hz", "source", "window"}),
    "offset": frozenset({"by"}),
    "open_drain": frozenset({"amp", "amp1", "amp2", "band_hi_hz", "band_limit_tr", "band_lo_hz", "c_bus_f", "causal", "center", "cycles", "decay", "df", "duty", "f0_hz", "f1_hz", "f2_hz", "f_hz", "fn", "jitter", "kind", "level", "method", "n", "n_ui", "offset", "others", "pattern", "phase1_rad", "phase2_rad", "phase_rad", "pink_frac", "r_pullup_ohm", "r_sink_b_ohm", "r_sink_ohm", "rms", "second", "seed", "symmetry", "t_start_frac", "t_start_s", "t_step_frac", "t_step_s", "tau_frac", "tau_s", "tr_frac", "tr_s", "v0", "v_dd", "v_hi", "v_lo", "width_frac", "width_s"}),
    "optical": frozenset({"bw_hz", "er_db", "p_avg", "photons_per_unit", "rin_db_per_hz", "shot"}),
    "optical_mpi": frozenset({"delay_samples", "reflectivity"}),
    "pass_fet": frozenset({"amp", "amp1", "amp2", "band_hi_hz", "band_limit_tr", "band_lo_hz", "causal", "cycles", "decay", "df", "diode_drop", "diode_on_ohm", "duty", "f0_hz", "f1_hz", "f2_hz", "f_hz", "fn", "gate", "jitter", "kind", "level", "method", "n", "n_ui", "offset", "pattern", "phase1_rad", "phase2_rad", "phase_rad", "pink_frac", "r_load_ohm", "rds_on_ohm", "rms", "seed", "symmetry", "t_start_frac", "t_start_s", "t_step_frac", "t_step_s", "tau_frac", "tau_s", "tr_frac", "tr_s", "v_hi", "v_lo", "v_rail_hi", "v_rail_lo", "vth", "width_frac", "width_s"}),
    "phase_noise": frozenset({"profile"}),
    "photodetect": frozenset({"photons_per_unit", "responsivity", "shot"}),
    "probe": frozenset({"ac_fc_hz", "atten", "bw_hz", "c_load_f", "causal", "compensate", "coupling", "kind", "l_gnd_h", "noise_rms", "order", "overload_range", "overload_tau_s", "r_source", "r_term_ohm"}),
    "reflect": frozenset({"gamma_l", "gamma_s", "n_bounce", "node", "td_frac", "td_ps", "td_samples"}),
    "resonant_reflect": frozenset({"f0_frac", "f0_ghz", "gamma0", "guard", "linear", "method", "q", "td_frac", "td_ps"}),
    "resonator": frozenset({"by", "coupling_hz", "fsr_hz", "intrinsic_hz", "split_hz", "wavelength_nm"}),
    "rx_ffe": frozenset({"pre", "spacing_ui", "spb", "tap_spacing", "taps"}),
    "rx_noise": frozenset({"bw_hz", "density", "exact_rms", "rms"}),
    "sample_clock": frozenset({"band_tol", "drift_ppm_per_s", "half_width", "n_out", "phase0_s", "ppm", "span"}),
    "scope": frozenset({"bw_hz", "causal", "kind", "order"}),
    "sequence": frozenset({"join", "segments", "t_join_s"}),
    "sparam": frozenset({"band", "band_tol", "check", "dc", "dt_s", "freqs", "guard", "linear", "method", "mode", "n_ports", "path", "ports", "pulse", "s21", "step", "symbol_s", "t0_s", "term", "z0"}),
    "spur": frozenset({"dbc", "f_hz", "phase_rad", "ref_power"}),
    "ssc": frozenset({"f_ssc", "profile", "spread"}),
    "store": frozenset({"bits", "clip", "dither_lsb", "full_scale", "headroom"}),
    "supply_coupling": frozenset({"am_depth", "f_ripple_hz", "psij_ps", "supply"}),
    "switch": frozenset({"inputs", "select", "t_switch_s", "threshold"}),
    "symbols": frozenset({"bits", "block", "causal", "header", "jitter", "levels", "lsb_first", "n", "n_bits", "pattern", "poly", "prbs", "prbs_phase", "prbs_seed", "rd", "scheme", "seed", "symbols", "sync", "tr_frac"}),
    "tia": frozenset({"bw_hz", "gain", "thermal_rms"}),
    "timebase": frozenset({"rms_ps"}),
    "timing": frozenset({"phase_noise", "pj", "rj_ps", "ssc", "wander"}),
    "trigger": frozenset({"average", "condition", "holdoff_s", "hysteresis", "jitter_s", "level", "n_segments", "on", "post_s", "pre_s", "runt_level", "slope", "width_s"}),
    "tx_ffe": frozenset({"pre", "spb", "taps"}),
    "upconvert": frozenset({"fc_hz", "fold_db", "phase_rad"}),
    "use": frozenset({"name"}),
}


def check(op, params):
    """Raise on a parameter this op does not read.

    Ops take their parameters as a dict, so without this an invented or misspelled name is
    accepted and silently does nothing: the record renders, the digest is stable, and it is not
    the record that was asked for. `scope(causal=False)` was once exactly this -- the flag was
    missing from the op's forwarding list, so it rendered the causal path and hashed identically
    to the default.

    Unknown ops are left alone; `compose` reports those with the list of what it can execute.
    """
    if op not in OP_KEYS:
        return
    allowed = OP_KEYS[op]
    unknown = [k for k in params
               if k not in allowed and k not in STRUCTURAL and not k.startswith("_")]
    if not unknown:
        return
    audit = os.environ.get("WFMSYNTH_OPKEY_AUDIT")
    if audit:
        # Maintenance hook. Set the variable to a path and run the suite to collect every key the
        # real code passes that this table lacks, instead of failing on the first one. That is how
        # the table is repaired after an op learns a parameter the derivation cannot see.
        with open(audit, "a") as fh:
            for k in sorted(unknown):
                fh.write(f"{op}" + chr(9) + f"{k}" + chr(10))
        return
    lines = []
    for k in sorted(unknown):
        near = difflib.get_close_matches(k, sorted(allowed), n=2, cutoff=0.6)
        lines.append(f"  {k!r}" + (f" -- {op} says {SAID_AS[op, k]}" if (op, k) in SAID_AS
                                   else f" -- did you mean {' or '.join(repr(n) for n in near)}?"
                                   if near else ""))
    raise TypeError(
        f"op {op!r} does not take " + ", ".join(repr(k) for k in sorted(unknown)) + ".\n"
        + "\n".join(lines)
        + f"\n  {op!r} takes: " + ", ".join(sorted(allowed))
        + "\nA parameter an op does not read would be recorded in the recipe and change nothing.")

