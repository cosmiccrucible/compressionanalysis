"""Optional numba kernel for ``UniversalCompressor._process_fast``.

The audio-rate loop of the universal compressor (linked, no external sidechain, 1 or 2
channels) is a per-sample Python loop. When numba is installed this module compiles the same
loop, operation for operation and in float64, and ``UniversalCompressor._process_fast``
dispatches to it. Without numba, with ``COMPLENS_NUMBA=0``, or after any numba failure the
Python loop in ``model.py`` runs, unchanged.

Every parameter combination of ``_process_fast`` is ported (release modes single / program /
dual / auto / opto with all its refinements, feedback and feed-forward, peak and rms detector,
hysteresis, Analogue Stereo, GR distortion, the output stages, auto makeup, the target LUT).
Nothing is left on the Python path except what fails to compile.

This module never imports numba at import time and never raises on import: ``available()``
imports it lazily (and never when COMPLENS_NUMBA=0).
"""

from __future__ import annotations

import math
import os
import warnings
from typing import Any, Optional

import numpy as np

from .audio import EPS

_njit = None                            # numba.njit, set by available()
_AVAIL: Optional[bool] = None


def available() -> bool:
    """numba imports. Lazy and cached: importing this module never imports numba, and
    COMPLENS_NUMBA=0 (checked by ``enabled``) never reaches the import."""
    global _njit, _AVAIL
    if _AVAIL is None:
        try:
            from numba import njit
            _njit = njit
            _AVAIL = True
        except Exception:               # ImportError, or a broken install
            _njit = None
            _AVAIL = False
    return _AVAIL


class _Unsupported(Exception):
    """A parameter combination the kernel does not take; the Python loop handles it."""

# Per-process failure latch: set on the first exception from numba (import, typing, compile or
# run). Afterwards the Python loop runs for the rest of the process.
_FAILED = False
_WARNED = False

# Column layout of the per-channel coefficient array ``pc`` (shape (2, NPC)).
(P_ATT, P_REL, P_RLIN, P_RFAST, P_RSLOW, P_RMEM, P_HOLD, P_RMSA, P_PEAKR, P_THR, P_GRS,
 P_MKUP, P_HH, P_K2A, P_K2B, P_K3A, P_K3B, P_SD, P_SDEN, P_OTR0, P_ODOSE, P_OWREF, P_OMAX,
 P_OLIN, P_OEXT, P_OTA, P_OLVL, P_OHIST, P_OMID, P_OCREEP) = range(30)
NPC = 30

# Row layout of the state array ``st`` (shape (2, NST)).
(S_RMS, S_DET, S_GR, S_GF, S_GS, S_MEM, S_HOLD, S_FB, S_HY, S_LP) = range(10)
NST = 10

MODE_SINGLE, MODE_AUTO, MODE_DUAL, MODE_OPTO = 0, 1, 2, 3


def enabled() -> bool:
    """The kernel may be used: numba imports, COMPLENS_NUMBA is not "0", nothing failed yet."""
    if os.environ.get("COMPLENS_NUMBA", "") == "0" or _FAILED:
        return False
    return available()


def _fail(exc: BaseException) -> None:
    global _FAILED, _WARNED
    _FAILED = True
    if not _WARNED:
        _WARNED = True
        warnings.warn("complens: numba kernel failed (%s: %s); using the pure-Python "
                      "compressor loop for the rest of this process"
                      % (type(exc).__name__, str(exc).splitlines()[0] if str(exc) else ""),
                      RuntimeWarning, stacklevel=3)


# ---------------------------------------------------------------------------
# kernel (plain Python source, compiled lazily by _get_kernel)
# ---------------------------------------------------------------------------

def _interp_py(x, xs, ys, m):
    """np.interp(x, xs[:m], ys[:m], left=ys[0], right=ys[m-1])."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[m - 1]:
        return ys[m - 1]
    lo = 0
    hi = m - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    slope = (ys[lo + 1] - ys[lo]) / (xs[lo + 1] - xs[lo])
    return slope * (x - xs[lo]) + ys[lo]


def _lookup_db_py(ldb, lut, lut_lo, inv_step, lut_n):
    u = (ldb - lut_lo) * inv_step
    if u <= 0.0:
        return lut[0]
    if u >= lut_n - 1:
        return lut[lut_n - 1]
    k = int(u)
    fr = u - k
    return lut[k] * (1.0 - fr) + lut[k + 1] * fr


def _opto_step_py(y, tgt, w, ac, ar, tr0, dose_k, wref, has_ext, ta, lvl_k, hist_k,
                  hist_mid, creep, use_max, lin):
    """model.opto_step on row views; ``y`` is updated in place."""
    n = y.shape[0]
    if dose_k > 0.0:
        ar0 = -math.expm1(-1.0 / (tr0 * (1.0 + dose_k * y[n - 1] / wref)))
    else:
        ar0 = ar[0]
    total = 0.0
    if not has_ext:
        for i in range(n):
            t = w[i] * tgt
            yi = y[i]
            if t > yi:
                yi += (t - yi) * ac[i]
            else:
                if i == 0:
                    yi += (t - yi) * ar0
                else:
                    yi += (t - yi) * ar[i]
                if lin > 0.0 and i == n - 1:
                    yi = max(yi - lin, t)
            y[i] = yi
            if use_max:
                total = max(total, yi)
            else:
                total = total + yi
        return total
    if hist_k > 0.0:
        hf = 1.0 + hist_k * (y[n - 1] / wref)
    else:
        hf = 1.0
    for i in range(n):
        t = w[i] * tgt
        if i == n - 1 and creep > 0.0:
            t *= 1.0 + creep
        yi = y[i]
        if t > yi:
            if i == 0:
                f = hf
                if lvl_k > 0.0:
                    f *= 1.0 + lvl_k * (t - yi) / 10.0
                if f == 1.0:
                    a = ac[0]
                else:
                    a = -math.expm1(-f / ta)
            elif hist_mid and i < n - 1 and hf != 1.0:
                a = -math.expm1(math.log1p(-ac[i]) * hf)
            else:
                a = ac[i]
            yi += (t - yi) * a
        else:
            if i == 0:
                yi += (t - yi) * ar0
            else:
                yi += (t - yi) * ar[i]
            if lin > 0.0 and i == n - 1:
                yi = max(yi - lin, t)
        y[i] = yi
        if use_max:
            total = max(total, yi)
        else:
            total = total + yi
    return total


def _kernel_py(x, record_gr, ch, lut, lut_lo, inv_step, feedback, is_rms, mode, program,
               link, independent, an, gd, stage, input_gain, mix, auto_makeup, frac,
               auto_depth, auto_curve, hyst, sr, gd_a, pc, st, fcoef, z, nb, ow, oac, oar, oy,
               px, py, pm, otable, orange, hy_init, ge):
    n = x.shape[0]
    lut_n = lut.shape[0]
    out = np.empty((n, ch))
    if record_gr:
        gr_hist = np.empty((n, ch))
    else:
        gr_hist = np.empty((1, 1))
    one_minus_mix = 1.0 - mix
    dry = np.zeros(2)
    dd_ = np.zeros(2)       # detector output per channel
    tgt = np.zeros(2)
    lv = np.zeros(2)
    gc = np.zeros(2)

    for i in range(n):
        dry[0] = x[i, 0] * input_gain
        if ch > 1:
            dry[1] = x[i, 1] * input_gain
        else:
            dry[1] = dry[0]
        for c in range(ch):
            if feedback:
                s = st[c, S_FB]
            else:
                s = dry[c]
            for k in range(nb):
                b0 = fcoef[c, k, 0]
                b1 = fcoef[c, k, 1]
                b2 = fcoef[c, k, 2]
                a1 = fcoef[c, k, 3]
                a2 = fcoef[c, k, 4]
                yb = b0 * s + z[c, k, 0]
                z[c, k, 0] = b1 * s - a1 * yb + z[c, k, 1]
                z[c, k, 1] = b2 * s - a2 * yb
                s = yb
            v = abs(s)
            if is_rms:
                a = pc[c, P_RMSA]
                st[c, S_RMS] = a * st[c, S_RMS] + (1.0 - a) * s * s
                d = math.sqrt(max(st[c, S_RMS], 0.0))
            elif v >= st[c, S_DET]:
                st[c, S_DET] = v
                d = v
            else:
                pr = pc[c, P_PEAKR]
                st[c, S_DET] = pr * st[c, S_DET] + (1.0 - pr) * v
                d = st[c, S_DET]
            dd_[c] = d
        if ch == 1:
            dd_[1] = dd_[0]
        d0 = dd_[0]
        d1 = dd_[1]

        # level -> target GR
        if an:
            if independent:
                lv[0] = 20.0 * math.log10(d0) if d0 > 1e-9 else -180.0
                lv[1] = 20.0 * math.log10(d1) if d1 > 1e-9 else -180.0
            else:
                if link == 2:
                    level = d0 + d1
                elif link == 1:
                    level = math.sqrt(0.5 * (d0 * d0 + d1 * d1))
                else:
                    level = d0 if d0 >= d1 else d1
                lv[0] = 20.0 * math.log10(level) if level > 1e-9 else -180.0
                lv[1] = lv[0]
            if hyst > 0.0:
                if not hy_init:
                    st[0, S_HY] = lv[0]
                    st[1, S_HY] = lv[1]
                    hy_init = True
                else:
                    st[0, S_HY] = min(max(st[0, S_HY], lv[0] - pc[0, P_HH]), lv[0] + pc[0, P_HH])
                    st[1, S_HY] = min(max(st[1, S_HY], lv[1] - pc[1, P_HH]), lv[1] + pc[1, P_HH])
                lv[0] = st[0, S_HY]
                lv[1] = st[1, S_HY]
            tgt[0] = _lookup_db(lv[0] + pc[0, P_THR], lut, lut_lo, inv_step, lut_n)
            tgt[1] = _lookup_db(lv[1] + pc[1, P_THR], lut, lut_lo, inv_step, lut_n)
        elif hyst > 0.0:
            if independent:
                lv[0] = 20.0 * math.log10(d0) if d0 > 1e-9 else -180.0
                if ch > 1:
                    lv[1] = 20.0 * math.log10(d1) if d1 > 1e-9 else -180.0
                else:
                    lv[1] = lv[0]
            else:
                if link == 2:
                    level = (d0 + d1) if ch > 1 else d0
                elif link == 1:
                    level = math.sqrt(0.5 * (d0 * d0 + d1 * d1))
                else:
                    level = d0 if d0 >= d1 else d1
                lv[0] = 20.0 * math.log10(level) if level > 1e-9 else -180.0
                lv[1] = lv[0]
            hh = pc[0, P_HH]
            if not hy_init:
                st[0, S_HY] = lv[0]
                st[1, S_HY] = lv[1]
                hy_init = True
            else:
                st[0, S_HY] = min(max(st[0, S_HY], lv[0] - hh), lv[0] + hh)
                st[1, S_HY] = min(max(st[1, S_HY], lv[1] - hh), lv[1] + hh)
            tgt[0] = _lookup_db(st[0, S_HY], lut, lut_lo, inv_step, lut_n)
            if ch > 1:
                tgt[1] = _lookup_db(st[1, S_HY], lut, lut_lo, inv_step, lut_n)
            else:
                tgt[1] = tgt[0]
        elif independent:
            ld = 20.0 * math.log10(d0) if d0 > 1e-9 else -180.0
            tgt[0] = _lookup_db(ld, lut, lut_lo, inv_step, lut_n)
            if ch > 1:
                ld = 20.0 * math.log10(d1) if d1 > 1e-9 else -180.0
                tgt[1] = _lookup_db(ld, lut, lut_lo, inv_step, lut_n)
            else:
                tgt[1] = tgt[0]
        else:
            if link == 2:
                level = (d0 + d1) if ch > 1 else d0
            elif link == 1:
                level = math.sqrt(0.5 * (d0 * d0 + d1 * d1))
            else:
                level = d0 if d0 >= d1 else d1
            ld = 20.0 * math.log10(level) if level > 1e-9 else -180.0
            tgt[0] = _lookup_db(ld, lut, lut_lo, inv_step, lut_n)
            tgt[1] = tgt[0]

        # release ballistics
        for c in range(ch):
            tg = tgt[c]
            if mode == 3:
                st[c, S_GR] = _opto_step(
                    oy[c], tg, ow[c], oac[c], oar[c], pc[c, P_OTR0], pc[c, P_ODOSE],
                    pc[c, P_OWREF], pc[c, P_OEXT] > 0.5, pc[c, P_OTA], pc[c, P_OLVL],
                    pc[c, P_OHIST], pc[c, P_OMID] > 0.5, pc[c, P_OCREEP],
                    pc[c, P_OMAX] > 0.5, pc[c, P_OLIN])
            elif mode == 1:
                att = pc[c, P_ATT]
                if tg > st[c, S_GR]:
                    st[c, S_GF] = att * st[c, S_GF] + (1.0 - att) * tg
                    st[c, S_GS] = att * st[c, S_GS] + (1.0 - att) * tg
                    st[c, S_HOLD] = pc[c, P_HOLD]
                elif st[c, S_HOLD] > 0.0:
                    st[c, S_HOLD] -= 1.0
                else:
                    rf = pc[c, P_RFAST]
                    rs = pc[c, P_RSLOW]
                    st[c, S_GF] = rf * st[c, S_GF] + (1.0 - rf) * tg
                    st[c, S_GS] = rs * st[c, S_GS] + (1.0 - rs) * tg
                if st[c, S_GR] >= st[c, S_MEM]:
                    st[c, S_MEM] = st[c, S_GR]
                else:
                    rm = pc[c, P_RMEM]
                    st[c, S_MEM] = rm * st[c, S_MEM] + (1.0 - rm) * st[c, S_GR]
                mm = st[c, S_MEM] if st[c, S_MEM] < 24.0 else 24.0
                if mm < 0.0:
                    mm = 0.0
                w = auto_depth * ((mm / 12.0) ** auto_curve)
                if w > 1.0:
                    w = 1.0
                st[c, S_GR] = (1.0 - w) * st[c, S_GF] + w * st[c, S_GS]
            elif mode == 2:
                att = pc[c, P_ATT]
                if tg > st[c, S_GR]:
                    st[c, S_GF] = att * st[c, S_GF] + (1.0 - att) * (tg * frac)
                    st[c, S_GS] = att * st[c, S_GS] + (1.0 - att) * (tg * (1.0 - frac))
                    st[c, S_HOLD] = pc[c, P_HOLD]
                elif st[c, S_HOLD] > 0.0:
                    st[c, S_HOLD] -= 1.0
                else:
                    rf = pc[c, P_RFAST]
                    rs = pc[c, P_RSLOW]
                    st[c, S_GF] = rf * st[c, S_GF] + (1.0 - rf) * (tg * frac)
                    st[c, S_GS] = rs * st[c, S_GS] + (1.0 - rs) * (tg * (1.0 - frac))
                st[c, S_GR] = st[c, S_GF] + st[c, S_GS]
            else:
                att = pc[c, P_ATT]
                if tg > st[c, S_GR]:
                    st[c, S_GR] = att * st[c, S_GR] + (1.0 - att) * tg
                    st[c, S_HOLD] = pc[c, P_HOLD]
                elif st[c, S_HOLD] > 0.0:
                    st[c, S_HOLD] -= 1.0
                else:
                    rc = pc[c, P_REL]
                    if program:
                        tau = _interp(st[c, S_GR], px[c], py[c], pm)
                        rc = math.exp(-1.0 / max(tau * 0.001 * sr, 1.0))
                    st[c, S_GR] = rc * st[c, S_GR] + (1.0 - rc) * tg
                    rl = pc[c, P_RLIN]
                    if rl > 0.0:
                        st[c, S_GR] -= rl
                        if st[c, S_GR] < tg:
                            st[c, S_GR] = tg

        # gain cell and output
        for c in range(ch):
            ge[c] = st[c, S_GR] * pc[c, P_GRS]
            gc[c] = 10.0 ** (-ge[c] * 0.05)
            if gd:
                gg = ge[c] if ge[c] > 0.0 else 0.0
                v = dry[c] * gc[c]
                dd = ((pc[c, P_K2A] * gg + pc[c, P_K2B] * gg * gg) * v * v
                      + (pc[c, P_K3A] * gg + pc[c, P_K3B] * gg * gg) * v * v * v)
                st[c, S_LP] += gd_a * (dd - st[c, S_LP])
                y = (v + (dd - st[c, S_LP])) * 10.0 ** ((pc[c, P_MKUP] + auto_makeup * ge[c]) * 0.05)
            else:
                g = 10.0 ** ((-ge[c] + pc[c, P_MKUP] + auto_makeup * ge[c]) * 0.05)
                y = dry[c] * g
            if stage == 1:
                dsh = pc[c, P_SD]
                y = math.tanh(dsh * y) / pc[c, P_SDEN]
            elif stage == 2:
                cl = pc[c, P_SD]
                y = min(max(y, -cl), cl)
            elif stage == 3:
                r = orange
                u = min(max((y / r) * 0.5 + 0.5, 0.0), 1.0)
                nt = otable.shape[0]
                pos = u * (nt - 1)
                ii = int(pos)
                if ii >= nt - 1:
                    y = otable[nt - 1]
                else:
                    f = pos - ii
                    y = otable[ii] * (1.0 - f) + otable[ii + 1] * f
            out[i, c] = dry[c] * one_minus_mix + y * mix
        for c in range(ch):
            st[c, S_FB] = dry[c] * gc[c]
            if record_gr:
                gr_hist[i, c] = ge[c]
    return out, gr_hist, hy_init


# Helpers the kernel calls by these names; plain Python until _get_kernel() compiles them.
_interp = _interp_py
_lookup_db = _lookup_db_py
_opto_step = _opto_step_py
_KERNEL = None
_CACHED = True


def _compile(cache: bool):
    """Build the helpers and the kernel with or without the on-disk cache. The helpers are
    rebound before the kernel is created because numba freezes globals at compile time."""
    global _KERNEL, _CACHED, _interp, _lookup_db, _opto_step
    _KERNEL = None
    _interp = _njit(cache=cache)(_interp_py)
    _lookup_db = _njit(cache=cache)(_lookup_db_py)
    _opto_step = _njit(cache=cache)(_opto_step_py)
    _KERNEL = _njit(cache=cache)(_kernel_py)
    _CACHED = cache


def _get_kernel():
    """The kernel, compiled (or loaded from the cache) on first use. If the cache cannot be set
    up (no writable cache dir, frozen app: "no locator available") it compiles uncached."""
    if _KERNEL is None:
        try:
            _compile(True)
        except Exception:
            _compile(False)
    return _KERNEL


# ---------------------------------------------------------------------------
# dispatcher
# ---------------------------------------------------------------------------

def try_process(comp: Any, x: np.ndarray, record_gr: bool) -> Optional[tuple]:
    """Run ``comp._process_fast`` through the kernel. Returns (out, gr_hist) after writing the
    final state back into ``comp`` exactly like the Python loop, or None when the Python loop
    must run (numba off or unavailable, or a failure, which is logged once)."""
    if not enabled():
        return None
    try:
        args = _gather(comp, x, record_gr)
        kernel = _get_kernel()
        try:
            out, gr_hist, hy_init = kernel(*args["call"])
        except Exception:
            if not _CACHED:
                raise
            # compile or cache save failed: retry once without the cache
            _compile(False)
            out, gr_hist, hy_init = _get_kernel()(*args["call"])
    except _Unsupported:
        return None
    except Exception as exc:            # typing, compile, cache or run error: never fatal
        _fail(exc)
        return None
    _scatter(comp, args, hy_init)
    return out, (gr_hist if record_gr else None)


def _gather(comp: Any, x: np.ndarray, record_gr: bool) -> dict:
    p = comp.p
    n, ch = x.shape
    x = np.ascontiguousarray(x, dtype=np.float64)
    lut, lut_lo, lut_step, _lut_n = comp._target_lut()
    lut = np.asarray(lut, dtype=np.float64)
    inv_step = 1.0 / lut_step

    co = comp._coefs_for(ch)
    co0 = co[0]
    co1 = co[1] if ch > 1 else co0
    cos = (co0, co1)

    opto = comp.opto
    program = p.release_mode == "program" and bool(p.release_taus_ms)
    dual = p.release_mode == "dual" and p.release_fast_ms > 0.0 and p.release_slow_ms > 0.0
    auto = p.release_mode == "auto" and p.release_fast_ms > 0.0 and p.release_slow_ms > 0.0
    if opto:
        mode = MODE_OPTO
    elif auto:
        mode = MODE_AUTO
    elif dual:
        mode = MODE_DUAL
    else:
        mode = MODE_SINGLE

    hyst = comp.hyst_db
    makeup_db = p.makeup_db + p.output_gain_db
    an_cfg = comp._an_cfg
    an = an_cfg is not None
    from .model import ANALOG_NEUTRAL      # local import: model imports this module lazily
    t0 = an_cfg[0] if an else ANALOG_NEUTRAL
    t1 = an_cfg[1] if an else ANALOG_NEUTRAL
    ts = (t0, t1)
    gd = comp._gd_enabled()
    if gd:
        k2a, k2b, k3a, k3b = comp.gd_coeffs

    stage_name = p.output_stage
    stage = 0
    otable = np.zeros(2, dtype=np.float64)
    orange = 1.0
    if stage_name == "tanh":
        stage = 1
    elif stage_name == "clip":
        stage = 2
    elif stage_name == "table" and len(p.output_table) >= 2:
        stage = 3
        otable = np.asarray(p.output_table, dtype=np.float64)
        orange = max(p.output_table_range, EPS)

    pc = np.zeros((2, NPC), dtype=np.float64)
    program_tabs = []
    for c in range(2):
        cc = cos[c]
        tc = ts[c]
        pc[c, P_ATT] = cc.attack_coeff
        pc[c, P_REL] = cc.release_coeff
        pc[c, P_RLIN] = cc.release_lin_step
        pc[c, P_RFAST] = cc.release_fast_coeff
        pc[c, P_RSLOW] = cc.release_slow_coeff
        pc[c, P_RMEM] = cc.release_memory_coeff
        pc[c, P_HOLD] = cc.hold_samples
        pc[c, P_RMSA] = cc.rms_alpha
        pc[c, P_PEAKR] = cc.peak_release
        pc[c, P_THR] = tc["threshold_db"]
        pc[c, P_GRS] = tc["gr_scale"]
        pc[c, P_MKUP] = makeup_db + tc["gain_db"]
        pc[c, P_HH] = 0.5 * (hyst * tc["hyst_scale"]) if an else 0.5 * hyst
        if gd:
            gds = tc["gr_dist_scale"]
            pc[c, P_K2A] = k2a * gds
            pc[c, P_K2B] = k2b * gds
            pc[c, P_K3A] = k3a * gds
            pc[c, P_K3B] = k3b * gds
        if stage == 1:
            dsh = max(p.output_drive * tc["drive_scale"], 1e-3)
            pc[c, P_SD] = dsh
            pc[c, P_SDEN] = max(math.tanh(dsh), EPS)
        elif stage == 2:
            pc[c, P_SD] = max(p.clip_level, EPS)
        if program:
            cp = cc.p
            if not (cp.release_mode == "program" and cp.release_taus_ms):
                raise _Unsupported("program release tables differ between channels")
            program_tabs.append((np.asarray([v[0] for v in cp.release_taus_ms], dtype=np.float64),
                                 np.asarray([v[1] for v in cp.release_taus_ms], dtype=np.float64)))

    if program:
        pm = max(len(program_tabs[0][0]), len(program_tabs[1][0]))
        px = np.zeros((2, pm), dtype=np.float64)
        py = np.zeros((2, pm), dtype=np.float64)
        for c in range(2):
            m = len(program_tabs[c][0])
            if m != pm:
                raise _Unsupported("program release tables differ in length between channels")
            px[c] = program_tabs[c][0]
            py[c] = program_tabs[c][1]
    else:
        pm = 1
        px = np.zeros((2, 1), dtype=np.float64)
        py = np.zeros((2, 1), dtype=np.float64)

    if opto:
        kb = len(co0.opto_args[0])
        ow = np.zeros((2, kb), dtype=np.float64)
        oac = np.zeros((2, kb), dtype=np.float64)
        oar = np.zeros((2, kb), dtype=np.float64)
        oy = np.zeros((2, kb), dtype=np.float64)
        for c in range(2):
            w, ac, ar, tr0, dose, wref, ext, use_max, lin = cos[c].opto_args
            if len(w) != kb:
                raise _Unsupported("opto branch count differs between channels")
            ow[c] = w
            oac[c] = ac
            oar[c] = ar
            pc[c, P_OTR0] = tr0
            pc[c, P_ODOSE] = dose
            pc[c, P_OWREF] = wref
            pc[c, P_OMAX] = 1.0 if use_max else 0.0
            pc[c, P_OLIN] = lin
            if ext is not None:
                ta, lvl_k, hist_k, hist_mid, creep = ext
                pc[c, P_OEXT] = 1.0
                pc[c, P_OTA] = ta
                pc[c, P_OLVL] = lvl_k
                pc[c, P_OHIST] = hist_k
                pc[c, P_OMID] = 1.0 if hist_mid else 0.0
                pc[c, P_OCREEP] = creep
        for c in range(ch):
            oy[c] = comp.opto_y[c]
        if ch == 1:
            oy[1] = oy[0]
    else:
        ow = np.zeros((2, 1), dtype=np.float64)
        oac = np.zeros((2, 1), dtype=np.float64)
        oar = np.zeros((2, 1), dtype=np.float64)
        oy = np.zeros((2, 1), dtype=np.float64)

    # state; for one channel the second row mirrors the first, as the Python loop does
    st = np.zeros((2, NST), dtype=np.float64)
    src = ((S_RMS, comp.rms_state), (S_DET, comp.det_state), (S_GR, comp.gr),
           (S_GF, comp.gr_fast), (S_GS, comp.gr_slow), (S_MEM, comp.release_memory),
           (S_HOLD, comp.hold), (S_FB, comp.fb_state), (S_HY, comp.hyst_level),
           (S_LP, comp.gd_lp))
    for col, arr in src:
        st[0, col] = float(arr[0])
        st[1, col] = float(arr[1]) if ch > 1 else st[0, col]

    nb = len(comp.filters[0])
    fcoef = np.zeros((2, max(nb, 1), 5), dtype=np.float64)
    z = np.zeros((2, max(nb, 1), 2), dtype=np.float64)
    for c in range(ch):
        fl = comp.filters[c]
        if len(fl) != nb:
            raise _Unsupported("sidechain filter count differs between channels")
        for k, bq in enumerate(fl):
            fcoef[c, k, 0] = bq.b0
            fcoef[c, k, 1] = bq.b1
            fcoef[c, k, 2] = bq.b2
            fcoef[c, k, 3] = bq.a1
            fcoef[c, k, 4] = bq.a2
            z[c, k, 0] = bq.z1
            z[c, k, 1] = bq.z2

    link_name = p.stereo_link
    link = 2 if link_name == "sum" else (1 if link_name == "mean" else 0)
    feedback = p.topology == "feedback" or p.sidechain_source == "output"

    ge = np.zeros(2, dtype=np.float64)
    ge[0] = st[0, S_GR] * pc[0, P_GRS]
    ge[1] = st[1, S_GR] * pc[1, P_GRS]

    call = (x, bool(record_gr), int(ch), lut, float(lut_lo), float(inv_step), bool(feedback),
            p.detector == "rms", int(mode), bool(program), int(link),
            link_name == "independent", bool(an), bool(gd), int(stage), float(comp.input_gain),
            float(p.mix), float(comp.auto_makeup), float(comp.release_fast_fraction),
            float(comp.release_auto_depth), float(comp.release_auto_curve), float(hyst),
            float(comp.sr), float(comp.gd_alpha) if gd else 0.0, pc, st, fcoef, z, int(nb), ow,
            oac, oar, oy, px, py, int(pm), otable, float(orange), bool(comp.hyst_init), ge)
    return {"call": call, "st": st, "z": z, "oy": oy, "ge": ge, "ch": ch, "nb": nb,
            "opto": opto, "gd": gd}


def _scatter(comp: Any, a: dict, hy_init: bool) -> None:
    """Write the final state back into ``comp`` the way the Python loop does."""
    st, z, oy, ge, ch = a["st"], a["z"], a["oy"], a["ge"], a["ch"]
    comp.rms_state[0] = st[0, S_RMS]
    comp.det_state[0] = st[0, S_DET]
    comp.gr[0] = st[0, S_GR]
    comp.gr_fast[0] = st[0, S_GF]
    comp.gr_slow[0] = st[0, S_GS]
    comp.release_memory[0] = st[0, S_MEM]
    comp.hold[0] = st[0, S_HOLD]
    comp.fb_state[0] = st[0, S_FB]
    if a["opto"]:
        comp.opto_y[0] = [float(v) for v in oy[0]]
        if ch > 1:
            comp.opto_y[1] = [float(v) for v in oy[1]]
    if ch > 1:
        comp.rms_state[1] = st[1, S_RMS]
        comp.det_state[1] = st[1, S_DET]
        comp.gr[1] = st[1, S_GR]
        comp.gr_fast[1] = st[1, S_GF]
        comp.gr_slow[1] = st[1, S_GS]
        comp.release_memory[1] = st[1, S_MEM]
        comp.hold[1] = st[1, S_HOLD]
        comp.fb_state[1] = st[1, S_FB]
    comp.hyst_level[0] = st[0, S_HY]
    if ch > 1:
        comp.hyst_level[1] = st[1, S_HY]
    comp.hyst_init = bool(hy_init)
    if a["gd"]:
        comp.gd_lp[0] = st[0, S_LP]
        if ch > 1:
            comp.gd_lp[1] = st[1, S_LP]
    for c in range(ch):
        for k, bq in enumerate(comp.filters[c]):
            bq.z1 = float(z[c, k, 0])
            bq.z2 = float(z[c, k, 1])
    comp.last_gr_db = np.array([ge[0], ge[1]])[:ch]
