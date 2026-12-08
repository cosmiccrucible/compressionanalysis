"""Dynamics-probe analysis: GR envelopes and descriptive release measurements.

Input: the dynamics probe (probe.wav + dynamics.json) and the same file after
the compressor. Output: per-cell gain-reduction envelopes, recovery times,
residuals and descriptive fingerprints. No release model is fitted here.

Gain extraction (lock-in)
-------------------------
Input and output are demodulated at the known carrier (complex multiply with
exp(-j 2 pi f t)) and low-passed with a moving average over an integer number
of carrier periods (W samples, rectangular). gain = |out| / |in| (amplitudes
of the demodulated carrier). GR_dB(t) = -(20 log10 gain(t) - g0_dB) where g0
is the rested pilot gain at that carrier: the median of the initial 10 s rest
for 1 kHz, of the cell's own rest segment for the 100 Hz / 5 kHz cells. g0_mode
"after2s" uses everything after the first 2 s of the rest; the default "tail"
uses the last 3 s of it (less biased when the level reference leaves slow GR). GR is therefore the net gain change, including any makeup that
tracks GR.

Time resolution: the window is the larger of 2 periods and ~2 ms, adjusted to
an integer number of periods: 96 samples = 2.0 ms at 1 kHz and 5 kHz (48 kHz),
960 samples = 20 ms at 100 Hz. The rectangular window gives a step-response
rise of about W seconds and a -3 dB bandwidth of about 0.44 / W (220 Hz for
2 ms); features faster than about 2 ms (20 ms at 100 Hz) are not resolved.
The window is centred to within half a sample.

The window must hold an integer number of carrier periods, so it is rounded up to
the next such length. Window sizes by sample rate (samples / ms):

    carrier   44.1 kHz      48 kHz       96 kHz
    100 Hz    882 / 20 ms   960 / 20 ms  1920 / 20 ms
    1 kHz     441 / 10 ms   96 / 2 ms    192 / 2 ms
    5 kHz     441 / 10 ms   96 / 2 ms    192 / 2 ms

At 44.1 kHz 2 ms is not an integer number of samples for 1 kHz or 5 kHz periods
(44.1 samples per ms), so the first integer-period window is 10 ms (441 samples):
time resolution there is five times coarser.

Channels: only one channel (default 0, the first) is analysed. analyze_dynamics
warns when channel 1 exists and its GR over the matrix cells differs from channel
0 by more than 0.5 dB RMS; use channel=1 (CLI --channel 1) to analyse it. Latency is removed with the
sync-segment cross-correlation (integer-sample; the sub-sample part is
irrelevant at this time resolution).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .audio import estimate_delay, read_wav
from .markers import find_markers
from .dynamics_probe import PILOT_KINDS

KIND = "complens_dynamics_analysis"
VERSION = 1

REF_KINDS = {"ref_burst"}
BURST_KINDS = {"burst", "ref_burst", "hard_burst", "probe_burst", "train_burst",
               "step_a", "step_b", "ladder_a", "ladder_b", "transient_bed", "random_seq"}
INCOMPLETE_DB = 0.2
MIN_RESOLVABLE_DB = 0.02
OVERSHOOT_DB = 0.2           # post-burst GR peak above the GR at burst end that is flagged
OVERSHOOT_WINDOW_S = 0.05
CHANNEL_WARN_DB = 0.5
MAX_ENV_POINTS = 2000


# ---------------------------------------------------------------------------
# lock-in
# ---------------------------------------------------------------------------

def lockin_window(carrier_hz: float, sample_rate: int, target_ms: float = 2.0) -> int:
    """Moving-average length: integer number of carrier periods, >= ~target_ms."""
    base = max(2, int(math.ceil(target_ms * 0.001 * carrier_hz - 1e-9)))
    for periods in range(base, base + 400):
        w = periods * sample_rate / carrier_hz
        if abs(w - round(w)) < 1e-6:
            return int(round(w))
    return int(round(base * sample_rate / carrier_hz))


def lockin_amp(x: np.ndarray, n0: int, carrier_hz: float, sample_rate: int,
               window: int) -> np.ndarray:
    """Carrier amplitude vs time (same length as x). n0 is x[0]'s absolute index."""
    n = np.arange(x.size, dtype=np.float64) + float(n0)
    frac = np.mod(n * carrier_hz, float(sample_rate)) / sample_rate
    z = x * np.exp(-2j * np.pi * frac)
    c = np.concatenate(([0j], np.cumsum(z)))
    i = np.arange(x.size)
    lo = np.clip(i - window // 2, 0, x.size)
    hi = np.clip(i - window // 2 + window, 0, x.size)
    m = (c[hi] - c[lo]) / np.maximum(hi - lo, 1)
    return 2.0 * np.abs(m)


def gain_db_curve(inp: np.ndarray, out: np.ndarray, n0: int, carrier_hz: float,
                  sample_rate: int, window: int) -> np.ndarray:
    ai = lockin_amp(inp, n0, carrier_hz, sample_rate, window)
    ao = lockin_amp(out, n0, carrier_hz, sample_rate, window)
    g = 20.0 * np.log10(np.maximum(ao, 1e-12) / np.maximum(ai, 1e-12))
    g[ai < 1e-7] = np.nan
    return g


# ---------------------------------------------------------------------------
# NNLS (Lawson-Hanson), numpy only
# ---------------------------------------------------------------------------

def nnls(A: np.ndarray, b: np.ndarray, max_iter: int = 0) -> np.ndarray:
    m, n = A.shape
    max_iter = max_iter or 6 * n
    P = np.zeros(n, dtype=bool)
    x = np.zeros(n)
    w = A.T @ (b - A @ x)
    tol = 1e-12 * max(1.0, float(np.max(np.abs(w))) if w.size else 1.0)
    it = 0
    while (~P).any() and it < max_iter:
        wn = np.where(P, -np.inf, w)
        j = int(np.argmax(wn))
        if wn[j] <= tol:
            break
        P[j] = True
        inner = 0
        while inner < max_iter:
            inner += 1
            s = np.zeros(n)
            s[P] = np.linalg.lstsq(A[:, P], b, rcond=None)[0]
            if s[P].min() > 0.0:
                x = s
                break
            mask = P & (s <= 0.0)
            denom = x[mask] - s[mask]
            alpha = float(np.min(x[mask] / np.maximum(denom, 1e-30)))
            x = x + alpha * (s - x)
            P = P & (x > 1e-12)
            x[~P] = 0.0
        w = A.T @ (b - A @ x)
        it += 1
    return x


def release_spectrum(gr_after: np.ndarray, sample_rate: int, tau_lo_s: float = 0.005,
                     tau_hi_s: float = 30.0, n_tau: int = 24, n_pts: int = 160
                     ) -> Optional[dict[str, Any]]:
    """NNLS fit GR(t) = sum a_i exp(-t/tau_i) + a_inf; t from 5 ms after burst end."""
    n = gr_after.size
    t_lo = 0.005
    if n < int(0.05 * sample_rate) or not np.isfinite(gr_after).any():
        return None
    idx = np.unique(np.round(np.geomspace(t_lo * sample_rate, n - 1, n_pts)).astype(int))
    y = gr_after[idx]
    ok = np.isfinite(y)
    idx, y = idx[ok], y[ok]
    if y.size < 8 or float(np.max(y)) < 0.05:
        return None
    t = idx / sample_rate
    taus = np.geomspace(tau_lo_s, tau_hi_s, n_tau)
    A = np.exp(-t[:, None] / taus[None, :])
    A = np.concatenate([A, np.ones((t.size, 1))], axis=1)
    a = nnls(A, y)
    fit = A @ a
    rmse = float(np.sqrt(np.mean((fit - y) ** 2)))
    w = a[:-1]
    clusters = []
    i = 0
    while i < w.size:
        if w[i] > 1e-4:
            j = i
            while j + 1 < w.size and w[j + 1] > 1e-4:
                j += 1
            ww = w[i:j + 1]
            tau = float(np.exp(np.sum(ww * np.log(taus[i:j + 1])) / np.sum(ww)))
            clusters.append({"tau_s": round(tau, 4), "weight_db": round(float(np.sum(ww)), 4)})
            i = j + 1
        else:
            i += 1
    total = sum(c["weight_db"] for c in clusters) + float(a[-1])
    clusters.sort(key=lambda c: -c["weight_db"])
    dominant = [c for c in clusters if c["weight_db"] >= 0.05 * max(total, 1e-9)][:4]
    dominant.sort(key=lambda c: c["tau_s"])
    return {
        "dominant": dominant,
        "constant_db": round(float(a[-1]), 4),
        "total_db": round(total, 4),
        "fit_rmse_db": round(rmse, 4),
        "tau_grid_s": [round(float(v), 5) for v in taus],
        "weights_db": [round(float(v), 5) for v in w],
    }


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _r(v: Optional[float], nd: int = 4) -> Optional[float]:
    if v is None:
        return None
    v = float(v)
    return round(v, nd) if math.isfinite(v) else None


def _nanmean(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if a.size else float("nan")


def _nanmedian(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else float("nan")


def recovery_times(gr_after: np.ndarray, sample_rate: int, g_end: float
                   ) -> dict[str, Optional[float]]:
    """First-crossing times (ms) at which GR falls to (1-p)*g_end, p=0.5/0.9/0.99.

    gr_after[0] is the first sample after the burst end. None when the level is
    never reached inside the window or the target is below the resolvable GR.
    """
    out: dict[str, Optional[float]] = {"t50_ms": None, "t90_ms": None, "t99_ms": None}
    if not math.isfinite(g_end) or g_end < 0.1:
        return out
    for key, p in (("t50_ms", 0.5), ("t90_ms", 0.9), ("t99_ms", 0.99)):
        thr = g_end * (1.0 - p)
        if thr < MIN_RESOLVABLE_DB:
            continue
        hit = np.flatnonzero(gr_after <= thr)
        if hit.size:
            out[key] = float(hit[0]) / sample_rate * 1000.0
    return out


def _slice_aligned(rec: np.ndarray, s0: int, s1: int, delay: int) -> np.ndarray:
    a, b = s0 + delay, s1 + delay
    out = np.zeros(s1 - s0, dtype=np.float64)
    lo, hi = max(a, 0), min(b, rec.size)
    if hi > lo:
        out[lo - a:hi - a] = rec[lo:hi]
    return out


class _Ctx:
    def __init__(self, probe: np.ndarray, proc: np.ndarray, sr: int, delay: int):
        self.probe, self.proc, self.sr, self.delay = probe, proc, sr, delay

    def gain_db(self, s0: int, s1: int, carrier: float) -> np.ndarray:
        s0 = max(0, s0)
        s1 = min(self.probe.size, s1)
        w = lockin_window(carrier, self.sr)
        return gain_db_curve(self.probe[s0:s1], _slice_aligned(self.proc, s0, s1, self.delay),
                             s0, carrier, self.sr, w)


def _decimate(gr: np.ndarray, s0: int, sr: int, first_n: int, last_end_n: int,
              bursts: list[tuple[int, int, int, bool]], cell_end_n: int, origin_n: int,
              n_lin: int) -> dict[str, Any]:
    """Pick <= MAX_ENV_POINTS samples: linear over the active span, log after bursts.

    bursts: (start_n, end_n, window_end_n, is_last) for burst-like segments followed by
    pilot. Log-spaced points (0.5 ms upwards) follow each burst start (to the burst end,
    so long bursts keep their attack) and each burst end (to the end of the window).
    """
    idx = [np.linspace(first_n - int(0.1 * sr), last_end_n, n_lin)]
    inter = [b for b in bursts if not b[3]]
    n_inter = min(60, 600 // max(1, len(inter))) if inter else 0
    for start_n, end_n, wend_n, is_last in bursts:
        span = (wend_n - end_n) / sr
        if span > 0.002:
            cnt = 700 if is_last else n_inter
            if cnt >= 4:
                idx.append(end_n + np.geomspace(0.0005, span, cnt) * sr)
        dur = (end_n - start_n) / sr
        if dur > 0.002:
            cnt = 300 if is_last else max(0, n_inter // 3)
            if cnt >= 4:
                idx.append(start_n + np.geomspace(0.0005, dur, cnt) * sr)
    sel = np.unique(np.round(np.concatenate(idx)).astype(np.int64))
    sel = sel[(sel >= s0) & (sel < s0 + gr.size) & (sel < cell_end_n)]
    if sel.size > MAX_ENV_POINTS:
        keep = np.round(np.linspace(0, sel.size - 1, MAX_ENV_POINTS)).astype(int)
        sel = sel[keep]
    vals = gr[sel - s0]
    return {
        "t0_abs_s": round(origin_n / sr, 6),
        "t_s": [round(float(v), 6) for v in (sel - origin_n) / sr],
        "gr_db": [None if not math.isfinite(v) else round(float(v), 4) for v in vals],
        "n_points": int(sel.size),
    }


def attack_times(body: np.ndarray, sample_rate: int,
                 pre_gr_db: float = 0.0) -> dict[str, Optional[float]]:
    """Time (ms from burst start) to first cover 50 % and 90 % of the rise in GR.

    body is the full-rate GR over the burst; the rise is measured from the GR
    before the burst (pre_gr_db, 0 for a rested start; residual GR in gap and
    train bursts) to the burst's maximum. None when the rise is below 0.1 dB.
    """
    out: dict[str, Optional[float]] = {"attack_t50_ms": None, "attack_t90_ms": None}
    if not np.isfinite(body).any():
        return out
    base = float(pre_gr_db) if np.isfinite(pre_gr_db) else 0.0
    base = max(base, 0.0)
    peak = float(np.nanmax(body))
    rise = peak - base
    if rise < 0.1:
        return out
    for key, p in (("attack_t50_ms", 0.5), ("attack_t90_ms", 0.9)):
        hit = np.flatnonzero(body >= base + p * rise)
        if hit.size:
            out[key] = float(hit[0]) / sample_rate * 1000.0
    return out


def _burst_stats(gr: np.ndarray, s0: int, sr: int, seg: dict[str, Any],
                 next_pilot: Optional[dict[str, Any]], half_window: int = 0) -> dict[str, Any]:
    a = int(round(seg["start"] * sr)) - s0
    n = int(round(seg["duration"] * sr))
    b = a + n
    ms = lambda v: int(round(v * 0.001 * sr))
    # Edge windows stay clear of the centred lock-in smear (half_window samples).
    edge = max(ms(1.5), half_window + ms(0.5))
    pre = (_nanmean(gr[max(0, a - edge - ms(3.5)):max(0, a - edge)])
           if a > edge + ms(3.5) else float("nan"))
    body = gr[a:b]
    row: dict[str, Any] = {
        "id": seg["id"], "kind": seg["kind"], "start_s": _r(seg["start"], 6),
        "duration_s": _r(seg["duration"], 6), "level_db": seg.get("level_db"),
        "pre_gr_db": _r(pre),
        "peak_gr_db": _r(np.nanmax(body)) if np.isfinite(body).any() else None,
        "min_gr_db": _r(np.nanmin(body)) if np.isfinite(body).any() else None,
    }
    end = (_nanmean(gr[max(a, b - edge - ms(3.5)):max(a, b - edge)])
           if n > edge + ms(4.5) else float("nan"))
    row["end_gr_db"] = _r(end)
    row.update({k: _r(v, 3) for k, v in attack_times(body, sr, pre).items()})
    row["post_overshoot_db"] = None
    row["post_overshoot_flag"] = False
    row["recovery_window_s"] = None
    row["residual_db"] = None
    row["gr_1s_after_db"] = None
    row.update({"t50_ms": None, "t90_ms": None, "t99_ms": None})
    if next_pilot is not None:
        wend = b + int(round(next_pilot["duration"] * sr))
        after = gr[b:wend]
        row["recovery_window_s"] = _r(after.size / sr, 4)
        row.update({k: _r(v, 3) for k, v in recovery_times(after, sr, end).items()})
        first = after[:max(1, int(OVERSHOOT_WINDOW_S * sr))]
        if math.isfinite(end) and np.isfinite(first).any():
            over = float(np.nanmax(first)) - end
            row["post_overshoot_db"] = _r(over)
            row["post_overshoot_flag"] = bool(over > OVERSHOOT_DB)
        tailn = max(1, min(int(sr), int(0.25 * after.size)))
        row["residual_db"] = _r(_nanmedian(after[-tailn:]))
        if after.size > int(1.02 * sr):
            row["gr_1s_after_db"] = _r(_nanmean(after[sr - ms(10):sr + ms(10)]))
    return row


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------

def _cells(manifest: dict[str, Any]) -> list[tuple[str, list[dict[str, Any]]]]:
    order: list[str] = []
    by: dict[str, list[dict[str, Any]]] = {}
    for seg in manifest["segments"]:
        cid = seg.get("cell")
        if cid is None or cid == "initial":
            continue
        if cid not in by:
            by[cid] = []
            order.append(cid)
        by[cid].append(seg)
    return [(c, by[c]) for c in order]


def _analyze_cell(ctx: _Ctx, cid: str, segs: list[dict[str, Any]], g0: float
                  ) -> dict[str, Any]:
    sr = ctx.sr
    carrier = float(segs[0].get("carrier_hz") or 1000.0)
    a_n = int(round(segs[0]["start"] * sr))
    last = segs[-1]
    b_n = int(round(last["start"] * sr)) + int(round(last["duration"] * sr))
    s0 = max(0, a_n - 2 * sr)
    gain = ctx.gain_db(s0, b_n + int(0.01 * sr), carrier)
    gr = -(gain - g0)

    cell: dict[str, Any] = {
        "cell": cid, "group": segs[0]["group"], "carrier_hz": carrier,
        "nominal_depth_db": segs[0].get("nominal_depth_db"),
        "depth_db": segs[0].get("depth_db"),
        "depth_achieved_db": segs[0].get("depth_achieved_db"),
        "level_db": None, "start_s": _r(segs[0]["start"], 6),
        "duration_s": _r(b_n / sr - segs[0]["start"], 6),
    }
    rows = []
    ref_row = None
    main_bursts = []
    for i, seg in enumerate(segs):
        if seg["kind"] not in BURST_KINDS:
            continue
        nxt = segs[i + 1] if i + 1 < len(segs) and segs[i + 1]["kind"] in PILOT_KINDS else None
        row = _burst_stats(gr, s0, sr, seg, nxt, lockin_window(carrier, sr) // 2)
        if seg["kind"] in REF_KINDS:
            ref_row = row
            # State of the unit just before the reference burst (memory check).
            a = int(round(seg["start"] * sr)) - s0
            row["start_gr_db"] = _r(_nanmedian(gr[max(0, a - sr):max(0, a - int(0.01 * sr))]))
            continue
        main_bursts.append((seg, row))
        rows.append(row)
    if not main_bursts:
        cell.update({"bursts": [], "warning": "no burst segments"})
        return cell

    pseg, prow = main_bursts[-1]
    cell["level_db"] = pseg.get("level_db")
    cell["principal"] = prow["id"]
    cell["burst_duration_s"] = prow["duration_s"]
    cell["bursts"] = rows
    for k in ("pre_gr_db", "peak_gr_db", "end_gr_db", "min_gr_db", "t50_ms", "t90_ms", "t99_ms",
              "attack_t50_ms", "attack_t90_ms", "post_overshoot_db", "post_overshoot_flag",
              "gr_1s_after_db", "residual_db", "recovery_window_s"):
        cell[k] = prow[k]
    # The unit should be back at rest when the main burst starts (after the reference
    # burst and its tail, T by default); the matrix/carrier cells compare pre_gr_db with 0.
    cell["pre_burst_flag"] = bool(cell["group"] in ("matrix", "carrier")
                                  and prow["pre_gr_db"] is not None
                                  and abs(prow["pre_gr_db"]) > INCOMPLETE_DB)
    resid = prow["residual_db"]
    cell["incomplete_recovery"] = bool(resid is not None and resid > INCOMPLETE_DB)
    if prow["end_gr_db"] and prow["gr_1s_after_db"] is not None and prow["end_gr_db"] > 0.1:
        cell["gr_1s_after_frac"] = _r(prow["gr_1s_after_db"] / prow["end_gr_db"])
    if ref_row is not None:
        cell["ref"] = {k: ref_row[k] for k in ("start_gr_db", "peak_gr_db", "end_gr_db", "t50_ms",
                                               "t90_ms", "residual_db")}
        cell["memory_flag"] = bool(ref_row["start_gr_db"] is None
                                   or abs(ref_row["start_gr_db"]) > INCOMPLETE_DB)
        cell["ref"]["ok"] = not cell["memory_flag"]
        cell["ref"]["incomplete_recovery"] = bool(
            ref_row["residual_db"] is not None and ref_row["residual_db"] > INCOMPLETE_DB)
    else:
        cell["ref"] = None

    # Group specific descriptors.
    group = cell["group"]
    if group == "gap":
        hard = next((r for s, r in main_bursts if s["kind"] == "hard_burst"), None)
        cell["gap_s"] = next((s.get("gap_s") for s in segs if s["kind"] == "pilot_gap"), None)
        cell["hard_end_gr_db"] = hard["end_gr_db"] if hard else None
        cell["gap_residual_db"] = prow["pre_gr_db"]
    if group == "train":
        cell["train"] = {
            "peak_gr_db": [r["peak_gr_db"] for r in rows],
            "end_gr_db": [r["end_gr_db"] for r in rows],
            "pre_gr_db": [r["pre_gr_db"] for r in rows],
        }
    if group == "step":
        cell["step"] = {"a_end_gr_db": rows[0]["end_gr_db"], "b_end_gr_db": rows[-1]["end_gr_db"],
                        "b_min_gr_db": rows[-1]["min_gr_db"], "b_peak_gr_db": rows[-1]["peak_gr_db"]}
    if group == "ladder":
        cell["ladder"] = {"a_end_gr_db": rows[0]["end_gr_db"], "b_end_gr_db": rows[-1]["end_gr_db"],
                          "b_min_gr_db": rows[-1]["min_gr_db"], "b_peak_gr_db": rows[-1]["peak_gr_db"]}
    if group == "transient":
        pk = []
        for p in pseg.get("peaks", []):
            pa = int(round((pseg["start"] + p["offset_s"]) * sr)) - s0
            pn = int(round(p["duration_s"] * sr))
            pk.append({
                "offset_s": p["offset_s"],
                "gr_before_db": _r(_nanmean(gr[pa - int(0.006 * sr):pa - int(0.0015 * sr)])),
                "gr_max_30ms_db": _r(np.nanmax(gr[pa:pa + pn + int(0.03 * sr)])),
                "gr_100ms_after_db": _r(_nanmean(gr[pa + pn + int(0.09 * sr):pa + pn + int(0.11 * sr)])),
            })
        cell["transients"] = pk
    if group == "random":
        body = gr[int(round(pseg["start"] * sr)) - s0:int(round((pseg["start"] + pseg["duration"]) * sr)) - s0]
        cell["random"] = {"gr_mean_db": _r(_nanmean(body)),
                          "gr_max_db": _r(np.nanmax(body)),
                          "gr_rms_db": _r(math.sqrt(_nanmean(body ** 2)))}

    # NNLS release spectrum of the tail after the principal burst.
    if group in ("matrix", "carrier") and prow["recovery_window_s"]:
        b = int(round((pseg["start"] + pseg["duration"]) * sr)) - s0
        wend = b + int(round(prow["recovery_window_s"] * sr))
        spec = release_spectrum(gr[b:wend], sr)
        cell["release_spectrum"] = spec

    # Decimated envelope (burst portion linear, tails log-spaced).
    first_n = int(round(main_bursts[0][0]["start"] * sr))
    last_end = int(round((pseg["start"] + pseg["duration"]) * sr))
    bl = []
    for i, seg in enumerate(segs):
        if seg["kind"] in BURST_KINDS and seg["kind"] not in REF_KINDS:
            end_n = int(round((seg["start"] + seg["duration"]) * sr))
            if i + 1 < len(segs) and segs[i + 1]["kind"] in PILOT_KINDS:
                wend = end_n + int(round(segs[i + 1]["duration"] * sr))
                bl.append((int(round(seg["start"] * sr)), end_n, wend, seg is pseg))
    cell["envelope"] = _decimate(gr, s0, sr, first_n, last_end, bl, b_n,
                                 int(round(pseg["start"] * sr)),
                                 900 if group == "random" else 600)
    if ref_row is not None:
        rs = next(s for s in segs if s["kind"] in REF_KINDS)
        rn = int(round(rs["start"] * sr))
        rend = rn + int(round(rs["duration"] * sr))
        nxt = segs[segs.index(rs) + 1]
        wend = rend + int(round(nxt["duration"] * sr)) if nxt["kind"] in PILOT_KINDS else rend
        cell["ref_envelope"] = _decimate(gr, s0, sr, rn, rend, [(rn, rend, wend, True)], b_n, rn, 120)
    return cell


G0_TAIL_S = 3.0


def _g0(ctx: _Ctx, seg: dict[str, Any], carrier: float, mode: str = "tail",
        skip_s: float = 2.0) -> tuple[float, dict[str, float]]:
    """Rested pilot gain: median of the rest after its first skip_s seconds.

    mode "after2s": the whole remainder (literal brief). mode "tail": only the last
    G0_TAIL_S seconds of that remainder. The level-reference tone before the initial
    rest leaves slow-release GR that decays through the rest; the tail window is less
    biased by it (see docs/DYNAMICS_PROBE.md).
    """
    sr = ctx.sr
    a = int(round(seg["start"] * sr))
    n = int(round(seg["duration"] * sr))
    skip = min(int(skip_s * sr), n // 2)
    if mode == "tail":
        skip = max(skip, n - int(G0_TAIL_S * sr))
    g = ctx.gain_db(a, a + n, carrier)[skip:]
    g = g[np.isfinite(g)]
    if g.size == 0:
        return 0.0, {"spread_db": float("nan")}
    return float(np.median(g)), {"spread_db": float(np.percentile(g, 95) - np.percentile(g, 5))}


def _channel_check(probe_all: np.ndarray, proc_all: np.ndarray, channel: int, sr: int,
                   delay: int, manifest: dict[str, Any], g0_main: float, g0_mode: str,
                   init: dict[str, Any]) -> Optional[tuple[int, float]]:
    """RMS GR difference (dB) between the analysed channel and the other one.

    Only the matrix cells are evaluated, and only from 0.1 s before the principal burst
    to 1 s after its end. Uses strided views of the other channel (no copy).
    Returns (other_channel, rms_db) or None when there is no second channel.
    """
    if probe_all.shape[1] < 2 or proc_all.shape[1] < 2:
        return None
    other = 1 - channel if channel in (0, 1) else 0
    if other >= probe_all.shape[1] or other >= proc_all.shape[1]:
        return None
    ctx_a = _Ctx(probe_all[:, channel], proc_all[:, channel], sr, delay)
    ctx_b = _Ctx(probe_all[:, other], proc_all[:, other], sr, delay)
    carrier = float(manifest.get("carrier_hz", 1000.0))
    g0_b, _ = _g0(ctx_b, init, carrier, g0_mode)
    sq = 0.0
    cnt = 0
    for _, segs in _cells(manifest):
        if segs[0].get("group") != "matrix":
            continue
        burst = next((x for x in segs if x["kind"] == "burst"), None)
        if burst is None:
            continue
        a = int(round(burst["start"] * sr)) - int(0.1 * sr)
        b = int(round((burst["start"] + burst["duration"]) * sr)) + sr
        ga = -(ctx_a.gain_db(a, b, carrier) - g0_main)
        gb = -(ctx_b.gain_db(a, b, carrier) - g0_b)
        d = (ga - gb)[np.isfinite(ga) & np.isfinite(gb)]
        sq += float(np.sum(d * d))
        cnt += d.size
    if cnt == 0:
        return None
    return other, math.sqrt(sq / cnt)


def analyze_dynamics(probe_path: str | Path, processed_path: str | Path,
                     manifest_path: Optional[str | Path] = None,
                     g0_mode: str = "tail", channel: int = 0) -> dict[str, Any]:
    probe_path = Path(probe_path)
    if manifest_path is None:
        manifest_path = probe_path.with_name("dynamics.json")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("kind") != "complens_dynamics_probe":
        raise ValueError(f"{manifest_path}: not a dynamics probe manifest")
    probe_all, sr = read_wav(probe_path)
    if not 0 <= channel < probe_all.shape[1]:
        raise ValueError(f"--channel {channel}: the probe has {probe_all.shape[1]} channel(s)")
    probe = np.ascontiguousarray(probe_all[:, channel])
    proc_all, sr2 = read_wav(processed_path)
    if sr != sr2:
        raise ValueError(f"sample rate mismatch: probe {sr} Hz, processed {sr2} Hz. "
                         "Render at the native sample rate and do not resample.")
    if int(manifest.get("sample_rate", sr)) != sr:
        raise ValueError("manifest sample rate does not match the WAV files")
    if not 0 <= channel < proc_all.shape[1]:
        raise ValueError(f"--channel {channel}: the processed file has {proc_all.shape[1]} "
                         "channel(s)")
    proc = np.ascontiguousarray(proc_all[:, channel])

    warnings: list[str] = []
    sync = next((s for s in manifest["segments"] if s["kind"] == "sync_noise"), None)
    if sync is None:
        raise ValueError("manifest has no sync_noise segment")
    reft = next((s for s in manifest["segments"] if s["kind"] == "reference_tone"), None)
    end_s = (reft["start"] + reft["duration"]) if reft else (sync["start"] + sync["duration"])
    marked = bool(manifest.get("markers"))
    # Without markers the window starts at the file start (lead-in silence, sync
    # noise, level reference). With markers the file starts with silence and
    # clicks, so the window starts at the sync noise instead.
    win_start = float(sync["start"]) if marked else 0.0
    al = estimate_delay(probe, proc, sr, max_delay_s=2.0, search_s=end_s - win_start,
                        start_s=win_start)
    delay = int(round(al.delay_samples))
    if al.confidence < 0.3:
        warnings.append(f"low alignment confidence {al.confidence:.2f}; check that the processed "
                        "file is the rendered probe at the same sample rate")
    if probe.size > proc.size + abs(delay):
        warnings.append("processed file is shorter than the probe; trailing segments may be empty")

    markers_report = None
    if marked:
        markers_report = find_markers(proc_all, manifest, sr, channel=channel)
        warnings.extend(markers_report["warnings"])

    ctx = _Ctx(probe, proc, sr, delay)
    init = next((s for s in manifest["segments"] if s["kind"] == "initial_rest"), None)
    if init is None:
        raise ValueError("manifest has no initial_rest segment")
    g0_main, g0_info = _g0(ctx, init, float(manifest.get("carrier_hz", 1000.0)), g0_mode)
    g0s = {float(manifest.get("carrier_hz", 1000.0)): g0_main}
    g0_report = {str(int(manifest.get("carrier_hz", 1000.0))): {"g0_db": _r(g0_main),
                                                              "spread_db": _r(g0_info["spread_db"])}}
    if g0_info["spread_db"] > 0.2:
        warnings.append(f"initial rest gain drifts {g0_info['spread_db']:.2f} dB (p95-p5); "
                        "the unit may not have recovered from the level reference")

    chk = _channel_check(probe_all, proc_all, channel, sr, delay, manifest, g0_main,
                         g0_mode, init)
    del probe_all, proc_all
    if chk is not None and chk[1] > CHANNEL_WARN_DB:
        warnings.append(
            f"channel {chk[0]} GR differs from channel {channel} by {chk[1]:.2f} dB RMS over the "
            f"matrix cells; only channel {channel} is analysed. Use --channel {chk[0]} to "
            "analyse the other channel")

    cells = []
    for cid, segs in _cells(manifest):
        carrier = float(segs[0].get("carrier_hz") or 1000.0)
        if carrier not in g0s:
            rest = next((s for s in segs if s["kind"] == "rest"), None)
            if rest is None:
                warnings.append(f"{cid}: no rest segment at {carrier:g} Hz; using the 1 kHz g0")
                g0s[carrier] = g0_main
            else:
                g0s[carrier], info = _g0(ctx, rest, carrier, g0_mode)
                g0_report[str(int(carrier))] = {"g0_db": _r(g0s[carrier]),
                                                "spread_db": _r(info["spread_db"])}
        cells.append(_analyze_cell(ctx, cid, segs, g0s[carrier]))

    result: dict[str, Any] = {
        "kind": KIND, "version": VERSION,
        "probe": str(probe_path), "processed": str(processed_path),
        "manifest": str(manifest_path),
        "sample_rate": sr,
        "channel": channel,
        "model": manifest.get("model"),
        "depth_known": manifest.get("model") is not None,
        "alignment": {"delay_samples": _r(al.delay_samples, 3), "delay_used_samples": delay,
                      "polarity": int(al.polarity), "confidence": _r(al.confidence, 4)},
        "lockin": {"window_samples": {str(int(f)): lockin_window(f, sr) for f in g0s},
                   "window_ms": {str(int(f)): _r(lockin_window(f, sr) / sr * 1000.0, 3)
                                 for f in g0s}},
        "g0": g0_report,
        "g0_mode": g0_mode,
        "cells": cells,
        "fingerprints": fingerprints(cells),
        "warnings": warnings + list(manifest.get("warnings", [])),
    }
    if markers_report is not None:
        result["markers"] = markers_report
    return _clean(result)


# ---------------------------------------------------------------------------
# fingerprints (descriptive only)
# ---------------------------------------------------------------------------

def fingerprints(cells: list[dict[str, Any]]) -> dict[str, Any]:
    fp: dict[str, Any] = {}
    matrix = [c for c in cells if c["group"] == "matrix" and "principal" in c]
    by_depth: dict[Any, list[dict[str, Any]]] = {}
    for c in matrix:
        by_depth.setdefault(c["nominal_depth_db"], []).append(c)
    tab = []
    for depth in sorted(by_depth, key=lambda v: (v is None, v)):
        rows = sorted(by_depth[depth], key=lambda c: c["burst_duration_s"])
        tab.append({
            "nominal_depth_db": depth,
            "level_db": rows[0]["level_db"],
            "rows": [{
                "duration_s": c["burst_duration_s"], "end_gr_db": c["end_gr_db"],
                "peak_gr_db": c["peak_gr_db"], "t50_ms": c["t50_ms"], "t90_ms": c["t90_ms"],
                "attack_t50_ms": c["attack_t50_ms"], "attack_t90_ms": c["attack_t90_ms"],
                "t99_ms": c["t99_ms"], "gr_1s_after_db": c["gr_1s_after_db"],
                "gr_1s_after_frac": c.get("gr_1s_after_frac"),
                "residual_db": c["residual_db"], "incomplete_recovery": c["incomplete_recovery"],
                "memory_flag": c.get("memory_flag"),
                "dominant_taus": (c.get("release_spectrum") or {}).get("dominant"),
            } for c in rows],
        })
    fp["duration_table"] = tab

    gap = sorted([c for c in cells if c["group"] == "gap" and "principal" in c],
                 key=lambda c: c.get("gap_s") or 0.0)
    mid = None
    for c in matrix:  # rested comparison: matrix cell with the gap-test probe depth, 200 ms
        if gap and c["nominal_depth_db"] == gap[0]["nominal_depth_db"] \
                and abs(c["burst_duration_s"] - gap[0]["burst_duration_s"]) < 1e-6:
            mid = c
    fp["gap_table"] = {
        "rested_reference": None if mid is None else {
            "cell": mid["cell"], "peak_gr_db": mid["peak_gr_db"], "t50_ms": mid["t50_ms"],
            "t90_ms": mid["t90_ms"], "end_gr_db": mid["end_gr_db"], "pre_gr_db": mid["pre_gr_db"]},
        "rows": [{"gap_s": c.get("gap_s"), "hard_end_gr_db": c.get("hard_end_gr_db"),
                  "residual_at_probe_db": c.get("gap_residual_db"),
                  "probe_peak_gr_db": c["peak_gr_db"], "probe_end_gr_db": c["end_gr_db"],
                  "probe_t50_ms": c["t50_ms"], "probe_t90_ms": c["t90_ms"],
                  "tail_residual_db": c["residual_db"]} for c in gap],
    }
    trains = [c for c in cells if c["group"] == "train" and "train" in c]
    fp["train_buildup"] = [{
        "cell": c["cell"], "peak_gr_db": c["train"]["peak_gr_db"],
        "pre_gr_db": c["train"]["pre_gr_db"], "end_gr_db": c["train"]["end_gr_db"],
        "buildup_db": _r((c["train"]["end_gr_db"][-1] or 0.0) - (c["train"]["end_gr_db"][0] or 0.0)),
        "t50_ms": c["t50_ms"], "t90_ms": c["t90_ms"], "tail_residual_db": c["residual_db"],
    } for c in trains]
    fp["steps"] = [{"cell": c["cell"], **c["step"], "t50_ms": c["t50_ms"], "t90_ms": c["t90_ms"],
                    "tail_residual_db": c["residual_db"]}
                   for c in cells if c["group"] == "step" and "step" in c]
    fp["ladder"] = [{"cell": c["cell"], **c["ladder"], "t50_ms": c["t50_ms"], "t90_ms": c["t90_ms"],
                     "tail_residual_db": c["residual_db"]}
                    for c in cells if c["group"] == "ladder" and "ladder" in c]
    fp["carrier"] = [{"cell": c["cell"], "carrier_hz": c["carrier_hz"], "peak_gr_db": c["peak_gr_db"],
                      "end_gr_db": c["end_gr_db"], "t50_ms": c["t50_ms"], "t90_ms": c["t90_ms"]}
                     for c in cells if c["group"] == "carrier" and "principal" in c]
    ref = next((c for c in matrix if abs(c["burst_duration_s"] - 1.0) < 1e-6
                and c["nominal_depth_db"] == 12.0), None)
    if ref:
        fp["carrier"].insert(0, {"cell": ref["cell"], "carrier_hz": ref["carrier_hz"],
                                 "peak_gr_db": ref["peak_gr_db"], "end_gr_db": ref["end_gr_db"],
                                 "t50_ms": ref["t50_ms"], "t90_ms": ref["t90_ms"]})
    fp["pre_burst_flags"] = [c["cell"] for c in cells if c.get("pre_burst_flag")]
    fp["memory_flags"] = [c["cell"] for c in cells if c.get("memory_flag")]
    fp["incomplete_recovery"] = [c["cell"] for c in cells if c.get("incomplete_recovery")]
    fp["post_burst_overshoot"] = [{"cell": c["cell"], "overshoot_db": c["post_overshoot_db"]}
                                  for c in cells if c.get("post_overshoot_flag")]
    return fp


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------

def _f(v: Any, nd: int = 2, unit: str = "") -> str:
    if v is None:
        return "n/a"
    return f"{v:.{nd}f}{unit}"


def _tau_text(dom: Optional[list[dict[str, float]]]) -> str:
    if not dom:
        return "-"
    return ", ".join(f"{d['tau_s'] * 1000:.0f} ms ({d['weight_db']:.2f} dB)" if d["tau_s"] < 1.0
                     else f"{d['tau_s']:.2f} s ({d['weight_db']:.2f} dB)" for d in dom)


def write_report(result: dict[str, Any]) -> str:
    fp = result["fingerprints"]
    L = ["# Dynamics probe report", ""]
    a = result["alignment"]
    L.append(f"- sample rate {result['sample_rate']} Hz; alignment delay {a['delay_used_samples']} "
             f"samples, polarity {a['polarity']}, confidence {a['confidence']}")
    L.append("- lock-in window: " + ", ".join(f"{k} Hz {v} ms" for k, v in
                                              result["lockin"]["window_ms"].items()))
    L.append("- rested pilot gain g0: " + ", ".join(f"{k} Hz {_f(v['g0_db'], 3)} dB "
                                                    f"(spread {_f(v['spread_db'], 3)})"
                                                    for k, v in result["g0"].items()))
    m = result.get("model")
    L.append("- depth: " + (f"targeted from model (threshold {m['threshold_db']} dB)" if m
                            else "unknown (fixed input levels, no --model)"))
    for w in result["warnings"]:
        L.append(f"- WARNING: {w}")
    L.append("")
    L.append("## Release vs burst duration (1 kHz matrix)")
    for d in fp["duration_table"]:
        lab = (f"{d['nominal_depth_db']:g} dB depth" if result["depth_known"]
               else f"input {_f(d['level_db'], 1)} dBFS")
        L += ["", f"### {lab}", "",
              "| duration s | end GR dB | attack t50/t90 ms | t50 ms | t90 ms | t99 ms | GR@1s dB | GR@1s frac | "
              "residual dB | flags | dominant taus |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in d["rows"]:
            flags = ("INCOMPLETE " if r["incomplete_recovery"] else "") + \
                    ("NOT-AT-REST" if r["memory_flag"] else "")
            L.append(f"| {r['duration_s']:g} | {_f(r['end_gr_db'])} | "
                     f"{_f(r['attack_t50_ms'], 1)}/{_f(r['attack_t90_ms'], 1)} | {_f(r['t50_ms'], 1)} | "
                     f"{_f(r['t90_ms'], 1)} | {_f(r['t99_ms'], 1)} | {_f(r['gr_1s_after_db'])} | "
                     f"{_f(r['gr_1s_after_frac'], 3)} | {_f(r['residual_db'], 3)} | {flags.strip()} | "
                     f"{_tau_text(r['dominant_taus'])} |")
    g = fp["gap_table"]
    if g["rows"]:
        L += ["", "## Gap test (memory after a hard burst)", ""]
        rr = g["rested_reference"]
        if rr:
            L.append(f"Rested reference ({rr['cell']}): peak {_f(rr['peak_gr_db'])} dB, "
                     f"t50 {_f(rr['t50_ms'], 1)} ms, t90 {_f(rr['t90_ms'], 1)} ms.")
            L.append("")
        L += ["| gap s | hard end GR | residual at probe | probe peak | probe t50 ms | probe t90 ms |",
              "|---|---|---|---|---|---|"]
        for r in g["rows"]:
            L.append(f"| {r['gap_s']} | {_f(r['hard_end_gr_db'])} | {_f(r['residual_at_probe_db'], 3)} | "
                     f"{_f(r['probe_peak_gr_db'])} | {_f(r['probe_t50_ms'], 1)} | "
                     f"{_f(r['probe_t90_ms'], 1)} |")
    if fp["train_buildup"]:
        L += ["", "## Repeated-burst trains", "",
              "| train | first peak | last peak | first pre | last pre | build-up dB (end GR last - first) | "
              "t50 ms (after train) |", "|---|---|---|---|---|---|---|"]
        for t in fp["train_buildup"]:
            L.append(f"| {t['cell']} | {_f(t['peak_gr_db'][0])} | {_f(t['peak_gr_db'][-1])} | "
                     f"{_f(t['pre_gr_db'][0], 3)} | {_f(t['pre_gr_db'][-1], 3)} | "
                     f"{_f(t['buildup_db'])} | {_f(t['t50_ms'], 1)} |")
    if fp["steps"]:
        L += ["", "## Partial step", "",
              "| cell | end GR of step A | end GR of step B | min GR in B | t50 ms | residual |",
              "|---|---|---|---|---|---|"]
        for s in fp["steps"]:
            L.append(f"| {s['cell']} | {_f(s['a_end_gr_db'])} | {_f(s['b_end_gr_db'])} | "
                     f"{_f(s['b_min_gr_db'])} | {_f(s['t50_ms'], 1)} | {_f(s['tail_residual_db'], 3)} |")
    if fp.get("ladder"):
        L += ["", "## Release ladder (partial release: hold at a shallow level, then full release)", "",
              "| cell | end GR of drive | end GR of shallow hold | min GR in hold | t50 ms | residual |",
              "|---|---|---|---|---|---|"]
        for s in fp["ladder"]:
            L.append(f"| {s['cell']} | {_f(s['a_end_gr_db'])} | {_f(s['b_end_gr_db'])} | "
                     f"{_f(s['b_min_gr_db'])} | {_f(s['t50_ms'], 1)} | {_f(s['tail_residual_db'], 3)} |")
    if fp["carrier"]:
        L += ["", "## Carrier check (12 dB, 1 s)", "",
              "| cell | carrier Hz | peak GR | end GR | t50 ms | t90 ms |", "|---|---|---|---|---|---|"]
        for s in fp["carrier"]:
            L.append(f"| {s['cell']} | {s['carrier_hz']:g} | {_f(s['peak_gr_db'])} | {_f(s['end_gr_db'])} | "
                     f"{_f(s['t50_ms'], 1)} | {_f(s['t90_ms'], 1)} |")
    L += ["", "## Flags", "",
          f"- incomplete recovery (residual > {INCOMPLETE_DB} dB at tail end): "
          + (", ".join(fp["incomplete_recovery"]) or "none"),
          f"- cells not starting from rest (reference burst not at 0 +- {INCOMPLETE_DB} dB): "
          + (", ".join(fp["memory_flags"]) or "none"),
          f"- main burst not starting from 0 +- {INCOMPLETE_DB} dB (reference burst + tail left GR): "
          + (", ".join(fp["pre_burst_flags"]) or "none"),
          f"- GR higher after the burst end than just before it (still rising at the end, or "
          f"overshoot; peak in the first 50 ms exceeds the GR at burst end by > {OVERSHOOT_DB} dB): "
          + (", ".join(f"{o['cell']} (+{o['overshoot_db']:.2f} dB)"
                       for o in fp["post_burst_overshoot"]) or "none"), ""]
    return "\n".join(L)


def save_dynamics(result: dict[str, Any], out_dir: str | Path,
                  manifest_path: Optional[str | Path] = None) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = "dynamics.json"
    if manifest_path is not None and (out / name).resolve() == Path(manifest_path).resolve():
        name = "dynamics_results.json"
    jp = out / name
    jp.write_text(json.dumps(result, indent=1), encoding="utf-8")
    rp = out / "dynamics_report.md"
    rp.write_text(write_report(result), encoding="utf-8")
    return jp, rp
