"""Measurement analysis for an unknown compressor.

The analyser is deliberately source agnostic: it consumes the probe WAV, the
rendered WAV and the probe manifest. It can therefore analyse a plugin, a
hardware unit, or a synthetic reference with the same code.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .audio import (
    EPS,
    align_pair,
    analytic_envelope,
    db,
    db_to_lin,
    estimate_delay,
    imd_db,
    read_wav,
    rms_db,
    shift_signal,
    smooth,
    thd_db,
    tone_amplitude,
)
from .fit import (
    build_params,
    fit_auto_release,
    fit_multiexp,
    fit_output_stage,
    fit_ratio_curve,
    fit_sidechain_filter,
    fit_static_curve,
    interp_table,
    local_ratio,
)
from .markers import find_markers
from .model import CompressorParams, UniversalCompressor
from .signals import segment_slice


@dataclass
class LoadedCapture:
    probe: np.ndarray
    processed: np.ndarray
    sample_rate: int
    manifest: dict[str, Any]
    alignment: Any
    channels: int
    markers: Optional[dict[str, Any]] = None


def _align_pair(probe: np.ndarray, processed: np.ndarray, sr: int,
                manifest: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, Any]:
    """align_pair, with the correlation window moved to the sync noise when the
    manifest has an alignment-marker block (the file then starts with silence
    and clicks, which must not be part of the window). Without markers this is
    exactly align_pair."""
    sync = next((s for s in manifest.get("segments", []) if s.get("kind") == "sync_noise"), None)
    if not manifest.get("markers") or sync is None:
        return align_pair(probe, processed, sr, max_delay_s=2.0)
    ref = np.asarray(probe, dtype=np.float64)
    rec = np.asarray(processed, dtype=np.float64)
    ref = ref[:, None] if ref.ndim == 1 else ref
    rec = rec[:, None] if rec.ndim == 1 else rec
    ch = min(ref.shape[1], rec.shape[1])
    ref, rec = ref[:, :ch], rec[:, :ch]
    reft = next((s for s in manifest["segments"] if s.get("kind") == "reference_tone"), None)
    end_s = (reft["start"] + reft["duration"]) if reft else (sync["start"] + sync["duration"])
    al = estimate_delay(ref[:, 0], rec[:, 0], sr, max_delay_s=2.0,
                        search_s=end_s - sync["start"], start_s=sync["start"])
    rec = shift_signal(rec, -al.delay_samples)
    if al.polarity < 0:
        rec = -rec
    n = min(ref.shape[0], rec.shape[0])
    return ref[:n], rec[:n], al


def load_capture(probe_path: str | Path, processed_path: str | Path,
                 manifest_path: Optional[str | Path] = None) -> LoadedCapture:
    probe, sr = read_wav(probe_path)
    processed, sr2 = read_wav(processed_path)
    if sr != sr2:
        raise ValueError(
            f"sample rate mismatch: probe {sr} Hz, processed {sr2} Hz. "
            "Render the probe at its native sample rate and do not resample."
        )
    if manifest_path is None:
        manifest_path = Path(probe_path).with_name("probe.json")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if int(manifest.get("sample_rate", sr)) != sr:
        raise ValueError("manifest sample rate does not match the WAV files")

    if probe.shape[1] != processed.shape[1]:
        raise ValueError(
            f"channel count mismatch: probe {probe.shape[1]}, processed {processed.shape[1]}"
        )
    mk = find_markers(processed, manifest, sr) if manifest.get("markers") else None
    aligned_probe, aligned_processed, alignment = _align_pair(probe, processed, sr, manifest)
    return LoadedCapture(aligned_probe, aligned_processed, sr, manifest, alignment,
                         aligned_probe.shape[1], mk)


def _slice_for(seg: dict[str, Any], sr: int, pre_s: float = 0.0,
               post_s: float = 0.0) -> slice:
    a = int(round((seg["start"] - pre_s) * sr))
    b = int(round((seg["start"] + seg["duration"] + post_s) * sr))
    return slice(max(0, a), max(0, b))


def _tail_stats(inp: np.ndarray, out: np.ndarray, frac: float = 0.3) -> tuple[float, float]:
    n = min(inp.shape[0], out.shape[0])
    if n == 0:
        return -240.0, -240.0
    a = int(max(0, n * (1.0 - frac)))
    return rms_db(inp[a:n, 0]), rms_db(out[a:n, 0])


def _segment_levels(cap: LoadedCapture, seg: dict[str, Any], frac: float = 0.3,
                    pre_s: float = 0.0, post_s: float = 0.0) -> tuple[float, float]:
    s = _slice_for(seg, cap.sample_rate, pre_s, post_s)
    return _tail_stats(cap.probe[s], cap.processed[s], frac)


def _segment_stats(cap: LoadedCapture, seg: dict[str, Any], frac: float = 0.3) -> dict[str, float]:
    s = _slice_for(seg, cap.sample_rate)
    inp = cap.probe[s]
    out = cap.processed[s]
    n = min(inp.shape[0], out.shape[0])
    if n == 0:
        return {"in_rms": -240.0, "out_rms": -240.0,
                "in_peak": -240.0, "out_peak": -240.0}
    a = int(max(0, n * (1.0 - frac)))
    inp = inp[a:n]
    out = out[a:n]
    return {
        "in_rms": rms_db(inp[:, 0]),
        "out_rms": rms_db(out[:, 0]),
        "in_peak": float(db(np.max(np.abs(inp[:, 0])))),
        "out_peak": float(db(np.max(np.abs(out[:, 0])))),
    }


def _gr_from_levels(in_db: float, out_db: float, makeup_db: float,
                    auto_makeup: float = 0.0) -> float:
    raw = in_db - out_db
    denom = 1.0 - float(auto_makeup)
    if abs(denom) < 0.2:
        return raw + makeup_db
    return (raw + makeup_db) / denom


def _measure_static(cap: LoadedCapture, detector: str = "peak", topology: str = "auto") -> dict[str, Any]:
    up = [s for s in cap.manifest["segments"] if s["kind"] == "static_step" and s.get("direction") == "up"]
    down = [s for s in cap.manifest["segments"] if s["kind"] == "static_step" and s.get("direction") == "down"]
    knee = [s for s in cap.manifest["segments"] if s["kind"] == "knee_step"]
    if not up:
        raise ValueError("probe has no static staircase")

    # A peak detector's threshold is referenced to the waveform peak, not to
    # its RMS. Fit in the detector domain so the recovered threshold and knee
    # correspond to the actual gain computer.
    use_peak = detector == "peak"

    def collect(segs):
        rows = []
        for s in segs:
            st = _segment_stats(cap, s, frac=0.35)
            if use_peak:
                xdet, ydet = st["in_peak"], st["out_peak"]
            else:
                xdet, ydet = st["in_rms"], st["out_rms"]
            rows.append((xdet, ydet, s["level_db"], st["in_rms"], st["out_rms"]))
        return rows

    rows_up = collect(up)
    rows_down = collect(down)
    # The fine knee scan gives the curvature needed to separate knee width from
    # ratio. Include it in the fit, but keep the staircase for hysteresis.
    rows_knee = collect(knee) if knee else []
    fit_rows = rows_up + rows_knee
    x = np.asarray([r[0] for r in fit_rows], dtype=np.float64)
    y = np.asarray([r[1] for r in fit_rows], dtype=np.float64)
    if x.size < 4:
        raise ValueError("not enough static steps")
    ff = fit_static_curve(x, y, "feedforward")
    fb = fit_static_curve(x, y, "feedback")
    static_best = ff if ff["rmse_db"] <= fb["rmse_db"] else fb
    # Revision 10: a declared topology forces the static fit; "auto" keeps the static-RMSE choice
    # here (the finalize decides on the dynamics, see wizard_engine).
    if topology in ("feedforward", "feedback"):
        best = ff if topology == "feedforward" else fb
    else:
        best = static_best
    margin = abs(ff["rmse_db"] - fb["rmse_db"])
    conf = float(np.clip(margin / max(best["rmse_db"], 0.05), 0.0, 1.0))
    up_x = [float(r[0]) for r in rows_up]
    down_x = [float(r[0]) for r in rows_down]

    def view(fit: dict[str, Any]) -> dict[str, Any]:
        """Everything in the static result that depends on the topology of ``fit``: the corrected GR
        of the steps (makeup and auto-makeup removed) and the local ratio."""
        g0v = float(fit["makeup_db"])
        denom = 1.0 - float(fit.get("auto_makeup", 0.0))

        def corrected_gr(xv: float, yv: float) -> float:
            if abs(denom) < 0.2:
                return float(xv - (yv - g0v))
            return float((xv + g0v - yv) / denom)

        ug = [corrected_gr(r[0], r[1]) for r in rows_up]
        dg = [corrected_gr(r[0], r[1]) for r in rows_down]
        srt = np.asarray(sorted(zip(x.tolist(), ug)), dtype=np.float64)   # as before: the staircase rows
        lx_, lr_ = local_ratio(srt[:, 0], srt[:, 1])
        return {"topology": fit["topology"], "fit": fit, "makeup_db": g0v, "up_gr": ug, "down_gr": dg,
                "local_ratio": {"input_db": [float(v) for v in lx_], "ratio": [float(v) for v in lr_]}}

    views = {"feedforward": view(ff), "feedback": view(fb)}
    bv = views[best["topology"]]
    g0 = bv["makeup_db"]
    up_gr, down_gr = bv["up_gr"], bv["down_gr"]

    # Hysteresis at matched input levels.
    hyst = 0.0
    if down:
        common = np.linspace(max(min(up_x), min(down_x)), min(max(up_x), max(down_x)), 64)
        up_pairs = sorted(zip(up_x, up_gr))
        down_pairs = sorted(zip(down_x, down_gr))
        gu = np.interp(common, [p[0] for p in up_pairs], [p[1] for p in up_pairs])
        gd = np.interp(common, [p[0] for p in down_pairs], [p[1] for p in down_pairs])
        hyst = float(np.max(np.abs(gu - gd)))

    # Local ratio from GR rather than raw output (removes makeup).
    lx2, lr2 = bv["local_ratio"]["input_db"], bv["local_ratio"]["ratio"]

    return {
        "feedforward": ff,
        "feedback": fb,
        "best": best,
        "domain": "peak" if use_peak else "rms",
        "topology": best["topology"],
        "topology_static_best": static_best["topology"],
        "topology_forced": topology in ("feedforward", "feedback"),
        "by_topology": {k: {"makeup_db": v["makeup_db"], "gain_reduction_db": v["up_gr"],
                            "up": {"input_db": up_x, "gain_reduction_db": v["up_gr"]},
                            "down": {"input_db": down_x, "gain_reduction_db": v["down_gr"]},
                            "local_ratio": v["local_ratio"], "rmse_db": v["fit"]["rmse_db"]}
                        for k, v in views.items()},
        "topology_confidence": round(conf, 4),
        "topology_margin_db": round(float(margin), 5),
        "makeup_db": g0,
        "input_db": [float(v) for v in x],
        "output_db": [float(v) for v in y],
        "gain_reduction_db": up_gr,
        "up": {"input_db": up_x, "gain_reduction_db": up_gr},
        "down": {"input_db": down_x, "gain_reduction_db": down_gr},
        "hysteresis_db": round(hyst, 4),
        "local_ratio": {"input_db": [float(v) for v in lx2],
                        "ratio": [float(v) for v in lr2]},
        "rows_up": rows_up,
        "rows_fit": fit_rows,
        "rows_down": rows_down,
    }


def _measure_crest(cap: LoadedCapture, makeup: float, auto_makeup: float = 0.0) -> dict[str, Any]:
    tests = []
    for s in cap.manifest["segments"]:
        if s["kind"] != "crest":
            continue
        i, o = _segment_levels(cap, s, frac=0.35)
        gr = _gr_from_levels(i, o, makeup, auto_makeup)
        # Peak and RMS of the input segment (steady part).
        sl = _slice_for(s, cap.sample_rate)
        seg_in = cap.probe[sl, 0]
        n = seg_in.size
        tail = seg_in[int(n * 0.35):]
        peak = float(np.max(np.abs(tail))) if tail.size else 0.0
        tests.append({
            "waveform": s.get("waveform"),
            "rms_db": round(i, 4),
            "peak_db": round(float(db(peak)), 4) if peak > 0 else -240.0,
            "crest_db": round(float(db(peak) - i), 4) if peak > 0 else 0.0,
            "gr_db": round(float(gr), 4),
        })
    if not tests:
        return {"type": "unknown", "tests": [], "peak_vs_rms_score": 0.0}
    crest = np.asarray([t["crest_db"] for t in tests], dtype=np.float64)
    gr = np.asarray([t["gr_db"] for t in tests], dtype=np.float64)
    if np.std(crest) > 1e-6 and np.std(gr) > 1e-6:
        score = float(np.corrcoef(crest, gr)[0, 1])
    else:
        score = 0.0
    # A peak detector gives progressively more GR as crest factor rises. The
    # spread is the stronger discriminator: an RMS detector is nearly flat
    # across these waveforms even when the correlation is noisy.
    spread = float(np.max(gr) - np.min(gr)) if gr.size else 0.0
    if spread < 1.5:
        typ = "rms"
    elif score > 0.35:
        typ = "peak"
    else:
        typ = "hybrid"
    return {
        "type": typ,
        "rms_window_ms": 10.0 if typ != "rms" else 30.0,
        "peak_vs_rms_score": round(score, 4),
        "gr_spread_db": round(spread, 4),
        "tests": tests,
    }


def _fit_attack_curve(t: np.ndarray, gr: np.ndarray) -> dict[str, float]:
    if t.size < 8 or np.max(gr) < 0.2:
        return {"attack_ms": 0.0, "tau_ms": 0.0, "t10_ms": 0.0, "t90_ms": 0.0}
    peak = float(np.max(gr))
    lo, hi = 0.1 * peak, 0.9 * peak
    i10 = int(np.argmax(gr >= lo)) if np.any(gr >= lo) else 0
    i90 = int(np.argmax(gr >= hi)) if np.any(gr >= hi) else int(np.argmax(gr))
    t10 = float(t[i10] * 1000.0)
    t90 = float(t[i90] * 1000.0)
    attack = max(0.0, t90 - t10)
    tau = attack / math.log(9.0) if attack > 0 else 0.0
    return {"attack_ms": attack, "tau_ms": tau, "t10_ms": t10, "t90_ms": t90}


def _envelope_gr(env_i: np.ndarray, env_o: np.ndarray, makeup: float,
                 auto_makeup: float) -> np.ndarray:
    raw = 20.0 * np.log10(np.maximum(env_i, 1e-9) / np.maximum(env_o, 1e-9))
    denom = 1.0 - float(auto_makeup)
    if abs(denom) < 0.2:
        return raw + makeup
    return (raw + makeup) / denom


def _measure_attack(cap: LoadedCapture, makeup: float,
                    auto_makeup: float = 0.0) -> dict[str, Any]:
    rows = []
    for s in cap.manifest["segments"]:
        if s["kind"] != "attack_burst":
            continue
        sl = _slice_for(s, cap.sample_rate, pre_s=0.01, post_s=0.01)
        inp = cap.probe[sl, 0]
        out = cap.processed[sl, 0]
        env_i = analytic_envelope(inp)
        env_o = analytic_envelope(out)
        ratio = _envelope_gr(env_i, env_o, makeup, auto_makeup)
        # Remove the pre-roll and keep the burst body.
        start = int(0.01 * cap.sample_rate)
        n = int(round(s["duration"] * cap.sample_rate))
        body = ratio[start:start + n]
        if body.size < 8:
            continue
        body = smooth(body, max(3, int(0.0002 * cap.sample_rate) | 1))
        # Hilbert edge effects at the burst boundaries: ignore the first/last
        # fraction of a millisecond, then clamp the baseline.
        guard = min(body.size // 10, int(0.001 * cap.sample_rate))
        core = body[guard:body.size - guard] if body.size > 2 * guard + 8 else body
        t = np.arange(core.size, dtype=np.float64) / cap.sample_rate
        fit = _fit_attack_curve(t, np.maximum(core, 0.0))
        step = max(1, core.size // 240)
        rows.append({
            "duration_ms": s.get("duration_ms"),
            "peak_gr_db": round(float(np.max(body)), 3),
            "final_gr_db": round(float(np.median(core[-max(3, core.size // 5):])), 3),
            **{k: round(float(v), 4) for k, v in fit.items()},
            "curve": {
                "t_ms": [round(float(v * 1000.0), 3) for v in t[::step]],
                "gr_db": [round(float(v), 3) for v in np.maximum(core, 0.0)[::step]],
            },
        })
    good = [r for r in rows if r["duration_ms"] >= 50 and r["peak_gr_db"] > 0.2]
    attack = float(np.median([r["attack_ms"] for r in good])) if good else 0.0
    tau = float(np.median([r["tau_ms"] for r in good])) if good else 0.0
    return {"attack_ms": attack, "tau_ms": tau, "tests": rows}


def _measure_release(cap: LoadedCapture, makeup: float, auto_makeup: float = 0.0) -> dict[str, Any]:
    bursts = [s for s in cap.manifest["segments"] if s["kind"] == "release_burst"]
    tails = [s for s in cap.manifest["segments"] if s["kind"] == "release_tail"]
    rows = []
    for b, tl in zip(bursts, tails):
        a0 = int(round((b["start"] - 0.005) * cap.sample_rate))
        z0 = int(round((tl["start"] + tl["duration"] + 0.005) * cap.sample_rate))
        a0 = max(0, a0)
        z0 = min(cap.probe.shape[0], z0)
        inp = cap.probe[a0:z0, 0]
        out = cap.processed[a0:z0, 0]
        env_i = analytic_envelope(inp)
        env_o = analytic_envelope(out)
        ratio = _envelope_gr(env_i, env_o, makeup, auto_makeup)
        nb = int(round(b["duration"] * cap.sample_rate))
        # GR at the end of the high-level burst.
        burst_end = int(round(b["start"] * cap.sample_rate)) + nb - a0
        burst_end = min(max(burst_end, 1), ratio.size)
        gr0 = float(np.median(ratio[max(0, burst_end - int(0.02 * cap.sample_rate)):burst_end]))
        # Tail region, starting at the low-level carrier.
        tail_start = int(round(tl["start"] * cap.sample_rate)) - a0
        tail_end = int(round((tl["start"] + tl["duration"]) * cap.sample_rate)) - a0
        if tail_end <= tail_start:
            continue
        a = max(0, tail_start)
        z = min(ratio.size, tail_end)
        y = ratio[a:z]
        if y.size < 32:
            continue
        # The Hilbert envelope has a short edge artifact at the burst-to-tail
        # transition and a small ripple on the 4 kHz carrier. Smooth before
        # fitting so a single edge sample cannot dominate the tau or the
        # validation shape metric.
        y = smooth(y, max(3, int(0.005 * cap.sample_rate) | 1))
        n_inf = max(4, y.size // 5)
        gr_inf = float(np.median(y[-n_inf:]))
        sig = y - gr_inf
        t = np.arange(sig.size, dtype=np.float64) / cap.sample_rate
        fit = fit_multiexp(t, np.maximum(sig, 0.0), max_terms=2,
                           min_tau_s=0.005, max_tau_s=12.0)
        # Dominant time constant (largest amplitude).
        taus = fit["taus_ms"]
        amps = fit["amplitudes_db"]
        dominant = float(taus[int(np.argmax(amps))]) if taus and amps else 0.0
        # 10-90 % decay time.
        peak = float(np.max(np.maximum(sig, 0.0))) if sig.size else 0.0
        t10 = t90 = 0.0
        if peak > 0.2:
            i10 = np.argmax(sig <= 0.9 * peak)
            i90 = np.argmax(sig <= 0.1 * peak)
            t10 = i10 / cap.sample_rate * 1000.0
            t90 = i90 / cap.sample_rate * 1000.0
        step = max(1, y.size // 300)
        rows.append({
            "burst_ms": b.get("duration_ms"),
            "gr_start_db": round(gr0, 3),
            "gr_end_db": round(gr_inf, 3),
            "taus_ms": taus,
            "amplitudes_db": amps,
            "dominant_tau_ms": round(dominant, 4),
            "decay_10_90_ms": round(float(max(0.0, t90 - t10)), 4),
            "fit_rmse_db": fit.get("rmse_db"),
            "curve": {
                "t_ms": [round(float(v * 1000.0), 3) for v in t[::step]],
                "gr_db": [round(float(v), 3) for v in y[::step]],
            },
        })
    good = [r for r in rows if r["gr_start_db"] > 0.5 and r["dominant_tau_ms"] > 0]
    release = float(np.median([r["dominant_tau_ms"] for r in good])) if good else 0.0
    slow = [r for r in good if r["burst_ms"] >= 1000]
    fast = [r for r in good if r["burst_ms"] <= 200]
    auto = 1.0
    if slow and fast:
        a = float(np.median([r["dominant_tau_ms"] for r in slow]))
        b = float(np.median([r["dominant_tau_ms"] for r in fast]))
        auto = a / max(b, 1e-6)
    mode = "single"
    dual_fast = []
    dual_slow = []
    dual_frac = []
    for r in good:
        if len(r["taus_ms"]) > 1:
            pairs = sorted(zip(r["taus_ms"], r["amplitudes_db"]), key=lambda p: p[0])
            (tf, af), (ts, aslow) = pairs[0], pairs[1]
            if ts / max(tf, 1e-6) > 1.8 and (af + aslow) > 0:
                mode = "dual"
                dual_fast.append(tf)
                dual_slow.append(ts)
                dual_frac.append(af / (af + aslow))
    if mode != "dual" and (auto > 1.8 or auto < 0.55):
        mode = "program"
    fast_ms = float(np.median(dual_fast)) if dual_fast else 0.0
    slow_ms = float(np.median(dual_slow)) if dual_slow else 0.0
    fast_fraction = float(np.median(dual_frac)) if dual_frac else 0.5
    taus_table = sorted([[r["gr_start_db"], r["dominant_tau_ms"]] for r in good], key=lambda v: v[0])
    # Deduplicate close GR points.
    clean = []
    for pair in taus_table:
        if not clean or abs(pair[0] - clean[-1][0]) > 0.25:
            clean.append(pair)
        else:
            clean[-1][1] = 0.5 * (clean[-1][1] + pair[1])

    # WP2: fit the two-state auto-release model to the whole burst matrix.
    # It is only selected when it clearly beats the simpler single/dual
    # description; otherwise the extra state is not justified by the data.
    curves = []
    for r in good:
        c = r.get("curve") or {}
        if c.get("t_ms") and c.get("gr_db"):
            curves.append({
                "t_s": [float(v) / 1000.0 for v in c["t_ms"]],
                "gr_db": [float(v) for v in c["gr_db"]],
                "burst_ms": int(r["burst_ms"]),
            })
    auto_fit = fit_auto_release(curves) if len(curves) >= 2 else {"usable": False}
    single_err = []
    dual_err = []
    for r in good:
        c = r.get("curve") or {}
        if not c.get("t_ms"):
            continue
        t = np.asarray(c["t_ms"], dtype=np.float64) / 1000.0
        g = np.asarray(c["gr_db"], dtype=np.float64)
        base = float(r.get("gr_end_db", 0.0))
        sig0 = float(g[0] - base)
        tau = max(float(r["dominant_tau_ms"]) * 0.001, 1e-6)
        pred = base + sig0 * np.exp(-t / tau)
        single_err.append(float(np.sqrt(np.mean((pred - g) ** 2))))
        if len(r.get("taus_ms", [])) > 1:
            pairs = sorted(zip(r["taus_ms"], r["amplitudes_db"]), key=lambda p: p[0])
            (tf, af), (ts, aslow) = pairs[0], pairs[1]
            pred = (base + af * np.exp(-t / max(tf * 0.001, 1e-6))
                    + aslow * np.exp(-t / max(ts * 0.001, 1e-6)))
            dual_err.append(float(np.sqrt(np.mean((pred - g) ** 2))))
    single_rmse = float(np.mean(single_err)) if single_err else 99.0
    dual_rmse = float(np.mean(dual_err)) if dual_err else 99.0
    best_other = min(single_rmse, dual_rmse)
    # The two-state model has five free parameters. Require a clear 30 %
    # improvement over the best simpler description, otherwise a single
    # exponential is the more honest fit. A marginal win is usually the auto
    # state absorbing the Hilbert edge/ripple or the static offset.
    select_auto = (auto_fit.get("usable")
                   and float(auto_fit["rmse_db"]) < 0.70 * best_other)
    if select_auto:
        mode = "auto"
        fast_ms = float(auto_fit["fast_ms"])
        slow_ms = float(auto_fit["slow_ms"])
        fast_fraction = 0.5
    return {
        "release_ms": release,
        "mode": mode,
        "auto_release_ratio": round(auto, 4),
        "fast_ms": round(fast_ms, 4),
        "slow_ms": round(slow_ms, 4),
        "fast_fraction": round(fast_fraction, 4),
        "memory_ms": round(float(auto_fit.get("memory_ms", 0.0)), 4) if select_auto else 0.0,
        "auto_depth": round(float(auto_fit.get("depth", 0.0)), 4) if select_auto else 0.0,
        "auto_curve": round(float(auto_fit.get("curve", 1.0)), 4) if select_auto else 1.0,
        "auto_fit": auto_fit,
        "single_rmse_db": round(single_rmse, 6),
        "dual_rmse_db": round(dual_rmse, 6),
        "taus_table": clean,
        "tests": rows,
    }


def _measure_sidechain(cap: LoadedCapture, makeup: float, auto_makeup: float = 0.0) -> dict[str, Any]:
    rows = []
    for s in cap.manifest["segments"]:
        if s["kind"] != "sc_tone":
            continue
        i, o = _segment_levels(cap, s, frac=0.4)
        gr = _gr_from_levels(i, o, makeup, auto_makeup)
        rows.append({
            "freq_hz": float(s["freq_hz"]),
            "input_db": round(i, 3),
            "output_db": round(o, 3),
            "gr_db": round(float(gr), 4),
        })
    rows.sort(key=lambda r: r["freq_hz"])
    if not rows:
        return {"fit": {"type": "flat"}, "tests": []}
    f = [r["freq_hz"] for r in rows]
    g = [r["gr_db"] for r in rows]
    fit = fit_sidechain_filter(f, g)
    return {"fit": fit, "tests": rows}


def _measure_distortion(cap: LoadedCapture, makeup: float) -> dict[str, Any]:
    rows = []
    for s in cap.manifest["segments"]:
        if s["kind"] != "dist_step":
            continue
        sl = _slice_for(s, cap.sample_rate)
        out = cap.processed[sl, 0]
        n = out.size
        tail = out[int(n * 0.4):]
        if tail.size < 64:
            continue
        f0 = float(s.get("freq_hz", 1000.0))
        thd = thd_db(tail, f0, cap.sample_rate, harmonics=10)
        a1 = tone_amplitude(tail, f0, cap.sample_rate)
        rows.append({
            "input_db": float(s["level_db"]),
            "output_db": round(rms_db(tail), 3),
            "fundamental_db": round(float(db(a1)), 3),
            "thd_db": round(float(thd), 2),
        })
    imd = []
    for s in cap.manifest["segments"]:
        if s["kind"] != "imd":
            continue
        sl = _slice_for(s, cap.sample_rate)
        out = cap.processed[sl, 0]
        tail = out[int(out.size * 0.4):]
        f1, f2 = float(s["f1_hz"]), float(s["f2_hz"])
        imd.append({
            "tag": s.get("tag"),
            "f1_hz": f1, "f2_hz": f2,
            "input_db": float(s["level_db"]),
            "imd_db": round(float(imd_db(tail, f1, f2, cap.sample_rate)), 2),
        })
    # Transfer curve from the quietest distortion step, which is the best
    # approximation to the static amplifier shape.
    transfer_x: list[float] = []
    transfer_y: list[float] = []
    output_fit: dict[str, Any] = {"type": "none", "drive": 1.0, "rmse": 99.0}
    if rows:
        quiet = sorted(rows, key=lambda r: r["input_db"])[:2]
        vals = []
        for s in cap.manifest["segments"]:
            if s["kind"] != "dist_step":
                continue
            if float(s["level_db"]) not in [q["input_db"] for q in quiet]:
                continue
            sl = _slice_for(s, cap.sample_rate)
            x = cap.probe[sl, 0]
            y = cap.processed[sl, 0]
            n = min(x.size, y.size)
            a = int(n * 0.4)
            xx = x[a:n]
            yy = y[a:n] - np.mean(y[a:n])  # remove any DC
            # Bin by input value and take the median output in each bin.
            lim = max(0.01, float(np.quantile(np.abs(xx), 0.99)))
            bins = np.linspace(-lim, lim, 49)
            for j in range(len(bins) - 1):
                m = (xx >= bins[j]) & (xx < bins[j + 1])
                if np.sum(m) >= 8:
                    vals.append((0.5 * (bins[j] + bins[j + 1]), float(np.median(yy[m]))))
        if vals:
            vals.sort(key=lambda v: v[0])
            transfer_x = [v[0] for v in vals]
            transfer_y = [v[1] for v in vals]
            output_fit = fit_output_stage(transfer_x, transfer_y)
            # Only apply the shaper when the source region is clearly below
            # threshold. Otherwise it would double count gain-cell distortion.
            if rows:
                low = min(r["input_db"] for r in rows)
                quiet_rows = [r for r in rows if r["input_db"] <= low + 6.0]
                gr_low = [abs(r["input_db"] - (r["output_db"] - makeup)) for r in quiet_rows]
                output_fit["applied"] = bool(gr_low and max(gr_low) < 0.5)
            else:
                output_fit["applied"] = False
    return {
        "steps": rows,
        "imd": imd,
        "output_stage": output_fit,
        "transfer_curve": {"input": transfer_x, "output": transfer_y},
        "amp_isolation": "below-threshold steps" if rows and min(r["input_db"] for r in rows) < -40 else "combined",
    }


def _measure_bypass(cap: LoadedCapture, bypass_path: str | Path,
                    makeup: float) -> dict[str, Any]:
    """Measure a bypassed pass to isolate the fixed amplifier stage."""
    raw, sr = read_wav(bypass_path)
    if sr != cap.sample_rate:
        raise ValueError("bypass capture sample rate does not match the probe")
    _, aligned, alignment = _align_pair(cap.probe, raw, sr, cap.manifest)
    rows = []
    for s in cap.manifest["segments"]:
        if s["kind"] not in ("dist_step", "imd"):
            continue
        sl = _slice_for(s, cap.sample_rate)
        out = aligned[sl, 0]
        n = out.size
        tail = out[int(n * 0.4):]
        if tail.size < 64:
            continue
        if s["kind"] == "dist_step":
            f0 = float(s.get("freq_hz", 1000.0))
            rows.append({
                "kind": "dist_step",
                "input_db": float(s["level_db"]),
                "output_db": round(rms_db(tail), 3),
                "thd_db": round(float(thd_db(tail, f0, sr, harmonics=10)), 2),
                "fundamental_db": round(float(db(tone_amplitude(tail, f0, sr))), 3),
            })
        else:
            f1, f2 = float(s["f1_hz"]), float(s["f2_hz"])
            rows.append({
                "kind": "imd",
                "tag": s.get("tag"),
                "input_db": float(s["level_db"]),
                "imd_db": round(float(imd_db(tail, f1, f2, sr)), 2),
            })
    # Transfer curve and shaper fit from the loudest stepped sine, where a
    # fixed amplifer's soft saturation is most visible.
    steps = [s for s in cap.manifest["segments"] if s["kind"] == "dist_step"]
    output_fit: dict[str, Any] = {"type": "none", "drive": 1.0, "rmse": 99.0, "applied": False}
    tx: list[float] = []
    ty: list[float] = []
    if steps:
        loud = max(steps, key=lambda s: float(s["level_db"]))
        sl = _slice_for(loud, cap.sample_rate)
        x = cap.probe[sl, 0]
        y = aligned[sl, 0]
        n = min(x.size, y.size)
        a = int(n * 0.4)
        xx, yy = x[a:n], y[a:n]
        # Remove DC and bin the instantaneous transfer.
        yy = yy - np.mean(yy)
        lim = max(0.01, float(np.quantile(np.abs(xx), 0.995)))
        bins = np.linspace(-lim, lim, 49)
        vals = []
        for j in range(len(bins) - 1):
            m = (xx >= bins[j]) & (xx < bins[j + 1])
            if np.sum(m) >= 8:
                vals.append((0.5 * (bins[j] + bins[j + 1]), float(np.median(yy[m]))))
        if vals:
            vals.sort(key=lambda v: v[0])
            tx = [v[0] for v in vals]
            ty = [v[1] for v in vals]
            output_fit = fit_output_stage(tx, ty)
            output_fit["applied"] = output_fit.get("type") != "none"
    return {
        "path": str(bypass_path),
        "alignment": {
            "delay_samples": round(float(alignment.delay_samples), 4),
            "polarity": int(alignment.polarity),
            "confidence": round(float(alignment.confidence), 4),
        },
        "tests": rows,
        "transfer_curve": {"input": tx, "output": ty},
        "output_stage": output_fit,
    }


def _measure_stereo(cap: LoadedCapture, makeup: float, auto_makeup: float = 0.0) -> dict[str, Any]:
    rows = []
    for s in cap.manifest["segments"]:
        if s["kind"] not in ("stereo_link", "stereo_noise"):
            continue
        sl = _slice_for(s, cap.sample_rate)
        inp = cap.probe[sl]
        out = cap.processed[sl]
        n = min(inp.shape[0], out.shape[0])
        a = int(n * 0.4)
        vals = []
        for ch in range(min(2, inp.shape[1])):
            i = rms_db(inp[a:n, ch])
            o = rms_db(out[a:n, ch])
            vals.append({"channel": ch, "input_db": round(i, 3),
                         "output_db": round(o, 3),
                         "gr_db": round(float(_gr_from_levels(i, o, makeup, auto_makeup)), 3)})
        rows.append({"kind": s["kind"], "channels": vals})
    linked = True
    diffs = []
    for r in rows:
        if len(r["channels"]) == 2:
            diffs.append(abs(r["channels"][0]["gr_db"] - r["channels"][1]["gr_db"]))
    if diffs:
        linked = float(np.median(diffs)) < 1.5
    return {
        "linked": bool(linked),
        "mode": "max" if linked else "independent",
        "tests": rows,
        "median_gr_difference_db": round(float(np.median(diffs)), 4) if diffs else 0.0,
    }


def _build_curve(static: dict[str, Any], best: dict[str, Any]) -> dict[str, Any]:
    T = float(best["threshold_db"])
    g0 = float(best["makeup_db"])
    auto = float(best.get("auto_makeup", 0.0))
    denom = 1.0 - auto
    topology = best["topology"]
    xs, grs = [], []
    for row in static.get("rows_fit", static["rows_up"]):
        i, o = float(row[0]), float(row[1])
        if abs(denom) < 0.2:
            gr = i - (o - g0)
        else:
            gr = (i + g0 - o) / denom
        det = i if topology == "feedforward" else (o - g0 - auto * gr)
        xs.append(float(det - T))
        grs.append(float(gr))
    if not xs:
        return {"curve": [], "ratio_curve": [], "method": "none"}
    pairs = sorted(zip(xs, grs))
    x = np.asarray([p[0] for p in pairs], dtype=np.float64)
    y = np.asarray([p[1] for p in pairs], dtype=np.float64)
    x0, x1 = float(np.min(x)), float(np.max(x))
    if x1 - x0 < 1.0:
        return {"curve": [], "ratio_curve": [], "method": "none"}

    def extend(table: list[list[float]], slope: float) -> list[list[float]]:
        if not table:
            return table
        xb, yb = table[-1]
        for k in range(1, 9):
            table.append([float(xb + k * 4.0), float(yb + k * 4.0 * slope)])
        return table

    raw = interp_table(x, y, points=33, x_min=x0, x_max=x1)
    raw_slope = 0.0
    if len(raw) >= 2:
        xa, ya = raw[-2]
        xb, yb = raw[-1]
        raw_slope = max(0.0, (yb - ya) / max(xb - xa, 1e-6))
    raw = extend(raw, raw_slope)
    raw_pred = np.interp(x, [p[0] for p in raw], [p[1] for p in raw])
    raw_rmse = float(np.sqrt(np.mean((raw_pred - y) ** 2)))

    # WP3: a monotone local-ratio curve integrated to GR. It is smoother and
    # physically meaningful (a ratio at every level) but is only used when it
    # reproduces the measured curve at least as well as the direct table.
    ratio_fit = fit_ratio_curve(x, y, points=25)
    ratio_rmse = float(ratio_fit.get("rmse_db", 99.0))
    use_ratio = bool(ratio_fit.get("usable")) and ratio_rmse <= raw_rmse + 0.05
    method = "local_ratio" if use_ratio else "measured"
    if use_ratio:
        table = [[float(a), float(b)] for a, b in ratio_fit["gr"]]
        pts = ratio_fit["points"]
        slope = 1.0 - 1.0 / max(float(pts[-1][1]), 1.001) if pts else 0.0
        table = extend(table, slope)
        ratio_curve = pts
    else:
        table = raw
        ratio_curve = ratio_fit.get("points", [])
    return {
        "curve": table,
        "ratio_curve": ratio_curve,
        "method": method,
        "measured_rmse_db": round(raw_rmse, 6),
        "ratio_rmse_db": round(ratio_rmse, 6),
    }


def _interp_rmse(t_ref: np.ndarray, y_ref: np.ndarray,
                 t_test: np.ndarray, y_test: np.ndarray) -> tuple[float, float]:
    """RMSE and correlation of y_test interpolated onto the reference time base."""
    if t_ref.size < 4 or t_test.size < 4:
        return 99.0, 0.0
    pred = np.interp(t_ref, t_test, y_test)
    err = float(np.sqrt(np.mean((pred - y_ref) ** 2)))
    if np.std(pred) > 1e-9 and np.std(y_ref) > 1e-9:
        corr = float(np.corrcoef(pred, y_ref)[0, 1])
    else:
        corr = 0.0
    return err, corr


def _validate_model(params: CompressorParams, cap: LoadedCapture,
                    max_seconds: float = 60.0,
                    measurements: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    model = UniversalCompressor(params, cap.sample_rate, cap.channels)
    total = min(cap.probe.shape[0], cap.processed.shape[0])
    if max_seconds is not None and max_seconds > 0:
        n = min(total, int(max_seconds * cap.sample_rate))
    else:
        n = total
    if n == 0:
        return {"available": False}
    y, gr = model.process(cap.probe[:n], record_gr=True)
    n = min(y.shape[0], cap.processed.shape[0])
    if n == 0:
        return {"available": False}
    # Global output correlation and error.
    a = y[:n, 0]
    b = cap.processed[:n, 0]
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    corr = float(np.dot(a, b) / denom) if denom > 0 else 0.0
    err = float(np.sqrt(np.mean((a - b) ** 2)))
    # Per-segment GR error where the probe is steady enough.
    gr_err = []
    for s in cap.manifest["segments"]:
        if s["kind"] not in ("static_step", "knee_step", "sc_tone", "dist_step"):
            continue
        sl = _slice_for(s, cap.sample_rate)
        if sl.start >= n:
            continue
        sl = slice(sl.start, min(sl.stop, n))
        i_in = cap.probe[sl, 0]
        i_out = cap.processed[sl, 0]
        m_out = y[sl, 0]
        m_gr = gr[sl, 0]
        frac = 0.35
        k = min(i_in.size, i_out.size, m_out.size)
        if k < 16:
            continue
        a0 = int(k * (1.0 - frac))
        raw = rms_db(i_in[a0:k]) - rms_db(i_out[a0:k])
        dnm = 1.0 - params.auto_makeup
        ref_gr = (raw + params.makeup_db) / dnm if abs(dnm) > 0.2 else raw + params.makeup_db
        mod_gr = float(np.mean(m_gr[a0:k]))
        gr_err.append(abs(ref_gr - mod_gr))
    gr_rmse = round(float(np.sqrt(np.mean(np.square(gr_err)))), 4) if gr_err else None

    # -- dynamic segments -------------------------------------------------
    meas = measurements or {}
    dyn: dict[str, Any] = {}

    # Attack: compare the measured and modelled GR envelope for each burst.
    attack_rows = []
    attack_meas = {r.get("duration_ms"): r for r in meas.get("attack", {}).get("tests", [])}
    for s in cap.manifest["segments"]:
        if s["kind"] != "attack_burst":
            continue
        row = attack_meas.get(s.get("duration_ms"))
        if not row or not row.get("curve"):
            continue
        sl = _slice_for(s, cap.sample_rate, pre_s=0.01, post_s=0.01)
        if sl.start >= n:
            continue
        sl = slice(sl.start, min(sl.stop, n))
        nb = int(round(s["duration"] * cap.sample_rate))
        start = int(0.01 * cap.sample_rate)
        body = gr[sl, 0][start:start + nb]
        if body.size < 16:
            continue
        body = smooth(body, max(3, int(0.0002 * cap.sample_rate) | 1))
        guard = min(body.size // 10, int(0.001 * cap.sample_rate))
        core = body[guard:body.size - guard] if body.size > 2 * guard + 8 else body
        t_model = np.arange(core.size, dtype=np.float64) / cap.sample_rate * 1000.0
        fit_model = _fit_attack_curve(t_model / 1000.0, np.maximum(core, 0.0))
        cm = row["curve"]
        t_meas = np.asarray(cm["t_ms"], dtype=np.float64)
        y_meas = np.asarray(cm["gr_db"], dtype=np.float64)
        a_err, a_corr = _interp_rmse(t_meas, y_meas, t_model, np.maximum(core, 0.0))
        attack_rows.append({
            "duration_ms": s.get("duration_ms"),
            "rmse_db": round(a_err, 4),
            "corr": round(a_corr, 4),
            "measured_attack_ms": round(float(row.get("attack_ms", 0.0)), 3),
            "model_attack_ms": round(float(fit_model.get("attack_ms", 0.0)), 3),
        })
    if attack_rows:
        dyn["attack"] = {
            "n": len(attack_rows),
            "gr_rmse_db": round(float(np.mean([r["rmse_db"] for r in attack_rows])), 4),
            "corr": round(float(np.mean([r["corr"] for r in attack_rows])), 4),
            "tests": attack_rows,
        }

    # Release: compare the measured and modelled decay trajectories.
    release_rows = []
    release_meas = {r.get("burst_ms"): r for r in meas.get("release", {}).get("tests", [])}
    bursts = [s for s in cap.manifest["segments"] if s["kind"] == "release_burst"]
    tails = [s for s in cap.manifest["segments"] if s["kind"] == "release_tail"]
    for bs, tl in zip(bursts, tails):
        row = release_meas.get(bs.get("duration_ms"))
        if not row or not row.get("curve"):
            continue
        a0 = int(round(tl["start"] * cap.sample_rate))
        if a0 >= n:
            continue
        z0 = min(int(round((tl["start"] + tl["duration"]) * cap.sample_rate)), n)
        if z0 - a0 < 32:
            continue
        t_model = np.arange(z0 - a0, dtype=np.float64) / cap.sample_rate * 1000.0
        model_gr = gr[a0:z0, 0]
        cm = row["curve"]
        t_meas = np.asarray(cm["t_ms"], dtype=np.float64)
        y_meas = np.asarray(cm["gr_db"], dtype=np.float64)
        # Ignore the first 30 ms: it contains the Hilbert edge at the
        # burst-to-tail transition, not a release trajectory.
        mask = t_model >= 30.0
        if mask.sum() < 4:
            mask = np.ones_like(t_model, dtype=bool)
        r_err, r_corr = _interp_rmse(t_meas, y_meas, t_model[mask], model_gr[mask])
        # A constant offset comes from the static gain law, not the release
        # shape. Report the offset-free shape error separately so a good
        # release trajectory is not hidden by a small static bias.
        meas_on_model = np.interp(t_model[mask], t_meas, y_meas)
        n0 = min(8, model_gr[mask].size, meas_on_model.size)
        if n0 >= 2 and n0 < model_gr[mask].size:
            shape_err = float(np.sqrt(np.mean(
                ((model_gr[mask][n0:] - model_gr[mask][n0])
                 - (meas_on_model[n0:] - meas_on_model[n0])) ** 2)))
        else:
            shape_err = r_err
        release_rows.append({
            "burst_ms": row.get("burst_ms"),
            "rmse_db": round(r_err, 4),
            "shape_rmse_db": round(shape_err, 4),
            "corr": round(r_corr, 4),
            "measured_tau_ms": round(float(row.get("dominant_tau_ms", 0.0)), 3),
        })
    if release_rows:
        dyn["release"] = {
            "n": len(release_rows),
            "gr_rmse_db": round(float(np.mean([r["rmse_db"] for r in release_rows])), 4),
            "shape_rmse_db": round(float(np.mean([r["shape_rmse_db"] for r in release_rows])), 4),
            "corr": round(float(np.mean([r["corr"] for r in release_rows])), 4),
            "tests": release_rows,
        }

    # Program noise: compare a short-time GR envelope over real programme.
    for s in cap.manifest["segments"]:
        if s["kind"] != "program_noise":
            continue
        sl = _slice_for(s, cap.sample_rate)
        if sl.start >= n:
            continue
        sl = slice(sl.start, min(sl.stop, n))
        nseg = min(sl.stop - sl.start, gr[sl, 0].size)
        if nseg < 256:
            continue
        win = max(16, int(0.02 * cap.sample_rate))
        xin = cap.probe[sl, 0][:nseg]
        xout = cap.processed[sl, 0][:nseg]
        m = min(xin.size, xout.size)
        # Short-time RMS ratio, corrected for makeup.
        def _st(x):
            p = np.convolve(x * x, np.ones(win) / win, mode="same")
            return np.sqrt(np.maximum(p, 0.0))
        raw = 20.0 * np.log10(np.maximum(_st(xin[:m]), 1e-9) /
                              np.maximum(_st(xout[:m]), 1e-9))
        dnm = 1.0 - params.auto_makeup
        ref = (raw + params.makeup_db) / dnm if abs(dnm) > 0.2 else raw + params.makeup_db
        mod = smooth(gr[sl, 0][:m], win)
        ref_s = smooth(ref, win)
        p_err, p_corr = _interp_rmse(np.arange(m, dtype=float), ref_s,
                                     np.arange(m, dtype=float), mod)
        dyn["program"] = {
            "rmse_db": round(p_err, 4),
            "corr": round(p_corr, 4),
            "seconds": round(float(m / cap.sample_rate), 3),
        }
        break

    quality = "unknown"
    if gr_rmse is not None:
        if corr >= 0.98 and gr_rmse <= 1.0:
            quality = "excellent"
        elif corr >= 0.95 and gr_rmse <= 2.0:
            quality = "good"
        elif corr >= 0.90:
            quality = "fair"
        else:
            quality = "needs_work"
    return {
        "available": True,
        "output_correlation": round(corr, 5),
        "output_rmse": round(err, 6),
        "gr_rmse_db": gr_rmse,
        "gr_max_error_db": round(float(np.max(gr_err)), 4) if gr_err else None,
        "seconds": round(float(n / cap.sample_rate), 3),
        "full_probe": bool(max_seconds is None or max_seconds <= 0 or n >= total),
        "segments": dyn,
        "quality": quality,
    }


def _read_settings(processed_path: str | Path,
                   settings_path: Optional[str | Path]) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    if settings_path is None:
        for name in ("settings.json", "capture.json"):
            p = Path(processed_path).parent / name
            if p.exists():
                settings_path = p
                break
    if settings_path is None:
        return None, None
    p = Path(settings_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{p}: settings must be a JSON object")
    return data, str(p)


def analyze_capture(probe_path: str | Path, processed_path: str | Path,
                    manifest_path: Optional[str | Path] = None,
                    validate: bool = True,
                    bypass_path: Optional[str | Path] = None,
                    settings_path: Optional[str | Path] = None,
                    validate_seconds: float = 60.0,
                    fit_dynamics: bool = False,
                    topology: str = "auto") -> dict[str, Any]:
    """Analyse a main probe capture. ``topology`` ("auto" | "feedforward" | "feedback"): which static
    fit the returned model uses ("auto": the lower static RMSE, as before). The model of both
    topologies is always stored in ``result["model_by_topology"]`` (Revision 10)."""
    if topology not in ("auto", "feedforward", "feedback"):
        raise ValueError(f"topology must be auto, feedforward or feedback (got {topology!r})")
    cap = load_capture(probe_path, processed_path, manifest_path)
    settings, settings_file = _read_settings(processed_path, settings_path)
    # The detector type determines the reference domain for the static curve,
    # so measure it first (makeup does not affect the crest correlation).
    crest0 = _measure_crest(cap, 0.0)
    # "hybrid" is a classification label, not a model detector. The runtime
    # model has a peak and an RMS detector only, and anything that is not
    # clearly RMS is modelled as peak. Fit the static curve in the same domain
    # the model will use; otherwise a hybrid unit is fitted in the RMS domain
    # and then run with a peak detector, which over-compresses by about 3 dB.
    model_detector = "rms" if crest0.get("type") == "rms" else "peak"
    static = _measure_static(cap, detector=model_detector, topology=topology)
    makeup = float(static["makeup_db"])
    auto_makeup = float(static["best"].get("auto_makeup", 0.0))
    crest = _measure_crest(cap, makeup, auto_makeup)
    crest["model_type"] = model_detector
    # Auto-makeup is a static output-gain effect, not a gain-reduction
    # trajectory. It is removed from the *level* in the attack/release pass so
    # the reported GR is the gain-cell reduction, but it is not inverted inside
    # the one-pole fit. Units with a large auto_makeup (1176-style) otherwise
    # report a negative gain reduction on fast bursts.
    attack = _measure_attack(cap, makeup, auto_makeup)
    release = _measure_release(cap, makeup, auto_makeup)
    sc = _measure_sidechain(cap, makeup, auto_makeup)
    dist = _measure_distortion(cap, makeup)
    stereo = _measure_stereo(cap, makeup, auto_makeup)
    bypass = _measure_bypass(cap, bypass_path, makeup) if bypass_path else None

    best = static["best"]
    curve_info = _build_curve(static, best)
    static["curve"] = curve_info
    if bypass and bypass.get("output_stage", {}).get("applied"):
        output_fit = bypass["output_stage"]
    elif dist["output_stage"].get("applied"):
        output_fit = dist["output_stage"]
    else:
        output_fit = {"type": "none"}
    params = build_params(
        static_fit=best,
        detector_fit={**crest, "type": model_detector},
        attack=attack,
        release=release,
        sc_fit=sc["fit"],
        output_fit=output_fit,
        stereo_link=stereo["mode"],
        hysteresis_db=0.0,      # Revision 8: the staircase loop is only reported (below), never applied
        curve=curve_info["curve"],
    )
    params.apparent_hysteresis_db = float(static["hysteresis_db"])
    params.ratio_curve = curve_info.get("ratio_curve", [])
    # Revision 10: every topology-dependent part of the take analysis (static fit, curve, corrected GR,
    # the makeup-corrected attack / release / sidechain / stereo measurements) for BOTH topologies, so
    # the finalize can pick one (declared, or decided on the dynamics) without re-recording.
    by_topology = {params.topology: params.to_dict()}
    other = "feedback" if params.topology == "feedforward" else "feedforward"
    try:
        o_best = static[other]
        o_makeup = float(o_best["makeup_db"])
        o_auto = float(o_best.get("auto_makeup", 0.0))
        o_static = dict(static, best=o_best)
        o_curve = _build_curve(o_static, o_best)
        o_crest = _measure_crest(cap, o_makeup, o_auto)
        o_crest["model_type"] = model_detector
        o_params = build_params(
            static_fit=o_best, detector_fit={**o_crest, "type": model_detector},
            attack=_measure_attack(cap, o_makeup, o_auto), release=_measure_release(cap, o_makeup, o_auto),
            sc_fit=_measure_sidechain(cap, o_makeup, o_auto)["fit"], output_fit=output_fit,
            stereo_link=_measure_stereo(cap, o_makeup, o_auto)["mode"], hysteresis_db=0.0,
            curve=o_curve["curve"])
        o_params.apparent_hysteresis_db = float(static["hysteresis_db"])
        o_params.ratio_curve = o_curve.get("ratio_curve", [])
        by_topology[other] = o_params.to_dict()
        static["by_topology"][other]["curve"] = o_curve
    except Exception as exc:  # noqa: BLE001 - the primary analysis stays valid
        by_topology[other] = {"error": f"{type(exc).__name__}: {exc}"}
    static["by_topology"][params.topology]["curve"] = curve_info
    dynamics_fit = None
    if fit_dynamics:
        from .fit_dynamics import fit_dynamic_model
        dyn = fit_dynamic_model(cap, params)
        if dyn.get("applied"):
            params = dyn["params"]
        dynamics_fit = {k: v for k, v in dyn.items() if k != "params"}
    # The output stage is deliberately not applied unless the fit came from a
    # clearly below-threshold region. Keep the fingerprint in the report.
    validation = _validate_model(
        params, cap, max_seconds=validate_seconds,
        measurements={"attack": attack, "release": release},
    ) if validate else {"available": False}

    result = {
        "version": 1,
        "kind": "complens_analysis",
        "settings": settings,
        "settings_file": settings_file,
        "source": {
            "probe": str(probe_path),
            "processed": str(processed_path),
            "sample_rate": cap.sample_rate,
            "channels": cap.channels,
            "alignment": {
                "delay_samples": round(float(cap.alignment.delay_samples), 4),
                "delay_ms": round(float(cap.alignment.delay_samples) / cap.sample_rate * 1000.0, 4),
                "polarity": int(cap.alignment.polarity),
                "confidence": round(float(cap.alignment.confidence), 4),
            },
        },
        "static": static,
        "detector": crest,
        "attack": attack,
        "release": release,
        "sidechain": sc,
        "distortion": dist,
        "bypass": bypass,
        "stereo": stereo,
        "model": params.to_dict(),
        "model_by_topology": by_topology,
        "dynamics_fit": dynamics_fit,
        "validation": validation,
        "summary": {
            "topology": static["topology"],
            "detector": crest["type"],
            "threshold_db": best["threshold_db"],
            "ratio": best["ratio"],
            "ratio_effective": best.get("effective_ratio"),     # input to output (a feedback ratio acts in the loop)
            "knee_db": best["knee_db"],
            "attack_ms": attack["attack_ms"],
            "release_ms": release["release_ms"],
            "release_mode": release["mode"],
            "release_auto_ratio": release.get("auto_release_ratio"),
            "release_memory_ms": release.get("memory_ms", 0.0),
            "release_auto_depth": release.get("auto_depth", 0.0),
            "makeup_db": makeup,
            "sidechain_filter": sc["fit"].get("type"),
            "stereo_link": stereo["mode"],
            "output_stage": params.output_stage if params.output_stage != "none" else dist["output_stage"].get("type"),
            "amp_isolation": "bypass capture" if bypass else dist.get("amp_isolation"),
            "validation_gr_rmse_db": validation.get("gr_rmse_db"),
            "validation_quality": validation.get("quality"),
            "validation_seconds": validation.get("seconds"),
            "validation_attack_rmse_db": validation.get("segments", {}).get("attack", {}).get("gr_rmse_db"),
            "validation_release_rmse_db": validation.get("segments", {}).get("release", {}).get("gr_rmse_db"),
            "validation_release_shape_rmse_db": validation.get("segments", {}).get("release", {}).get("shape_rmse_db"),
            "validation_program_rmse_db": validation.get("segments", {}).get("program", {}).get("rmse_db"),
        },
    }
    if cap.markers is not None:
        result["markers"] = cap.markers
    return result


def save_analysis(result: dict[str, Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(result, indent=2), encoding="utf-8")


def load_analysis(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def model_from_analysis(result: dict[str, Any]) -> CompressorParams:
    return CompressorParams.from_dict(result["model"])


def model_for_topology(result: dict[str, Any], topology: str) -> Optional[CompressorParams]:
    """The take-analysis model of ``topology`` ("feedforward" | "feedback"), or None when the analysis
    has none (an older analysis, or the second fit failed)."""
    d = (result.get("model_by_topology") or {}).get(topology)
    if isinstance(d, dict) and "error" not in d and d:
        return CompressorParams.from_dict(d)
    m = result.get("model")
    if isinstance(m, dict) and m.get("topology") == topology:
        return CompressorParams.from_dict(m)
    return None


def revalidate_analysis(result: dict[str, Any],
                        probe_path: str | Path,
                        processed_path: str | Path,
                        manifest_path: Optional[str | Path] = None,
                        max_seconds: float = 0.0) -> dict[str, Any]:
    """Re-run model-vs-capture validation from a saved analysis.

    ``max_seconds <= 0`` validates the whole probe, including the release,
    sidechain and programme-noise sections. The measurement sections already
    stored in ``result`` are reused for the dynamic per-segment comparison.
    """
    cap = load_capture(probe_path, processed_path, manifest_path)
    params = model_from_analysis(result)
    return _validate_model(params, cap, max_seconds=max_seconds,
                           measurements=result)
