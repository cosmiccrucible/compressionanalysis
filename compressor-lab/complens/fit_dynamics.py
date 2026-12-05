"""Waveform-level fitting of the dynamic (attack/release) parameters.

The static fit and the release measurement are feature-based: they estimate a
time constant from an isolated burst. This stage closes the loop by simulating
the gain computer against the measured gain-reduction envelope of the same
capture and refining a small parameter set.

To keep it dependency-free and fast, the simulation runs at a control rate
(default 2 kHz) against a detector-level timeline extracted from the probe.
That is fine for the attack and release time constants of a compressor (the
shortest useful time constant is a fraction of a millisecond); it avoids a
full audio-rate Python loop inside the optimiser.

The optimiser is coordinate descent in log-time. It is deliberately
conservative: a candidate is applied only when it improves the envelope
objective, and the static threshold is not allowed to drift.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Optional

import numpy as np

from .audio import analytic_envelope, short_time_rms
from .model import CompressorParams, opto_coeffs, opto_ext, opto_step, target_gr


def _block_mean(x: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return np.asarray(x, dtype=np.float64)
    n = (x.size // factor) * factor
    if n == 0:
        return np.asarray(x, dtype=np.float64)
    return np.mean(x[:n].reshape(-1, factor), axis=1)


def _envelope_gr(env_i: np.ndarray, env_o: np.ndarray, makeup: float,
                 auto_makeup: float) -> np.ndarray:
    raw = 20.0 * np.log10(np.maximum(env_i, 1e-9) / np.maximum(env_o, 1e-9))
    denom = 1.0 - float(auto_makeup)
    if abs(denom) < 0.2:
        return raw + makeup
    return (raw + makeup) / denom


def _short_time_peak(x: np.ndarray, window: int) -> np.ndarray:
    window = max(1, int(window))
    n = (x.size // window) * window
    if n == 0:
        return np.abs(np.asarray(x, dtype=np.float64))
    p = np.max(np.abs(x[:n]).reshape(-1, window), axis=1)
    return np.repeat(p, window)[:x.size]


def extract_targets(cap, makeup: float = 0.0, auto_makeup: float = 0.0,
                    rate: float = 2000.0, detector: str = "peak",
                    include_program: bool = True) -> list[dict[str, Any]]:
    """Build control-rate detector and measured-GR timelines for fitting."""
    sr = cap.sample_rate
    factor = max(1, int(round(sr / max(rate, 100.0))))
    rate_eff = sr / factor
    targets: list[dict[str, Any]] = []

    def add(kind: str, a0: int, a1: int, burst_ms: Optional[int] = None) -> None:
        a0 = max(0, a0)
        a1 = min(cap.probe.shape[0], cap.processed.shape[0], a1)
        if a1 - a0 < factor * 8:
            return
        x = cap.probe[a0:a1, 0]
        y = cap.processed[a0:a1, 0]
        env_i = analytic_envelope(x)
        env_o = analytic_envelope(y)
        gr = _envelope_gr(env_i, env_o, makeup, auto_makeup)
        win = max(8, int(0.002 * sr))
        if detector == "rms":
            level = 20.0 * np.log10(np.maximum(short_time_rms(x, win), 1e-9))
        else:
            level = 20.0 * np.log10(np.maximum(_short_time_peak(x, win), 1e-9))
        gr_ds = _block_mean(gr, factor)
        level_ds = _block_mean(level, factor)
        n = min(gr_ds.size, level_ds.size)
        if n < 8:
            return
        targets.append({
            "kind": kind,
            "burst_ms": burst_ms,
            "level_db": level_ds[:n].tolist(),
            "gr_db": gr_ds[:n].tolist(),
            "rate": rate_eff,
        })

    for s in cap.manifest["segments"]:
        if s["kind"] == "attack_burst":
            a0 = int(round((s["start"] - 0.01) * sr))
            a1 = int(round((s["start"] + s["duration"] + 0.01) * sr))
            add("attack", a0, a1, s.get("duration_ms"))
    bursts = [s for s in cap.manifest["segments"] if s["kind"] == "release_burst"]
    tails = [s for s in cap.manifest["segments"] if s["kind"] == "release_tail"]
    for b, tl in zip(bursts, tails):
        a0 = int(round((b["start"] - 0.02) * sr))
        a1 = int(round((tl["start"] + tl["duration"]) * sr))
        add("release", a0, a1, b.get("duration_ms"))
    if include_program:
        for s in cap.manifest["segments"]:
            if s["kind"] == "program_noise":
                a0 = int(round(s["start"] * sr))
                a1 = int(round((s["start"] + s["duration"]) * sr))
                add("program", a0, a1)
    return targets


def simulate_dynamics(levels_db: list[float], p: CompressorParams,
                      rate: float, level_offset_db: float = 0.0) -> np.ndarray:
    """Run the gain-smoothing state machine at a fixed control rate.

    ``level_offset_db`` is added to every level before the detector (used to
    mimic the audio-rate detector's reading of a steady sine, see
    ``model.sine_detector_offset_db``). In ``opto`` mode the branch recursion of
    the audio-rate model is evaluated with coefficients for ``rate`` (hold,
    release_ms and release_lin_db_s are ignored).

    Feedback (``p.topology == "feedback"`` or ``p.sidechain_source == "output"``, the test of
    ``model.UniversalCompressor``): a closed loop at control rate. The detector reads the gain-cell
    output, i.e. the input level minus the previous control step's GR (``model.py`` feeds back
    ``dry * 10 ** (-ge / 20)``, the signal after the gain cell and before makeup and the output
    stage, delayed by one sample = one control step here). Every release mode, opto included,
    runs inside the loop. Feed-forward is unchanged.

    Known limit: on a steep curve (slope >~ 1) with a fast attack the control-rate loop differs from the
    audio-rate model by 0.4-0.8 dB RMS (tests/test_topology.py ``audio_vs_control``). Sub-stepping the
    loop (1, 2, 4, 8, 16 steps per control step, tried in Revision 10) does not remove it: the RMS
    converges to 0.50 / 0.81 dB (attack 1 / 3 ms, slope 3), so it is not the loop discretisation but the
    audio-rate model's own ripple and one-sample delay, and the validation of a feedback fit therefore
    uses the audio-rate model (``opto_fit.closed_loop_validation``).
    """
    n = len(levels_db)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    dt = 1.0 / max(rate, 1.0)
    attack = max(float(p.attack_ms) * 0.001, 1e-7)
    a = math.exp(-dt / attack)
    rel = math.exp(-dt / max(float(p.release_ms) * 0.001, 1e-7))
    rel_lin = max(0.0, float(p.release_lin_db_s)) * dt   # dB per control step (single mode)
    af = math.exp(-dt / max(float(p.release_fast_ms) * 0.001, 1e-7))
    aslow = math.exp(-dt / max(float(p.release_slow_ms) * 0.001, 1e-7))
    am = math.exp(-dt / max(float(p.release_memory_ms) * 0.001, 1e-7))
    rms_alpha = math.exp(-dt / max(float(p.rms_window_ms) * 0.001, 1e-6))
    peak_rel = math.exp(-dt / max(float(p.detector_release_ms) * 0.001, 1e-6))
    is_rms = p.detector == "rms"
    det_state = 0.0
    depth = float(np.clip(p.release_auto_depth, 0.0, 1.0))
    curve = max(float(p.release_auto_curve), 0.05)
    frac = float(np.clip(p.release_fast_fraction, 0.0, 1.0))
    mode = p.release_mode
    gr = fast = slow = mem = 0.0
    opto = mode == "opto"
    feedback = p.topology == "feedback" or p.sidechain_source == "output"
    prev_gr = 0.0
    if opto:
        ow, oac, oar, otr0, odose, owref = opto_coeffs(p, rate)
        oext = opto_ext(p, rate)
        omax = p.opto_combine == "max"
        olin = max(0.0, float(p.opto_lin_db_s)) / rate
        oy = [0.0] * len(ow)
    for i, lv in enumerate(levels_db):
        if feedback:
            lin = 10.0 ** ((float(lv) + level_offset_db - prev_gr) * 0.05)
        else:
            lin = 10.0 ** ((float(lv) + level_offset_db) * 0.05)
        if is_rms:
            det_state = rms_alpha * det_state + (1.0 - rms_alpha) * lin * lin
            det = math.sqrt(max(det_state, 0.0))
        else:
            det = lin if lin >= det_state else peak_rel * det_state + (1.0 - peak_rel) * lin
            det_state = det
        tgt = target_gr(20.0 * math.log10(det) if det > 1e-9 else -180.0, p)
        if opto:
            gr = opto_step(oy, tgt, ow, oac, oar, otr0, odose, owref, oext, omax, olin)
        elif mode == "auto" and p.release_fast_ms > 0 and p.release_slow_ms > 0:
            if tgt > gr:
                fast = a * fast + (1.0 - a) * tgt
                slow = a * slow + (1.0 - a) * tgt
            else:
                fast = af * fast + (1.0 - af) * tgt
                slow = aslow * slow + (1.0 - aslow) * tgt
            if gr >= mem:
                mem = gr
            else:
                mem = am * mem + (1.0 - am) * gr
            w = float(np.clip(depth * (min(max(mem, 0.0), 24.0) / 12.0) ** curve, 0.0, 1.0))
            gr = (1.0 - w) * fast + w * slow
        elif mode == "dual" and p.release_fast_ms > 0 and p.release_slow_ms > 0:
            if tgt > gr:
                fast = a * fast + (1.0 - a) * (tgt * frac)
                slow = a * slow + (1.0 - a) * (tgt * (1.0 - frac))
            else:
                fast = af * fast + (1.0 - af) * (tgt * frac)
                slow = aslow * slow + (1.0 - aslow) * (tgt * (1.0 - frac))
            gr = fast + slow
        else:
            if tgt > gr:
                gr = a * gr + (1.0 - a) * tgt
            else:
                gr = rel * gr + (1.0 - rel) * tgt
                if rel_lin > 0.0:
                    gr -= rel_lin
                    if gr < tgt:
                        gr = tgt
        out[i] = gr
        prev_gr = gr
    return out


def _objective(params: CompressorParams, targets: list[dict[str, Any]],
               skip_first_ms: float = 1.0) -> float:
    if not targets:
        return 99.0
    errs = []
    for t in targets:
        rate = float(t["rate"])
        pred = simulate_dynamics(t["level_db"], params, rate)
        meas = np.asarray(t["gr_db"], dtype=np.float64)
        n = min(pred.size, meas.size)
        if n < 8:
            continue
        skip = int(skip_first_ms * 0.001 * rate)
        a = min(skip, n // 4)
        errs.append(float(np.sqrt(np.mean((pred[a:n] - meas[a:n]) ** 2))))
    return float(np.mean(errs)) if errs else 99.0


_BOUNDS = {
    "attack_ms": (0.01, 1000.0),
    "release_ms": (1.0, 20000.0),
    "release_lin_db_s": (0.0, 2000.0),
    "release_fast_ms": (1.0, 20000.0),
    "release_slow_ms": (1.0, 30000.0),
    "release_memory_ms": (1.0, 30000.0),
    "rms_window_ms": (0.2, 60.0),
    "detector_release_ms": (0.1, 60.0),
}


def _search_time(params: CompressorParams, field: str, targets: list[dict[str, Any]],
                 best: float, step: float) -> tuple[float, float]:
    current = float(getattr(params, field))
    if current <= 0.0:
        return current, best
    lo, hi = _BOUNDS.get(field, (1e-6, 1e9))
    if field == "release_ms" and params.release_lin_db_s > 0.0:
        hi = 1.0e6      # tau -> large is the linear-in-dB limit of the combined law

    def trial(factor: float) -> tuple[float, float]:
        candidate = min(max(current * factor, lo), hi)
        if abs(candidate - current) < 1e-12:
            return best, current
        setattr(params, field, candidate)
        err = _objective(params, targets)
        setattr(params, field, current)
        return err, candidate

    err, candidate = trial(math.exp(step))
    if err < best:
        setattr(params, field, candidate)
        return candidate, err
    err, candidate = trial(math.exp(-step))
    if err < best:
        setattr(params, field, candidate)
        return candidate, err
    return current, best


def _static_guard_data(cap, makeup: float, auto_makeup: float,
                       detector: str, rate: float = 2000.0) -> dict[str, Any]:
    """Build a control-rate staircase used to guard the static behaviour.

    A dynamics fit must not make the release so slow that it fails to settle
    between static steps. This sequence reproduces the up-staircase (steps and
    the gaps between them) so the optimiser can be rejected when it worsens it.
    """
    sr = cap.sample_rate
    factor = max(1, int(round(sr / max(rate, 100.0))))
    rate_eff = sr / factor
    win = max(8, int(0.002 * sr))
    levels: list[float] = []
    marks: list[tuple[int, float]] = []
    in_static = False
    for s in cap.manifest["segments"]:
        if s["kind"] == "static_step" and s.get("direction") == "up":
            a0 = int(round(s["start"] * sr))
            a1 = int(round((s["start"] + s["duration"]) * sr))
            a1 = min(a1, cap.probe.shape[0], cap.processed.shape[0])
            if a1 - a0 < factor * 8:
                continue
            x = cap.probe[a0:a1, 0]
            y = cap.processed[a0:a1, 0]
            n = min(x.size, y.size)
            tail = slice(int(n * 0.65), n)
            if detector == "rms":
                lev = 20.0 * math.log10(max(float(np.sqrt(np.mean(x[tail] ** 2))), 1e-9))
            else:
                lev = 20.0 * math.log10(max(float(np.max(np.abs(x[tail]))), 1e-9))
            env_i = analytic_envelope(x)
            env_o = analytic_envelope(y)
            gr = _envelope_gr(env_i, env_o, makeup, auto_makeup)
            gr_tail = float(np.median(gr[tail]))
            reps = max(1, (a1 - a0) // factor)
            levels.extend([float(lev)] * reps)
            marks.append((len(levels) - 1, gr_tail))
            in_static = True
        elif in_static and s["kind"] == "gap":
            n = int(round(s["duration"] * sr / factor))
            levels.extend([-180.0] * max(1, n))
        elif s["kind"] not in ("gap", "static_step"):
            # The guard covers the up-staircase only. Stop at the first
            # non-static segment so later gaps do not lengthen the timeline.
            in_static = False
        elif s["kind"] == "static_step" and s.get("direction") != "up":
            in_static = False
    return {"levels": levels, "marks": marks, "rate": rate_eff}


def _static_objective(params: CompressorParams, data: dict[str, Any]) -> float:
    if not data["marks"]:
        return 0.0
    pred = simulate_dynamics(data["levels"], params, float(data["rate"]))
    errs = [abs(float(pred[i]) - gr) for i, gr in data["marks"]]
    return float(np.sqrt(np.mean(np.square(errs)))) if errs else 0.0


def fit_dynamic_model(cap, params: CompressorParams,
                      rate: float = 2000.0,
                      max_rounds: int = 3) -> dict[str, Any]:
    """Refine attack/release parameters against the measured GR envelopes.

    ``cap`` is a :class:`complens.analysis.LoadedCapture`. The returned dict
    contains the improved parameter object and the before/after objective.
    """
    p = copy.deepcopy(params)
    targets = extract_targets(cap, makeup=float(params.makeup_db),
                              auto_makeup=float(params.auto_makeup),
                              rate=rate, detector=params.detector)
    if len(targets) < 2:
        return {"applied": False, "reason": "no dynamic targets", "params": p,
                "objective_before": None, "objective_after": None}
    guard = _static_guard_data(cap, makeup=float(params.makeup_db),
                               auto_makeup=float(params.auto_makeup),
                               detector=params.detector, rate=rate)
    static_before = _static_objective(p, guard)
    before = _objective(p, targets)
    best = before
    # Only refine parameters the measurement can actually resolve. A very
    # fast attack (FET) is below the control-rate resolution of this stage.
    fields = ["attack_ms", "release_ms"]
    if p.release_lin_db_s > 0.0 and p.release_mode in ("single", "program"):
        fields.append("release_lin_db_s")
    if p.release_mode in ("dual", "auto") and p.release_fast_ms > 0 and p.release_slow_ms > 0:
        fields = ["attack_ms", "release_fast_ms", "release_slow_ms"]
        if p.release_mode == "auto":
            fields.append("release_memory_ms")
    # Detector ballistics are part of the attack shape. A very fast FET attack
    # is dominated by the RMS window or the peak-release time, not by the gain
    # smoother, so refine those too.
    fields.append("rms_window_ms" if p.detector == "rms" else "detector_release_ms")
    for round_index in range(max_rounds):
        step = (0.30, 0.15, 0.07)[min(round_index, 2)]
        improved = False
        for field in fields:
            value, best_new = _search_time(p, field, targets, best, step)
            if best_new < best - 1e-9:
                setattr(p, field, value)
                best = best_new
                improved = True
        if not improved:
            break
    applied = best < before * 0.97
    static_after = _static_objective(p, guard)
    # Reject a fit that buys dynamic accuracy by making the static staircase
    # carry over from step to step.
    if applied and static_after > static_before + 0.15:
        applied = False
        reason = "static staircase regression"
    else:
        reason = "" if applied else "no dynamic improvement"
    return {
        "applied": bool(applied),
        "reason": reason,
        "objective_before": round(before, 6),
        "objective_after": round(best, 6),
        "improvement": round((before - best) / max(before, 1e-9), 4),
        "static_before_db": round(static_before, 4),
        "static_after_db": round(static_after, 4),
        "targets": len(targets),
        "rate_hz": rate,
        "params": p,
    }
