"""Dependency-free fitting routines for the analyser."""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional

import numpy as np

from .audio import EPS, db_to_lin
from .model import CompressorParams, soft_knee_gr


# ---------------------------------------------------------------------------
# generic helpers
# ---------------------------------------------------------------------------

def rmse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size == 0:
        return 0.0
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _as_arrays(x: Iterable[float], y: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    xa = np.asarray(list(x), dtype=np.float64)
    ya = np.asarray(list(y), dtype=np.float64)
    ok = np.isfinite(xa) & np.isfinite(ya)
    return xa[ok], ya[ok]


def interp_table(x: np.ndarray, y: np.ndarray, points: int = 33,
                 x_min: Optional[float] = None, x_max: Optional[float] = None) -> list[list[float]]:
    """Build a monotone-x piecewise linear table from noisy samples."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size == 0:
        return []
    order = np.argsort(x)
    x, y = x[order], y[order]
    if x_min is None:
        x_min = float(x[0])
    if x_max is None:
        x_max = float(x[-1])
    if x_max <= x_min:
        return [[float(x_min), float(np.median(y))]]
    xs = np.linspace(x_min, x_max, points)
    # Average duplicates by binning into a fine grid first.
    bins = np.linspace(x_min, x_max, max(points * 4, 8))
    idx = np.digitize(x, bins) - 1
    bx, by = [], []
    for i in range(len(bins) - 1):
        m = idx == i
        if np.any(m):
            bx.append(0.5 * (bins[i] + bins[i + 1]))
            by.append(float(np.median(y[m])))
    if len(bx) < 2:
        return [[float(xs[0]), float(np.median(y))], [float(xs[-1]), float(np.median(y))]]
    ys = np.interp(xs, np.asarray(bx), np.asarray(by))
    # Enforce non-decreasing gain reduction.
    ys = np.maximum.accumulate(np.maximum(ys, 0.0))
    return [[float(a), float(b)] for a, b in zip(xs, ys)]


# ---------------------------------------------------------------------------
# static curve
# ---------------------------------------------------------------------------

def _predict_static(x: np.ndarray, topology: str, threshold: float, ratio: float,
                    knee: float, makeup: float, shape: str = "quadratic",
                    auto_makeup: float = 0.0) -> np.ndarray:
    # auto_makeup is the dB of added output gain per dB of gain reduction.
    # k = 0 is the normal fixed-makeup compressor. k > 1 lets the output rise
    # with reduction, which is what an 1176-style auto-makeup stage does.
    if topology == "feedback":
        u = np.asarray(x, dtype=np.float64).copy()
        for _ in range(40):
            gr = np.array([soft_knee_gr(float(v - threshold), ratio, knee, shape) for v in u])
            u_new = np.asarray(x, dtype=np.float64) - gr
            if np.max(np.abs(u_new - u)) < 1e-7:
                u = u_new
                break
            u = 0.5 * u + 0.5 * u_new
        gr = np.array([soft_knee_gr(float(v - threshold), ratio, knee, shape) for v in u])
        return u + makeup + auto_makeup * gr
    gr = np.array([soft_knee_gr(float(v - threshold), ratio, knee, shape) for v in x])
    return np.asarray(x, dtype=np.float64) - gr + makeup + auto_makeup * gr


def fit_static_curve(x: Iterable[float], y: Iterable[float],
                     topology: str = "feedforward") -> dict[str, Any]:
    """Fit threshold / ratio / knee / makeup for FF or FB topology.

    x and y are steady-state input and output levels in dBFS. The fit uses a
    coarse grid followed by local refinement. Both topologies are normally
    fitted and the lower error wins.
    """
    xa, ya = _as_arrays(x, y)
    if xa.size < 3:
        return {
            "topology": topology, "threshold_db": -20.0, "ratio": 4.0,
            "knee_db": 0.0, "makeup_db": 0.0, "rmse_db": 99.0,
            "points": int(xa.size),
        }

    # Makeup is the output-minus-input offset on the low-level plateau. Find
    # the longest quiet prefix whose offset is stable; this prevents a
    # compressor with a large fixed output trim from trading makeup against
    # ratio and producing a meaningless static fit.
    order = np.argsort(xa)
    xs = xa[order]
    ds = (ya - xa)[order]
    best_prefix = 3
    for k in range(4, len(xs) + 1):
        if np.std(ds[:k]) < 0.55:
            best_prefix = k
        else:
            break
    g0_med = float(np.median(ds[:best_prefix])) if len(ds) >= 3 else float(np.median(ya - xa))
    t_lo, t_hi = float(np.min(xa) - 8.0), float(np.max(xa) + 2.0)
    best: Optional[dict[str, Any]] = None

    thresholds = np.arange(t_lo, t_hi + 0.001, 2.0)
    ratios = np.array([1.1, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 30.0, 60.0])
    knees = np.array([0.0, 2.0, 4.0, 6.0, 9.0, 12.0, 18.0, 24.0, 36.0])
    # Use the plateau directly. A free makeup term is not identifiable from a
    # static curve alone and will happily absorb a ratio error.
    g0s = np.array([g0_med])

    def grid(auto_values: tuple[float, ...]) -> Optional[dict[str, Any]]:
        found: Optional[dict[str, Any]] = None
        for auto in auto_values:
            for T in thresholds:
                for R in ratios:
                    for W in knees:
                        for g0 in g0s:
                            pred = _predict_static(xa, topology, float(T), float(R), float(W),
                                                   float(g0), auto_makeup=auto)
                            err = rmse(pred, ya)
                            if found is None or err < found["rmse_db"]:
                                found = {"threshold_db": float(T), "ratio": float(R),
                                         "knee_db": float(W), "makeup_db": float(g0),
                                         "auto_makeup": float(auto), "rmse_db": float(err)}
        return found

    best = grid((0.0,))
    # Auto-makeup is only identifiable when the output-minus-input offset
    # actually changes with level, and only worth invoking when the ordinary
    # fixed-makeup fit is poor. Otherwise it can absorb a topology mismatch.
    if best is not None and best["rmse_db"] > 0.5 and float(np.ptp(ya - xa)) > 2.0:
        candidate = grid((0.5, 1.0, 1.5, 2.0))
        if candidate is not None and candidate["rmse_db"] < best["rmse_db"]:
            best = candidate
    assert best is not None

    # Coordinate refinement around the coarse winner.
    T, R, W, g0 = (best["threshold_db"], best["ratio"], best["knee_db"], best["makeup_db"])
    auto = float(best.get("auto_makeup", 0.0))
    # Keep makeup on the low-level plateau. If it is allowed to move freely,
    # a compressor with a fixed output trim can trade makeup against ratio and
    # produce a fit that looks plausible but has the wrong threshold.
    for step_T, step_R, step_W, step_A in ((0.5, 0.2, 1.0, 0.25), (0.2, 0.05, 0.5, 0.1)):
        improved = True
        rounds = 0
        while improved and rounds < 40:
            rounds += 1
            improved = False
            base = rmse(_predict_static(xa, topology, T, R, W, g0, auto_makeup=auto), ya)
            for dT in (-step_T, 0.0, step_T):
                for dR in (-step_R, 0.0, step_R):
                    for dW in (-step_W, 0.0, step_W):
                        for dA in (-step_A, 0.0, step_A):
                            if dT == dR == dW == dA == 0.0:
                                continue
                            rr = max(1.02, R + dR)
                            ww = max(0.0, W + dW)
                            aa = float(np.clip(auto + dA, -1.0, 3.0))
                            e = rmse(_predict_static(xa, topology, T + dT, rr, ww, g0,
                                                     auto_makeup=aa), ya)
                            if e < base - 1e-6:
                                T, R, W, auto = T + dT, rr, ww, aa
                                base = e
                                improved = True

    pred = _predict_static(xa, topology, T, R, W, g0, auto_makeup=auto)
    # A hard-knee residual comparison tells us whether the knee is real.
    pred_hard = _predict_static(xa, topology, T, R, 0.0, g0, auto_makeup=auto)
    knee_gain = rmse(pred_hard, ya) - rmse(pred, ya)
    return {
        "topology": topology,
        "threshold_db": round(float(T), 4),
        "ratio": round(float(R), 4),
        "knee_db": round(float(W), 4),
        "makeup_db": round(float(g0), 4),
        "auto_makeup": round(float(auto), 4),
        "rmse_db": round(float(rmse(pred, ya)), 5),
        "max_error_db": round(float(np.max(np.abs(pred - ya))), 5),
        "knee_improvement_db": round(float(knee_gain), 5),
        "points": int(xa.size),
        "fit": [[float(a), float(b)] for a, b in zip(xa, pred)],
        "effective_ratio": effective_ratio_of(topology, T, R, W, g0, auto, float(np.min(xa)), float(np.max(xa))),
    }


def effective_ratio_of(topology: str, threshold: float, ratio: float, knee: float, makeup: float,
                       auto_makeup: float, x_lo: float, x_hi: float) -> Optional[float]:
    """Input-to-output ratio of a fitted static curve above its knee, over the measured input range.

    For a feed-forward curve without auto-makeup this is the fitted ratio. A feedback gain computer's
    ratio acts on the output inside the loop, so the curve's own slope is much shallower (at most 2:1
    for a plain loop): this is the ratio a listener hears. Returns None when the measured range has no
    compression past the knee (the slope is taken over the last 18 dB, at most, past the knee).
    """
    if not (x_hi > x_lo) or ratio <= 1.0:
        return None
    xs = np.linspace(x_lo, x_hi, 241)
    ys = _predict_static(xs, topology, threshold, ratio, knee, makeup, auto_makeup=auto_makeup)
    slope = np.gradient(ys, xs)
    top = float(slope[-1])
    if not top < 0.98:
        return None
    # past the knee: from where the local slope has settled within 2 % of its value at the top
    settled = np.abs(slope - top) <= 0.02 * max(abs(top), 0.05)
    i0 = len(xs) - 1
    while i0 > 0 and settled[i0 - 1]:
        i0 -= 1
    i0 = max(i0, int(np.searchsorted(xs, x_hi - 18.0)))
    if xs[-1] - xs[i0] < 1.0:
        return None
    s = float((ys[-1] - ys[i0]) / (xs[-1] - xs[i0]))
    if s <= 1e-6:
        return 1000.0
    return round(1.0 / s, 4)


def effective_ratio(fit: dict[str, Any]) -> Optional[float]:
    """effective_ratio of a fit_static_curve result (also for results saved before it was recorded)."""
    if fit.get("effective_ratio") is not None:
        return float(fit["effective_ratio"])
    pts = fit.get("fit") or []
    if not pts or fit.get("ratio") is None:
        return None
    xs = [float(p[0]) for p in pts]
    return effective_ratio_of(str(fit.get("topology", "feedforward")), float(fit["threshold_db"]),
                              float(fit["ratio"]), float(fit.get("knee_db", 0.0)),
                              float(fit.get("makeup_db", 0.0)), float(fit.get("auto_makeup", 0.0)),
                              min(xs), max(xs))


def local_ratio(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    order = np.argsort(x)
    x, y = x[order], y[order]
    # Duplicate levels are common when the coarse staircase and the fine knee
    # scan overlap. Average them so np.gradient never sees dx = 0.
    ux, uy = [], []
    for xv, yv in zip(x, y):
        if ux and abs(xv - ux[-1]) < 1e-9:
            uy[-1] = 0.5 * (uy[-1] + yv)
        else:
            ux.append(float(xv))
            uy.append(float(yv))
    x = np.asarray(ux)
    y = np.asarray(uy)
    if x.size < 3:
        return x, np.full_like(x, np.nan)
    dy = np.gradient(y, x)
    # Above threshold, dy/dx = 1/R. Clamp to a sensible range.
    r = 1.0 / np.maximum(1.0 - dy, 1e-4)
    r = np.clip(r, 1.0, 100.0)
    return x, r


# ---------------------------------------------------------------------------
# local-ratio gain law (WP3)
# ---------------------------------------------------------------------------

def gr_from_ratio_curve(points: list[list[float]], over: np.ndarray,
                        base_gr: float = 0.0) -> np.ndarray:
    """Integrate dGR/dover = 1 - 1/R(over) over a monotone ratio table."""
    over = np.asarray(over, dtype=np.float64)
    if not points:
        return np.zeros_like(over)
    xs = np.asarray([float(p[0]) for p in points], dtype=np.float64)
    rs = np.asarray([max(1.0001, float(p[1])) for p in points], dtype=np.float64)
    # Slopes at the knots, then trapezoidal integration from the first knot.
    slopes = 1.0 - 1.0 / rs
    gr = np.zeros_like(xs)
    gr[0] = float(base_gr)
    for i in range(1, xs.size):
        gr[i] = gr[i - 1] + 0.5 * (slopes[i] + slopes[i - 1]) * (xs[i] - xs[i - 1])
    out = np.interp(over, xs, gr, left=gr[0], right=gr[-1])
    # Below the first knot the curve is flat; above the last knot the final
    # slope continues linearly so the model keeps compressing above the
    # loudest measured tone.
    above = over > xs[-1]
    if np.any(above):
        out[above] = gr[-1] + slopes[-1] * (over[above] - xs[-1])
    return np.maximum(out, 0.0)


def fit_ratio_curve(x: Iterable[float], gr: Iterable[float],
                    points: int = 25) -> dict[str, Any]:
    """Fit a smooth monotone local-ratio curve and integrate it to GR.

    The measured ``over -> GR`` table is differentiated to a local ratio
    ``R(over) = 1 / (1 - dGR/dover)``. The ratio is made non-decreasing (a soft
    knee has local ratio rising from 1 towards the asymptotic ratio) and
    lightly smoothed, then integrated back to a GR curve. The integrated curve
    is a *validated alternative*, not a replacement: the caller keeps whichever
    curve reproduces the measurement with lower error.
    """
    xa, ya = _as_arrays(x, gr)
    if xa.size < 4:
        return {"points": [], "gr": [], "rmse_db": 99.0, "usable": False}
    order = np.argsort(xa)
    xa, ya = xa[order], ya[order]
    # Work on an even grid so one noisy point cannot dominate the derivative.
    xs = np.linspace(float(xa[0]), float(xa[-1]), max(8, int(points)))
    ys = np.interp(xs, xa, ya)
    ys = np.maximum.accumulate(np.maximum(ys, 0.0))
    dx = np.diff(xs)
    dy = np.diff(ys)
    # Local slope at the midpoints, then ratio.
    slopes = dy / np.maximum(dx, 1e-9)
    ratios = 1.0 / np.maximum(1.0 - slopes, 1e-4)
    ratios = np.clip(ratios, 1.0, 60.0)
    # A local ratio below 1 is non-physical; enforce a monotone rise with a
    # short median filter to reject single-step measurement noise.
    if ratios.size >= 3:
        padded = np.concatenate([ratios[:1], ratios, ratios[-1:]])
        ratios = np.array([np.median(padded[i:i + 3]) for i in range(ratios.size)])
    ratios = np.maximum.accumulate(np.maximum(ratios, 1.0))
    mid = 0.5 * (xs[:-1] + xs[1:])
    knot_x = np.concatenate([[xs[0]], mid, [xs[-1]]])
    knot_r = np.concatenate([[1.0], ratios, [ratios[-1]]])
    gr_curve = gr_from_ratio_curve(
        [[float(a), float(b)] for a, b in zip(knot_x, knot_r)], xs, base_gr=float(ys[0]))
    err = rmse(gr_curve, ys)
    return {
        "points": [[round(float(a), 6), round(float(b), 6)]
                   for a, b in zip(knot_x, knot_r)],
        "gr": [[round(float(a), 6), round(float(b), 6)]
               for a, b in zip(xs, gr_curve)],
        "rmse_db": round(float(err), 6),
        "max_ratio": round(float(np.max(knot_r)), 4),
        "min_ratio": round(float(np.min(knot_r)), 4),
        "usable": bool(xs.size >= 4),
    }


# ---------------------------------------------------------------------------
# exponential recovery
# ---------------------------------------------------------------------------

def fit_multiexp(t: Iterable[float], y: Iterable[float], max_terms: int = 2,
                 min_tau_s: float = 0.002, max_tau_s: float = 20.0) -> dict[str, Any]:
    """Fit y(t) = sum a_i exp(-t/tau_i), with a_i >= 0.

    Uses a coarse tau grid and linear least squares for the amplitudes. This is
    robust enough for release curves without scipy.
    """
    ta = np.asarray(list(t), dtype=np.float64)
    ya = np.asarray(list(y), dtype=np.float64)
    ok = np.isfinite(ta) & np.isfinite(ya)
    ta, ya = ta[ok], ya[ok]
    if ta.size < 8:
        return {"taus_ms": [], "amplitudes_db": [], "rmse_db": 99.0}
    order = np.argsort(ta)
    ta, ya = ta[order], ya[order]
    # Normalise time to start at zero and amplitude to a positive decay.
    ta = ta - ta[0]
    base = float(np.median(ya[-max(3, ta.size // 10):]))
    sig = ya - base
    if sig[0] < 0:
        sig = -sig
    # Ignore samples that are already at the baseline.
    m = sig > max(1e-4, 0.01 * sig.max())
    ta, sig = ta[m], sig[m]
    if ta.size < 8:
        return {"taus_ms": [], "amplitudes_db": [], "rmse_db": 99.0}

    taus = np.geomspace(min_tau_s, max_tau_s, 56)
    best = None
    for tau in taus:
        e = np.exp(-ta / tau)
        denom = float(np.dot(e, e))
        if denom < EPS:
            continue
        a = max(0.0, float(np.dot(sig, e) / denom))
        pred = a * e
        err = rmse(pred, sig)
        if best is None or err < best[0]:
            best = (err, [float(tau)], [a])
    if best is None:
        return {"taus_ms": [], "amplitudes_db": [], "rmse_db": 99.0}

    if max_terms >= 2:
        # Matching pursuit: add a second term that explains the residual.
        e1 = np.exp(-ta / best[1][0]) * best[2][0]
        resid = sig - e1
        best2 = None
        for tau in taus:
            e = np.exp(-ta / tau)
            denom = float(np.dot(e, e))
            if denom < EPS:
                continue
            a = max(0.0, float(np.dot(resid, e) / denom))
            pred = e1 + a * e
            # Refit both amplitudes for the chosen pair.
            A = np.stack([np.exp(-ta / best[1][0]), e], axis=1)
            coef, *_ = np.linalg.lstsq(A, sig, rcond=None)
            coef = np.maximum(coef, 0.0)
            pred = A @ coef
            err = rmse(pred, sig)
            if best2 is None or err < best2[0]:
                best2 = (err, [float(best[1][0]), float(tau)], [float(coef[0]), float(coef[1])])
        if best2 is not None:
            t0, t1 = best2[1]
            ratio_tau = max(t0, t1) / max(min(t0, t1), EPS)
            a0, a1 = best2[2]
            significant = min(a0, a1) > 0.2 * max(a0, a1)
            # Two nearly identical time constants are just a noisy single
            # exponential, not evidence of program dependence.
            if ratio_tau > 1.6 and significant and best2[0] < best[0] * 0.90:
                best = best2

    err, taus_out, amps = best
    total = sum(amps)
    if total > EPS:
        amps = [a / total * float(sig[0]) for a in amps]
    return {
        "taus_ms": [round(t * 1000.0, 4) for t in taus_out],
        "amplitudes_db": [round(a, 5) for a in amps],
        "rmse_db": round(float(err), 6),
        "baseline_db": round(base, 5),
    }


# ---------------------------------------------------------------------------
# auto / programme-dependent release (WP2)
# ---------------------------------------------------------------------------

def _simulate_release(t: np.ndarray, gr0: float, fast_ms: float, slow_ms: float,
                      depth: float, memory_ms: float, curve: float) -> np.ndarray:
    """Release of a two-state auto model toward a zero target."""
    if t.size == 0:
        return np.zeros(0)
    dt = float(np.median(np.diff(t))) if t.size > 1 else 0.0
    if dt <= 0.0:
        return np.full_like(t, gr0)
    af = math.exp(-dt / max(fast_ms * 0.001, 1e-6))
    aslow = math.exp(-dt / max(slow_ms * 0.001, 1e-6))
    am = math.exp(-dt / max(memory_ms * 0.001, 1e-6))
    fast = gr0
    slow = gr0
    mem = gr0
    gr = gr0
    out = np.empty_like(t)
    for i in range(t.size):
        fast *= af
        slow *= aslow
        if gr >= mem:
            mem = gr
        else:
            mem = am * mem + (1.0 - am) * gr
        w = depth * (min(max(mem, 0.0), 24.0) / 12.0) ** curve
        w = min(max(w, 0.0), 1.0)
        gr = (1.0 - w) * fast + w * slow
        out[i] = gr
    return out


def fit_auto_release(curves: list[dict[str, Any]],
                     fast_grid: Optional[list[float]] = None,
                     slow_grid: Optional[list[float]] = None,
                     depth_grid: Optional[list[float]] = None,
                     memory_grid: Optional[list[float]] = None,
                     curve_grid: Optional[list[float]] = None) -> dict[str, Any]:
    """Fit the auto-release state model to a matrix of measured decay curves.

    Each curve is a tail that starts at a known gain reduction and decays
    toward zero while the probe is at a low level. Fitting the whole matrix
    (short and long bursts together) is what makes the memory state
    identifiable: one burst alone can always be explained by a single
    exponential.
    """
    rows = []
    for c in curves:
        t = np.asarray(c.get("t_s", []), dtype=np.float64)
        g = np.asarray(c.get("gr_db", []), dtype=np.float64)
        ok = np.isfinite(t) & np.isfinite(g) & (t >= 0.0)
        if ok.sum() >= 8:
            rows.append((t[ok], g[ok], int(c.get("burst_ms", 0))))
    if not rows:
        return {"mode": "auto", "usable": False, "rmse_db": 99.0}
    fast_grid = fast_grid or [80.0, 150.0, 250.0, 400.0, 600.0]
    slow_grid = slow_grid or [400.0, 700.0, 1000.0, 1500.0, 2200.0, 3500.0]
    depth_grid = depth_grid or [0.25, 0.5, 0.75, 1.0]
    memory_grid = memory_grid or [300.0, 800.0, 1500.0, 3000.0, 6000.0]
    curve_grid = curve_grid or [0.7, 1.0, 1.5]
    best: Optional[dict[str, Any]] = None
    for fast in fast_grid:
        for slow in slow_grid:
            if slow <= fast * 1.05:
                continue
            for depth in depth_grid:
                for memory in memory_grid:
                    for curve in curve_grid:
                        errs = []
                        for t, g, _ in rows:
                            pred = _simulate_release(t, float(g[0]), fast, slow, depth,
                                                     memory, curve)
                            errs.append(float(np.sqrt(np.mean((pred - g) ** 2))))
                        err = float(np.mean(errs))
                        if best is None or err < best["rmse_db"]:
                            best = {
                                "mode": "auto",
                                "usable": True,
                                "fast_ms": float(fast),
                                "slow_ms": float(slow),
                                "depth": float(depth),
                                "memory_ms": float(memory),
                                "curve": float(curve),
                                "rmse_db": round(err, 6),
                                "per_burst_rmse_db": [round(e, 6) for e in errs],
                            }
    assert best is not None
    return best


# ---------------------------------------------------------------------------
# sidechain filter
# ---------------------------------------------------------------------------

def _hp_mag(f: np.ndarray, fc: float, q: float) -> np.ndarray:
    r = (f / max(fc, 1e-6)) ** 2
    return r / np.sqrt((1.0 - r) ** 2 + (r / max(q, 0.05)) ** 2 + EPS)


def _lp_mag(f: np.ndarray, fc: float, q: float) -> np.ndarray:
    r = (f / max(fc, 1e-6)) ** 2
    return 1.0 / np.sqrt((1.0 - r) ** 2 + (r / max(q, 0.05)) ** 2 + EPS)


def fit_sidechain_filter(freqs: Iterable[float], gr_db: Iterable[float]) -> dict[str, Any]:
    f = np.asarray(list(freqs), dtype=np.float64)
    g = np.asarray(list(gr_db), dtype=np.float64)
    ok = np.isfinite(f) & np.isfinite(g) & (g > 0.2)
    f, g = f[ok], g[ok]
    if f.size < 4:
        return {"type": "flat", "cutoff_hz": 20.0, "q": 0.707, "rmse_db": 99.0}
    # Normalise to the geometric-mean GR so the fit describes shape, not amount.
    ref = float(np.median(g))
    target = g / max(ref, EPS)
    best = None
    for kind, fn in (("highpass", _hp_mag), ("lowpass", _lp_mag)):
        for fc in np.geomspace(20.0, 20000.0, 90):
            for q in (0.5, 0.707, 1.0, 1.4, 2.0):
                mag = fn(f, float(fc), float(q))
                # Best scalar amplitude in the least-squares sense.
                a = float(np.dot(target, mag) / max(np.dot(mag, mag), EPS))
                err = rmse(a * mag, target)
                if best is None or err < best[0]:
                    best = (err, kind, float(fc), float(q), a)
    if best is None:
        return {"type": "flat", "cutoff_hz": 20.0, "q": 0.707, "rmse_db": 99.0}
    err, kind, fc, q, a = best
    flat_err = rmse(np.ones_like(target), target)
    if err >= flat_err * 0.98:
        kind = "flat"
    return {
        "type": kind,
        "cutoff_hz": round(fc, 3),
        "q": round(q, 4),
        "gain": round(a, 4),
        "rmse": round(float(err), 5),
        "flat_rmse": round(float(flat_err), 5),
        "points": int(f.size),
        "freqs_hz": [float(v) for v in f],
        "relative_gr": [float(v) for v in target],
    }


def biquad_from_sidechain(fit: dict[str, Any]) -> list[dict[str, Any]]:
    if fit.get("type") not in ("highpass", "lowpass"):
        return []
    return [{
        "kind": fit["type"],
        "freq_hz": float(fit["cutoff_hz"]),
        "q": float(fit["q"]),
        "gain_db": 0.0,
    }]


# ---------------------------------------------------------------------------
# output stage
# ---------------------------------------------------------------------------

def fit_output_stage(transfer_x: Iterable[float], transfer_y: Iterable[float],
                     drive_range: tuple[float, float] = (0.05, 20.0)) -> dict[str, Any]:
    """Fit a normalised tanh shaper to an instantaneous transfer curve."""
    x = np.asarray(list(transfer_x), dtype=np.float64)
    y = np.asarray(list(transfer_y), dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 16:
        return {"type": "none", "drive": 1.0, "rmse": 99.0}
    # Keep the central, well populated part of the curve.
    lim = max(0.05, float(np.quantile(np.abs(x), 0.98)))
    m = np.abs(x) <= lim
    x, y = x[m], y[m]
    if x.size < 8:
        return {"type": "none", "drive": 1.0, "rmse": 99.0}
    best = None
    for d in np.geomspace(drive_range[0], drive_range[1], 120):
        sh = np.tanh(d * x) / max(math.tanh(d), EPS)
        g = float(np.dot(y, sh) / max(np.dot(sh, sh), EPS))
        err = rmse(g * sh, y)
        if best is None or err < best[0]:
            best = (err, float(d), g)
    lin_err = rmse(y, x * float(np.dot(y, x) / max(np.dot(x, x), EPS)))
    if best is None:
        return {"type": "none", "drive": 1.0, "rmse": lin_err}
    err, d, g = best
    if err >= lin_err * 0.995:
        return {"type": "none", "drive": 1.0, "rmse": float(lin_err), "linear_rmse": float(lin_err)}
    # Build a 129 point table over the measured input range. The hardware
    # curve was fitted on |x| <= lim, so the table range must be lim, not 1.
    grid = np.linspace(-lim, lim, 129)
    table = (np.tanh(d * grid / max(lim, EPS)) / max(math.tanh(d), EPS)) * g
    return {
        "type": "tanh",
        "drive": round(d, 5),
        "gain": round(g, 5),
        "range": round(float(lim), 6),
        "rmse": round(float(err), 6),
        "linear_rmse": round(float(lin_err), 6),
        "table": [float(v) for v in table],
    }


# ---------------------------------------------------------------------------
# model parameter assembly
# ---------------------------------------------------------------------------

def build_params(static_fit: dict[str, Any], detector_fit: dict[str, Any],
                 attack: dict[str, Any], release: dict[str, Any],
                 sc_fit: dict[str, Any], output_fit: dict[str, Any],
                 stereo_link: str, hysteresis_db: float,
                 curve: Optional[list[list[float]]] = None) -> CompressorParams:
    p = CompressorParams()
    p.topology = static_fit.get("topology", "feedforward")
    p.threshold_db = float(static_fit.get("threshold_db", -20.0))
    p.ratio = float(static_fit.get("ratio", 4.0))
    p.knee_db = float(static_fit.get("knee_db", 0.0))
    p.makeup_db = float(static_fit.get("makeup_db", 0.0))
    p.auto_makeup = float(static_fit.get("auto_makeup", 0.0))
    p.ratio_ref = p.ratio
    p.knee_ref = p.knee_db
    p.detector = detector_fit.get("type", "peak")
    p.rms_window_ms = float(detector_fit.get("rms_window_ms", 10.0))
    # The model stores the first-order time constant. The report's attack_ms
    # is the 10-90 % time (about 2.2 * tau), which is more intuitive but must
    # not be written into the one-pole coefficient.
    p.attack_ms = float(attack.get("tau_ms", attack.get("attack_ms", 10.0)))
    p.release_ms = float(release.get("release_ms", 100.0))
    p.release_mode = release.get("mode", "single")
    p.release_taus_ms = release.get("taus_table", [])
    p.release_fast_ms = float(release.get("fast_ms", 0.0))
    p.release_slow_ms = float(release.get("slow_ms", 0.0))
    p.release_fast_fraction = float(release.get("fast_fraction", 0.5))
    p.release_memory_ms = float(release.get("memory_ms", 0.0))
    p.release_auto_depth = float(release.get("auto_depth", 0.0))
    p.release_auto_curve = float(release.get("auto_curve", 1.0))
    p.hold_ms = float(release.get("hold_ms", 0.0))
    p.sidechain_filters = biquad_from_sidechain(sc_fit)
    p.stereo_link = stereo_link
    p.hysteresis_db = float(hysteresis_db)
    if curve:
        p.curve = curve
    if output_fit.get("type") == "tanh":
        p.output_stage = "table"
        p.output_table = output_fit.get("table", [])
        p.output_table_range = float(output_fit.get("range", 1.0))
        p.output_drive = float(output_fit.get("drive", 1.0))
    return p
