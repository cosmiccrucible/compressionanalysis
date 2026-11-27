"""Fit the release shape (exponential / linear / mixed in dB) from a dynamics probe.

The release law of ``UniversalCompressor`` in single and program mode is

    gr = c * gr + (1 - c) * target - release_lin_db_s / sample_rate;  gr = max(gr, target)

with ``c = exp(-1 / (tau * sample_rate))``. In continuous time that is

    dGR/dt = -(r_lin + (GR - target) / tau)

``r_lin = 0`` is the classic exponential in dB; a very large ``tau`` (1e6 ms)
is a release that is linear in dB (constant dB/s); anything between is a mix.

``fit_release_shape`` fits ``tau``, ``r_lin`` (and optionally ``hold_ms``) to
the release tails stored in a ``complens analyze-dynamics`` result, and also
fits the two restricted forms so they can be compared. The simulation uses the
closed form of the discrete recursion (no per-sample loop), so it matches the
model at the probe's sample rate and is cheap enough for grid search.

Data used: matrix cells (every depth, burst >= 0.2 s so GR reached its target),
the gap-test probe bursts, and the release part of any step cell whose second
level is lower than its first (release toward a non-zero target, the measured
plateau of step B). Pilot tails are below threshold, so their target is 0 dB.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Optional

import numpy as np

from .model import CompressorParams

TAU_BOUNDS_MS = (1.0, 1.0e6)
RATE_BOUNDS_DB_S = (0.0, 2000.0)
HOLD_BOUNDS_MS = (0.0, 100.0)
GRID_DT_S = 0.001            # resampling step of the measured envelopes
MIN_START_DB = 0.5           # tails that start lower than this carry no shape information
END_TOL_DB = 0.1             # tail ends when |GR - target| < this ...
END_EXTRA_S = 0.1            # ... plus this
FORMS = ("combined", "exponential", "linear")


# ---------------------------------------------------------------------------
# data extraction
# ---------------------------------------------------------------------------

def _envelope_arrays(cell: dict[str, Any], key: str = "envelope") -> tuple[np.ndarray, np.ndarray]:
    env = cell.get(key) or {}
    t = np.asarray(env.get("t_s", []), dtype=np.float64)
    g = np.asarray([np.nan if v is None else v for v in env.get("gr_db", [])], dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(g)
    t, g = t[ok], g[ok]
    order = np.argsort(t, kind="stable")
    return t[order], g[order]


def _make_tail(cell: dict[str, Any], kind: str, t_start: float, t_window_end: float,
               g0: float, target: float, depth: Any) -> Optional[dict[str, Any]]:
    t, g = _envelope_arrays(cell)
    if t.size < 8 or not math.isfinite(g0) or g0 - target < MIN_START_DB:
        return None
    t_window_end = min(t_window_end, float(t[-1]))
    if t_window_end - t_start < 0.01:
        return None
    grid = np.arange(t_start, t_window_end, GRID_DT_S)
    meas = np.interp(grid, t, g)
    settled = np.flatnonzero(np.abs(meas - target) < END_TOL_DB)
    # The first samples can already sit within the tolerance when GR is noisy
    # near the target; require that GR has first dropped below half its start.
    half = np.flatnonzero(meas - target < 0.5 * (g0 - target))
    cut = grid.size
    if half.size:
        later = settled[settled >= half[0]]
        if later.size:
            cut = min(grid.size, int(later[0]) + int(round(END_EXTRA_S / GRID_DT_S)))
    s = grid[:cut] - t_start
    if s.size < 8:
        return None
    return {
        "cell": cell["cell"], "kind": kind, "depth": depth,
        "s": s, "gr": meas[:cut], "g0": float(g0), "target": float(target),
        "t50_ms": cell.get("t50_ms") if kind != "step" else None,
        "t90_ms": cell.get("t90_ms") if kind != "step" else None,
        "end_s": float(s[-1]),
    }


def extract_tails(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Release tails (decimated envelopes resampled to 1 ms) from a dynamics result."""
    tails: list[dict[str, Any]] = []
    for c in result.get("cells", []):
        if "principal" not in c or not c.get("envelope"):
            continue
        group = c.get("group")
        win = float(c.get("recovery_window_s") or 0.0)
        dur = float(c.get("burst_duration_s") or 0.0)
        end_gr = c.get("end_gr_db")
        if group == "matrix" and dur >= 0.2 - 1e-9 and end_gr is not None:
            tl = _make_tail(c, "matrix", dur, dur + win, float(end_gr), 0.0, c.get("nominal_depth_db"))
        elif group == "gap" and end_gr is not None:
            tl = _make_tail(c, "gap", dur, dur + win, float(end_gr), 0.0, c.get("nominal_depth_db"))
        elif group == "step" and c.get("step"):
            st = c["step"]
            a_end, b_end = st.get("a_end_gr_db"), st.get("b_end_gr_db")
            if a_end is None or b_end is None or a_end - b_end < MIN_START_DB:
                continue            # step up: nothing is released
            tl = _make_tail(c, "step", 0.0, dur, float(a_end), float(b_end), c.get("nominal_depth_db"))
        else:
            continue
        if tl is not None:
            tails.append(tl)
    return tails


class _Stack:
    """All tails concatenated for vectorised evaluation."""

    def __init__(self, tails: list[dict[str, Any]], sample_rate: float):
        self.sr = float(sample_rate)
        self.tails = tails
        self.s = np.concatenate([t["s"] for t in tails])
        self.gr = np.concatenate([t["gr"] for t in tails])
        self.u0 = np.concatenate([np.full(t["s"].size, t["g0"] - t["target"]) for t in tails])
        self.target = np.concatenate([np.full(t["s"].size, t["target"]) for t in tails])
        lens = np.array([t["s"].size for t in tails])
        self.starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
        self.lens = lens

    def pred(self, tau_ms: float, r_db_s: float, hold_ms: float) -> np.ndarray:
        return predict_gr(self.s, self.u0, self.target, tau_ms, r_db_s, hold_ms, self.sr)

    def cell_mse(self, tau_ms: float, r_db_s: float, hold_ms: float) -> np.ndarray:
        e = (self.pred(tau_ms, r_db_s, hold_ms) - self.gr) ** 2
        return np.add.reduceat(e, self.starts) / self.lens

    def objective(self, tau_ms: float, r_db_s: float, hold_ms: float) -> float:
        return float(math.sqrt(np.mean(self.cell_mse(tau_ms, r_db_s, hold_ms))))


# ---------------------------------------------------------------------------
# the law (closed form of the model recursion)
# ---------------------------------------------------------------------------

def predict_gr(s: np.ndarray, u0: np.ndarray | float, target: np.ndarray | float,
               tau_ms: float, r_db_s: float, hold_ms: float, sample_rate: float) -> np.ndarray:
    """GR (dB) at times ``s`` (seconds after release starts) for the model recursion.

    ``u = GR - target`` obeys ``u[n+1] = c u[n] - r/sr`` (clamped at 0) after
    ``hold_ms`` of constant GR, so ``u(t) = (u0 + K) c^n - K`` with
    ``K = (r/sr) / (1 - c)``.
    """
    sr = float(sample_rate)
    tau_n = max(float(tau_ms) * 0.001 * sr, 1.0)
    one_minus_c = -math.expm1(-1.0 / tau_n)
    k = (max(r_db_s, 0.0) / sr) / one_minus_c
    n = np.maximum(np.asarray(s, dtype=np.float64) - hold_ms * 0.001, 0.0) * sr
    u = (np.asarray(u0, dtype=np.float64) + k) * np.exp(-n / tau_n) - k
    return np.asarray(target, dtype=np.float64) + np.maximum(u, 0.0)


def crossing_time_ms(g_end: float, frac_left: float, tau_ms: float, r_db_s: float,
                     hold_ms: float, sample_rate: float) -> float:
    """Time (ms after the burst end) for GR to first fall to ``frac_left * g_end`` (target 0)."""
    thr = frac_left * g_end
    if thr >= g_end:
        return 0.0
    sr = float(sample_rate)
    tau_n = max(float(tau_ms) * 0.001 * sr, 1.0)
    one_minus_c = -math.expm1(-1.0 / tau_n)
    k = (max(r_db_s, 0.0) / sr) / one_minus_c
    # (g_end + k) c^n = thr + k
    n = -tau_n * math.log1p((thr - g_end) / (g_end + k))
    return hold_ms + n / sr * 1000.0


# ---------------------------------------------------------------------------
# optimiser (Nelder-Mead, numpy only)
# ---------------------------------------------------------------------------

def _nelder_mead(f, x0: np.ndarray, steps: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                 max_iter: int = 400, tol: float = 1e-9) -> tuple[np.ndarray, float]:
    n = x0.size
    clip = lambda x: np.minimum(np.maximum(x, lo), hi)
    pts = [clip(x0)]
    for i in range(n):
        p = x0.copy()
        p[i] = p[i] + steps[i] if p[i] + steps[i] <= hi[i] else p[i] - steps[i]
        pts.append(clip(p))
    pts = np.array(pts)
    vals = np.array([f(p) for p in pts])
    for _ in range(max_iter):
        order = np.argsort(vals)
        pts, vals = pts[order], vals[order]
        if abs(vals[-1] - vals[0]) < tol and np.max(np.abs(pts[-1] - pts[0])) < 1e-6:
            break
        cen = pts[:-1].mean(axis=0)
        xr = clip(cen + (cen - pts[-1]))
        fr = f(xr)
        if fr < vals[0]:
            xe = clip(cen + 2.0 * (cen - pts[-1]))
            fe = f(xe)
            if fe < fr:
                pts[-1], vals[-1] = xe, fe
            else:
                pts[-1], vals[-1] = xr, fr
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = clip(cen + 0.5 * ((pts[-1] if fr >= vals[-1] else xr) - cen))
            fc = f(xc)
            if fc < min(fr, vals[-1]):
                pts[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    pts[i] = clip(pts[0] + 0.5 * (pts[i] - pts[0]))
                    vals[i] = f(pts[i])
    i = int(np.argmin(vals))
    return pts[i], float(vals[i])


def _fit_form(stack: _Stack, form: str, hold0: float, fit_hold: bool,
              tau0: Optional[float] = None) -> dict[str, float]:
    """Fit one release form. Variables: ln(tau), sqrt(r), sqrt(hold)."""
    tau_lo, tau_hi = TAU_BOUNDS_MS
    r_lo, r_hi = RATE_BOUNDS_DB_S
    h_lo, h_hi = HOLD_BOUNDS_MS
    free_tau = form in ("combined", "exponential")
    free_r = form in ("combined", "linear")

    def unpack(x: np.ndarray) -> tuple[float, float, float]:
        i = 0
        tau = tau_hi
        r = 0.0
        if free_tau:
            tau = math.exp(x[i]); i += 1
        if free_r:
            r = x[i] ** 2; i += 1
        hold = x[i] ** 2 if fit_hold else hold0
        return tau, min(r, r_hi), min(hold, h_hi)

    names = (["tau"] if free_tau else []) + (["r"] if free_r else []) + (["hold"] if fit_hold else [])
    lo, hi = [], []
    if free_tau:
        lo.append(math.log(tau_lo)); hi.append(math.log(tau_hi))
    if free_r:
        lo.append(0.0); hi.append(math.sqrt(r_hi))
    if fit_hold:
        lo.append(math.sqrt(h_lo)); hi.append(math.sqrt(h_hi))
    lo, hi = np.array(lo), np.array(hi)

    def pack(tau: float, r: float, hold: float) -> np.ndarray:
        x = []
        if free_tau:
            x.append(math.log(min(max(tau, tau_lo), tau_hi)))
        if free_r:
            x.append(math.sqrt(min(max(r, r_lo), r_hi)))
        if fit_hold:
            x.append(math.sqrt(min(max(hold, h_lo), h_hi)))
        return np.array(x)

    # coarse grid (hold at its starting value)
    taus = np.geomspace(tau_lo, tau_hi, 49) if free_tau else np.array([tau_hi])
    if free_r:
        rates = np.concatenate([[0.0] if form == "combined" else [], np.geomspace(0.05, r_hi, 60)])
    else:
        rates = np.array([0.0])
    cands = []
    for tau in taus:
        for r in rates:
            cands.append((stack.objective(tau, r, hold0), tau, r))
    cands.sort(key=lambda c: c[0])
    starts: list[tuple[float, float, float]] = []
    for _, tau, r in cands:
        if all(abs(math.log(tau / t) if t > 0 else 1.0) > 0.4 or abs(r - rr) > 0.3 * max(r, rr, 1.0)
               for t, rr, _h in starts):
            starts.append((tau, r, hold0))
        if len(starts) >= 3:
            break
    if fit_hold:
        starts.append((starts[0][0], starts[0][1], max(hold0, 10.0)))
    best: Optional[tuple[np.ndarray, float]] = None
    for tau, r, hold in starts:
        x0 = pack(tau, r, hold)
        steps = np.array([0.35 if nm == "tau" else max(0.3 * x0[k], 0.5 if nm == "r" else 1.0)
                          for k, nm in enumerate(names)])
        x, fx = _nelder_mead(lambda v: stack.objective(*unpack(v)), x0, steps, lo, hi)
        if best is None or fx < best[1]:
            best = (x, fx)
    tau, r, hold = unpack(best[0])
    return {"release_ms": float(tau), "release_lin_db_s": float(r), "hold_ms": float(hold),
            "rmse_db": float(best[1])}


def _fit_depth(stack: _Stack, hold: float) -> dict[str, float]:
    """Best (tau, r) for one subset of tails (hold fixed), via grid + Nelder-Mead."""
    taus = np.geomspace(TAU_BOUNDS_MS[0], TAU_BOUNDS_MS[1], 49)
    rates = np.concatenate([[0.0], np.geomspace(0.05, RATE_BOUNDS_DB_S[1], 60)])
    best = min(((stack.objective(t, r, hold), t, r) for t in taus for r in rates), key=lambda c: c[0])

    def f(v: np.ndarray) -> float:
        return stack.objective(math.exp(v[0]), min(v[1] ** 2, RATE_BOUNDS_DB_S[1]), hold)

    x0 = np.array([math.log(best[1]), math.sqrt(best[2])])
    x, fx = _nelder_mead(f, x0, np.array([0.35, max(0.3 * x0[1], 0.5)]),
                         np.array([math.log(TAU_BOUNDS_MS[0]), 0.0]),
                         np.array([math.log(TAU_BOUNDS_MS[1]), math.sqrt(RATE_BOUNDS_DB_S[1])]))
    return {"release_ms": math.exp(x[0]), "release_lin_db_s": min(x[1] ** 2, RATE_BOUNDS_DB_S[1]),
            "rmse_db": fx}


# ---------------------------------------------------------------------------
# public entry
# ---------------------------------------------------------------------------

def _bound_flags(fit: dict[str, float], form: str, fit_hold: bool) -> list[str]:
    flags = []
    tau, r, h = fit["release_ms"], fit["release_lin_db_s"], fit["hold_ms"]
    if form != "linear":
        if tau <= TAU_BOUNDS_MS[0] * 1.02:
            flags.append("release_ms at lower bound (1 ms)")
        if tau >= TAU_BOUNDS_MS[1] / 1.02:
            flags.append("release_ms at upper bound (1e6 ms: linear limit)")
    if form != "exponential":
        if form == "combined" and r <= 1e-3:
            flags.append("release_lin_db_s at 0 (exponential limit)")
        if r >= RATE_BOUNDS_DB_S[1] * 0.995:
            flags.append("release_lin_db_s at upper bound (2000 dB/s)")
    if fit_hold and h >= HOLD_BOUNDS_MS[1] * 0.99:
        flags.append("hold_ms at upper bound (100 ms)")
    return flags


def _depth_key(tail: dict[str, Any]) -> Any:
    return tail["depth"]


def fit_release_shape(dynamics_result: dict[str, Any], params: CompressorParams,
                      fit_hold: bool = False
                      ) -> tuple[CompressorParams, dict[str, Any]]:
    """Fit the combined release law to a dynamics result.

    Returns ``(new_params, report)``. ``new_params`` is a copy of ``params`` with
    ``release_mode = "single"``, the program table cleared and ``release_ms``,
    ``release_lin_db_s`` and ``hold_ms`` set from the combined fit (``hold_ms``
    is only changed when ``fit_hold`` is true; the CLI ``fit-release`` fits it
    by default, this function does not). ``report`` holds the three
    forms (``forms``), per-depth fits and a markdown rendering (``markdown``).
    """
    sr = float(dynamics_result.get("sample_rate", 48000))
    tails = extract_tails(dynamics_result)
    if len(tails) < 3:
        raise ValueError("fewer than 3 usable release tails in the dynamics result")
    stack = _Stack(tails, sr)
    hold0 = float(min(max(params.hold_ms, HOLD_BOUNDS_MS[0]), HOLD_BOUNDS_MS[1]))

    depths = sorted({t["depth"] for t in tails if t["kind"] == "matrix" and t["depth"] is not None})
    forms: dict[str, Any] = {}
    for form in FORMS:
        fit = _fit_form(stack, form, hold0, fit_hold)
        mse = stack.cell_mse(fit["release_ms"], fit["release_lin_db_s"], fit["hold_ms"])
        per_depth: dict[str, float] = {}
        t50: dict[str, Any] = {}
        for d in depths:
            idx = [i for i, t in enumerate(tails) if t["kind"] == "matrix" and t["depth"] == d]
            per_depth[f"{d:g}"] = float(math.sqrt(np.mean(mse[idx])))
            m50 = [tails[i]["t50_ms"] for i in idx if tails[i]["t50_ms"] is not None]
            m90 = [tails[i]["t90_ms"] for i in idx if tails[i]["t90_ms"] is not None]
            p50 = [crossing_time_ms(tails[i]["g0"], 0.5, fit["release_ms"], fit["release_lin_db_s"],
                                    fit["hold_ms"], sr) for i in idx]
            p90 = [crossing_time_ms(tails[i]["g0"], 0.1, fit["release_ms"], fit["release_lin_db_s"],
                                    fit["hold_ms"], sr) for i in idx]
            t50[f"{d:g}"] = {
                "end_gr_db": float(np.median([tails[i]["g0"] for i in idx])),
                "t50_meas_ms": float(np.median(m50)) if m50 else None,
                "t50_pred_ms": float(np.median(p50)),
                "t90_meas_ms": float(np.median(m90)) if m90 else None,
                "t90_pred_ms": float(np.median(p90)),
            }
        other = {}
        for kind in ("gap", "step"):
            idx = [i for i, t in enumerate(tails) if t["kind"] == kind]
            if idx:
                other[kind] = float(math.sqrt(np.mean(mse[idx])))
        forms[form] = {
            "release_ms": fit["release_ms"], "release_lin_db_s": fit["release_lin_db_s"],
            "hold_ms": fit["hold_ms"], "rmse_db": fit["rmse_db"],
            "per_depth_rmse_db": per_depth, "other_rmse_db": other,
            "t50_t90": t50, "flags": _bound_flags(fit, form, fit_hold),
        }

    # Per-depth best (tau, r), hold as in the combined fit.
    comb = forms["combined"]
    per_depth_best: dict[str, Any] = {}
    for d in depths:
        idx = [i for i, t in enumerate(tails) if t["kind"] == "matrix" and t["depth"] == d]
        sub = _Stack([tails[i] for i in idx], sr)
        per_depth_best[f"{d:g}"] = _fit_depth(sub, comb["hold_ms"])
    rm = comb["per_depth_rmse_db"]
    trend = None
    if len(rm) >= 2:
        worst = max(rm, key=rm.get)
        others = [v for k, v in rm.items() if k != worst]
        if rm[worst] > 0.5 and all(v < 0.2 for v in others):
            trend = (f"systematic depth trend: combined-law RMSE {rm[worst]:.2f} dB at depth {worst} dB "
                     f"while the other depths are < 0.2 dB; a rate-vs-depth table is likely needed")
    report: dict[str, Any] = {
        "sample_rate": sr, "n_tails": len(tails), "fit_hold": bool(fit_hold),
        "tails": [{"cell": t["cell"], "kind": t["kind"], "depth": t["depth"],
                   "start_gr_db": t["g0"], "target_db": t["target"], "points": int(t["s"].size),
                   "end_s": t["end_s"]} for t in tails],
        "forms": forms, "per_depth_best": per_depth_best, "depth_trend": trend,
        "input": {"release_mode": params.release_mode, "release_ms": params.release_ms,
                  "release_lin_db_s": params.release_lin_db_s, "hold_ms": params.hold_ms},
    }
    report["markdown"] = format_report(report)

    new = copy.deepcopy(params)
    new.release_mode = "single"
    new.release_taus_ms = []
    new.release_ms = float(comb["release_ms"])
    new.release_lin_db_s = float(comb["release_lin_db_s"])
    if fit_hold:
        new.hold_ms = float(comb["hold_ms"])
    return new, report


def params_for_form(params: CompressorParams, report: dict[str, Any], form: str) -> CompressorParams:
    """Parameters of one fitted form (``combined``, ``exponential`` or ``linear``)."""
    f = report["forms"][form]
    new = copy.deepcopy(params)
    new.release_mode = "single"
    new.release_taus_ms = []
    new.release_ms = float(f["release_ms"])
    new.release_lin_db_s = float(f["release_lin_db_s"])
    if report.get("fit_hold"):
        new.hold_ms = float(f["hold_ms"])
    return new


def _num(v: Any, nd: int = 2) -> str:
    return "-" if v is None else f"{v:.{nd}f}"


def format_report(report: dict[str, Any]) -> str:
    L: list[str] = ["# Release shape fit", ""]
    inp = report["input"]
    L.append(f"Input model: release_mode `{inp['release_mode']}`, release_ms {inp['release_ms']:.1f}, "
             f"release_lin_db_s {inp['release_lin_db_s']:.2f}, hold_ms {inp['hold_ms']:.1f}.")
    L.append(f"Tails: {report['n_tails']} (matrix cells >= 0.2 s, gap probe bursts, release steps); "
             f"hold {'fitted' if report['fit_hold'] else 'kept'}; control grid 1 ms; "
             f"law discretised at {report['sample_rate']:.0f} Hz.")
    L.append("")
    L.append("Law: `dGR/dt = -(r_lin + (GR - target) / tau)`; exponential: r_lin = 0; "
             "linear: tau = 1e6 ms.")
    L += ["", "## Fits", "",
          "| form | release_ms | release_lin_db_s | hold_ms | RMSE dB | flags |",
          "|---|---|---|---|---|---|"]
    for form in FORMS:
        f = report["forms"][form]
        L.append(f"| {form} | {f['release_ms']:.1f} | {f['release_lin_db_s']:.2f} | {f['hold_ms']:.1f} "
                 f"| {f['rmse_db']:.3f} | {'; '.join(f['flags']) or '-'} |")
    depths = list(report["forms"]["combined"]["per_depth_rmse_db"])
    L += ["", "## RMSE per depth (matrix cells, dB)", "",
          "| form | " + " | ".join(f"{d} dB" for d in depths) + " | gap | step |",
          "|---|" + "---|" * (len(depths) + 2)]
    for form in FORMS:
        f = report["forms"][form]
        row = [_num(f["per_depth_rmse_db"][d], 3) for d in depths]
        row += [_num(f["other_rmse_db"].get("gap"), 3), _num(f["other_rmse_db"].get("step"), 3)]
        L.append(f"| {form} | " + " | ".join(row) + " |")
    L += ["", "## t50 / t90 per depth (ms; measured vs predicted, median over matrix cells)", "",
          "| depth | end GR dB | t50 meas | " + " | ".join(f"t50 {f}" for f in FORMS) + " | t90 meas | "
          + " | ".join(f"t90 {f}" for f in FORMS) + " |",
          "|---|---|---|" + "---|" * len(FORMS) + "---|" + "---|" * len(FORMS)]
    for d in depths:
        c = report["forms"]["combined"]["t50_t90"][d]
        L.append(f"| {d} | {c['end_gr_db']:.2f} | {_num(c['t50_meas_ms'], 0)} | "
                 + " | ".join(_num(report["forms"][f]["t50_t90"][d]["t50_pred_ms"], 0) for f in FORMS)
                 + f" | {_num(c['t90_meas_ms'], 0)} | "
                 + " | ".join(_num(report["forms"][f]["t50_t90"][d]["t90_pred_ms"], 0) for f in FORMS) + " |")
    L += ["", "## Best 2-parameter fit per depth (hold as in the combined fit)", "",
          "| depth | release_ms | release_lin_db_s | RMSE dB |", "|---|---|---|---|"]
    for d, f in report["per_depth_best"].items():
        L.append(f"| {d} | {f['release_ms']:.1f} | {f['release_lin_db_s']:.2f} | {f['rmse_db']:.3f} |")
    L.append("")
    L.append(report["depth_trend"] or "No systematic depth trend flagged (criterion: one depth > 0.5 dB "
             "RMSE while all others < 0.2 dB).")
    for form in FORMS:
        fl = report["forms"][form]["flags"]
        if fl:
            L.append(f"- Flag ({form}): " + "; ".join(fl))
    return "\n".join(L) + "\n"
