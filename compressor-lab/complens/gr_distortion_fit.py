"""Gain-reduction (GR) distortion fit (Revision 8).

Spec: docs/wizard-design.md, "Revision 8", DSP contract and Measurement. The model's gain cell
adds, for a signal v = g * x (the gain-reduced signal) and the current GR G (dB, >= 0):

    c2 = k2[0]*G + k2[1]*G^2        c3 = k3[0]*G + k3[1]*G^2        d = c2*v^2 + c3*v^3

so a sine of amplitude A at the cell (A = input amplitude * input gain * 10^(-G/20)) has the
relative harmonics (phase-referenced to the fundamental, in phase = real part)

    H2 = c2 * A / 2        H3 = c3 * A^2 / 4

Input: the result of ``distortion_probe.analyze_distortion`` (a dict, or the saved distortion.json),
with a bypass take (method 1, ``m1_in``: the input-stage reference) or without (method 2, ``m2``),
and the static model (for its input gain). ``gr_distortion_fit`` fits [a, b] of k2 against the real
part of H2 and of k3 against the real part of H3 by weighted linear least squares over all steps
of the chosen carriers (weights 1 / sigma, sigma = the per-harmonic noise of the step, plus the reference mismatch below). G is the
absolute GR of the step (the analysis ``gr_db``, relative to the rested gain, plus the model's own GR
at the rested steps, ``rested_gr_db``; >= 0); A comes from the probe level (``in_db``), the model
input gain and G.

Reference and G. ``reference_analysis`` renders the probe through the reference model with GR
distortion off (and a bypass copy); ``gr_distortion_fit(..., reference=...)`` fits only measured minus
reference harmonics, so detector ripple and output stages are not counted. Each carrier is also fitted
alone; if c2, c3 at G = 5 and 10 dB differ by more than ``CONSISTENCY_TOL`` the fit falls back to the
carriers >= ``HIGH_CARRIER_HZ`` and warns. G is absolute: ``gr_db`` plus the model's own GR at the
rested steps (``rested_gr_db``).

Output: the coefficients, ``enabled``, the quadrature residual and per step measured against
predicted harmonics.

``enabled`` (the default of ``gr_dist_enabled``) is true only when ALL of these hold. Steps with
G >= G_MIN_DB (the "active" steps) are the only ones judged:

1. at least ``MIN_ACTIVE_STEPS`` active steps exist;
2. at least ``MIN_ABOVE_STEPS`` active steps have an in-phase H2 or H3 at least ``SNR_MIN`` sigma
   (the harmonics are above the noise floor; sigma never goes below ``SIGMA_MIN``, -100 dBc, so
   rounding noise of a clean unit does not count). With a bypass take, sigma also includes the
   method-1 reference spread, the in-phase difference between ``m1_in`` and ``m1_out`` (the two
   circuit references of the distortion analysis bracket the truth, so a harmonic that only appears
   in one of them, e.g. output-stage distortion seen through a changing gain, is not attributed to
   the gain cell);
3. the fit explains the measured in-phase harmonics: weighted explained fraction
   1 - sum(w r^2) / sum(w y^2) >= ``EXPLAINED_MIN``;
4. the harmonics are in phase: the quadrature (imaginary) part is small, sqrt(sum(w im^2) /
   sum(w re^2)) <= ``QUAD_MAX`` (noise alone gives about 1);
5. method 1 (bypass take): per harmonic, the m1_in / m1_out disagreement relative to the harmonic
   (sqrt(sum(w sp^2) / sum(w y^2)), an amplitude ratio) is at most ``SPREAD_MAX``. A harmonic over it
   is set to zero (``harmonics_off``); with both over it the fit is off. Synthetic: an input stage
   gives H2 0.065 / H3 0.10, a tanh output stage against a reference drive 5 % off gives H3 0.69;
6. method 2 (single take): the circuit does not distort measurably below the threshold and the model
   has no output stage (``circuit_distortion``); otherwise a bypass take is asked for.

When it is not enabled the proposed model fields are all zero (``model_fields``); the raw fit stays
in ``fit_k2`` / ``fit_k3`` for the report. By default all carriers are pooled (the contract has no
frequency dependence) after the reference is subtracted; ``per_carrier`` shows each carrier's own fit,
and ``carrier_check`` compares them (carriers within 2 SE of zero are skipped): if they disagree the
fit falls back to the carriers >= 500 Hz with a warning. The sigma of an excess value also carries the
reference's own sigma (its render has an independent noise realisation) and ``REF_REL_TOL`` of the
reference's own harmonic (2 % with a bypass take, 10 % for the single take, whose circuit-term
extrapolation does not repeat exactly), because a reference never cancels exactly: a strongly
saturating output stage in the reference cannot leave a significant residue.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .dynamics_probe import LevelPlanner
from .model import CompressorParams

KIND = "complens_gr_distortion_fit"
VERSION = 2

G_MIN_DB = 1.5              # steps with at least this much GR are judged
MIN_ACTIVE_STEPS = 6
MIN_ABOVE_STEPS = 3
SNR_MIN = 3.0               # in-phase harmonic / sigma
SIGMA_MIN = 1e-5            # relative amplitude (-100 dBc): resolution floor of the estimator
EXPLAINED_MIN = 0.8
QUAD_MAX = 0.5
DC_HZ_DEFAULT = 5.0
CONSISTENCY_TOL = 0.3       # carriers' c2 / c3 (at G = 5, 10 dB) may differ by this fraction
CHECK_G_DB = (5.0, 10.0)
HIGH_CARRIER_HZ = 500.0     # fallback carriers
# A reference never matches exactly: its harmonics carry this relative error. The single take (m2)
# extrapolates the circuit term from noisy sub-threshold steps in the unit and in the reference
# separately, which leaves a systematic scale difference of up to ~7 % (measured at 100 Hz with a
# drive-2 tanh stage), so it gets a wider tolerance than the bypass-take method.
REF_REL_TOL = {"m1_in": 0.02, "m2": 0.10}
CHECK_SE_MIN = 2.0          # carrier_check ignores a carrier whose c is within this many SE of zero


def _dbc(v: float) -> float:
    return float(20.0 * math.log10(max(abs(v), 1e-12)))


def _spread(step: dict[str, Any], k: int) -> float:
    """|in-phase m1_in - m1_out| of harmonic index k (0 when m1_out is not available)."""
    a, b = step.get("m1_in"), step.get("m1_out")
    if a is None or b is None:
        return 0.0
    return abs(float(a["h_re"][k]) - float(b["h_re"][k]))


def _sigma_rel(step: dict[str, Any], carrier: dict[str, Any], key: str, k: int, nh: int,
               res: Optional[dict[str, Any]]) -> float:
    """Relative noise (amplitude, per harmonic index k = 0-based) of an in-phase harmonic value."""
    a1 = max(float(step.get("a1", 0.0)), 1e-12)
    parts = []
    nz = step.get("noise_abs_h")
    if nz is not None and a1 > 1e-12:
        parts.append(float(nz[k]) / a1)
    if key == "m1_in":
        byp = (carrier.get("bypass") or {}).get("noise") or {}
        ph = byp.get("per_harmonic_dbfs")
        sb = step.get("bypass") or {}
        if ph is not None and "fund_db" in sb:
            a_by = math.sqrt(2.0) * 10.0 ** (float(sb["fund_db"]) / 20.0)
            parts.append(10.0 ** (float(ph[k]) / 20.0) / max(a_by, 1e-12))
    sig = math.hypot(*parts) if parts else 0.0
    if res is not None and "floor_db" in res:
        sig = max(sig, 10.0 ** (float(res["floor_db"]) / 20.0) / math.sqrt(max(nh - 1, 1)))
    return max(sig, SIGMA_MIN)


def _ref_steps(reference: Optional[dict[str, Any]]) -> dict[tuple[float, int], tuple[dict[str, Any], dict[str, Any]]]:
    """(carrier, step) of the reference analysis by (frequency, step index)."""
    out: dict[tuple[float, int], tuple[dict[str, Any], dict[str, Any]]] = {}
    for c in (reference or {}).get("carriers", []):
        for s in c["steps"]:
            out[(float(c["freq_hz"]), int(s["step"]))] = (c, s)
    return out


def _ref_sigma(sig: float, ref: Optional[dict[str, Any]], k: int, sig_ref: float = 0.0,
               tol: float = 0.02) -> float:
    """Sigma of an excess value (unit minus reference). Besides the unit's own sigma it carries the
    reference's sigma (its render has an independent noise realisation, and the single-take circuit
    extrapolation amplifies it) and ``REF_REL_TOL`` of the reference's own harmonic (jitter, rounding):
    the larger the harmonic the reference removes, the larger the leftover can be, so a strongly
    saturating reference cannot leave a 'significant' residue."""
    if ref is None or len(ref.get("h_re", [])) <= k:
        return sig
    return math.sqrt(sig ** 2 + sig_ref ** 2 + (tol * math.hypot(float(ref["h_re"][k]),
                                                                           float(ref["h_im"][k]))) ** 2)


def _excess(r: dict[str, Any], ref: Optional[dict[str, Any]], k: int) -> tuple[float, float]:
    """In-phase and quadrature value of harmonic index k minus the reference's (complex)."""
    re, im = float(r["h_re"][k]), float(r["h_im"][k])
    if ref is not None and len(ref.get("h_re", [])) > k:
        re -= float(ref["h_re"][k])
        im -= float(ref["h_im"][k])
    return re, im


def rested_gr_db(model: Optional[CompressorParams], carrier: dict[str, Any], sample_rate: int) -> float:
    """The model's own (absolute) GR over the steps that define the rested gain of the analysis (the
    first three). The analysis GR (``gr_db``) is relative to the mean gain of those steps, the DSP's G
    is absolute: G = gr_db + this value. 0 for a model whose curve is flat 30 dB below the threshold."""
    if model is None or not carrier["steps"]:
        return 0.0
    pl = LevelPlanner(model, sample_rate, float(carrier["freq_hz"]), channels=1)
    return float(np.mean([pl.gr_at(float(s["level_db"])) for s in carrier["steps"][:3]]))


def collect_points(dist: dict[str, Any], model: Optional[CompressorParams] = None,
                   method: str = "auto", carriers: Optional[list[float]] = None,
                   reference: Optional[dict[str, Any]] = None
                   ) -> tuple[list[dict[str, Any]], str]:
    """Per step points for the fit: (rows, method used). ``method``: auto / m1_in / m2.

    ``reference``: the analysis of the reference model rendered on the same probe
    (``reference_analysis``); its harmonics for the same method, carrier and step are subtracted, so
    only the excess over what the model already does (gain ripple, output stage) is fitted."""
    cs = [c for c in dist["carriers"] if carriers is None or float(c["freq_hz"]) in carriers]
    if method == "auto":
        n1 = sum(1 for c in cs for s in c["steps"] if s.get("m1_in") is not None)
        method = "m1_in" if n1 > 0 else "m2"
    if method not in ("m1_in", "m2"):
        raise ValueError(f"method must be auto, m1_in or m2, got {method!r}")
    gain_db = 0.0 if model is None else float(model.input_gain_db)
    refs = _ref_steps(reference)
    sr = int(dist.get("sample_rate", 48000))
    rows: list[dict[str, Any]] = []
    for c in cs:
        g_rest = rested_gr_db(model, c, sr)
        for s in c["steps"]:
            r = s.get(method)
            if r is None or len(r.get("h_re", [])) < 3:
                continue
            nh = len(r["h_re"])
            rc_rs = refs.get((float(c["freq_hz"]), int(s["step"])))
            rc, rs = (None, None) if rc_rs is None else rc_rs
            rr = None if rs is None else rs.get(method)
            g = max(float(s["gr_db"]), 0.0) + g_rest
            a_in = math.sqrt(2.0) * 10.0 ** ((float(s["in_db"]) + gain_db) / 20.0)
            h2, q2 = _excess(r, rr, 1)
            h3, q3 = _excess(r, rr, 2)
            sp2 = sp3 = 0.0
            if method == "m1_in" and s.get("m1_out") is not None:
                ro = None if rs is None else rs.get("m1_out")
                sp2 = abs(h2 - _excess(s["m1_out"], ro, 1)[0])
                sp3 = abs(h3 - _excess(s["m1_out"], ro, 2)[0])
            rows.append({
                "freq_hz": float(c["freq_hz"]), "step": int(s["step"]), "level_db": float(s["level_db"]),
                "gr_db": g, "amp": a_in * 10.0 ** (-g / 20.0), "g_rested_db": g_rest,
                "h2_re": h2, "h2_im": q2, "h3_re": h3, "h3_im": q3,
                "sig2": _ref_sigma(_sigma_rel(s, c, method, 1, nh, r), rr, 1,
                                   0.0 if rr is None else _sigma_rel(rs, rc, method, 1, nh, rr), REF_REL_TOL[method]),
                "sig3": _ref_sigma(_sigma_rel(s, c, method, 2, nh, r), rr, 2,
                                   0.0 if rr is None else _sigma_rel(rs, rc, method, 2, nh, rr), REF_REL_TOL[method]),
                "spread2": sp2, "spread3": sp3,
            })
    return rows, method


def _wls(x: np.ndarray, y: np.ndarray, sig: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted LS of y = x @ coef (2 columns). Returns (coef, standard errors, covariance)."""
    w = 1.0 / sig
    xw = x * w[:, None]
    yw = y * w
    scale = np.maximum(np.sqrt(np.sum(xw ** 2, axis=0)), 1e-300)
    xs = xw / scale
    coef_s = np.linalg.lstsq(xs, yw, rcond=1e-12)[0]
    cov_s = np.linalg.pinv(xs.T @ xs, rcond=1e-12)
    cov = cov_s / np.outer(scale, scale)
    return coef_s / scale, np.sqrt(np.maximum(np.diag(cov), 0.0)), cov


def _fit_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    g = np.array([r["gr_db"] for r in rows])
    a = np.array([r["amp"] for r in rows])
    cols = np.stack([g, g * g], axis=1)
    x2 = cols * (a / 2.0)[:, None]
    x3 = cols * (a * a / 4.0)[:, None]
    y2 = np.array([r["h2_re"] for r in rows])
    y3 = np.array([r["h3_re"] for r in rows])
    s2 = np.array([r["sig2"] for r in rows])
    s3 = np.array([r["sig3"] for r in rows])
    k2, se2, cov2 = _wls(x2, y2, s2)
    k3, se3, cov3 = _wls(x3, y3, s3)
    return {"k2": k2, "k3": k3, "se2": se2, "se3": se3, "cov2": cov2, "cov3": cov3, "p2": x2 @ k2, "p3": x3 @ k3,
            "y2": y2, "y3": y3, "s2": s2, "s3": s3}


def _fit_core(rows: list[dict[str, Any]], used: str) -> dict[str, Any]:
    base: dict[str, Any] = {
        "kind": KIND, "version": VERSION, "method": used,
        "criteria": {"g_min_db": G_MIN_DB, "min_active_steps": MIN_ACTIVE_STEPS,
                     "min_above_steps": MIN_ABOVE_STEPS, "snr_min": SNR_MIN,
                     "sigma_min": SIGMA_MIN, "explained_min": EXPLAINED_MIN, "quad_max": QUAD_MAX},
        "carriers_hz": sorted({r["freq_hz"] for r in rows}),
    }
    zero = {"gr_dist_enabled": False, "gr_dist_k2": [0.0, 0.0], "gr_dist_k3": [0.0, 0.0],
            "gr_dist_dc_hz": DC_HZ_DEFAULT}
    if len(rows) < 3:
        base.update(enabled=False, reasons=[f"no usable {used} steps"], k2=[0.0, 0.0], k3=[0.0, 0.0],
                    fit_k2=None, fit_k3=None, steps=[], model_fields=zero, n_steps=len(rows))
        return base
    f = _fit_rows(rows)
    act = np.array([r["gr_db"] >= G_MIN_DB for r in rows])
    w2, w3 = 1.0 / f["s2"] ** 2, 1.0 / f["s3"] ** 2
    im2 = np.array([r["h2_im"] for r in rows])
    im3 = np.array([r["h3_im"] for r in rows])
    tot = float(np.sum((w2 * f["y2"] ** 2)[act]) + np.sum((w3 * f["y3"] ** 2)[act]))
    res = float(np.sum((w2 * (f["y2"] - f["p2"]) ** 2)[act]) + np.sum((w3 * (f["y3"] - f["p3"]) ** 2)[act]))
    quad = float(np.sum((w2 * im2 ** 2)[act]) + np.sum((w3 * im3 ** 2)[act]))
    explained = 1.0 - res / tot if tot > 0.0 else 0.0
    quad_ratio = math.sqrt(quad / tot) if tot > 0.0 else float("inf")
    sp2 = np.array([r["spread2"] for r in rows])
    sp3 = np.array([r["spread3"] for r in rows])
    snr = np.maximum(np.abs(f["y2"]) / np.hypot(f["s2"], sp2), np.abs(f["y3"]) / np.hypot(f["s3"], sp3))
    n_act = int(np.sum(act))
    n_above = int(np.sum(act & (snr >= SNR_MIN)))
    reasons: list[str] = []
    if n_act < MIN_ACTIVE_STEPS:
        reasons.append(f"only {n_act} steps with GR >= {G_MIN_DB:g} dB (need {MIN_ACTIVE_STEPS})")
    if n_above < MIN_ABOVE_STEPS:
        reasons.append(f"only {n_above} steps have an in-phase H2 / H3 >= {SNR_MIN:g} sigma "
                       f"(need {MIN_ABOVE_STEPS}): harmonics not above the noise floor")
    if explained < EXPLAINED_MIN:
        reasons.append(f"the fit explains {explained:.2f} of the in-phase harmonics "
                       f"(need >= {EXPLAINED_MIN:g})")
    if quad_ratio > QUAD_MAX:
        reasons.append(f"quadrature part {quad_ratio:.2f} of the in-phase part (need <= {QUAD_MAX:g}): "
                       "harmonics are not in phase with the fundamental")
    # Method 1: the input- and output-referenced results (m1_in / m1_out) must agree, per harmonic (a
    # tanh output stage puts all of its misfit in H3, which a pooled ratio dilutes under a strong H2).
    # When they don't, the circuit distorts and the reference model does not reproduce it, so the gain
    # cell's share of that harmonic is unknown: its coefficients are zeroed, and with both the fit is off.
    spread_h: list[float] = []
    for w, y, sp in ((w2, f["y2"], sp2), (w3, f["y3"], sp3)):
        e = float(np.sum((w * y ** 2)[act]))
        spread_h.append(math.sqrt(float(np.sum((w * sp ** 2)[act])) / e) if e > 0.0 else 0.0)
    spread_ratio = max(spread_h)
    off_h = [used == "m1_in" and v > SPREAD_MAX for v in spread_h]
    spread_why = "; ".join(
        f"H{i + 2}: input- and output-referenced results differ by {v:.2f} (need <= {SPREAD_MAX:g})"
        for i, (v, o) in enumerate(zip(spread_h, off_h)) if o)
    if all(off_h) and n_above >= MIN_ABOVE_STEPS:
        reasons.append(f"{spread_why}: the circuit's own distortion is not reproduced by the model, so the "
                       "gain cell's share cannot be separated")
    enabled = not reasons
    if enabled and any(off_h):
        reasons.append(f"all other criteria met; {spread_why}: that harmonic is set to zero (the circuit's own "
                       "distortion there is not reproduced by the model)")
    steps = []
    for r, p2, p3 in zip(rows, f["p2"], f["p3"]):
        steps.append({**{k: r[k] for k in ("freq_hz", "step", "level_db", "gr_db", "amp", "sig2", "sig3", "spread2", "spread3")},
                      "h2_meas": r["h2_re"], "h2_pred": float(p2), "h2_quad": r["h2_im"],
                      "h3_meas": r["h3_re"], "h3_pred": float(p3), "h3_quad": r["h3_im"],
                      "h2_meas_dbc": _dbc(r["h2_re"]), "h2_pred_dbc": _dbc(p2),
                      "h3_meas_dbc": _dbc(r["h3_re"]), "h3_pred_dbc": _dbc(p3)})
    per_carrier: dict[str, Any] = {}
    for fc in base["carriers_hz"]:
        sub = [r for r in rows if r["freq_hz"] == fc]
        if len(sub) >= 4:
            q = _fit_rows(sub)
            per_carrier[f"{fc:g}"] = {"k2": [float(v) for v in q["k2"]], "k3": [float(v) for v in q["k3"]],
                                      "n_steps": len(sub)}
    fk2, fk3 = [float(v) for v in f["k2"]], [float(v) for v in f["k3"]]
    uk2 = fk2 if enabled and not off_h[0] else [0.0, 0.0]
    uk3 = fk3 if enabled and not off_h[1] else [0.0, 0.0]
    base.update(
        enabled=bool(enabled), reasons=reasons or ["all criteria met"],
        k2=uk2, k3=uk3, harmonics_off=[f"H{i + 2}" for i, o in enumerate(off_h) if o] if enabled else [],
        spread_h2=float(spread_h[0]), spread_h3=float(spread_h[1]),
        fit_k2=fk2, fit_k3=fk3,
        k2_se=[float(v) for v in f["se2"]], k3_se=[float(v) for v in f["se3"]],
        explained=float(explained), quad_ratio=float(quad_ratio), spread_ratio=float(spread_ratio),
        quad_rms_dbc=_dbc(math.sqrt(float(np.mean(np.concatenate([im2[act] ** 2, im3[act] ** 2])))))
        if n_act else None,
        n_steps=len(rows), n_active_steps=n_act, n_above_floor=n_above,
        steps=steps, per_carrier=per_carrier,
        model_fields={"gr_dist_enabled": bool(enabled),
                      "gr_dist_k2": uk2,
                      "gr_dist_k3": uk3,
                      "gr_dist_dc_hz": DC_HZ_DEFAULT},
    )
    return base


def carrier_check(rows: list[dict[str, Any]], tol: float = CONSISTENCY_TOL) -> dict[str, Any]:
    """Do the carriers agree? Each carrier is fitted on its own; c2 and c3 are compared at
    G = 5 and 10 dB. They disagree when, for any of them, (max - min) / max(|max|, |min|) > tol
    among the carriers whose own value is more than ``CHECK_SE_MIN`` standard errors from zero (a clean
    unit has nothing to compare, so it never reads as 'disagreeing')."""
    freqs = sorted({r["freq_hz"] for r in rows})
    per: dict[str, Any] = {}
    se: dict[str, dict[str, float]] = {}
    for fc in freqs:
        sub = [r for r in rows if r["freq_hz"] == fc]
        if len(sub) < 4:
            continue
        q = _fit_rows(sub)
        vals, ses = {}, {}
        for g in CHECK_G_DB:
            x = np.array([g, g * g])
            for h, k, cov in ((2, q["k2"], q["cov2"]), (3, q["k3"], q["cov3"])):
                vals[f"c{h}@{g:g}"] = float(k @ x)
                ses[f"c{h}@{g:g}"] = float(math.sqrt(max(x @ cov @ x, 0.0)))
        per[f"{fc:g}"] = vals
        se[f"{fc:g}"] = ses
    worst = 0.0
    for key in (f"c{h}@{g:g}" for h in (2, 3) for g in CHECK_G_DB):
        # only carriers whose own value is resolved (more than CHECK_SE_MIN standard errors from 0)
        v = [d[key] for fk, d in per.items() if abs(d[key]) > CHECK_SE_MIN * se[fk][key]]
        if len(v) >= 2:
            m = max(abs(x) for x in v)
            if m > 0:
                worst = max(worst, (max(v) - min(v)) / m)
    return {"consistent": bool(worst <= tol), "max_relative_spread": float(worst), "tolerance": tol,
            "per_carrier": per}


def gr_distortion_fit(dist: dict[str, Any], model: Optional[CompressorParams] = None,
                      method: str = "auto", carriers: Optional[list[float]] = None,
                      reference: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Fit k2 and k3 of the Revision 8 contract (see the module note).

    ``reference``: analysis of the reference model on the same probe (``reference_analysis``), whose
    harmonics are subtracted. When no carriers are chosen, the carriers are checked against each other;
    if they disagree beyond ``CONSISTENCY_TOL`` a warning is given and only the carriers >= 500 Hz
    are used (a low carrier carries the gain ripple of the detector)."""
    rows, used = collect_points(dist, model, method, carriers, reference)
    res = _fit_core(rows, used)
    res["reference_subtracted"] = reference is not None
    res["g_rested_db"] = {f"{c['freq_hz']:g}": rested_gr_db(model, c, int(dist.get("sample_rate", 48000)))
                          for c in dist["carriers"]}
    warnings: list[str] = []
    if model is None:
        warnings.append("no model given: the model input gain is taken as 0 dB and the GR as relative "
                        "to the rested gain")
    if reference is None:
        warnings.append("no reference render subtracted: the model's own harmonics (gain ripple, output "
                        "stage) are counted as gain-reduction distortion")
    if carriers is None:
        chk = carrier_check(rows)
        res["carrier_check"] = chk
        if not chk["consistent"]:
            high = sorted({r["freq_hz"] for r in rows if r["freq_hz"] >= HIGH_CARRIER_HZ})
            if high and len(high) < len(res["carriers_hz"]):
                warnings.append(f"carriers disagree (spread {chk['max_relative_spread']:.2f} > "
                                f"{chk['tolerance']:g}); using carriers >= {HIGH_CARRIER_HZ:g} Hz "
                                f"({', '.join(f'{f:g}' for f in high)})")
                sub_rows = [r for r in rows if r["freq_hz"] in high]
                res = _fit_core(sub_rows, used)
                res["reference_subtracted"] = reference is not None
                res["carrier_fallback"] = True
                res["carrier_check"] = chk
                res["g_rested_db"] = {f"{c['freq_hz']:g}": rested_gr_db(model, c, int(dist.get("sample_rate", 48000)))
                                      for c in dist["carriers"]}
            else:
                warnings.append(f"carriers disagree (spread {chk['max_relative_spread']:.2f}) and no "
                                f"carrier >= {HIGH_CARRIER_HZ:g} Hz is available to fall back to")
    if used == "m2":
        circ = circuit_distortion(dist, carriers)
        if model is not None and str(getattr(model, "output_stage", "none")) != "none":
            circ = dict(circ, present=True,
                        why=((circ.get("why") + "; ") if circ.get("why") else "") + "the model has an output stage")
        res["circuit_distortion"] = circ
        if circ["present"] and res.get("enabled"):
            # Method 2 extrapolates the circuit term in input level; with a real output stage the residue
            # grows with GR and is in phase, so it looks exactly like GR distortion unless the reference
            # model is bit-exact. Only a bypass take (method 1) can separate them.
            res["enabled"] = False
            res["reasons"] = ["single take with output-stage distortion: record a bypass take "
                              "(compressor out) to measure GR distortion"]
            res["k2"], res["k3"] = [0.0, 0.0], [0.0, 0.0]
            res["model_fields"] = dict(res["model_fields"], gr_dist_enabled=False,
                                       gr_dist_k2=[0.0, 0.0], gr_dist_k3=[0.0, 0.0])
    res["warnings"] = warnings
    return res


SPREAD_MAX = 0.25        # method 1: largest m1_in / m1_out disagreement relative to the harmonics
CIRCUIT_MIN_REL = 1e-4      # -80 dBc: below this the circuit's own distortion cannot fake GR distortion
CIRCUIT_SIGMA = 3.0


def circuit_distortion(dist: dict[str, Any], carriers: Optional[list[float]] = None) -> dict[str, Any]:
    """Does the unit distort below the threshold (amplifier / output stage)? Checked on the raw
    harmonics of the loudest sub-threshold steps (the steps method 2 extrapolates from): H2 or H3
    above ``CIRCUIT_SIGMA`` x the noise and above ``CIRCUIT_MIN_REL``."""
    worst = 0.0
    hits = []
    for c in dist.get("carriers", []):
        if carriers is not None and float(c["freq_hz"]) not in carriers:
            continue
        sub = [s for s in c.get("steps", []) if float(s.get("rel_threshold_db", 0.0)) <= -4.0
               and len(s.get("h_re", [])) >= 3]
        for s in sub[-3:]:
            for k in (1, 2):
                mag = math.hypot(float(s["h_re"][k]), float(s["h_im"][k]))
                nz = 0.0
                if "noise_abs_h" in s and float(s.get("a1", 0.0)) > 0.0:
                    nz = float(s["noise_abs_h"][k]) / float(s["a1"])
                if mag > max(CIRCUIT_MIN_REL, CIRCUIT_SIGMA * nz):
                    hits.append({"freq_hz": float(c["freq_hz"]), "step": int(s["step"]), "harmonic": k + 1,
                                 "rel_db": round(20.0 * math.log10(mag), 1)})
                worst = max(worst, mag)
    return {"present": bool(hits), "hits": hits[:6],
            "worst_rel_db": round(20.0 * math.log10(worst), 1) if worst > 0 else None,
            "why": "sub-threshold H2/H3 above the noise" if hits else ""}


NOISE_SEED = 20240611


def noise_sigmas(dist: dict[str, Any], manifest: dict[str, Any], sr: int) -> Optional[list[float]]:
    """White-noise rms (linear, per carrier) whose estimator floor equals the unit's measured one.

    The probe estimator sees white noise of rms sigma as sqrt(6 / n) * sigma per harmonic bin (Hann
    window of n samples), so the unit's per-carrier ``noise.rss_dbfs`` over harmonics 2..nh gives
    sigma = rss * sqrt(n / (6 * (nh - 1))). None when the unit has no noise measurement."""
    out = []
    for c in dist["carriers"]:
        nz = c.get("noise")
        if not nz:
            return None
        n, nh = int(c["window_samples"]), int(c["harmonics"])
        out.append(10.0 ** (nz["rss_dbfs"] / 20.0) * math.sqrt(n / (6.0 * max(nh - 1, 1))))
    return out


def add_matched_noise(y: np.ndarray, manifest: dict[str, Any], sr: int, sigma: list[float],
                      seed: int) -> np.ndarray:
    """Add white noise to a rendered take: carrier ci's steps get sigma[ci], everything else (the
    silences the floor is measured in included) the median sigma. Fixed seed."""
    rng = np.random.default_rng(seed)
    y = np.array(y, dtype=float, copy=True)
    base = float(np.median(sigma))
    amp = np.full(y.shape[0], base)
    for sg in manifest["segments"]:
        if sg.get("kind") == "stair_step":
            a = int(round(sg["start"] * sr))
            b = int(round((sg["start"] + sg["duration"]) * sr))
            amp[a:b] = sigma[int(sg["carrier_index"])]
    noise = rng.standard_normal(y.shape[0]) * amp
    return y + (noise[:, None] if y.ndim == 2 else noise)


def reference_analysis(dist: dict[str, Any], model: CompressorParams, workdir: str | Path,
                       match_probe_settings: bool = True, match_noise: bool = True) -> dict[str, Any]:
    """Render the distortion probe of ``dist`` through the reference model (gain-reduction
    distortion off) and analyse it like the unit: a compressed render and a bypass render (the same
    model with its threshold out of reach, so that method 1 has its bypass take), both through
    ``analyze_distortion``. With ``match_probe_settings`` a single-release model gets the probe's
    recommended attack and release (the settings the unit was recorded at). With ``match_noise`` white noise
    is added to both renders, per carrier at the level of the unit's measured floor (fixed seeds): the
    single-take analysis weights its circuit-term extrapolation by the noise, so a noise-free
    reference would not cancel a saturating output stage."""
    import dataclasses
    from .audio import read_wav, write_wav
    from .distortion_probe import analyze_distortion
    from .model import UniversalCompressor
    probe = Path(dist["probe"])
    manifest_path = probe.with_name("probe.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    x, sr = read_wav(probe)
    p = dataclasses.replace(model, gr_dist_enabled=False, gr_dist_k2=[0.0, 0.0], gr_dist_k3=[0.0, 0.0])
    cfg = manifest.get("config", {})
    if match_probe_settings and p.release_mode == "single" and not p.release_behaviours:
        p = dataclasses.replace(p, attack_ms=float(cfg.get("recommended_attack_ms", p.attack_ms)),
                                release_ms=float(cfg.get("recommended_release_s", p.release_ms / 1000.0)) * 1000.0)
    byp = dataclasses.replace(p, threshold_db=200.0, curve=[], knee_db=0.0)
    out = Path(workdir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    sigma = noise_sigmas(dist, manifest, sr) if match_noise else None
    for name, m, seed in (("ref_comp", p, NOISE_SEED), ("ref_bypass", byp, NOISE_SEED + 1)):
        y, _ = UniversalCompressor(m, sr, 1).process(x[:, :1])
        if sigma is not None:
            y = add_matched_noise(y, manifest, sr, sigma, seed)
        paths[name] = out / f"{name}.wav"
        write_wav(paths[name], y, sr)
    return analyze_distortion(probe, paths["ref_comp"], manifest_path, paths["ref_bypass"])


def load_distortion(path: str | Path) -> dict[str, Any]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("kind") != "complens_distortion":
        raise ValueError(f"{path}: not a distortion analysis (distortion.json)")
    return d


def save_gr_distortion_fit(res: dict[str, Any], out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "gr_distortion_fit.json"
    p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return p
