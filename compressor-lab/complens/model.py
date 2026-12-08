"""Universal compressor model.

This is the reference implementation used for fitting and validation. The C++
and SNEX exporters emit the same algorithm with the fitted constants baked in
or exposed as parameters.
"""

from __future__ import annotations

import json
import math
import dataclasses
from dataclasses import MISSING, asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .audio import EPS, db_to_lin


# ---------------------------------------------------------------------------
# biquad
# ---------------------------------------------------------------------------

@dataclass
class BiquadSpec:
    kind: str = "highpass"       # highpass, lowpass, peaking, lowshelf, highshelf, tilt
    freq_hz: float = 20.0
    q: float = 0.707
    gain_db: float = 0.0

    def coefficients(self, sample_rate: int) -> tuple[float, float, float, float, float]:
        f = float(np.clip(self.freq_hz, 1.0, sample_rate * 0.49))
        q = max(0.05, float(self.q))
        w0 = 2.0 * math.pi * f / sample_rate
        cw = math.cos(w0)
        sw = math.sin(w0)
        alpha = sw / (2.0 * q)
        A = 10.0 ** (self.gain_db / 40.0)
        kind = self.kind.lower()
        if kind == "lowpass":
            b0 = (1.0 - cw) * 0.5
            b1 = 1.0 - cw
            b2 = b0
            a0 = 1.0 + alpha
            a1 = -2.0 * cw
            a2 = 1.0 - alpha
        elif kind == "highpass":
            b0 = (1.0 + cw) * 0.5
            b1 = -(1.0 + cw)
            b2 = b0
            a0 = 1.0 + alpha
            a1 = -2.0 * cw
            a2 = 1.0 - alpha
        elif kind == "peaking":
            b0 = 1.0 + alpha * A
            b1 = -2.0 * cw
            b2 = 1.0 - alpha * A
            a0 = 1.0 + alpha / A
            a1 = -2.0 * cw
            a2 = 1.0 - alpha / A
        elif kind == "lowshelf":
            sq = 2.0 * math.sqrt(A) * alpha
            b0 = A * ((A + 1.0) - (A - 1.0) * cw + sq)
            b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cw)
            b2 = A * ((A + 1.0) - (A - 1.0) * cw - sq)
            a0 = (A + 1.0) + (A - 1.0) * cw + sq
            a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cw)
            a2 = (A + 1.0) + (A - 1.0) * cw - sq
        elif kind == "highshelf":
            sq = 2.0 * math.sqrt(A) * alpha
            b0 = A * ((A + 1.0) + (A - 1.0) * cw + sq)
            b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cw)
            b2 = A * ((A + 1.0) + (A - 1.0) * cw - sq)
            a0 = (A + 1.0) - (A - 1.0) * cw + sq
            a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cw)
            a2 = (A + 1.0) - (A - 1.0) * cw - sq
        else:
            raise ValueError(f"unknown biquad kind: {self.kind}")
        return b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0


class Biquad:
    __slots__ = ("b0", "b1", "b2", "a1", "a2", "z1", "z2")

    def __init__(self, spec: BiquadSpec, sample_rate: int):
        self.b0, self.b1, self.b2, self.a1, self.a2 = spec.coefficients(sample_rate)
        self.z1 = 0.0
        self.z2 = 0.0

    def reset(self) -> None:
        self.z1 = 0.0
        self.z2 = 0.0

    def process(self, x: float) -> float:
        # Transposed direct form II.
        y = self.b0 * x + self.z1
        self.z1 = self.b1 * x - self.a1 * y + self.z2
        self.z2 = self.b2 * x - self.a2 * y
        return y


# ---------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------

@dataclass
class CompressorParams:
    name: str = "universal"
    topology: str = "feedforward"          # feedforward | feedback
    detector: str = "peak"                 # peak | rms
    rms_window_ms: float = 10.0
    detector_release_ms: float = 5.0        # peak-hold smoothing (peak mode only)
    attack_ms: float = 10.0
    release_ms: float = 100.0
    release_lin_db_s: float = 0.0          # linear-in-dB release rate (single/program modes), 0 = off
    release_mode: str = "single"           # single | program | dual | auto | opto
    release_taus_ms: list[list[float]] = field(default_factory=list)  # [[gr_db, tau_ms], ...]
    release_fast_ms: float = 0.0
    release_slow_ms: float = 0.0
    release_fast_fraction: float = 0.5
    release_memory_ms: float = 0.0         # auto mode: slow follower of GR
    release_auto_depth: float = 0.0        # auto mode: maximum slow-release weight
    release_auto_curve: float = 1.0        # auto mode: memory -> weight exponent
    # "opto" release mode (optical cells with exposure memory). GR is the sum of
    # K parallel branches, K = len(opto_weights) (2 or 3). Branch i follows
    # w_i * target: charging time constant opto_charge_ms[i], release time
    # constant opto_release_ms[i]. Branch 0 charges with attack_ms, so
    # opto_charge_ms[0] is ignored (the fitter stores attack_ms there). The
    # weights sum to 1. opto_dose_k > 0 stretches the release time constant of
    # branch 0 by (1 + k * y_last / (w_last * OPTO_DOSE_REF_DB)), where y_last
    # is the state of the slowest (last) branch. Hold, release_ms,
    # release_lin_db_s and the dual/auto fields are ignored in this mode.
    # Optional attack refinements (all 0 / False = the plain recursion, bit-identical):
    # opto_level_k > 0 divides branch 0's charge time constant by
    # (1 + k * max(w_0 * target - y_0, 0) / OPTO_DOSE_REF_DB) (a larger overshoot charges
    # faster); opto_hist_k > 0 divides it further by (1 + k_hist * m), m = y_last /
    # (w_last * OPTO_DOSE_REF_DB) (the fill of the slowest branch, as in the dose term);
    # opto_hist_mid applies the same history factor to the charge of the branches between
    # the first and the last; opto_creep >= 0 raises the slowest branch's target to
    # w_last * target * (1 + creep) so long exposure can exceed the static curve.
    opto_weights: list[float] = field(default_factory=list)
    opto_charge_ms: list[float] = field(default_factory=list)
    opto_release_ms: list[float] = field(default_factory=list)
    opto_dose_k: float = 0.0
    opto_level_k: float = 0.0
    opto_hist_k: float = 0.0
    opto_hist_mid: bool = False
    opto_creep: float = 0.0
    # opto_combine "max": GR is the largest branch state instead of their sum (the branches
    # then follow w_i * target with weights that need not sum to 1; SSL-style parallel
    # fast / slow release). "sum" (default) is the plain recursion, bit-identical.
    opto_combine: str = "sum"
    # opto_lin_db_s > 0: the slowest (last) branch also releases linearly in dB, at this rate,
    # on top of its exponential (the combined law of the single mode); 0 = off, bit-identical.
    opto_lin_db_s: float = 0.0
    hold_ms: float = 0.0
    # Switchable release (Revision 7). {name: block} with name in RELEASE_BEHAVIOUR_NAMES
    # ("fixed", "auto", "opto"). A block holds the release fields of one behaviour
    # (RELEASE_BLOCK_FIELDS: release_mode and its tau / lin / hold fields, the opto_* fields
    # and an optional attack_ms override) plus metadata ``measured`` (bool), ``source``
    # (take id or "inferred") and ``fit`` (metrics). ``release_default`` names the behaviour
    # active at load. Empty dict = the single behaviour given by the top-level release
    # fields, bit-identical to a model without this field. With blocks present the
    # top-level release fields are ignored for rendering (see ``behaviour_params``).
    release_behaviours: dict[str, dict[str, Any]] = field(default_factory=dict)
    release_default: str = ""
    threshold_db: float = -20.0
    ratio: float = 4.0
    knee_db: float = 0.0
    knee_shape: str = "quadratic"          # quadratic | hard | smooth
    curve: list[list[float]] = field(default_factory=list)  # [[over_db, gr_db], ...]
    ratio_curve: list[list[float]] = field(default_factory=list)  # [[over_db, ratio], ...]
    ratio_ref: float = 0.0                 # ratio at which `curve` was measured
    knee_ref: float = 0.0                  # knee at which `curve` was measured
    # Hysteresis (Revision 8): width h (dB) of a play (backlash) operator on the detector level
    # in dB, per channel, after the stereo link and before the gain computer:
    # lvl_eff = min(max(lvl_eff, lvl_db - h/2), lvl_db + h/2), initialised to the first sample's
    # level. 0 = off, bit-identical to a model without the operator. Only a FITTED value may be
    # here (fit_hysteresis result): ``hysteresis_fitted`` marks it. Migration on load
    # (``from_dict`` / ``load_params``): a model JSON that has ``hysteresis_db`` but not
    # ``hysteresis_fitted: true`` (every model written before Revision 8, where the field was the
    # analyser's apparent staircase loop) has that value moved to ``apparent_hysteresis_db`` and
    # ``hysteresis_db`` set to 0, so it renders exactly as before. ``to_dict`` / ``save_params``
    # write ``hysteresis_fitted: true`` whenever ``hysteresis_db`` is non-zero.
    hysteresis_db: float = 0.0
    hysteresis_fitted: bool = False
    # The analyser's apparent loop width from the main-probe staircase (dB): includes slow release
    # and memory, a conservative indicator. Reported only, never applied by the DSP.
    apparent_hysteresis_db: float = 0.0
    makeup_db: float = 0.0
    auto_makeup: float = 0.0             # dB of output gain per dB of GR
    input_gain_db: float = 0.0
    output_gain_db: float = 0.0
    mix: float = 1.0
    sidechain_source: str = "input"        # input | output | external
    sidechain_filters: list[dict[str, Any]] = field(default_factory=list)
    stereo_link: str = "max"               # max | mean | sum | independent
    output_stage: str = "none"             # none | tanh | table | clip
    output_drive: float = 1.0
    clip_level: float = 1.0
    output_table: list[float] = field(default_factory=list)
    output_table_range: float = 1.0
    input_trim_db: float = 0.0
    latency_samples: int = 0
    # Gain-reduction distortion (Revision 8). In the gain cell, with v = g * x (the gain-reduced
    # signal before makeup, mix and the output stage) and G the current GR in dB (>= 0):
    # c2 = k2[0]*G + k2[1]*G^2, c3 = k3[0]*G + k3[1]*G^2, d = c2*v^2 + c3*v^3; d passes a
    # one-pole DC blocker at gr_dist_dc_hz and the cell output is v + d. For a sine of amplitude
    # A at the cell: relative H2 = c2*A/2, relative H3 = c3*A^2/4. Disabled (gr_dist_enabled
    # False, the runtime toggle) or all coefficients 0 = bit-identical to a model without it.
    gr_dist_enabled: bool = False
    gr_dist_k2: list[float] = field(default_factory=lambda: [0.0, 0.0])
    gr_dist_k3: list[float] = field(default_factory=lambda: [0.0, 0.0])
    gr_dist_dc_hz: float = 5.0
    # Analogue Stereo (Revision 9): per-channel component-tolerance variant. ``analog_stereo`` is
    # the default of the runtime switch (off); ``analog_tolerance`` (0 = no variant) and
    # ``analog_seed`` record how ``analog_offsets`` was made (complens/analog_stereo.py);
    # ``analog_offsets`` = {"L": {...}, "R": {...}} with the nine terms of ANALOG_TERMS (empty =
    # no variant). With the switch off, or without offsets, the output is bit-identical to a model
    # without these fields. Channel 0 of a stream of 2 or more channels is L, channel 1 is R.
    analog_stereo: bool = False
    analog_tolerance: float = 0.0
    analog_seed: int = 0
    analog_offsets: dict[str, dict[str, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.release_behaviours or self.release_default:
            validate_release_behaviours(self)
        validate_analog_offsets(self.analog_offsets)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if float(d.get("hysteresis_db", 0.0)) != 0.0:
            d["hysteresis_fitted"] = True      # a written non-zero hysteresis is a fitted one
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CompressorParams":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        clean = {k: v for k, v in data.items() if k in known}
        if "hysteresis_db" in clean and not clean.get("hysteresis_fitted", False):
            # Migration: an unflagged hysteresis_db is the analyser's apparent loop.
            old = float(clean["hysteresis_db"])
            if old != 0.0:
                clean.setdefault("apparent_hysteresis_db", old)
            clean["hysteresis_db"] = 0.0
        return cls(**clean)


def soft_knee_gr(over_db: float, ratio: float, knee_db: float,
                 shape: str = "quadratic") -> float:
    """Gain reduction in dB for an over-threshold amount."""
    if ratio <= 1.0:
        return 0.0
    slope = 1.0 - 1.0 / ratio
    if knee_db <= 0.0 or shape == "hard":
        return max(0.0, over_db) * slope
    half = knee_db * 0.5
    if shape == "smooth":
        # C1-continuous softplus-like knee. knee_db is the 10-90 % width.
        # Use a logistic blend around the threshold.
        k = 4.0 / max(knee_db, 0.01)
        # Integral of a logistic transition, normalised so that far above
        # threshold the asymptote is the hard-knee line.
        z = np.clip(over_db * k, -60.0, 60.0)
        return slope * (math.log1p(math.exp(z)) / k)
    if over_db <= -half:
        return 0.0
    if over_db >= half:
        return (over_db - half) * slope + half * slope
    # Classic quadratic knee: GR is continuous and has zero slope at -half.
    return slope * (over_db + half) ** 2 / (2.0 * max(knee_db, EPS))


def curve_gr(over_db: float, curve: list[list[float]]) -> float:
    if not curve:
        return 0.0
    xs = np.asarray([p[0] for p in curve], dtype=np.float64)
    ys = np.asarray([p[1] for p in curve], dtype=np.float64)
    return float(np.interp(over_db, xs, ys, left=0.0, right=ys[-1]))


def target_gr(level_db: float, p: CompressorParams) -> float:
    over = level_db - p.threshold_db
    if not p.curve:
        return soft_knee_gr(over, p.ratio, p.knee_db, p.knee_shape)

    # The measured curve is the "personality". The ratio and knee controls
    # trim it instead of replacing it outright.
    ref_ratio = p.ratio_ref if p.ratio_ref > 1.001 else p.ratio
    ref_denom = max(1.0 - 1.0 / max(ref_ratio, 1.001), 1e-6)
    scale = (1.0 - 1.0 / max(p.ratio, 1.001)) / ref_denom
    curve_part = curve_gr(over, p.curve) * scale

    ref_knee = p.knee_ref if p.knee_ref > 0.01 else p.knee_db
    if abs(p.knee_db - ref_knee) < 0.01:
        return max(0.0, curve_part)
    # Blend towards the parametric knee when the user moves the knee control.
    w = float(np.clip(abs(p.knee_db - ref_knee) / max(ref_knee, 4.0), 0.0, 1.0))
    param_part = soft_knee_gr(over, p.ratio, p.knee_db, p.knee_shape)
    return max(0.0, curve_part * (1.0 - w) + param_part * w)


# ---------------------------------------------------------------------------
# opto release (parallel branches with exposure memory)
# ---------------------------------------------------------------------------

OPTO_DOSE_REF_DB = 10.0      # reference GR (dB) that normalises the dose stretch


def opto_branch_count(p: CompressorParams) -> int:
    """Number of opto branches; validates the three lists when the mode is opto."""
    k = len(p.opto_weights)
    if p.release_mode != "opto":
        return max(k, 1)
    if k < 1 or len(p.opto_charge_ms) != k or len(p.opto_release_ms) != k:
        raise ValueError("release_mode 'opto' needs opto_weights, opto_charge_ms and "
                         "opto_release_ms of equal length >= 1")
    if p.opto_dose_k > 0.0 and k < 2:
        raise ValueError("opto_dose_k > 0 needs at least two branches")
    if (p.opto_hist_k > 0.0 or p.opto_hist_mid) and k < 2:
        raise ValueError("opto_hist_k / opto_hist_mid need at least two branches")
    if p.opto_level_k < 0.0 or p.opto_hist_k < 0.0 or p.opto_creep < 0.0:
        raise ValueError("opto_level_k, opto_hist_k and opto_creep must be >= 0")
    if p.opto_combine not in ("sum", "max"):
        raise ValueError("opto_combine must be 'sum' or 'max'")
    if p.opto_lin_db_s < 0.0 or (p.opto_lin_db_s > 0.0 and k < 2):
        raise ValueError("opto_lin_db_s must be >= 0 and needs at least two branches")
    return k


def opto_coeffs(p: CompressorParams, rate: float) -> tuple[list[float], list[float], list[float],
                                                          float, float, float]:
    """Per-step coefficients at ``rate`` Hz: (w, charge, release, tau_r0_steps, k_dose, w_last_ref).

    ``charge[i]`` / ``release[i]`` are the one-pole step fractions 1 - exp(-1/(tau*rate)).
    Branch 0 charges with ``attack_ms``. Used by the audio-rate model and by the
    control-rate simulation so both evaluate the same recursion.
    """
    k = opto_branch_count(p)
    w = [float(v) for v in p.opto_weights]
    tc = [float(p.attack_ms)] + [float(v) for v in p.opto_charge_ms[1:]]
    tr = [float(v) for v in p.opto_release_ms]
    ac = [-math.expm1(-1.0 / max(t * 0.001 * rate, 1.0)) for t in tc]
    ar = [-math.expm1(-1.0 / max(t * 0.001 * rate, 1.0)) for t in tr]
    tr0 = max(tr[0] * 0.001 * rate, 1.0)
    wref = max(w[k - 1] * OPTO_DOSE_REF_DB, 1e-6)
    return w, ac, ar, tr0, float(p.opto_dose_k), wref


def opto_ext(p: CompressorParams, rate: float) -> Optional[tuple[float, float, float, bool, float]]:
    """Coefficients of the optional attack refinements at ``rate`` Hz, or None when all are off.

    Returns (ta, level_k, hist_k, hist_mid, creep) with ``ta`` the branch-0 attack time
    constant in steps (the same clamp as ``opto_coeffs``). None keeps ``opto_step`` on its
    original code path.
    """
    if p.opto_level_k <= 0.0 and p.opto_hist_k <= 0.0 and not p.opto_hist_mid and p.opto_creep <= 0.0:
        return None
    ta = max(float(p.attack_ms) * 0.001 * rate, 1.0)
    return (ta, float(p.opto_level_k), float(p.opto_hist_k), bool(p.opto_hist_mid), float(p.opto_creep))


def opto_step(y: list[float], tgt: float, w: list[float], ac: list[float], ar: list[float],
              tr0: float, dose_k: float, wref: float,
              ext: Optional[tuple[float, float, float, bool, float]] = None,
              use_max: bool = False, lin: float = 0.0) -> float:
    """One sample of the opto recursion. Updates ``y`` in place, returns GR (dB).

    ``use_max`` combines the branches with max instead of the sum (``opto_combine``);
    ``lin`` (dB per step) is the extra linear release of the last branch (``opto_lin_db_s``)."""
    n = len(y)
    if dose_k > 0.0:
        ar0 = -math.expm1(-1.0 / (tr0 * (1.0 + dose_k * y[n - 1] / wref)))
    else:
        ar0 = ar[0]
    total = 0.0
    if ext is None:
        for i in range(n):
            t = w[i] * tgt
            yi = y[i]
            if t > yi:
                yi += (t - yi) * ac[i]
            else:
                yi += (t - yi) * (ar0 if i == 0 else ar[i])
                if lin > 0.0 and i == n - 1:
                    yi = max(yi - lin, t)
            y[i] = yi
            total = max(total, yi) if use_max else total + yi
        return total
    ta, lvl_k, hist_k, hist_mid, creep = ext
    hf = 1.0 + hist_k * (y[n - 1] / wref) if hist_k > 0.0 else 1.0
    for i in range(n):
        t = w[i] * tgt
        if i == n - 1 and creep > 0.0:
            t *= 1.0 + creep
        yi = y[i]
        if t > yi:
            if i == 0:
                f = hf
                if lvl_k > 0.0:
                    f *= 1.0 + lvl_k * (t - yi) / OPTO_DOSE_REF_DB
                a = ac[0] if f == 1.0 else -math.expm1(-f / ta)
            elif hist_mid and i < n - 1 and hf != 1.0:
                a = -math.expm1(math.log1p(-ac[i]) * hf)
            else:
                a = ac[i]
            yi += (t - yi) * a
        else:
            yi += (t - yi) * (ar0 if i == 0 else ar[i])
            if lin > 0.0 and i == n - 1:
                yi = max(yi - lin, t)
        y[i] = yi
        total = max(total, yi) if use_max else total + yi
    return total


def sine_detector_offset_db(p: CompressorParams, sample_rate: int, freq_hz: float = 1000.0) -> float:
    """Level offset (dB) the sidechain filters and peak detector apply to a steady sine.

    The static curve is defined on the sine peak level; the audio-rate peak
    detector reads slightly below it (peak release ripple, about -0.2 dB at
    5 ms / 1 kHz). The control-rate simulation adds this offset so both agree.
    Returns 0 for the RMS detector (not modelled here).
    """
    if p.detector == "rms":
        return 0.0
    sr = sample_rate
    n = int(sr * 0.5)
    t = np.arange(n, dtype=np.float64) / sr
    x = np.sin(2.0 * np.pi * freq_hz * t)
    filters = [Biquad(BiquadSpec(**f), sr) for f in p.sidechain_filters]
    peak_release = math.exp(-1.0 / max(p.detector_release_ms * 0.001 * sr, 1.0))
    det = 0.0
    vals = np.empty(n, dtype=np.float64)
    for i in range(n):
        s = float(x[i])
        for bq in filters:
            s = bq.process(s)
        v = abs(s)
        det = v if v >= det else peak_release * det + (1.0 - peak_release) * v
        vals[i] = det
    return float(20.0 * math.log10(max(float(np.mean(vals[n // 2:])), 1e-12)))


# ---------------------------------------------------------------------------
# switchable release (release behaviours)
# ---------------------------------------------------------------------------

RELEASE_BEHAVIOUR_NAMES = ("fixed", "auto", "opto")
RELEASE_MODES = ("single", "program", "dual", "auto", "opto")
# Release-related fields that a behaviour block may hold. ``attack_ms`` is an optional
# override (absent = the top-level attack_ms).
RELEASE_BLOCK_FIELDS = (
    "release_mode", "release_ms", "release_lin_db_s", "release_taus_ms", "release_fast_ms",
    "release_slow_ms", "release_fast_fraction", "release_memory_ms", "release_auto_depth",
    "release_auto_curve", "hold_ms", "opto_weights", "opto_charge_ms", "opto_release_ms",
    "opto_dose_k", "opto_level_k", "opto_hist_k", "opto_hist_mid", "opto_creep",
    "opto_combine", "opto_lin_db_s", "attack_ms",
)
RELEASE_BLOCK_META = ("measured", "source", "fit")
_RELEASE_LIST_FIELDS = ("release_taus_ms", "opto_weights", "opto_charge_ms", "opto_release_ms")
_RELEASE_STR_FIELDS = ("release_mode", "opto_combine")
_RELEASE_BOOL_FIELDS = ("opto_hist_mid",)


def _field_default(name: str) -> Any:
    f = CompressorParams.__dataclass_fields__[name]
    return f.default if f.default is not MISSING else f.default_factory()


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _resolve_block(p: CompressorParams, block: dict[str, Any]) -> CompressorParams:
    """``p`` with its release fields replaced by ``block`` (absent fields = dataclass default,
    attack_ms absent = p.attack_ms) and no behaviours."""
    kw: dict[str, Any] = {f: _field_default(f) for f in RELEASE_BLOCK_FIELDS if f != "attack_ms"}
    for k, v in block.items():
        if k in RELEASE_BLOCK_FIELDS:
            kw[k] = [list(x) if isinstance(x, (list, tuple)) else x for x in v] \
                if k in _RELEASE_LIST_FIELDS else v
    kw["release_behaviours"] = {}
    kw["release_default"] = ""
    return dataclasses.replace(p, **kw)


def behaviour_order(p: CompressorParams) -> list[str]:
    """Behaviour names in display order: measured ones first, then the inferred ones
    (stable within each group; the order of ``release_behaviours``)."""
    names = list(p.release_behaviours)
    return ([n for n in names if p.release_behaviours[n].get("measured", True)]
            + [n for n in names if not p.release_behaviours[n].get("measured", True)])


def default_behaviour(p: CompressorParams) -> str:
    """Name of the behaviour active at load ("" when the model has no behaviours)."""
    if not p.release_behaviours:
        return ""
    return p.release_default or behaviour_order(p)[0]


def validate_release_behaviours(p: CompressorParams) -> None:
    """Raise ValueError on a bad release_behaviours / release_default."""
    rb = p.release_behaviours
    if not isinstance(rb, dict):
        raise ValueError("release_behaviours must be a dict {name: block}")
    if not rb:
        if p.release_default:
            raise ValueError("release_default is set but release_behaviours is empty")
        return
    if len(rb) > len(RELEASE_BEHAVIOUR_NAMES):
        raise ValueError("release_behaviours holds at most 3 blocks")
    for name, block in rb.items():
        if name not in RELEASE_BEHAVIOUR_NAMES:
            raise ValueError(f"unknown release behaviour {name!r} (choose "
                             f"{', '.join(RELEASE_BEHAVIOUR_NAMES)})")
        if not isinstance(block, dict):
            raise ValueError(f"release behaviour {name!r}: block must be a dict")
        for k, v in block.items():
            if k in RELEASE_BLOCK_META:
                if k == "measured" and not isinstance(v, bool):
                    raise ValueError(f"release behaviour {name!r}: measured must be a bool")
                if k == "source" and not isinstance(v, str):
                    raise ValueError(f"release behaviour {name!r}: source must be a string")
                if k == "fit" and v is not None and not isinstance(v, dict):
                    raise ValueError(f"release behaviour {name!r}: fit must be a dict")
                continue
            if k not in RELEASE_BLOCK_FIELDS:
                raise ValueError(f"release behaviour {name!r}: unknown field {k!r}")
            if k in _RELEASE_STR_FIELDS:
                if not isinstance(v, str):
                    raise ValueError(f"release behaviour {name!r}: {k} must be a string")
            elif k in _RELEASE_BOOL_FIELDS:
                if not isinstance(v, bool):
                    raise ValueError(f"release behaviour {name!r}: {k} must be a bool")
            elif k in _RELEASE_LIST_FIELDS:
                if not isinstance(v, (list, tuple)):
                    raise ValueError(f"release behaviour {name!r}: {k} must be a list")
                for x in v:
                    items = list(x) if isinstance(x, (list, tuple)) else [x]
                    if (k == "release_taus_ms") != isinstance(x, (list, tuple)) \
                            or (k == "release_taus_ms" and len(items) != 2) \
                            or not all(_is_number(i) for i in items):
                        raise ValueError(f"release behaviour {name!r}: bad entry in {k}")
            elif not _is_number(v):
                raise ValueError(f"release behaviour {name!r}: {k} must be a finite number")
        r = _resolve_block(p, block)
        if r.release_mode not in RELEASE_MODES:
            raise ValueError(f"release behaviour {name!r}: unknown release_mode {r.release_mode!r}")
        if r.release_ms <= 0.0 or r.attack_ms <= 0.0:
            raise ValueError(f"release behaviour {name!r}: attack_ms and release_ms must be > 0")
        if r.release_lin_db_s < 0.0 or r.hold_ms < 0.0:
            raise ValueError(f"release behaviour {name!r}: release_lin_db_s and hold_ms must be >= 0")
        try:
            opto_branch_count(r)
        except ValueError as exc:
            raise ValueError(f"release behaviour {name!r}: {exc}") from None
    if p.release_default and p.release_default not in rb:
        raise ValueError(f"release_default {p.release_default!r} is not one of the behaviours "
                         f"({', '.join(rb)})")


def behaviour_params(p: CompressorParams, name: Optional[str] = None) -> CompressorParams:
    """The single-behaviour model that behaviour ``name`` (default: ``release_default``) renders
    as: ``p`` with the block's release fields (absent fields = dataclass defaults, absent
    attack_ms = the top-level one) and no behaviours. ``p`` itself when it has none."""
    if not p.release_behaviours:
        return p
    name = name or default_behaviour(p)
    if name not in p.release_behaviours:
        raise ValueError(f"unknown release behaviour {name!r} (have {', '.join(p.release_behaviours)})")
    return _resolve_block(p, p.release_behaviours[name])


def release_form(p: CompressorParams) -> str:
    """Release form a (single-behaviour) model renders with: single (also program and the
    dual/auto modes whose fast/slow times are not both set, as in the processors), dual,
    auto, opto_sum or opto_max."""
    if p.release_mode == "opto":
        return "opto_max" if p.opto_combine == "max" else "opto_sum"
    if p.release_mode == "dual" and p.release_fast_ms > 0.0 and p.release_slow_ms > 0.0:
        return "dual"
    if p.release_mode == "auto" and p.release_fast_ms > 0.0 and p.release_slow_ms > 0.0:
        return "auto"
    return "single"


def opto_structure(p: CompressorParams) -> tuple:
    """Variant structure of an opto model: branch count and which refinements are on."""
    return (len(p.opto_weights), p.opto_dose_k > 0.0, p.opto_hist_k > 0.0, bool(p.opto_hist_mid),
            p.opto_creep > 0.0, p.opto_level_k > 0.0, p.opto_lin_db_s > 0.0)


def opto_distribute(w: list[float], g: float, use_max: bool) -> list[float]:
    """Branch states whose combination is ``g`` with the shape of the static split w_i * target.

    sum form: y_i = g * w_i / sum(w);  max form: y_i = g * w_i / max(w). Both are the steady
    state split for the target that gives GR g (and satisfy y_i <= w_i * target whenever
    g <= target)."""
    n = len(w)
    ref = max(w) if use_max else sum(w)
    if ref > 1e-12:
        return [g * float(v) / ref for v in w]
    return [g if use_max else g / n] * n


def map_release_state(old: CompressorParams, new: CompressorParams, g: float,
                      opto_y: list[float]) -> tuple[float, float, float, float, list[float]]:
    """State of the ``new`` behaviour whose output GR is ``g`` (the GR of the ``old`` one).

    Returns (gr_fast, gr_slow, memory, hold, opto_y). The mapping per target form:

    * single (also program / lin): the state is gr = g; hold counter 0. The linear release
      has no state of its own.
    * dual: gr_fast = g * f, gr_slow = g * (1 - f), f = release_fast_fraction (so
      gr_fast + gr_slow = g and the split is the steady-state one); hold 0.
    * legacy auto: gr_fast = gr_slow = g, the memory follower = g (so the output is g for
      every memory weight); hold 0.
    * opto sum: if ``old`` is opto with the same variant structure (opto_structure: branch
      count and which of dose / level / hist / hist_mid / creep / lin are on) the branch
      states are carried (they hold the dose, history and creep state) and rescaled
      uniformly so that the new combiner gives exactly g; otherwise (and for every non-opto
      ``old``) the branches are set to g * w_i / sum(w).
    * opto max: same carry rule; otherwise y_i = g * w_i / max(w) (the largest branch = g).

    Non-opto -> non-opto switches leave the other forms' state untouched except for the above."""
    form = release_form(new)
    if form == "single":
        return 0.0, 0.0, 0.0, 0.0, [0.0]
    if form == "dual":
        f = float(np.clip(new.release_fast_fraction, 0.0, 1.0))
        return g * f, g * (1.0 - f), 0.0, 0.0, [0.0]
    if form == "auto":
        return g, g, g, 0.0, [0.0]
    use_max = form == "opto_max"
    w = [float(v) for v in new.opto_weights]
    if release_form(old).startswith("opto") and opto_structure(old) == opto_structure(new) \
            and len(opto_y) == len(w):
        cur = max(opto_y) if use_max else sum(opto_y)
        if cur > 1e-12:
            k = g / cur
            return 0.0, 0.0, 0.0, 0.0, [float(v) * k for v in opto_y]
    return 0.0, 0.0, 0.0, 0.0, opto_distribute(w, g, use_max)


def gr_dist_active(p: CompressorParams) -> bool:
    """True when the model carries a non-zero GR-distortion coefficient."""
    return any(float(v) != 0.0 for v in list(p.gr_dist_k2[:2]) + list(p.gr_dist_k3[:2]))


def gr_dist_coeffs(p: CompressorParams) -> tuple[float, float, float, float]:
    """(k2a, k2b, k3a, k3b) of the model (missing entries are 0)."""
    k2 = [float(v) for v in p.gr_dist_k2[:2]] + [0.0, 0.0]
    k3 = [float(v) for v in p.gr_dist_k3[:2]] + [0.0, 0.0]
    return k2[0], k2[1], k3[0], k3[1]


def gr_dist_dc_alpha(dc_hz: float, sample_rate: float) -> float:
    """One-pole DC-blocker coefficient: the blocker tracks the DC with a one-pole low pass of
    this step fraction and subtracts it (a high pass at ``dc_hz``); 0 = no blocking."""
    if not (dc_hz > 0.0):
        return 0.0
    return -math.expm1(-2.0 * math.pi * float(dc_hz) / float(sample_rate))


# ---------------------------------------------------------------------------
# analogue stereo (component-tolerance L/R variant)
# ---------------------------------------------------------------------------

# The nine per-channel terms of ``analog_offsets`` (see CompressorParams and
# complens/analog_stereo.py). threshold_db and gain_db are offsets in dB (neutral 0), the others
# are factors (neutral 1).
ANALOG_TERMS = ("threshold_db", "gr_scale", "gain_db", "attack_scale", "release_scale",
                "detector_scale", "gr_dist_scale", "drive_scale", "hyst_scale")
ANALOG_NEUTRAL = {"threshold_db": 0.0, "gr_scale": 1.0, "gain_db": 0.0, "attack_scale": 1.0,
                  "release_scale": 1.0, "detector_scale": 1.0, "gr_dist_scale": 1.0,
                  "drive_scale": 1.0, "hyst_scale": 1.0}
ANALOG_DB_TERMS = ("threshold_db", "gain_db")


def validate_analog_offsets(offsets: Any) -> None:
    """Raise ValueError unless ``offsets`` is {} or {"L": {...}, "R": {...}} with known, finite
    terms (missing terms are neutral; a factor must be > 0)."""
    if not isinstance(offsets, dict):
        raise ValueError("analog_offsets must be a dict {'L': {...}, 'R': {...}}")
    if not offsets:
        return
    if set(offsets) != {"L", "R"}:
        raise ValueError("analog_offsets must have exactly the keys 'L' and 'R'")
    for side, terms in offsets.items():
        if not isinstance(terms, dict):
            raise ValueError(f"analog_offsets[{side!r}] must be a dict")
        for k, v in terms.items():
            if k not in ANALOG_NEUTRAL:
                raise ValueError(f"analog_offsets[{side!r}]: unknown term {k!r}")
            if not _is_number(v):
                raise ValueError(f"analog_offsets[{side!r}][{k!r}] must be a finite number")
            if k not in ANALOG_DB_TERMS and float(v) <= 0.0:
                raise ValueError(f"analog_offsets[{side!r}][{k!r}] must be > 0")


def analog_channels(p: CompressorParams) -> Optional[list[dict[str, float]]]:
    """[L, R] dicts with all nine terms (missing = neutral), or None when the model has no offsets."""
    if not p.analog_offsets:
        return None
    return [{k: float(p.analog_offsets[side].get(k, ANALOG_NEUTRAL[k])) for k in ANALOG_TERMS}
            for side in ("L", "R")]


def analog_scaled_params(p: CompressorParams, off: dict[str, float]) -> CompressorParams:
    """Single-behaviour model ``p`` with the ballistics of one channel of the analogue variant:
    every attack-type time (attack_ms, opto_charge_ms) scaled by attack_scale, every release-type
    time (release_ms, release_taus_ms tau values, release_fast_ms, release_slow_ms,
    release_memory_ms, hold_ms, opto_release_ms) by release_scale, the linear release rates
    (release_lin_db_s, opto_lin_db_s) divided by it, and the detector times (rms_window_ms,
    detector_release_ms) scaled by detector_scale."""
    a = float(off["attack_scale"])
    r = float(off["release_scale"])
    d = float(off["detector_scale"])
    return dataclasses.replace(
        p,
        attack_ms=p.attack_ms * a,
        opto_charge_ms=[float(v) * a for v in p.opto_charge_ms],
        release_ms=p.release_ms * r,
        release_taus_ms=[[float(g), float(t) * r] for g, t in p.release_taus_ms],
        release_fast_ms=p.release_fast_ms * r,
        release_slow_ms=p.release_slow_ms * r,
        release_memory_ms=p.release_memory_ms * r,
        hold_ms=p.hold_ms * r,
        opto_release_ms=[float(v) * r for v in p.opto_release_ms],
        release_lin_db_s=p.release_lin_db_s / r,
        opto_lin_db_s=p.opto_lin_db_s / r,
        rms_window_ms=p.rms_window_ms * d,
        detector_release_ms=p.detector_release_ms * d)


class _Coefs:
    """Time-dependent coefficients of one channel: the shared set, or the set of one channel of
    the analogue variant. ``opto_args`` (when the release mode is opto) is the tail of the
    ``opto_step`` call: (w, ac, ar, tr0, dose, wref, ext, use_max, lin)."""
    __slots__ = ("p", "sr", "attack_coeff", "release_coeff", "release_lin_step",
                 "release_fast_coeff", "release_slow_coeff", "release_memory_coeff", "rms_alpha",
                 "peak_release", "hold_samples", "opto_args")

    def tau_ms(self, gr_db: float) -> float:
        p = self.p
        if p.release_mode == "program" and p.release_taus_ms:
            xs = np.asarray([x[0] for x in p.release_taus_ms], dtype=np.float64)
            ys = np.asarray([x[1] for x in p.release_taus_ms], dtype=np.float64)
            return float(np.interp(gr_db, xs, ys, left=ys[0], right=ys[-1]))
        return p.release_ms

    def release_coeff_for(self, gr_db: float) -> float:
        if self.p.release_mode != "program" or not self.p.release_taus_ms:
            return self.release_coeff
        tau = max(self.tau_ms(gr_db) * 0.001 * self.sr, 1.0)
        return math.exp(-1.0 / tau)


def _build_coefs(p: CompressorParams, sr: float) -> _Coefs:
    """Coefficients of a single-behaviour model at ``sr`` (the formulas of the shared set)."""
    c = _Coefs()
    c.p = p
    c.sr = sr
    c.attack_coeff = math.exp(-1.0 / max(p.attack_ms * 0.001 * sr, 1.0))
    c.release_coeff = math.exp(-1.0 / max(p.release_ms * 0.001 * sr, 1.0))
    # Linear release rate per sample (dB). Single and program modes only.
    c.release_lin_step = max(0.0, float(p.release_lin_db_s)) / sr
    c.release_fast_coeff = math.exp(-1.0 / max(p.release_fast_ms * 0.001 * sr, 1.0))
    c.release_slow_coeff = math.exp(-1.0 / max(p.release_slow_ms * 0.001 * sr, 1.0))
    c.release_memory_coeff = math.exp(-1.0 / max(p.release_memory_ms * 0.001 * sr, 1.0))
    c.rms_alpha = math.exp(-1.0 / max(p.rms_window_ms * 0.001 * sr, 1.0))
    c.peak_release = math.exp(-1.0 / max(p.detector_release_ms * 0.001 * sr, 1.0))
    c.hold_samples = max(0.0, p.hold_ms * 0.001 * sr)
    c.opto_args = None
    if p.release_mode == "opto":
        w, ac, ar, tr0, dose, wref = opto_coeffs(p, sr)
        c.opto_args = (w, ac, ar, tr0, dose, wref, opto_ext(p, sr), p.opto_combine == "max",
                       max(0.0, float(p.opto_lin_db_s)) / sr)
    return c


# ---------------------------------------------------------------------------
# compressor
# ---------------------------------------------------------------------------

class UniversalCompressor:
    def __init__(self, params: CompressorParams, sample_rate: int, channels: int = 2):
        # ``model`` is the full model; ``p`` the single-behaviour view that renders (the
        # model itself when it has no release_behaviours, so that case is unchanged).
        self.model = params
        self.behaviour = default_behaviour(params)
        self.p = behaviour_params(params, self.behaviour)
        self.sr = sample_rate
        self.channels = channels
        self._gd_on = bool(params.gr_dist_enabled)
        self._an_on = bool(params.analog_stereo)
        self.filters: list[list[Biquad]] = []
        for _ in range(channels):
            self.filters.append([Biquad(BiquadSpec(**f), sample_rate) for f in params.sidechain_filters])
        self.reset()

    def reset(self) -> None:
        self.rms_state = np.zeros(self.channels, dtype=np.float64)
        self.det_state = np.zeros(self.channels, dtype=np.float64)
        self.gr = np.zeros(self.channels, dtype=np.float64)
        self.gr_fast = np.zeros(self.channels, dtype=np.float64)
        self.gr_slow = np.zeros(self.channels, dtype=np.float64)
        self.gr_fast[:] = 0.0
        self.gr_slow[:] = 0.0
        self.release_memory = np.zeros(self.channels, dtype=np.float64)
        self.hold = np.zeros(self.channels, dtype=np.float64)
        self.opto_y = [[0.0] * (opto_branch_count(self.p) if self.p.release_mode == "opto" else 1)
                       for _ in range(self.channels)]
        self.fb_state = np.zeros(self.channels, dtype=np.float64)
        self.prev_level_db = np.full(self.channels, -120.0, dtype=np.float64)
        self.direction = np.zeros(self.channels, dtype=np.int8)
        self.hyst_level = np.zeros(self.channels, dtype=np.float64)   # play operator state (dB)
        self.hyst_init = False
        self.gd_lp = np.zeros(self.channels, dtype=np.float64)        # GR-distortion DC tracker
        for fl in self.filters:
            for f in fl:
                f.reset()
        self._update_coeffs()
        self.last_gr_db = np.zeros(self.channels, dtype=np.float64)

    def _update_coeffs(self) -> None:
        p = self.p
        c = _build_coefs(p, self.sr)
        self.attack_coeff = c.attack_coeff
        if p.release_mode == "program" and p.release_taus_ms:
            self.release_curve = np.asarray(p.release_taus_ms, dtype=np.float64)
        self.release_coeff = c.release_coeff
        self.release_lin_step = c.release_lin_step
        self.release_fast_coeff = c.release_fast_coeff
        self.release_slow_coeff = c.release_slow_coeff
        self.release_memory_coeff = c.release_memory_coeff
        self.opto = p.release_mode == "opto"
        if self.opto:
            (self.opto_w, self.opto_ac, self.opto_ar, self.opto_tr0,
             self.opto_dose, self.opto_wref, self.opto_ext, self.opto_max,
             self.opto_lin) = c.opto_args
            if len(self.opto_y[0]) != len(self.opto_w):
                self.opto_y = [[0.0] * len(self.opto_w) for _ in range(self.channels)]
        self.release_fast_fraction = float(np.clip(p.release_fast_fraction, 0.0, 1.0))
        self.release_auto_depth = float(np.clip(p.release_auto_depth, 0.0, 1.0))
        self.release_auto_curve = max(0.05, float(p.release_auto_curve))
        self.rms_alpha = c.rms_alpha
        self.peak_release = c.peak_release
        self.hold_samples = c.hold_samples
        self.input_gain = db_to_lin(p.input_gain_db)
        self.makeup = db_to_lin(p.makeup_db + p.output_gain_db)
        self.auto_makeup = float(p.auto_makeup)
        self.hyst_db = max(0.0, float(p.hysteresis_db))
        self.gd_coeffs = gr_dist_coeffs(p)
        self.gd_alpha = gr_dist_dc_alpha(float(p.gr_dist_dc_hz), self.sr)
        # Analogue Stereo: the offsets of channels 0 / 1 and their ballistics coefficient sets,
        # only while the switch is on, the model has offsets and the stream has 2+ channels.
        cfg = analog_channels(self.model) if (self._an_on and self.channels >= 2) else None
        self._an_cfg = cfg
        self._an_coefs = ([_build_coefs(analog_scaled_params(p, off), self.sr) for off in cfg]
                          if cfg else None)

    # ---- Analogue Stereo switch (runtime parameter "Analogue Stereo") --------

    @property
    def analog_stereo_on(self) -> bool:
        """The runtime Analogue Stereo switch (default: the model's ``analog_stereo``)."""
        return self._an_on

    def set_analog_stereo(self, enabled: bool) -> None:
        """Switch the per-channel component-tolerance variant on or off at run time (a change
        rebuilds the ballistics coefficients; the channel states carry over)."""
        enabled = bool(enabled)
        if enabled != self._an_on:
            self._an_on = enabled
            self._update_coeffs()

    def analog_active(self) -> bool:
        """The variant renders: switch on, the model has offsets and the stream has 2+ channels."""
        return self._an_cfg is not None

    def _shared_coefs(self) -> _Coefs:
        """Snapshot of the shared coefficient attributes (the unscaled set)."""
        c = _Coefs()
        c.p = self.p
        c.sr = self.sr
        c.attack_coeff = self.attack_coeff
        c.release_coeff = self.release_coeff
        c.release_lin_step = self.release_lin_step
        c.release_fast_coeff = self.release_fast_coeff
        c.release_slow_coeff = self.release_slow_coeff
        c.release_memory_coeff = self.release_memory_coeff
        c.rms_alpha = self.rms_alpha
        c.peak_release = self.peak_release
        c.hold_samples = self.hold_samples
        c.opto_args = ((self.opto_w, self.opto_ac, self.opto_ar, self.opto_tr0, self.opto_dose,
                        self.opto_wref, self.opto_ext, self.opto_max, self.opto_lin)
                       if self.opto else None)
        return c

    def _coefs_for(self, ch: int) -> list[_Coefs]:
        """Coefficient set of each channel: the analogue sets for channels 0 / 1 when the variant
        renders, the shared set otherwise."""
        shared = self._shared_coefs()
        if self._an_coefs is None:
            return [shared] * ch
        return [self._an_coefs[c] if c < 2 else shared for c in range(ch)]

    # ---- GR distortion toggle (runtime parameter "GR Distortion") ----------

    @property
    def gr_dist_on(self) -> bool:
        """The runtime GR Distortion toggle (default: the model's ``gr_dist_enabled``)."""
        return self._gd_on

    def set_gr_dist(self, enabled: bool) -> None:
        """Switch the GR distortion on or off at run time. A change clears the DC tracker, so
        a toggle never leaves a stale DC offset behind (no click, no blow-up)."""
        enabled = bool(enabled)
        if enabled != self._gd_on:
            self._gd_on = enabled
            self.gd_lp[:] = 0.0

    def _gd_enabled(self) -> bool:
        """The distortion renders: toggle on and at least one coefficient non-zero."""
        return self._gd_on and any(v != 0.0 for v in self.gd_coeffs)

    def set_params(self, p: CompressorParams) -> None:
        self.model = p
        self.set_gr_dist(p.gr_dist_enabled)
        self._an_on = bool(p.analog_stereo)
        if p.release_behaviours:
            if self.behaviour not in p.release_behaviours:
                self.behaviour = default_behaviour(p)
            self.p = behaviour_params(p, self.behaviour)
        else:
            self.behaviour = ""
            self.p = p
        self._update_coeffs()

    def release_behaviours(self) -> list[str]:
        """Behaviour names in display order (measured first); [] for a single-behaviour model."""
        return behaviour_order(self.model)

    def set_release_behaviour(self, behaviour: "str | int") -> None:
        """Switch the release behaviour (a name, or an index into ``release_behaviours()``).

        The new behaviour's state is initialised from the current GR with
        ``map_release_state`` so its output GR equals the current GR (no gain step at the
        switch); from the next sample it follows its own law. Detector, sidechain filter and
        feedback states are untouched. Switching to the active behaviour does nothing.

        An integer index is clamped to 0 .. count-1, exactly like CompLensCore and the generated
        headers (a model without behaviours ignores an integer, as they do). An unknown name or
        any other type raises ValueError."""
        names = behaviour_order(self.model)
        if isinstance(behaviour, (int, np.integer)) and not isinstance(behaviour, bool):
            if not names:
                return
            name = names[min(max(int(behaviour), 0), len(names) - 1)]
        elif isinstance(behaviour, str):
            if behaviour not in self.model.release_behaviours:
                raise ValueError(f"unknown release behaviour {behaviour!r} (have {', '.join(names) or 'none'})")
            name = behaviour
        else:
            raise ValueError(f"release behaviour must be a name or an index, got {behaviour!r}")
        if name == self.behaviour:
            return
        old = self.p
        new = behaviour_params(self.model, name)
        self.p = new
        self.behaviour = name
        self._update_coeffs()
        for c in range(self.channels):
            gf, gs, mem, hold, y = map_release_state(old, new, float(self.gr[c]),
                                                     list(self.opto_y[c]))
            self.gr_fast[c] = gf
            self.gr_slow[c] = gs
            self.release_memory[c] = mem
            self.hold[c] = hold
            self.opto_y[c] = y

    def _release_tau_ms(self, gr_db: float) -> float:
        p = self.p
        if p.release_mode == "program" and p.release_taus_ms:
            xs = np.asarray([x[0] for x in p.release_taus_ms], dtype=np.float64)
            ys = np.asarray([x[1] for x in p.release_taus_ms], dtype=np.float64)
            return float(np.interp(gr_db, xs, ys, left=ys[0], right=ys[-1]))
        return p.release_ms

    def _release_coeff_for(self, gr_db: float) -> float:
        if self.p.release_mode != "program" or not self.p.release_taus_ms:
            return self.release_coeff
        tau = max(self._release_tau_ms(gr_db) * 0.001 * self.sr, 1.0)
        return math.exp(-1.0 / tau)

    def _detector_value(self, x: float, ch: int, co: Optional[_Coefs] = None) -> float:
        """Detector of channel ``ch`` with the coefficient set ``co`` (default: the shared one)."""
        rms_alpha = self.rms_alpha if co is None else co.rms_alpha
        peak_release = self.peak_release if co is None else co.peak_release
        if self.p.detector == "rms":
            self.rms_state[ch] = rms_alpha * self.rms_state[ch] + (1.0 - rms_alpha) * x * x
            return math.sqrt(max(self.rms_state[ch], 0.0))
        # Peak rectifier with a short hold/release. Without this the raw |x|
        # waveform modulates the gain computer at twice the carrier frequency,
        # which is not how an analogue peak detector behaves.
        v = abs(x)
        if v >= self.det_state[ch]:
            self.det_state[ch] = v
        else:
            self.det_state[ch] = peak_release * self.det_state[ch] + (1.0 - peak_release) * v
        return self.det_state[ch]

    def _filter_sc(self, x: float, ch: int) -> float:
        for f in self.filters[ch]:
            x = f.process(x)
        return x

    def _link(self, values: np.ndarray) -> float:
        mode = self.p.stereo_link
        if mode == "independent":
            return float(values[0]) if values.size else 0.0
        if mode == "sum":
            return float(np.sum(values))
        if mode == "mean":
            return float(np.sqrt(np.mean(values * values)))
        return float(np.max(values))

    def _shape(self, x: float, drive_scale: float = 1.0) -> float:
        p = self.p
        if p.output_stage == "tanh":
            d = max(p.output_drive * drive_scale, 1e-3)
            return float(math.tanh(d * x) / max(math.tanh(d), EPS))
        if p.output_stage == "clip":
            c = max(p.clip_level, EPS)
            return float(np.clip(x, -c, c))
        if p.output_stage == "table" and len(p.output_table) >= 2:
            r = max(p.output_table_range, EPS)
            u = np.clip((x / r) * 0.5 + 0.5, 0.0, 1.0)
            n = len(p.output_table)
            pos = u * (n - 1)
            i = int(pos)
            if i >= n - 1:
                return float(p.output_table[-1])
            f = pos - i
            return float(p.output_table[i] * (1.0 - f) + p.output_table[i + 1] * f)
        return x

    def _target_lut(self) -> tuple[list[float], float, float, int]:
        """Dense level -> target-GR table for the fast scalar path.

        The reference path evaluates the measured curve and the ratio/knee
        controls per sample. The table samples the same function on a 0.05 dB
        grid, which is far below the resolution of the measurement and removes
        a numpy call from the inner loop.
        """
        lo, hi, step = -120.0, 24.0, 0.05
        count = int(round((hi - lo) / step)) + 1
        lut = [target_gr(lo + i * step, self.p) for i in range(count)]
        return lut, lo, step, count

    def _process_fast(self, x: np.ndarray,
                      record_gr: bool) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Linked, no-external-sidechain case with 2 or fewer channels.

        Runs the numba kernel (complens/model_numba.py) when numba is installed and
        COMPLENS_NUMBA is not "0"; otherwise, or after any numba failure, the Python loop.
        """
        from . import model_numba
        if model_numba.enabled():
            res = model_numba.try_process(self, x, record_gr)
            if res is not None:
                return res
        return self._process_fast_py(x, record_gr)

    def _process_fast_py(self, x: np.ndarray,
                         record_gr: bool) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Scalar inner loop for the common linked, no-external-sidechain case (pure Python)."""
        p = self.p
        n, ch = x.shape
        out = np.empty_like(x)
        gr_hist = np.empty((n, ch), dtype=np.float64) if record_gr else None
        lut, lut_lo, lut_step, lut_n = self._target_lut()
        inv_step = 1.0 / lut_step

        rms0 = float(self.rms_state[0])
        rms1 = float(self.rms_state[1]) if ch > 1 else rms0
        det0 = float(self.det_state[0])
        det1 = float(self.det_state[1]) if ch > 1 else det0
        gr0, gr1 = float(self.gr[0]), (float(self.gr[1]) if ch > 1 else float(self.gr[0]))
        gf0 = float(self.gr_fast[0])
        gf1 = float(self.gr_fast[1]) if ch > 1 else gf0
        gs0 = float(self.gr_slow[0])
        gs1 = float(self.gr_slow[1]) if ch > 1 else gs0
        mem0 = float(self.release_memory[0])
        mem1 = float(self.release_memory[1]) if ch > 1 else mem0
        hold0 = float(self.hold[0])
        hold1 = float(self.hold[1]) if ch > 1 else hold0
        fb0 = float(self.fb_state[0])
        fb1 = float(self.fb_state[1]) if ch > 1 else fb0
        f0 = self.filters[0]
        f1 = self.filters[1] if self.channels > 1 else self.filters[0]
        f0n = len(f0)
        # Per-channel coefficient sets: the shared set for both channels, or (Analogue Stereo)
        # the sets of channel L and R.
        co = self._coefs_for(ch)
        co0 = co[0]
        co1 = co[1] if ch > 1 else co0
        opto = self.opto
        if opto:
            oy0 = list(self.opto_y[0])
            oy1 = list(self.opto_y[1]) if ch > 1 else oy0
            oa0 = co0.opto_args
            oa1 = co1.opto_args

        attack0 = co0.attack_coeff
        one_minus_attack0 = 1.0 - attack0
        attack1 = co1.attack_coeff
        one_minus_attack1 = 1.0 - attack1
        release0 = co0.release_coeff
        release1 = co1.release_coeff
        rel_lin0 = co0.release_lin_step
        rel_lin1 = co1.release_lin_step
        rel_fast0 = co0.release_fast_coeff
        rel_fast1 = co1.release_fast_coeff
        rel_slow0 = co0.release_slow_coeff
        rel_slow1 = co1.release_slow_coeff
        rel_mem0 = co0.release_memory_coeff
        rel_mem1 = co1.release_memory_coeff
        auto_depth = self.release_auto_depth
        auto_curve = self.release_auto_curve
        frac = self.release_fast_fraction
        hold_samples0 = co0.hold_samples
        hold_samples1 = co1.hold_samples
        rms_alpha0 = co0.rms_alpha
        one_minus_rms0 = 1.0 - rms_alpha0
        rms_alpha1 = co1.rms_alpha
        one_minus_rms1 = 1.0 - rms_alpha1
        peak_release0 = co0.peak_release
        one_minus_peak0 = 1.0 - peak_release0
        peak_release1 = co1.peak_release
        one_minus_peak1 = 1.0 - peak_release1
        program = p.release_mode == "program" and bool(p.release_taus_ms)
        input_gain = self.input_gain
        makeup_db = p.makeup_db + p.output_gain_db
        auto_makeup = p.auto_makeup
        mix = p.mix
        one_minus_mix = 1.0 - mix
        is_rms = p.detector == "rms"
        feedback = p.topology == "feedback" or p.sidechain_source == "output"
        dual = p.release_mode == "dual" and p.release_fast_ms > 0.0 and p.release_slow_ms > 0.0
        auto = p.release_mode == "auto" and p.release_fast_ms > 0.0 and p.release_slow_ms > 0.0
        stage = p.output_stage
        return_gr = gr_hist
        independent = p.stereo_link == "independent"
        mode_link = p.stereo_link
        hyst = self.hyst_db
        half_h = 0.5 * hyst
        hy0 = float(self.hyst_level[0])
        hy1 = float(self.hyst_level[1]) if ch > 1 else hy0
        hy_init = self.hyst_init
        # Analogue Stereo terms of channel L / R (neutral when the variant does not render).
        an_cfg = self._an_cfg
        an = an_cfg is not None
        t0 = an_cfg[0] if an else ANALOG_NEUTRAL
        t1 = an_cfg[1] if an else ANALOG_NEUTRAL
        thr0 = t0["threshold_db"]
        thr1 = t1["threshold_db"]
        grs0 = t0["gr_scale"]
        grs1 = t1["gr_scale"]
        makeup_db0 = makeup_db + t0["gain_db"]
        makeup_db1 = makeup_db + t1["gain_db"]
        ds0 = t0["drive_scale"]
        ds1 = t1["drive_scale"]
        half_h0 = 0.5 * (hyst * t0["hyst_scale"])
        half_h1 = 0.5 * (hyst * t1["hyst_scale"])
        gd = self._gd_enabled()
        if gd:
            k2a, k2b, k3a, k3b = self.gd_coeffs
            gds0 = t0["gr_dist_scale"]
            gds1 = t1["gr_dist_scale"]
            k2a0, k2b0, k3a0, k3b0 = k2a * gds0, k2b * gds0, k3a * gds0, k3b * gds0
            k2a1, k2b1, k3a1, k3b1 = k2a * gds1, k2b * gds1, k3a * gds1, k3b * gds1
            gd_a = self.gd_alpha
            lp0 = float(self.gd_lp[0])
            lp1 = float(self.gd_lp[1]) if ch > 1 else lp0
        ge0 = gr0 * grs0
        ge1 = gr1 * grs1

        def _lookup_db(ldb: float) -> float:
            u = (ldb - lut_lo) * inv_step
            if u <= 0.0:
                return lut[0]
            if u >= lut_n - 1:
                return lut[lut_n - 1]
            k = int(u)
            fr = u - k
            return lut[k] * (1.0 - fr) + lut[k + 1] * fr

        def _lookup(level: float) -> float:
            ldb = 20.0 * math.log10(level) if level > 1e-9 else -180.0
            return _lookup_db(ldb)

        for i in range(n):
            dry0 = x[i, 0] * input_gain
            dry1 = x[i, 1] * input_gain if ch > 1 else dry0
            if feedback:
                s0 = fb0
                s1 = fb1
            else:
                s0 = dry0
                s1 = dry1
            for bq in f0:
                s0 = bq.process(s0)
            if ch > 1:
                for bq in f1:
                    s1 = bq.process(s1)
            # detector
            v0 = abs(s0)
            if is_rms:
                rms0 = rms_alpha0 * rms0 + one_minus_rms0 * s0 * s0
                d0 = math.sqrt(max(rms0, 0.0))
            elif v0 >= det0:
                det0 = v0
                d0 = det0
            else:
                det0 = peak_release0 * det0 + one_minus_peak0 * v0
                d0 = det0
            if ch > 1:
                v1 = abs(s1)
                if is_rms:
                    rms1 = rms_alpha1 * rms1 + one_minus_rms1 * s1 * s1
                    d1 = math.sqrt(max(rms1, 0.0))
                elif v1 >= det1:
                    det1 = v1
                    d1 = det1
                else:
                    det1 = peak_release1 * det1 + one_minus_peak1 * v1
                    d1 = det1
            else:
                d1 = d0
            if an:
                # Analogue Stereo: per-channel level after the link, the hysteresis of the
                # channel (hyst_scale) and the threshold offset, then the gain computer.
                if independent:
                    l0 = 20.0 * math.log10(d0) if d0 > 1e-9 else -180.0
                    l1 = 20.0 * math.log10(d1) if d1 > 1e-9 else -180.0
                else:
                    if mode_link == "sum":
                        level = d0 + d1
                    elif mode_link == "mean":
                        level = math.sqrt(0.5 * (d0 * d0 + d1 * d1))
                    else:
                        level = d0 if d0 >= d1 else d1
                    l0 = 20.0 * math.log10(level) if level > 1e-9 else -180.0
                    l1 = l0
                if hyst > 0.0:
                    if not hy_init:
                        hy0 = l0
                        hy1 = l1
                        hy_init = True
                    else:
                        hy0 = min(max(hy0, l0 - half_h0), l0 + half_h0)
                        hy1 = min(max(hy1, l1 - half_h1), l1 + half_h1)
                    l0 = hy0
                    l1 = hy1
                tgt0 = _lookup_db(l0 + thr0)
                tgt1 = _lookup_db(l1 + thr1)
            elif hyst > 0.0:
                # Play operator on the detector level in dB, per channel, after the link.
                if independent:
                    l0 = 20.0 * math.log10(d0) if d0 > 1e-9 else -180.0
                    l1 = (20.0 * math.log10(d1) if d1 > 1e-9 else -180.0) if ch > 1 else l0
                else:
                    if mode_link == "sum":
                        level = (d0 + d1) if ch > 1 else d0
                    elif mode_link == "mean":
                        level = math.sqrt(0.5 * (d0 * d0 + d1 * d1))
                    else:
                        level = d0 if d0 >= d1 else d1
                    l0 = 20.0 * math.log10(level) if level > 1e-9 else -180.0
                    l1 = l0
                if not hy_init:
                    hy0 = l0
                    hy1 = l1
                    hy_init = True
                else:
                    hy0 = min(max(hy0, l0 - half_h), l0 + half_h)
                    hy1 = min(max(hy1, l1 - half_h), l1 + half_h)
                tgt0 = _lookup_db(hy0)
                tgt1 = _lookup_db(hy1) if ch > 1 else tgt0
            elif independent:
                tgt0 = _lookup(d0)
                tgt1 = _lookup(d1) if ch > 1 else tgt0
            else:
                if mode_link == "sum":
                    level = (d0 + d1) if ch > 1 else d0
                elif mode_link == "mean":
                    level = math.sqrt(0.5 * (d0 * d0 + d1 * d1))
                else:
                    level = d0 if d0 >= d1 else d1
                tgt0 = _lookup(level)
                tgt1 = tgt0

            if opto:
                gr0 = opto_step(oy0, tgt0, *oa0)
                if ch > 1:
                    gr1 = opto_step(oy1, tgt1, *oa1)
            elif auto:
                if tgt0 > gr0:
                    gf0 = attack0 * gf0 + one_minus_attack0 * tgt0
                    gs0 = attack0 * gs0 + one_minus_attack0 * tgt0
                    hold0 = hold_samples0
                elif hold0 > 0.0:
                    hold0 -= 1.0
                else:
                    gf0 = rel_fast0 * gf0 + (1.0 - rel_fast0) * tgt0
                    gs0 = rel_slow0 * gs0 + (1.0 - rel_slow0) * tgt0
                if gr0 >= mem0:
                    mem0 = gr0
                else:
                    mem0 = rel_mem0 * mem0 + (1.0 - rel_mem0) * gr0
                mm = mem0 if mem0 < 24.0 else 24.0
                if mm < 0.0:
                    mm = 0.0
                w = auto_depth * ((mm / 12.0) ** auto_curve)
                if w > 1.0:
                    w = 1.0
                gr0 = (1.0 - w) * gf0 + w * gs0
                if ch > 1:
                    if tgt1 > gr1:
                        gf1 = attack1 * gf1 + one_minus_attack1 * tgt1
                        gs1 = attack1 * gs1 + one_minus_attack1 * tgt1
                        hold1 = hold_samples1
                    elif hold1 > 0.0:
                        hold1 -= 1.0
                    else:
                        gf1 = rel_fast1 * gf1 + (1.0 - rel_fast1) * tgt1
                        gs1 = rel_slow1 * gs1 + (1.0 - rel_slow1) * tgt1
                    if gr1 >= mem1:
                        mem1 = gr1
                    else:
                        mem1 = rel_mem1 * mem1 + (1.0 - rel_mem1) * gr1
                    mm1 = mem1 if mem1 < 24.0 else 24.0
                    if mm1 < 0.0:
                        mm1 = 0.0
                    w1 = auto_depth * ((mm1 / 12.0) ** auto_curve)
                    if w1 > 1.0:
                        w1 = 1.0
                    gr1 = (1.0 - w1) * gf1 + w1 * gs1
            elif dual:
                if tgt0 > gr0:
                    gf0 = attack0 * gf0 + one_minus_attack0 * (tgt0 * frac)
                    gs0 = attack0 * gs0 + one_minus_attack0 * (tgt0 * (1.0 - frac))
                    hold0 = hold_samples0
                elif hold0 > 0.0:
                    hold0 -= 1.0
                else:
                    gf0 = rel_fast0 * gf0 + (1.0 - rel_fast0) * (tgt0 * frac)
                    gs0 = rel_slow0 * gs0 + (1.0 - rel_slow0) * (tgt0 * (1.0 - frac))
                gr0 = gf0 + gs0
                if ch > 1:
                    if tgt1 > gr1:
                        gf1 = attack1 * gf1 + one_minus_attack1 * (tgt1 * frac)
                        gs1 = attack1 * gs1 + one_minus_attack1 * (tgt1 * (1.0 - frac))
                        hold1 = hold_samples1
                    elif hold1 > 0.0:
                        hold1 -= 1.0
                    else:
                        gf1 = rel_fast1 * gf1 + (1.0 - rel_fast1) * (tgt1 * frac)
                        gs1 = rel_slow1 * gs1 + (1.0 - rel_slow1) * (tgt1 * (1.0 - frac))
                    gr1 = gf1 + gs1
            else:
                if tgt0 > gr0:
                    gr0 = attack0 * gr0 + one_minus_attack0 * tgt0
                    hold0 = hold_samples0
                elif hold0 > 0.0:
                    hold0 -= 1.0
                else:
                    rc = release0
                    if program:
                        tau = co0.tau_ms(gr0)
                        rc = math.exp(-1.0 / max(tau * 0.001 * self.sr, 1.0))
                    gr0 = rc * gr0 + (1.0 - rc) * tgt0
                    if rel_lin0 > 0.0:
                        gr0 -= rel_lin0
                        if gr0 < tgt0:
                            gr0 = tgt0
                if ch > 1:
                    if tgt1 > gr1:
                        gr1 = attack1 * gr1 + one_minus_attack1 * tgt1
                        hold1 = hold_samples1
                    elif hold1 > 0.0:
                        hold1 -= 1.0
                    else:
                        rc = release1
                        if program:
                            tau = co1.tau_ms(gr1)
                            rc = math.exp(-1.0 / max(tau * 0.001 * self.sr, 1.0))
                        gr1 = rc * gr1 + (1.0 - rc) * tgt1
                        if rel_lin1 > 0.0:
                            gr1 -= rel_lin1
                            if gr1 < tgt1:
                                gr1 = tgt1

            # gain cell and output (ge = the GR the cell applies: gr_scale * GR)
            ge0 = gr0 * grs0
            gc0 = 10.0 ** (-ge0 * 0.05)
            if gd:
                # GR distortion: v = gain-reduced signal, d = c2 v^2 + c3 v^3 through a DC
                # blocker, cell output v + d, then makeup.
                gg = ge0 if ge0 > 0.0 else 0.0
                v = dry0 * gc0
                dd = (k2a0 * gg + k2b0 * gg * gg) * v * v + (k3a0 * gg + k3b0 * gg * gg) * v * v * v
                lp0 += gd_a * (dd - lp0)
                y0 = (v + (dd - lp0)) * 10.0 ** ((makeup_db0 + auto_makeup * ge0) * 0.05)
            else:
                g0 = 10.0 ** ((-ge0 + makeup_db0 + auto_makeup * ge0) * 0.05)
                y0 = dry0 * g0
            if stage != "none":
                y0 = self._shape(y0, ds0)
            out[i, 0] = dry0 * one_minus_mix + y0 * mix
            if ch > 1:
                ge1 = gr1 * grs1
                gc1 = 10.0 ** (-ge1 * 0.05)
                if gd:
                    gg = ge1 if ge1 > 0.0 else 0.0
                    v = dry1 * gc1
                    dd = (k2a1 * gg + k2b1 * gg * gg) * v * v + (k3a1 * gg + k3b1 * gg * gg) * v * v * v
                    lp1 += gd_a * (dd - lp1)
                    y1 = (v + (dd - lp1)) * 10.0 ** ((makeup_db1 + auto_makeup * ge1) * 0.05)
                else:
                    g1 = 10.0 ** ((-ge1 + makeup_db1 + auto_makeup * ge1) * 0.05)
                    y1 = dry1 * g1
                if stage != "none":
                    y1 = self._shape(y1, ds1)
                out[i, 1] = dry1 * one_minus_mix + y1 * mix
            else:
                gc1 = gc0
            fb0 = dry0 * gc0
            fb1 = dry1 * gc1
            if return_gr is not None:
                return_gr[i, 0] = ge0
                if ch > 1:
                    return_gr[i, 1] = ge1

        self.rms_state[0] = rms0
        self.det_state[0] = det0
        self.gr[0] = gr0
        self.gr_fast[0] = gf0
        self.gr_slow[0] = gs0
        self.release_memory[0] = mem0
        self.hold[0] = hold0
        self.fb_state[0] = fb0
        if opto:
            self.opto_y[0] = oy0
            if ch > 1:
                self.opto_y[1] = oy1
        if ch > 1:
            self.rms_state[1] = rms1
            self.det_state[1] = det1
            self.gr[1] = gr1
            self.gr_fast[1] = gf1
            self.gr_slow[1] = gs1
            self.release_memory[1] = mem1
            self.hold[1] = hold1
            self.fb_state[1] = fb1
        self.hyst_level[0] = hy0
        if ch > 1:
            self.hyst_level[1] = hy1
        self.hyst_init = hy_init
        if gd:
            self.gd_lp[0] = lp0
            if ch > 1:
                self.gd_lp[1] = lp1
        self.last_gr_db = np.array([ge0, ge1])[:ch]
        return out, gr_hist

    def process(self, audio: np.ndarray,
                sidechain: Optional[np.ndarray] = None,
                record_gr: bool = False) -> tuple[np.ndarray, Optional[np.ndarray]]:
        x = np.asarray(audio, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        n, ch = x.shape
        if ch != self.channels:
            # Rebuild per-channel state for a different channel count.
            self.channels = ch
            self.filters = [[Biquad(BiquadSpec(**f), self.sr) for f in self.p.sidechain_filters] for _ in range(ch)]
            self.reset()
        sc = None
        if sidechain is not None:
            sc = np.asarray(sidechain, dtype=np.float64)
            if sc.ndim == 1:
                sc = sc[:, None]
            if sc.shape[0] != n:
                raise ValueError("sidechain length mismatch")
        if sc is None and ch <= 2:
            return self._process_fast(x, record_gr)
        out = np.empty_like(x)
        gr_hist = np.empty((n, ch), dtype=np.float64) if record_gr else None
        p = self.p
        gd = self._gd_enabled()
        if gd:
            k2a, k2b, k3a, k3b = self.gd_coeffs
        co = self._coefs_for(ch)
        an_cfg = self._an_cfg
        # Analogue Stereo terms per channel (neutral for channels the variant does not cover).
        terms = [an_cfg[c] if (an_cfg is not None and c < 2) else ANALOG_NEUTRAL for c in range(ch)]
        ge = np.zeros(ch, dtype=np.float64)

        for i in range(n):
            det_vals = np.empty(ch, dtype=np.float64)
            for c in range(ch):
                if sc is not None:
                    src = sc[i, min(c, sc.shape[1] - 1)]
                elif p.topology == "feedback" or p.sidechain_source == "output":
                    src = self.fb_state[c]
                else:
                    src = x[i, c] * self.input_gain
                src = self._filter_sc(src, c)
                det_vals[c] = self._detector_value(src, c, co[c])

            linked = self._link(det_vals) if p.stereo_link != "independent" else 0.0
            first = not self.hyst_init
            for c in range(ch):
                cc = co[c]
                tm = terms[c]
                level = linked if p.stereo_link != "independent" else det_vals[c]
                level_db = 20.0 * math.log10(max(level, 1e-9))
                if self.hyst_db > 0.0:
                    # Play operator (hysteresis_db) on the detector level in dB, per channel,
                    # after the link and before the gain computer.
                    if first:
                        self.hyst_level[c] = level_db
                    else:
                        hh = 0.5 * (self.hyst_db * tm["hyst_scale"])
                        self.hyst_level[c] = min(max(self.hyst_level[c], level_db - hh),
                                                 level_db + hh)
                    lv = float(self.hyst_level[c])
                else:
                    lv = level_db
                tgt = target_gr(lv + tm["threshold_db"], p)
                self.prev_level_db[c] = level_db

                if self.opto:
                    # Optical cell: parallel branches with exposure memory.
                    ow, oac, oar, otr0, odose, owref, oext, omax, olin = cc.opto_args
                    self.gr[c] = opto_step(self.opto_y[c], tgt, ow, oac, oar, otr0, odose, owref,
                                           oext, omax, olin)
                elif p.release_mode == "auto" and p.release_fast_ms > 0.0 and p.release_slow_ms > 0.0:
                    # SSL-style programme-dependent release: two release
                    # states plus a memory of how hard the unit has been
                    # driven. The memory selects the slower state after a
                    # sustained burst and lets the faster state take over
                    # after a short peak.
                    a = cc.attack_coeff
                    if tgt > self.gr[c]:
                        self.gr_fast[c] = a * self.gr_fast[c] + (1.0 - a) * tgt
                        self.gr_slow[c] = a * self.gr_slow[c] + (1.0 - a) * tgt
                        self.hold[c] = cc.hold_samples
                    else:
                        if self.hold[c] > 0.0:
                            self.hold[c] -= 1.0
                        else:
                            af = cc.release_fast_coeff
                            aslow = cc.release_slow_coeff
                            self.gr_fast[c] = af * self.gr_fast[c] + (1.0 - af) * tgt
                            self.gr_slow[c] = aslow * self.gr_slow[c] + (1.0 - aslow) * tgt
                    if self.gr[c] >= self.release_memory[c]:
                        self.release_memory[c] = self.gr[c]
                    else:
                        am = cc.release_memory_coeff
                        self.release_memory[c] = (am * self.release_memory[c]
                                                  + (1.0 - am) * self.gr[c])
                    mem = min(max(self.release_memory[c], 0.0), 24.0) / 12.0
                    w = self.release_auto_depth * (mem ** self.release_auto_curve)
                    w = float(np.clip(w, 0.0, 1.0))
                    self.gr[c] = (1.0 - w) * self.gr_fast[c] + w * self.gr_slow[c]
                elif p.release_mode == "dual" and p.release_fast_ms > 0.0 and p.release_slow_ms > 0.0:
                    frac = self.release_fast_fraction
                    if tgt > self.gr[c]:
                        a = cc.attack_coeff
                        self.gr_fast[c] = a * self.gr_fast[c] + (1.0 - a) * (tgt * frac)
                        self.gr_slow[c] = a * self.gr_slow[c] + (1.0 - a) * (tgt * (1.0 - frac))
                        self.hold[c] = cc.hold_samples
                    else:
                        if self.hold[c] > 0.0:
                            self.hold[c] -= 1.0
                        else:
                            af = cc.release_fast_coeff
                            aslo = cc.release_slow_coeff
                            self.gr_fast[c] = af * self.gr_fast[c] + (1.0 - af) * (tgt * frac)
                            self.gr_slow[c] = aslo * self.gr_slow[c] + (1.0 - aslo) * (tgt * (1.0 - frac))
                    self.gr[c] = self.gr_fast[c] + self.gr_slow[c]
                elif tgt > self.gr[c]:
                    a = cc.attack_coeff
                    self.gr[c] = a * self.gr[c] + (1.0 - a) * tgt
                    self.hold[c] = cc.hold_samples
                else:
                    if self.hold[c] > 0.0:
                        self.hold[c] -= 1.0
                    else:
                        a = cc.release_coeff_for(self.gr[c])
                        self.gr[c] = a * self.gr[c] + (1.0 - a) * tgt
                        if cc.release_lin_step > 0.0:
                            self.gr[c] -= cc.release_lin_step
                            if self.gr[c] < tgt:
                                self.gr[c] = tgt

                # gain cell and output (the GR the cell applies is gr_scale * GR)
                g_eff = self.gr[c] * tm["gr_scale"]
                ge[c] = g_eff
                g_cell = db_to_lin(-g_eff)
                dry = x[i, c]
                makeup_c = p.makeup_db + p.output_gain_db + tm["gain_db"]
                if gd:
                    # GR distortion in the gain cell (see CompressorParams.gr_dist_*).
                    gg = max(float(g_eff), 0.0)
                    gds = tm["gr_dist_scale"]
                    k2ac, k2bc, k3ac, k3bc = k2a * gds, k2b * gds, k3a * gds, k3b * gds
                    v = dry * g_cell
                    dd = (k2ac * gg + k2bc * gg * gg) * v * v + (k3ac * gg + k3bc * gg * gg) * v * v * v
                    self.gd_lp[c] += self.gd_alpha * (dd - self.gd_lp[c])
                    wet = (v + (dd - self.gd_lp[c])) * db_to_lin(makeup_c + p.auto_makeup * g_eff)
                else:
                    g_out = db_to_lin(-g_eff + p.makeup_db + p.output_gain_db + tm["gain_db"]
                                      + p.auto_makeup * g_eff)
                    wet = dry * g_out
                wet = self._shape(wet, tm["drive_scale"])
                y = dry * (1.0 - p.mix) + wet * p.mix
                out[i, c] = y
                # Feedback detector observes the gain-cell output before makeup
                # and before the output-stage shaper, which is the usual
                # analogue topology.
                self.fb_state[c] = dry * g_cell
                if gr_hist is not None:
                    gr_hist[i, c] = g_eff
            if self.hyst_db > 0.0:
                self.hyst_init = True
        self.last_gr_db = ge.copy() if n > 0 else self.gr.copy()
        return out, gr_hist

    def process_static(self, input_db: float, freq: float = 1000.0,
                       seconds: float = 2.0) -> tuple[float, float]:
        """Render a steady tone and return (output_db, gain_reduction_db)."""
        n = int(round(seconds * self.sr))
        t = np.arange(n, dtype=np.float64) / self.sr
        # input_db is RMS dBFS for a sine.
        x = np.sin(2.0 * np.pi * freq * t) * db_to_lin(input_db) * math.sqrt(2.0)
        y, gr = self.process(x[:, None], record_gr=True)
        tail = slice(int(n * 0.8), n)
        out_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(y[tail, 0] ** 2))), EPS))
        gr_db = float(np.mean(gr[tail, 0])) if gr is not None else 0.0
        return out_db, gr_db


def save_params(params: CompressorParams, path: str | Path) -> None:
    Path(path).write_text(json.dumps(params.to_dict(), indent=2), encoding="utf-8")


def load_params(path: str | Path) -> CompressorParams:
    return CompressorParams.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
