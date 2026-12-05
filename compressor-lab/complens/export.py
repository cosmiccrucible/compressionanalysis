"""Generate deployable HISE code from a fitted model."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterable, Optional
from xml.dom import minidom

import numpy as np

from .model import ANALOG_TERMS, CompressorParams, analog_channels, gr_dist_coeffs
from .profiles import EXPORT_STEREO_LINK, ParamSpec, export_stereo_link, get_profile

MAX_OPTO_BRANCHES = 4      # same limit as node_format


def _f(v: float) -> str:
    if not math.isfinite(v):
        v = 0.0
    s = f"{v:.7g}"
    if s in ("-0", "0", ""):
        s = "0.0"
    # A C++ float literal needs a decimal point or an exponent before the
    # suffix: "0f" and "1f" are not valid C++.
    if "." not in s and "e" not in s.lower():
        s += ".0"
    return s + "f"


def _clean_curve(curve: Iterable[Iterable[float]], points: int = 48) -> list[tuple[float, float]]:
    pairs = [(float(a), float(b)) for a, b in curve if math.isfinite(a) and math.isfinite(b)]
    pairs = [(a, b) for a, b in pairs if a >= -0.001 and b >= -0.001]
    pairs.sort()
    if not pairs:
        return []
    xs = np.asarray([p[0] for p in pairs], dtype=np.float64)
    ys = np.asarray([p[1] for p in pairs], dtype=np.float64)
    ys = np.maximum.accumulate(np.maximum(ys, 0.0))
    if xs[-1] <= xs[0]:
        return [(0.0, 0.0)]
    gx = np.linspace(0.0, max(xs[-1], 1.0), points)
    gy = np.interp(gx, xs, ys, left=0.0, right=ys[-1])
    return [(float(a), float(b)) for a, b in zip(gx, gy)]


def _release_program(p: CompressorParams) -> float:
    if p.release_mode != "program" or not p.release_taus_ms:
        return 0.0
    taus = [max(float(t), 1e-3) for _, t in p.release_taus_ms]
    if not taus:
        return 0.0
    return float(max(0.0, max(taus) / max(min(taus), 1e-6) - 1.0))


def _curve_snex(curve: list[tuple[float, float]], indent: str = "\t\t") -> str:
    if not curve:
        return (
            indent + "float half = knee * 0.5f;\n"
            + indent + "if (over <= -half) return 0.0f;\n"
            + indent + "float slope = 1.0f - 1.0f / Math.max(ratio, 1.001f);\n"
            + indent + "if (over >= half) return over * slope;\n"
            + indent + "return slope * (over + half) * (over + half) / Math.max(2.0f * knee, 0.0001f);\n"
        )
    lines = [indent + "if (over <= 0.0f) return 0.0f;"]
    for i, (x, y) in enumerate(curve):
        if i == 0:
            continue
        x0, y0 = curve[i - 1]
        slope = (y - y0) / max(x - x0, 1e-6)
        lines.append(f"{indent}if (over <= {_f(x)}) return {_f(y0)} + (over - {_f(x0)}) * {_f(slope)};")
    x_last, y_last = curve[-1]
    lines.append(f"{indent}return {_f(y_last)};")
    return "\n".join(lines) + "\n"


def _cpp_set_parameter(specs: list[ParamSpec]) -> str:
    lines = ["    void setParameter(int index, float value)", "    {", "        switch (index)", "        {"]
    for i, spec in enumerate(specs):
        field = spec.field
        if field == "threshold_db":
            call = "setThresholdDb(value)"
        elif field == "ratio":
            call = "setRatio(value)"
        elif field == "knee_db":
            call = "setKneeDb(value)"
        elif field == "attack_ms":
            call = "setAttackMs(value)"
        elif field == "release_ms":
            call = "setReleaseMs(value)"
        elif field == "makeup_db":
            call = "setMakeupDb(value)"
        elif field == "mix":
            call = "setMix(value)"
        elif field == "detector":
            call = "setDetectorMode((int)(value + 0.5f))"
        elif field == "topology":
            call = "setTopology((int)(value + 0.5f))"
        elif field == "stereo_link":
            call = "setStereoLink((int)(value + 0.5f))"
        elif field == "output_drive":
            call = "setOutputStage(parameters_.outputStage == 0 ? 1 : parameters_.outputStage, value)"
        elif field == "input_gain_db":
            call = "setInputGainDb(value)"
        elif field == "sc_hpf_hz":
            call = "setSidechainHPF(value)"
        elif field == "sc_lpf_hz":
            call = "setSidechainLPF(value)"
        elif field == "release_behaviour":
            call = "setReleaseBehaviour((int)(value + 0.5f))"
        elif field == "gr_dist_enabled":
            call = "setGrDistortion((int)(value + 0.5f))"
        elif field == "analog_stereo":
            call = "setAnalogStereo((int)(value + 0.5f))"
        else:
            continue
        lines.append(f"            case {i}: {call}; break;")
    lines.append("            default: break;")
    lines.append("        }")
    lines.append("    }")
    return "\n".join(lines)


def _refuse_unsupported(p: CompressorParams) -> None:
    """The per-model exporters implement single / program / dual / auto and the opto sum and
    max forms, alone or as switchable release behaviours. An unknown mode used to fall
    through to 'auto' with its fields unset and silently export a plain single release."""
    from .model import RELEASE_MODES, behaviour_params
    modes = [p.release_mode] + [behaviour_params(p, n).release_mode for n in p.release_behaviours]
    for m in modes:
        if m not in RELEASE_MODES:
            raise ValueError(f"export does not support release_mode {m!r}")
    for r in ([p] if not p.release_behaviours else
              [behaviour_params(p, n) for n in p.release_behaviours]):
        if r.release_mode == "opto" and len(r.opto_weights) > MAX_OPTO_BRANCHES:
            raise ValueError(f"export supports at most {MAX_OPTO_BRANCHES} opto branches")


def _ext_info(p: CompressorParams) -> Optional[dict[str, Any]]:
    """Release behaviour info of a model that needs the extended generated code (release
    behaviours, the opto mode, a linear release, a hold or a program release table); None for a plain
    single-behaviour model, whose generated text is unchanged. ``top`` is the default behaviour's single-behaviour model."""
    from .model import RELEASE_BLOCK_FIELDS
    from .node_format import behaviour_label, effective_behaviours
    beh, default = effective_behaviours(p)
    if not beh and (p.release_lin_db_s > 0.0 or p.hold_ms > 0.01
                    or (p.release_mode == "program" and p.release_taus_ms)):
        # The plain generated code has no linear release, no hold in the SNEX header and only
        # an approximate program release (releaseProgram); such models use the extended code
        # as a single behaviour.
        block = {f: getattr(p, f) for f in RELEASE_BLOCK_FIELDS}
        block["measured"] = True
        beh = [("fixed", block, p)]
    if not beh:
        return None
    return {"beh": beh, "default": default, "top": beh[default][2],
            "labels": [behaviour_label(n, bool(b.get("measured", True))) for n, b, _ in beh]}


def release_profile(profile: str, p: CompressorParams) -> list[ParamSpec]:
    """``get_profile`` plus the discrete Release behaviour selector: with two or more release
    behaviours the "Release" parameter (the release time in the profiles) becomes the
    selector (a value per behaviour, measured ones first, inferred ones labelled); a profile
    without a Release control gets it appended. Unchanged for fewer behaviours."""
    specs = get_profile(profile, p)
    info = _ext_info(p)
    if info is None or len(info["beh"]) < 2:
        return specs
    sel = ParamSpec("Release", "Release", 0.0, float(len(info["beh"]) - 1), 1.0,
                    "release_behaviour", float(info["default"]), tuple(info["labels"]))
    out = [sel if s.id == "Release" else s for s in specs]
    if not any(s.id == "Release" for s in specs):
        out.append(sel)
        # GR Distortion and Analogue Stereo stay the last two parameters, so no existing index moves
        tail_fields = ("gr_dist_enabled", "analog_stereo")
        tail = [s for f in tail_fields for s in out if s.field == f]
        out = [s for s in out if s.field not in tail_fields] + tail
    return out


# ---------------------------------------------------------------------------
# release behaviours / opto in the generated C++ header
# ---------------------------------------------------------------------------

_MODE_ID = {"single": 0, "program": 1, "dual": 2, "auto": 3, "opto": 4}


def _d(v: float) -> str:
    """Double literal (the opto state is double: float32 stalls the slow branches)."""
    if not math.isfinite(v):
        v = 0.0
    s = f"{v:.12g}"
    if "." not in s and "e" not in s.lower():
        s += ".0"
    return s


def _cpp_behaviour_init(name: str, block: dict[str, Any], r: CompressorParams) -> str:
    from .model import RELEASE_BEHAVIOUR_NAMES
    taus = [(float(a), float(b)) for a, b in r.release_taus_ms][:16]
    taus += [(0.0, 0.0)] * (16 - len(taus))
    k = len(r.opto_weights) if r.release_mode == "opto" else 0

    def arr(vals: list[float]) -> str:
        v = [float(x) for x in vals][:MAX_OPTO_BRANCHES]
        v += [0.0] * (MAX_OPTO_BRANCHES - len(v))
        return "{ " + ", ".join(_d(x) for x in v) + " }"

    return ("{ " + ", ".join([
        str(RELEASE_BEHAVIOUR_NAMES.index(name)), "1" if block.get("measured", True) else "0",
        str(_MODE_ID[r.release_mode]), _f(r.attack_ms), _f(r.release_ms),
        _f(max(0.0, r.release_lin_db_s)), _f(r.release_fast_ms), _f(r.release_slow_ms),
        _f(r.release_fast_fraction), _f(r.release_memory_ms), _f(r.release_auto_depth),
        _f(r.release_auto_curve), _f(r.hold_ms),
        str(min(len(r.release_taus_ms), 16)),
        "{ " + ", ".join("{ " + _f(a) + ", " + _f(b) + " }" for a, b in taus) + " }",
        str(k), arr(r.opto_weights if k else []),
        arr(([r.attack_ms] + list(r.opto_charge_ms[1:])) if k else []),
        arr(r.opto_release_ms if k else []),
        _d(r.opto_dose_k), _d(r.opto_level_k), _d(r.opto_hist_k),
        "1" if r.opto_hist_mid else "0", _d(r.opto_creep),
        "1" if r.opto_combine == "max" else "0", _d(max(0.0, r.opto_lin_db_s)),
    ]) + " }")


_CPP_EXT_STRUCT = """struct ReleaseBehaviour
{
    int name;        // 0 fixed, 1 auto, 2 opto
    int measured;    // 1 measured, 0 inferred (not measured)
    int mode;        // 0 single, 1 program, 2 dual, 3 auto (legacy), 4 opto
    float attackMs;  // the behaviour's attack (opto: branch 0 charge time constant)
    float releaseMs;
    float linDbS;    // linear release rate in dB/s (single / program), 0 = off
    float fastMs;
    float slowMs;
    float fastFraction;
    float memoryMs;
    float autoDepth;
    float autoCurve;
    float holdMs;
    int tauCount;
    CurvePoint taus[16];   // program release: (grDb, tauMs)
    int optoK;             // opto: branch count
    double optoW[4];       // branch weights
    double optoCharge[4];  // charge time constants (ms); [0] = the attack
    double optoRelease[4]; // release time constants (ms)
    double optoDose;
    double optoLevel;
    double optoHist;
    int optoHistMid;
    double optoCreep;
    int optoMax;           // 0 sum, 1 max combiner
    double optoLin;        // dB/s
};

"""

_CPP_EXT_PUBLIC = """    // ---- release behaviours -------------------------------------------------
    int getReleaseBehaviourCount() const { return parameters_.releaseBehaviourCount; }
    int getReleaseBehaviour() const { return parameters_.releaseBehaviour; }
    // Display order: measured behaviours first; the others are labelled "(inferred)".
    static const char* releaseBehaviourLabel(int i)
    {
        static const char* const labels[] = { @LABELS@ };
        return (i >= 0 && i < @COUNT@) ? labels[i] : "";
    }

    // Switches the release behaviour (index in display order). The new behaviour's state is
    // initialised from the current GR so its output GR equals the current GR (no gain step),
    // then it follows its own law:
    //   single / program / lin: gr = g, hold = 0
    //   dual: fast = g * f, slow = g * (1 - f)
    //   legacy auto: fast = slow = memory = g
    //   opto sum / max: states carried (and rescaled so the combiner gives g) when the old
    //     behaviour is opto with the same variant structure, else y_i = g * w_i / sum(w)
    //     (sum) or g * w_i / max(w) (max)
    void setReleaseBehaviour(int index)
    {
        const int count = parameters_.releaseBehaviourCount;
        if (count <= 0)
            return;
        index = std::clamp(index, 0, count - 1);
        if (index == parameters_.releaseBehaviour)
            return;
        const ReleaseBehaviour old = parameters_.releaseBehaviours[parameters_.releaseBehaviour];
        parameters_.releaseBehaviour = index;
        applyBehaviour(parameters_.releaseBehaviours[index]);
        updateCoefficients();
        for (auto& c : channel_)
            mapReleaseState(c, old, parameters_.releaseBehaviours[index]);
    }

"""

_CPP_EXT_PRIVATE = """    // ---- release behaviours / opto ----------------------------------------------
    static constexpr double kOptoDoseRefDb = 10.0;
    enum Form { FormSingle = 0, FormDual, FormAuto, FormOptoSum, FormOptoMax };

    static int formOf(const ReleaseBehaviour& b)
    {
        if (b.mode == 4 && b.optoK >= 1)
            return b.optoMax ? FormOptoMax : FormOptoSum;
        if (b.mode == 2 && b.fastMs > 0.0f && b.slowMs > 0.0f)
            return FormDual;
        if (b.mode == 3 && b.fastMs > 0.0f && b.slowMs > 0.0f)
            return FormAuto;
        return FormSingle;
    }

    static bool sameOptoStructure(const ReleaseBehaviour& a, const ReleaseBehaviour& b)
    {
        return a.optoK == b.optoK && (a.optoDose > 0.0) == (b.optoDose > 0.0)
               && (a.optoHist > 0.0) == (b.optoHist > 0.0) && a.optoHistMid == b.optoHistMid
               && (a.optoCreep > 0.0) == (b.optoCreep > 0.0)
               && (a.optoLevel > 0.0) == (b.optoLevel > 0.0)
               && (a.optoLin > 0.0) == (b.optoLin > 0.0);
    }

    void applyBehaviour(const ReleaseBehaviour& b)
    {
        parameters_.releaseMode = b.mode;
        // The Attack knob is kept across switches: the behaviour's attack is the knob scaled by
        // the behaviour's attack / the attack of the model (as CompLensCore does).
        attackScale_ = b.attackMs / std::max(attackRefMs_, 1.0e-6f);
        parameters_.attackMs = attackKnobMs_ * attackScale_;
        parameters_.releaseMs = b.releaseMs;
        parameters_.releaseLinDbS = b.linDbS;
        parameters_.releaseFastMs = b.fastMs;
        parameters_.releaseSlowMs = b.slowMs;
        parameters_.releaseFastFraction = b.fastFraction;
        parameters_.releaseMemoryMs = b.memoryMs;
        parameters_.releaseAutoDepth = b.autoDepth;
        parameters_.releaseAutoCurve = b.autoCurve;
        parameters_.holdMs = b.holdMs;
        parameters_.releaseDual = (b.mode == 2 && b.fastMs > 0.0f && b.slowMs > 0.0f) ? 1 : 0;
        parameters_.releaseAuto = (b.mode == 3 && b.fastMs > 0.0f && b.slowMs > 0.0f) ? 1 : 0;
        parameters_.releaseProgram = 0.0f;
        parameters_.releaseTauCount = b.tauCount;
        for (int i = 0; i < 16; ++i)
            parameters_.releaseTaus[i] = b.taus[i];
    }

    static void mapReleaseState(ChannelState& c, const ReleaseBehaviour& o, const ReleaseBehaviour& n)
    {
        const double g = c.grDb;
        const int form = formOf(n);
        double prev[4];
        for (int i = 0; i < 4; ++i)
            prev[i] = c.opto[i];
        c.hold = 0.0f;
        c.grFast = c.grSlow = c.memory = 0.0f;
        for (auto& y : c.opto)
            y = 0.0;
        if (form == FormDual)
        {
            const double f = std::min(std::max((double)n.fastFraction, 0.0), 1.0);
            c.grFast = (float)(g * f);
            c.grSlow = (float)(g * (1.0 - f));
            return;
        }
        if (form == FormAuto)
        {
            c.grFast = c.grSlow = c.memory = (float)g;
            return;
        }
        if (form == FormSingle)
            return;
        const bool useMax = form == FormOptoMax;
        const int k = n.optoK;
        if (formOf(o) >= FormOptoSum && sameOptoStructure(o, n))
        {
            double cur = 0.0;
            for (int i = 0; i < k; ++i)
                cur = useMax ? std::max(cur, prev[i]) : cur + prev[i];
            if (cur > 1.0e-12)
            {
                for (int i = 0; i < k; ++i)
                    c.opto[i] = prev[i] * (g / cur);
                return;
            }
        }
        double ref = 0.0;
        for (int i = 0; i < k; ++i)
            ref = useMax ? std::max(ref, n.optoW[i]) : ref + n.optoW[i];
        for (int i = 0; i < k; ++i)
            c.opto[i] = ref > 1.0e-12 ? g * n.optoW[i] / ref : (useMax ? g : g / (double)k);
    }

    static double stepFraction(double ms, double sr)
    {
        return -std::expm1(-1.0 / std::max(ms * 0.001 * sr, 1.0));
    }

    void updateOptoCoefficients()
    {
        const ReleaseBehaviour& b = parameters_.releaseBehaviours[parameters_.releaseBehaviour];
        optoMode_ = b.mode == 4 && b.optoK >= 1;
        // The Release knob (releaseMs, if exposed) stretches the release time; 1 at the default.
        releaseScale_ = std::max((double)parameters_.releaseMs, 0.1) / std::max((double)b.releaseMs, 0.1);
        releaseLinStep_ = parameters_.releaseLinDbS > 0.0f
                              ? (float)((double)parameters_.releaseLinDbS / (sampleRate_ * releaseScale_)) : 0.0f;
        if (!optoMode_)
            return;
        const double sr = sampleRate_;
        const int k = b.optoK;
        optoK_ = k;
        for (int i = 0; i < k; ++i)
        {
            optoW_[i] = b.optoW[i];
            optoAc_[i] = stepFraction(i == 0 ? (double)parameters_.attackMs : b.optoCharge[i], sr);
            optoAr_[i] = stepFraction(b.optoRelease[i] * releaseScale_, sr);
        }
        optoTr0_ = std::max(b.optoRelease[0] * releaseScale_ * 0.001 * sr, 1.0);
        optoWref_ = std::max(b.optoW[k - 1] * kOptoDoseRefDb, 1.0e-6);
        optoDose_ = b.optoDose;
        optoMax_ = b.optoMax != 0;
        optoLin_ = b.optoLin > 0.0 ? b.optoLin / (sr * releaseScale_) : 0.0;
        optoExt_ = b.optoLevel > 0.0 || b.optoHist > 0.0 || b.optoHistMid != 0 || b.optoCreep > 0.0;
        optoTa_ = std::max((double)parameters_.attackMs * 0.001 * sr, 1.0);
        optoLevel_ = b.optoLevel;
        optoHist_ = b.optoHist;
        optoHistMid_ = b.optoHistMid != 0;
        optoCreep_ = b.optoCreep;
    }

    // One sample of the opto recursion (complens/model.py opto_step): updates y, returns GR dB.
    double optoStep(double* y, double tgt) const
    {
        const int n = optoK_;
        const double ar0 = optoDose_ > 0.0
                               ? -std::expm1(-1.0 / (optoTr0_ * (1.0 + optoDose_ * y[n - 1] / optoWref_)))
                               : optoAr_[0];
        double total = 0.0;
        const double hf = (optoExt_ && optoHist_ > 0.0) ? 1.0 + optoHist_ * (y[n - 1] / optoWref_) : 1.0;
        for (int i = 0; i < n; ++i)
        {
            double t = optoW_[i] * tgt;
            if (optoExt_ && i == n - 1 && optoCreep_ > 0.0)
                t *= 1.0 + optoCreep_;
            double yi = y[i];
            if (t > yi)
            {
                double a = optoAc_[i];
                if (optoExt_ && i == 0)
                {
                    double f = hf;
                    if (optoLevel_ > 0.0)
                        f *= 1.0 + optoLevel_ * (t - yi) / kOptoDoseRefDb;
                    a = f == 1.0 ? optoAc_[0] : -std::expm1(-f / optoTa_);
                }
                else if (optoExt_ && optoHistMid_ && i < n - 1 && hf != 1.0)
                    a = -std::expm1(std::log1p(-optoAc_[i]) * hf);
                yi += (t - yi) * a;
            }
            else
            {
                yi += (t - yi) * (i == 0 ? ar0 : optoAr_[i]);
                if (optoLin_ > 0.0 && i == n - 1)
                    yi = std::max(yi - optoLin_, t);
            }
            y[i] = yi;
            total = optoMax_ ? std::max(total, yi) : total + yi;
        }
        return total;
    }

    float programReleaseCoeff(float gr) const
    {
        const int n = parameters_.releaseTauCount;
        double tau;
        if (gr <= parameters_.releaseTaus[0].overDb)
            tau = parameters_.releaseTaus[0].grDb;
        else if (gr >= parameters_.releaseTaus[n - 1].overDb)
            tau = parameters_.releaseTaus[n - 1].grDb;
        else
        {
            int i = 1;
            while (i < n - 1 && gr > parameters_.releaseTaus[i].overDb)
                ++i;
            const double x0 = parameters_.releaseTaus[i - 1].overDb, x1 = parameters_.releaseTaus[i].overDb;
            const double y0 = parameters_.releaseTaus[i - 1].grDb, y1 = parameters_.releaseTaus[i].grDb;
            tau = y0 + (gr - x0) / (x1 - x0) * (y1 - y0);
        }
        return std::exp(-1.0f / std::max((float)(tau * releaseScale_) * 0.001f * (float)sampleRate_, 1.0f));
    }

"""


def _swap(text: str, old: str, new: str) -> str:
    if old not in text:
        raise AssertionError(f"extended precision patch: {old!r} not found")
    return text.replace(old, new)


def _ext_precision_cpp(text: str) -> str:
    """Extended code path only: the release coefficient and the release recursion in double
    (float32 coefficients of long releases leave up to 0.011 dB of drift against the double
    reference). The plain generated text is not touched."""
    text = _swap(text, "    void updateCoefficients()" + "\n",
                 "    static double smoothCoeffD(double ms, double sr)" + "\n" + "    {" + "\n"
                 + "        return std::exp(-1.0 / std::max(ms * 0.001 * sr, 1.0));" + "\n" + "    }" + "\n" + "\n"
                 + "    void updateCoefficients()" + "\n")
    text = _swap(text, "releaseCoeff_ = smoothCoeff(parameters_.releaseMs, sampleRate_);",
                 "releaseCoeff_ = smoothCoeffD(parameters_.releaseMs, sampleRate_);")
    text = _swap(text, "float releaseCoeff_ = 0.999f;", "double releaseCoeff_ = 0.999;")
    text = _swap(text, "float coeff = releaseCoeff_;", "double coeff = releaseCoeff_;")
    text = _swap(text, "c.grDb = coeff * c.grDb + (1.0f - coeff) * target;",
                 "c.grDb = (float)(coeff * c.grDb + (1.0 - coeff) * target);")
    return text


def _ext_precision_snex(text: str) -> str:
    """Extended SNEX code path only: the release coefficient and its recursion in double."""
    text = _swap(text, "float releaseCoeff = 0.999f;", "double releaseCoeff = 0.999;")
    text = _swap(text, "releaseCoeff = Math.exp(-1.0f / Math.max(releaseMs * 0.001f * (float)sr, 1.0f));",
                 "releaseCoeff = Math.exp(-1.0 / Math.max((double)releaseMs * 0.001 * sr, 1.0));")
    text = _swap(text, "float releaseCoeffFor(float gr)", "double releaseCoeffFor(float gr)")
    text = _swap(text, "return Math.exp(-1.0f / Math.max((float)tau * 0.001f * (float)sr, 1.0f));",
                 "return Math.exp(-1.0 / Math.max(tau * 0.001 * sr, 1.0));")
    text = text.replace("float rc = releaseCoeffFor(", "double rc = releaseCoeffFor(")
    text = re.sub(r"float v = rc \* (\w+) \+ \(1\.0f - rc\) \* t;",
                  r"float v = (float)(rc * \1 + (1.0 - rc) * t);", text)
    text = re.sub(r"(gr[01]) = rc \* gr([01]) \+ \(1\.0f - rc\) \* (t[01]);",
                  r"\1 = (float)(rc * gr\2 + (1.0 - rc) * \3);", text)
    return text


# ---------------------------------------------------------------------------
# Analogue Stereo (Revision 9) in the generated headers
# ---------------------------------------------------------------------------
# A model with ``analog_offsets`` gets the per-channel component-tolerance variant baked into the
# generated cores as constants (channel 0 = L, channel 1 = R, a mono stream uses none). The
# variant is added by patching the finished text, so a model without offsets keeps exactly the text
# it had before. The switch (Analogue Stereo parameter) selects the variant at run time; with the
# switch off the single (shared) coefficient set and the original sample loop run, so the output
# equals the model without offsets.
#
# Where each term acts (same as complens/model.py and CompLensCore.h):
#   detector_scale   RMS window and peak release of the channel's detector (time scale)
#   threshold_db     added to the level (dB) after the link and the hysteresis, before the gain computer
#   attack_scale     attack-type times (attack, opto charge times)
#   release_scale    release-type times (release, taus, fast / slow / memory, hold, opto release);
#                    the linear release rates are divided by it
#   gr_scale         the gain cell applies G_c = GR * gr_scale (also GR distortion, auto makeup,
#                    the feedback value and the reported GR); the state stays unscaled
#   gain_db          added to the makeup
#   gr_dist_scale    multiplies k2 and k3
#   drive_scale      multiplies the tanh drive
#   hyst_scale       multiplies the hysteresis width
# The time terms build one coefficient set per channel (the shared update runs with the channel's
# scales and the result is saved); the sample loop loads the channel's set before it runs the
# detector or the release of that channel.

_AN_SHORT = ("Thr", "Grs", "Gain", "Atk", "Rel", "Det", "Gds", "Drv", "Hys")   # order of ANALOG_TERMS


def _analog_sets(ext: bool) -> list[tuple[str, str, str, int]]:
    """(member stem, type, field, array length) of the time-dependent coefficients that are
    saved per channel. The member is ``<stem>_`` in C++ and ``<stem>`` in SNEX."""
    rel_t = "double" if ext else "float"
    sets = [("attackCoeff", "float", 0), ("releaseCoeff", rel_t, 0), ("releaseFastCoeff", "float", 0),
            ("releaseSlowCoeff", "float", 0), ("releaseMemoryCoeff", "float", 0),
            ("detectorReleaseCoeff", "float", 0), ("rmsAlpha", "float", 0), ("holdSamples", "float", 0),
            ("anRel", "double", 0)]
    if ext:
        sets += [("releaseScale", "double", 0), ("releaseLinStep", "float", 0), ("optoAc", "double", 4),
                 ("optoAr", "double", 4), ("optoTr0", "double", 0), ("optoTa", "double", 0),
                 ("optoLin", "double", 0)]
    return [(n, t, n[0].lower() + n[1:], k) for n, t, k in sets]


def _analog_cpp(text: str, p: CompressorParams, info: Optional[dict[str, Any]]) -> str:
    """Generated C++ header text with the Analogue Stereo variant (see the block comment above)."""
    ch = analog_channels(p)
    if ch is None:
        return text
    ext = info is not None
    # -- 1. comment of the switch
    text = _swap(text,
                 "    // Analogue Stereo switch (0 off / 1 on). This generated core is the single (shared) model: it\n"
                 "    // keeps the flag but does not render the per-channel component-tolerance variant; that is\n"
                 "    // done by the CompLens runtime node (CompLensCore.h, node format version 5).\n",
                 "    // Analogue Stereo switch (0 off / 1 on). On renders the per-channel component-tolerance\n"
                 "    // variant (the offsets baked in kAnalog: channel 0 = L, channel 1 = R, a mono stream uses\n"
                 "    // none); off is the single model. The channel states carry over a switch.\n")
    # -- 2. time coefficients of the shared update take the channel's scales (1.0 = unchanged)
    text = _swap(text, "attackCoeff_ = smoothCoeff(parameters_.attackMs, sampleRate_);",
                 "attackCoeff_ = smoothCoeff((float)(parameters_.attackMs * anAtk_), sampleRate_);")
    text, n = re.subn(r"releaseCoeff_ = (smoothCoeffD?)\(parameters_\.releaseMs, sampleRate_\);",
                      lambda m: (f"releaseCoeff_ = {m.group(1)}("
                                 + ("parameters_.releaseMs * anRel_" if m.group(1) == "smoothCoeffD"
                                    else "(float)(parameters_.releaseMs * anRel_)") + ", sampleRate_);"), text)
    if n != 1:
        raise AssertionError("analogue patch: release coefficient line not found")
    for fld in ("Fast", "Slow", "Memory"):
        text = _swap(text, f"smoothCoeff(std::max(parameters_.release{fld}Ms, 0.1f), sampleRate_)",
                     f"smoothCoeff(std::max((float)(parameters_.release{fld}Ms * anRel_), 0.1f), sampleRate_)")
    text = _swap(text, "detectorReleaseCoeff_ = smoothCoeff(parameters_.detectorReleaseMs, sampleRate_);",
                 "detectorReleaseCoeff_ = smoothCoeff((float)(parameters_.detectorReleaseMs * anDet_), sampleRate_);")
    text = _swap(text, "rmsAlpha_ = smoothCoeff(parameters_.rmsWindowMs, sampleRate_);",
                 "rmsAlpha_ = smoothCoeff((float)(parameters_.rmsWindowMs * anDet_), sampleRate_);")
    text = _swap(text, "holdSamples_ = parameters_.holdMs * 0.001f * (float)sampleRate_;",
                 "holdSamples_ = parameters_.holdMs * (float)anRel_ * 0.001f * (float)sampleRate_;")
    text = _swap(text, "const float tau = parameters_.releaseMs * (1.0f + releaseProgram_",
                 "const float tau = parameters_.releaseMs * (float)anRel_ * (1.0f + releaseProgram_")
    if ext:
        text = _swap(text, "releaseScale_ = std::max((double)parameters_.releaseMs, 0.1) / std::max((double)b.releaseMs, 0.1);",
                     "releaseScale_ = std::max((double)parameters_.releaseMs, 0.1) / std::max((double)b.releaseMs, 0.1) * anRel_;")
        text = _swap(text, "optoAc_[i] = stepFraction(i == 0 ? (double)parameters_.attackMs : b.optoCharge[i], sr);",
                     "optoAc_[i] = stepFraction((i == 0 ? (double)parameters_.attackMs : b.optoCharge[i]) * anAtk_, sr);")
        text = _swap(text, "optoTa_ = std::max((double)parameters_.attackMs * 0.001 * sr, 1.0);",
                     "optoTa_ = std::max((double)parameters_.attackMs * anAtk_ * 0.001 * sr, 1.0);")
    # -- 3. the gain computer's output drive
    text = _swap(text, "    float shape(float x) const\n", "    float shape(float x, float driveScale = 1.0f) const\n")
    text = _swap(text, "const float d = std::max(parameters_.outputDrive, 0.001f);",
                 "const float d = std::max(parameters_.outputDrive * driveScale, 0.001f);")
    # -- 4. the shared update becomes updateTimeCoefficients; updateCoefficients builds the sets
    sets = _analog_sets(ext)
    save = []
    load = []
    decl = []
    for stem, typ, fld, k in sets:
        mem = stem + "_"
        if k:
            decl.append(f"        {typ} {fld}[{k}];")
            save.append(f"        for (int i = 0; i < {k}; ++i)\n            s.{fld}[i] = {mem}[i];")
            load.append(f"        for (int i = 0; i < {k}; ++i)\n            {mem}[i] = s.{fld}[i];")
        else:
            decl.append(f"        {typ} {fld} = 0;")
            save.append(f"        s.{fld} = {mem};")
            load.append(f"        {mem} = s.{fld};")
    table = ",\n        ".join("{ " + ", ".join(_d(c[k]) for k in ANALOG_TERMS) + " }" for c in ch)
    block = """    // ---- Analogue Stereo (component-tolerance L/R variant) ------------------------
    // Baked offsets of channel 0 (L) and 1 (R), the terms in the order of complens ANALOG_TERMS:
    // threshold dB, gr scale, gain dB, attack scale, release scale, detector scale, GR distortion
    // scale, drive scale, hysteresis scale.
    static constexpr double kAnalog[2][9] = {
        @TABLE@
    };

    struct TimeSet
    {
@DECL@
    };

    void saveTime(TimeSet& s) const
    {
@SAVE@
    }

    void loadTime(const TimeSet& s)
    {
@LOAD@
    }

    // The shared set again, after the analogue loop has loaded a channel's set.
    void loadSharedTime()
    {
        if (tcDirty_)
        {
            loadTime(tcShared_);
            tcDirty_ = false;
        }
    }

    // Play operator of the channel with its own width (hysteresisDb * hyst_scale).
    float hysteresisAn(ChannelState& c, float levelDb, float scale) const
    {
        const float h = 0.5f * (parameters_.hysteresisDb * scale);
        if (!c.hystInit)
        {
            c.hyst = levelDb;
            c.hystInit = true;
        }
        else
            c.hyst = std::min(std::max(c.hyst, levelDb - h), levelDb + h);
        return c.hyst;
    }

    // gainCell with the effective GR ge = GR * gr_scale and the coefficients scaled by gds.
    float gainCellAn(float x, float gc, ChannelState& c, float ge, float gds) const
    {
        const float g = ge > 0.0f ? ge : 0.0f;
        const float v = x * gc;
        const float c2 = (parameters_.grDistK2a * gds + parameters_.grDistK2b * gds * g) * g;
        const float c3 = (parameters_.grDistK3a * gds + parameters_.grDistK3b * gds * g) * g;
        const float d = c2 * v * v + c3 * v * v * v;
        c.gdLp += grDistAlpha_ * (d - c.gdLp);
        if (std::fabs(c.gdLp) < 1.0e-30f)
            c.gdLp = 0.0f;
        return v + (d - c.gdLp);
    }

    // The sample loop of the variant (two channels, switch on): per channel detector and
    // ballistics coefficient sets, the threshold offset after the link and the hysteresis, the gain
    // cell with G_c = GR * gr_scale, makeup + gain offset, GR distortion scale, drive scale.
    void processBlockAnalog(float* const* channels, int numSamples)
    {
        tcDirty_ = true;
        const bool grDist = parameters_.grDistEnabled != 0
                            && (parameters_.grDistK2a != 0.0f || parameters_.grDistK2b != 0.0f
                                || parameters_.grDistK3a != 0.0f || parameters_.grDistK3b != 0.0f);
        const float thr0 = (float)kAnalog[0][0], thr1 = (float)kAnalog[1][0];
        const float grs0 = (float)kAnalog[0][1], grs1 = (float)kAnalog[1][1];
        const float gain0 = (float)kAnalog[0][2], gain1 = (float)kAnalog[1][2];
        const float gds0 = (float)kAnalog[0][6], gds1 = (float)kAnalog[1][6];
        const float ds0 = (float)kAnalog[0][7], ds1 = (float)kAnalog[1][7];
        const float hs0 = (float)kAnalog[0][8], hs1 = (float)kAnalog[1][8];
        for (int i = 0; i < numSamples; ++i)
        {
            const float x0 = channels[0][i] * inputGain_;
            const float x1 = channels[1][i] * inputGain_;

            loadTime(tcs_[0]);
            const float d0 = detect(x0, 0);
            loadTime(tcs_[1]);
            const float d1 = detect(x1, 1);
            const float level = link(d0, d1, 2);

            float l0, l1;
            if (parameters_.stereoLink == 2)
            {
                l0 = gainToDb(d0);
                l1 = gainToDb(d1);
            }
            else
            {
                l0 = l1 = gainToDb(level);
            }
            if (parameters_.hysteresisDb > 0.0f)
            {
                l0 = hysteresisAn(channel_[0], l0, hs0);
                l1 = hysteresisAn(channel_[1], l1, hs1);
            }
            loadTime(tcs_[0]);
            processGain(targetGainReductionDb(l0 + thr0), 0, false);
            loadTime(tcs_[1]);
            processGain(targetGainReductionDb(l1 + thr1), 1, false);

            const float ge0 = channel_[0].grDb * grs0;
            const float ge1 = channel_[1].grDb * grs1;
            const float gc0 = dbToGain(-ge0);
            const float gc1 = dbToGain(-ge1);
            const float post0 = -ge0 + parameters_.makeupDb + parameters_.outputGainDb + gain0
                                + parameters_.autoMakeup * ge0;
            const float post1 = -ge1 + parameters_.makeupDb + parameters_.outputGainDb + gain1
                                + parameters_.autoMakeup * ge1;

            float y0, y1;
            if (grDist)
            {
                y0 = shape(gainCellAn(x0, gc0, channel_[0], ge0, gds0) * dbToGain(post0 + ge0), ds0);
                y1 = shape(gainCellAn(x1, gc1, channel_[1], ge1, gds1) * dbToGain(post1 + ge1), ds1);
            }
            else
            {
                y0 = shape(x0 * dbToGain(post0), ds0);
                y1 = shape(x1 * dbToGain(post1), ds1);
            }
            y0 = x0 * (1.0f - parameters_.mix) + y0 * parameters_.mix;
            y1 = x1 * (1.0f - parameters_.mix) + y1 * parameters_.mix;

            channels[0][i] = y0;
            channels[1][i] = y1;

            channel_[0].feedback = x0 * gc0;
            channel_[1].feedback = x1 * gc1;
            lastGainReductionDb_ = 0.5f * (ge0 + ge1);
        }
    }

    void updateCoefficients()
    {
        for (int c = 0; c < 2; ++c)
        {
            anAtk_ = kAnalog[c][3];
            anRel_ = kAnalog[c][4];
            anDet_ = kAnalog[c][5];
            updateTimeCoefficients();
            saveTime(tcs_[c]);
        }
        anAtk_ = anRel_ = anDet_ = 1.0;
        updateTimeCoefficients();
        saveTime(tcShared_);
        tcDirty_ = false;
    }

"""
    block = (block.replace("@TABLE@", table).replace("@DECL@", "\n".join(decl))
             .replace("@SAVE@", "\n".join(save)).replace("@LOAD@", "\n".join(load)))
    text = _swap(text, "    void updateCoefficients()\n    {\n        attackCoeff_",
                 block + "    void updateTimeCoefficients()\n    {\n        attackCoeff_")
    # -- 5. members
    text = _swap(text, "    Parameters parameters_;\n",
                 "    Parameters parameters_;\n    double anAtk_ = 1.0, anRel_ = 1.0, anDet_ = 1.0;   // scales of the set being computed\n"
                 "    TimeSet tcs_[2];        // coefficient sets of channel L and R\n"
                 "    TimeSet tcShared_;      // the shared (single model) set\n"
                 "    bool tcDirty_ = false;  // a channel's set is loaded\n")
    # -- 6. dispatch
    text = _swap(text, "        const int nc = std::min(numChannels, MaxChannels);\n",
                 "        const int nc = std::min(numChannels, MaxChannels);\n"
                 "        if (parameters_.analogStereo != 0 && nc > 1)\n"
                 "        {\n"
                 "            processBlockAnalog(channels, numSamples);\n"
                 "            return;\n"
                 "        }\n"
                 "        loadSharedTime();\n")
    return text


# ---------------------------------------------------------------------------
# Feedback topology in the generated C++ header
# ---------------------------------------------------------------------------
# The C++ core always stored the feedback value (x * gc of the previous sample, gc from the applied
# GR; with Analogue Stereo the effective GR * gr_scale) but its detector heard the input. A model with
# topology "feedback" gets the detector input switched at run time on parameters_.topology (the SNEX
# header, complens/model.py and CompLensCore.h do the same). The switch is patched into the finished
# text so that a feed-forward model keeps exactly the text (and output) it had before. Consequence: only
# a header exported from a feedback model can switch; in a feed-forward export setTopology() and the
# topology parameter do not change the detector (the SNEX header always switches).

def _feedback_cpp(text: str) -> str:
    """Generated C++ header text whose detectors hear the feedback value when topology is 1."""
    text = _swap(text,
                 "            float d0 = detect(x0, 0);\n"
                 "            float d1 = nc > 1 ? detect(x1, 1) : d0;\n",
                 "            // Topology 1 (feedback): the detector hears the gain cell output of the previous sample.\n"
                 "            const bool fb = parameters_.topology != 0;\n"
                 "            float d0 = detect(fb ? channel_[0].feedback : x0, 0);\n"
                 "            float d1 = nc > 1 ? detect(fb ? channel_[1].feedback : x1, 1) : d0;\n")
    if "processBlockAnalog" in text:
        text = _swap(text,
                     "            loadTime(tcs_[0]);\n"
                     "            const float d0 = detect(x0, 0);\n"
                     "            loadTime(tcs_[1]);\n"
                     "            const float d1 = detect(x1, 1);\n",
                     "            const bool fb = parameters_.topology != 0;   // feedback: previous x * gc\n"
                     "            loadTime(tcs_[0]);\n"
                     "            const float d0 = detect(fb ? channel_[0].feedback : x0, 0);\n"
                     "            loadTime(tcs_[1]);\n"
                     "            const float d1 = detect(fb ? channel_[1].feedback : x1, 1);\n")
    return text


def _snex_plain_release_step(s: int) -> str:
    """Release of channel ``s`` for the plain (single behaviour) SNEX core, the per-channel form of
    _SNEX_RELEASE_PLAIN (the analogue loop runs the two channels with different coefficient sets)."""
    g, gf, gs, m = f"gr{s}", f"grFast{s}", f"grSlow{s}", f"mem{s}"
    return f"""\tfloat releasePlain{s}(float t)
\t{{
\t\tif (releaseAuto > 0.5f)
\t\t{{
\t\t\tif (t > {g}) {{ {gf} = attackCoeff * {gf} + (1.0f - attackCoeff) * t; {gs} = attackCoeff * {gs} + (1.0f - attackCoeff) * t; }}
\t\t\telse {{ {gf} = releaseFastCoeff * {gf} + (1.0f - releaseFastCoeff) * t; {gs} = releaseSlowCoeff * {gs} + (1.0f - releaseSlowCoeff) * t; }}
\t\t\tif ({g} >= {m}) {m} = {g}; else {m} = releaseMemoryCoeff * {m} + (1.0f - releaseMemoryCoeff) * {g};
\t\t\tfloat w = Math.min(Math.max(releaseAutoDepth * Math.pow(Math.min(Math.max({m}, 0.0f), 24.0f) / 12.0f, releaseAutoCurve), 0.0f), 1.0f);
\t\t\treturn (1.0f - w) * {gf} + w * {gs};
\t\t}}
\t\tif (releaseDual > 0.5f)
\t\t{{
\t\t\tfloat total = {gf} + {gs};
\t\t\tif (t > total)
\t\t\t{{
\t\t\t\t{gf} = attackCoeff * {gf} + (1.0f - attackCoeff) * t * releaseFastFraction;
\t\t\t\t{gs} = attackCoeff * {gs} + (1.0f - attackCoeff) * t * (1.0f - releaseFastFraction);
\t\t\t}}
\t\t\telse
\t\t\t{{
\t\t\t\t{gf} = releaseFastCoeff * {gf} + (1.0f - releaseFastCoeff) * t * releaseFastFraction;
\t\t\t\t{gs} = releaseSlowCoeff * {gs} + (1.0f - releaseSlowCoeff) * t * (1.0f - releaseFastFraction);
\t\t\t}}
\t\t\treturn {gf} + {gs};
\t\t}}
\t\tif (t > {g}) return attackCoeff * {g} + (1.0f - attackCoeff) * t;
\t\tfloat rc = releaseCoeffFor({g});
\t\treturn rc * {g} + (1.0f - rc) * t;
\t}}

"""


def _snex_gain_cell_an(s: int) -> str:
    return (f"\tfloat gainCellAn{s}(float x, float gc, float ge, float gds)\n\t{{\n"
            "\t\tfloat g = ge > 0.0f ? ge : 0.0f;\n"
            "\t\tfloat v = x * gc;\n"
            "\t\tfloat c2 = (grDistK2a * gds + grDistK2b * gds * g) * g;\n"
            "\t\tfloat c3 = (grDistK3a * gds + grDistK3b * gds * g) * g;\n"
            "\t\tfloat d = c2 * v * v + c3 * v * v * v;\n"
            f"\t\tgdLp{s} = gdLp{s} + gdAlpha * (d - gdLp{s});\n"
            f"\t\tif ((gdLp{s} < 0.0f ? -gdLp{s} : gdLp{s}) < 0.000000000000000000000000000001f) gdLp{s} = 0.0f;\n"
            f"\t\treturn v + (d - gdLp{s});\n\t}}\n\n")


def _analog_snex(text: str, p: CompressorParams, info: Optional[dict[str, Any]]) -> str:
    """Generated SNEX header text with the Analogue Stereo variant (see the block comment above)."""
    ch = analog_channels(p)
    if ch is None:
        return text
    ext = info is not None
    # -- 1. comment of the switch member
    text = _swap(text, "// runtime switch (parameter Analogue Stereo): flag only, the generated core is the single model",
                 "// runtime switch (parameter Analogue Stereo): on renders the baked per-channel variant, off is the single model")
    # -- 2. time coefficients take the scales of the set being computed (1.0 = unchanged)
    text = _swap(text, "attackCoeff = Math.exp(-1.0f / Math.max(attackMs * 0.001f * (float)sr, 1.0f));",
                 "attackCoeff = Math.exp(-1.0f / Math.max(attackMs * (float)anAtk * 0.001f * (float)sr, 1.0f));")
    if ext:
        text = _swap(text, "releaseCoeff = Math.exp(-1.0 / Math.max((double)releaseMs * 0.001 * sr, 1.0));",
                     "releaseCoeff = Math.exp(-1.0 / Math.max((double)releaseMs * anRel * 0.001 * sr, 1.0));")
    else:
        text = _swap(text, "releaseCoeff = Math.exp(-1.0f / Math.max(releaseMs * 0.001f * (float)sr, 1.0f));",
                     "releaseCoeff = Math.exp(-1.0f / Math.max(releaseMs * (float)anRel * 0.001f * (float)sr, 1.0f));")
    for fld in ("Fast", "Slow", "Memory"):
        text = _swap(text, f"release{fld}Ms * 0.001f * (float)sr", f"release{fld}Ms * (float)anRel * 0.001f * (float)sr")
    text = _swap(text, "detectorReleaseMs * 0.001f * (float)sr", "detectorReleaseMs * (float)anDet * 0.001f * (float)sr")
    text = _swap(text, "Math.max(10.0f * 0.001f * (float)sr, 1.0f)", "Math.max(10.0f * (float)anDet * 0.001f * (float)sr, 1.0f)")
    if ext:
        text = _swap(text, "holdSamples = Math.max(0.0f, holdMs * 0.001f * (float)sr);",
                     "holdSamples = Math.max(0.0f, holdMs * (float)anRel * 0.001f * (float)sr);")
        text = _swap(text, "relScale = (double)Math.max(releaseMs, 0.1f) / (double)Math.max(releaseMsRef, 0.1f);",
                     "relScale = (double)Math.max(releaseMs, 0.1f) / (double)Math.max(releaseMsRef, 0.1f) * anRel;")
        text = _swap(text, "double atk = (double)attackMs;", "double atk = (double)attackMs * anAtk;")
        for i in (1, 2, 3):
            text = _swap(text, f"Math.max(oCharge{i} * 0.001 * sr, 1.0)", f"Math.max(oCharge{i} * anAtk * 0.001 * sr, 1.0)")
    else:
        text = _swap(text, "float tau = releaseMs * (1.0f + releaseProgram * Math.min(gr / 12.0f, 3.0f));",
                     "float tau = releaseMs * (float)anRel * (1.0f + releaseProgram * Math.min(gr / 12.0f, 3.0f));")
    # -- 3. the shared update becomes updateCoeffsBase; updateCoeffs builds the sets
    sets = _analog_sets(ext)
    members = []
    funcs = []
    for suf in ("L", "R", "S"):
        sv = []
        ld = []
        for stem, typ, fld, k in sets:
            if stem == "holdSamples" and not ext:
                continue        # the plain SNEX core has no hold
            names = [stem] if not k else None
            if k:       # SNEX has scalar members oAc0..3 / oAr0..3
                names = [f"{'oAc' if stem == 'optoAc' else 'oAr'}{i}" for i in range(k)]
            elif stem == "optoTr0":
                names = ["oTr0"]
            elif stem == "optoTa":
                names = ["oTa"]
            elif stem == "optoLin":
                names = ["oLin"]
            elif stem == "detectorReleaseCoeff":
                names = ["detReleaseCoeff"]
            elif stem == "releaseScale":
                names = ["relScale"]
            for nme in names:
                tv = f"t{suf}_{nme}"
                members.append(f"\t{typ} {tv} = {'0.0f' if typ == 'float' else '0.0'};")
                sv.append(f"\t\t{tv} = {nme};")
                ld.append(f"\t\t{nme} = {tv};")
        funcs.append(f"\tvoid saveTime{suf}()\n\t{{\n" + "\n".join(sv) + "\n\t}\n")
        funcs.append(f"\tvoid loadTime{suf}()\n\t{{\n" + "\n".join(ld) + "\n\t}\n")
    consts = []
    for side, c in zip(("L", "R"), ch):
        for short, term in zip(_AN_SHORT, ANALOG_TERMS):
            if short in ("Atk", "Rel", "Det"):
                consts.append(f"\tdouble an{short}{side} = {_d(c[term])};")
            else:
                consts.append(f"\tfloat an{short}{side} = {_f(c[term])};")
    gcell = _snex_gain_cell_an(0) + _snex_gain_cell_an(1)
    plain_rel = "" if ext else _snex_plain_release_step(0) + _snex_plain_release_step(1)
    rel0, rel1 = ("releaseStep0(t0)", "releaseStep1(t1)") if ext else ("releasePlain0(t0)", "releasePlain1(t1)")
    proc = """\t// The sample loop of the variant (two channels, switch on): per channel detector and
\t// ballistics coefficient sets, the threshold offset after the link and the hysteresis, the gain
\t// cell with G_c = GR * gr_scale, makeup + gain offset, GR distortion scale, drive scale.
\tvoid processSampleAn(float& out0, float& out1)
\t{
\t\tfloat x0 = out0 * inputGain;
\t\tfloat x1 = out1 * inputGain;
\t\ttcDirty = 1.0f;
\t\tloadTimeL();
\t\tfloat d0 = processDetector(topology > 0.5f ? fb0 : x0, 0);
\t\tloadTimeR();
\t\tfloat d1 = processDetector(topology > 0.5f ? fb1 : x1, 1);
\t\tfloat level = d0 > d1 ? d0 : d1;
\t\tbool independent = stereoLink > 1.5f && stereoLink < 2.5f;
\t\tif (independent) { /* independent */ }
\t\telse if (stereoLink > 2.5f) level = d0 + d1;
\t\telse if (stereoLink > 0.5f) level = Math.sqrt(0.5f * (d0 * d0 + d1 * d1));
\t\tfloat l0 = independent ? gainToDb(d0) : gainToDb(level);
\t\tfloat l1 = independent ? gainToDb(d1) : l0;
\t\tif (hysteresisDb > 0.0f)
\t\t{
\t\t\tfloat hh0 = 0.5f * (hysteresisDb * anHysL);
\t\t\tfloat hh1 = 0.5f * (hysteresisDb * anHysR);
\t\t\tif (hystInit < 0.5f) { hyst0 = l0; hyst1 = l1; hystInit = 1.0f; }
\t\t\telse
\t\t\t{
\t\t\t\thyst0 = Math.min(Math.max(hyst0, l0 - hh0), l0 + hh0);
\t\t\t\thyst1 = Math.min(Math.max(hyst1, l1 - hh1), l1 + hh1);
\t\t\t}
\t\t\tl0 = hyst0;
\t\t\tl1 = hyst1;
\t\t}
\t\tfloat t0 = targetGrDb(l0 + anThrL);
\t\tfloat t1 = targetGrDb(l1 + anThrR);
\t\tloadTimeL();
\t\tgr0 = @REL0@;
\t\tloadTimeR();
\t\tgr1 = @REL1@;
\t\tfloat ge0 = gr0 * anGrsL;
\t\tfloat ge1 = gr1 * anGrsR;
\t\tgeOut0 = ge0;
\t\tgeOut1 = ge1;
\t\tfloat gc0 = dbToGain(-ge0);
\t\tfloat gc1 = dbToGain(-ge1);
\t\tfloat y0 = x0 * dbToGain(-ge0 + makeupDb + anGainL + autoMakeup * ge0);
\t\tfloat y1 = x1 * dbToGain(-ge1 + makeupDb + anGainR + autoMakeup * ge1);
\t\tif (grDistEnabled > 0.5f && (grDistK2a != 0.0f || grDistK2b != 0.0f || grDistK3a != 0.0f || grDistK3b != 0.0f))
\t\t{
\t\t\ty0 = gainCellAn0(x0, gc0, ge0, anGdsL) * dbToGain(makeupDb + anGainL + autoMakeup * ge0);
\t\t\ty1 = gainCellAn1(x1, gc1, ge1, anGdsR) * dbToGain(makeupDb + anGainR + autoMakeup * ge1);
\t\t}
\t\tif (outputDrive > 0.001f)
\t\t{
\t\t\tfloat dr0 = outputDrive * anDrvL;
\t\t\tfloat dr1 = outputDrive * anDrvR;
\t\t\ty0 = Math.tanh(dr0 * y0) / Math.tanh(dr0);
\t\t\ty1 = Math.tanh(dr1 * y1) / Math.tanh(dr1);
\t\t}
\t\tfb0 = x0 * gc0; fb1 = x1 * gc1;
\t\tout0 = x0 * (1.0f - mix) + y0 * mix;
\t\tout1 = x1 * (1.0f - mix) + y1 * mix;
\t}

""".replace("@REL0@", rel0).replace("@REL1@", rel1)
    wrapper = """\t// Coefficient sets: the shared update runs once per channel with that channel's scales (the
\t// result is saved), then once unscaled (the single model).
\tvoid updateCoeffs()
\t{
\t\tanAtk = anAtkL; anRel = anRelL; anDet = anDetL;
\t\tupdateCoeffsBase();
\t\tsaveTimeL();
\t\tanAtk = anAtkR; anRel = anRelR; anDet = anDetR;
\t\tupdateCoeffsBase();
\t\tsaveTimeR();
\t\tanAtk = 1.0; anRel = 1.0; anDet = 1.0;
\t\tupdateCoeffsBase();
\t\tsaveTimeS();
\t\ttcDirty = 0.0f;
\t}

"""
    decl = ("\t// ---- Analogue Stereo (component-tolerance L/R variant): baked offsets, channel L / R ----\n"
            + "\n".join(consts) + "\n"
            "\tdouble anAtk = 1.0;     // scales of the coefficient set being computed\n"
            "\tdouble anRel = 1.0;\n\tdouble anDet = 1.0;\n"
            "\tfloat tcDirty = 0.0f;   // a channel's set is loaded\n"
            "\tfloat geOut0 = 0.0f;    // the GR the gain cell applies (GR * gr scale), per channel\n"
            "\tfloat geOut1 = 0.0f;\n" + "\n".join(members) + "\n")
    text = _swap(text, "\tfloat gdLp1 = 0.0f;\n", "\tfloat gdLp1 = 0.0f;\n" + decl)
    text = _swap(text, "\tvoid updateCoeffs()\n\t{\n",
                 wrapper + "\n".join(funcs) + "\n\tvoid updateCoeffsBase()\n\t{\n")
    # -- 4. the variant's loop and the dispatch
    text = _swap(text, "\tvoid processSample(float& out0, float& out1, bool stereo)\n\t{\n",
                 gcell + plain_rel + proc
                 + "\tvoid processSample(float& out0, float& out1, bool stereo)\n\t{\n"
                 "\t\tif (stereo && analogStereo > 0.5f)\n\t\t{\n\t\t\tprocessSampleAn(out0, out1);\n\t\t\treturn;\n\t\t}\n"
                 "\t\tif (tcDirty > 0.5f)\n\t\t{\n\t\t\tloadTimeS();\n\t\t\ttcDirty = 0.0f;\n\t\t}\n")
    text = _swap(text, "\t\tfb0 = x0 * gc0; fb1 = x1 * gc1;\n\t\tout0 = x0 * (1.0f - mix) + y0 * mix;\n\t\tif (stereo)",
                 "\t\tfb0 = x0 * gc0; fb1 = x1 * gc1;\n\t\tgeOut0 = gr0;\n\t\tgeOut1 = gr1;\n\t\tout0 = x0 * (1.0f - mix) + y0 * mix;\n\t\tif (stereo)")
    return text


def generate_cpp_header(p: CompressorParams, name: str = "UniversalCompressor",
                        parametric: bool = False, profile: str = "clone") -> str:
    _refuse_unsupported(p)
    info = _ext_info(p)
    top = info["top"] if info else p       # release fields of the default behaviour
    curve = [] if parametric else _clean_curve(p.curve, 64)
    specs = release_profile(profile, p)
    curve_x = ", ".join(_f(x) for x, _ in curve)
    curve_y = ", ".join(_f(y) for _, y in curve)
    filters = p.sidechain_filters[:2]
    filter_count = len(filters)
    f0 = filters[0] if filter_count > 0 else {"kind": "highpass", "freq_hz": 20.0, "q": 0.707, "gain_db": 0.0}
    f1 = filters[1] if filter_count > 1 else {"kind": "highpass", "freq_hz": 20.0, "q": 0.707, "gain_db": 0.0}
    release_count = len(top.release_taus_ms)
    rel_x = ", ".join(_f(float(x)) for x, _ in top.release_taus_ms) if release_count else "0.0f"
    rel_y = ", ".join(_f(float(y)) for _, y in top.release_taus_ms) if release_count else _f(top.release_ms)
    ext_struct = ext_params = ext_public = ext_private = ext_members = ext_channel = ""
    ext_update = ext_gain_pre = ext_program = ext_lin = ext_channel_reset = ""
    attack_set = "parameters_.attackMs = std::max(0.01f, v); "
    if info is not None:
        n_beh = len(info["beh"])
        ext_struct = _CPP_EXT_STRUCT
        inits = [_cpp_behaviour_init(n, b, r) for n, b, r in info["beh"]]
        inits += ["{ 0 }"] * (3 - n_beh)
        ext_params = (
            f"    float releaseLinDbS = {_f(max(0.0, top.release_lin_db_s))};\n"
            f"    int releaseBehaviourCount = {n_beh};\n"
            f"    int releaseBehaviour = {info['default']};\n"
            "    ReleaseBehaviour releaseBehaviours[3] = {\n        "
            + ",\n        ".join(inits) + "\n    };\n\n")
        ext_public = (_CPP_EXT_PUBLIC.replace("@COUNT@", str(n_beh)).replace(
            "@LABELS@", ", ".join('"' + s + '"' for s in info["labels"])) + "\n")
        ext_private = _CPP_EXT_PRIVATE
        ext_members = """    bool optoMode_ = false;
    int optoK_ = 0;
    double optoW_[4] = {}, optoAc_[4] = {}, optoAr_[4] = {};
    double optoTr0_ = 1.0, optoWref_ = 1.0, optoDose_ = 0.0, optoLin_ = 0.0, optoTa_ = 1.0;
    double optoLevel_ = 0.0, optoHist_ = 0.0, optoCreep_ = 0.0;
    bool optoMax_ = false, optoExt_ = false, optoHistMid_ = false;
    double releaseScale_ = 1.0;
    float releaseLinStep_ = 0.0f;
""" + (f"    float attackKnobMs_ = {_f(top.attack_ms)};\n    float attackRefMs_ = {_f(top.attack_ms)};\n"
       "    float attackScale_ = 1.0f;\n")
        attack_set = ("attackKnobMs_ = std::max(0.01f, v); "
                      "parameters_.attackMs = attackKnobMs_ * attackScale_; ")
        ext_channel = "        double opto[4] = {};\n"
        ext_update = "        updateOptoCoefficients();\n"
        ext_gain_pre = ("        if (optoMode_)\n        {\n"
                        "            c.grDb = (float)optoStep(c.opto, (double)target);\n"
                        "            return;\n        }\n")
        ext_program = ("                if (parameters_.releaseMode == 1 && parameters_.releaseTauCount > 0)\n"
                       "                    coeff = programReleaseCoeff(c.grDb);\n")
        ext_lin = ("\n                if (releaseLinStep_ > 0.0f)\n                {\n"
                   "                    c.grDb -= releaseLinStep_;\n"
                   "                    if (c.grDb < target)\n                        c.grDb = target;\n"
                   "                }")
        ext_channel_reset = "            for (auto& y : opto)\n                y = 0.0;\n"
    table_vals = [float(v) for v in p.output_table[:129]] if p.output_table else [0.0, 1.0]
    table = ", ".join(_f(v) for v in table_vals)
    _gd = gr_dist_coeffs(p)

    text = f"""// Generated by CompLens. Do not edit by hand; regenerate from model.json.
// Portable C++17 compressor core. No JUCE dependency.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace complens
{{
struct CurvePoint
{{
    float overDb;
    float grDb;
}};

struct BiquadSettings
{{
    int kind;        // 0 = highpass, 1 = lowpass, 2 = peaking, 3 = lowshelf, 4 = highshelf
    float freqHz;
    float q;
    float gainDb;
}};

{ext_struct}struct Parameters
{{
    int topology = {0 if p.topology == "feedforward" else 1}; // 0 FF, 1 FB
    int detector = {0 if p.detector == "peak" else 1};       // 0 peak, 1 RMS
    int stereoLink = {export_stereo_link(p.stereo_link)}; // 0 max, 1 mean, 2 independent, 3 sum
    int releaseMode = {_MODE_ID.get(top.release_mode, 3)};
    int releaseDual = {1 if top.release_mode == "dual" and top.release_fast_ms > 0 and top.release_slow_ms > 0 else 0};
    int releaseAuto = {1 if top.release_mode == "auto" and top.release_fast_ms > 0 and top.release_slow_ms > 0 else 0};
    int outputStage = {0 if p.output_stage == "none" else (1 if p.output_stage == "tanh" else (2 if p.output_stage == "clip" else 3))};

    float thresholdDb = {_f(p.threshold_db)};
    float ratio = {_f(p.ratio)};
    float ratioRef = {_f(p.ratio_ref if p.ratio_ref > 1.001 else p.ratio)};
    float kneeDb = {_f(p.knee_db)};
    float kneeRef = {_f(p.knee_ref if p.knee_ref > 0.01 else p.knee_db)};
    float attackMs = {_f(top.attack_ms)};
    float releaseMs = {_f(top.release_ms)};
    float releaseFastMs = {_f(top.release_fast_ms)};
    float releaseSlowMs = {_f(top.release_slow_ms)};
    float releaseFastFraction = {_f(top.release_fast_fraction)};
    float releaseMemoryMs = {_f(top.release_memory_ms)};
    float releaseAutoDepth = {_f(top.release_auto_depth)};
    float releaseAutoCurve = {_f(top.release_auto_curve)};
    float makeupDb = {_f(p.makeup_db)};
    float outputGainDb = {_f(p.output_gain_db)};
    float autoMakeup = {_f(p.auto_makeup)};
    float mix = {_f(p.mix)};
    float rmsWindowMs = {_f(p.rms_window_ms)};
    float detectorReleaseMs = {_f(p.detector_release_ms)};
    float holdMs = {_f(top.hold_ms)};
    float releaseProgram = {_f(0.0 if info is not None else _release_program(p))};
    float hysteresisDb = {_f(max(0.0, p.hysteresis_db))}; // play operator width on the detector level (dB), 0 = off
    int grDistEnabled = {1 if p.gr_dist_enabled else 0};  // runtime toggle (parameter GR Distortion)
    float grDistK2a = {_f(_gd[0])};
    float grDistK2b = {_f(_gd[1])};
    float grDistK3a = {_f(_gd[2])};
    float grDistK3b = {_f(_gd[3])};
    float grDistDcHz = {_f(p.gr_dist_dc_hz)};
    int analogStereo = {1 if p.analog_stereo else 0};   // runtime switch (parameter Analogue Stereo), see setAnalogStereo
    float outputDrive = {_f(p.output_drive)};
    float clipLevel = {_f(p.clip_level)};
    float inputGainDb = {_f(p.input_gain_db)};

    int sidechainFilterCount = {filter_count};
    BiquadSettings sidechainFilters[2] = {{
        {{ {int(f0.get('kind') == 'lowpass')}, {_f(float(f0.get('freq_hz', 20.0)))}, {_f(float(f0.get('q', 0.707)))}, {_f(float(f0.get('gain_db', 0.0)))} }},
        {{ {int(f1.get('kind') == 'lowpass')}, {_f(float(f1.get('freq_hz', 20.0)))}, {_f(float(f1.get('q', 0.707)))}, {_f(float(f1.get('gain_db', 0.0)))} }}
    }};

    int curveCount = {len(curve)};
    CurvePoint curve[64] = {{ {', '.join('{ ' + _f(x) + ', ' + _f(y) + ' }' for x, y in curve)} }};

    int releaseTauCount = {min(release_count, 16)};
    CurvePoint releaseTaus[16] = {{ {', '.join('{ ' + _f(float(x)) + ', ' + _f(float(y)) + ' }' for x, y in top.release_taus_ms[:16]) if release_count else '{ 0.0f, ' + _f(top.release_ms) + ' }'} }};

{ext_params}    int outputTableCount = {len(table_vals) if p.output_stage == "table" else 0};
    float outputTableRange = {_f(p.output_table_range)};
    float outputTable[129] = {{ {table} }};
}};

class UniversalCompressor
{{
public:
    static constexpr int MaxChannels = 2;

    void prepare(double sampleRate, int channels)
    {{
        sampleRate_ = sampleRate > 0.0 ? sampleRate : 44100.0;
        channels_ = std::clamp(channels, 1, MaxChannels);
        for (auto& c : channel_)
            c = ChannelState();
        reset();
        updateCoefficients();
    }}

    void reset()
    {{
        for (auto& c : channel_)
            c.reset();
        lastGainReductionDb_ = 0.0f;
    }}

    void setParameters(const Parameters& p)
    {{
        parameters_ = p;
        updateCoefficients();
    }}

    const Parameters& getParameters() const {{ return parameters_; }}
    float getGainReductionDb() const {{ return lastGainReductionDb_; }}
{ext_public}
    void setThresholdDb(float v) {{ parameters_.thresholdDb = v; }}
    void setRatio(float v) {{ parameters_.ratio = std::max(1.0f, v); }}
    void setKneeDb(float v) {{ parameters_.kneeDb = std::max(0.0f, v); }}
    void setAttackMs(float v) {{ {attack_set}updateCoefficients(); }}
    void setReleaseMs(float v)
    {{
        const float newValue = std::max(0.1f, v);
        if (parameters_.releaseDual != 0)
        {{
            const float ratio = newValue / std::max(parameters_.releaseMs, 0.1f);
            parameters_.releaseFastMs = std::max(0.1f, parameters_.releaseFastMs * ratio);
            parameters_.releaseSlowMs = std::max(0.1f, parameters_.releaseSlowMs * ratio);
        }}
        parameters_.releaseMs = newValue;
        updateCoefficients();
    }}
    void setMakeupDb(float v) {{ parameters_.makeupDb = v; makeup_ = dbToGain(v + parameters_.outputGainDb); }}
    void setOutputGainDb(float v) {{ parameters_.outputGainDb = v; makeup_ = dbToGain(parameters_.makeupDb + v); }}
    void setMix(float v) {{ parameters_.mix = std::clamp(v, 0.0f, 1.0f); }}
    void setDetectorMode(int v) {{ parameters_.detector = v == 0 ? 0 : 1; }}
    void setTopology(int v) {{ parameters_.topology = v == 0 ? 0 : 1; }}
    // Stereo link: 0 max, 1 mean (RMS of the channels), 2 independent, 3 sum.
    void setStereoLink(int v) {{ parameters_.stereoLink = std::clamp(v, 0, 3); }}
    // Analogue Stereo switch (0 off / 1 on). This generated core is the single (shared) model: it
    // keeps the flag but does not render the per-channel component-tolerance variant; that is
    // done by the CompLens runtime node (CompLensCore.h, node format version 5).
    void setAnalogStereo(int v) {{ parameters_.analogStereo = v == 0 ? 0 : 1; }}
    // GR distortion toggle (0 off / 1 on). A change clears the DC tracker (no stale offset).
    void setGrDistortion(int v)
    {{
        const int on = v == 0 ? 0 : 1;
        if (on != parameters_.grDistEnabled)
        {{
            parameters_.grDistEnabled = on;
            for (auto& c : channel_)
                c.gdLp = 0.0f;
        }}
    }}
    void setInputGainDb(float v)
    {{
        parameters_.inputGainDb = v;
        inputGain_ = dbToGain(v);
    }}
    void setOutputStage(int v, float drive = 1.0f)
    {{
        parameters_.outputStage = std::clamp(v, 0, 3);
        parameters_.outputDrive = std::max(0.0f, drive);
    }}
    void setSidechainFilter(int index, const BiquadSettings& s)
    {{
        if (index < 0 || index >= 2)
            return;
        parameters_.sidechainFilters[index] = s;
        parameters_.sidechainFilterCount = std::max(parameters_.sidechainFilterCount, index + 1);
        updateCoefficients();
    }}
    void setSidechainHPF(float hz)
    {{
        auto s = parameters_.sidechainFilters[0];
        s.kind = 0;
        s.freqHz = hz;
        setSidechainFilter(0, s);
    }}
    void setSidechainLPF(float hz)
    {{
        auto s = parameters_.sidechainFilters[1];
        s.kind = 1;
        s.freqHz = hz;
        setSidechainFilter(1, s);
    }}
    void clearSidechainFilters()
    {{
        parameters_.sidechainFilterCount = 0;
        updateCoefficients();
    }}

{_cpp_set_parameter(specs)}

    void processBlock(float* const* channels, int numChannels, int numSamples)
    {{
        if (channels == nullptr || numSamples <= 0)
            return;
        const int nc = std::min(numChannels, MaxChannels);
        const bool grDist = parameters_.grDistEnabled != 0
                            && (parameters_.grDistK2a != 0.0f || parameters_.grDistK2b != 0.0f
                                || parameters_.grDistK3a != 0.0f || parameters_.grDistK3b != 0.0f);
        for (int i = 0; i < numSamples; ++i)
        {{
            float x0 = channels[0][i] * inputGain_;
            float x1 = nc > 1 ? channels[1][i] * inputGain_ : x0;

            float d0 = detect(x0, 0);
            float d1 = nc > 1 ? detect(x1, 1) : d0;
            float level = link(d0, d1, nc);

            float gr0 = 0.0f;
            float gr1 = 0.0f;
            if (parameters_.hysteresisDb > 0.0f)
            {{
                // Play operator on the detector level in dB (per channel, after the link).
                float l0, l1;
                if (parameters_.stereoLink == 2)
                {{
                    l0 = gainToDb(d0);
                    l1 = gainToDb(d1);
                }}
                else
                {{
                    l0 = l1 = gainToDb(level);
                }}
                gr0 = targetGainReductionDb(hysteresis(channel_[0], l0));
                gr1 = targetGainReductionDb(hysteresis(channel_[1], l1));
            }}
            else if (parameters_.stereoLink == 2)
            {{
                gr0 = targetGainReduction(d0);
                gr1 = targetGainReduction(d1);
            }}
            else
            {{
                gr0 = gr1 = targetGainReduction(level);
            }}

            processGain(gr0, 0, false);
            processGain(gr1, 1, false);
            const float gc0 = dbToGain(-channel_[0].grDb);
            const float gc1 = dbToGain(-channel_[1].grDb);
            const float post0 = -channel_[0].grDb + parameters_.makeupDb + parameters_.outputGainDb
                                + parameters_.autoMakeup * channel_[0].grDb;
            const float post1 = -channel_[1].grDb + parameters_.makeupDb + parameters_.outputGainDb
                                + parameters_.autoMakeup * channel_[1].grDb;
            const float g0 = dbToGain(post0);
            const float g1 = dbToGain(post1);

            float y0, y1;
            if (grDist)
            {{
                // GR distortion in the gain cell: v = x * gc, cell output v + d (see gainCell).
                y0 = shape(gainCell(x0, gc0, channel_[0]) * dbToGain(post0 + channel_[0].grDb));
                y1 = shape(gainCell(x1, gc1, channel_[1]) * dbToGain(post1 + channel_[1].grDb));
            }}
            else
            {{
                y0 = shape(x0 * g0);
                y1 = shape(x1 * g1);
            }}
            y0 = x0 * (1.0f - parameters_.mix) + y0 * parameters_.mix;
            y1 = x1 * (1.0f - parameters_.mix) + y1 * parameters_.mix;

            channels[0][i] = y0;
            if (nc > 1)
                channels[1][i] = y1;

            channel_[0].feedback = x0 * gc0;
            channel_[1].feedback = x1 * gc1;
            lastGainReductionDb_ = nc > 1 ? 0.5f * (channel_[0].grDb + channel_[1].grDb)
                                          : channel_[0].grDb;
        }}
    }}

    void process(float* left, float* right, int numSamples)
    {{
        float* ptrs[2] = {{ left, right }};
        processBlock(ptrs, right != nullptr ? 2 : 1, numSamples);
    }}

private:
    struct Biquad
    {{
        float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f, a1 = 0.0f, a2 = 0.0f, z1 = 0.0f, z2 = 0.0f;
        void reset() {{ z1 = z2 = 0.0f; }}
        float process(float x)
        {{
            const float y = b0 * x + z1;
            z1 = b1 * x - a1 * y + z2;
            z2 = b2 * x - a2 * y;
            return y;
        }}
    }};

    struct ChannelState
    {{
        Biquad filters[2];
        float rms = 0.0f;
        float peak = 0.0f;
        float grDb = 0.0f;
        float grFast = 0.0f;
        float grSlow = 0.0f;
        float memory = 0.0f;
        float hold = 0.0f;
        float feedback = 0.0f;
        float prevLevelDb = -120.0f;
        int direction = 0;
        float hyst = 0.0f;       // play operator state (dB)
        bool hystInit = false;
        float gdLp = 0.0f;       // GR distortion DC tracker
{ext_channel}        void reset()
        {{
            for (auto& f : filters) f.reset();
            rms = peak = grDb = grFast = grSlow = memory = hold = feedback = 0.0f;
            prevLevelDb = -120.0f;
            direction = 0;
            hyst = gdLp = 0.0f;
            hystInit = false;
{ext_channel_reset}        }}
    }};

{ext_private}    static float dbToGain(float db) {{ return std::pow(10.0f, db * 0.05f); }}
    static float gainToDb(float g) {{ return 20.0f * std::log10(std::max(g, 1.0e-9f)); }}
    static float smoothCoeff(float ms, double sr)
    {{
        return std::exp(-1.0f / std::max(ms * 0.001f * (float)sr, 1.0f));
    }}

    void updateCoefficients()
    {{
        attackCoeff_ = smoothCoeff(parameters_.attackMs, sampleRate_);
        releaseCoeff_ = smoothCoeff(parameters_.releaseMs, sampleRate_);
        releaseFastCoeff_ = smoothCoeff(std::max(parameters_.releaseFastMs, 0.1f), sampleRate_);
        releaseSlowCoeff_ = smoothCoeff(std::max(parameters_.releaseSlowMs, 0.1f), sampleRate_);
        releaseMemoryCoeff_ = smoothCoeff(std::max(parameters_.releaseMemoryMs, 0.1f), sampleRate_);
        releaseFastFraction_ = std::clamp(parameters_.releaseFastFraction, 0.0f, 1.0f);
        releaseDual_ = parameters_.releaseDual != 0;
        releaseAuto_ = parameters_.releaseAuto != 0;
        releaseAutoDepth_ = std::clamp(parameters_.releaseAutoDepth, 0.0f, 1.0f);
        releaseAutoCurve_ = std::max(parameters_.releaseAutoCurve, 0.05f);
        releaseProgram_ = std::max(0.0f, parameters_.releaseProgram);
        detectorReleaseCoeff_ = smoothCoeff(parameters_.detectorReleaseMs, sampleRate_);
        rmsAlpha_ = smoothCoeff(parameters_.rmsWindowMs, sampleRate_);
        inputGain_ = dbToGain(parameters_.inputGainDb);
        makeup_ = dbToGain(parameters_.makeupDb + parameters_.outputGainDb);
        holdSamples_ = parameters_.holdMs * 0.001f * (float)sampleRate_;
        grDistAlpha_ = parameters_.grDistDcHz > 0.0f
                           ? -std::expm1(-6.28318530718f * parameters_.grDistDcHz / (float)sampleRate_)
                           : 0.0f;
{ext_update}        for (int c = 0; c < MaxChannels; ++c)
        {{
            for (int f = 0; f < 2; ++f)
                setBiquad(channel_[c].filters[f], parameters_.sidechainFilters[f],
                          f < parameters_.sidechainFilterCount ? 1 : 0);
        }}
    }}

    void setBiquad(Biquad& bq, const BiquadSettings& s, int enabled)
    {{
        bq.b0 = 1.0f; bq.b1 = bq.b2 = bq.a1 = bq.a2 = 0.0f;
        if (!enabled)
            return;
        const float w0 = 2.0f * 3.14159265358979323846f * s.freqHz / (float)sampleRate_;
        const float cw = std::cos(w0), sw = std::sin(w0);
        const float alpha = sw / (2.0f * std::max(s.q, 0.05f));
        const float A = std::pow(10.0f, s.gainDb / 40.0f);
        float b0, b1, b2, a0, a1, a2;
        if (s.kind == 1) // lowpass
        {{
            b0 = (1.0f - cw) * 0.5f; b1 = 1.0f - cw; b2 = b0;
            a0 = 1.0f + alpha; a1 = -2.0f * cw; a2 = 1.0f - alpha;
        }}
        else if (s.kind == 2) // peaking
        {{
            b0 = 1.0f + alpha * A; b1 = -2.0f * cw; b2 = 1.0f - alpha * A;
            a0 = 1.0f + alpha / A; a1 = -2.0f * cw; a2 = 1.0f - alpha / A;
        }}
        else if (s.kind == 3) // lowshelf
        {{
            const float sq = 2.0f * std::sqrt(A) * alpha;
            b0 = A * ((A + 1.0f) - (A - 1.0f) * cw + sq);
            b1 = 2.0f * A * ((A - 1.0f) - (A + 1.0f) * cw);
            b2 = A * ((A + 1.0f) - (A - 1.0f) * cw - sq);
            a0 = (A + 1.0f) + (A - 1.0f) * cw + sq;
            a1 = -2.0f * ((A - 1.0f) + (A + 1.0f) * cw);
            a2 = (A + 1.0f) + (A - 1.0f) * cw - sq;
        }}
        else // highpass
        {{
            b0 = (1.0f + cw) * 0.5f; b1 = -(1.0f + cw); b2 = b0;
            a0 = 1.0f + alpha; a1 = -2.0f * cw; a2 = 1.0f - alpha;
        }}
        bq.b0 = b0 / a0; bq.b1 = b1 / a0; bq.b2 = b2 / a0;
        bq.a1 = a1 / a0; bq.a2 = a2 / a0;
    }}

    float filterSidechain(float x, int ch)
    {{
        for (int f = 0; f < parameters_.sidechainFilterCount; ++f)
            x = channel_[ch].filters[f].process(x);
        return x;
    }}

    float detect(float x, int ch)
    {{
        auto& c = channel_[ch];
        float v = std::abs(filterSidechain(x, ch));
        if (parameters_.detector == 1)
        {{
            c.rms = rmsAlpha_ * c.rms + (1.0f - rmsAlpha_) * v * v;
            return std::sqrt(std::max(c.rms, 0.0f));
        }}
        if (v >= c.peak)
            c.peak = v;
        else
            c.peak = detectorReleaseCoeff_ * c.peak + (1.0f - detectorReleaseCoeff_) * v;
        return c.peak;
    }}

    float link(float a, float b, int nc) const
    {{
        if (parameters_.stereoLink == 2)
            return a;
        if (parameters_.stereoLink == 3)
            return nc > 1 ? a + b : a;
        if (parameters_.stereoLink == 1)
            return std::sqrt(0.5f * (a * a + b * b));
        return std::max(a, b);
    }}

    // Play (backlash) operator of width hysteresisDb on a level in dB; initialised to the first level.
    float hysteresis(ChannelState& c, float levelDb) const
    {{
        const float h = 0.5f * parameters_.hysteresisDb;
        if (!c.hystInit)
        {{
            c.hyst = levelDb;
            c.hystInit = true;
        }}
        else
            c.hyst = std::min(std::max(c.hyst, levelDb - h), levelDb + h);
        return c.hyst;
    }}

    // Gain cell with the GR distortion: v = x * gc, G = the channel's GR (dB, >= 0),
    // d = c2 v^2 + c3 v^3 (c2 = k2a G + k2b G^2, c3 = k3a G + k3b G^2) through a one-pole DC
    // blocker (a tracker that is subtracted); the cell output is v + d.
    float gainCell(float x, float gc, ChannelState& c) const
    {{
        const float g = c.grDb > 0.0f ? c.grDb : 0.0f;
        const float v = x * gc;
        const float c2 = (parameters_.grDistK2a + parameters_.grDistK2b * g) * g;
        const float c3 = (parameters_.grDistK3a + parameters_.grDistK3b * g) * g;
        const float d = c2 * v * v + c3 * v * v * v;
        c.gdLp += grDistAlpha_ * (d - c.gdLp);
        if (std::fabs(c.gdLp) < 1.0e-30f)
            c.gdLp = 0.0f;       // no denormals after long silence
        return v + (d - c.gdLp);
    }}

    float curveGr(float over) const
    {{
        if (parameters_.curveCount <= 0)
        {{
            const float half = parameters_.kneeDb * 0.5f;
            const float slope = 1.0f - 1.0f / std::max(parameters_.ratio, 1.001f);
            if (over <= -half) return 0.0f;
            if (over >= half) return over * slope;
            return slope * (over + half) * (over + half) / std::max(2.0f * parameters_.kneeDb, 0.0001f);
        }}
        if (over <= parameters_.curve[0].overDb)
            return 0.0f;
        for (int i = 1; i < parameters_.curveCount; ++i)
        {{
            if (over <= parameters_.curve[i].overDb)
            {{
                const float x0 = parameters_.curve[i - 1].overDb;
                const float x1 = parameters_.curve[i].overDb;
                const float y0 = parameters_.curve[i - 1].grDb;
                const float y1 = parameters_.curve[i].grDb;
                const float t = (over - x0) / std::max(x1 - x0, 1.0e-6f);
                return y0 + t * (y1 - y0);
            }}
        }}
        return parameters_.curve[parameters_.curveCount - 1].grDb;
    }}

    float softKneeGr(float over) const
    {{
        const float half = parameters_.kneeDb * 0.5f;
        const float slope = 1.0f - 1.0f / std::max(parameters_.ratio, 1.001f);
        if (over <= -half) return 0.0f;
        if (over >= half) return over * slope;
        return slope * (over + half) * (over + half) / std::max(2.0f * parameters_.kneeDb, 0.0001f);
    }}

    float targetGainReduction(float level)
    {{
        return targetGainReductionDb(gainToDb(level));
    }}

    float targetGainReductionDb(float levelDb)
    {{
        const float over = levelDb - parameters_.thresholdDb;
        if (parameters_.curveCount <= 0)
            return std::max(0.0f, softKneeGr(over));

        const float refDenom = std::max(1.0f - 1.0f / std::max(parameters_.ratioRef, 1.001f), 1.0e-6f);
        const float scale = (1.0f - 1.0f / std::max(parameters_.ratio, 1.001f)) / refDenom;
        float gr = curveGr(over) * scale;

        const float kneeDelta = std::abs(parameters_.kneeDb - parameters_.kneeRef);
        if (kneeDelta > 0.01f)
        {{
            const float w = std::clamp(kneeDelta / std::max(parameters_.kneeRef, 4.0f), 0.0f, 1.0f);
            gr = gr * (1.0f - w) + softKneeGr(over) * w;
        }}
        return std::max(0.0f, gr);
    }}

    void processGain(float target, int ch, bool /*unused*/)
    {{
        auto& c = channel_[ch];
{ext_gain_pre}        const float total = c.grFast + c.grSlow;
        if (releaseAuto_)
        {{
            if (target > c.grDb)
            {{
                c.grFast = attackCoeff_ * c.grFast + (1.0f - attackCoeff_) * target;
                c.grSlow = attackCoeff_ * c.grSlow + (1.0f - attackCoeff_) * target;
                c.hold = holdSamples_;
            }}
            else if (c.hold > 0.0f)
            {{
                c.hold -= 1.0f;
            }}
            else
            {{
                c.grFast = releaseFastCoeff_ * c.grFast + (1.0f - releaseFastCoeff_) * target;
                c.grSlow = releaseSlowCoeff_ * c.grSlow + (1.0f - releaseSlowCoeff_) * target;
            }}
            if (c.grDb >= c.memory)
                c.memory = c.grDb;
            else
                c.memory = releaseMemoryCoeff_ * c.memory
                           + (1.0f - releaseMemoryCoeff_) * c.grDb;
            const float mem = std::clamp(c.memory, 0.0f, 24.0f) / 12.0f;
            const float w = std::clamp(releaseAutoDepth_ * std::pow(mem, releaseAutoCurve_),
                                       0.0f, 1.0f);
            c.grDb = (1.0f - w) * c.grFast + w * c.grSlow;
            return;
        }}
        if (releaseDual_)
        {{
            const float frac = releaseFastFraction_;
            if (target > total)
            {{
                c.grFast = attackCoeff_ * c.grFast + (1.0f - attackCoeff_) * target * frac;
                c.grSlow = attackCoeff_ * c.grSlow + (1.0f - attackCoeff_) * target * (1.0f - frac);
                c.hold = holdSamples_;
            }}
            else if (c.hold > 0.0f)
            {{
                c.hold -= 1.0f;
            }}
            else
            {{
                c.grFast = releaseFastCoeff_ * c.grFast + (1.0f - releaseFastCoeff_) * target * frac;
                c.grSlow = releaseSlowCoeff_ * c.grSlow + (1.0f - releaseSlowCoeff_) * target * (1.0f - frac);
            }}
            c.grDb = c.grFast + c.grSlow;
            return;
        }}

        if (target > c.grDb)
        {{
            c.grDb = attackCoeff_ * c.grDb + (1.0f - attackCoeff_) * target;
            c.hold = holdSamples_;
        }}
        else
        {{
            if (c.hold > 0.0f)
            {{
                c.hold -= 1.0f;
            }}
            else
            {{
                float coeff = releaseCoeff_;
                if (releaseProgram_ > 0.0f)
                {{
                    const float tau = parameters_.releaseMs * (1.0f + releaseProgram_ * std::min(c.grDb / 12.0f, 3.0f));
                    coeff = std::exp(-1.0f / std::max(tau * 0.001f * (float)sampleRate_, 1.0f));
                }}
{ext_program}                c.grDb = coeff * c.grDb + (1.0f - coeff) * target;{ext_lin}
            }}
        }}
    }}

    float shape(float x) const
    {{
        if (parameters_.outputStage == 1)
        {{
            const float d = std::max(parameters_.outputDrive, 0.001f);
            return std::tanh(d * x) / std::max(std::tanh(d), 1.0e-6f);
        }}
        if (parameters_.outputStage == 2)
            return std::clamp(x, -parameters_.clipLevel, parameters_.clipLevel);
        if (parameters_.outputStage == 3 && parameters_.outputTableCount >= 2)
        {{
            const float r = std::max(parameters_.outputTableRange, 1.0e-6f);
            const float u = std::clamp((x / r) * 0.5f + 0.5f, 0.0f, 1.0f);
            const float pos = u * (float)(parameters_.outputTableCount - 1);
            const int i = std::min((int)pos, parameters_.outputTableCount - 2);
            const float t = pos - (float)i;
            return parameters_.outputTable[i] * (1.0f - t) + parameters_.outputTable[i + 1] * t;
        }}
        return x;
    }}

    Parameters parameters_;
    double sampleRate_ = 44100.0;
    int channels_ = 2;
    float attackCoeff_ = 0.99f;
    float releaseCoeff_ = 0.999f;
    float releaseFastCoeff_ = 0.99f;
    float releaseSlowCoeff_ = 0.9999f;
    float releaseMemoryCoeff_ = 0.999f;
    float releaseFastFraction_ = 0.5f;
    bool releaseDual_ = false;
    bool releaseAuto_ = false;
    float releaseAutoDepth_ = 0.0f;
    float releaseAutoCurve_ = 1.0f;
    float releaseProgram_ = 0.0f;
    float detectorReleaseCoeff_ = 0.99f;
    float rmsAlpha_ = 0.99f;
    float inputGain_ = 1.0f;
    float makeup_ = 1.0f;
    float holdSamples_ = 0.0f;
    float grDistAlpha_ = 0.0f;
    float lastGainReductionDb_ = 0.0f;
{ext_members}    ChannelState channel_[MaxChannels];
}};
}} // namespace complens
"""
    text = _ext_precision_cpp(text) if info is not None else text
    text = _analog_cpp(text, p, info) if p.analog_offsets else text
    return _feedback_cpp(text) if p.topology == "feedback" else text


def _snex_target_body(use_curve: bool) -> str:
    if not use_curve:
        return "\t\treturn Math.max(0.0f, paramGr(over));\n"
    return (
        "\t\tfloat refDenom = Math.max(1.0f - 1.0f / Math.max(ratioRef, 1.001f), 0.000001f);\n"
        "\t\tfloat scale = (1.0f - 1.0f / Math.max(ratio, 1.001f)) / refDenom;\n"
        "\t\tfloat gr = curveGr(over) * scale;\n"
        "\t\tfloat kneeDelta = knee > kneeRef ? knee - kneeRef : kneeRef - knee;\n"
        "\t\tif (kneeDelta > 0.01f)\n"
        "\t\t{\n"
        "\t\t\tfloat w = Math.min(kneeDelta / Math.max(kneeRef, 4.0f), 1.0f);\n"
        "\t\t\tgr = gr * (1.0f - w) + paramGr(over) * w;\n"
        "\t\t}\n"
        "\t\treturn Math.max(0.0f, gr);\n"
    )


_SNEX_FIELD = {
    "threshold_db": "threshold",
    "ratio": "ratio",
    "knee_db": "knee",
    "attack_ms": "attackMs",
    "release_ms": "releaseMs",
    "makeup_db": "makeupDb",
    "mix": "mix",
    "detector": "detectorMode",
    "topology": "topology",
    "sc_hpf_hz": "scHpf",
    "sc_lpf_hz": "scLpf",
    "stereo_link": "stereoLink",
    "output_drive": "outputDrive",
    "input_gain_db": "inputGainDb",
    "release_behaviour": "releaseBehaviour",
    "gr_dist_enabled": "grDistEnabled",
    "analog_stereo": "analogStereo",
}


# ---------------------------------------------------------------------------
# release behaviours / opto in the generated SNEX header
# ---------------------------------------------------------------------------

_LN10 = 2.302585092994046


def _snex_apply_lines(r: CompressorParams) -> list[str]:
    """Assignments that make the SNEX members describe the single-behaviour model ``r``."""
    k = len(r.opto_weights) if r.release_mode == "opto" else 0
    both = r.release_fast_ms > 0 and r.release_slow_ms > 0
    flags = (int(r.opto_dose_k > 0) | (int(r.opto_hist_k > 0) << 1) | (int(bool(r.opto_hist_mid)) << 2)
             | (int(r.opto_creep > 0) << 3) | (int(r.opto_level_k > 0) << 4) | (int(r.opto_lin_db_s > 0) << 5))
    if r.release_mode == "opto":
        form = 4 if r.opto_combine == "max" else 3
    elif r.release_mode == "dual" and both:
        form = 1
    elif r.release_mode == "auto" and both:
        form = 2
    else:
        form = 0
    w = [float(v) for v in r.opto_weights][:MAX_OPTO_BRANCHES] if k else []
    ch = ([float(r.attack_ms)] + [float(v) for v in r.opto_charge_ms[1:]])[:MAX_OPTO_BRANCHES] if k else []
    rl = [float(v) for v in r.opto_release_ms][:MAX_OPTO_BRANCHES] if k else []
    pad = lambda v: v + [0.0] * (MAX_OPTO_BRANCHES - len(v))
    lines = [
        f"attackScale = {_f(r.attack_ms)} / attackRef;", "attackMs = attackKnob * attackScale;",
        f"releaseMs = {_f(r.release_ms)};",
        f"releaseMsRef = {_f(r.release_ms)};", f"releaseFastMs = {_f(r.release_fast_ms)};",
        f"releaseSlowMs = {_f(r.release_slow_ms)};", f"releaseFastFraction = {_f(r.release_fast_fraction)};",
        f"releaseMemoryMs = {_f(r.release_memory_ms if r.release_memory_ms > 0 else 1000.0)};",
        f"releaseAutoDepth = {_f(r.release_auto_depth)};", f"releaseAutoCurve = {_f(r.release_auto_curve)};",
        f"holdMs = {_f(r.hold_ms)};", f"releaseLinDbS = {_f(max(0.0, r.release_lin_db_s))};",
        f"releaseDual = {'1.0f' if form == 1 else '0.0f'};", f"releaseAuto = {'1.0f' if form == 2 else '0.0f'};",
        f"programMode = {'1.0f' if (r.release_mode == 'program' and r.release_taus_ms) else '0.0f'};",
        f"optoMode = {'1.0f' if k else '0.0f'};", f"behForm = {form};", f"behStruct = {k * 64 + flags};",
        f"oK = {k};", f"oMax = {'1.0' if r.opto_combine == 'max' else '0.0'};",
        f"oDose = {_d(r.opto_dose_k)};", f"oLevel = {_d(r.opto_level_k)};", f"oHist = {_d(r.opto_hist_k)};",
        f"oHistMid = {'1.0' if r.opto_hist_mid else '0.0'};", f"oCreep = {_d(r.opto_creep)};",
        f"oLinDbS = {_d(max(0.0, r.opto_lin_db_s))};",
    ]
    for i in range(MAX_OPTO_BRANCHES):
        lines.append(f"oW{i} = {_d(pad(w)[i])};")
        lines.append(f"oCharge{i} = {_d(pad(ch)[i])};")
        lines.append(f"oRelease{i} = {_d(pad(rl)[i])};")
    return lines


def _snex_ext_members(top: CompressorParams) -> str:
    out = ["\t// release behaviours (generated): the active behaviour's constants"]
    decl = {"float": ["attackMs_skip"]}
    for ln in _snex_apply_lines(top):
        name, val = ln[:-1].split(" = ", 1)
        if name in ("attackMs", "attackScale", "releaseMs", "releaseFastMs", "releaseSlowMs", "releaseFastFraction",
                    "releaseMemoryMs", "releaseAutoDepth", "releaseAutoCurve", "releaseDual", "releaseAuto"):
            continue          # already declared by the common members (same initial values)
        typ = "int" if name in ("behForm", "behStruct", "oK") else (
            "double" if name.startswith("o") and name not in ("optoMode",) else "float")
        out.append(f"\t{typ} {name} = {val};")
    del decl
    out += [f"\tfloat attackKnob = {_f(top.attack_ms)};", f"\tfloat attackRef = {_f(top.attack_ms)};",
            "\tfloat attackScale = 1.0f;",
            "\tint releaseBehaviour = 0;", "\tfloat holdSamples = 0.0f;", "\tfloat releaseLinStep = 0.0f;",
            "\tdouble relScale = 1.0;", "\tdouble oAc0 = 0.0; double oAc1 = 0.0; double oAc2 = 0.0; double oAc3 = 0.0;",
            "\tdouble oAr0 = 0.0; double oAr1 = 0.0; double oAr2 = 0.0; double oAr3 = 0.0;",
            "\tdouble oTr0 = 1.0; double oWref = 1.0; double oTa = 1.0; double oLin = 0.0;",
            "\tfloat hold0 = 0.0f; float hold1 = 0.0f;"]
    for s in (0, 1):
        out.append("\t" + " ".join(f"double oy{s}_{i} = 0.0;" for i in range(MAX_OPTO_BRANCHES)))
    return "\n".join(out) + "\n"


def _snex_gain_cell(s: int) -> str:
    return (f"\tfloat gainCell{s}(float x, float gc)\n\t{{\n"
            f"\t\tfloat g = gr{s} > 0.0f ? gr{s} : 0.0f;\n"
            "\t\tfloat v = x * gc;\n"
            "\t\tfloat c2 = (grDistK2a + grDistK2b * g) * g;\n"
            "\t\tfloat c3 = (grDistK3a + grDistK3b * g) * g;\n"
            "\t\tfloat d = c2 * v * v + c3 * v * v * v;\n"
            f"\t\tgdLp{s} = gdLp{s} + gdAlpha * (d - gdLp{s});\n"
            f"\t\tif ((gdLp{s} < 0.0f ? -gdLp{s} : gdLp{s}) < 0.000000000000000000000000000001f) gdLp{s} = 0.0f;\n"
            f"\t\treturn v + (d - gdLp{s});\n\t}}\n\n")


def _snex_opto_step(s: int) -> str:
    last = ("(oK > 3 ? oy{s}_3 : (oK > 2 ? oy{s}_2 : (oK > 1 ? oy{s}_1 : oy{s}_0)))").format(s=s)
    L = [f"\tdouble optoStep{s}(double tgt)", "\t{",
         f"\t\tdouble yl = {last};",
         "\t\tdouble ar0 = oDose > 0.0 ? 1.0 - Math.exp(-1.0 / (oTr0 * (1.0 + oDose * yl / oWref))) : oAr0;",
         "\t\tdouble hf = oHist > 0.0 ? 1.0 + oHist * (yl / oWref) : 1.0;",
         "\t\tdouble total = 0.0;"]
    for i in range(MAX_OPTO_BRANCHES):
        y = f"oy{s}_{i}"
        L += [f"\t\tif (oK > {i})", "\t\t{",
              f"\t\t\tdouble t = oW{i} * tgt;",
              f"\t\t\tif (oK - 1 == {i} && oCreep > 0.0) t = t * (1.0 + oCreep);",
              f"\t\t\tdouble yi = {y};",
              "\t\t\tif (t > yi)", "\t\t\t{",
              f"\t\t\t\tdouble a = oAc{i};"]
        if i == 0:
            L += ["\t\t\t\tdouble f = hf;",
                  "\t\t\t\tif (oLevel > 0.0) f = f * (1.0 + oLevel * (t - yi) / 10.0);",
                  "\t\t\t\tif (f != 1.0) a = 1.0 - Math.exp(-f / oTa);"]
        else:
            L += [f"\t\t\t\tif (oHistMid > 0.5 && oK - 1 > {i} && hf != 1.0)",
                  f"\t\t\t\t\ta = 1.0 - Math.exp(Math.log10(1.0 - oAc{i}) * {_LN10} * hf);"]
        L += ["\t\t\t\tyi = yi + (t - yi) * a;", "\t\t\t}", "\t\t\telse", "\t\t\t{",
              f"\t\t\t\tyi = yi + (t - yi) * {'ar0' if i == 0 else f'oAr{i}'};",
              f"\t\t\t\tif (oLin > 0.0 && oK - 1 == {i}) yi = Math.max(yi - oLin, t);",
              "\t\t\t}", f"\t\t\t{y} = yi;",
              "\t\t\ttotal = oMax > 0.5 ? Math.max(total, yi) : total + yi;", "\t\t}"]
    L += ["\t\treturn total;", "\t}", ""]
    return "\n".join(L)


def _snex_release_step(s: int) -> str:
    g, gf, gs, m, h = f"gr{s}", f"grFast{s}", f"grSlow{s}", f"mem{s}", f"hold{s}"
    return f"""\tfloat releaseStep{s}(float t)
\t{{
\t\tif (optoMode > 0.5f) return (float)optoStep{s}((double)t);
\t\tif (releaseAuto > 0.5f)
\t\t{{
\t\t\tif (t > {g}) {{ {gf} = attackCoeff * {gf} + (1.0f - attackCoeff) * t; {gs} = attackCoeff * {gs} + (1.0f - attackCoeff) * t; {h} = holdSamples; }}
\t\t\telse if ({h} > 0.0f) {{ {h} = {h} - 1.0f; }}
\t\t\telse {{ {gf} = releaseFastCoeff * {gf} + (1.0f - releaseFastCoeff) * t; {gs} = releaseSlowCoeff * {gs} + (1.0f - releaseSlowCoeff) * t; }}
\t\t\tif ({g} >= {m}) {m} = {g}; else {m} = releaseMemoryCoeff * {m} + (1.0f - releaseMemoryCoeff) * {g};
\t\t\tfloat w = Math.min(Math.max(releaseAutoDepth * Math.pow(Math.min(Math.max({m}, 0.0f), 24.0f) / 12.0f, releaseAutoCurve), 0.0f), 1.0f);
\t\t\treturn (1.0f - w) * {gf} + w * {gs};
\t\t}}
\t\tif (releaseDual > 0.5f)
\t\t{{
\t\t\tfloat fr = releaseFastFraction;
\t\t\tif (t > {g}) {{ {gf} = attackCoeff * {gf} + (1.0f - attackCoeff) * (t * fr); {gs} = attackCoeff * {gs} + (1.0f - attackCoeff) * (t * (1.0f - fr)); {h} = holdSamples; }}
\t\t\telse if ({h} > 0.0f) {{ {h} = {h} - 1.0f; }}
\t\t\telse {{ {gf} = releaseFastCoeff * {gf} + (1.0f - releaseFastCoeff) * (t * fr); {gs} = releaseSlowCoeff * {gs} + (1.0f - releaseSlowCoeff) * (t * (1.0f - fr)); }}
\t\t\treturn {gf} + {gs};
\t\t}}
\t\tif (t > {g}) {{ {h} = holdSamples; return attackCoeff * {g} + (1.0f - attackCoeff) * t; }}
\t\tif ({h} > 0.0f) {{ {h} = {h} - 1.0f; return {g}; }}
\t\tfloat rc = releaseCoeffFor({g});
\t\tfloat v = rc * {g} + (1.0f - rc) * t;
\t\tif (releaseLinStep > 0.0f) {{ v = v - releaseLinStep; if (v < t) v = t; }}
\t\treturn v;
\t}}

"""


def _snex_map_state(s: int) -> str:
    return f"""\tvoid mapState{s}(int oldForm, int oldStruct)
\t{{
\t\tdouble g = (double)gr{s};
\t\tdouble p0 = oy{s}_0; double p1 = oy{s}_1; double p2 = oy{s}_2; double p3 = oy{s}_3;
\t\thold{s} = 0.0f; grFast{s} = 0.0f; grSlow{s} = 0.0f; mem{s} = 0.0f;
\t\toy{s}_0 = 0.0; oy{s}_1 = 0.0; oy{s}_2 = 0.0; oy{s}_3 = 0.0;
\t\tif (behForm == 1)
\t\t{{
\t\t\tdouble f = Math.min(Math.max((double)releaseFastFraction, 0.0), 1.0);
\t\t\tgrFast{s} = (float)(g * f); grSlow{s} = (float)(g * (1.0 - f));
\t\t}}
\t\telse if (behForm == 2)
\t\t{{
\t\t\tgrFast{s} = (float)g; grSlow{s} = (float)g; mem{s} = (float)g;
\t\t}}
\t\telse if (behForm >= 3)
\t\t{{
\t\t\tbool useMax = behForm == 4;
\t\t\tbool done = false;
\t\t\tif (oldForm >= 3 && oldStruct == behStruct)
\t\t\t{{
\t\t\t\tdouble cur = useMax ? Math.max(Math.max(p0, p1), Math.max(p2, p3)) : p0 + p1 + p2 + p3;
\t\t\t\tif (cur > 0.000000000001)
\t\t\t\t{{
\t\t\t\t\tdouble k = g / cur;
\t\t\t\t\toy{s}_0 = p0 * k; oy{s}_1 = p1 * k; oy{s}_2 = p2 * k; oy{s}_3 = p3 * k;
\t\t\t\t\tdone = true;
\t\t\t\t}}
\t\t\t}}
\t\t\tif (!done)
\t\t\t{{
\t\t\t\tdouble w1 = oK > 1 ? oW1 : 0.0; double w2 = oK > 2 ? oW2 : 0.0; double w3 = oK > 3 ? oW3 : 0.0;
\t\t\t\tdouble ref = useMax ? Math.max(Math.max(oW0, w1), Math.max(w2, w3)) : oW0 + w1 + w2 + w3;
\t\t\t\tif (ref > 0.000000000001)
\t\t\t\t{{
\t\t\t\t\toy{s}_0 = g * oW0 / ref; oy{s}_1 = g * w1 / ref; oy{s}_2 = g * w2 / ref; oy{s}_3 = g * w3 / ref;
\t\t\t\t}}
\t\t\t\telse
\t\t\t\t{{
\t\t\t\t\tdouble v = useMax ? g : g / (double)oK;
\t\t\t\t\toy{s}_0 = v; oy{s}_1 = oK > 1 ? v : 0.0; oy{s}_2 = oK > 2 ? v : 0.0; oy{s}_3 = oK > 3 ? v : 0.0;
\t\t\t\t}}
\t\t\t}}
\t\t}}
\t}}

"""


def _snex_ext_methods(info: dict[str, Any]) -> str:
    beh = info["beh"]
    out = []
    out.append("\t// ---- release behaviours: " + ", ".join(
        f"{i} = {lab}" for i, lab in enumerate(info["labels"])) + " ----")
    apply = ["\tvoid applyBehaviour(int idx)", "\t{"]
    for i, (_, _, r) in enumerate(beh):
        apply.append(f"\t\t{'if' if i == 0 else 'else if'} (idx == {i})")
        apply.append("\t\t{")
        apply += ["\t\t\t" + ln for ln in _snex_apply_lines(r)]
        apply.append("\t\t}")
    apply += ["\t}", ""]
    out.append("\n".join(apply))
    # coefficients of the opto branches and the other release extras
    out.append("""\tvoid updateOptoCoeffs()
\t{
\t\tholdSamples = Math.max(0.0f, holdMs * 0.001f * (float)sr);
\t\trelScale = (double)Math.max(releaseMs, 0.1f) / (double)Math.max(releaseMsRef, 0.1f);
\t\treleaseLinStep = releaseLinDbS > 0.0f ? (float)((double)releaseLinDbS / (sr * relScale)) : 0.0f;
\t\tif (optoMode < 0.5f) return;
\t\tdouble atk = (double)attackMs;
\t\toAc0 = 1.0 - Math.exp(-1.0 / Math.max(atk * 0.001 * sr, 1.0));
\t\toAc1 = 1.0 - Math.exp(-1.0 / Math.max(oCharge1 * 0.001 * sr, 1.0));
\t\toAc2 = 1.0 - Math.exp(-1.0 / Math.max(oCharge2 * 0.001 * sr, 1.0));
\t\toAc3 = 1.0 - Math.exp(-1.0 / Math.max(oCharge3 * 0.001 * sr, 1.0));
\t\toAr0 = 1.0 - Math.exp(-1.0 / Math.max(oRelease0 * relScale * 0.001 * sr, 1.0));
\t\toAr1 = 1.0 - Math.exp(-1.0 / Math.max(oRelease1 * relScale * 0.001 * sr, 1.0));
\t\toAr2 = 1.0 - Math.exp(-1.0 / Math.max(oRelease2 * relScale * 0.001 * sr, 1.0));
\t\toAr3 = 1.0 - Math.exp(-1.0 / Math.max(oRelease3 * relScale * 0.001 * sr, 1.0));
\t\toTr0 = Math.max(oRelease0 * relScale * 0.001 * sr, 1.0);
\t\tdouble wl = oK > 3 ? oW3 : (oK > 2 ? oW2 : (oK > 1 ? oW1 : oW0));
\t\toWref = Math.max(wl * 10.0, 0.000001);
\t\toTa = Math.max(atk * 0.001 * sr, 1.0);
\t\toLin = oLinDbS > 0.0 ? oLinDbS / (sr * relScale) : 0.0;
\t}

""")
    # program release: tau table per behaviour
    prog = ["\tfloat programTau(float gr)", "\t{"]
    for i, (_, _, r) in enumerate(beh):
        taus = (sorted((float(a), float(b)) for a, b in r.release_taus_ms)[:16]
                if r.release_mode == "program" else [])
        if not taus:
            continue
        prog.append(f"\t\tif (releaseBehaviour == {i})")
        prog.append("\t\t{")
        prog.append(f"\t\t\tif (gr <= {_f(taus[0][0])}) return {_f(taus[0][1])};")
        for (x0, y0), (x1, y1) in zip(taus, taus[1:]):
            slope = (y1 - y0) / max(x1 - x0, 1e-9)
            prog.append(f"\t\t\tif (gr <= {_f(x1)}) return {_f(y0)} + (gr - {_f(x0)}) * {_f(slope)};")
        prog.append(f"\t\t\treturn {_f(taus[-1][1])};")
        prog.append("\t\t}")
    prog += ["\t\treturn releaseMs;", "\t}", ""]
    out.append("\n".join(prog))
    out.append("""\tfloat releaseCoeffFor(float gr)
\t{
\t\tif (programMode < 0.5f) return releaseCoeff;
\t\tdouble tau = (double)programTau(gr) * relScale;
\t\treturn Math.exp(-1.0f / Math.max((float)tau * 0.001f * (float)sr, 1.0f));
\t}

""")
    out.append(_snex_opto_step(0))
    out.append(_snex_opto_step(1))
    out.append(_snex_release_step(0))
    out.append(_snex_release_step(1))
    out.append(_snex_map_state(0))
    out.append(_snex_map_state(1))
    n = len(beh)
    out.append(f"""\t// Switches the release behaviour (index in display order, measured first). The new
\t// behaviour's state is initialised from the current GR so its output GR equals the current GR
\t// (no gain step): single / program / lin gr = g; dual fast = g * f, slow = g * (1 - f); legacy
\t// auto fast = slow = memory = g; opto sum / max carry the branch states (rescaled to g) when the
\t// old behaviour is opto with the same variant structure, else y_i = g * w_i / sum(w) (sum) or
\t// g * w_i / max(w) (max).
\tvoid setReleaseBehaviour(int idx)
\t{{
\t\tif (idx < 0) idx = 0;
\t\tif (idx > {n - 1}) idx = {n - 1};
\t\tif (idx == releaseBehaviour) return;
\t\tint oldForm = behForm;
\t\tint oldStruct = behStruct;
\t\treleaseBehaviour = idx;
\t\tapplyBehaviour(idx);
\t\tupdateCoeffs();
\t\tmapState0(oldForm, oldStruct);
\t\tmapState1(oldForm, oldStruct);
\t}}

""")
    return "\n".join(out)


def _snex_set_parameter(specs: list[ParamSpec], ext: bool = False) -> str:
    lines = ["\ttemplate <int P> void setParameter(double v)", "\t{"]
    for i, spec in enumerate(specs):
        var = _SNEX_FIELD.get(spec.field)
        if var is None:
            continue
        update = spec.field in ("attack_ms", "release_ms", "sc_hpf_hz", "sc_lpf_hz", "input_gain_db")
        if spec.field == "release_ms":
            stmt = "setReleaseTime((float)v);"
        elif spec.field == "release_behaviour":
            stmt = "setReleaseBehaviour((int)(v + 0.5));"
        elif spec.field == "attack_ms" and ext:
            stmt = "attackKnob = (float)v; attackMs = attackKnob * attackScale; updateCoeffs();"
        elif spec.field == "gr_dist_enabled":
            stmt = "setGrDistortion(v > 0.5);"
        else:
            stmt = f"{var} = (float)v;"
            if update:
                stmt += " updateCoeffs();"
        prefix = "\t\tif" if i == 0 else "\t\telse if"
        lines.append(f"{prefix} (P == {i}) {{ {stmt} }}")
    lines.append("\t}")
    return "\n".join(lines)


_SNEX_RELEASE_PLAIN = """\t\tif (releaseAuto > 0.5f)
\t\t{
\t\t\tif (t0 > gr0) { grFast0 = attackCoeff * grFast0 + (1.0f - attackCoeff) * t0; grSlow0 = attackCoeff * grSlow0 + (1.0f - attackCoeff) * t0; }
\t\t\telse { grFast0 = releaseFastCoeff * grFast0 + (1.0f - releaseFastCoeff) * t0; grSlow0 = releaseSlowCoeff * grSlow0 + (1.0f - releaseSlowCoeff) * t0; }
\t\t\tif (gr0 >= mem0) mem0 = gr0; else mem0 = releaseMemoryCoeff * mem0 + (1.0f - releaseMemoryCoeff) * gr0;
\t\t\tfloat w0 = Math.min(Math.max(releaseAutoDepth * Math.pow(Math.min(Math.max(mem0, 0.0f), 24.0f) / 12.0f, releaseAutoCurve), 0.0f), 1.0f);
\t\t\tgr0 = (1.0f - w0) * grFast0 + w0 * grSlow0;
\t\t\tif (t1 > gr1) { grFast1 = attackCoeff * grFast1 + (1.0f - attackCoeff) * t1; grSlow1 = attackCoeff * grSlow1 + (1.0f - attackCoeff) * t1; }
\t\t\telse { grFast1 = releaseFastCoeff * grFast1 + (1.0f - releaseFastCoeff) * t1; grSlow1 = releaseSlowCoeff * grSlow1 + (1.0f - releaseSlowCoeff) * t1; }
\t\t\tif (gr1 >= mem1) mem1 = gr1; else mem1 = releaseMemoryCoeff * mem1 + (1.0f - releaseMemoryCoeff) * gr1;
\t\t\tfloat w1 = Math.min(Math.max(releaseAutoDepth * Math.pow(Math.min(Math.max(mem1, 0.0f), 24.0f) / 12.0f, releaseAutoCurve), 0.0f), 1.0f);
\t\t\tgr1 = (1.0f - w1) * grFast1 + w1 * grSlow1;
\t\t}
\t\telse if (releaseDual > 0.5f)
\t\t{
\t\t\tfloat total0 = grFast0 + grSlow0;
\t\t\tif (t0 > total0)
\t\t\t{
\t\t\t\tgrFast0 = attackCoeff * grFast0 + (1.0f - attackCoeff) * t0 * releaseFastFraction;
\t\t\t\tgrSlow0 = attackCoeff * grSlow0 + (1.0f - attackCoeff) * t0 * (1.0f - releaseFastFraction);
\t\t\t}
\t\t\telse
\t\t\t{
\t\t\t\tgrFast0 = releaseFastCoeff * grFast0 + (1.0f - releaseFastCoeff) * t0 * releaseFastFraction;
\t\t\t\tgrSlow0 = releaseSlowCoeff * grSlow0 + (1.0f - releaseSlowCoeff) * t0 * (1.0f - releaseFastFraction);
\t\t\t}
\t\t\tgr0 = grFast0 + grSlow0;
\t\t\tfloat total1 = grFast1 + grSlow1;
\t\t\tif (t1 > total1)
\t\t\t{
\t\t\t\tgrFast1 = attackCoeff * grFast1 + (1.0f - attackCoeff) * t1 * releaseFastFraction;
\t\t\t\tgrSlow1 = attackCoeff * grSlow1 + (1.0f - attackCoeff) * t1 * (1.0f - releaseFastFraction);
\t\t\t}
\t\t\telse
\t\t\t{
\t\t\t\tgrFast1 = releaseFastCoeff * grFast1 + (1.0f - releaseFastCoeff) * t1 * releaseFastFraction;
\t\t\t\tgrSlow1 = releaseSlowCoeff * grSlow1 + (1.0f - releaseSlowCoeff) * t1 * (1.0f - releaseFastFraction);
\t\t\t}
\t\t\tgr1 = grFast1 + grSlow1;
\t\t}
\t\telse
\t\t{
\t\t\tif (t0 > gr0) gr0 = attackCoeff * gr0 + (1.0f - attackCoeff) * t0;
\t\t\telse { float rc = releaseCoeffFor(gr0); gr0 = rc * gr0 + (1.0f - rc) * t0; }
\t\t\tif (t1 > gr1) gr1 = attackCoeff * gr1 + (1.0f - attackCoeff) * t1;
\t\t\telse { float rc = releaseCoeffFor(gr1); gr1 = rc * gr1 + (1.0f - rc) * t1; }
\t\t}
"""


def generate_snex_header(p: CompressorParams, parametric: bool = False,
                         profile: str = "clone") -> str:
    _refuse_unsupported(p)
    info = _ext_info(p)
    top = info["top"] if info else p       # release fields of the default behaviour
    curve = [] if parametric else _clean_curve(p.curve, 64)
    curve_fn = _curve_snex(curve, "\t\t")
    param_fn = _curve_snex([], "\t\t")
    use_curve = bool(curve) and not parametric
    specs = release_profile(profile, p)
    filters = p.sidechain_filters[:2]
    f0 = filters[0] if len(filters) > 0 else {"kind": "highpass", "freq_hz": 20.0, "q": 0.707}
    f1 = filters[1] if len(filters) > 1 else {"kind": "highpass", "freq_hz": 20.0, "q": 0.707}
    sc_hpf = 20.0
    sc_lpf = 20000.0
    sc_hpf_q = 0.707
    sc_lpf_q = 0.707
    for f in filters:
        if f.get("kind") == "highpass":
            sc_hpf = float(f.get("freq_hz", 20.0))
            sc_hpf_q = float(f.get("q", 0.707))
        elif f.get("kind") == "lowpass":
            sc_lpf = float(f.get("freq_hz", 20000.0))
            sc_lpf_q = float(f.get("q", 0.707))
    rel_prog = 0.0 if info is not None else _release_program(p)
    _gd = gr_dist_coeffs(p)
    ext_members = ext_update = ext_reset = ext_methods = ""
    release_block = _SNEX_RELEASE_PLAIN
    release_coeff_fn = (
        "\tfloat releaseCoeffFor(float gr)\n"
        "\t{\n"
        "\t\tif (releaseProgram < 0.001f) return releaseCoeff;\n"
        "\t\tfloat tau = releaseMs * (1.0f + releaseProgram * Math.min(gr / 12.0f, 3.0f));\n"
        "\t\treturn Math.exp(-1.0f / Math.max(tau * 0.001f * (float)sr, 1.0f));\n"
        "\t}\n\n")
    if info is not None:
        ext_members = _snex_ext_members(top)
        ext_update = "\t\tupdateOptoCoeffs();\n"
        ext_reset = ("\t\thold0 = 0.0f;\n\t\thold1 = 0.0f;\n"
                     "\t\toy0_0 = 0.0; oy0_1 = 0.0; oy0_2 = 0.0; oy0_3 = 0.0;\n"
                     "\t\toy1_0 = 0.0; oy1_1 = 0.0; oy1_2 = 0.0; oy1_3 = 0.0;\n")
        ext_methods = _snex_ext_methods(info)
        release_coeff_fn = ""
        release_block = ("\t\tgr0 = releaseStep0(t0);\n\t\tgr1 = releaseStep1(t1);\n")
    text = f"""// Generated by CompLens. Place in DspNetworks/CodeLibrary/snex_node/.
// Compiled by HISE's SNEX JIT / C++ exporter, so this is native code at run time.
template <int NV> struct universal_compressor
{{
\tSNEX_NODE(universal_compressor);

\t// Parameters are set by index from the network XML / HISE parameter tree.
\tfloat threshold = {_f(p.threshold_db)};
\tfloat ratio = {_f(p.ratio)};
\tfloat ratioRef = {_f(p.ratio_ref if p.ratio_ref > 1.001 else p.ratio)};
\tfloat knee = {_f(p.knee_db)};
\tfloat kneeRef = {_f(p.knee_ref if p.knee_ref > 0.01 else p.knee_db)};
\tfloat attackMs = {_f(top.attack_ms)};
\tfloat releaseMs = {_f(top.release_ms)};
\tfloat releaseFastMs = {_f(top.release_fast_ms)};
\tfloat releaseSlowMs = {_f(top.release_slow_ms)};
\tfloat releaseFastFraction = {_f(top.release_fast_fraction)};
\tfloat releaseDual = {1.0 if top.release_mode == "dual" and top.release_fast_ms > 0 and top.release_slow_ms > 0 else 0.0};
\tfloat releaseAuto = {1.0 if top.release_mode == "auto" and top.release_fast_ms > 0 and top.release_slow_ms > 0 else 0.0};
\tfloat releaseMemoryMs = {_f(top.release_memory_ms if top.release_memory_ms > 0 else 1000.0)};
\tfloat releaseAutoDepth = {_f(top.release_auto_depth)};
\tfloat releaseAutoCurve = {_f(top.release_auto_curve)};
\tfloat makeupDb = {_f(p.makeup_db)};
\tfloat autoMakeup = {_f(p.auto_makeup)};
\tfloat mix = {_f(p.mix)};
\tfloat detectorMode = {0.0 if p.detector == "peak" else 1.0};
\tfloat topology = {0.0 if p.topology == "feedforward" else 1.0};
\tfloat scHpf = {_f(sc_hpf)};
\tfloat scLpf = {_f(sc_lpf)};
\tfloat scHpfQ = {_f(sc_hpf_q)};
\tfloat scLpfQ = {_f(sc_lpf_q)};
\tfloat stereoLink = {float(export_stereo_link(p.stereo_link))};   // 0 max, 1 mean, 2 independent, 3 sum
\tfloat outputDrive = {_f(p.output_drive if p.output_stage in ("tanh", "table") else 0.0)};
\tfloat inputGainDb = {_f(p.input_gain_db)};
\tfloat inputGain = {_f(10.0 ** (p.input_gain_db / 20.0))};
\tfloat detectorReleaseMs = {_f(p.detector_release_ms)};
\tfloat releaseProgram = {_f(rel_prog)};
\tfloat hysteresisDb = {_f(max(0.0, p.hysteresis_db))};   // play operator width on the detector level (dB), 0 = off
\tfloat grDistEnabled = {1.0 if p.gr_dist_enabled else 0.0};   // runtime toggle (parameter GR Distortion)
\tfloat grDistK2a = {_f(_gd[0])};
\tfloat grDistK2b = {_f(_gd[1])};
\tfloat grDistK3a = {_f(_gd[2])};
\tfloat grDistK3b = {_f(_gd[3])};
\tfloat grDistDcHz = {_f(p.gr_dist_dc_hz)};
\tfloat analogStereo = {1.0 if p.analog_stereo else 0.0};   // runtime switch (parameter Analogue Stereo): flag only, the generated core is the single model
\tfloat gdAlpha = 0.0f;
\tfloat hyst0 = 0.0f;
\tfloat hyst1 = 0.0f;
\tfloat hystInit = 0.0f;
\tfloat gdLp0 = 0.0f;
\tfloat gdLp1 = 0.0f;
{ext_members}
\tdouble sr = 44100.0;
\tfloat attackCoeff = 0.99f;
\tfloat releaseCoeff = 0.999f;
\tfloat releaseFastCoeff = 0.99f;
\tfloat releaseSlowCoeff = 0.9999f;
\tfloat releaseMemoryCoeff = 0.999f;
\tfloat detReleaseCoeff = 0.99f;
\tfloat rmsAlpha = 0.99f;
\tfloat peak0 = 0.0f;
\tfloat peak1 = 0.0f;
\tfloat rms0 = 0.0f;
\tfloat rms1 = 0.0f;
\tfloat gr0 = 0.0f;
\tfloat gr1 = 0.0f;
\tfloat grFast0 = 0.0f;
\tfloat grFast1 = 0.0f;
\tfloat grSlow0 = 0.0f;
\tfloat grSlow1 = 0.0f;
\tfloat mem0 = 0.0f;
\tfloat mem1 = 0.0f;
\tfloat fb0 = 0.0f;
\tfloat fb1 = 0.0f;

\tstruct Biquad
\t{{
\t\tfloat b0 = 1.0f;
\t\tfloat b1 = 0.0f;
\t\tfloat b2 = 0.0f;
\t\tfloat a1 = 0.0f;
\t\tfloat a2 = 0.0f;
\t\tfloat z1 = 0.0f;
\t\tfloat z2 = 0.0f;
\t\tvoid reset() {{ z1 = 0.0f; z2 = 0.0f; }}
\t\tfloat process(float x)
\t\t{{
\t\t\tfloat y = b0 * x + z1;
\t\t\tz1 = b1 * x - a1 * y + z2;
\t\t\tz2 = b2 * x - a2 * y;
\t\t\treturn y;
\t\t}}
\t}};

\tBiquad hp0;
\tBiquad hp1;
\tBiquad lp0;
\tBiquad lp1;

\tvoid setHp(Biquad& bq, float f, float q)
\t{{
\t\tfloat w0 = 6.28318530718f * f / (float)sr;
\t\tfloat cw = Math.cos(w0);
\t\tfloat sw = Math.sin(w0);
\t\tfloat alpha = sw / (2.0f * q);
\t\tfloat a0 = 1.0f + alpha;
\t\tbq.b0 = (1.0f + cw) * 0.5f / a0;
\t\tbq.b1 = -(1.0f + cw) / a0;
\t\tbq.b2 = bq.b0;
\t\tbq.a1 = -2.0f * cw / a0;
\t\tbq.a2 = (1.0f - alpha) / a0;
\t}}

\tvoid setLp(Biquad& bq, float f, float q)
\t{{
\t\tfloat w0 = 6.28318530718f * f / (float)sr;
\t\tfloat cw = Math.cos(w0);
\t\tfloat sw = Math.sin(w0);
\t\tfloat alpha = sw / (2.0f * q);
\t\tfloat a0 = 1.0f + alpha;
\t\tbq.b0 = (1.0f - cw) * 0.5f / a0;
\t\tbq.b1 = (1.0f - cw) / a0;
\t\tbq.b2 = bq.b0;
\t\tbq.a1 = -2.0f * cw / a0;
\t\tbq.a2 = (1.0f - alpha) / a0;
\t}}

\tfloat dbToGain(float db) {{ return Math.pow(10.0f, db * 0.05f); }}
\tfloat gainToDb(float g) {{ return 20.0f * Math.log10(Math.max(g, 0.000000001f)); }}

\tvoid updateCoeffs()
\t{{
\t\tattackCoeff = Math.exp(-1.0f / Math.max(attackMs * 0.001f * (float)sr, 1.0f));
\t\treleaseCoeff = Math.exp(-1.0f / Math.max(releaseMs * 0.001f * (float)sr, 1.0f));
\t\treleaseFastCoeff = Math.exp(-1.0f / Math.max(releaseFastMs * 0.001f * (float)sr, 1.0f));
\t\treleaseSlowCoeff = Math.exp(-1.0f / Math.max(releaseSlowMs * 0.001f * (float)sr, 1.0f));
\t\treleaseMemoryCoeff = Math.exp(-1.0f / Math.max(releaseMemoryMs * 0.001f * (float)sr, 1.0f));
\t\tdetReleaseCoeff = Math.exp(-1.0f / Math.max(detectorReleaseMs * 0.001f * (float)sr, 1.0f));
\t\trmsAlpha = Math.exp(-1.0f / Math.max(10.0f * 0.001f * (float)sr, 1.0f));
\t\tinputGain = dbToGain(inputGainDb);
\t\tgdAlpha = grDistDcHz > 0.0f ? 1.0f - Math.exp(-6.28318530718f * grDistDcHz / (float)sr) : 0.0f;
\t\tsetHp(hp0, scHpf, scHpfQ); setHp(hp1, scHpf, scHpfQ);
\t\tsetLp(lp0, scLpf, scLpfQ); setLp(lp1, scLpf, scLpfQ);
{ext_update}\t}}

\tvoid setReleaseTime(float v)
\t{{
\t\tfloat newValue = Math.max(v, 0.1f);
\t\tif (releaseDual > 0.5f)
\t\t{{
\t\t\tfloat ratio = newValue / Math.max(releaseMs, 0.1f);
\t\t\treleaseFastMs = Math.max(0.1f, releaseFastMs * ratio);
\t\t\treleaseSlowMs = Math.max(0.1f, releaseSlowMs * ratio);
\t\t}}
\t\treleaseMs = newValue;
\t\tupdateCoeffs();
\t}}

\tvoid prepare(PrepareSpecs ps)
\t{{
\t\tsr = ps.sampleRate;
\t\tupdateCoeffs();
\t\treset();
\t}}

\t// An effect node ignores MIDI, but HISE's static wrapper still calls this
\t// callback. Without it the generated network DLL fails to compile.
\tvoid handleHiseEvent(HiseEvent&) {{}}

\tvoid reset()
\t{{
\t\tpeak0 = 0.0f;
\t\tpeak1 = 0.0f;
\t\trms0 = 0.0f;
\t\trms1 = 0.0f;
\t\tgr0 = 0.0f;
\t\tgr1 = 0.0f;
\t\tgrFast0 = 0.0f;
\t\tgrFast1 = 0.0f;
\t\tgrSlow0 = 0.0f;
\t\tgrSlow1 = 0.0f;
\t\tmem0 = 0.0f;
\t\tmem1 = 0.0f;
\t\tfb0 = 0.0f;
\t\tfb1 = 0.0f;
\t\thyst0 = 0.0f;
\t\thyst1 = 0.0f;
\t\thystInit = 0.0f;
\t\tgdLp0 = 0.0f;
\t\tgdLp1 = 0.0f;
{ext_reset}\t\thp0.reset(); hp1.reset(); lp0.reset(); lp1.reset();
\t}}

\tfloat curveGr(float over)
\t{{
{curve_fn}\t}}

\tfloat paramGr(float over)
\t{{
{param_fn}\t}}

\tfloat targetGr(float level)
\t{{
\t\treturn targetGrDb(gainToDb(level));
\t}}

\tfloat targetGrDb(float levelDb)
\t{{
\t\tfloat over = levelDb - threshold;
{_snex_target_body(use_curve)}\t}}

\t// GR distortion toggle (0 off / 1 on). A change clears the DC tracker (no stale offset).
\tvoid setGrDistortion(bool on)
\t{{
\t\tfloat v = on ? 1.0f : 0.0f;
\t\tif (v != grDistEnabled)
\t\t{{
\t\t\tgrDistEnabled = v;
\t\t\tgdLp0 = 0.0f;
\t\t\tgdLp1 = 0.0f;
\t\t}}
\t}}

\t// Gain cell with the GR distortion: v = x * gc, G = the channel's GR in dB (>= 0),
\t// d = c2 v^2 + c3 v^3 (c2 = k2a G + k2b G^2, c3 = k3a G + k3b G^2) through a one-pole DC
\t// blocker (a tracker that is subtracted); the cell output is v + d.
{_snex_gain_cell(0)}{_snex_gain_cell(1)}
{release_coeff_fn}\tfloat processDetector(float x, int ch)
\t{{
\t\tfloat f = x;
\t\tif (scHpf > 20.0f) f = ch == 0 ? hp0.process(f) : hp1.process(f);
\t\tif (scLpf < 20000.0f) f = ch == 0 ? lp0.process(f) : lp1.process(f);
\t\tfloat v = f < 0.0f ? -f : f;
\t\tif (detectorMode > 0.5f)
\t\t{{
\t\t\tif (ch == 0) {{ rms0 = rmsAlpha * rms0 + (1.0f - rmsAlpha) * v * v; return Math.sqrt(Math.max(rms0, 0.0f)); }}
\t\t\trms1 = rmsAlpha * rms1 + (1.0f - rmsAlpha) * v * v; return Math.sqrt(Math.max(rms1, 0.0f));
\t\t}}
\t\tif (ch == 0)
\t\t{{
\t\t\tif (v >= peak0) peak0 = v; else peak0 = detReleaseCoeff * peak0 + (1.0f - detReleaseCoeff) * v;
\t\t\treturn peak0;
\t\t}}
\t\tif (v >= peak1) peak1 = v; else peak1 = detReleaseCoeff * peak1 + (1.0f - detReleaseCoeff) * v;
\t\treturn peak1;
\t}}

\tvoid processSample(float& out0, float& out1, bool stereo)
\t{{
\t\tfloat x0 = out0 * inputGain;
\t\tfloat x1 = stereo ? out1 * inputGain : x0;
\t\tfloat d0 = processDetector(topology > 0.5f ? fb0 : x0, 0);
\t\tfloat d1 = processDetector(topology > 0.5f ? fb1 : x1, 1);
\t\tfloat level = d0 > d1 ? d0 : d1;
\t\tbool independent = stereoLink > 1.5f && stereoLink < 2.5f;
\t\tif (independent) {{ /* independent */ }}
\t\telse if (stereoLink > 2.5f) level = stereo ? d0 + d1 : d0;
\t\telse if (stereoLink > 0.5f) level = Math.sqrt(0.5f * (d0 * d0 + d1 * d1));
\t\tfloat t0;
\t\tfloat t1;
\t\tif (hysteresisDb > 0.0f)
\t\t{{
\t\t\t// Play operator on the detector level in dB (per channel, after the link).
\t\t\tfloat l0 = independent ? gainToDb(d0) : gainToDb(level);
\t\t\tfloat l1 = independent ? gainToDb(d1) : l0;
\t\t\tfloat hh = 0.5f * hysteresisDb;
\t\t\tif (hystInit < 0.5f) {{ hyst0 = l0; hyst1 = l1; hystInit = 1.0f; }}
\t\t\telse
\t\t\t{{
\t\t\t\thyst0 = Math.min(Math.max(hyst0, l0 - hh), l0 + hh);
\t\t\t\thyst1 = Math.min(Math.max(hyst1, l1 - hh), l1 + hh);
\t\t\t}}
\t\t\tt0 = targetGrDb(hyst0);
\t\t\tt1 = targetGrDb(hyst1);
\t\t}}
\t\telse if (independent)
\t\t{{
\t\t\tt0 = targetGr(d0);
\t\t\tt1 = targetGr(d1);
\t\t}}
\t\telse
\t\t{{
\t\t\tt0 = targetGr(level);
\t\t\tt1 = t0;
\t\t}}
{release_block}\t\tfloat gc0 = dbToGain(-gr0);
\t\tfloat gc1 = dbToGain(-gr1);
\t\tfloat g0 = dbToGain(-gr0 + makeupDb + autoMakeup * gr0);
\t\tfloat g1 = dbToGain(-gr1 + makeupDb + autoMakeup * gr1);
\t\tfloat y0 = x0 * g0;
\t\tfloat y1 = x1 * g1;
\t\tif (grDistEnabled > 0.5f && (grDistK2a != 0.0f || grDistK2b != 0.0f || grDistK3a != 0.0f || grDistK3b != 0.0f))
\t\t{{
\t\t\ty0 = gainCell0(x0, gc0) * dbToGain(makeupDb + autoMakeup * gr0);
\t\t\ty1 = gainCell1(x1, gc1) * dbToGain(makeupDb + autoMakeup * gr1);
\t\t}}
\t\tif (outputDrive > 0.001f)
\t\t{{
\t\t\ty0 = Math.tanh(outputDrive * y0) / Math.tanh(outputDrive);
\t\t\ty1 = Math.tanh(outputDrive * y1) / Math.tanh(outputDrive);
\t\t}}
\t\tfb0 = x0 * gc0; fb1 = x1 * gc1;
\t\tout0 = x0 * (1.0f - mix) + y0 * mix;
\t\tif (stereo) out1 = x1 * (1.0f - mix) + y1 * mix;
\t}}

\ttemplate <typename ProcessDataType> void process(ProcessDataType& data)
\t{{
\t\tint n = data.getNumSamples();
\t\tint nc = data.getNumChannels();
\t\tfor (int i = 0; i < n; ++i)
\t\t{{
\t\t\tif (nc > 1)
\t\t\t\tprocessSample(data[0][i], data[1][i], true);
\t\t\telse
\t\t\t{{
\t\t\t\tfloat dummy = data[0][i];
\t\t\t\tprocessSample(data[0][i], dummy, false);
\t\t\t}}
\t\t}}
\t}}

\ttemplate <typename FrameDataType> void processFrame(FrameDataType& data)
\t{{
\t\tif (data.size() > 1)
\t\t\tprocessSample(data[0], data[1], true);
\t\telse
\t\t{{
\t\t\tfloat dummy = data[0];
\t\t\tprocessSample(data[0], dummy, false);
\t\t}}
\t}}

{ext_methods}{_snex_set_parameter(specs, info is not None)}
}};
"""
    text = _ext_precision_snex(text) if info is not None else text
    return _analog_snex(text, p, info) if p.analog_offsets else text


def generate_network_xml(p: CompressorParams, node_name: str = "universal_compressor",
                         profile: str = "clone") -> str:
    _refuse_unsupported(p)
    specs = release_profile(profile, p)
    # HISE requires the root container ID to match the network ID (and the
    # file name), but every child node ID must be unique. The SNEX node's
    # ClassId stays at node_name so the XML finds the struct.
    chain_id = node_name
    snex_id = f"{node_name}_node"
    network = ET.Element("Network", {
        "ID": node_name, "AllowCompilation": "1", "Version": "0.0.0",
    })
    root = ET.SubElement(network, "Node", {
        "FactoryPath": "container.chain", "ID": chain_id, "Bypassed": "0",
        "Name": node_name, "ShowParameters": "1",
    })
    nodes = ET.SubElement(root, "Nodes")
    node = ET.SubElement(nodes, "Node", {
        "ID": snex_id, "FactoryPath": "core.snex_node", "Bypassed": "0",
        "Name": node_name,
    })
    props = ET.SubElement(node, "Properties")
    ET.SubElement(props, "Property", {"ID": "ClassId", "Value": node_name})
    complex_data = ET.SubElement(node, "ComplexData")
    for child in ("Tables", "SliderPacks", "AudioFiles", "Filters", "DisplayBuffers"):
        ET.SubElement(complex_data, child)
    params_el = ET.SubElement(node, "Parameters")
    for spec in specs:
        val = max(spec.minimum, min(spec.maximum, float(spec.default)))
        if abs(val) < 1e-9:
            val = 0.0
        ET.SubElement(params_el, "Parameter", {
            "ID": spec.id, "MinValue": f"{spec.minimum:g}", "MaxValue": f"{spec.maximum:g}",
            "Value": f"{val:g}", "DefaultValue": f"{val:g}",
            "StepSize": f"{spec.step:g}", "Automated": "1",
        })
    ET.SubElement(root, "Parameters")
    rough = ET.tostring(network, encoding="utf-8")
    pretty = minidom.parseString(rough).toprettyxml(indent="  ", encoding="utf-8")
    return pretty.decode("utf-8")


def write_hise_export(p: CompressorParams, out_dir: str | Path,
                      node_name: str = "universal_compressor",
                      parametric: bool = False,
                      profile: str = "clone") -> dict[str, Path]:
    _refuse_unsupported(p)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cpp = out / "UniversalCompressor.h"
    snex = out / "universal_compressor.h"
    xml = out / f"{node_name}.xml"
    readme = out / "README.txt"
    specs = release_profile(profile, p)
    info = _ext_info(p)
    rel_lines = ""
    if info is not None and len(info["beh"]) >= 2:
        names = "\n".join(f"{i} {lab}" + ("" if "(inferred)" in lab else " (measured)") for i, lab in enumerate(info["labels"]))
        rel_lines = (
            "\nRelease behaviours\n"
            "The Release parameter is a discrete selector (measured behaviours first, inferred\n"
            "ones marked). Switching starts the new behaviour at the current gain reduction.\n"
            "Default: " + info["labels"][info["default"]] + "\n" + names + "\n"
            "In the scriptnode CompLens node (node.json) the same selector is called\n"
            "Release Type (parameter 13); there Release stays the release time in ms.\n")
    if p.analog_offsets:
        an_note = ("the per-channel component-tolerance variant: the generated SNEX / C++ cores carry the baked\n"
                   "L / R offsets (channel 0 = L, channel 1 = R, a mono stream uses none) and render the variant\n"
                   "while the switch is on; off is the single model. The CompLens scriptnode node (node format\n"
                   "version 5) renders it as well, it is parameter 15 there.")
    else:
        an_note = ("the per-channel component-tolerance variant. This model has no offsets, so the generated\n"
                   "SNEX / C++ cores keep the flag only (they are the single model); the CompLens scriptnode\n"
                   "node (node format version 5) renders the variant, it is parameter 15 there.")
    param_lines = "\n".join(
        f"{i} {s.id} ({s.minimum:g}..{s.maximum:g}, default "
        f"{(0.0 if abs(s.default) < 1e-9 else s.default):g})"
        for i, s in enumerate(specs)
    )
    cpp.write_text(generate_cpp_header(p, parametric=parametric, profile=profile), encoding="utf-8")
    snex.write_text(generate_snex_header(p, parametric=parametric, profile=profile), encoding="utf-8")
    xml.write_text(generate_network_xml(p, node_name, profile=profile), encoding="utf-8")
    readme.write_text(f"""CompLens HISE export
===================

SNEX path (recommended)
1. Copy universal_compressor.h to:
   <Project>/DspNetworks/CodeLibrary/snex_node/universal_compressor.h
2. Copy {node_name}.xml to:
   <Project>/DspNetworks/Networks/{node_name}.xml
3. Reload the project and open the {node_name} network.
4. Compile the network. For a release build, compile the network to C++.

Profile: {profile}
Parameter order in the network XML must match setParameter<P> in the header:
{param_lines}
{rel_lines}
Stereo Link values (SNEX and C++ headers): 0 max, 1 mean, 2 independent, 3 sum. The scriptnode
CompLens node (node.json) uses its own order: 0 max, 1 mean, 2 sum, 3 independent. The default
is the fitted link ({p.stereo_link}).
GR Distortion (0 off / 1 on, appended after the other parameters): the gain-reduction distortion
of the model, default {'on' if p.gr_dist_enabled else 'off'}. In the scriptnode node it is parameter 14.
Analogue Stereo (0 off / 1 on, appended as the last parameter, default {'on' if p.analog_stereo else 'off'}):
{an_note}
hysteresis: {p.hysteresis_db:.3f} dB (baked play operator on the detector level, no control).

Native C++ path
Include UniversalCompressor.h, call prepare(sampleRate, channels), then
processBlock(float* const* channels, int numChannels, int numSamples).
The header is C++17 and has no JUCE dependency.

Fitted summary
topology: {p.topology}
detector: {p.detector}
threshold: {p.threshold_db:.3f} dB ({'peak' if p.detector == 'peak' else 'rms'} domain)
ratio: {p.ratio:.3f}
knee: {p.knee_db:.3f} dB
attack: {p.attack_ms:.3f} ms
release: {p.release_ms:.3f} ms ({p.release_mode})
makeup: {p.makeup_db:.3f} dB
sidechain filters: {len(p.sidechain_filters)}
stereo link: {p.stereo_link}
hysteresis: {p.hysteresis_db:.3f} dB
GR distortion: {'on' if p.gr_dist_enabled else 'off'} (k2 {list(p.gr_dist_k2[:2])}, k3 {list(p.gr_dist_k3[:2])})

See docs/HISE_INTEGRATION.md in the CompLens repository for details.
""", encoding="utf-8")
    return {"cpp": cpp, "snex": snex, "xml": xml, "readme": readme}
