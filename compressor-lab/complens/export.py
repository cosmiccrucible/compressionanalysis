"""Generate deployable HISE code from a fitted model."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterable
from xml.dom import minidom

import numpy as np

from .model import CompressorParams
from .profiles import ParamSpec, get_profile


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
        else:
            continue
        lines.append(f"            case {i}: {call}; break;")
    lines.append("            default: break;")
    lines.append("        }")
    lines.append("    }")
    return "\n".join(lines)


def _refuse_unsupported(p: CompressorParams) -> None:
    """The per-model exporters only implement single / program / dual / auto.
    An unknown mode used to fall through to 'auto' with its fields unset and
    silently export a plain single release."""
    if p.release_mode not in ("single", "program", "dual", "auto"):
        raise ValueError(f"export does not support release_mode {p.release_mode!r}; "
                         "use the runtime node (node_format) once it supports it")


def generate_cpp_header(p: CompressorParams, name: str = "UniversalCompressor",
                        parametric: bool = False, profile: str = "clone") -> str:
    _refuse_unsupported(p)
    curve = [] if parametric else _clean_curve(p.curve, 64)
    specs = get_profile(profile, p)
    curve_x = ", ".join(_f(x) for x, _ in curve)
    curve_y = ", ".join(_f(y) for _, y in curve)
    filters = p.sidechain_filters[:2]
    filter_count = len(filters)
    f0 = filters[0] if filter_count > 0 else {"kind": "highpass", "freq_hz": 20.0, "q": 0.707, "gain_db": 0.0}
    f1 = filters[1] if filter_count > 1 else {"kind": "highpass", "freq_hz": 20.0, "q": 0.707, "gain_db": 0.0}
    release_count = len(p.release_taus_ms)
    rel_x = ", ".join(_f(float(x)) for x, _ in p.release_taus_ms) if release_count else "0.0f"
    rel_y = ", ".join(_f(float(y)) for _, y in p.release_taus_ms) if release_count else _f(p.release_ms)
    table_vals = [float(v) for v in p.output_table[:129]] if p.output_table else [0.0, 1.0]
    table = ", ".join(_f(v) for v in table_vals)

    return f"""// Generated by CompLens. Do not edit by hand; regenerate from model.json.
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

struct Parameters
{{
    int topology = {0 if p.topology == "feedforward" else 1}; // 0 FF, 1 FB
    int detector = {0 if p.detector == "peak" else 1};       // 0 peak, 1 RMS
    int stereoLink = {0 if p.stereo_link == "max" else (1 if p.stereo_link == "mean" else 2)};
    int releaseMode = {0 if p.release_mode == "single" else (1 if p.release_mode == "program" else (2 if p.release_mode == "dual" else 3))};
    int releaseDual = {1 if p.release_mode == "dual" and p.release_fast_ms > 0 and p.release_slow_ms > 0 else 0};
    int releaseAuto = {1 if p.release_mode == "auto" and p.release_fast_ms > 0 and p.release_slow_ms > 0 else 0};
    int outputStage = {0 if p.output_stage == "none" else (1 if p.output_stage == "tanh" else (2 if p.output_stage == "clip" else 3))};

    float thresholdDb = {_f(p.threshold_db)};
    float ratio = {_f(p.ratio)};
    float ratioRef = {_f(p.ratio_ref if p.ratio_ref > 1.001 else p.ratio)};
    float kneeDb = {_f(p.knee_db)};
    float kneeRef = {_f(p.knee_ref if p.knee_ref > 0.01 else p.knee_db)};
    float attackMs = {_f(p.attack_ms)};
    float releaseMs = {_f(p.release_ms)};
    float releaseFastMs = {_f(p.release_fast_ms)};
    float releaseSlowMs = {_f(p.release_slow_ms)};
    float releaseFastFraction = {_f(p.release_fast_fraction)};
    float releaseMemoryMs = {_f(p.release_memory_ms)};
    float releaseAutoDepth = {_f(p.release_auto_depth)};
    float releaseAutoCurve = {_f(p.release_auto_curve)};
    float makeupDb = {_f(p.makeup_db)};
    float outputGainDb = {_f(p.output_gain_db)};
    float autoMakeup = {_f(p.auto_makeup)};
    float mix = {_f(p.mix)};
    float rmsWindowMs = {_f(p.rms_window_ms)};
    float detectorReleaseMs = {_f(p.detector_release_ms)};
    float holdMs = {_f(p.hold_ms)};
    float releaseProgram = {_f(_release_program(p))};
    float hysteresisDb = {_f(p.hysteresis_db)};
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
    CurvePoint releaseTaus[16] = {{ {', '.join('{ ' + _f(float(x)) + ', ' + _f(float(y)) + ' }' for x, y in p.release_taus_ms[:16]) if release_count else '{ 0.0f, ' + _f(p.release_ms) + ' }'} }};

    int outputTableCount = {len(table_vals) if p.output_stage == "table" else 0};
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

    void setThresholdDb(float v) {{ parameters_.thresholdDb = v; }}
    void setRatio(float v) {{ parameters_.ratio = std::max(1.0f, v); }}
    void setKneeDb(float v) {{ parameters_.kneeDb = std::max(0.0f, v); }}
    void setAttackMs(float v) {{ parameters_.attackMs = std::max(0.01f, v); updateCoefficients(); }}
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
    void setStereoLink(int v) {{ parameters_.stereoLink = std::clamp(v, 0, 2); }}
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
        for (int i = 0; i < numSamples; ++i)
        {{
            float x0 = channels[0][i] * inputGain_;
            float x1 = nc > 1 ? channels[1][i] * inputGain_ : x0;

            float d0 = detect(x0, 0);
            float d1 = nc > 1 ? detect(x1, 1) : d0;
            float level = link(d0, d1);

            float gr0 = targetGainReduction(level);
            float gr1 = gr0;
            if (parameters_.stereoLink == 2)
            {{
                gr0 = targetGainReduction(d0);
                gr1 = targetGainReduction(d1);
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

            float y0 = shape(x0 * g0);
            float y1 = shape(x1 * g1);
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
        void reset()
        {{
            for (auto& f : filters) f.reset();
            rms = peak = grDb = grFast = grSlow = memory = hold = feedback = 0.0f;
            prevLevelDb = -120.0f;
            direction = 0;
        }}
    }};

    static float dbToGain(float db) {{ return std::pow(10.0f, db * 0.05f); }}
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
        for (int c = 0; c < MaxChannels; ++c)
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

    float link(float a, float b) const
    {{
        if (parameters_.stereoLink == 2)
            return a;
        if (parameters_.stereoLink == 1)
            return std::sqrt(0.5f * (a * a + b * b));
        return std::max(a, b);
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
        const float over = gainToDb(level) - parameters_.thresholdDb;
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
        const float total = c.grFast + c.grSlow;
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
                c.grDb = coeff * c.grDb + (1.0f - coeff) * target;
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
    float lastGainReductionDb_ = 0.0f;
    ChannelState channel_[MaxChannels];
}};
}} // namespace complens
"""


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
}


def _snex_set_parameter(specs: list[ParamSpec]) -> str:
    lines = ["\ttemplate <int P> void setParameter(double v)", "\t{"]
    for i, spec in enumerate(specs):
        var = _SNEX_FIELD.get(spec.field)
        if var is None:
            continue
        update = spec.field in ("attack_ms", "release_ms", "sc_hpf_hz", "sc_lpf_hz", "input_gain_db")
        if spec.field == "release_ms":
            stmt = "setReleaseTime((float)v);"
        else:
            stmt = f"{var} = (float)v;"
            if update:
                stmt += " updateCoeffs();"
        prefix = "\t\tif" if i == 0 else "\t\telse if"
        lines.append(f"{prefix} (P == {i}) {{ {stmt} }}")
    lines.append("\t}")
    return "\n".join(lines)


def generate_snex_header(p: CompressorParams, parametric: bool = False,
                         profile: str = "clone") -> str:
    _refuse_unsupported(p)
    curve = [] if parametric else _clean_curve(p.curve, 64)
    curve_fn = _curve_snex(curve, "\t\t")
    param_fn = _curve_snex([], "\t\t")
    use_curve = bool(curve) and not parametric
    specs = get_profile(profile, p)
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
    rel_prog = _release_program(p)
    return f"""// Generated by CompLens. Place in DspNetworks/CodeLibrary/snex_node/.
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
\tfloat attackMs = {_f(p.attack_ms)};
\tfloat releaseMs = {_f(p.release_ms)};
\tfloat releaseFastMs = {_f(p.release_fast_ms)};
\tfloat releaseSlowMs = {_f(p.release_slow_ms)};
\tfloat releaseFastFraction = {_f(p.release_fast_fraction)};
\tfloat releaseDual = {1.0 if p.release_mode == "dual" and p.release_fast_ms > 0 and p.release_slow_ms > 0 else 0.0};
\tfloat releaseAuto = {1.0 if p.release_mode == "auto" and p.release_fast_ms > 0 and p.release_slow_ms > 0 else 0.0};
\tfloat releaseMemoryMs = {_f(p.release_memory_ms if p.release_memory_ms > 0 else 1000.0)};
\tfloat releaseAutoDepth = {_f(p.release_auto_depth)};
\tfloat releaseAutoCurve = {_f(p.release_auto_curve)};
\tfloat makeupDb = {_f(p.makeup_db)};
\tfloat autoMakeup = {_f(p.auto_makeup)};
\tfloat mix = {_f(p.mix)};
\tfloat detectorMode = {0.0 if p.detector == "peak" else 1.0};
\tfloat topology = {0.0 if p.topology == "feedforward" else 1.0};
\tfloat scHpf = {_f(sc_hpf)};
\tfloat scLpf = {_f(sc_lpf)};
\tfloat scHpfQ = {_f(sc_hpf_q)};
\tfloat scLpfQ = {_f(sc_lpf_q)};
\tfloat stereoLink = {0.0 if p.stereo_link == "max" else (1.0 if p.stereo_link == "mean" else 2.0)};
\tfloat outputDrive = {_f(p.output_drive if p.output_stage in ("tanh", "table") else 0.0)};
\tfloat inputGainDb = {_f(p.input_gain_db)};
\tfloat inputGain = {_f(10.0 ** (p.input_gain_db / 20.0))};
\tfloat detectorReleaseMs = {_f(p.detector_release_ms)};
\tfloat releaseProgram = {_f(rel_prog)};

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
\t\tsetHp(hp0, scHpf, scHpfQ); setHp(hp1, scHpf, scHpfQ);
\t\tsetLp(lp0, scLpf, scLpfQ); setLp(lp1, scLpf, scLpfQ);
\t}}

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
\t\thp0.reset(); hp1.reset(); lp0.reset(); lp1.reset();
\t}}

\tfloat curveGr(float over)
\t{{
{curve_fn}\t}}

\tfloat paramGr(float over)
\t{{
{param_fn}\t}}

\tfloat targetGr(float level)
\t{{
\t\tfloat over = gainToDb(level) - threshold;
{_snex_target_body(use_curve)}\t}}

\tfloat releaseCoeffFor(float gr)
\t{{
\t\tif (releaseProgram < 0.001f) return releaseCoeff;
\t\tfloat tau = releaseMs * (1.0f + releaseProgram * Math.min(gr / 12.0f, 3.0f));
\t\treturn Math.exp(-1.0f / Math.max(tau * 0.001f * (float)sr, 1.0f));
\t}}

\tfloat processDetector(float x, int ch)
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
\t\tif (stereoLink > 1.5f) {{ /* independent */ }}
\t\telse if (stereoLink > 0.5f) level = Math.sqrt(0.5f * (d0 * d0 + d1 * d1));
\t\tfloat target = targetGr(level);
\t\tfloat t0 = target;
\t\tfloat t1 = target;
\t\tif (stereoLink > 1.5f) {{ t0 = targetGr(d0); t1 = targetGr(d1); }}
\t\tif (releaseAuto > 0.5f)
\t\t{{
\t\t\tif (t0 > gr0) {{ grFast0 = attackCoeff * grFast0 + (1.0f - attackCoeff) * t0; grSlow0 = attackCoeff * grSlow0 + (1.0f - attackCoeff) * t0; }}
\t\t\telse {{ grFast0 = releaseFastCoeff * grFast0 + (1.0f - releaseFastCoeff) * t0; grSlow0 = releaseSlowCoeff * grSlow0 + (1.0f - releaseSlowCoeff) * t0; }}
\t\t\tif (gr0 >= mem0) mem0 = gr0; else mem0 = releaseMemoryCoeff * mem0 + (1.0f - releaseMemoryCoeff) * gr0;
\t\t\tfloat w0 = Math.min(Math.max(releaseAutoDepth * Math.pow(Math.min(Math.max(mem0, 0.0f), 24.0f) / 12.0f, releaseAutoCurve), 0.0f), 1.0f);
\t\t\tgr0 = (1.0f - w0) * grFast0 + w0 * grSlow0;
\t\t\tif (t1 > gr1) {{ grFast1 = attackCoeff * grFast1 + (1.0f - attackCoeff) * t1; grSlow1 = attackCoeff * grSlow1 + (1.0f - attackCoeff) * t1; }}
\t\t\telse {{ grFast1 = releaseFastCoeff * grFast1 + (1.0f - releaseFastCoeff) * t1; grSlow1 = releaseSlowCoeff * grSlow1 + (1.0f - releaseSlowCoeff) * t1; }}
\t\t\tif (gr1 >= mem1) mem1 = gr1; else mem1 = releaseMemoryCoeff * mem1 + (1.0f - releaseMemoryCoeff) * gr1;
\t\t\tfloat w1 = Math.min(Math.max(releaseAutoDepth * Math.pow(Math.min(Math.max(mem1, 0.0f), 24.0f) / 12.0f, releaseAutoCurve), 0.0f), 1.0f);
\t\t\tgr1 = (1.0f - w1) * grFast1 + w1 * grSlow1;
\t\t}}
\t\telse if (releaseDual > 0.5f)
\t\t{{
\t\t\tfloat total0 = grFast0 + grSlow0;
\t\t\tif (t0 > total0)
\t\t\t{{
\t\t\t\tgrFast0 = attackCoeff * grFast0 + (1.0f - attackCoeff) * t0 * releaseFastFraction;
\t\t\t\tgrSlow0 = attackCoeff * grSlow0 + (1.0f - attackCoeff) * t0 * (1.0f - releaseFastFraction);
\t\t\t}}
\t\t\telse
\t\t\t{{
\t\t\t\tgrFast0 = releaseFastCoeff * grFast0 + (1.0f - releaseFastCoeff) * t0 * releaseFastFraction;
\t\t\t\tgrSlow0 = releaseSlowCoeff * grSlow0 + (1.0f - releaseSlowCoeff) * t0 * (1.0f - releaseFastFraction);
\t\t\t}}
\t\t\tgr0 = grFast0 + grSlow0;
\t\t\tfloat total1 = grFast1 + grSlow1;
\t\t\tif (t1 > total1)
\t\t\t{{
\t\t\t\tgrFast1 = attackCoeff * grFast1 + (1.0f - attackCoeff) * t1 * releaseFastFraction;
\t\t\t\tgrSlow1 = attackCoeff * grSlow1 + (1.0f - attackCoeff) * t1 * (1.0f - releaseFastFraction);
\t\t\t}}
\t\t\telse
\t\t\t{{
\t\t\t\tgrFast1 = releaseFastCoeff * grFast1 + (1.0f - releaseFastCoeff) * t1 * releaseFastFraction;
\t\t\t\tgrSlow1 = releaseSlowCoeff * grSlow1 + (1.0f - releaseSlowCoeff) * t1 * (1.0f - releaseFastFraction);
\t\t\t}}
\t\t\tgr1 = grFast1 + grSlow1;
\t\t}}
\t\telse
\t\t{{
\t\t\tif (t0 > gr0) gr0 = attackCoeff * gr0 + (1.0f - attackCoeff) * t0;
\t\t\telse {{ float rc = releaseCoeffFor(gr0); gr0 = rc * gr0 + (1.0f - rc) * t0; }}
\t\t\tif (t1 > gr1) gr1 = attackCoeff * gr1 + (1.0f - attackCoeff) * t1;
\t\t\telse {{ float rc = releaseCoeffFor(gr1); gr1 = rc * gr1 + (1.0f - rc) * t1; }}
\t\t}}
\t\tfloat gc0 = dbToGain(-gr0);
\t\tfloat gc1 = dbToGain(-gr1);
\t\tfloat g0 = dbToGain(-gr0 + makeupDb + autoMakeup * gr0);
\t\tfloat g1 = dbToGain(-gr1 + makeupDb + autoMakeup * gr1);
\t\tfloat y0 = x0 * g0;
\t\tfloat y1 = x1 * g1;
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

{_snex_set_parameter(specs)}
}};
"""


def generate_network_xml(p: CompressorParams, node_name: str = "universal_compressor",
                         profile: str = "clone") -> str:
    _refuse_unsupported(p)
    specs = get_profile(profile, p)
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
    specs = get_profile(profile, p)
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

See docs/HISE_INTEGRATION.md in the CompLens repository for details.
""", encoding="utf-8")
    return {"cpp": cpp, "snex": snex, "xml": xml, "readme": readme}
