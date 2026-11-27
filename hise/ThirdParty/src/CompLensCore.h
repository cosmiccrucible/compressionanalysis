// CompLensCore.h - portable runtime compressor core for CompLens models.
//
// C++17, no JUCE, no allocation after construction, ASCII only.
// Loads a CompLens model from a flat float array (format version 2, or the older
// version 1 which has no extension block; written by complens/node_format.py) and reproduces complens/model.py
// UniversalCompressor.process() / _process_fast().
//
// Namespace complens::runtime so it can coexist with the generated
// complens::UniversalCompressor header.
//
// Numerics: all state and arithmetic are double; audio in/out is float.
//
// Python path semantics that are reproduced on purpose:
//  * Python uses _process_fast (input gain applied to the audio path) when
//    there is no external sidechain and at most 2 channels, and the generic
//    loop otherwise. The generic loop applies the input gain only to the
//    detector source, not to the audio (dry = x). That is reproduced when
//    the "slow path" is taken (external sidechain active, or > 2 channels).
//    setPythonSlowPathCompat(false) applies the input gain to the audio in
//    that case as well.
//  * Python takes an external sidechain whenever one is passed; here it is
//    used when the sidechain source is External (2) and a sidechain buffer
//    is passed. With source External and no buffer the input is used.
//  * Fast path uses a 0.05 dB level->GR lookup table; this core evaluates the
//    gain computer directly (the generic loop's behaviour).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace complens
{
namespace runtime
{

namespace format
{
constexpr float kMagic = 7031.0f;
constexpr int kVersion = 2;
constexpr int kVersion1 = 1;
constexpr int kHeader = 3;

// Order must match SCALARS in complens/node_format.py.
enum Scalar
{
    kTopology = 0,
    kDetector,
    kRmsWindowMs,
    kDetectorReleaseMs,
    kAttackMs,
    kReleaseMs,
    kReleaseMode,
    kReleaseFastMs,
    kReleaseSlowMs,
    kReleaseFastFraction,
    kReleaseMemoryMs,
    kReleaseAutoDepth,
    kReleaseAutoCurve,
    kHoldMs,
    kThresholdDb,
    kRatio,
    kKneeDb,
    kKneeShape,
    kRatioRef,
    kKneeRef,
    kMakeupDb,
    kAutoMakeup,
    kInputGainDb,
    kOutputGainDb,
    kMix,
    kSidechainSource,
    kStereoLink,
    kOutputStage,
    kOutputDrive,
    kClipLevel,
    kScalarCount
};

constexpr int kCurvePoints = 64;
constexpr int kTauPoints = 16;
constexpr int kFilterSlots = 2;
constexpr int kTableValues = 129;

constexpr int kCurveOffset = kHeader + kScalarCount;
constexpr int kTauOffset = kCurveOffset + 1 + 2 * kCurvePoints;
constexpr int kFilterOffset = kTauOffset + 1 + 2 * kTauPoints;
constexpr int kTableOffset = kFilterOffset + 1 + 4 * kFilterSlots;
constexpr int kLengthV1 = kTableOffset + 2 + kTableValues; // 335, end of version 1
// Version 2 extension block: [extCount, release_lin_db_s]; future fields append
// to it and bump the version.
constexpr int kExtOffset = kLengthV1;
constexpr int kExtCount = 1;
constexpr int kLength = kExtOffset + 1 + kExtCount;         // 337, version 2
} // namespace format

// Enum values stored in the model array.
enum Topology { kFeedforward = 0, kFeedback = 1 };
enum Detector { kPeak = 0, kRms = 1 };
enum StereoLink { kLinkMax = 0, kLinkMean = 1, kLinkSum = 2, kLinkIndependent = 3 };
enum ReleaseMode { kReleaseSingle = 0, kReleaseProgram = 1, kReleaseDual = 2, kReleaseAuto = 3 };
enum OutputStage { kStageNone = 0, kStageTanh = 1, kStageClip = 2, kStageTable = 3 };
enum SidechainSource { kScInput = 0, kScOutput = 1, kScExternal = 2 };
enum FilterKind { kHighpass = 0, kLowpass = 1, kPeaking = 2, kLowShelf = 3, kHighShelf = 4 };
enum KneeShape { kKneeQuadratic = 0, kKneeHard = 1, kKneeSmooth = 2 };

struct FilterSpec
{
    int kind = kHighpass;
    double freqHz = 20.0;
    double q = 0.707;
    double gainDb = 0.0;
};

// Decoded model (fixed size, no heap).
struct Model
{
    int topology = kFeedforward;
    int detector = kPeak;
    int releaseMode = kReleaseSingle;
    int kneeShape = kKneeQuadratic;
    int sidechainSource = kScInput;
    int stereoLink = kLinkMax;
    int outputStage = kStageNone;

    double rmsWindowMs = 10.0;
    double detectorReleaseMs = 5.0;
    double attackMs = 10.0;
    double releaseMs = 100.0;
    double releaseLinDbS = 0.0; // linear release rate in dB/s (single/program), 0 = off
    double releaseFastMs = 0.0;
    double releaseSlowMs = 0.0;
    double releaseFastFraction = 0.5;
    double releaseMemoryMs = 0.0;
    double releaseAutoDepth = 0.0;
    double releaseAutoCurve = 1.0;
    double holdMs = 0.0;
    double thresholdDb = -20.0;
    double ratio = 4.0;
    double kneeDb = 0.0;
    double ratioRef = 4.0;
    double kneeRef = 0.0;
    double makeupDb = 0.0;
    double autoMakeup = 0.0;
    double inputGainDb = 0.0;
    double outputGainDb = 0.0;
    double mix = 1.0;
    double outputDrive = 1.0;
    double clipLevel = 1.0;

    int curveCount = 0;
    double curveX[format::kCurvePoints] = {};
    double curveY[format::kCurvePoints] = {};

    int tauCount = 0;
    double tauX[format::kTauPoints] = {};
    double tauY[format::kTauPoints] = {};

    int filterCount = 0;
    FilterSpec filters[format::kFilterSlots];

    int tableCount = 0;
    double tableRange = 1.0;
    double table[format::kTableValues] = {};
};

// Validate and decode a version 1 (335) or version 2 (337) array. Returns false
// (out untouched) on a wrong magic, unknown version, a declared length that does
// not belong to the version, a short array, bad counts/enums, a bad extension
// block (extCount < 1, negative or non-finite release_lin_db_s) or a non-finite
// value. Trailing floats beyond the declared length are ignored.
inline bool decodeModel(const float* d, int n, Model& out)
{
    using namespace format;
    if (d == nullptr || n < kHeader)
        return false;
    if (d[0] != kMagic)
        return false;
    int length;
    if (d[1] == static_cast<float>(kVersion))
        length = kLength;
    else if (d[1] == static_cast<float>(kVersion1))
        length = kLengthV1;
    else
        return false;
    if (!(d[2] == static_cast<float>(length)) || n < length)
        return false;
    for (int i = 0; i < length; ++i)
        if (!std::isfinite(d[i]))
            return false;

    auto isInt = [](float v, int lo, int hi) {
        return v >= static_cast<float>(lo) && v <= static_cast<float>(hi)
               && v == std::floor(v);
    };
    const float* s = d + kHeader;
    if (!isInt(s[kTopology], 0, 1) || !isInt(s[kDetector], 0, 1)
        || !isInt(s[kReleaseMode], 0, 3) || !isInt(s[kKneeShape], 0, 2)
        || !isInt(s[kSidechainSource], 0, 2) || !isInt(s[kStereoLink], 0, 3)
        || !isInt(s[kOutputStage], 0, 3))
        return false;
    if (!isInt(d[kCurveOffset], 0, kCurvePoints) || !isInt(d[kTauOffset], 0, kTauPoints)
        || !isInt(d[kFilterOffset], 0, kFilterSlots) || !isInt(d[kTableOffset], 0, kTableValues))
        return false;
    const int nf = static_cast<int>(d[kFilterOffset]);
    for (int i = 0; i < nf; ++i)
        if (!isInt(d[kFilterOffset + 1 + 4 * i], 0, 4))
            return false;

    double linDbS = 0.0;
    if (length == kLength)
    {
        if (!(d[kExtOffset] >= 1.0f) || d[kExtOffset] != std::floor(d[kExtOffset]))
            return false;
        if (!(d[kExtOffset + 1] >= 0.0f))
            return false;
        linDbS = d[kExtOffset + 1];
    }

    Model m;
    m.releaseLinDbS = linDbS;
    m.topology = static_cast<int>(s[kTopology]);
    m.detector = static_cast<int>(s[kDetector]);
    m.releaseMode = static_cast<int>(s[kReleaseMode]);
    m.kneeShape = static_cast<int>(s[kKneeShape]);
    m.sidechainSource = static_cast<int>(s[kSidechainSource]);
    m.stereoLink = static_cast<int>(s[kStereoLink]);
    m.outputStage = static_cast<int>(s[kOutputStage]);
    m.rmsWindowMs = s[kRmsWindowMs];
    m.detectorReleaseMs = s[kDetectorReleaseMs];
    m.attackMs = s[kAttackMs];
    m.releaseMs = s[kReleaseMs];
    m.releaseFastMs = s[kReleaseFastMs];
    m.releaseSlowMs = s[kReleaseSlowMs];
    m.releaseFastFraction = s[kReleaseFastFraction];
    m.releaseMemoryMs = s[kReleaseMemoryMs];
    m.releaseAutoDepth = s[kReleaseAutoDepth];
    m.releaseAutoCurve = s[kReleaseAutoCurve];
    m.holdMs = s[kHoldMs];
    m.thresholdDb = s[kThresholdDb];
    m.ratio = s[kRatio];
    m.kneeDb = s[kKneeDb];
    m.ratioRef = s[kRatioRef];
    m.kneeRef = s[kKneeRef];
    m.makeupDb = s[kMakeupDb];
    m.autoMakeup = s[kAutoMakeup];
    m.inputGainDb = s[kInputGainDb];
    m.outputGainDb = s[kOutputGainDb];
    m.mix = s[kMix];
    m.outputDrive = s[kOutputDrive];
    m.clipLevel = s[kClipLevel];

    m.curveCount = static_cast<int>(d[kCurveOffset]);
    for (int i = 0; i < m.curveCount; ++i)
    {
        m.curveX[i] = d[kCurveOffset + 1 + 2 * i];
        m.curveY[i] = d[kCurveOffset + 2 + 2 * i];
    }
    m.tauCount = static_cast<int>(d[kTauOffset]);
    for (int i = 0; i < m.tauCount; ++i)
    {
        m.tauX[i] = d[kTauOffset + 1 + 2 * i];
        m.tauY[i] = d[kTauOffset + 2 + 2 * i];
    }
    m.filterCount = nf;
    for (int i = 0; i < nf; ++i)
    {
        const int o = kFilterOffset + 1 + 4 * i;
        m.filters[i].kind = static_cast<int>(d[o]);
        m.filters[i].freqHz = d[o + 1];
        m.filters[i].q = d[o + 2];
        m.filters[i].gainDb = d[o + 3];
    }
    m.tableCount = static_cast<int>(d[kTableOffset]);
    m.tableRange = d[kTableOffset + 1];
    for (int i = 0; i < m.tableCount; ++i)
        m.table[i] = d[kTableOffset + 2 + i];

    out = m;
    return true;
}

class Compressor
{
public:
    static constexpr int kMaxChannels = 8;

    Compressor() { updateAll(); }

    // ---- model -----------------------------------------------------------

    // Returns false and keeps the previous model if the array is invalid.
    // On success every node parameter returns to the model default and the
    // sidechain filter overrides are cleared. DSP state is not reset.
    bool loadModel(const float* data, int n)
    {
        Model m;
        if (!decodeModel(data, n, m))
            return false;
        model_ = m;
        modelLoaded_ = true;
        inputGainDb_ = m.inputGainDb;
        thresholdDb_ = m.thresholdDb;
        ratio_ = std::max(1.0, m.ratio);
        kneeDb_ = std::max(0.0, m.kneeDb);
        attackMs_ = m.attackMs;
        releaseMs_ = m.releaseMs;
        makeupDb_ = m.makeupDb;
        mix_ = std::min(std::max(m.mix, 0.0), 1.0);
        stereoLink_ = m.stereoLink;
        sidechainSource_ = m.sidechainSource;
        hpfSet_ = false;
        lpfSet_ = false;
        updateAll();
        for (auto& c : ch_)
            for (auto& f : c.filter)
                f.reset();
        return true;
    }

    bool hasModel() const { return modelLoaded_; }
    const Model& getModel() const { return model_; }

    // ---- lifecycle -------------------------------------------------------

    void prepare(double sampleRate, int maxChannels)
    {
        sampleRate_ = sampleRate > 0.0 ? sampleRate : 44100.0;
        maxChannels_ = std::min(std::max(maxChannels, 1), kMaxChannels);
        updateAll();
        reset();
    }

    void reset()
    {
        for (auto& c : ch_)
            c.reset();
        blockMinGain_ = 1.0f;
        lastGrDb_ = 0.0f;
    }

    // ---- node parameters ---------------------------------------------------

    void setInputGainDb(float v) { inputGainDb_ = v; inputGain_ = dbToGain(v); }
    void setThresholdDb(float v) { thresholdDb_ = v; }
    void setRatio(float v) { ratio_ = std::max(1.0, static_cast<double>(v)); }
    void setKneeDb(float v) { kneeDb_ = std::max(0.0, static_cast<double>(v)); }
    void setAttackMs(float v) { attackMs_ = v; updateTimeCoefficients(); }
    // Release scales the model's release family. In single mode it is the
    // release time itself. In dual/auto it scales fast/slow, in program mode
    // the tau table, by releaseMs / model release (the generated header scales
    // dual the same way). In single/program mode the linear release rate of the
    // model (release_lin_db_s) is divided by the same scale, so the whole
    // release stretches in time. At the model default the scale is exactly 1.
    void setReleaseMs(float v) { releaseMs_ = std::max(0.1, static_cast<double>(v)); updateTimeCoefficients(); }
    void setMakeupDb(float v) { makeupDb_ = v; updateGain(); }
    void setMix(float v) { mix_ = std::min(std::max(static_cast<double>(v), 0.0), 1.0); }
    void setStereoLink(int v) { stereoLink_ = std::min(std::max(v, 0), 3); }
    void setSidechainSource(int v) { sidechainSource_ = std::min(std::max(v, 0), 2); }
    // Overrides the model's highpass (or adds one in a free slot when hz > 20).
    void setSidechainHPF(float hz) { hpfHz_ = hz; hpfSet_ = true; updateFilters(); }
    // Overrides the model's lowpass (or adds one in a free slot when hz < 20000).
    void setSidechainLPF(float hz) { lpfHz_ = hz; lpfSet_ = true; updateFilters(); }

    void setPythonSlowPathCompat(bool on) { slowPathCompat_ = on; }

    // ---- results -----------------------------------------------------------

    // Minimum applied gain-cell linear gain (before makeup) over the last
    // process call, all channels. 1.0 = no reduction.
    float getBlockMinGain() const { return blockMinGain_; }
    // GR in dB at the end of the last call, mean over the processed channels.
    float getGainReductionDb() const { return lastGrDb_; }

    // ---- processing ------------------------------------------------------

    // io: numChannels in-place channel pointers. sidechain may be null (or
    // numSidechainChannels 0). grDbInterleaved (optional, debug) receives
    // numSamples * min(numChannels, maxChannels) GR values in dB.
    void process(float* const* io, int numChannels, const float* const* sidechain,
                 int numSidechainChannels, int numSamples, float* grDbInterleaved = nullptr)
    {
        blockMinGain_ = 1.0f;
        if (io == nullptr || numSamples <= 0 || numChannels <= 0 || !modelLoaded_)
            return;
        const int nc = std::min(std::min(numChannels, maxChannels_), kMaxChannels);
        const Model& m = model_;

        const bool external = sidechainSource_ == kScExternal && sidechain != nullptr
                              && numSidechainChannels > 0;
        const bool slowPath = external || nc > 2;
        const bool audioInputGain = !(slowPath && slowPathCompat_);
        const bool feedback = m.topology == kFeedback || sidechainSource_ == kScOutput;
        const bool independent = stereoLink_ == kLinkIndependent;
        const bool rms = m.detector == kRms;
        const bool useProgram = m.releaseMode == kReleaseProgram && m.tauCount > 0;
        const int nsc = external ? numSidechainChannels : 0;
        const int nfilt = activeFilters_;

        const double attack = attackCoeff_;
        const double oneMinusAttack = 1.0 - attack;
        const double release = releaseCoeff_;
        const double relLinStep = relLinStep_;
        const double relFast = relFastCoeff_;
        const double relSlow = relSlowCoeff_;
        const double relMem = relMemCoeff_;
        const double frac = fastFraction_;
        const double autoDepth = autoDepth_;
        const double autoCurve = autoCurve_;
        const double rmsA = rmsAlpha_;
        const double peakR = peakRelease_;
        const double ig = inputGain_;
        const double mix = mix_;
        const double makeupDb = makeupDb_ + m.outputGainDb;
        const double autoMakeup = m.autoMakeup;
        const bool stage = m.outputStage != kStageNone;

        float blockMin = 1.0f;
        float lastGr = 0.0f;

        for (int i = 0; i < numSamples; ++i)
        {
            double dry[kMaxChannels];
            double det[kMaxChannels];
            for (int c = 0; c < nc; ++c)
            {
                ChannelState& cs = ch_[c];
                const double x = static_cast<double>(io[c][i]);
                dry[c] = audioInputGain ? x * ig : x;
                double src;
                if (external)
                {
                    const float* scp = sidechain[std::min(c, nsc - 1)];
                    src = static_cast<double>(scp[i]);
                }
                else if (feedback)
                    src = cs.fb;
                else
                    src = x * ig;
                for (int f = 0; f < nfilt; ++f)
                    src = cs.filter[f].process(src);
                if (rms)
                {
                    cs.rms = rmsA * cs.rms + (1.0 - rmsA) * src * src;
                    det[c] = std::sqrt(std::max(cs.rms, 0.0));
                }
                else
                {
                    const double v = std::fabs(src);
                    if (v >= cs.peak)
                        cs.peak = v;
                    else
                        cs.peak = peakR * cs.peak + (1.0 - peakR) * v;
                    det[c] = cs.peak;
                }
            }

            double tgt[kMaxChannels];
            if (independent)
            {
                for (int c = 0; c < nc; ++c)
                    tgt[c] = targetGr(levelToDb(det[c]));
            }
            else
            {
                double level;
                if (stereoLink_ == kLinkSum)
                {
                    level = 0.0;
                    for (int c = 0; c < nc; ++c)
                        level += det[c];
                }
                else if (stereoLink_ == kLinkMean)
                {
                    double acc = 0.0;
                    for (int c = 0; c < nc; ++c)
                        acc += det[c] * det[c];
                    level = std::sqrt(acc / static_cast<double>(nc));
                }
                else
                {
                    level = det[0];
                    for (int c = 1; c < nc; ++c)
                        level = std::max(level, det[c]);
                }
                const double t = targetGr(levelToDb(level));
                for (int c = 0; c < nc; ++c)
                    tgt[c] = t;
            }

            for (int c = 0; c < nc; ++c)
            {
                ChannelState& cs = ch_[c];
                const double t = tgt[c];
                if (autoMode_)
                {
                    if (t > cs.gr)
                    {
                        cs.grFast = attack * cs.grFast + oneMinusAttack * t;
                        cs.grSlow = attack * cs.grSlow + oneMinusAttack * t;
                        cs.hold = holdSamples_;
                    }
                    else if (cs.hold > 0.0)
                        cs.hold -= 1.0;
                    else
                    {
                        cs.grFast = relFast * cs.grFast + (1.0 - relFast) * t;
                        cs.grSlow = relSlow * cs.grSlow + (1.0 - relSlow) * t;
                    }
                    if (cs.gr >= cs.memory)
                        cs.memory = cs.gr;
                    else
                        cs.memory = relMem * cs.memory + (1.0 - relMem) * cs.gr;
                    double mm = std::min(cs.memory, 24.0);
                    mm = std::max(mm, 0.0);
                    double w = autoDepth * std::pow(mm / 12.0, autoCurve);
                    w = std::min(std::max(w, 0.0), 1.0);
                    cs.gr = (1.0 - w) * cs.grFast + w * cs.grSlow;
                }
                else if (dualMode_)
                {
                    if (t > cs.gr)
                    {
                        cs.grFast = attack * cs.grFast + oneMinusAttack * (t * frac);
                        cs.grSlow = attack * cs.grSlow + oneMinusAttack * (t * (1.0 - frac));
                        cs.hold = holdSamples_;
                    }
                    else if (cs.hold > 0.0)
                        cs.hold -= 1.0;
                    else
                    {
                        cs.grFast = relFast * cs.grFast + (1.0 - relFast) * (t * frac);
                        cs.grSlow = relSlow * cs.grSlow + (1.0 - relSlow) * (t * (1.0 - frac));
                    }
                    cs.gr = cs.grFast + cs.grSlow;
                }
                else
                {
                    if (t > cs.gr)
                    {
                        cs.gr = attack * cs.gr + oneMinusAttack * t;
                        cs.hold = holdSamples_;
                    }
                    else if (cs.hold > 0.0)
                        cs.hold -= 1.0;
                    else
                    {
                        double rc = release;
                        if (useProgram)
                            rc = std::exp(-1.0 / std::max(releaseTauMs(cs.gr) * 0.001 * sampleRate_, 1.0));
                        cs.gr = rc * cs.gr + (1.0 - rc) * t;
                        if (relLinStep > 0.0)
                        {
                            cs.gr -= relLinStep;
                            if (cs.gr < t)
                                cs.gr = t;
                        }
                    }
                }

                const double gc = std::exp(-cs.gr * kDbToNeper);
                const double g = std::exp((-cs.gr + makeupDb + autoMakeup * cs.gr) * kDbToNeper);
                double y = dry[c] * g;
                if (stage)
                    y = shape(y);
                io[c][i] = static_cast<float>(dry[c] * (1.0 - mix) + y * mix);
                cs.fb = dry[c] * gc;
                if (static_cast<float>(gc) < blockMin)
                    blockMin = static_cast<float>(gc);
                if (grDbInterleaved != nullptr)
                    grDbInterleaved[static_cast<std::size_t>(i) * static_cast<std::size_t>(nc) + static_cast<std::size_t>(c)]
                        = static_cast<float>(cs.gr);
            }
            if (i == numSamples - 1)
            {
                double acc = 0.0;
                for (int c = 0; c < nc; ++c)
                    acc += ch_[c].gr;
                lastGr = static_cast<float>(acc / static_cast<double>(nc));
            }
        }
        blockMinGain_ = blockMin;
        lastGrDb_ = lastGr;
    }

private:
    static constexpr double kPi = 3.14159265358979323846;
    static constexpr double kDbToNeper = 0.11512925464970228; // ln(10) / 20
    static constexpr double kEps = 1.0e-12;

    static double dbToGain(double db) { return std::exp(db * kDbToNeper); }
    static double levelToDb(double level)
    {
        return level > 1.0e-9 ? 20.0 * std::log10(level) : -180.0;
    }
    double coeffFor(double ms) const
    {
        return std::exp(-1.0 / std::max(ms * 0.001 * sampleRate_, 1.0));
    }

    struct Biquad
    {
        double b0 = 1.0, b1 = 0.0, b2 = 0.0, a1 = 0.0, a2 = 0.0, z1 = 0.0, z2 = 0.0;
        void reset() { z1 = z2 = 0.0; }
        double process(double x)
        {
            const double y = b0 * x + z1;
            z1 = b1 * x - a1 * y + z2;
            z2 = b2 * x - a2 * y;
            return y;
        }
    };

    struct ChannelState
    {
        Biquad filter[format::kFilterSlots];
        double rms = 0.0, peak = 0.0, gr = 0.0, grFast = 0.0, grSlow = 0.0;
        double memory = 0.0, hold = 0.0, fb = 0.0;
        void reset()
        {
            for (auto& f : filter)
                f.reset();
            rms = peak = gr = grFast = grSlow = memory = hold = fb = 0.0;
        }
    };

    void updateAll()
    {
        updateTimeCoefficients();
        updateGain();
        updateFilters();
    }

    void updateGain() { inputGain_ = dbToGain(inputGainDb_); }

    void updateTimeCoefficients()
    {
        const Model& m = model_;
        inputGain_ = dbToGain(inputGainDb_);
        relScale_ = m.releaseMs > 1.0e-9 ? releaseMs_ / m.releaseMs : 1.0;
        attackCoeff_ = coeffFor(attackMs_);
        releaseCoeff_ = coeffFor(releaseMs_);
        // Linear release rate per sample (dB). The Release knob stretches the
        // whole release in time: tau scales by relScale_, the rate by 1/relScale_.
        relLinStep_ = (m.releaseLinDbS > 0.0 && relScale_ > 0.0)
                          ? m.releaseLinDbS / (sampleRate_ * relScale_) : 0.0;
        relFastCoeff_ = coeffFor(m.releaseFastMs * relScale_);
        relSlowCoeff_ = coeffFor(m.releaseSlowMs * relScale_);
        relMemCoeff_ = coeffFor(m.releaseMemoryMs);
        fastFraction_ = std::min(std::max(m.releaseFastFraction, 0.0), 1.0);
        autoDepth_ = std::min(std::max(m.releaseAutoDepth, 0.0), 1.0);
        autoCurve_ = std::max(0.05, m.releaseAutoCurve);
        rmsAlpha_ = coeffFor(m.rmsWindowMs);
        peakRelease_ = coeffFor(m.detectorReleaseMs);
        holdSamples_ = std::max(0.0, m.holdMs * 0.001 * sampleRate_);
        const bool both = m.releaseFastMs > 0.0 && m.releaseSlowMs > 0.0;
        dualMode_ = m.releaseMode == kReleaseDual && both;
        autoMode_ = m.releaseMode == kReleaseAuto && both;
        const double d = std::max(m.outputDrive, 1.0e-3);
        tanhDrive_ = d;
        tanhNorm_ = std::max(std::tanh(d), kEps);
        clipLevel_ = std::max(m.clipLevel, kEps);
    }

    static bool coefficients(const FilterSpec& s, double sr, Biquad& bq)
    {
        const double f = std::min(std::max(s.freqHz, 1.0), sr * 0.49);
        const double q = std::max(0.05, s.q);
        const double w0 = 2.0 * kPi * f / sr;
        const double cw = std::cos(w0);
        const double sw = std::sin(w0);
        const double alpha = sw / (2.0 * q);
        const double A = std::pow(10.0, s.gainDb / 40.0);
        double b0, b1, b2, a0, a1, a2;
        switch (s.kind)
        {
            case kLowpass:
                b0 = (1.0 - cw) * 0.5; b1 = 1.0 - cw; b2 = b0;
                a0 = 1.0 + alpha; a1 = -2.0 * cw; a2 = 1.0 - alpha;
                break;
            case kHighpass:
                b0 = (1.0 + cw) * 0.5; b1 = -(1.0 + cw); b2 = b0;
                a0 = 1.0 + alpha; a1 = -2.0 * cw; a2 = 1.0 - alpha;
                break;
            case kPeaking:
                b0 = 1.0 + alpha * A; b1 = -2.0 * cw; b2 = 1.0 - alpha * A;
                a0 = 1.0 + alpha / A; a1 = -2.0 * cw; a2 = 1.0 - alpha / A;
                break;
            case kLowShelf:
            {
                const double sq = 2.0 * std::sqrt(A) * alpha;
                b0 = A * ((A + 1.0) - (A - 1.0) * cw + sq);
                b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cw);
                b2 = A * ((A + 1.0) - (A - 1.0) * cw - sq);
                a0 = (A + 1.0) + (A - 1.0) * cw + sq;
                a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cw);
                a2 = (A + 1.0) + (A - 1.0) * cw - sq;
                break;
            }
            case kHighShelf:
            {
                const double sq = 2.0 * std::sqrt(A) * alpha;
                b0 = A * ((A + 1.0) + (A - 1.0) * cw + sq);
                b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cw);
                b2 = A * ((A + 1.0) + (A - 1.0) * cw - sq);
                a0 = (A + 1.0) - (A - 1.0) * cw + sq;
                a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cw);
                a2 = (A + 1.0) - (A - 1.0) * cw - sq;
                break;
            }
            default:
                return false;
        }
        bq.b0 = b0 / a0; bq.b1 = b1 / a0; bq.b2 = b2 / a0;
        bq.a1 = a1 / a0; bq.a2 = a2 / a0;
        return true;
    }

    // Build the active filter list: model filters, then the HPF/LPF overrides.
    void updateFilters()
    {
        FilterSpec list[format::kFilterSlots];
        int count = model_.filterCount;
        for (int i = 0; i < count; ++i)
            list[i] = model_.filters[i];

        if (hpfSet_)
        {
            int idx = -1;
            for (int i = 0; i < count; ++i)
                if (list[i].kind == kHighpass) { idx = i; break; }
            if (idx >= 0)
                list[idx].freqHz = hpfHz_;
            else if (hpfHz_ > 20.5 && count < format::kFilterSlots)
            {
                list[count].kind = kHighpass;
                list[count].freqHz = hpfHz_;
                list[count].q = 0.707;
                list[count].gainDb = 0.0;
                ++count;
            }
        }
        if (lpfSet_)
        {
            int idx = -1;
            for (int i = 0; i < count; ++i)
                if (list[i].kind == kLowpass) { idx = i; break; }
            if (idx >= 0)
                list[idx].freqHz = lpfHz_;
            else if (lpfHz_ < 19999.5 && count < format::kFilterSlots)
            {
                list[count].kind = kLowpass;
                list[count].freqHz = lpfHz_;
                list[count].q = 0.707;
                list[count].gainDb = 0.0;
                ++count;
            }
        }
        for (int c = 0; c < kMaxChannels; ++c)
            for (int i = 0; i < count; ++i)
            {
                Biquad& bq = ch_[c].filter[i];
                if (i >= activeFilters_)
                    bq.reset(); // slot newly activated
                if (!coefficients(list[i], sampleRate_, bq))
                {
                    bq.b0 = 1.0; bq.b1 = bq.b2 = bq.a1 = bq.a2 = 0.0;
                }
            }
        activeFilters_ = count;
    }

    // np.interp(x, xs, ys, left=0, right=ys[n-1])-style helper.
    static double interp(double x, const double* xs, const double* ys, int n,
                         double left, double right)
    {
        if (n <= 0)
            return left;
        if (x < xs[0])
            return left;
        if (x >= xs[n - 1])
            return right;
        int lo = 0, hi = n - 1; // xs[lo] <= x < xs[hi]
        while (hi - lo > 1)
        {
            const int mid = (lo + hi) / 2;
            if (xs[mid] <= x)
                lo = mid;
            else
                hi = mid;
        }
        const double dx = xs[hi] - xs[lo];
        const double t = (x - xs[lo]) / dx;
        return ys[lo] + t * (ys[hi] - ys[lo]);
    }

    double releaseTauMs(double grDb) const
    {
        const Model& m = model_;
        const int n = m.tauCount;
        return interp(grDb, m.tauX, m.tauY, n, m.tauY[0], m.tauY[n - 1]) * relScale_;
    }

    double softKneeGr(double over) const
    {
        if (ratio_ <= 1.0)
            return 0.0;
        const double slope = 1.0 - 1.0 / ratio_;
        if (kneeDb_ <= 0.0 || model_.kneeShape == kKneeHard)
            return std::max(0.0, over) * slope;
        const double half = kneeDb_ * 0.5;
        if (model_.kneeShape == kKneeSmooth)
        {
            const double k = 4.0 / std::max(kneeDb_, 0.01);
            const double z = std::min(std::max(over * k, -60.0), 60.0);
            return slope * (std::log1p(std::exp(z)) / k);
        }
        if (over <= -half)
            return 0.0;
        if (over >= half)
            return (over - half) * slope + half * slope;
        return slope * (over + half) * (over + half) / (2.0 * std::max(kneeDb_, kEps));
    }

    double targetGr(double levelDb) const
    {
        const Model& m = model_;
        const double over = levelDb - thresholdDb_;
        if (m.curveCount <= 0)
            return softKneeGr(over);
        const double refDenom = std::max(1.0 - 1.0 / std::max(m.ratioRef, 1.001), 1.0e-6);
        const double scale = (1.0 - 1.0 / std::max(ratio_, 1.001)) / refDenom;
        const double curvePart = interp(over, m.curveX, m.curveY, m.curveCount, 0.0,
                                        m.curveY[m.curveCount - 1]) * scale;
        if (std::fabs(kneeDb_ - m.kneeRef) < 0.01)
            return std::max(0.0, curvePart);
        const double w = std::min(std::max(std::fabs(kneeDb_ - m.kneeRef) / std::max(m.kneeRef, 4.0), 0.0), 1.0);
        const double paramPart = softKneeGr(over);
        return std::max(0.0, curvePart * (1.0 - w) + paramPart * w);
    }

    double shape(double x) const
    {
        const Model& m = model_;
        if (m.outputStage == kStageTanh)
            return std::tanh(tanhDrive_ * x) / tanhNorm_;
        if (m.outputStage == kStageClip)
            return std::min(std::max(x, -clipLevel_), clipLevel_);
        if (m.outputStage == kStageTable && m.tableCount >= 2)
        {
            const double r = std::max(m.tableRange, kEps);
            const double u = std::min(std::max((x / r) * 0.5 + 0.5, 0.0), 1.0);
            const int n = m.tableCount;
            const double pos = u * static_cast<double>(n - 1);
            const int i = static_cast<int>(pos);
            if (i >= n - 1)
                return m.table[n - 1];
            const double f = pos - static_cast<double>(i);
            return m.table[i] * (1.0 - f) + m.table[i + 1] * f;
        }
        return x;
    }

    Model model_;
    bool modelLoaded_ = false;
    bool slowPathCompat_ = true;
    double sampleRate_ = 44100.0;
    int maxChannels_ = 2;

    // node parameters
    double inputGainDb_ = 0.0, thresholdDb_ = -20.0, ratio_ = 4.0, kneeDb_ = 0.0;
    double attackMs_ = 10.0, releaseMs_ = 100.0, makeupDb_ = 0.0, mix_ = 1.0;
    int stereoLink_ = kLinkMax, sidechainSource_ = kScInput;
    double hpfHz_ = 20.0, lpfHz_ = 20000.0;
    bool hpfSet_ = false, lpfSet_ = false;

    // derived
    double inputGain_ = 1.0, relScale_ = 1.0;
    double attackCoeff_ = 0.99, releaseCoeff_ = 0.999, relLinStep_ = 0.0;
    double relFastCoeff_ = 0.99, relSlowCoeff_ = 0.999, relMemCoeff_ = 0.999;
    double fastFraction_ = 0.5, autoDepth_ = 0.0, autoCurve_ = 1.0;
    double rmsAlpha_ = 0.99, peakRelease_ = 0.99, holdSamples_ = 0.0;
    double tanhDrive_ = 1.0, tanhNorm_ = 1.0, clipLevel_ = 1.0;
    bool dualMode_ = false, autoMode_ = false;
    int activeFilters_ = 0;

    ChannelState ch_[kMaxChannels];
    float blockMinGain_ = 1.0f;
    float lastGrDb_ = 0.0f;
};

} // namespace runtime
} // namespace complens
