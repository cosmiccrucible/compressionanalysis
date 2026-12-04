// CompLensCore.h - portable runtime compressor core for CompLens models.
//
// C++17, no JUCE, no allocation after construction, ASCII only.
// Loads a CompLens model from a flat float array (format version 5, or the older
// versions 4 / 3 / 2 / 1; written by complens/node_format.py) and reproduces complens/model.py
// UniversalCompressor.process() / _process_fast().
//
// Revision 9 (version 5), Analogue Stereo: per-channel component-tolerance offsets of nine
// terms (format::AnalogTerm), L = channel 0, R = channel 1, used only while the runtime switch
// (setAnalogStereo, node parameter "Analogue Stereo", default = the model's flag) is on, the
// model holds offsets and the call has two or more channels (channels 2.. and mono use none).
// With the switch off, or without offsets, the code path and the output are unchanged.
//  * detector_scale scales rms_window_ms and detector_release_ms of the channel's detector;
//  * threshold_db (dB) is added to the channel's level in dB after the link and the hysteresis,
//    before the gain computer;
//  * attack_scale scales every attack-type time (Attack knob time, opto charge times),
//    release_scale every release-type time (release, taus, fast / slow, memory, hold, opto
//    release) and divides the linear rates; the channel's coefficients are built from them;
//  * gr_scale: the gain cell applies GR_c = gr_scale * GR (also in the GR distortion, the auto
//    makeup and the signal the feedback detector sees); the reported GR is GR_c;
//  * gain_db (dB) is added to the output gain, gr_dist_scale multiplies k2 and k3, drive_scale
//    multiplies the tanh output drive, hyst_scale multiplies hysteresis_db.
//
// Revision 8 (version 4):
//  * Hysteresis: a play (backlash) operator of width h = hysteresis_db (dB) on the detector
//    level in dB, per channel, after the stereo link and before the gain computer:
//    lvl_eff = min(max(lvl_eff, lvl_db - h/2), lvl_db + h/2), initialised to the first
//    sample's level. h = 0 leaves the code path unchanged.
//  * GR distortion: in the gain cell, with v = g * x (gain-reduced signal before makeup, mix
//    and output stage) and G the current GR in dB (>= 0): c2 = k2[0]*G + k2[1]*G^2,
//    c3 = k3[0]*G + k3[1]*G^2, d = c2*v^2 + c3*v^3; d passes a one-pole DC blocker at
//    gr_dist_dc_hz and the cell output is v + d. Runtime toggle setGrDistortion() (node
//    parameter "GR Distortion"), default = the model's gr_dist_enabled. Off or all
//    coefficients 0 = unchanged output. The feedback detector observes v (without d).
//  * Stereo link (setStereoLink, node parameter "Stereo Link"): 0 max, 1 mean, 2 sum,
//    3 independent. The generated SNEX / C++ headers use 0 max, 1 mean, 2 independent, 3 sum.
//
// Release: single / program / dual / legacy auto, and the opto forms (K parallel branches
// combined by sum or max, with the dose, level-attack, hist, histmid, creep and lin
// variants). A version 3 model holds up to 3 release behaviours (fixed / auto / opto
// blocks); setReleaseBehaviour(index) switches between them at run time. At a switch the
// new behaviour's state is initialised from the current GR so its output GR equals the
// current GR (no gain step), then it follows its own law. State mapping per target form
// (mirrors complens/model.py map_release_state):
//   single / program / lin : gr = g, hold = 0 (the linear release has no state of its own)
//   dual                   : fast = g * f, slow = g * (1 - f), f = fast fraction, hold = 0
//   legacy auto            : fast = slow = memory follower = g, hold = 0
//   opto sum / max         : if the old behaviour is opto with the same variant structure
//                            (branch count and which of dose / level / hist / histmid /
//                            creep / lin are on) the branch states (they carry the dose,
//                            history and creep state) are kept and scaled uniformly so the
//                            new combiner gives g; otherwise sum: y_i = g * w_i / sum(w),
//                            max: y_i = g * w_i / max(w)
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
constexpr int kVersion = 5;
constexpr int kVersion4 = 4;
constexpr int kVersion3 = 3;
constexpr int kVersion2 = 2;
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

// Version 3: behaviour section [count, default index, 3 x block] after the version 2 array.
// The block layout mirrors BLOCK_FIELDS in complens/node_format.py.
constexpr int kMaxBehaviours = 3;
constexpr int kMaxOptoBranches = 4;
enum BlockField
{
    kBName = 0,      // 0 fixed, 1 auto, 2 opto
    kBMeasured,
    kBAttackMs,      // resolved attack of the behaviour (the encoder never writes 0; 0 = top-level attack)
    kBReleaseMode,   // 0 single, 1 program, 2 dual, 3 auto, 4 opto
    kBReleaseMs,
    kBReleaseLinDbS,
    kBReleaseFastMs,
    kBReleaseSlowMs,
    kBReleaseFastFraction,
    kBReleaseMemoryMs,
    kBReleaseAutoDepth,
    kBReleaseAutoCurve,
    kBHoldMs,
    kBTauCount,
    kBTaus,                                   // kTauPoints x (grDb, tauMs)
    kBOptoK = kBTaus + 2 * kTauPoints,
    kBOptoWeights,                            // kMaxOptoBranches values
    kBOptoCharge = kBOptoWeights + kMaxOptoBranches,
    kBOptoRelease = kBOptoCharge + kMaxOptoBranches,
    kBOptoDoseK = kBOptoRelease + kMaxOptoBranches,
    kBOptoLevelK,
    kBOptoHistK,
    kBOptoHistMid,
    kBOptoCreep,
    kBOptoCombine,   // 0 sum, 1 max
    kBOptoLinDbS,
    kBlockSize
};
constexpr int kBehaviourOffset = kLength;
constexpr int kLengthV3 = kBehaviourOffset + 2 + kMaxBehaviours * kBlockSize; // 537, version 3
// Version 4: Revision 8 block [count, hysteresis_db, gr_dist_enabled, k2[0], k2[1], k3[0], k3[1],
// dc_hz] after the version 3 array (mirrors GRD_FIELDS in complens/node_format.py).
constexpr int kGrdOffset = kLengthV3;
constexpr int kGrdCount = 7;
constexpr int kLengthV4 = kGrdOffset + 1 + kGrdCount;                        // 545, version 4
// Version 5: Revision 9 block [count, enabled, tolerance, seed, 9 x L, 9 x R] after the version 4
// block (mirrors ANALOG_TERMS in complens/model.py and the block in complens/node_format.py).
enum AnalogTerm
{
    kAThreshold = 0,   // dB, added to the level in dB
    kAGrScale,         // factor on the GR
    kAGain,            // dB, added to the output gain
    kAAttack,          // factor on the attack-type times
    kARelease,         // factor on the release-type times
    kADetector,        // factor on the detector times
    kAGrDist,          // factor on k2 and k3
    kADrive,           // factor on the tanh output drive
    kAHyst,            // factor on hysteresis_db
    kAnalogTerms
};
constexpr int kAnalogOffset = kLengthV4;
constexpr int kAnalogCount = 3 + 2 * kAnalogTerms;                           // 21
constexpr int kLengthV5 = kAnalogOffset + 1 + kAnalogCount;                  // 567, version 5
} // namespace format

// Enum values stored in the model array.
enum Topology { kFeedforward = 0, kFeedback = 1 };
enum Detector { kPeak = 0, kRms = 1 };
enum StereoLink { kLinkMax = 0, kLinkMean = 1, kLinkSum = 2, kLinkIndependent = 3 };
enum ReleaseMode { kReleaseSingle = 0, kReleaseProgram = 1, kReleaseDual = 2, kReleaseAuto = 3,
                   kReleaseOpto = 4 };
enum BehaviourName { kBehaviourFixed = 0, kBehaviourAuto = 1, kBehaviourOpto = 2 };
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

// The release-related fields of one behaviour (a version 3 block, or the top-level fields
// of a version 1 / 2 model).
struct ReleaseSpec
{
    int mode = kReleaseSingle;
    double attackMs = 10.0;
    double releaseMs = 100.0;
    double linDbS = 0.0;
    double fastMs = 0.0;
    double slowMs = 0.0;
    double fastFraction = 0.5;
    double memoryMs = 0.0;
    double autoDepth = 0.0;
    double autoCurve = 1.0;
    double holdMs = 0.0;
    int tauCount = 0;
    double tauX[format::kTauPoints] = {};
    double tauY[format::kTauPoints] = {};
    // opto
    int optoK = 0;
    double optoW[format::kMaxOptoBranches] = {};
    double optoCharge[format::kMaxOptoBranches] = {};
    double optoRelease[format::kMaxOptoBranches] = {};
    double optoDoseK = 0.0;
    double optoLevelK = 0.0;
    double optoHistK = 0.0;
    bool optoHistMid = false;
    double optoCreep = 0.0;
    bool optoMax = false;
    double optoLinDbS = 0.0;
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

    // Release behaviours (version 3). behaviourCount 0 = the top-level release fields above
    // are the only behaviour. The blocks are in display order (measured first).
    int behaviourCount = 0;
    int behaviourDefault = 0;
    int behaviourName[format::kMaxBehaviours] = {};
    bool behaviourMeasured[format::kMaxBehaviours] = {};
    ReleaseSpec behaviours[format::kMaxBehaviours];

    // Revision 8 (version 4; 0 / off for older versions).
    double hysteresisDb = 0.0;
    bool grDistEnabled = false;
    double grDistK2[2] = {};
    double grDistK3[2] = {};
    double grDistDcHz = 5.0;

    // Revision 9 (version 5; absent for older versions). analog[0] = L, analog[1] = R; the
    // neutral values are 0 (dB terms) and 1 (factors).
    bool analogPresent = false;
    bool analogEnabled = false;
    double analogTolerance = 0.0;
    double analogSeed = 0.0;
    double analog[2][format::kAnalogTerms] = {
        { 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 },
        { 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 } };
};

// Decodes one version 3 behaviour block (see format::BlockField). False on bad flags,
// enums, counts or negative values (the same rules as complens/node_format.py decode).
inline bool decodeBlock(const float* b, int& nameId, bool& measured, ReleaseSpec& r, double topAttackMs)
{
    using namespace format;
    auto isInt = [](float v, int lo, int hi) {
        return v >= static_cast<float>(lo) && v <= static_cast<float>(hi) && v == std::floor(v);
    };
    if (!isInt(b[kBName], 0, 2) || !isInt(b[kBMeasured], 0, 1) || !isInt(b[kBOptoHistMid], 0, 1)
        || !isInt(b[kBOptoCombine], 0, 1) || !isInt(b[kBReleaseMode], 0, 4)
        || !isInt(b[kBTauCount], 0, kTauPoints) || !isInt(b[kBOptoK], 0, kMaxOptoBranches))
        return false;
    const int fields[] = { kBAttackMs, kBReleaseLinDbS, kBReleaseMs, kBHoldMs, kBOptoDoseK,
                           kBOptoLevelK, kBOptoHistK, kBOptoCreep, kBOptoLinDbS };
    for (int f : fields)
        if (!(b[f] >= 0.0f))
            return false;
    ReleaseSpec s;
    s.mode = static_cast<int>(b[kBReleaseMode]);
    s.optoK = static_cast<int>(b[kBOptoK]);
    if (s.mode == kReleaseOpto)
    {
        if (s.optoK < 1)
            return false;
        if (s.optoK < 2 && (b[kBOptoDoseK] > 0.0f || b[kBOptoHistK] > 0.0f || b[kBOptoHistMid] > 0.0f
                            || b[kBOptoLinDbS] > 0.0f))
            return false;
    }
    s.attackMs = b[kBAttackMs] > 0.0f ? static_cast<double>(b[kBAttackMs]) : topAttackMs;
    s.releaseMs = b[kBReleaseMs];
    s.linDbS = b[kBReleaseLinDbS];
    s.fastMs = b[kBReleaseFastMs];
    s.slowMs = b[kBReleaseSlowMs];
    s.fastFraction = b[kBReleaseFastFraction];
    s.memoryMs = b[kBReleaseMemoryMs];
    s.autoDepth = b[kBReleaseAutoDepth];
    s.autoCurve = b[kBReleaseAutoCurve];
    s.holdMs = b[kBHoldMs];
    s.tauCount = static_cast<int>(b[kBTauCount]);
    for (int i = 0; i < s.tauCount; ++i)
    {
        s.tauX[i] = b[kBTaus + 2 * i];
        s.tauY[i] = b[kBTaus + 2 * i + 1];
    }
    for (int i = 0; i < s.optoK; ++i)
    {
        s.optoW[i] = b[kBOptoWeights + i];
        s.optoCharge[i] = b[kBOptoCharge + i];
        s.optoRelease[i] = b[kBOptoRelease + i];
    }
    s.optoDoseK = b[kBOptoDoseK];
    s.optoLevelK = b[kBOptoLevelK];
    s.optoHistK = b[kBOptoHistK];
    s.optoHistMid = b[kBOptoHistMid] > 0.5f;
    s.optoCreep = b[kBOptoCreep];
    s.optoMax = b[kBOptoCombine] > 0.5f;
    s.optoLinDbS = b[kBOptoLinDbS];
    nameId = static_cast<int>(b[kBName]);
    measured = b[kBMeasured] > 0.5f;
    r = s;
    return true;
}

// Validate and decode a version 1 (335), 2 (337), 3 (537), 4 (545) or 5 (567) array. Returns
// false (out untouched) on a wrong magic, unknown version, a declared length that does
// not belong to the version, a short array, bad counts/enums, a bad extension
// block (extCount < 1, negative or non-finite release_lin_db_s), a bad behaviour section,
// a bad revision 8 block (count < 7, negative hysteresis or DC frequency, enabled flag not
// 0 / 1), a bad revision 9 block (count < 21, enabled flag not 0 / 1, negative tolerance, a seed
// that is not a non-negative integer, a factor <= 0) or a non-finite value. Trailing floats
// beyond the declared length are ignored.
inline bool decodeModel(const float* d, int n, Model& out)
{
    using namespace format;
    if (d == nullptr || n < kHeader)
        return false;
    if (d[0] != kMagic)
        return false;
    int length;
    if (d[1] == static_cast<float>(kVersion))
        length = kLengthV5;
    else if (d[1] == static_cast<float>(kVersion4))
        length = kLengthV4;
    else if (d[1] == static_cast<float>(kVersion3))
        length = kLengthV3;
    else if (d[1] == static_cast<float>(kVersion2))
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
        || !isInt(s[kReleaseMode], 0, length >= kLengthV3 ? 4 : 3) || !isInt(s[kKneeShape], 0, 2)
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
    if (length >= kLength)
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

    if (length >= kLengthV3)
    {
        const float cnt = d[kBehaviourOffset];
        const float def = d[kBehaviourOffset + 1];
        if (!isInt(cnt, 0, kMaxBehaviours))
            return false;
        const int count = static_cast<int>(cnt);
        if (!isInt(def, 0, count > 0 ? count - 1 : 0))
            return false;
        if (count == 0 && m.releaseMode == kReleaseOpto)
            return false;
        bool seen[3] = { false, false, false };
        for (int b = 0; b < count; ++b)
        {
            int nameId = 0;
            bool measured = false;
            if (!decodeBlock(d + kBehaviourOffset + 2 + b * kBlockSize, nameId, measured,
                             m.behaviours[b], m.attackMs)
                || seen[nameId])
                return false;
            seen[nameId] = true;
            m.behaviourName[b] = nameId;
            m.behaviourMeasured[b] = measured;
        }
        m.behaviourCount = count;
        m.behaviourDefault = static_cast<int>(def);
    }

    if (length >= kLengthV4)
    {
        const float* g = d + kGrdOffset;
        if (!(g[0] >= static_cast<float>(kGrdCount)) || g[0] != std::floor(g[0]))
            return false;
        if (!(g[1] >= 0.0f) || !isInt(g[2], 0, 1) || !(g[7] >= 0.0f))
            return false;
        m.hysteresisDb = g[1];
        m.grDistEnabled = g[2] > 0.5f;
        m.grDistK2[0] = g[3];
        m.grDistK2[1] = g[4];
        m.grDistK3[0] = g[5];
        m.grDistK3[1] = g[6];
        m.grDistDcHz = g[7];
    }

    if (length == kLengthV5)
    {
        const float* a = d + kAnalogOffset;
        if (!(a[0] >= static_cast<float>(kAnalogCount)) || a[0] != std::floor(a[0]))
            return false;
        if (!isInt(a[1], 0, 1) || !(a[2] >= 0.0f) || !(a[3] >= 0.0f) || a[3] != std::floor(a[3]))
            return false;
        for (int side = 0; side < 2; ++side)
            for (int t = 0; t < kAnalogTerms; ++t)
            {
                const float v = a[4 + side * kAnalogTerms + t];
                if (t != kAThreshold && t != kAGain && !(v > 0.0f))
                    return false;
                m.analog[side][t] = v;
            }
        m.analogPresent = true;
        m.analogEnabled = a[1] > 0.5f;
        m.analogTolerance = a[2];
        m.analogSeed = a[3];
    }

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
        behaviour_ = m.behaviourCount > 0 ? m.behaviourDefault : 0;
        selectSpec();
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
        setGrDistortion(m.grDistEnabled);
        analogOn_ = m.analogEnabled;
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

    // ---- release behaviours (version 3 models) ----------------------------

    // Number of release behaviours of the model (0 = one fixed behaviour, no switch).
    int getReleaseBehaviourCount() const { return model_.behaviourCount; }
    // Index of the active behaviour (0 when the model has none).
    int getReleaseBehaviour() const { return behaviour_; }
    // BehaviourName (fixed / auto / opto) and measured flag of behaviour i, in display order.
    int getReleaseBehaviourName(int i) const
    {
        return (i >= 0 && i < model_.behaviourCount) ? model_.behaviourName[i] : -1;
    }
    bool isReleaseBehaviourMeasured(int i) const
    {
        return i >= 0 && i < model_.behaviourCount && model_.behaviourMeasured[i];
    }

    // Switches the release behaviour by index (clamped; ignored for a model without
    // behaviours). The new behaviour's state is initialised from the current GR so its
    // output GR equals the current GR (no gain step); see the state mapping at the top of
    // this file. Detector, sidechain filter and feedback states are untouched. Like the
    // other setters this must not run concurrently with process().
    void setReleaseBehaviour(int index)
    {
        const int count = model_.behaviourCount;
        if (!modelLoaded_ || count <= 0)
            return;
        index = std::min(std::max(index, 0), count - 1);
        if (index == behaviour_)
            return;
        const ReleaseSpec old = rs_;
        behaviour_ = index;
        selectSpec();
        updateTimeCoefficients();
        for (auto& c : ch_)
            mapReleaseState(c, old, rs_);
    }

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
    // Node enum: 0 max, 1 mean, 2 sum, 3 independent.
    void setStereoLink(int v) { stereoLink_ = std::min(std::max(v, 0), 3); }
    // GR distortion toggle (node parameter "GR Distortion"). A change clears the DC tracker
    // state of every channel, so a toggle leaves no stale offset. Like the other setters this
    // must not run concurrently with process().
    void setGrDistortion(bool on)
    {
        if (on != grDistOn_)
        {
            grDistOn_ = on;
            for (auto& c : ch_)
                c.gdLp = 0.0;
        }
    }
    bool getGrDistortion() const { return grDistOn_; }
    // Analogue Stereo switch (node parameter "Analogue Stereo"; version 5 models, default = the
    // model's flag). On: channels 0 / 1 use the offsets L / R of the model (see the top of this
    // file). A change rebuilds the per-channel coefficients; the channel states carry over.
    // Like the other setters this must not run concurrently with process().
    void setAnalogStereo(bool on)
    {
        if (on != analogOn_)
        {
            analogOn_ = on;
            if (modelLoaded_)
                updateTimeCoefficients();
        }
    }
    bool getAnalogStereo() const { return analogOn_; }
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
        const int nsc = external ? numSidechainChannels : 0;
        const int nfilt = activeFilters_;

        const double frac = fastFraction_;
        const double autoDepth = autoDepth_;
        const double autoCurve = autoCurve_;
        const double ig = inputGain_;
        const double mix = mix_;
        const double makeupDb = makeupDb_ + m.outputGainDb;
        const double autoMakeup = m.autoMakeup;
        const bool stage = m.outputStage != kStageNone;
        const double hystDb = m.hysteresisDb;
        const bool gd = grDistOn_ && (m.grDistK2[0] != 0.0 || m.grDistK2[1] != 0.0
                                      || m.grDistK3[0] != 0.0 || m.grDistK3[1] != 0.0);
        const double gdAlpha = (m.grDistDcHz > 0.0)
                                   ? -std::expm1(-2.0 * kPi * m.grDistDcHz / sampleRate_) : 0.0;

        // Per-channel coefficient sets and Analogue Stereo terms. Without the variant every
        // channel uses the shared set and the neutral terms (0 dB, factor 1), so the arithmetic
        // is the unchanged one.
        const bool an = analogOn_ && m.analogPresent && nc >= 2;
        const TimeCoef* tcs[kMaxChannels];
        double thr[kMaxChannels], grs[kMaxChannels], gainDb[kMaxChannels], halfH[kMaxChannels];
        double k2a[kMaxChannels], k2b[kMaxChannels], k3a[kMaxChannels], k3b[kMaxChannels];
        double ge[kMaxChannels];
        for (int c = 0; c < nc; ++c)
        {
            const bool use = an && c < 2;
            const double* t = use ? m.analog[c] : nullptr;
            tcs[c] = use ? &tcAn_[c] : &tc_;
            thr[c] = use ? t[format::kAThreshold] : 0.0;
            grs[c] = use ? t[format::kAGrScale] : 1.0;
            gainDb[c] = use ? t[format::kAGain] : 0.0;
            const double gds = use ? t[format::kAGrDist] : 1.0;
            const double hs = use ? t[format::kAHyst] : 1.0;
            halfH[c] = 0.5 * (hystDb * hs);
            k2a[c] = m.grDistK2[0] * gds;
            k2b[c] = m.grDistK2[1] * gds;
            k3a[c] = m.grDistK3[0] * gds;
            k3b[c] = m.grDistK3[1] * gds;
            ge[c] = ch_[c].gr * grs[c];
        }

        float blockMin = 1.0f;
        float lastGr = 0.0f;

        for (int i = 0; i < numSamples; ++i)
        {
            double dry[kMaxChannels];
            double det[kMaxChannels];
            for (int c = 0; c < nc; ++c)
            {
                ChannelState& cs = ch_[c];
                const TimeCoef& tc = *tcs[c];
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
                    cs.rms = tc.rmsAlpha * cs.rms + (1.0 - tc.rmsAlpha) * src * src;
                    det[c] = std::sqrt(std::max(cs.rms, 0.0));
                }
                else
                {
                    const double v = std::fabs(src);
                    if (v >= cs.peak)
                        cs.peak = v;
                    else
                        cs.peak = tc.peakRelease * cs.peak + (1.0 - tc.peakRelease) * v;
                    det[c] = cs.peak;
                }
            }

            // Level in dB per channel after the link (the threshold offset is added after the
            // hysteresis, in the gain computer call).
            double tgt[kMaxChannels];
            double lvl[kMaxChannels];
            if (independent)
            {
                for (int c = 0; c < nc; ++c)
                    lvl[c] = levelToDb(det[c]);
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
                const double ldb = levelToDb(level);
                for (int c = 0; c < nc; ++c)
                    lvl[c] = ldb;
            }
            if (hystDb > 0.0)
            {
                // Play operator on the detector level in dB, per channel, after the link.
                for (int c = 0; c < nc; ++c)
                {
                    ChannelState& cs = ch_[c];
                    if (!cs.hystInit)
                    {
                        cs.hyst = lvl[c];
                        cs.hystInit = true;
                    }
                    else
                        cs.hyst = std::min(std::max(cs.hyst, lvl[c] - halfH[c]), lvl[c] + halfH[c]);
                    tgt[c] = targetGr(cs.hyst + thr[c]);
                }
            }
            else if (independent)
            {
                for (int c = 0; c < nc; ++c)
                    tgt[c] = targetGr(lvl[c] + thr[c]);
            }
            else
            {
                // linked: one gain computer evaluation unless the channels' thresholds differ
                const double t0 = targetGr(lvl[0] + thr[0]);
                for (int c = 0; c < nc; ++c)
                    tgt[c] = (thr[c] == thr[0]) ? t0 : targetGr(lvl[c] + thr[c]);
            }

            for (int c = 0; c < nc; ++c)
            {
                ChannelState& cs = ch_[c];
                const TimeCoef& tc = *tcs[c];
                const double attack = tc.attack;
                const double oneMinusAttack = 1.0 - attack;
                const double t = tgt[c];
                if (optoMode_)
                {
                    cs.gr = optoStep(cs.oy, t, tc);
                }
                else if (autoMode_)
                {
                    if (t > cs.gr)
                    {
                        cs.grFast = attack * cs.grFast + oneMinusAttack * t;
                        cs.grSlow = attack * cs.grSlow + oneMinusAttack * t;
                        cs.hold = tc.holdSamples;
                    }
                    else if (cs.hold > 0.0)
                        cs.hold -= 1.0;
                    else
                    {
                        cs.grFast = tc.relFast * cs.grFast + (1.0 - tc.relFast) * t;
                        cs.grSlow = tc.relSlow * cs.grSlow + (1.0 - tc.relSlow) * t;
                    }
                    if (cs.gr >= cs.memory)
                        cs.memory = cs.gr;
                    else
                        cs.memory = tc.relMem * cs.memory + (1.0 - tc.relMem) * cs.gr;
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
                        cs.hold = tc.holdSamples;
                    }
                    else if (cs.hold > 0.0)
                        cs.hold -= 1.0;
                    else
                    {
                        cs.grFast = tc.relFast * cs.grFast + (1.0 - tc.relFast) * (t * frac);
                        cs.grSlow = tc.relSlow * cs.grSlow + (1.0 - tc.relSlow) * (t * (1.0 - frac));
                    }
                    cs.gr = cs.grFast + cs.grSlow;
                }
                else
                {
                    if (t > cs.gr)
                    {
                        cs.gr = attack * cs.gr + oneMinusAttack * t;
                        cs.hold = tc.holdSamples;
                    }
                    else if (cs.hold > 0.0)
                        cs.hold -= 1.0;
                    else
                    {
                        double rc = tc.release;
                        if (useProgram_)
                            rc = std::exp(-1.0 / std::max(releaseTauMs(cs.gr, tc) * 0.001 * sampleRate_, 1.0));
                        cs.gr = rc * cs.gr + (1.0 - rc) * t;
                        if (tc.relLinStep > 0.0)
                        {
                            cs.gr -= tc.relLinStep;
                            if (cs.gr < t)
                                cs.gr = t;
                        }
                    }
                }

                // gain cell: it applies GR_c = gr_scale * GR
                const double gec = cs.gr * grs[c];
                ge[c] = gec;
                const double gc = std::exp(-gec * kDbToNeper);
                const double makeupC = makeupDb + gainDb[c];
                double y;
                if (gd)
                {
                    // GR distortion: v = gain-reduced signal, d = c2 v^2 + c3 v^3 through the
                    // DC blocker (a one-pole tracker that is subtracted), cell output v + d.
                    const double gg = gec > 0.0 ? gec : 0.0;
                    const double v = dry[c] * gc;
                    const double dd = (k2a[c] * gg + k2b[c] * gg * gg) * v * v
                                      + (k3a[c] * gg + k3b[c] * gg * gg) * v * v * v;
                    cs.gdLp += gdAlpha * (dd - cs.gdLp);
                    if (std::fabs(cs.gdLp) < 1.0e-30)
                        cs.gdLp = 0.0;          // no denormals after long silence
                    y = (v + (dd - cs.gdLp)) * std::exp((makeupC + autoMakeup * gec) * kDbToNeper);
                }
                else
                {
                    const double g = std::exp((-gec + makeupC + autoMakeup * gec) * kDbToNeper);
                    y = dry[c] * g;
                }
                if (stage)
                    y = shape(y, tc);
                io[c][i] = static_cast<float>(dry[c] * (1.0 - mix) + y * mix);
                cs.fb = dry[c] * gc;
                if (static_cast<float>(gc) < blockMin)
                    blockMin = static_cast<float>(gc);
                if (grDbInterleaved != nullptr)
                    grDbInterleaved[static_cast<std::size_t>(i) * static_cast<std::size_t>(nc) + static_cast<std::size_t>(c)]
                        = static_cast<float>(gec);
            }
            if (i == numSamples - 1)
            {
                double acc = 0.0;
                for (int c = 0; c < nc; ++c)
                    acc += ge[c];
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
    static constexpr double kOptoDoseRefDb = 10.0;   // OPTO_DOSE_REF_DB in complens/model.py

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
        double hyst = 0.0;                          // play operator state (dB)
        bool hystInit = false;
        double gdLp = 0.0;                          // GR distortion DC tracker
        double oy[format::kMaxOptoBranches] = {};   // opto branch states
        void reset()
        {
            for (auto& f : filter)
                f.reset();
            rms = peak = gr = grFast = grSlow = memory = hold = fb = 0.0;
            hyst = gdLp = 0.0;
            hystInit = false;
            for (auto& y : oy)
                y = 0.0;
        }
    };

    void updateAll()
    {
        updateTimeCoefficients();
        updateGain();
        updateFilters();
    }

    void updateGain() { inputGain_ = dbToGain(inputGainDb_); }

    // The active release behaviour: a block of a version 3 model, else the top-level fields.
    // For a version 3 model the top-level release fields (release_ms, attack_ms) are those of
    // the default behaviour and serve as the reference of the Release / Attack knobs.
    void selectSpec()
    {
        const Model& m = model_;
        if (m.behaviourCount > 0)
        {
            rs_ = m.behaviours[std::min(std::max(behaviour_, 0), m.behaviourCount - 1)];
        }
        else
        {
            ReleaseSpec s;
            s.mode = std::min(m.releaseMode, static_cast<int>(kReleaseAuto));
            s.attackMs = m.attackMs;
            s.releaseMs = m.releaseMs;
            s.linDbS = m.releaseLinDbS;
            s.fastMs = m.releaseFastMs;
            s.slowMs = m.releaseSlowMs;
            s.fastFraction = m.releaseFastFraction;
            s.memoryMs = m.releaseMemoryMs;
            s.autoDepth = m.releaseAutoDepth;
            s.autoCurve = m.releaseAutoCurve;
            s.holdMs = m.holdMs;
            s.tauCount = m.tauCount;
            for (int i = 0; i < m.tauCount; ++i)
            {
                s.tauX[i] = m.tauX[i];
                s.tauY[i] = m.tauY[i];
            }
            rs_ = s;
        }
    }

    // Time-dependent coefficients of one channel: the shared set (scales 1) or the set of one
    // channel of the Analogue Stereo variant (the scales of that channel).
    struct TimeCoef
    {
        double attack = 0.99, release = 0.999, relLinStep = 0.0;
        double relFast = 0.99, relSlow = 0.999, relMem = 0.999;
        double rmsAlpha = 0.99, peakRelease = 0.99, holdSamples = 0.0;
        double relScale = 1.0;                      // release knob scale * release_scale (program taus)
        double tanhDrive = 1.0, tanhNorm = 1.0;
        // opto
        int oK = 0;
        double oW[format::kMaxOptoBranches] = {}, oAc[format::kMaxOptoBranches] = {},
               oAr[format::kMaxOptoBranches] = {};
        double oTr0 = 1.0, oWref = 1.0, oDose = 0.0, oLin = 0.0, oTa = 1.0, oLevelK = 0.0,
               oHistK = 0.0, oCreep = 0.0;
        bool oMax = false, oExt = false, oHistMid = false;
    };

    // Builds a coefficient set from the active release behaviour. aS / rS / dS scale the attack-,
    // release- and detector-type times (analog_scale terms), dr the output drive; all 1 = the
    // shared set (x * 1.0 is exact, so that set is the unscaled arithmetic).
    void computeTimeCoef(TimeCoef& out, double aS, double rS, double dS, double dr) const
    {
        const Model& m = model_;
        const ReleaseSpec& r = rs_;
        const double rsc = relScale_ * rS;
        out.relScale = rsc;
        out.attack = coeffFor(attackMs_ * attackScale_ * aS);
        // A behaviour of a version 3 model uses its own release time stretched by the Release knob.
        out.release = coeffFor((m.behaviourCount > 0 ? r.releaseMs * relScale_ : releaseMs_) * rS);
        // Linear release rate per sample (dB). The Release knob stretches the
        // whole release in time: tau scales by relScale_, the rate by 1/relScale_.
        out.relLinStep = (r.linDbS > 0.0 && rsc > 0.0) ? r.linDbS / (sampleRate_ * rsc) : 0.0;
        out.relFast = coeffFor(r.fastMs * rsc);
        out.relSlow = coeffFor(r.slowMs * rsc);
        out.relMem = coeffFor(r.memoryMs * rS);
        out.rmsAlpha = coeffFor(m.rmsWindowMs * dS);
        out.peakRelease = coeffFor(m.detectorReleaseMs * dS);
        out.holdSamples = std::max(0.0, r.holdMs * rS * 0.001 * sampleRate_);
        const double d = std::max(m.outputDrive * dr, 1.0e-3);
        out.tanhDrive = d;
        out.tanhNorm = std::max(std::tanh(d), kEps);
        if (optoMode_)
            computeOpto(out, aS, rsc);
    }

    void updateTimeCoefficients()
    {
        const Model& m = model_;
        const ReleaseSpec& r = rs_;
        inputGain_ = dbToGain(inputGainDb_);
        relScale_ = m.releaseMs > 1.0e-9 ? releaseMs_ / m.releaseMs : 1.0;
        // A behaviour with its own attack scales the Attack knob by r.attackMs / model attack
        // (exactly 1 without an override).
        attackScale_ = m.attackMs > 1.0e-12 ? r.attackMs / m.attackMs : 1.0;
        fastFraction_ = std::min(std::max(r.fastFraction, 0.0), 1.0);
        autoDepth_ = std::min(std::max(r.autoDepth, 0.0), 1.0);
        autoCurve_ = std::max(0.05, r.autoCurve);
        const bool both = r.fastMs > 0.0 && r.slowMs > 0.0;
        dualMode_ = r.mode == kReleaseDual && both;
        autoMode_ = r.mode == kReleaseAuto && both;
        useProgram_ = r.mode == kReleaseProgram && r.tauCount > 0;
        optoMode_ = r.mode == kReleaseOpto && r.optoK >= 1;
        clipLevel_ = std::max(m.clipLevel, kEps);
        computeTimeCoef(tc_, 1.0, 1.0, 1.0, 1.0);
        if (analogOn_ && m.analogPresent)
            for (int c = 0; c < 2; ++c)
                computeTimeCoef(tcAn_[c], m.analog[c][format::kAAttack], m.analog[c][format::kARelease],
                                m.analog[c][format::kADetector], m.analog[c][format::kADrive]);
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

    double releaseTauMs(double grDb, const TimeCoef& tc) const
    {
        const ReleaseSpec& r = rs_;
        const int n = r.tauCount;
        return interp(grDb, r.tauX, r.tauY, n, r.tauY[0], r.tauY[n - 1]) * tc.relScale;
    }

    // ---- opto release (complens/model.py opto_coeffs / opto_ext / opto_step) ----

    // One-pole step fraction 1 - exp(-1 / max(ms * 0.001 * rate, 1)).
    double stepFraction(double ms) const
    {
        return -std::expm1(-1.0 / std::max(ms * 0.001 * sampleRate_, 1.0));
    }

    // Per-step coefficients of the active opto behaviour. The Release knob stretches the
    // release time constants (and divides the linear rate) by relScale_, the Attack knob the
    // branch-0 charge time constant; both are exactly 1 at the model defaults. ``aS`` scales the
    // attack-type times (branch-0 charge and the other charge times), ``rsc`` is the release
    // scale including the channel's release_scale.
    void computeOpto(TimeCoef& o, double aS, double rsc) const
    {
        const ReleaseSpec& r = rs_;
        const int k = r.optoK;
        const double atk = attackMs_ * attackScale_ * aS;
        for (int i = 0; i < k; ++i)
        {
            o.oW[i] = r.optoW[i];
            o.oAc[i] = stepFraction(i == 0 ? atk : r.optoCharge[i] * aS);
            o.oAr[i] = stepFraction(r.optoRelease[i] * rsc);
        }
        o.oK = k;
        o.oTr0 = std::max(r.optoRelease[0] * rsc * 0.001 * sampleRate_, 1.0);
        o.oWref = std::max(r.optoW[k - 1] * kOptoDoseRefDb, 1.0e-6);
        o.oDose = r.optoDoseK;
        o.oMax = r.optoMax;
        o.oLin = (r.optoLinDbS > 0.0 && rsc > 0.0) ? r.optoLinDbS / (sampleRate_ * rsc) : 0.0;
        o.oExt = r.optoLevelK > 0.0 || r.optoHistK > 0.0 || r.optoHistMid || r.optoCreep > 0.0;
        o.oTa = std::max(atk * 0.001 * sampleRate_, 1.0);
        o.oLevelK = r.optoLevelK;
        o.oHistK = r.optoHistK;
        o.oHistMid = r.optoHistMid;
        o.oCreep = r.optoCreep;
    }

    // One sample of the opto recursion: updates y[0..K), returns GR in dB.
    double optoStep(double* y, double tgt, const TimeCoef& tc) const
    {
        const int n = tc.oK;
        double ar0;
        if (tc.oDose > 0.0)
            ar0 = -std::expm1(-1.0 / (tc.oTr0 * (1.0 + tc.oDose * y[n - 1] / tc.oWref)));
        else
            ar0 = tc.oAr[0];
        double total = 0.0;
        if (!tc.oExt)
        {
            for (int i = 0; i < n; ++i)
            {
                const double t = tc.oW[i] * tgt;
                double yi = y[i];
                if (t > yi)
                    yi += (t - yi) * tc.oAc[i];
                else
                {
                    yi += (t - yi) * (i == 0 ? ar0 : tc.oAr[i]);
                    if (tc.oLin > 0.0 && i == n - 1)
                        yi = std::max(yi - tc.oLin, t);
                }
                y[i] = yi;
                total = tc.oMax ? std::max(total, yi) : total + yi;
            }
            return total;
        }
        const double hf = tc.oHistK > 0.0 ? 1.0 + tc.oHistK * (y[n - 1] / tc.oWref) : 1.0;
        for (int i = 0; i < n; ++i)
        {
            double t = tc.oW[i] * tgt;
            if (i == n - 1 && tc.oCreep > 0.0)
                t *= 1.0 + tc.oCreep;
            double yi = y[i];
            if (t > yi)
            {
                double a;
                if (i == 0)
                {
                    double f = hf;
                    if (tc.oLevelK > 0.0)
                        f *= 1.0 + tc.oLevelK * (t - yi) / kOptoDoseRefDb;
                    a = f == 1.0 ? tc.oAc[0] : -std::expm1(-f / tc.oTa);
                }
                else if (tc.oHistMid && i < n - 1 && hf != 1.0)
                    a = -std::expm1(std::log1p(-tc.oAc[i]) * hf);
                else
                    a = tc.oAc[i];
                yi += (t - yi) * a;
            }
            else
            {
                yi += (t - yi) * (i == 0 ? ar0 : tc.oAr[i]);
                if (tc.oLin > 0.0 && i == n - 1)
                    yi = std::max(yi - tc.oLin, t);
            }
            y[i] = yi;
            total = tc.oMax ? std::max(total, yi) : total + yi;
        }
        return total;
    }

    // ---- release behaviour switch (complens/model.py map_release_state) ----

    enum Form { kFormSingle = 0, kFormDual, kFormAuto, kFormOptoSum, kFormOptoMax };

    static int formOf(const ReleaseSpec& r)
    {
        if (r.mode == kReleaseOpto && r.optoK >= 1)
            return r.optoMax ? kFormOptoMax : kFormOptoSum;
        if (r.mode == kReleaseDual && r.fastMs > 0.0 && r.slowMs > 0.0)
            return kFormDual;
        if (r.mode == kReleaseAuto && r.fastMs > 0.0 && r.slowMs > 0.0)
            return kFormAuto;
        return kFormSingle;
    }

    static bool sameOptoStructure(const ReleaseSpec& a, const ReleaseSpec& b)
    {
        return a.optoK == b.optoK && (a.optoDoseK > 0.0) == (b.optoDoseK > 0.0)
               && (a.optoHistK > 0.0) == (b.optoHistK > 0.0) && a.optoHistMid == b.optoHistMid
               && (a.optoCreep > 0.0) == (b.optoCreep > 0.0)
               && (a.optoLevelK > 0.0) == (b.optoLevelK > 0.0)
               && (a.optoLinDbS > 0.0) == (b.optoLinDbS > 0.0);
    }

    // Initialises the state of behaviour `n` so its output GR equals the current GR of `c`.
    static void mapReleaseState(ChannelState& c, const ReleaseSpec& o, const ReleaseSpec& n)
    {
        const double g = c.gr;
        const int form = formOf(n);
        c.hold = 0.0;
        c.grFast = c.grSlow = c.memory = 0.0;
        if (form == kFormSingle)
        {
            for (auto& y : c.oy)
                y = 0.0;
            return;
        }
        if (form == kFormDual)
        {
            const double f = std::min(std::max(n.fastFraction, 0.0), 1.0);
            c.grFast = g * f;
            c.grSlow = g * (1.0 - f);
            for (auto& y : c.oy)
                y = 0.0;
            return;
        }
        if (form == kFormAuto)
        {
            c.grFast = c.grSlow = c.memory = g;
            for (auto& y : c.oy)
                y = 0.0;
            return;
        }
        const bool useMax = form == kFormOptoMax;
        const int k = n.optoK;
        if (formOf(o) >= kFormOptoSum && sameOptoStructure(o, n))
        {
            double cur = 0.0;
            for (int i = 0; i < k; ++i)
                cur = useMax ? std::max(cur, c.oy[i]) : cur + c.oy[i];
            if (cur > 1.0e-12)
            {
                const double s = g / cur;
                for (int i = 0; i < k; ++i)
                    c.oy[i] *= s;
                return;
            }
        }
        double ref = 0.0;
        for (int i = 0; i < k; ++i)
            ref = useMax ? std::max(ref, n.optoW[i]) : ref + n.optoW[i];
        for (int i = 0; i < format::kMaxOptoBranches; ++i)
            c.oy[i] = 0.0;
        for (int i = 0; i < k; ++i)
            c.oy[i] = ref > 1.0e-12 ? g * n.optoW[i] / ref : (useMax ? g : g / static_cast<double>(k));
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

    double shape(double x, const TimeCoef& tc) const
    {
        const Model& m = model_;
        if (m.outputStage == kStageTanh)
            return std::tanh(tc.tanhDrive * x) / tc.tanhNorm;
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
    bool grDistOn_ = false;
    bool analogOn_ = false;
    double hpfHz_ = 20.0, lpfHz_ = 20000.0;
    bool hpfSet_ = false, lpfSet_ = false;

    // derived
    double inputGain_ = 1.0, relScale_ = 1.0;
    double fastFraction_ = 0.5, autoDepth_ = 0.0, autoCurve_ = 1.0;
    double clipLevel_ = 1.0;
    bool dualMode_ = false, autoMode_ = false, useProgram_ = false, optoMode_ = false;
    double attackScale_ = 1.0;

    // active release behaviour; coefficient sets: shared (tc_) and, while Analogue Stereo
    // renders, channel L / R (tcAn_)
    int behaviour_ = 0;
    ReleaseSpec rs_;
    TimeCoef tc_;
    TimeCoef tcAn_[2];
    int activeFilters_ = 0;

    ChannelState ch_[kMaxChannels];
    float blockMinGain_ = 1.0f;
    float lastGrDb_ = 0.0f;
};

} // namespace runtime
} // namespace complens
