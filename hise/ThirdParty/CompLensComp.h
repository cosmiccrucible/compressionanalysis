// CompLensComp.h - scriptnode third-party node: CompLens runtime compressor.
//
// Wraps complens::runtime::Compressor (src/CompLensCore.h). The model is a flat
// float array (CompLens node format version 5, 567 floats; versions 4, 545 floats, 3, 537 floats, 2, 337
// floats, and 1, 335 floats, are still accepted) that lives in the node's SliderPack; load a
// *.node.json into it with hise/Scripts/complens_loader.js.
//
// Data slots (declare them in the node editor / network):
//   SliderPack 0    the model (567 floats; 545 for a version 4 model, 537 for version 3, 337 for version 2, 335 for version 1)
//   DisplayBuffer 0 gain-reduction meter: linear block minimum gain, 1.0 = none
//                   (designer meterData entry "Gain reduction - slot N")
//
// Channels: audio is processed on channels 0 and 1 (mono if the network has 1
// channel). With SC Source = External and at least 3 channels, channel 2 (and
// channel 3 if present) is the sidechain key; 3 channels = mono key on channel 2.
// All channels above 1 pass through unmodified.
//
// Modulation output: the block minimum gain (0..1, 1.0 = no reduction), normalised.
//
// Parameters (indices fixed, names are used by the loader script):
//   0 Input  1 Threshold  2 Ratio  3 Knee  4 Attack  5 Release  6 Makeup
//   7 Mix  8 Stereo Link  9 SC Source  10 SC HPF  11 SC LPF  12 Bypass  13 Release Type
//   14 GR Distortion  15 Analogue Stereo
//
// Stereo Link (node order, differs from the generated SNEX / C++ headers): 0 Max, 1 Mean, 2 Sum,
// 3 Independent. Default = the model's link.
//
// GR Distortion (version 4 models, 0 Off / 1 On): the gain-reduction distortion of the model
// (see CompLensCore.h). Default = the model's gr_dist_enabled; a model without the distortion
// ignores it. Hysteresis (hysteresis_db of a version 4 model) is baked, it has no control.
//
// Analogue Stereo (version 5 models, 0 Off / 1 On): the per-channel component-tolerance variant of
// the model (see CompLensCore.h): channel 0 (L) and channel 1 (R) get slightly different
// threshold, gain, GR scale, attack / release / detector times, GR distortion, drive and
// hysteresis, from the offsets stored in the model. Default = the model's analog_stereo flag
// (off); a model without offsets ignores it, and with the switch off the output is unchanged.
// It acts on 2-channel (or wider) streams only; mono and channels beyond 2 use no offsets.
//
// Release Type (version 3 models) selects the release behaviour: the index into the
// behaviour blocks of the model, in display order (measured behaviours first; the
// *.node.json "release" entry lists the names). The new behaviour starts at the current gain
// reduction (no gain step). A model with fewer blocks ignores the higher values. The Release
// knob (ms) stays the release time of the model's default behaviour: it scales the release
// time constants of every behaviour by Release / (model Release).
//
// Pinned copy: place this file and src/CompLensCore.h in
// <Project>/DspNetworks/ThirdParty/ (src/ keeps its sub folder).

#pragma once

#include <JuceHeader.h>
#include <array>
#include <cmath>
#include <cstring>
#include "src/CompLensCore.h"

namespace project
{
using namespace juce;
using namespace hise;
using namespace scriptnode;

template <int NV> struct CompLensComp : public data::base
{
    SNEX_NODE(CompLensComp);

    struct MetadataClass
    {
        SN_NODE_ID("CompLensComp");
    };

    static constexpr bool isModNode() { return true; };
    static constexpr bool isPolyphonic() { return false; };
    static constexpr bool hasTail() { return false; };
    static constexpr bool isSuspendedOnSilence() { return false; };
    // getFixChannelAmount() is deliberately not defined: the node needs a variable
    // channel count (2 audio + optional 2 sidechain). OpaqueNode then stores -1
    // (OpaqueNode.h 167-170) and no fixed compile channel amount is imposed.

    static constexpr int NumTables = 0;
    static constexpr int NumSliderPacks = 1;   // 0 = model
    static constexpr int NumAudioFiles = 0;
    static constexpr int NumFilters = 0;
    static constexpr int NumDisplayBuffers = 1; // 0 = gain reduction meter

    // The modulation output is the gain itself (0..1), so it is normalised.
    static constexpr bool isNormalisedModulation() { return true; };

    // Longest supported format (version 5). The actual length is taken from the
    // pack header (declared length 335, 337, 537, 545 or 567); trailing sliders are ignored.
    static constexpr int kModelLength = complens::runtime::format::kLengthV5;    // 567
    static constexpr int kModelLengthV4 = complens::runtime::format::kLengthV4;  // 545
    static constexpr int kModelLengthV3 = complens::runtime::format::kLengthV3;  // 537
    static constexpr int kModelLengthV2 = complens::runtime::format::kLength;    // 337
    static constexpr int kModelLengthV1 = complens::runtime::format::kLengthV1;  // 335

    enum Parameters
    {
        Input = 0,
        Threshold,
        Ratio,
        Knee,
        Attack,
        Release,
        Makeup,
        Mix,
        StereoLink,
        SCSource,
        SCHpf,
        SCLpf,
        Bypass,
        ReleaseType,
        GRDistortion,
        AnalogueStereo,
        NumParameters
    };

    // The meter writer. A member (not a base) because data::base keeps a single
    // externalData: the node's own base holds the model SliderPack, so that
    // DataTryReadLock(this) locks the model data.
    struct MeterOut : public data::display_buffer_base<true>
    {
    };

    CompLensComp()
    {
        // The Input knob scales the audio with an external sidechain too.
        core.setPythonSlowPathCompat(false);

        for (int i = 0; i < (int)NumParameters; ++i)
        {
            paramValues[(size_t)i] = getDefault(i);
            paramSet[(size_t)i] = false;
        }

        modValue.setModValue(1.0);
        modValue.changed = false;
    }

    // ---- external data ------------------------------------------------------

    // Routing rules (manual 12, 2b): a compiled network can forward every data
    // object of the network, so filter by d.dataType and by the per-type index.
    // data::base::setExternalData is called only for the SliderPack: base stores
    // one externalData, and DataTryReadLock(this) must lock the model data, not
    // the meter ring buffer. The meter is a display_buffer_base<true> member that
    // handles its own buffer and lock.
    void setExternalData(const ExternalData& d, int index)
    {
        // Teardown clear ({}, -1): release both.
        if (d.dataType == ExternalData::DataType::numDataTypes)
        {
            data::base::setExternalData(d, index);
            meter.setExternalData(d, -1);
            return;
        }

        if (d.dataType == ExternalData::DataType::SliderPack)
        {
            if (index == 0)
                data::base::setExternalData(d, index);
            return;
        }

        if (d.dataType == ExternalData::DataType::DisplayBuffer)
        {
            if (index == 0)
                meter.setExternalData(d, index);
            return;
        }
    }

    // ---- lifecycle ----------------------------------------------------------

    void prepare(PrepareSpecs ps)
    {
        meter.prepare(ps);
        core.prepare(ps.sampleRate, jlimit(1, 2, ps.numChannels));
        modValue.setModValue(1.0);
        frameCounter = 0;
    }

    void reset()
    {
        core.reset();
        modValue.setModValue(1.0);
    }

    // Required even for an effect node: OpaqueNode::create and wrap::fix bind
    // handleHiseEvent unconditionally (OpaqueNode.h 138, prototypes.h 254).
    void handleHiseEvent(HiseEvent&) {}

    // ---- processing ---------------------------------------------------------

    template <typename T> void process(T& data)
    {
        const int numSamples = data.getNumSamples();
        const int numChannels = data.getNumChannels();

        updateModelFromPack();

        if (numSamples <= 0 || numChannels <= 0)
            return;

        runCore(data.getRawChannelPointers(), numChannels, numSamples);
    }

    // Frame processing runs the same code on a 1-sample block (manual 12 step 8).
    // It is slow (a meter write per frame); prefer block processing. The model
    // check is throttled to every 256 frames.
    template <typename T> void processFrame(T& data)
    {
        const int n = jmin((int)data.size(), (int)kMaxFrameChannels);

        if (n <= 0)
            return;

        if ((frameCounter++ & 255) == 0)
            updateModelFromPack();

        float* ch[kMaxFrameChannels];

        for (int i = 0; i < n; ++i)
            ch[i] = &data[i];

        runCore(ch, n, 1);
    }

    // ---- modulation output --------------------------------------------------

    bool handleModulation(double& value)
    {
        return modValue.getChangedValue(value);
    }

    // ---- parameters ---------------------------------------------------------

    template <int P> void setParameter(double v)
    {
        static_assert(P >= 0 && P < (int)NumParameters, "parameter index");
        paramValues[(size_t)P] = v;
        paramSet[(size_t)P] = true;
        applyParameter(P, v);
    }

    void createParameters(ParameterDataList& data)
    {
        {
            parameter::data p("Input", { -24.0, 24.0 });
            registerCallback<Input>(p);
            p.setDefaultValue(getDefault(Input));
            data.add(std::move(p));
        }
        {
            parameter::data p("Threshold", { -60.0, 0.0 });
            registerCallback<Threshold>(p);
            p.setDefaultValue(getDefault(Threshold));
            data.add(std::move(p));
        }
        {
            parameter::data p("Ratio", { 1.0, 40.0 });
            registerCallback<Ratio>(p);
            p.setSkewForCentre(4.0);
            p.setDefaultValue(getDefault(Ratio));
            data.add(std::move(p));
        }
        {
            parameter::data p("Knee", { 0.0, 36.0 });
            registerCallback<Knee>(p);
            p.setDefaultValue(getDefault(Knee));
            data.add(std::move(p));
        }
        {
            parameter::data p("Attack", { 0.01, 500.0 });
            registerCallback<Attack>(p);
            p.setSkewForCentre(10.0);
            p.setDefaultValue(getDefault(Attack));
            data.add(std::move(p));
        }
        {
            // 1 ms .. 1000 s. The range reaches 1e6 ms so fitted linear-dominant
            // models (single release, tau ~72 s) are representable; centre 300 ms
            // keeps the usual 10 .. 2000 ms region usable.
            parameter::data p("Release", { 1.0, 1000000.0 });
            registerCallback<Release>(p);
            p.setSkewForCentre(300.0);
            p.setDefaultValue(getDefault(Release));
            data.add(std::move(p));
        }
        {
            parameter::data p("Makeup", { -36.0, 36.0 });
            registerCallback<Makeup>(p);
            p.setDefaultValue(getDefault(Makeup));
            data.add(std::move(p));
        }
        {
            parameter::data p("Mix", { 0.0, 1.0 });
            registerCallback<Mix>(p);
            p.setDefaultValue(getDefault(Mix));
            data.add(std::move(p));
        }
        {
            parameter::data p("Stereo Link");
            registerCallback<StereoLink>(p);
            p.setParameterValueNames({ "Max", "Mean", "Sum", "Independent" });
            p.setDefaultValue(getDefault(StereoLink));
            data.add(std::move(p));
        }
        {
            parameter::data p("SC Source");
            registerCallback<SCSource>(p);
            p.setParameterValueNames({ "Input", "External" });
            p.setDefaultValue(getDefault(SCSource));
            data.add(std::move(p));
        }
        {
            parameter::data p("SC HPF", { 20.0, 2000.0 });
            registerCallback<SCHpf>(p);
            p.setSkewForCentre(150.0);
            p.setDefaultValue(getDefault(SCHpf));
            data.add(std::move(p));
        }
        {
            parameter::data p("SC LPF", { 200.0, 20000.0 });
            registerCallback<SCLpf>(p);
            p.setSkewForCentre(3000.0);
            p.setDefaultValue(getDefault(SCLpf));
            data.add(std::move(p));
        }
        {
            parameter::data p("Bypass");
            registerCallback<Bypass>(p);
            p.setParameterValueNames({ "Off", "On" });
            p.setDefaultValue(getDefault(Bypass));
            data.add(std::move(p));
        }
        {
            // Release behaviour of a version 3 model (index into its blocks, measured first).
            parameter::data p("Release Type");
            registerCallback<ReleaseType>(p);
            p.setParameterValueNames({ "Release 1", "Release 2", "Release 3" });
            p.setDefaultValue(getDefault(ReleaseType));
            data.add(std::move(p));
        }
        {
            // Gain-reduction distortion of a version 4 model (default: the model's setting).
            parameter::data p("GR Distortion");
            registerCallback<GRDistortion>(p);
            p.setParameterValueNames({ "Off", "On" });
            p.setDefaultValue(getDefault(GRDistortion));
            data.add(std::move(p));
        }
        {
            // Analogue Stereo of a version 5 model (default: the model's setting).
            parameter::data p("Analogue Stereo");
            registerCallback<AnalogueStereo>(p);
            p.setParameterValueNames({ "Off", "On" });
            p.setDefaultValue(getDefault(AnalogueStereo));
            data.add(std::move(p));
        }
    }

private:
    static constexpr int kMaxFrameChannels = 16;

    static double getDefault(int p)
    {
        switch (p)
        {
            case Input:      return 0.0;
            case Threshold:  return -20.0;
            case Ratio:      return 4.0;
            case Knee:       return 0.0;
            case Attack:     return 10.0;
            case Release:    return 100.0;
            case Makeup:     return 0.0;
            case Mix:        return 1.0;
            case StereoLink: return 0.0;
            case SCSource:   return 0.0;
            case SCHpf:      return 20.0;
            case SCLpf:      return 20000.0;
            case Bypass:     return 0.0;
            case ReleaseType: return 0.0;
            case GRDistortion: return 0.0;
            case AnalogueStereo: return 0.0;
            default:         return 0.0;
        }
    }

    void applyParameter(int p, double v)
    {
        switch (p)
        {
            case Input:      core.setInputGainDb((float)v); break;
            case Threshold:  core.setThresholdDb((float)v); break;
            case Ratio:      core.setRatio((float)v); break;
            case Knee:       core.setKneeDb((float)v); break;
            case Attack:     core.setAttackMs((float)v); break;
            case Release:    core.setReleaseMs((float)v); break;
            case Makeup:     core.setMakeupDb((float)v); break;
            case Mix:        core.setMix((float)v); break;
            case StereoLink: core.setStereoLink((int)std::lround(v)); break;
            // Node enum Input / External -> core enum. "Input" keeps the
            // model's own detector source (input, or output for a feedback
            // style model); only "External" switches to the key channels.
            case SCSource:
            {
                const int own = core.getModel().sidechainSource;
                core.setSidechainSource(v > 0.5 ? 2 : (own == 1 ? 1 : 0));
                break;
            }
            case SCHpf:      core.setSidechainHPF((float)v); break;
            case SCLpf:      core.setSidechainLPF((float)v); break;
            case Bypass:     bypassed = v > 0.5; break;
            case ReleaseType: core.setReleaseBehaviour((int)std::lround(v)); break;
            case GRDistortion: core.setGrDistortion(v > 0.5); break;
            case AnalogueStereo: core.setAnalogStereo(v > 0.5); break;
            default: break;
        }
    }

    // Audio thread. Compares the SliderPack with the last decoded copy; on a
    // change decodes it. loadModel() returns every parameter to the model default,
    // so the last value of every parameter that was set is applied again (the
    // result does not depend on whether the pack or the knobs were restored
    // first). A failed decode keeps the current model and is not retried until
    // the pack content changes again. No allocation: fixed-size std::array copy.
    void updateModelFromPack()
    {
        // No pack connected: nothing to read (also avoids DataTryReadLock's
        // dummy-lock path).
        if (this->externalData.obj == nullptr)
            return;

        auto lock = DataTryReadLock(this);

        if (!lock)
            return; // writer active: keep the current model

        if (this->externalData.dataType != ExternalData::DataType::SliderPack
            || this->externalData.data == nullptr
            || this->externalData.numSamples < kModelLengthV1)
            return;

        const float* src = static_cast<const float*>(this->externalData.data);

        // Received length from the header: 335 (version 1), 337 (version 2), 537
        // (version 3), 545 (version 4) or 567 (version 5). Anything else is not a model; the core would
        // reject it too.
        int len = 0;

        if (src[2] == static_cast<float>(kModelLengthV1))
            len = kModelLengthV1;
        else if (src[2] == static_cast<float>(kModelLengthV2))
            len = kModelLengthV2;
        else if (src[2] == static_cast<float>(kModelLengthV3))
            len = kModelLengthV3;
        else if (src[2] == static_cast<float>(kModelLengthV4))
            len = kModelLengthV4;
        else if (src[2] == static_cast<float>(kModelLength))
            len = kModelLength;

        if (len == 0 || (int)this->externalData.numSamples < len)
            return;

        const size_t bytes = sizeof(float) * (size_t)len;

        if (len == lastModelLen && std::memcmp(src, lastModelData.data(), bytes) == 0)
        {
            hasPending = false;
            return;
        }

        // Debounce: the script writes the pack under a read lock, so one block
        // can see a half-written model. Load only content that is unchanged
        // across two consecutive checks (same length and same bytes).
        if (!hasPending || pendingModelLen != len
            || std::memcmp(src, pendingModelData.data(), bytes) != 0)
        {
            std::memcpy(pendingModelData.data(), src, bytes);
            pendingModelLen = len;
            hasPending = true;
            return;
        }

        hasPending = false;
        std::memcpy(lastModelData.data(), pendingModelData.data(), bytes);
        lastModelLen = len;

        if (core.loadModel(lastModelData.data(), len))
        {
            for (int i = 0; i < (int)NumParameters; ++i)
                if (paramSet[(size_t)i])
                    applyParameter(i, paramValues[(size_t)i]);

            core.reset();
            modValue.setModValue(1.0);
        }
    }

    void runCore(float** ch, int numChannels, int numSamples)
    {
        if (bypassed)
        {
            publishGain(1.0f, numSamples);
            return;
        }

        // Audio on channels 0/1; channels 2/3 are the sidechain key (read only).
        const int numAudio = numChannels >= 2 ? 2 : 1;
        const float* sc[2] = { nullptr, nullptr };
        int numSc = 0;

        if (numChannels >= 3)
        {
            sc[0] = ch[2];
            sc[1] = numChannels >= 4 ? ch[3] : ch[2];
            numSc = numChannels >= 4 ? 2 : 1;
        }

        // The core only uses the key if its sidechain source is External.
        core.process(ch, numAudio, numSc > 0 ? sc : nullptr, numSc, numSamples);

        publishGain(core.getBlockMinGain(), numSamples);
    }

    void publishGain(float minGain, int numSamples)
    {
        if (!(minGain >= 0.0f)) // also rejects NaN
            minGain = 1.0f;

        meter.updateBuffer((double)minGain, numSamples);
        modValue.setModValueIfChanged((double)minGain);
    }

    complens::runtime::Compressor core;
    MeterOut meter;
    snex::ModValue modValue;

    std::array<float, (size_t)complens::runtime::format::kLengthV5> lastModelData = {};
    std::array<float, (size_t)complens::runtime::format::kLengthV5> pendingModelData = {};
    int lastModelLen = 0;
    int pendingModelLen = 0;
    bool hasPending = false;
    std::array<double, (size_t)NumParameters> paramValues = {};
    std::array<bool, (size_t)NumParameters> paramSet = {};

    bool bypassed = false;
    unsigned int frameCounter = 0;
};

} // namespace project
