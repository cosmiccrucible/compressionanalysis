#pragma once

// One interface for every hosted plugin format (VST3 via JUCE, CLAP via ClapHost).
// Rendering, role mapping, state and editor windows use only this interface.
// Threading: every method is called on the message thread only. Rendering is offline.

#include <juce_audio_basics/juce_audio_basics.h>
#include <juce_gui_basics/juce_gui_basics.h>
#include <memory>
#include <vector>

namespace wizard
{

struct PluginEntry
{
    juce::String format;      // "VST3" | "CLAP"
    juce::String name, vendor, version;
    juce::String path;        // file that is loaded (.vst3 inner binary or bundle, .clap file)
    juce::String identifier;  // format-unique id (VST3: PluginDescription::createIdentifierString,
                              // CLAP: "CLAP-" + clap_plugin_descriptor.id)
};

struct HostedParam
{
    int index = 0;            // position in getParameters(), stable for the instance lifetime
    juce::String id;          // format id as text (VST3 param id or CLAP clap_id)
    juce::String name;
    juce::String unit;        // label / unit text if the format gives one
    int numSteps = 0;         // 0 = continuous; otherwise number of discrete values
    bool automatable = true;
    bool isBypass = false;    // the format flags this as the bypass parameter
};

class HostedPlugin
{
public:
    virtual ~HostedPlugin() = default;

    virtual PluginEntry getEntry() const = 0;
    virtual int getDefaultNumInputs() const = 0;    // main bus, before negotiation
    virtual int getDefaultNumOutputs() const = 0;
    virtual int getLatencySamples() const = 0;

    // Offline processing. prepare() negotiates mono in/out if possible, else stereo
    // (the caller then feeds the same signal to both inputs). Returns false with err set
    // on failure and leaves the plugin inactive. After success getPreparedInputs/Outputs
    // give the negotiated counts.
    // For the stereo link take: ask prepare() to negotiate a stereo main bus first (VST3). CLAP
    // follows its port layout, so the default does nothing. Takes effect on the next prepare().
    virtual void setPreferStereo (bool) {}
    virtual bool prepare (double sampleRate, int maxBlockSize, juce::String& err) = 0;
    virtual int getPreparedInputs() const = 0;
    virtual int getPreparedOutputs() const = 0;
    // In-place: buffer has max(inputs, outputs) channels and numSamples <= maxBlockSize.
    virtual void process (juce::AudioBuffer<float>& buffer) = 0;
    virtual void release() = 0;                      // safe to call when not prepared

    // Parameters. Normalized values are 0..1. setParamNormalized works whether or not
    // the plugin is prepared; the value must be in effect for the next process() call
    // and must be readable back with getParamNormalized immediately.
    virtual std::vector<HostedParam> getParameters() const = 0;
    virtual float getParamNormalized (int index) const = 0;
    virtual void setParamNormalized (int index, float value) = 0;
    virtual juce::String getParamText (int index, float normalized) const = 0;

    // State (format's own chunk).
    virtual juce::MemoryBlock getState() = 0;
    virtual bool setState (const juce::MemoryBlock& data) = 0;

    // Editor. The returned component hosts the plugin GUI (or a generic editor if the
    // plugin has none) and sizes itself to the GUI; it must be destroyed before the plugin.
    virtual bool hasEditor() const = 0;
    virtual std::unique_ptr<juce::Component> createEditorComponent() = 0;
};

} // namespace wizard
