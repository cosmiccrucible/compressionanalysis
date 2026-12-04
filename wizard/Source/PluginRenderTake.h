#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_audio_formats/juce_audio_formats.h>
#include "HostedPlugin.h"
#include <atomic>
#include <vector>

// Offline render of one mono take through a hosted plugin. No GUI dependency.
//
// All calls are made from ONE thread (the message thread). The render is driven
// in small chunks (processChunk) from a Timer, so the plugin editor (also on the
// message thread) and processBlock never run concurrently and the UI stays
// responsive. The plugin latency is NOT compensated: the alignment markers
// measure it.
class PluginRenderTake
{
public:
    enum class State { Idle, Running, Finished, Aborted, Error };
    static constexpr int kBlock = 512;

    ~PluginRenderTake() { release(); }

    // 1 (default): channel 0 of the WAV is the signal and one channel is recorded. 2 (the stereo
    // link take): channels 0 and 1 are played and recorded; the plugin must give a stereo main bus.
    void setChannels (int n) noexcept { channels = n >= 2 ? 2 : 1; }
    int getChannels() const noexcept  { return channels; }

    // The first setChannels() channels of a WAV become the signal. Returns false + error.
    bool loadWav (const juce::File& wav, juce::String& error);
    void setSignal (std::vector<float> samples, double sampleRate, std::vector<float> samples2 = {});

    // Prepares the plugin (HostedPlugin::prepare negotiates mono, else stereo with the mono
    // signal on both inputs), allocates the record buffer (signal + tail) and starts.
    // outputChannel is the plugin output recorded.
    bool prepare (wizard::HostedPlugin& proc, double tailSeconds, int outputChannel, juce::String& error);

    // Render up to maxBlocks blocks or until maxMs elapsed (at least one block).
    void processChunk (int maxBlocks, double maxMs);
    void cancel() noexcept { cancelFlag.store (true); }
    // releaseResources + setNonRealtime(false); idempotent.
    void release();

    State getState() const noexcept              { return state.load(); }
    double getSampleRate() const noexcept        { return rate; }
    juce::int64 getPosition() const noexcept     { return position.load(); }
    juce::int64 getTotalSamples() const noexcept { return (juce::int64) recording.size(); }
    float getMaxPeak() const noexcept            { return peakMax.load(); }
    int getNonFiniteCount() const noexcept       { return nonFinite.load(); }
    int getInputChannelsUsed() const noexcept    { return inputsUsed; }
    int getReportedLatency() const noexcept      { return reportedLatency; }
    juce::String getErrorText() const            { return errorText; }
    const std::vector<float>& getRecording() const noexcept { return recording; }   // channel 0

    // Write the 32-bit float WAV (mono, or 2 channels for the stereo take) to <wav>.tmp, then replaceFileIn. On a failed
    // write the tmp is deleted and the old file stays; on a failed replace the tmp
    // is KEPT. 'message' says what happened.
    bool saveTo (const juce::File& wav, juce::String& message) const;

private:
    bool writeWav (const juce::File& wav, juce::String& error) const;

    wizard::HostedPlugin* proc = nullptr;
    bool prepared = false;
    std::vector<float> signal, recording, signal2, recording2;   // *2: right channel (channels == 2)
    int channels = 1;
    double rate = 0.0;
    int outCh = 0, inputsUsed = 1, reportedLatency = 0;
    juce::AudioBuffer<float> buffer;
    std::atomic<State> state { State::Idle };
    std::atomic<bool> cancelFlag { false };
    std::atomic<juce::int64> position { 0 };
    std::atomic<float> peakMax { 0.0f };
    std::atomic<int> nonFinite { 0 };
    juce::String errorText;
};
