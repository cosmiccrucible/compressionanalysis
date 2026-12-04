#pragma once

#include <juce_audio_devices/juce_audio_devices.h>
#include <juce_audio_formats/juce_audio_formats.h>
#include <atomic>
#include <vector>

// Sample-locked play + record of one mono take. No GUI dependency.
//
// Playback (one channel of a WAV, held in memory) and the record buffer share
// one index that advances inside the same callback, so the recording is
// aligned to the playback except for the device round-trip latency (which the
// engine measures from the alignment markers). The callback does not allocate
// or lock; progress, peak and state are atomics.
class DuplexTake : public juce::AudioIODeviceCallback
{
public:
    enum class State { Idle, Running, Finished, Aborted };

    // 1 (default) or 2 (the stereo link take: channels 0 and 1 of the WAV are played on two outputs
    // and recorded from two inputs). Set before loadWav().
    void setChannels (int n) noexcept { channels = n >= 2 ? 2 : 1; }

    // Load the first setChannels() channels of a WAV into the playback buffer. Returns false + error.
    bool loadWav (const juce::File& wav, juce::String& error);

    // Take ownership of an in-memory playback signal (used by the self-test).
    void setPlayback (std::vector<float> samples, double sampleRate, std::vector<float> samples2 = {});

    // Allocate the record buffer (playback length + tail). Channel indices are
    // positions in the device's ACTIVE channel arrays.
    void prepare (int outputChannelIndex, int inputChannelIndex, double tailSeconds = 2.0,
                  int outputChannelIndex2 = -1, int inputChannelIndex2 = -1);

    void start();   // callback begins copying on the next block
    void abort();   // stop; the recording is not usable

    State getState() const noexcept          { return state.load(); }
    double getSampleRate() const noexcept    { return playbackRate; }
    juce::int64 getPosition() const noexcept { return position.load(); }
    juce::int64 getTotalSamples() const noexcept { return (juce::int64) recording.size(); }
    juce::int64 getPlaybackSamples() const noexcept { return (juce::int64) playback.size(); }

    // Peak of the input since the last call (linear), and since start.
    float takePeakSinceLastCall() noexcept   { return peakRecent.exchange (0.0f); }
    float getMaxPeak() const noexcept        { return peakMax.load(); }

    void setXRuns (int n) noexcept           { xruns.store (n); }
    int getXRuns() const noexcept            { return xruns.load(); }

    // 32-bit float WAV (mono, or 2 channels) of the whole record buffer.
    bool writeRecording (const juce::File& wav, juce::String& error) const;
    const std::vector<float>& getRecording() const noexcept { return recording; }

    // The device callback. processBlock() is public so a test can drive it.
    void processBlock (const float* const* in, int numIn, float* const* out, int numOut, int numSamples) noexcept;

    void audioDeviceIOCallbackWithContext (const float* const* in, int numIn,
                                           float* const* out, int numOut, int numSamples,
                                           const juce::AudioIODeviceCallbackContext&) override;
    void audioDeviceAboutToStart (juce::AudioIODevice* device) override;
    void audioDeviceStopped() override { restarts.fetch_add (1); }
    int getRestartCount() const noexcept { return restarts.load(); }

    double deviceSampleRate() const noexcept { return deviceRate.load(); }

private:
    std::vector<float> playback, recording, playback2, recording2;   // *2: right channel (channels == 2)
    int channels = 1, outIdx2 = -1, inIdx2 = -1;
    double playbackRate = 0.0;
    int outIdx = 0, inIdx = 0;
    std::atomic<State> state { State::Idle };
    std::atomic<juce::int64> position { 0 };
    std::atomic<float> peakRecent { 0.0f }, peakMax { 0.0f };
    std::atomic<int> xruns { 0 };
    std::atomic<double> deviceRate { 0.0 };
    std::atomic<int> restarts { 0 };
};
