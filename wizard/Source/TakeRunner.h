#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include <functional>
#include <vector>
#include "PluginRenderTake.h"
#include "PluginHost.h"

// Plays a probe WAV into a source and records the answer into a WAV: a hardware duplex
// take (TakePanel in Pages.cpp) or an offline plugin render (PluginRenderRunner).
// All calls and callbacks are on the message thread.
class TakeRunner
{
public:
    enum class Result { Ok, Aborted, Error };
    using DoneFn = std::function<void (Result, int xruns, const juce::String& message)>;

    virtual ~TakeRunner() = default;
    // 1 (default) or 2: the stereo link take plays and records two channels. Set before begin().
    virtual void setChannels (int n) { channels = n >= 2 ? 2 : 1; }
    int getChannels() const noexcept { return channels; }
    // Returns false and sets error if nothing was started (done is then NOT called).
    virtual bool begin (const juce::File& playWav, const juce::File& recordWav, double tailSeconds,
                        DoneFn done, juce::String& error) = 0;
    virtual void abort() = 0;
    virtual bool isRunning() const = 0;

protected:
    int channels = 1;
};

// Offline render through a HostedPlugin, in short timer chunks (the editor, also on the
// message thread, never runs concurrently with process()).
class PluginRenderRunner : public TakeRunner, private juce::Timer
{
public:
    PluginRenderRunner() = default;
    ~PluginRenderRunner() override { stopTimer(); render.release(); }

    // The plugin and its rate; the runner never owns the plugin. 'writeState' also writes
    // plugin_state.json next to each recorded.wav.
    void setPlugin (wizard::HostedPlugin* p, int rate, wizard::LogFn logFn, bool writeState = true)
    {
        plugin = p;
        sampleRate = rate;
        log = std::move (logFn);
        stateAlongside = writeState;
    }

    bool begin (const juce::File& playWav, const juce::File& recordWav, double tailSeconds,
                DoneFn done, juce::String& error) override;
    void abort() override { if (running) render.cancel(); }
    bool isRunning() const override { return running; }

    double progress() const;
    double elapsedSeconds() const;   // rendered audio seconds
    double totalSeconds() const;
    float peakDb() const;

private:
    void timerCallback() override;
    void finishRun (Result, const juce::String&);

    wizard::HostedPlugin* plugin = nullptr;
    int sampleRate = 48000;
    wizard::LogFn log;
    bool stateAlongside = true;
    PluginRenderTake render;
    std::vector<float> paramBefore;
    juce::File outFile;
    DoneFn onDone;
    bool running = false;
};
