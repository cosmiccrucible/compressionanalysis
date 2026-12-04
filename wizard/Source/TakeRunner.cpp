#include "TakeRunner.h"
#include <cmath>

bool PluginRenderRunner::begin (const juce::File& playWav, const juce::File& recordWav, double tailSeconds,
                                DoneFn done, juce::String& error)
{
    if (running)
    {
        error = "A render is already running.";
        return false;
    }
    if (plugin == nullptr)
    {
        error = "No plugin is loaded. Choose one on the Source page.";
        return false;
    }
    render.setChannels (channels);
    if (! render.loadWav (playWav, error))
        return false;
    if (std::abs ((double) sampleRate - render.getSampleRate()) > 0.5)
    {
        error = "Sample rate mismatch: the plugin sample rate is " + juce::String (sampleRate)
                + " Hz but " + playWav.getFileName() + " is " + juce::String (render.getSampleRate(), 0)
                + " Hz. Nothing was rendered.";
        return false;
    }
    if (! render.prepare (*plugin, tailSeconds, 0, error))
        return false;
    if (log)
        log ("Plugin render: " + plugin->getEntry().name + ", " + juce::String (render.getInputChannelsUsed())
             + " input channel(s) fed, " + juce::String (channels) + " recorded, reported latency " + juce::String (render.getReportedLatency())
             + " samples (not compensated), " + juce::String (sampleRate) + " Hz, " + playWav.getFileName());
    paramBefore = wizard::parameterValues (*plugin);
    outFile = recordWav;
    onDone = std::move (done);
    running = true;
    startTimerHz (30);
    return true;
}

double PluginRenderRunner::progress() const
{
    return juce::jlimit (0.0, 1.0, (double) render.getPosition() / (double) juce::jmax<juce::int64> (1, render.getTotalSamples()));
}

double PluginRenderRunner::elapsedSeconds() const { return render.getSampleRate() > 0 ? (double) render.getPosition() / render.getSampleRate() : 0.0; }
double PluginRenderRunner::totalSeconds() const { return render.getSampleRate() > 0 ? (double) render.getTotalSamples() / render.getSampleRate() : 0.0; }
float PluginRenderRunner::peakDb() const { return juce::Decibels::gainToDecibels (render.getMaxPeak(), -100.0f); }

void PluginRenderRunner::timerCallback()
{
    render.processChunk (50, 25.0);
    const auto st = render.getState();
    if (st == PluginRenderTake::State::Running)
        return;
    stopTimer();
    if (st == PluginRenderTake::State::Error)
    {
        finishRun (Result::Error, render.getErrorText() + " No recorded.wav written.");
        return;
    }
    if (st != PluginRenderTake::State::Finished)
    {
        finishRun (Result::Aborted, "render aborted; no recorded.wav written");
        return;
    }
    if (plugin != nullptr && log)
    {
        const auto after = wizard::parameterValues (*plugin);
        juce::StringArray changed;
        int changedCount = 0;
        const auto params = plugin->getParameters();
        for (size_t i = 0; i < after.size() && i < paramBefore.size(); ++i)
        {
            if (i < params.size() && ! params[i].automatable)
                continue;   // meters and other read-only parameters move by themselves
            if (std::abs (after[i] - paramBefore[i]) > 1.0e-6f)
            {
                ++changedCount;
                if (changed.size() < 5 && i < params.size())
                    changed.add (params[i].name);
            }
        }
        if (changedCount > 0)
            log ("WARNING: " + juce::String (changedCount) + " plugin parameter(s) changed during the render"
                 + (changed.isEmpty() ? juce::String() : " (e.g. " + changed.joinIntoString (", ") + ")")
                 + ". The take mixes settings; retake without touching the editor.");
    }
    if (render.getNonFiniteCount() > 0 && log)
        log ("WARNING: the plugin produced " + juce::String (render.getNonFiniteCount())
             + " non-finite samples (replaced by 0).");
    juce::String msg;
    if (! render.saveTo (outFile, msg))
    {
        finishRun (Result::Error, msg);
        return;
    }
    if (plugin != nullptr && stateAlongside)
    {
        juce::String serr;
        if (! wizard::writeStateJson (outFile.getSiblingFile ("plugin_state.json"), *plugin, serr) && log)
            log ("plugin_state.json not written: " + serr);
    }
    finishRun (Result::Ok, msg);
}

void PluginRenderRunner::finishRun (Result r, const juce::String& message)
{
    running = false;
    auto cb = std::move (onDone);
    onDone = nullptr;
    if (cb)
        cb (r, 0, message);
}
