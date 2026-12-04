#include "PluginRenderTake.h"
#include <cmath>

bool PluginRenderTake::loadWav (const juce::File& wav, juce::String& error)
{
    juce::AudioFormatManager fm;
    fm.registerBasicFormats();
    std::unique_ptr<juce::AudioFormatReader> reader (fm.createReaderFor (wav));
    if (reader == nullptr)
    {
        error = "Cannot read WAV: " + wav.getFullPathName();
        return false;
    }
    const auto n = (int) reader->lengthInSamples;
    if (n <= 0)
    {
        error = "WAV is empty: " + wav.getFullPathName();
        return false;
    }
    const int want = channels >= 2 && reader->numChannels >= 2 ? 2 : 1;
    if (channels >= 2 && want < 2)
    {
        error = "The stereo take needs a 2-channel probe but " + wav.getFileName() + " has one channel.";
        return false;
    }
    juce::AudioBuffer<float> buf (want, n);
    if (! reader->read (&buf, 0, n, 0, true, want > 1))
    {
        error = "Failed reading WAV: " + wav.getFullPathName();
        return false;
    }
    std::vector<float> s ((size_t) n);
    std::copy (buf.getReadPointer (0), buf.getReadPointer (0) + n, s.begin());
    std::vector<float> s2;
    if (want == 2)
        s2.assign (buf.getReadPointer (1), buf.getReadPointer (1) + n);
    setSignal (std::move (s), reader->sampleRate, std::move (s2));
    return true;
}

void PluginRenderTake::setSignal (std::vector<float> samples, double sampleRate, std::vector<float> samples2)
{
    release();
    signal = std::move (samples);
    signal2 = std::move (samples2);
    rate = sampleRate;
    state.store (State::Idle);
}

bool PluginRenderTake::prepare (wizard::HostedPlugin& p, double tailSeconds, int outputChannel, juce::String& error)
{
    release();
    if (signal.empty() || rate <= 0.0)
    {
        error = "No signal to render.";
        return false;
    }
    // 'proc' is assigned only after every failure path has passed, so a failed prepare
    // never leaves a pointer that release() could dereference later.
    outCh = outputChannel;
    errorText.clear();
    cancelFlag.store (false);

    if (channels >= 2 && signal2.size() != signal.size())
    {
        error = "The stereo take needs a 2-channel signal.";
        return false;
    }
    p.setPreferStereo (channels >= 2);
    if (! p.prepare (rate, kBlock, error))
        return false;
    const int totalIn = p.getPreparedInputs();
    const int totalOut = p.getPreparedOutputs();
    if (totalOut <= 0 || outCh < 0 || outCh >= totalOut)
    {
        p.release();
        error = "The plugin has " + juce::String (totalOut) + " output channel(s); cannot record channel "
                + juce::String (outCh) + ".";
        return false;
    }
    if (channels >= 2 && (p.getPreparedInputs() < 2 || totalOut < 2))
    {
        p.release();
        error = "The stereo link take needs a plugin with a stereo main bus; this one gave "
                + juce::String (p.getPreparedInputs()) + " input / " + juce::String (totalOut) + " output channel(s).";
        return false;
    }
    inputsUsed = juce::jmax (0, totalIn);

    proc = &p;
    prepared = true;
    reportedLatency = p.getLatencySamples();
    buffer.setSize (juce::jmax (1, juce::jmax (totalIn, totalOut)), kBlock);

    const auto tail = (size_t) juce::jmax (0.0, tailSeconds * rate);
    recording.assign (signal.size() + tail, 0.0f);
    recording2.assign (channels >= 2 ? recording.size() : 0, 0.0f);
    position.store (0);
    peakMax.store (0.0f);
    nonFinite.store (0);
    state.store (State::Running);
    return true;
}

void PluginRenderTake::release()
{
    if (proc != nullptr && prepared)
        proc->release();
    prepared = false;
    proc = nullptr;
}

void PluginRenderTake::processChunk (int maxBlocks, double maxMs)
{
    if (state.load() != State::Running)
        return;
    if (cancelFlag.load())
    {
        state.store (State::Aborted);
        release();
        return;
    }
    const double t0 = juce::Time::getMillisecondCounterHiRes();
    const auto total = (juce::int64) recording.size();
    const auto sigLen = (juce::int64) signal.size();
    auto pos = position.load();

    try
    {
        for (int b = 0; b < maxBlocks && pos < total; ++b)
        {
            buffer.clear();
            for (int i = 0; i < kBlock; ++i)
            {
                const auto idx = pos + i;
                const float v = idx < sigLen ? signal[(size_t) idx] : 0.0f;
                for (int c = 0; c < inputsUsed; ++c)
                    buffer.setSample (c, i, c == 1 && channels >= 2 ? (idx < sigLen ? signal2[(size_t) idx] : 0.0f) : v);
            }
            proc->process (buffer);

            float pk = peakMax.load();
            for (int rc = 0; rc < channels; ++rc)
            {
                const float* o = buffer.getReadPointer (rc == 0 ? outCh : 1);
                auto& rec = rc == 0 ? recording : recording2;
                for (int i = 0; i < kBlock; ++i)
                {
                    const auto idx = pos + i;
                    if (idx >= total)
                        break;
                    float v = o[i];
                    if (! std::isfinite (v))
                    {
                        nonFinite.fetch_add (1);
                        v = 0.0f;
                    }
                    rec[(size_t) idx] = v;
                    pk = juce::jmax (pk, std::abs (v));
                }
            }
            peakMax.store (pk);
            pos = juce::jmin (pos + kBlock, total);
            position.store (pos);

            if (juce::Time::getMillisecondCounterHiRes() - t0 > maxMs)
                break;
        }
    }
    catch (...)
    {
        errorText = "The plugin threw an exception while processing.";
        state.store (State::Error);
        release();
        return;
    }

    if (pos >= total)
    {
        state.store (State::Finished);
        release();
    }
}

bool PluginRenderTake::writeWav (const juce::File& wav, juce::String& error) const
{
    wav.getParentDirectory().createDirectory();
    wav.deleteFile();
    std::unique_ptr<juce::FileOutputStream> stream (wav.createOutputStream());
    if (stream == nullptr)
    {
        error = "Cannot open for writing: " + wav.getFullPathName();
        return false;
    }
    juce::WavAudioFormat fmt;
    std::unique_ptr<juce::AudioFormatWriter> writer (fmt.createWriterFor (stream.get(), rate, (unsigned int) channels, 32, {}, 0));
    if (writer == nullptr)
    {
        error = "Cannot create WAV writer";
        return false;
    }
    stream.release();   // owned by writer
    const float* ch[2] = { recording.data(), channels >= 2 ? recording2.data() : nullptr };
    if (! writer->writeFromFloatArrays (ch, channels, (int) recording.size()))
    {
        error = "Write failed: " + wav.getFullPathName();
        return false;
    }
    return true;
}

bool PluginRenderTake::saveTo (const juce::File& outFile, juce::String& message) const
{
    const auto tmp = outFile.getSiblingFile (outFile.getFileName() + ".tmp");
    juce::String err;
    if (! writeWav (tmp, err))
    {
        tmp.deleteFile();
        message = err + " (previous file left unchanged)";
        return false;
    }
    if (! tmp.replaceFileIn (outFile))
    {
        // Keep the temp file: the target may be locked and the take is valuable.
        message = "Cannot replace " + outFile.getFullPathName()
                  + " (is it open in another program?). The take is kept as "
                  + tmp.getFullPathName() + "; close the other program and rename it.";
        return false;
    }
    message = "recorded " + outFile.getFullPathName();
    return true;
}
