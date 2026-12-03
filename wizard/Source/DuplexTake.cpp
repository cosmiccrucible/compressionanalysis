#include "DuplexTake.h"
#include <cmath>

bool DuplexTake::loadWav (const juce::File& wav, juce::String& error)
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
    juce::AudioBuffer<float> buf (1, n);
    // channel 0 only (M1 is mono)
    if (! reader->read (&buf, 0, n, 0, true, false))
    {
        error = "Failed reading WAV: " + wav.getFullPathName();
        return false;
    }
    std::vector<float> s ((size_t) n);
    std::copy (buf.getReadPointer (0), buf.getReadPointer (0) + n, s.begin());
    setPlayback (std::move (s), reader->sampleRate);
    return true;
}

void DuplexTake::setPlayback (std::vector<float> samples, double sampleRate)
{
    playback = std::move (samples);
    playbackRate = sampleRate;
    state.store (State::Idle);
}

void DuplexTake::prepare (int outputChannelIndex, int inputChannelIndex, double tailSeconds)
{
    outIdx = outputChannelIndex;
    inIdx = inputChannelIndex;
    const auto tail = (size_t) juce::jmax (0.0, tailSeconds * playbackRate);
    recording.assign (playback.size() + tail, 0.0f);
    position.store (0);
    peakRecent.store (0.0f);
    peakMax.store (0.0f);
    xruns.store (0);
    state.store (State::Idle);
}

void DuplexTake::start()
{
    position.store (0);
    state.store (State::Running);
}

void DuplexTake::abort()
{
    State expected = State::Running;
    state.compare_exchange_strong (expected, State::Aborted);
}

void DuplexTake::audioDeviceAboutToStart (juce::AudioIODevice* device)
{
    deviceRate.store (device != nullptr ? device->getCurrentSampleRate() : 0.0);
    restarts.fetch_add (1);
}

void DuplexTake::audioDeviceIOCallbackWithContext (const float* const* in, int numIn,
                                                   float* const* out, int numOut, int numSamples,
                                                   const juce::AudioIODeviceCallbackContext&)
{
    processBlock (in, numIn, out, numOut, numSamples);
}

static void raiseTo (std::atomic<float>& a, float v) noexcept
{
    float cur = a.load (std::memory_order_relaxed);
    while (v > cur && ! a.compare_exchange_weak (cur, v, std::memory_order_relaxed)) {}
}

void DuplexTake::processBlock (const float* const* in, int numIn, float* const* out, int numOut, int numSamples) noexcept
{
    for (int c = 0; c < numOut; ++c)
        if (out[c] != nullptr)
            juce::FloatVectorOperations::clear (out[c], numSamples);

    if (state.load (std::memory_order_acquire) != State::Running)
        return;

    const auto pos = position.load (std::memory_order_relaxed);
    const auto recLen = (juce::int64) recording.size();
    const auto playLen = (juce::int64) playback.size();
    const float* inp = (inIdx >= 0 && inIdx < numIn) ? in[inIdx] : nullptr;
    float* outp = (outIdx >= 0 && outIdx < numOut) ? out[outIdx] : nullptr;

    float pk = 0.0f;
    int done = 0;
    for (int i = 0; i < numSamples; ++i)
    {
        const auto idx = pos + i;
        if (idx >= recLen)
            break;
        if (outp != nullptr)
            outp[i] = idx < playLen ? playback[(size_t) idx] : 0.0f;
        const float v = inp != nullptr ? inp[i] : 0.0f;
        recording[(size_t) idx] = v;
        pk = juce::jmax (pk, std::abs (v));
        ++done;
    }
    raiseTo (peakRecent, pk);
    raiseTo (peakMax, pk);

    const auto newPos = pos + numSamples;
    position.store (juce::jmin (newPos, recLen), std::memory_order_relaxed);
    if (newPos >= recLen)
    {
        State expected = State::Running;
        state.compare_exchange_strong (expected, State::Finished);
    }
    juce::ignoreUnused (done);
}

bool DuplexTake::writeRecording (const juce::File& wav, juce::String& error) const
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
    std::unique_ptr<juce::AudioFormatWriter> writer (
        fmt.createWriterFor (stream.get(), playbackRate, 1, 32, {}, 0));
    if (writer == nullptr)
    {
        error = "Cannot create WAV writer";
        return false;
    }
    stream.release(); // owned by writer
    const float* ch[1] = { recording.data() };
    if (! writer->writeFromFloatArrays (ch, 1, (int) recording.size()))
    {
        error = "Write failed: " + wav.getFullPathName();
        return false;
    }
    return true;
}
