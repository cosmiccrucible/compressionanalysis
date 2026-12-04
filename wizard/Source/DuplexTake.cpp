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
    const int want = channels >= 2 ? 2 : 1;
    if (want == 2 && reader->numChannels < 2)
    {
        error = "The stereo take needs a 2-channel probe but " + wav.getFileName() + " has one channel.";
        return false;
    }
    juce::AudioBuffer<float> buf (want, n);
    if (! reader->read (&buf, 0, n, 0, true, want == 2))
    {
        error = "Failed reading WAV: " + wav.getFullPathName();
        return false;
    }
    std::vector<float> s ((size_t) n);
    std::copy (buf.getReadPointer (0), buf.getReadPointer (0) + n, s.begin());
    std::vector<float> s2;
    if (want == 2)
        s2.assign (buf.getReadPointer (1), buf.getReadPointer (1) + n);
    setPlayback (std::move (s), reader->sampleRate, std::move (s2));
    return true;
}

void DuplexTake::setPlayback (std::vector<float> samples, double sampleRate, std::vector<float> samples2)
{
    playback = std::move (samples);
    playback2 = std::move (samples2);
    playbackRate = sampleRate;
    state.store (State::Idle);
}

void DuplexTake::prepare (int outputChannelIndex, int inputChannelIndex, double tailSeconds,
                          int outputChannelIndex2, int inputChannelIndex2)
{
    outIdx = outputChannelIndex;
    inIdx = inputChannelIndex;
    outIdx2 = outputChannelIndex2;
    inIdx2 = inputChannelIndex2;
    const auto tail = (size_t) juce::jmax (0.0, tailSeconds * playbackRate);
    recording.assign (playback.size() + tail, 0.0f);
    recording2.assign (playback2.empty() ? 0 : recording.size(), 0.0f);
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
    const bool two = ! playback2.empty();
    const float* inp2 = (two && inIdx2 >= 0 && inIdx2 < numIn) ? in[inIdx2] : nullptr;
    float* outp2 = (two && outIdx2 >= 0 && outIdx2 < numOut) ? out[outIdx2] : nullptr;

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
        if (two)
        {
            if (outp2 != nullptr)
                outp2[i] = idx < playLen ? playback2[(size_t) idx] : 0.0f;
            const float v2 = inp2 != nullptr ? inp2[i] : 0.0f;
            recording2[(size_t) idx] = v2;
            pk = juce::jmax (pk, std::abs (v2));
        }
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
        fmt.createWriterFor (stream.get(), playbackRate, recording2.empty() ? 1u : 2u, 32, {}, 0));
    if (writer == nullptr)
    {
        error = "Cannot create WAV writer";
        return false;
    }
    stream.release(); // owned by writer
    const float* ch[2] = { recording.data(), recording2.empty() ? nullptr : recording2.data() };
    if (! writer->writeFromFloatArrays (ch, recording2.empty() ? 1 : 2, (int) recording.size()))
    {
        error = "Write failed: " + wav.getFullPathName();
        return false;
    }
    return true;
}
