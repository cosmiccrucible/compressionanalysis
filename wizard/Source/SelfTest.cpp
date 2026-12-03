#include "SelfTest.h"
#include "DuplexTake.h"
#include "PluginHost.h"
#include "PluginRenderTake.h"
#include "PluginRoles.h"
#include "ProbeLibrary.h"
#include "Project.h"
#include "SessionController.h"
#include "TakeRunner.h"
#include <iostream>
#include <cmath>
#include <random>

namespace wizard
{
namespace
{
    constexpr int kBlock = 256;
    constexpr int kDelay = 1234;       // simulated loop delay, samples. No other fixed offset is added.
    constexpr double kGainDb = -2.0;
    constexpr double kNoiseDb = -90.0;

    // Simulated device: input = output delayed by kDelay, scaled, plus white noise.
    // The input of block k only depends on output of earlier blocks (kDelay > kBlock).
    bool simulateTake (const juce::File& playWav, const juce::File& recWav, juce::String& err)
    {
        DuplexTake take;
        if (! take.loadWav (playWav, err))
            return false;
        take.prepare (0, 0, 2.0);

        const auto total = (size_t) take.getTotalSamples();
        std::vector<float> history (total + 2 * kBlock, 0.0f);
        std::vector<float> inBuf (kBlock), outBuf (kBlock);
        std::mt19937 rng (12345);
        std::normal_distribution<float> noise (0.0f, (float) std::pow (10.0, kNoiseDb / 20.0));
        const float gain = (float) std::pow (10.0, kGainDb / 20.0);

        take.start();
        size_t n = 0;
        while (take.getState() == DuplexTake::State::Running)
        {
            for (int i = 0; i < kBlock; ++i)
            {
                const auto k = (juce::int64) n + i - kDelay;
                inBuf[(size_t) i] = (k >= 0 ? history[(size_t) k] * gain : 0.0f) + noise (rng);
            }
            const float* ins[1] = { inBuf.data() };
            float* outs[1] = { outBuf.data() };
            take.processBlock (ins, 1, outs, 1, kBlock);
            std::copy (outBuf.begin(), outBuf.end(), history.begin() + (std::ptrdiff_t) n);
            n += kBlock;
            if (n > total + kBlock)
                break;
        }
        if (take.getState() != DuplexTake::State::Finished)
        {
            err = "simulated take did not finish";
            return false;
        }
        return take.writeRecording (recWav, err);
    }

    int engine (const EngineConfig& cfg, const juce::StringArray& args, const PrintFn& print)
    {
        print ("> complens " + args.joinIntoString (" "));
        return EngineClient::runBlocking (cfg, args, [&print] (const juce::String& l) { print ("  | " + l); });
    }
}

int runSelfTest (const juce::File& outDir, const EngineConfig& cfg, const PrintFn& print)
{
    int failures = 0;
    auto check = [&] (bool ok, const juce::String& what)
    {
        print (juce::String (ok ? "PASS  " : "FAIL  ") + what);
        if (! ok)
            ++failures;
        return ok;
    };

    outDir.createDirectory();
    print ("CompLensWizard self-test, out dir " + outDir.getFullPathName());
    print ("simulated loop: delay " + juce::String (kDelay) + " samples (no other fixed offset), gain "
           + juce::String (kGainDb, 1) + " dB, noise " + juce::String (kNoiseDb, 0) + " dBFS, block "
           + juce::String (kBlock) + ", 48000 Hz");

    // ---- check 1: loop test ----
    const auto loopDir = outDir.getChildFile ("loop");
    juce::String err;
    if (check (engine (cfg, { "make-loop-test", "--out", loopDir.getFullPathName(), "--sr", "48000" }, print) == 0,
               "make-loop-test exit 0"))
    {
        if (check (simulateTake (loopDir.getChildFile ("loop.wav"), loopDir.getChildFile ("recorded.wav"), err),
                   "simulated duplex take (loop) " + err))
        {
            const auto json = loopDir.getChildFile ("loop_test.json");
            const int code = engine (cfg, { "analyze-loop", loopDir.getChildFile ("loop.wav").getFullPathName(),
                                            loopDir.getChildFile ("recorded.wav").getFullPathName(),
                                            "--out", json.getFullPathName() }, print);
            check (code == 0, "analyze-loop exit 0 (got " + juce::String (code) + ")");
            const auto v = juce::JSON::parse (json);
            if (check (v.isObject(), "loop_test.json parsed"))
            {
                const double lat = (double) v["latency_samples"];
                const double gain = (double) v["loop_gain_db"];
                print ("  loop: latency_samples " + juce::String (lat, 2) + ", loop_gain_db " + juce::String (gain, 3)
                       + ", noise_floor_db " + juce::String ((double) v["noise_floor_db"], 1)
                       + ", verdict " + v["verdict"].toString());
                check (std::abs (lat - kDelay) <= 1.0, "latency_samples = " + juce::String (kDelay) + " +/- 1");
                check (std::abs (gain - kGainDb) < 0.1, "|loop_gain_db + 2.0| < 0.1");
            }
        }
    }

    // ---- check 2: probe through the same simulated loop ----
    const auto probeDir = outDir.getChildFile ("probe");
    if (check (engine (cfg, { "probe", "--quick", "--markers", "--channels", "1", "--out", probeDir.getFullPathName() },
                       print) == 0, "probe --quick --markers exit 0"))
    {
        const auto probeWav = probeDir.getChildFile ("probe.wav");
        const auto manifest = probeDir.getChildFile ("probe.json");
        const auto rec = probeDir.getChildFile ("recorded.wav");
        err.clear();
        if (check (simulateTake (probeWav, rec, err), "simulated duplex take (probe) " + err))
        {
            const auto markers = probeDir.getChildFile ("markers.json");
            check (engine (cfg, { "check-markers", probeWav.getFullPathName(), rec.getFullPathName(),
                                  "--manifest", manifest.getFullPathName(), "--out", markers.getFullPathName() },
                           print) == 0, "check-markers exit 0");
            const auto m = juce::JSON::parse (markers);
            if (m.isObject() && m.hasProperty ("latency_start_samples"))
                print ("  markers: latency_start_samples " + juce::String ((double) m["latency_start_samples"], 2)
                       + " (simulated " + juce::String (kDelay) + ")");
            check (engine (cfg, { "analyze", probeWav.getFullPathName(), rec.getFullPathName(),
                                  "--manifest", manifest.getFullPathName(),
                                  "--out", probeDir.getChildFile ("analysis").getFullPathName() }, print) == 0,
                   "analyze exit 0");
            check (probeDir.getChildFile ("analysis").getChildFile ("analysis.json").existsAsFile(),
                   "analysis/analysis.json exists");
        }
    }

    print (failures == 0 ? "SELFTEST PASSED" : "SELFTEST FAILED (" + juce::String (failures) + " failed checks)");
    return failures == 0 ? 0 : 1;
}

namespace
{
    bool renderThroughPlugin (HostedPlugin& proc, double rate, const juce::File& playWav,
                              const juce::File& recWav, double tail, const PrintFn& print, juce::String& err)
    {
        PluginRenderTake take;
        if (! take.loadWav (playWav, err))
            return false;
        if (std::abs (take.getSampleRate() - rate) > 0.5)
        {
            err = "rate mismatch";
            return false;
        }
        if (! take.prepare (proc, tail, 0, err))
            return false;
        print ("  render: " + juce::String (take.getInputChannelsUsed()) + " input channel(s) fed, reported latency "
               + juce::String (take.getReportedLatency()) + " samples, " + juce::String (take.getTotalSamples())
               + " samples total");
        while (take.getState() == PluginRenderTake::State::Running)
            take.processChunk (50, 25.0);
        if (take.getState() != PluginRenderTake::State::Finished)
        {
            err = "render did not finish: " + take.getErrorText();
            return false;
        }
        print ("  render: output peak " + juce::String (juce::Decibels::gainToDecibels (take.getMaxPeak(), -100.0f), 1)
               + " dBFS, non-finite samples " + juce::String (take.getNonFiniteCount()));
        return take.saveTo (recWav, err);
    }
}

int runPluginSelfTest (const juce::File& outDir, const EngineConfig& cfg, const juce::String& pluginPath, const PrintFn& print)
{
    int failures = 0;
    auto check = [&] (bool ok, const juce::String& what)
    {
        print (juce::String (ok ? "PASS  " : "FAIL  ") + what);
        if (! ok)
            ++failures;
        return ok;
    };
    constexpr double kRate = 48000.0;
    outDir.createDirectory();
    print ("CompLensWizard plugin self-test, out dir " + outDir.getFullPathName());
    print ("plugin: " + pluginPath + ", offline render at 48000 Hz");

    juce::String err;
    PluginEntry entry;
    std::unique_ptr<HostedPlugin> plugin;
    if (entryFromFile (juce::File (pluginPath), entry, err))
        plugin = loadHostedPlugin (entry, kRate, err);
    if (! check (plugin != nullptr, "plugin loaded " + err))
    {
        print ("SELFTEST FAILED (1 failed checks)");
        return 1;
    }
    print ("  name " + entry.name + ", vendor " + entry.vendor + ", version " + entry.version + ", format " + entry.format
           + ", channels " + juce::String (plugin->getDefaultNumInputs()) + " in / "
           + juce::String (plugin->getDefaultNumOutputs()) + " out, parameters "
           + juce::String ((int) plugin->getParameters().size()));

    // ---- loop test through the plugin ----
    const auto loopDir = outDir.getChildFile ("loop");
    if (check (engine (cfg, { "make-loop-test", "--out", loopDir.getFullPathName(), "--sr", "48000" }, print) == 0,
               "make-loop-test exit 0"))
    {
        err.clear();
        if (check (renderThroughPlugin (*plugin, kRate, loopDir.getChildFile ("loop.wav"),
                                        loopDir.getChildFile ("recorded.wav"), 1.0, print, err),
                   "plugin render (loop) " + err))
        {
            const auto json = loopDir.getChildFile ("loop_test.json");
            json.deleteFile();
            const int code = engine (cfg, { "analyze-loop", loopDir.getChildFile ("loop.wav").getFullPathName(),
                                            loopDir.getChildFile ("recorded.wav").getFullPathName(),
                                            "--out", json.getFullPathName() }, print);
            const auto v = juce::JSON::parse (json);
            check ((code == 0 || code == 2) && v.isObject(),
                   "analyze-loop exit 0 or 2 with loop_test.json (got " + juce::String (code) + ")");
            if (v.isObject())
                print ("  loop: latency_samples " + juce::String ((double) v["latency_samples"], 2)
                       + ", loop_gain_db " + juce::String ((double) v["loop_gain_db"], 3)
                       + ", noise_floor_db " + juce::String ((double) v["noise_floor_db"], 1)
                       + ", verdict " + v["verdict"].toString());
        }
    }

    // ---- quick marked probe through the plugin ----
    const auto probeDir = outDir.getChildFile ("probe");
    if (check (engine (cfg, { "probe", "--quick", "--markers", "--channels", "1", "--out", probeDir.getFullPathName() },
                       print) == 0, "probe --quick --markers exit 0"))
    {
        const auto probeWav = probeDir.getChildFile ("probe.wav");
        const auto manifest = probeDir.getChildFile ("probe.json");
        const auto rec = probeDir.getChildFile ("recorded.wav");
        err.clear();
        if (check (renderThroughPlugin (*plugin, kRate, probeWav, rec, 2.0, print, err), "plugin render (probe) " + err))
        {
            const auto markers = probeDir.getChildFile ("markers.json");
            check (engine (cfg, { "check-markers", probeWav.getFullPathName(), rec.getFullPathName(),
                                  "--manifest", manifest.getFullPathName(), "--out", markers.getFullPathName() },
                           print) == 0, "check-markers exit 0");
            const auto m = juce::JSON::parse (markers);
            if (m.isObject() && m.hasProperty ("latency_start_samples"))
                print ("  markers: latency_start_samples " + juce::String ((double) m["latency_start_samples"], 2)
                       + " (plugin reports " + juce::String (plugin->getLatencySamples()) + ")");
            const auto analysisDir = probeDir.getChildFile ("analysis");
            check (engine (cfg, { "analyze", probeWav.getFullPathName(), rec.getFullPathName(),
                                  "--manifest", manifest.getFullPathName(),
                                  "--out", analysisDir.getFullPathName() }, print) == 0, "analyze exit 0");
            const auto aj = analysisDir.getChildFile ("analysis.json");
            if (check (aj.existsAsFile(), "analysis/analysis.json exists"))
            {
                const auto s = juce::JSON::parse (aj)["summary"];
                auto f = [&s] (const char* k) { return s.hasProperty (k) && ! s[k].isVoid() ? juce::String ((double) s[k], 2) : juce::String ("n/a"); };
                print ("  analysis: threshold_db " + f ("threshold_db") + ", ratio " + f ("ratio")
                       + ", attack_ms " + f ("attack_ms") + ", release_ms " + f ("release_ms"));
            }
        }
    }

    plugin.reset();
    print (failures == 0 ? "SELFTEST PASSED" : "SELFTEST FAILED (" + juce::String (failures) + " failed checks)");
    return failures == 0 ? 0 : 1;
}

int listPlugins (const PrintFn& print)
{
    print ("VST3 search paths: " + pluginSearchPaths().toString());
    juce::KnownPluginList list;
    const int n = scanPlugins (list, print);
    for (auto& d : list.getTypes())
        print ("plugin: " + d.name + " | vendor " + d.manufacturerName + " | version " + d.version
               + " | in/out " + juce::String (d.numInputChannels) + "/" + juce::String (d.numOutputChannels)
               + " | " + d.fileOrIdentifier);
    print (juce::String (n) + " plugin(s) found");
    return 0;
}

int listDevices (const PrintFn& print)
{
    juce::AudioDeviceManager dm;
    print (juce::String ("ASIO compiled in: ") + (JUCE_ASIO ? "yes" : "no"));
    for (auto* type : dm.getAvailableDeviceTypes())
    {
        type->scanForDevices();
        print ("Device type: " + type->getTypeName());
        const auto outs = type->getDeviceNames (false);
        const auto ins = type->getDeviceNames (true);
        for (auto& o : outs)
            print ("  output: " + o);
        for (auto& i : ins)
            print ("  input : " + i);
        if (outs.isEmpty() && ins.isEmpty())
            print ("  (no devices)");
    }
    return 0;
}
} // namespace wizard
