#pragma once

#include "EngineClient.h"
#include <functional>

namespace wizard
{
    using PrintFn = std::function<void (const juce::String&)>;

    // Headless self-test: engine + DuplexTake against a simulated device.
    // Returns the process exit code (0 = all checks passed).
    int runSelfTest (const juce::File& outDir, const EngineConfig& cfg, const PrintFn& print);

    // Plugin self-test: renders the loop signal and a quick marked probe offline through the
    // VST3 plugin (default state), then analyze-loop / check-markers / analyze.
    // Passes on exit code 0 (analyze-loop: 0 or 2 with loop_test.json present).
    int runPluginSelfTest (const juce::File& outDir, const EngineConfig& cfg, const juce::String& pluginPath,
                           const PrintFn& print);

    // Headless full plugin session (needs the message loop; returns immediately). A small
    // questionnaire, auto role guess, plan -> loop -> all takes -> finalize, in 'outDir' as a
    // project. 'finished' gets the exit code: 0 when deliverables\\summary.json exists and every
    // non-optional take is done. The test object deletes itself afterwards.
    void startSessionSelfTest (const juce::File& outDir, const EngineConfig& cfg, const juce::String& pluginPath,
                               const PrintFn& print, std::function<void (int)> finished);

    // Headless scenario tests of the retake / abort / failure-recovery transitions, driving the
    // SessionController directly (needs the message loop; returns immediately). 'only' = "" runs the
    // retake, probe-version, failure-recovery and stop scenarios (a-d) and the auto-gain check (e);
    // "e" runs just the auto-gain check (the plugin must have an auto gain parameter, e.g. Pro-C 2).
    void startScenarioSelfTest (const juce::File& outDir, const EngineConfig& cfg, const juce::String& pluginPath,
                                const juce::String& only, const PrintFn& print, std::function<void (int)> finished);

    // Scans the VST3 folders and prints every plugin found.
    int listPlugins (const PrintFn& print);

    // Prints every audio device type and device the app can see.
    int listDevices (const PrintFn& print);
}
