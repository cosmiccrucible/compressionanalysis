#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include <atomic>
#include <functional>
#include <memory>
#include <vector>
#include "HostedPlugin.h"

// Plugin hosting helpers: VST3 (wrapped juce::AudioPluginInstance -> wizard::HostedPlugin),
// optional CLAP (ClapHost.*, COMPLENS_WITH_CLAP), scanning, state and parameter snapshots.
// No GUI dependency except HostedPlugin::createEditorComponent.
namespace wizard
{
    using LogFn = std::function<void (const juce::String&)>;

    // Default VST3 folders (incl. C:\Program Files\Common Files\VST3) plus compressionanalysis\validationvsts.
    juce::FileSearchPath pluginSearchPaths();

    // Only compressionanalysis\validationvsts.
    juce::FileSearchPath validationSearchPath();

    // Folders searched for .clap files (default C:\Program Files\Common Files\CLAP). Empty
    // when the app was built without CLAP support.
    juce::StringArray clapSearchFolders();
    bool clapSupported();

    // In-process VST3 scan of 'paths'. Clears and fills 'list'. Never throws.
    int scanPlugins (juce::KnownPluginList& list, const LogFn& log, const juce::FileSearchPath& paths);
    int scanPlugins (juce::KnownPluginList& list, const LogFn& log);   // pluginSearchPaths()

    // Headless scan worker (--scan-plugins): scans pluginSearchPaths() (VST3) and the CLAP folders
    // with a dead-man's pedal file, saving the cache (VST3: <cache> XML types + blacklist; CLAP:
    // <cache>.clap.json) after every file so a crash loses nothing. 'fresh' drops the cached
    // types (the blacklists are kept). Prints "scanned: ...", "FOUND n", "blacklisted: ..." and
    // finally "DONE n". Returns the process exit code.
    int scanPluginsToCache (const juce::File& cache, const juce::File& deadMans, bool fresh, const LogFn& print);

    // Loads a VST3 cache written by scanPluginsToCache. False if missing / unreadable.
    bool loadPluginCache (juce::KnownPluginList& list, const juce::File& cache);

    // Removes the blacklist entries from the caches (types are kept) and deletes the dead-man's
    // files. Returns the number of entries removed, or -1 if there is no readable cache.
    int resetPluginBlacklist (const juce::File& cache, const juce::File& deadMans);

    // All effect plugins known from the cache (VST3 + CLAP), sorted by name.
    std::vector<PluginEntry> loadPluginEntries (const juce::File& cache);
    // Only the validation VST3s (quick in-process load, a handful of files).
    std::vector<PluginEntry> quickValidationEntries();
    // First plugin of a .vst3 / .clap file (for "Choose plugin..."). False + error if none.
    bool entryFromFile (const juce::File& file, PluginEntry& out, juce::String& error);

    // Runs "<exe> --scan-plugins ..." as a child process on a background thread, relaunching
    // up to 3 times if it dies (the dead-man's pedal makes the next run skip the crasher).
    // onLine / onDone are delivered on the message thread.
    // If no output line arrives for 60 s the child is killed (a hang counts as a crash).
    // A deliberate kill (cancel / destructor) deletes the dead-man's file so the plugin that was
    // being scanned is not blacklisted.
    class PluginScanJob : private juce::Thread, private juce::Timer
    {
    public:
        PluginScanJob (juce::File exe, juce::File cache, juce::File deadMans);
        ~PluginScanJob() override;
        std::function<void (const juce::String&)> onLine;
        std::function<void (bool ok, int launches)> onDone;
        void start();
        void cancel();   // kills the child, no relaunch; onDone(false) follows
    private:
        void run() override;
        void timerCallback() override;
        void killChild();
        void post (std::function<void()> fn);
        juce::File exe, cache, deadMans;
        juce::ChildProcess child;
        juce::CriticalSection childLock;   // guards child.start() / child.kill()
        std::atomic<juce::uint32> lastOutputMs { 0 };
        std::atomic<bool> cancelled { false };
        std::shared_ptr<std::atomic<bool>> alive = std::make_shared<std::atomic<bool>> (true);
    };

    // Loads one plugin (VST3 or CLAP by entry.format). For VST3 with several types in one file
    // the entry's identifier, then name, picks the type; with no match the first type is used and
    // 'warning' (if not null) says so. Synchronous, message thread. 'entry' is updated with the
    // loaded plugin's identity.
    std::unique_ptr<HostedPlugin> loadHostedPlugin (const PluginEntry& entry, double sampleRate,
                                                    juce::String& error, juce::String* warning = nullptr);

    // Normalized values of all parameters, in order.
    std::vector<float> parameterValues (HostedPlugin&);

    // {"<name>": {"value": normalized, "text": text}}; duplicate names get " [index]".
    juce::var parameterSnapshot (HostedPlugin&);

    // {"format","name","vendor","version","path","parameters":{...}}
    juce::var pluginInfoBlock (HostedPlugin&);

    juce::String stateToBase64 (HostedPlugin&);
    bool restoreStateBase64 (HostedPlugin&, const juce::String& base64);

    // plugin_state.json: {"format","path","identifier","name","vendor","version","state_base64"}
    bool writeStateJson (const juce::File&, HostedPlugin&, juce::String& error);
    bool readStateJson (const juce::File&, PluginEntry& entry, juce::String& base64);
}
