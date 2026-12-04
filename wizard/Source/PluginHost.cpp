#include "PluginHost.h"
#include <algorithm>

#if COMPLENS_WITH_CLAP
 #include "ClapHost.h"
#endif

namespace wizard
{
//==============================================================================
// Search folders

juce::FileSearchPath pluginSearchPaths()
{
    juce::VST3PluginFormat fmt;
    auto paths = fmt.getDefaultLocationsToSearch();
    paths.addIfNotAlreadyThere (juce::File ("C:\\Program Files\\Common Files\\VST3"));
    // Optional developer folder; only searched when it exists.
    const juce::File extra ("D:\\Coding\\NAMHISEModule\\compressionanalysis\\validationvsts");
    if (extra.isDirectory())
        paths.addIfNotAlreadyThere (extra);
    return paths;
}

juce::FileSearchPath validationSearchPath()
{
    return juce::FileSearchPath ("D:\\Coding\\NAMHISEModule\\compressionanalysis\\validationvsts");
}

bool clapSupported()
{
#if COMPLENS_WITH_CLAP
    return true;
#else
    return false;
#endif
}

juce::StringArray clapSearchFolders()
{
#if COMPLENS_WITH_CLAP
    juce::StringArray folders;
    for (auto& f : defaultClapFolders())
        folders.add (f.getFullPathName());
    return folders;
#else
    return {};
#endif
}

//==============================================================================
// Entry <-> json

namespace
{
    juce::var entryToVar (const PluginEntry& e)
    {
        auto* o = new juce::DynamicObject();
        o->setProperty ("format", e.format);
        o->setProperty ("name", e.name);
        o->setProperty ("vendor", e.vendor);
        o->setProperty ("version", e.version);
        o->setProperty ("path", e.path);
        o->setProperty ("identifier", e.identifier);
        return juce::var (o);
    }

    PluginEntry entryFromVar (const juce::var& v)
    {
        PluginEntry e;
        e.format = v["format"].toString().isEmpty() ? "VST3" : v["format"].toString();
        e.name = v["name"].toString();
        e.vendor = v["vendor"].toString();
        e.version = v["version"].toString();
        e.path = v["path"].toString();
        e.identifier = v["identifier"].toString();
        return e;
    }

    PluginEntry entryFromDescription (const juce::PluginDescription& d)
    {
        PluginEntry e;
        e.format = "VST3";
        e.name = d.name;
        e.vendor = d.manufacturerName;
        e.version = d.version;
        e.path = d.fileOrIdentifier;
        e.identifier = d.createIdentifierString();
        return e;
    }

    juce::File clapCacheFile (const juce::File& cache) { return cache.getSiblingFile (cache.getFileName() + ".clap.json"); }

    // CLAP cache: {"entries":[...], "blacklist":[paths]}
    void readClapCache (const juce::File& cache, std::vector<PluginEntry>& entries, juce::StringArray& blacklist)
    {
        entries.clear();
        blacklist.clear();
        const auto v = juce::JSON::parse (clapCacheFile (cache));
        if (! v.isObject())
            return;
        if (auto* a = v["entries"].getArray())
            for (auto& e : *a)
                entries.push_back (entryFromVar (e));
        if (auto* a = v["blacklist"].getArray())
            for (auto& b : *a)
                blacklist.add (b.toString());
    }

    void writeClapCache (const juce::File& cache, const std::vector<PluginEntry>& entries, const juce::StringArray& blacklist)
    {
        juce::Array<juce::var> ea, ba;
        for (auto& e : entries)
            ea.add (entryToVar (e));
        for (auto& b : blacklist)
            ba.add (b);
        auto* o = new juce::DynamicObject();
        o->setProperty ("entries", ea);
        o->setProperty ("blacklist", ba);
        cache.getParentDirectory().createDirectory();
        clapCacheFile (cache).replaceWithText (juce::JSON::toString (juce::var (o), false), false, false, "\n");
    }

    // ---- CLAP adapter: the only place that touches ClapHost.h ----
    bool clapScanFile (const juce::File& file, std::vector<PluginEntry>& out, juce::String& error)
    {
#if COMPLENS_WITH_CLAP
        out = scanClapFile (file, error);
        return ! out.empty();
#else
        juce::ignoreUnused (file, out);
        error = "CLAP support is not compiled in";
        return false;
#endif
    }

    std::unique_ptr<HostedPlugin> clapLoad (const PluginEntry& e, double rate, juce::String& error)
    {
#if COMPLENS_WITH_CLAP
        juce::ignoreUnused (rate);   // CLAP plugins are activated at prepare() time
        return loadClapPlugin (e.path, e.identifier, error);
#else
        juce::ignoreUnused (e, rate);
        error = "CLAP support is not compiled in";
        return nullptr;
#endif
    }

    //==========================================================================
    // VST3 wrapper

    bool negotiateLayout (juce::AudioProcessor& p, const juce::AudioChannelSet& set, bool disableOthers)
    {
        auto layout = p.getBusesLayout();
        for (int i = 0; i < p.getBusCount (true); ++i)
            if (i == 0)
                layout.getChannelSet (true, i) = set;
            else if (disableOthers)
                layout.getChannelSet (true, i) = juce::AudioChannelSet::disabled();
        for (int i = 0; i < p.getBusCount (false); ++i)
            if (i == 0)
                layout.getChannelSet (false, i) = set;
            else if (disableOthers)
                layout.getChannelSet (false, i) = juce::AudioChannelSet::disabled();
        if (! p.checkBusesLayoutSupported (layout))
            return false;
        return p.setBusesLayout (layout);
    }

    class Vst3Plugin : public HostedPlugin
    {
    public:
        Vst3Plugin (std::unique_ptr<juce::AudioPluginInstance> p, PluginEntry e)
            : inst (std::move (p)), entry (std::move (e))
        {
            defIn = inst->getTotalNumInputChannels();
            defOut = inst->getTotalNumOutputChannels();
        }

        ~Vst3Plugin() override { release(); }

        PluginEntry getEntry() const override { return entry; }
        int getDefaultNumInputs() const override { return defIn; }
        int getDefaultNumOutputs() const override { return defOut; }
        int getLatencySamples() const override { return inst->getLatencySamples(); }

        void setPreferStereo (bool b) override { preferStereo = b; }

        bool prepare (double sampleRate, int maxBlockSize, juce::String& err) override
        {
            release();
            auto& p = *inst;
            p.setNonRealtime (true);
            bool ok = false;
            int fed = 1;
            if (preferStereo)
                for (bool disableOthers : { true, false })
                    if (! ok && negotiateLayout (p, juce::AudioChannelSet::stereo(), disableOthers))
                    {
                        ok = true;
                        fed = 2;
                    }
            for (bool disableOthers : { true, false })
                if (! ok && negotiateLayout (p, juce::AudioChannelSet::mono(), disableOthers))
                {
                    ok = true;
                    fed = 1;
                }
            if (! ok)
                for (bool disableOthers : { true, false })
                    if (! ok && negotiateLayout (p, juce::AudioChannelSet::stereo(), disableOthers))
                    {
                        ok = true;
                        fed = 2;   // the caller feeds the mono signal to both inputs
                    }
            if (! ok)
            {
                p.setNonRealtime (false);
                err = "The plugin accepts neither a mono nor a stereo main bus layout.";
                return false;
            }
            const int totalIn = p.getTotalNumInputChannels();
            const int totalOut = p.getTotalNumOutputChannels();
            if (totalOut <= 0)
            {
                p.setNonRealtime (false);
                err = "The plugin has no output channel.";
                return false;
            }
            preparedIn = juce::jmin (fed, juce::jmax (totalIn, 0));   // instrument: no inputs
            preparedOut = totalOut;
            needChannels = juce::jmax (1, juce::jmax (totalIn, totalOut));
            p.setRateAndBufferSizeDetails (sampleRate, maxBlockSize);
            p.prepareToPlay (sampleRate, maxBlockSize);
            prepared = true;
            return true;
        }

        int getPreparedInputs() const override { return preparedIn; }
        int getPreparedOutputs() const override { return preparedOut; }

        void process (juce::AudioBuffer<float>& buffer) override
        {
            midi.clear();
            if (buffer.getNumChannels() >= needChannels)
            {
                inst->processBlock (buffer, midi);
                return;
            }
            scratch.setSize (needChannels, buffer.getNumSamples(), false, false, true);
            scratch.clear();
            for (int c = 0; c < buffer.getNumChannels(); ++c)
                scratch.copyFrom (c, 0, buffer, c, 0, buffer.getNumSamples());
            inst->processBlock (scratch, midi);
            for (int c = 0; c < buffer.getNumChannels(); ++c)
                buffer.copyFrom (c, 0, scratch, c, 0, buffer.getNumSamples());
        }

        void release() override
        {
            if (prepared)
                inst->releaseResources();
            if (prepared || nonRealtimeSet)
                inst->setNonRealtime (false);
            prepared = false;
        }

        std::vector<HostedParam> getParameters() const override
        {
            std::vector<HostedParam> v;
            auto* bypass = inst->getBypassParameter();
            for (auto* prm : inst->getParameters())
            {
                HostedParam h;
                h.index = prm->getParameterIndex();
                if (auto* hp = dynamic_cast<juce::HostedAudioProcessorParameter*> (prm))
                    h.id = hp->getParameterID();
                else
                    h.id = juce::String (h.index);
                h.name = prm->getName (128);
                h.unit = prm->getLabel();
                h.numSteps = prm->isDiscrete() ? prm->getNumSteps() : 0;
                h.automatable = prm->isAutomatable();
                h.isBypass = bypass != nullptr && prm == bypass;
                v.push_back (h);
            }
            return v;
        }

        float getParamNormalized (int index) const override
        {
            auto& ps = inst->getParameters();
            return juce::isPositiveAndBelow (index, ps.size()) ? ps[index]->getValue() : 0.0f;
        }

        void setParamNormalized (int index, float value) override
        {
            auto& ps = inst->getParameters();
            if (juce::isPositiveAndBelow (index, ps.size()))
                ps[index]->setValue (juce::jlimit (0.0f, 1.0f, value));
        }

        juce::String getParamText (int index, float normalized) const override
        {
            auto& ps = inst->getParameters();
            return juce::isPositiveAndBelow (index, ps.size()) ? ps[index]->getText (normalized, 64) : juce::String();
        }

        juce::MemoryBlock getState() override
        {
            juce::MemoryBlock mb;
            inst->getStateInformation (mb);
            return mb;
        }

        bool setState (const juce::MemoryBlock& data) override
        {
            if (data.getSize() == 0)
                return false;
            inst->setStateInformation (data.getData(), (int) data.getSize());
            return true;
        }

        bool hasEditor() const override { return inst->hasEditor(); }

        std::unique_ptr<juce::Component> createEditorComponent() override
        {
            juce::AudioProcessorEditor* ed = inst->hasEditor() ? inst->createEditorIfNeeded() : nullptr;
            if (ed == nullptr)
                ed = new juce::GenericAudioProcessorEditor (*inst);
            return std::unique_ptr<juce::Component> (ed);
        }

    private:
        std::unique_ptr<juce::AudioPluginInstance> inst;
        PluginEntry entry;
        int defIn = 0, defOut = 0, preparedIn = 0, preparedOut = 0, needChannels = 1;
        bool prepared = false, nonRealtimeSet = false, preferStereo = false;
        juce::MidiBuffer midi;
        juce::AudioBuffer<float> scratch;
    };

    std::unique_ptr<HostedPlugin> loadVst3 (const PluginEntry& req, double sampleRate, juce::String& error,
                                            juce::String* warning, PluginEntry& loaded)
    {
        try
        {
            juce::AudioPluginFormatManager fm;
            fm.addDefaultFormats();
            juce::VST3PluginFormat fmt;
            juce::OwnedArray<juce::PluginDescription> found;
            fmt.findAllTypesForFile (found, req.path);
            if (found.isEmpty())
            {
                error = "No VST3 plugin found in " + req.path;
                return nullptr;
            }
            int pick = -1;
            if (req.identifier.isNotEmpty())
                for (int i = 0; i < found.size() && pick < 0; ++i)
                    if (found[i]->createIdentifierString() == req.identifier)
                        pick = i;
            if (pick < 0 && req.name.isNotEmpty())
                for (int i = 0; i < found.size() && pick < 0; ++i)
                    if (found[i]->name == req.name)
                        pick = i;
            if (pick < 0)
            {
                pick = 0;
                if ((req.identifier.isNotEmpty() || req.name.isNotEmpty()) && warning != nullptr)
                    *warning = "Saved plugin '" + req.name + "' not found in " + req.path + "; using the first type there ("
                               + found[0]->name + ").";
            }
            const auto desc = *found[pick];
            auto inst = fm.createPluginInstance (desc, sampleRate, 512, error);
            if (inst == nullptr)
            {
                if (error.isEmpty())
                    error = "Could not create plugin instance: " + req.path;
                return nullptr;
            }
            loaded = entryFromDescription (desc);
            return std::make_unique<Vst3Plugin> (std::move (inst), loaded);
        }
        catch (...)
        {
            error = "Exception while loading " + req.path;
            return nullptr;
        }
    }
}

std::unique_ptr<HostedPlugin> loadHostedPlugin (const PluginEntry& entry, double sampleRate,
                                                juce::String& error, juce::String* warning)
{
    if (entry.format.equalsIgnoreCase ("CLAP"))
        return clapLoad (entry, sampleRate, error);
    PluginEntry loaded;
    return loadVst3 (entry, sampleRate, error, warning, loaded);
}

//==============================================================================
// Scanning

int scanPlugins (juce::KnownPluginList& list, const LogFn& log)
{
    return scanPlugins (list, log, pluginSearchPaths());
}

int scanPlugins (juce::KnownPluginList& list, const LogFn& log, const juce::FileSearchPath& paths)
{
    list.clear();
    auto say = [&log] (const juce::String& s) { if (log) log (s); };
    try
    {
        juce::VST3PluginFormat fmt;
        juce::PluginDirectoryScanner scanner (list, fmt, paths, true, juce::File(), false);
        juce::String name;
        while (scanner.scanNextFile (true, name))
            say ("  scanned: " + name);
        for (auto& f : scanner.getFailedFiles())
            say ("  scan FAILED: " + f);
    }
    catch (const std::exception& e)
    {
        say (juce::String ("plugin scan error: ") + e.what());
    }
    catch (...)
    {
        say ("plugin scan error (unknown exception)");
    }
    return list.getNumTypes();
}

bool loadPluginCache (juce::KnownPluginList& list, const juce::File& cache)
{
    if (! cache.existsAsFile())
        return false;
    if (auto xml = juce::parseXML (cache))
    {
        list.recreateFromXml (*xml);
        return true;
    }
    return false;
}

int scanPluginsToCache (const juce::File& cache, const juce::File& deadMans, bool fresh, const LogFn& print)
{
    auto say = [&print] (const juce::String& s) { if (print) print (s); };
    try
    {
        juce::KnownPluginList list;
        loadPluginCache (list, cache);
        if (fresh)
            list.clear();   // types only; the blacklist stays
        auto save = [&]
        {
            cache.getParentDirectory().createDirectory();
            if (auto xml = list.createXml())
                xml->writeTo (cache);
        };
        juce::VST3PluginFormat fmt;
        deadMans.getParentDirectory().createDirectory();
        // The constructor blacklists whatever the dead-man's pedal file names (a crashed plugin).
        juce::PluginDirectoryScanner scanner (list, fmt, pluginSearchPaths(), true, deadMans, false);
        save();
        juce::String name;
        int last = -1;
        while (scanner.scanNextFile (true, name))
        {
            say ("scanned: " + name);
            if (list.getNumTypes() != last)
            {
                last = list.getNumTypes();
                say ("FOUND " + juce::String (last));
                save();
            }
        }
        save();
        for (auto& f : scanner.getFailedFiles())
            say ("scan failed: " + f);
        for (auto& b : list.getBlacklistedFiles())
            say ("blacklisted: " + b);

        // CLAP files (own dead-man's pedal: <deadMans>.clap).
        int clapCount = 0;
        const auto folders = clapSearchFolders();
        if (clapSupported() && ! folders.isEmpty())
        {
            std::vector<PluginEntry> entries;
            juce::StringArray blacklist;
            readClapCache (cache, entries, blacklist);
            if (fresh)
                entries.clear();
            const auto pedal = deadMans == juce::File() ? juce::File() : deadMans.getSiblingFile (deadMans.getFileName() + ".clap");
            if (pedal != juce::File() && pedal.existsAsFile())
            {
                const auto crashed = pedal.loadFileAsString().trim();
                if (crashed.isNotEmpty())
                    blacklist.addIfNotAlreadyThere (crashed);
                pedal.deleteFile();
            }
            for (auto& folder : folders)
            {
                juce::Array<juce::File> files;
                juce::File (folder).findChildFiles (files, juce::File::findFiles, true, "*.clap");
                for (auto& f : files)
                {
                    const auto path = f.getFullPathName();
                    if (blacklist.contains (path))
                    {
                        say ("blacklisted: " + path);
                        continue;
                    }
                    if (pedal != juce::File())
                        pedal.replaceWithText (path);
                    std::vector<PluginEntry> found;
                    juce::String err;
                    const bool ok = clapScanFile (f, found, err);
                    if (pedal != juce::File())
                        pedal.deleteFile();
                    say ("scanned: " + path);
                    if (! ok)
                    {
                        say ("scan failed: " + path + " " + err);
                        continue;
                    }
                    entries.erase (std::remove_if (entries.begin(), entries.end(),
                                                   [&path] (const PluginEntry& e) { return e.path == path; }),
                                   entries.end());
                    for (auto& e : found)
                        entries.push_back (e);
                    writeClapCache (cache, entries, blacklist);
                    say ("FOUND " + juce::String (list.getNumTypes() + (int) entries.size()));
                }
            }
            writeClapCache (cache, entries, blacklist);
            clapCount = (int) entries.size();
        }
        say ("DONE " + juce::String (list.getNumTypes() + clapCount));
        return 0;
    }
    catch (...)
    {
        say ("scan error (exception)");
        return 3;
    }
}

int resetPluginBlacklist (const juce::File& cache, const juce::File& deadMans)
{
    deadMans.deleteFile();
    deadMans.getSiblingFile (deadMans.getFileName() + ".clap").deleteFile();
    int n = 0;
    {
        std::vector<PluginEntry> entries;
        juce::StringArray blacklist;
        readClapCache (cache, entries, blacklist);
        if (! blacklist.isEmpty() && clapCacheFile (cache).existsAsFile())
        {
            n += blacklist.size();
            writeClapCache (cache, entries, {});
        }
    }
    juce::KnownPluginList list;
    if (! loadPluginCache (list, cache))
        return n > 0 ? n : -1;
    n += list.getBlacklistedFiles().size();
    list.clearBlacklistedFiles();
    if (auto xml = list.createXml())
        xml->writeTo (cache);
    return n;
}

std::vector<PluginEntry> loadPluginEntries (const juce::File& cache)
{
    std::vector<PluginEntry> out;
    juce::KnownPluginList list;
    if (loadPluginCache (list, cache))
        for (auto& d : list.getTypes())
            if (! d.isInstrument)
                out.push_back (entryFromDescription (d));
    std::vector<PluginEntry> clap;
    juce::StringArray bl;
    readClapCache (cache, clap, bl);
    for (auto& e : clap)
        out.push_back (e);
    return out;
}

std::vector<PluginEntry> quickValidationEntries()
{
    std::vector<PluginEntry> out;
    juce::KnownPluginList quick;
    scanPlugins (quick, nullptr, validationSearchPath());
    for (auto& d : quick.getTypes())
        out.push_back (entryFromDescription (d));
    return out;
}

bool entryFromFile (const juce::File& file, PluginEntry& out, juce::String& error)
{
    if (file.hasFileExtension ("clap"))
    {
        std::vector<PluginEntry> found;
        if (! clapScanFile (file, found, error))
            return false;
        out = found.front();
        return true;
    }
    juce::VST3PluginFormat fmt;
    juce::OwnedArray<juce::PluginDescription> found;
    try
    {
        fmt.findAllTypesForFile (found, file.getFullPathName());
    }
    catch (...)
    {
        error = "Exception while scanning " + file.getFullPathName();
        return false;
    }
    if (found.isEmpty())
    {
        error = "No VST3 plugin found in " + file.getFullPathName();
        return false;
    }
    out = entryFromDescription (*found[0]);
    return true;
}

//==============================================================================
// Scan child process job

PluginScanJob::PluginScanJob (juce::File e, juce::File c, juce::File d)
    : juce::Thread ("plugin scan"), exe (std::move (e)), cache (std::move (c)), deadMans (std::move (d))
{
}

PluginScanJob::~PluginScanJob()
{
    stopTimer();
    alive->store (false);
    cancelled.store (true);
    signalThreadShouldExit();
    killChild();
    stopThread (15000);
    deadMans.deleteFile();   // deliberate kill: do not blacklist the plugin that was being scanned
    deadMans.getSiblingFile (deadMans.getFileName() + ".clap").deleteFile();
}

void PluginScanJob::start()
{
    lastOutputMs.store (juce::Time::getMillisecondCounter());
    startTimer (2000);
    startThread();
}

void PluginScanJob::killChild()
{
    const juce::ScopedLock sl (childLock);
    child.kill();
}

void PluginScanJob::cancel()
{
    cancelled.store (true);
    signalThreadShouldExit();
    killChild();
}

void PluginScanJob::timerCallback()
{
    if (cancelled.load() || ! isThreadRunning())
        return;
    if (juce::Time::getMillisecondCounter() - lastOutputMs.load() > 60000u)
    {
        lastOutputMs.store (juce::Time::getMillisecondCounter());   // give the relaunch its own 60 s
        if (onLine)
            onLine ("scan process: no output for 60 s; killing it (the plugin being scanned will be blacklisted)");
        killChild();   // counts as a crash: the pedal file still names the hung plugin
    }
}

void PluginScanJob::post (std::function<void()> fn)
{
    auto flag = alive;
    juce::MessageManager::callAsync ([flag, fn = std::move (fn)]
    {
        if (flag->load())
            fn();
    });
}

void PluginScanJob::run()
{
    bool ok = false;
    int launches = 0;
    for (int attempt = 0; attempt < 4 && ! threadShouldExit() && ! ok; ++attempt)
    {
        juce::StringArray args { exe.getFullPathName(), "--scan-plugins", cache.getFullPathName(),
                                 "--deadmans", deadMans.getFullPathName() };
        if (attempt == 0)
            args.add ("--fresh");
        if (attempt > 0)
            post ([this, attempt] { if (onLine) onLine ("scan process ended unexpectedly; relaunching ("
                                                       + juce::String (attempt) + "/3)"); });
        bool started = false;
        {
            const juce::ScopedLock sl (childLock);
            if (! threadShouldExit())
                started = child.start (args);
        }
        if (! started)
        {
            if (! threadShouldExit())
                post ([this] { if (onLine) onLine ("could not start the scan process"); });
            break;
        }
        ++launches;
        lastOutputMs.store (juce::Time::getMillisecondCounter());
        // JUCE's Windows readProcessOutput blocks until the whole request is filled, so read
        // one byte at a time: the watchdog and progress then see every line as it arrives.
        std::string pending;
        char buf[1];
        for (;;)
        {
            const int n = child.readProcessOutput (buf, 1);
            if (n <= 0)
                break;
            lastOutputMs.store (juce::Time::getMillisecondCounter());
            pending.append (buf, (size_t) n);
            for (size_t nl; (nl = pending.find ('\n')) != std::string::npos;)
            {
                const auto line = juce::String::fromUTF8 (pending.data(), (int) nl).trimEnd();
                pending.erase (0, nl + 1);
                if (line.startsWith ("DONE"))
                    ok = true;
                if (line.isNotEmpty())
                    post ([this, line] { if (onLine) onLine (line); });
            }
        }
        child.waitForProcessToFinish (5000);
        if (child.getExitCode() != 0)
            ok = false;
    }
    if (threadShouldExit())
    {
        ok = false;
        deadMans.deleteFile();   // deliberate kill (cancel / destructor)
        deadMans.getSiblingFile (deadMans.getFileName() + ".clap").deleteFile();
    }
    post ([this, ok, launches] { if (onDone) onDone (ok, launches); });
}

//==============================================================================
// Snapshots and state

std::vector<float> parameterValues (HostedPlugin& p)
{
    std::vector<float> v;
    for (auto& prm : p.getParameters())
        v.push_back (p.getParamNormalized (prm.index));
    return v;
}

juce::var parameterSnapshot (HostedPlugin& p)
{
    auto* all = new juce::DynamicObject();
    juce::var result (all);
    for (auto& prm : p.getParameters())
    {
        juce::String name = prm.name.isEmpty() ? juce::String ("param") : prm.name;
        if (all->hasProperty (name))
            name << " [" << prm.index << "]";
        const float v = p.getParamNormalized (prm.index);
        auto* o = new juce::DynamicObject();
        o->setProperty ("value", (double) v);
        o->setProperty ("text", p.getParamText (prm.index, v));
        all->setProperty (name, juce::var (o));
    }
    return result;
}

juce::var pluginInfoBlock (HostedPlugin& p)
{
    const auto e = p.getEntry();
    auto* o = new juce::DynamicObject();
    o->setProperty ("format", e.format);
    o->setProperty ("name", e.name);
    o->setProperty ("vendor", e.vendor);
    o->setProperty ("version", e.version);
    o->setProperty ("path", e.path);
    o->setProperty ("parameters", parameterSnapshot (p));
    return juce::var (o);
}

juce::String stateToBase64 (HostedPlugin& p)
{
    const auto mb = p.getState();
    return juce::Base64::toBase64 (mb.getData(), mb.getSize());
}

bool restoreStateBase64 (HostedPlugin& p, const juce::String& base64)
{
    juce::MemoryOutputStream out;
    if (! juce::Base64::convertFromBase64 (out, base64))
        return false;
    return p.setState (out.getMemoryBlock());
}

bool writeStateJson (const juce::File& f, HostedPlugin& p, juce::String& error)
{
    const auto e = p.getEntry();
    auto* o = new juce::DynamicObject();
    juce::var root (o);
    o->setProperty ("format", e.format);
    o->setProperty ("path", e.path);
    o->setProperty ("identifier", e.identifier);
    o->setProperty ("name", e.name);
    o->setProperty ("vendor", e.vendor);
    o->setProperty ("version", e.version);
    o->setProperty ("state_base64", stateToBase64 (p));
    f.getParentDirectory().createDirectory();
    if (! f.replaceWithText (juce::JSON::toString (root, false), false, false, "\n"))
    {
        error = "Cannot write " + f.getFullPathName();
        return false;
    }
    return true;
}

bool readStateJson (const juce::File& f, PluginEntry& entry, juce::String& base64)
{
    if (! f.existsAsFile())
        return false;
    const auto v = juce::JSON::parse (f);
    if (! v.isObject())
        return false;
    entry = entryFromVar (v);
    base64 = v["state_base64"].toString();
    return entry.path.isNotEmpty();
}
}
