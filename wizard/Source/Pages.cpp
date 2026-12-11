#include "Pages.h"
#include <cmath>

//==============================================================================
// AppContext

AppContext::AppContext() = default;

void AppContext::applyEngineConfig (const juce::String& python, const juce::String& labdir)
{
    engine.config.python = python;
    engine.config.labdir = labdir;
    engineBg.config = engine.config;
}

void AppContext::loadConfig()
{
    juce::PropertiesFile::Options o;
    o.applicationName = "CompLensWizard";
    o.filenameSuffix = ".settings";
    o.osxLibrarySubFolder = "Application Support";
    o.folderName = "CompLensWizard";
    o.storageFormat = juce::PropertiesFile::storeAsXML;
    props.setStorageParameters (o);

    auto* us = props.getUserSettings();
    applyEngineConfig (us->containsKey ("python") ? us->getValue ("python") : engine.config.python,
                       us->containsKey ("labdir") ? us->getValue ("labdir") : engine.config.labdir);
    if (us->containsKey ("project"))
        lastProjectDir = juce::File (us->getValue ("project"));

    std::unique_ptr<juce::XmlElement> state (us->getXmlValue ("audioState"));
    const auto err = deviceManager.initialise (256, 256, state.get(), true);
    if (err.isNotEmpty())
        log ("Audio init: " + err);
}

void AppContext::saveConfig()
{
    auto* us = props.getUserSettings();
    us->setValue ("python", engine.config.python);
    us->setValue ("labdir", engine.config.labdir);
    if (lastProjectDir != juce::File())
        us->setValue ("project", lastProjectDir.getFullPathName());
    std::unique_ptr<juce::XmlElement> state (deviceManager.createStateXml());
    if (state != nullptr)
        us->setValue ("audioState", state.get());
    props.saveIfNeeded();
}

int AppContext::currentRate() const
{
    if (project.isOpen() && project.usePlugin())
        return project.sampleRate();
    if (auto* dev = const_cast<juce::AudioDeviceManager&> (deviceManager).getCurrentAudioDevice())
        return (int) std::lround (dev->getCurrentSampleRate());
    return project.isOpen() ? project.sampleRate() : 48000;
}

//------------------------------------------------------------------------------
// project / plugin

bool AppContext::openProject (const juce::File& dir, juce::String& error)
{
    if (project.isOpen())
        savePluginState();
    session.stop();
    unloadPlugin();
    if (! project.open (dir, true, error))
        return false;
    lastProjectDir = dir;
    saveConfig();
    if (project.usePlugin())
    {
        wizard::PluginEntry e;
        juce::String b64;
        if (wizard::readStateJson (project.pluginStateFile(), e, b64))
        {
            juce::String perr;
            if (! loadPlugin (e, b64, true, perr))
                log ("Plugin not restored: " + perr);
        }
    }
    syncSession (nullptr);
    session.clearPlan();   // a new project has no plan; a resumed one loads its own below
    juce::String perr;
    if (project.planFile().existsAsFile() && ! session.loadPlan (perr))
        log ("Plan not loaded: " + perr);
    log ((project.existedOnOpen() ? "Resumed project " : "Created project ") + dir.getFullPathName());
    if (projectChanged)
        projectChanged();
    return true;
}

bool AppContext::loadPlugin (const wizard::PluginEntry& entry, const juce::String& stateBase64, bool restoreRoles,
                             juce::String& error)
{
    juce::String warning;
    if (closeEditors)
        closeEditors();
    auto inst = wizard::loadHostedPlugin (entry, (double) currentRate(), error, &warning);
    if (inst == nullptr)
        return false;
    if (warning.isNotEmpty())
        log ("WARNING: " + warning);
    plugin = std::move (inst);
    if (stateBase64.isNotEmpty() && ! wizard::restoreStateBase64 (*plugin, stateBase64))
        log ("Saved plugin state could not be restored; using the default state.");
    const auto params = plugin->getParameters();
    roles = {};
    if (restoreRoles)
        roles = wizard::rolesFromVar (project.root()["roles"], params);
    if (roles.index.empty())
        roles = wizard::guessRoles (params);
    saveRoles();
    if (! restoreRoles)
        applyChannelDefault();
    savePluginStateDeferred();
    log ("Plugin loaded: " + plugin->getEntry().name + " [" + plugin->getEntry().format + "], "
         + juce::String ((int) params.size()) + " parameters");
    return true;
}

void AppContext::savePluginState()
{
    if (plugin == nullptr || ! project.isOpen() || ! project.usePlugin())
        return;
    juce::String err;
    if (! wizard::writeStateJson (project.pluginStateFile(), *plugin, err))
        log ("Plugin state not saved: " + err);
}

void AppContext::savePluginStateDeferred()
{
    auto flag = ctxAlive;
    juce::MessageManager::callAsync ([this, flag]
    {
        if (*flag)
            savePluginState();
    });
}

void AppContext::saveRoles()
{
    if (plugin == nullptr || ! project.isOpen())
        return;
    project.set ("roles", wizard::rolesToVar (roles, plugin->getParameters()));
}

void AppContext::unloadPlugin()
{
    if (closeEditors)
        closeEditors();
    session.deps.plugin = nullptr;
    session.deps.runner = nullptr;
    plugin.reset();
    roles = {};
}

//------------------------------------------------------------------------------
// engine / probe library

void AppContext::runEngineCheck()
{
    const auto tmp = juce::File::getSpecialLocation (juce::File::tempDirectory).getChildFile ("complens_wizard_enginetest");
    tmp.deleteRecursively();
    engineOk = false;
    engineError.clear();
    fg.push ({ "make-loop-test", "--out", tmp.getFullPathName(), "--sr", "48000" },
             [this, tmp] (int code, const juce::StringArray& lines)
             {
                 engineOk = code == 0 && tmp.getChildFile ("loop.wav").existsAsFile();
                 if (! engineOk)
                 {
                     engineError = "The analysis engine does not run (exit " + juce::String (code) + "): "
                                   + (lines.isEmpty() ? engine.config.python : lines[lines.size() - 1])
                                   + ". Check the gear button (Settings).";
                     log (engineError);
                 }
                 tmp.deleteRecursively();
                 if (stateChanged)
                     stateChanged();
             });
}

void AppContext::ensureLibrary (std::function<void (bool ok)> done)
{
    if (libraryReady())
    {
        done (true);
        return;
    }
    libraryWaiters.push_back (std::move (done));
    if (libraryRunning)
        return;
    const int rate = currentRate();
    bool exists = false;
    const auto dir = wizard::ProbeLibrary::libraryDirFor (rate, exists);
    auto flush = [this] (bool ok)
    {
        auto w = std::move (libraryWaiters);
        libraryWaiters.clear();
        for (auto& f : w)
            f (ok);
    };
    juce::String err;
    if (exists && library.load (dir, err) && library.hasAll (wizard::ProbeLibrary::phase1Ids()) && library.sampleRate() == rate)
    {
        flush (true);
        return;
    }
    libraryRunning = true;
    libraryFailed = false;
    libraryStatus = "Preparing probe files...";
    log ("Preparing probe files for " + juce::String (rate) + " Hz in " + dir.getFullPathName());
    if (stateChanged)
        stateChanged();
    fg.push ({ "probe-library", "--out", dir.getFullPathName(), "--sr", juce::String (rate), "--json" },
             [this, dir, rate, flush] (int code, const juce::StringArray&)
             {
                 libraryRunning = false;
                 juce::String e;
                 const bool ok = code == 0 && library.load (dir, e) && library.hasAll (wizard::ProbeLibrary::phase1Ids())
                                 && library.sampleRate() == rate;
                 libraryFailed = ! ok;
                 libraryStatus = ok ? juce::String() : "The probe files could not be prepared (exit " + juce::String (code) + "). See the log.";
                 if (! ok)
                     log (libraryStatus + " " + e);
                 if (stateChanged)
                     stateChanged();
                 flush (ok);
             });
}

void AppContext::syncSession (TakeRunner* runner)
{
    auto& d = session.deps;
    d.project = &project;
    d.fg = &fg;
    d.bg = &bg;
    d.library = &library;
    d.plugin = usePlugin() ? plugin.get() : nullptr;
    d.roles = &roles;
    if (runner != nullptr)
        d.runner = runner;
    d.log = [this] (const juce::String& s) { log (s); };
    d.sampleRate = currentRate();
    fg.log = [this] (const juce::String& s) { log (s); };
    bg.log = [this] (const juce::String& s) { log (s); };
}

bool AppContext::loopOk()
{
    if (! project.isOpen())
        return false;
    syncSession (nullptr);
    juce::String why;
    return session.loopResultValid (why);
}

// True when the stereo link take can be recorded: hardware with a second output and input channel chosen
// on the Audio page, or a plugin whose main bus is stereo (in and out).
bool AppContext::stereoIo() const
{
    if (! project.isOpen())
        return false;
    if (project.usePlugin())
        return plugin != nullptr && plugin->getDefaultNumInputs() >= 2 && plugin->getDefaultNumOutputs() >= 2;
    return outChannel2 >= 0 && inChannel2 >= 0;
}

// Plugins: the Channels field of a new project follows the plugin's bus layout until the user sets it.
void AppContext::applyChannelDefault()
{
    if (! project.isOpen() || ! project.usePlugin() || plugin == nullptr)
        return;
    auto q = project.questionnaire();
    if ((bool) q["channels_set"])
        return;
    const int n = plugin->getDefaultNumInputs() >= 2 && plugin->getDefaultNumOutputs() >= 2 ? 2 : 1;
    if ((int) q["channels"] == n)
        return;
    wizard::setProp (q, "channels", n);
    project.setQuestionnaire (q);
}

juce::String AppContext::questionnaireSig() const
{
    // "+s" only for a stereo unit: the stereo IO changes its plan (the stereo link take), not a mono unit's
    const auto c = project.questionnaire()["channels"];
    const bool stereoUnit = c.isString() ? (c.toString() == "stereo" || c.toString() == "2") : (int) c == 2;
    // The detector topology is analysis only: it never changes the plan, so it is not part of the signature.
    auto q = project.questionnaire().clone();
    if (auto* o = q.getDynamicObject())
        o->removeProperty ("topology");
    return juce::String (juce::JSON::toString (q, true).hashCode64()) + "@" + juce::String (currentRate())
           + (stereoUnit && stereoIo() ? "+s" : "");
}

bool AppContext::planUpToDate() const
{
    return project.isOpen() && project.planFile().existsAsFile() && project.getString ("plan_sig") == questionnaireSig()
           && ! session.plan().takes.empty();
}

void AppContext::runPlan (std::function<void (bool, const juce::String&)> done)
{
    if (! project.isOpen())
    {
        done (false, "no project");
        return;
    }
    ensureLibrary ([this, done] (bool ok)
    {
        if (! ok)
        {
            done (false, "the probe files are not available");
            return;
        }
        syncSession (nullptr);
        project.set ("stereo_io", stereoIo());   // read by the engine's plan command (project.json)
        project.save();
        project.planFile().deleteFile();
        fg.push ({ "plan", "--questionnaire", project.projectFile().getFullPathName(), "--library",
                   library.dir().getFullPathName(), "--out", project.planFile().getFullPathName(), "--json" },
                 [this, done] (int code, const juce::StringArray& lines)
                 {
                     if (code != 0 || ! project.planFile().existsAsFile())
                     {
                         auto why = engineResult (lines)["error"].toString();
                         if (why.isEmpty())
                             why = lines.isEmpty() ? juce::String() : lines[lines.size() - 1];
                         done (false, why.isEmpty() ? "plan failed (exit " + juce::String (code) + ")" : why);
                         return;
                     }
                     juce::String e;
                     if (! session.loadPlan (e))
                     {
                         done (false, e);
                         return;
                     }
                     project.set ("plan_sig", questionnaireSig());
                     done (true, {});
                 });
    });
}

void AppContext::askAboutOutdatedProbes()
{
    if (! autoOpenReport)
        return;   // screenshot mode: no modal dialogs
    if (! project.isOpen() || ! project.existedOnOpen() || session.plan().takes.empty())
        return;
    if (session.takeBusy() || session.autoRunning() || session.replanRunning() || session.phase2Generating())
        return;
    if (project.getInt ("probe_update_asked", 0) == wizard::ProbeLibrary::kLibraryVersion)
        return;
    syncSession (nullptr);
    const auto outdated = session.outdatedTakes();
    if (outdated.empty())
        return;

    // Three groups: recommended, optional (no effect on other takes) and references (cascade to phase 2).
    std::vector<juce::String> recIds, optIds, refIds;
    juce::String recText, optText, refText;
    for (auto& o : outdated)
    {
        const auto line = "  " + o.id + ": " + o.change + "\n";
        if (o.reference)
        {
            int dependents = 0;
            const auto* r = session.plan().find (o.id);
            for (auto& t : session.plan().takes)
                if (r != nullptr && t.phase >= 2 && session.isActive (t) && t.mode.toString() == r->mode.toString())
                    ++dependents;
            refIds.push_back (o.id);
            refText << "  " << o.id << ": " << o.change << " (re-recording a reference also re-records the "
                    << juce::String (dependents) << " phase-2 take(s) of its mode)\n";
        }
        else if (o.recommended)
        {
            recIds.push_back (o.id);
            recText << line;
        }
        else
        {
            optIds.push_back (o.id);
            optText << line;
        }
    }
    std::vector<juce::String> all = recIds;
    all.insert (all.end(), optIds.begin(), optIds.end());
    all.insert (all.end(), refIds.begin(), refIds.end());
    const bool anyRecommended = ! recIds.empty();

    juce::String msg = "Some takes were recorded with a probe that has changed since.\n\n";
    if (recText.isNotEmpty())
        msg << "Recommended:\n" << recText << "\n";
    if (optText.isNotEmpty())
        msg << "Optional (retaking them does not affect other takes):\n" << optText << "\n";
    if (refText.isNotEmpty())
        msg << "References (re-recording one re-records its phase-2 takes):\n" << refText << "\n";
    msg << "Update the plan and queue the retakes? Every other take keeps its status and recording.";

    // Any answer counts: the user is asked once per library version.
    project.set ("probe_update_asked", wizard::ProbeLibrary::kLibraryVersion);
    project.save();

    auto flag = ctxAlive;
    const auto dir = project.dir();
    auto same = [this, flag, dir] { return *flag && project.isOpen() && project.dir() == dir; };
    auto chosen = [this, same] (std::vector<juce::String> ids)
    {
        if (ids.empty() || ! same())
            return;
        log ("Updating the plan for the changed probes...");
        runPlan ([this, same, ids] (bool ok, const juce::String& why)
        {
            if (! same())
                return;
            if (! ok)
                log ("The plan could not be updated (" + why + "); queueing the retakes on the existing plan.");
            std::vector<juce::String> queue;
            for (auto& id : ids)
                if (session.plan().find (id) != nullptr)
                    queue.push_back (id);
            session.queueRetakes (queue);
            log ("Queued " + juce::String ((int) queue.size()) + " take(s) for retake because their probe changed: "
                 + juce::StringArray (queue.data(), (int) queue.size()).joinIntoString (", ") + ".");
            if (stateChanged)
                stateChanged();
        });
    };

    juce::MessageManager::callAsync ([same, chosen, recIds, all, anyRecommended, msg, hasOthers = all.size() > recIds.size()]
    {
        if (! same())
            return;
        if (anyRecommended && hasOthers)
            juce::AlertWindow::showYesNoCancelBox (juce::MessageBoxIconType::QuestionIcon, "Probes updated", msg,
                                                   "Update plan, queue recommended", "Also re-record the optional takes", "Not now", nullptr,
                                                   juce::ModalCallbackFunction::create ([same, chosen, recIds, all] (int result)
                                                   {
                                                       if (! same())
                                                           return;
                                                       if (result == 1)
                                                           chosen (recIds);
                                                       else if (result == 2)
                                                           chosen (all);
                                                   }));
        else
            juce::AlertWindow::showOkCancelBox (juce::MessageBoxIconType::QuestionIcon, "Probes updated", msg,
                                                anyRecommended ? "Update plan, queue recommended" : "Re-record them", "Not now",
                                                nullptr,
                                                juce::ModalCallbackFunction::create ([same, chosen, all] (int result)
                                                {
                                                    if (same() && result == 1)
                                                        chosen (all);
                                                }));
    });
}

//==============================================================================
// LevelBar

void LevelBar::setPeak (float linear)
{
    db = juce::Decibels::gainToDecibels (linear, -100.0f);
    repaint();
}

void LevelBar::paint (juce::Graphics& g)
{
    g.fillAll (juce::Colours::black);
    const float frac = juce::jlimit (0.0f, 1.0f, (db + 60.0f) / 60.0f);
    g.setColour (db > -1.0f ? juce::Colours::red : db > -12.0f ? juce::Colours::orange : juce::Colours::limegreen);
    g.fillRect (getLocalBounds().withWidth ((int) (frac * (float) getWidth())));
    g.setColour (juce::Colours::grey);
    g.drawRect (getLocalBounds());
}

//==============================================================================
// TakePanel

TakePanel::TakePanel (AppContext& c) : ctx (c)
{
    addAndMakeVisible (bar);
    bar.setTextToDisplay ("current take");
    addAndMakeVisible (meter);
    addAndMakeVisible (timeLabel);
    addAndMakeVisible (peakLabel);
    timeLabel.setText ("idle", juce::dontSendNotification);
    peakLabel.setText ("input peak: --", juce::dontSendNotification);
}

TakePanel::~TakePanel()
{
    stopTimer();
    if (running && ! pluginRun)
    {
        take.abort();
        ctx.deviceManager.removeAudioCallback (&take);
    }
}

void TakePanel::setPluginMode (bool plugin)
{
    meter.setVisible (! plugin);
    if (! running)
        peakLabel.setText (plugin ? "output peak: --" : "input peak: --", juce::dontSendNotification);
}

void TakePanel::setIdleText (const juce::String& s)
{
    if (! running)
        timeLabel.setText (s, juce::dontSendNotification);
}

void TakePanel::resized()
{
    auto r = getLocalBounds();
    bar.setBounds (r.removeFromTop (22));
    r.removeFromTop (4);
    timeLabel.setBounds (r.removeFromTop (22));
    auto m = r.removeFromTop (22);
    peakLabel.setBounds (m.removeFromLeft (220));
    meter.setBounds (m.reduced (0, 3));
}

bool TakePanel::begin (const juce::File& playWav, const juce::File& recordWav, double tailSeconds,
                       DoneFn done, juce::String& error)
{
    if (running)
    {
        error = "A take is already running.";
        return false;
    }
    if (ctx.usePlugin())
    {
        pluginRunner.setChannels (channels);
        pluginRunner.setPlugin (ctx.plugin.get(), ctx.currentRate(), ctx.logFn, false);   // plugin_state.json: written by the session on success
        auto cb = std::move (done);
        const bool ok = pluginRunner.begin (playWav, recordWav, tailSeconds,
            [this, cb] (Result r, int xr, const juce::String& msg)
            {
                stopTimer();
                running = false;
                pluginRun = false;
                timeLabel.setText (msg, juce::dontSendNotification);
                if (cb)
                    cb (r, xr, msg);
            }, error);
        if (ok)
        {
            running = true;
            pluginRun = true;
            progress = 0.0;
            startTimerHz (10);
        }
        return ok;
    }
    auto* dev = ctx.deviceManager.getCurrentAudioDevice();
    if (dev == nullptr)
    {
        error = "No audio device is open. Choose one on the Audio page.";
        return false;
    }
    take.setChannels (channels);
    if (! take.loadWav (playWav, error))
        return false;

    const double devRate = dev->getCurrentSampleRate();
    if (std::abs (devRate - take.getSampleRate()) > 0.5)
    {
        error = "Sample rate mismatch: the device runs at " + juce::String (devRate, 0)
                + " Hz but " + playWav.getFileName() + " is " + juce::String (take.getSampleRate(), 0)
                + " Hz. Nothing was played. Change the device sample rate on the Audio page.";
        return false;
    }

    auto activeIndex = [] (const juce::BigInteger& mask, int absolute) -> int
    {
        if (! mask[absolute])
            return -1;
        int idx = 0;
        for (int i = 0; i < absolute; ++i)
            if (mask[i])
                ++idx;
        return idx;
    };
    const int outIdx = activeIndex (dev->getActiveOutputChannels(), ctx.outChannel);
    const int inIdx = activeIndex (dev->getActiveInputChannels(), ctx.inChannel);
    if (outIdx < 0 || inIdx < 0)
    {
        error = "The chosen output/input channel is not active on the device. "
                "Re-select the channels on the Audio page.";
        return false;
    }

    int outIdx2 = -1, inIdx2 = -1;
    if (channels >= 2)
    {
        outIdx2 = activeIndex (dev->getActiveOutputChannels(), ctx.outChannel2);
        inIdx2 = activeIndex (dev->getActiveInputChannels(), ctx.inChannel2);
        if (outIdx2 < 0 || inIdx2 < 0)
        {
            error = "The stereo take needs a second output / input channel. Choose them on the Audio page "
                    "(second pair), or untick the stereo link take.";
            return false;
        }
    }
    take.prepare (outIdx, inIdx, tailSeconds, outIdx2, inIdx2);
    outFile = recordWav;
    onDone = std::move (done);
    xrunBase = juce::jmax (0, dev->getXRunCount());
    peakDbHold = -100.0f;
    progress = 0.0;
    running = true;
    pluginRun = false;
    ctx.deviceManager.addAudioCallback (&take);
    restartBase = take.getRestartCount();
    take.start();
    startTimerHz (30);
    return true;
}

void TakePanel::abort()
{
    if (pluginRun)
        pluginRunner.abort();   // its timer ends it on the next tick
    else if (running)
        take.abort();           // the timer tears the take down on the next tick
}

void TakePanel::timerCallback()
{
    if (pluginRun)
    {
        progress = pluginRunner.progress();
        peakDbHold = pluginRunner.peakDb();
        timeLabel.setText (juce::String::formatted ("rendered %.1f s of %.1f s (offline)",
                                                    pluginRunner.elapsedSeconds(), pluginRunner.totalSeconds()),
                           juce::dontSendNotification);
        peakLabel.setText ("output peak: " + juce::String (peakDbHold, 1) + " dBFS (max)", juce::dontSendNotification);
        return;
    }
    const auto total = (double) juce::jmax<juce::int64> (1, take.getTotalSamples());
    const auto pos = (double) take.getPosition();
    const double sr = take.getSampleRate();
    progress = juce::jlimit (0.0, 1.0, pos / total);

    const float pk = take.takePeakSinceLastCall();
    meter.setPeak (pk);
    peakDbHold = juce::Decibels::gainToDecibels (take.getMaxPeak(), -100.0f);

    auto* dev = ctx.deviceManager.getCurrentAudioDevice();
    if (dev != nullptr)
    {
        const int x = dev->getXRunCount();
        if (x >= 0)
            take.setXRuns (juce::jmax (0, x - xrunBase));
    }

    timeLabel.setText (juce::String::formatted ("elapsed %.1f s   remaining %.1f s   xruns %d",
                                                pos / sr, juce::jmax (0.0, (total - pos) / sr), take.getXRuns()),
                       juce::dontSendNotification);
    peakLabel.setText ("input peak: " + juce::String (peakDbHold, 1) + " dBFS (max)", juce::dontSendNotification);

    const auto st = take.getState();
    if (st == DuplexTake::State::Running)
    {
        // The device must stay open, running, at the same rate, and not be restarted.
        juce::String problem;
        if (dev == nullptr || ! dev->isOpen() || ! dev->isPlaying())
            problem = "the audio device stopped during the take";
        else if (std::abs (dev->getCurrentSampleRate() - sr) > 0.5)
            problem = "the device sample rate changed during the take";
        else if (take.getRestartCount() != restartBase)
            problem = "the audio device was restarted during the take";
        if (problem.isNotEmpty())
        {
            take.abort();
            teardown();
            finish (Result::Error, "Take aborted: " + problem + ". No recorded.wav written.");
        }
        return;
    }

    // Check before teardown: removeAudioCallback itself calls audioDeviceStopped (bumps the count).
    const bool changedAtEnd = take.getRestartCount() != restartBase
                              || dev == nullptr || std::abs (dev->getCurrentSampleRate() - sr) > 0.5;
    teardown();   // remove the audio callback before any file I/O
    if (st == DuplexTake::State::Finished && changedAtEnd)
    {
        finish (Result::Error, "Take aborted: the audio device was restarted or changed rate at the end "
                               "of the take. No recorded.wav written.");
        return;
    }
    if (st == DuplexTake::State::Finished)
    {
        // Write to a temp file and move it into place so a failed write keeps the old file.
        const auto tmp = outFile.getSiblingFile (outFile.getFileName() + ".tmp");
        juce::String err;
        if (! take.writeRecording (tmp, err))
        {
            tmp.deleteFile();
            finish (Result::Error, err + " (previous file left unchanged)");
        }
        else if (! tmp.replaceFileIn (outFile))
        {
            // Keep the temp file: the target may be locked (open in a DAW) and the take is valuable.
            finish (Result::Error, "Cannot replace " + outFile.getFullPathName()
                                   + " (is it open in another program?). The take is kept as "
                                   + tmp.getFullPathName() + "; close the other program and rename it.");
        }
        else
            finish (Result::Ok, "recorded " + outFile.getFullPathName());
    }
    else
        finish (Result::Aborted, "take aborted; no recorded.wav written");
}

void TakePanel::teardown()
{
    stopTimer();
    ctx.deviceManager.removeAudioCallback (&take);
}

void TakePanel::finish (Result r, const juce::String& message)
{
    stopTimer();
    running = false;
    timeLabel.setText (message, juce::dontSendNotification);
    auto cb = std::move (onDone);
    onDone = nullptr;
    if (cb)
        cb (r, take.getXRuns(), message);
}

//==============================================================================
// PluginEditorWindow

PluginEditorWindow::PluginEditorWindow (wizard::HostedPlugin& p, const juce::String& title, std::function<void()> closeFn)
    : DocumentWindow (title, juce::Colours::darkgrey, DocumentWindow::closeButton), onClose (std::move (closeFn))
{
    auto ed = p.createEditorComponent();
    setUsingNativeTitleBar (true);
    setContentOwned (ed.release(), true);
    setResizable (false, false);
    centreWithSize (getWidth(), getHeight());
    setVisible (true);
}

//==============================================================================
// SettingsComponent

SettingsComponent::SettingsComponent (AppContext& c) : ctx (c)
{
    for (auto* l : { &lPython, &lLab })
        addAndMakeVisible (l);
    for (auto* e : { &ePython, &eLab })
    {
        addAndMakeVisible (e);
        e->setMultiLine (false);
    }
    for (auto* b : { &bPython, &bLab, &bTest })
        addAndMakeVisible (b);
    addAndMakeVisible (status);
    ePython.setText (ctx.engine.config.python, false);
    eLab.setText (ctx.engine.config.labdir, false);
    bPython.onClick = [this] { browse (ePython, false); };
    bLab.onClick = [this] { browse (eLab, true); };
    bTest.onClick = [this] { apply(); };
    setSize (560, 190);
}

void SettingsComponent::browse (juce::TextEditor& target, bool folder)
{
    const auto chFlags = folder ? (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories)
                              : (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles);
    chooser = std::make_unique<juce::FileChooser> ("Choose", juce::File (target.getText()), folder ? "" : "*.exe");
    chooser->launchAsync (chFlags, [this, &target] (const juce::FileChooser& fc)
    {
        if (fc.getResult() != juce::File())
            target.setText (fc.getResult().getFullPathName(), false);
    });
}

void SettingsComponent::apply()
{
    ctx.applyEngineConfig (ePython.getText().trim(), eLab.getText().trim());
    ctx.saveConfig();
    status.setText ("Testing engine...", juce::dontSendNotification);
    ctx.runEngineCheck();
    status.setText ("Settings saved. The engine check runs now; a red banner appears if it fails.", juce::dontSendNotification);
}

void SettingsComponent::resized()
{
    auto r = getLocalBounds().reduced (10);
    auto row = [&] (juce::Label& l, juce::TextEditor& e, juce::TextButton& b)
    {
        l.setBounds (r.removeFromTop (20));
        auto line = r.removeFromTop (26);
        b.setBounds (line.removeFromRight (36));
        e.setBounds (line);
        r.removeFromTop (8);
    };
    row (lPython, ePython, bPython);
    row (lLab, eLab, bLab);
    bTest.setBounds (r.removeFromTop (28).removeFromLeft (250));
    r.removeFromTop (6);
    status.setBounds (r.removeFromTop (24));
}
