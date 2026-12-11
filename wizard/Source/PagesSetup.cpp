#include "Pages.h"
#include "Skin.h"
#include <cmath>

//==============================================================================
// ProjectPage

ProjectPage::ProjectPage (AppContext& c) : WizardPage (c)
{
    addAndMakeVisible (bChoose);
    addChildComponent (bResume);
    bResume.onClick = [this] { openFolder (ctx.lastProjectDir); };
    addAndMakeVisible (path);
    addAndMakeVisible (info);
    info.setJustificationType (juce::Justification::topLeft);
    bChoose.onClick = [this]
    {
        chooser = std::make_unique<juce::FileChooser> ("Choose or create the project folder",
                                                       ctx.lastProjectDir != juce::File() ? ctx.lastProjectDir
                                                           : juce::File::getSpecialLocation (juce::File::userDocumentsDirectory),
                                                       "");
        chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories,
                              [this] (const juce::FileChooser& fc)
                              {
                                  if (fc.getResult() != juce::File())
                                      openFolder (fc.getResult());
                              });
    };
    refreshText();
}

juce::String ProjectPage::instruction() const
{
    return ctx.project.isOpen() ? "Project ready. Press Next, or choose another folder."
                                : "Choose a folder for this capture. An existing project in it is resumed; otherwise a new one is created.";
}

void ProjectPage::openFolder (const juce::File& dir)
{
    // Deferred: opening saves the old plugin state, which must not run inside a click handler.
    juce::Component::SafePointer<ProjectPage> self (this);
    juce::MessageManager::callAsync ([self, dir]
    {
        if (self == nullptr)
            return;
        juce::String err;
        if (! self->ctx.openProject (dir, err))
            self->info.setText ("Cannot open the project: " + err, juce::dontSendNotification);
        self->refreshText();
        if (self->ctx.stateChanged)
            self->ctx.stateChanged();
    });
}

void ProjectPage::refreshText()
{
    const bool canResume = ctx.lastProjectDir != juce::File() && ctx.lastProjectDir.getChildFile ("project.json").existsAsFile()
                           && ! (ctx.project.isOpen() && ctx.project.dir() == ctx.lastProjectDir);
    bResume.setVisible (canResume);
    bResume.setButtonText ("Resume " + ctx.lastProjectDir.getFileName());
    if (! ctx.project.isOpen())
    {
        path.setText ("No project folder chosen.", juce::dontSendNotification);
        return;
    }
    path.setText (ctx.project.dir().getFullPathName(), juce::dontSendNotification);
    juce::String s = ctx.project.existedOnOpen() ? "Resumed an existing project." : "New project created.";
    const auto& plan = ctx.session.plan();
    if (! plan.takes.empty())
    {
        const auto p = ctx.session.progress();
        s << "\nPlan: " << juce::String (p.total) << " takes, " << juce::String (p.done) << " done, "
          << juce::String (p.failed) << " failed.";
    }
    info.setText (s, juce::dontSendNotification);
}

void ProjectPage::resized()
{
    auto r = getLocalBounds().reduced (14);
    auto top = r.removeFromTop (30);
    bChoose.setBounds (top.removeFromLeft (300));
    top.removeFromLeft (10);
    bResume.setBounds (top.removeFromLeft (300));
    r.removeFromTop (10);
    path.setBounds (r.removeFromTop (24));
    r.removeFromTop (8);
    info.setBounds (r);
}

//==============================================================================
// SourcePage

SourcePage::SourcePage (AppContext& c) : WizardPage (c)
{
    for (auto* b : { &tHardware, &tPlugin })
    {
        addAndMakeVisible (b);
        b->setRadioGroupId (101);
    }
    for (auto* l : { &lRate, &lFilter, &scanStatus })
        addAndMakeVisible (l);
    addAndMakeVisible (eFilter);
    eFilter.setMultiLine (false);
    eFilter.setTextToShowWhenEmpty ("type to filter by name, vendor, format or path", juce::Colours::grey);
    eFilter.onTextChange = [this] { rebuildList(); };
    for (auto* b : { &bScan, &bCancelScan, &bResetBlacklist, &bChoose, &bEditor })
        addAndMakeVisible (b);
    addAndMakeVisible (cRate);
    addAndMakeVisible (table);
    addAndMakeVisible (info);
    info.setJustificationType (juce::Justification::topLeft);
    table.getHeader().addColumn ("Name", 1, 300);
    table.getHeader().addColumn ("Vendor", 2, 170);
    table.getHeader().addColumn ("Format", 3, 70);
    table.setHeaderHeight (22);
    table.setRowHeight (20);
    for (int r : { 44100, 48000, 88200, 96000 })
        cRate.addItem (juce::String (r) + " Hz", r);

    tHardware.onClick = [this] { if (tHardware.getToggleState()) setUsePlugin (false); };
    tPlugin.onClick = [this] { if (tPlugin.getToggleState()) setUsePlugin (true); };
    bScan.onClick = [this] { scan(); };
    bCancelScan.onClick = [this]
    {
        if (scanJob != nullptr)
        {
            scanCancelled = true;
            scanStatus.setText ("Cancelling scan...", juce::dontSendNotification);
            scanJob->cancel();
        }
    };
    bResetBlacklist.onClick = [this]
    {
        if (scanJob != nullptr)
            return;
        const int n = wizard::resetPluginBlacklist (ctx.pluginCacheFile(), ctx.pluginDeadMansFile());
        ctx.log (n < 0 ? juce::String ("Reset blacklist: no plugin cache yet.")
                       : "Reset blacklist: " + juce::String (n) + " entries removed. Press Scan to retry them.");
        loadKnown();
    };
    bChoose.onClick = [this] { choose(); };
    bEditor.onClick = [this] { openEditor(); };
    cRate.onChange = [this]
    {
        if (updating || cRate.getSelectedId() <= 0 || ! ctx.project.isOpen())
            return;
        ctx.project.set ("sample_rate", cRate.getSelectedId());
        ctx.ensureLibrary ([] (bool) {});
        if (ctx.stateChanged)
            ctx.stateChanged();
    };
    loadKnown();
}

SourcePage::~SourcePage()
{
    scanJob.reset();   // kills a running scan child and stops its thread
    closeEditor();
}

juce::String SourcePage::instruction() const
{
    if (! ctx.usePlugin())
        return "Choose Hardware to capture a real unit through an audio interface, or Plugin to capture a plugin.";
    if (ctx.plugin == nullptr)
        return "Pick the compressor plugin in the list (its editor opens by itself), and set the sample rate.";
    return "Plugin loaded. Adjust its editor if you want a particular starting state, then press Next.";
}

bool SourcePage::isDone() const
{
    return ctx.project.isOpen() && (! ctx.usePlugin() || ctx.plugin != nullptr);
}

void SourcePage::onShow()
{
    const juce::ScopedValueSetter<bool> g (updating, true);
    (ctx.usePlugin() ? tPlugin : tHardware).setToggleState (true, juce::dontSendNotification);
    cRate.setSelectedId (ctx.project.sampleRate(), juce::dontSendNotification);
    updateVisibility();
    rebuildList();
    showInfo();
    if (ctx.usePlugin() && ctx.plugin != nullptr && editor == nullptr)
        openEditor();
    if (ctx.usePlugin())
        ctx.ensureLibrary ([] (bool) {});
}

void SourcePage::setUsePlugin (bool b)
{
    if (ctx.busy || ! ctx.project.isOpen())
        return;
    ctx.project.setUsePlugin (b);
    if (! b)
        closeEditor();
    updateVisibility();
    showInfo();
    if (b && ctx.plugin != nullptr)
        openEditor();
    if (ctx.stateChanged)
        ctx.stateChanged();
}

void SourcePage::updateVisibility()
{
    const bool p = ctx.usePlugin();
    for (auto* c : std::initializer_list<juce::Component*> { &lRate, &lFilter, &eFilter, &scanStatus, &cRate, &table, &bScan,
                                                             &bCancelScan, &bResetBlacklist, &bChoose, &bEditor })
        c->setVisible (p);
    bEditor.setEnabled (ctx.plugin != nullptr);
    bScan.setEnabled (scanJob == nullptr);
    bCancelScan.setEnabled (scanJob != nullptr && ! scanCancelled);
}

void SourcePage::loadKnown()
{
    all = wizard::loadPluginEntries (ctx.pluginCacheFile());
    for (auto& v : wizard::quickValidationEntries())
    {
        bool have = false;
        for (auto& k : all)
            have = have || (k.path == v.path && k.identifier == v.identifier);
        if (! have)
            all.push_back (v);
    }
    std::sort (all.begin(), all.end(), [] (const wizard::PluginEntry& a, const wizard::PluginEntry& b)
               { return a.name.compareIgnoreCase (b.name) < 0; });
    scanStatus.setText (juce::String ((int) all.size()) + " plugin(s) known"
                        + (wizard::clapSupported() ? " (VST3 + CLAP)" : " (VST3)"),
                        juce::dontSendNotification);
    rebuildList();
}

void SourcePage::rebuildList()
{
    const juce::ScopedValueSetter<bool> guard (updating, true);
    const auto filter = eFilter.getText().trim();
    shown.clear();
    int selected = -1;
    for (int i = 0; i < (int) all.size(); ++i)
    {
        const auto& e = all[(size_t) i];
        if (filter.isNotEmpty() && ! (e.name.containsIgnoreCase (filter) || e.vendor.containsIgnoreCase (filter)
                                      || e.path.containsIgnoreCase (filter) || e.format.containsIgnoreCase (filter)))
            continue;
        if (ctx.plugin != nullptr && e.identifier == ctx.plugin->getEntry().identifier && e.path == ctx.plugin->getEntry().path)
            selected = (int) shown.size();
        shown.push_back (i);
    }
    table.updateContent();
    if (selected >= 0)
        table.selectRow (selected, true, false);
    else
        table.deselectAllRows();
    table.repaint();
}

void SourcePage::paintRowBackground (juce::Graphics& g, int, int, int, bool selected)
{
    g.fillAll (selected ? skin::selection : juce::Colour (0xff121212));
}

void SourcePage::paintCell (juce::Graphics& g, int row, int col, int w, int h, bool)
{
    if (! juce::isPositiveAndBelow (row, (int) shown.size()))
        return;
    const auto& e = all[(size_t) shown[(size_t) row]];
    g.setColour (juce::Colours::white);
    g.drawText (col == 1 ? e.name : col == 2 ? e.vendor : e.format, 4, 0, w - 6, h, juce::Justification::centredLeft, true);
}

void SourcePage::selectedRowsChanged (int lastRow)
{
    if (updating || lastRow < 0 || lastRow >= (int) shown.size())
        return;
    const auto e = all[(size_t) shown[(size_t) lastRow]];
    juce::Component::SafePointer<SourcePage> self (this);
    // Load after the table's own callback has returned.
    juce::MessageManager::callAsync ([self, e]
    {
        if (self != nullptr)
            self->choosePlugin (e);
    });
}

void SourcePage::scan()
{
    if (scanJob != nullptr)
        return;
    ctx.log ("Scanning plugins out of process: " + wizard::pluginSearchPaths().toString()
             + (wizard::clapSupported() ? " | " + wizard::clapSearchFolders().joinIntoString (";") : juce::String()));
    scanFound = 0;
    scanCancelled = false;
    scanStatus.setText ("Scanning... (0 found)", juce::dontSendNotification);
    scanJob = std::make_unique<wizard::PluginScanJob> (juce::File::getSpecialLocation (juce::File::currentExecutableFile),
                                                       ctx.pluginCacheFile(), ctx.pluginDeadMansFile());
    scanJob->onLine = [this] (const juce::String& line)
    {
        if (line.startsWith ("FOUND "))
        {
            scanFound = line.fromFirstOccurrenceOf ("FOUND ", false, false).getIntValue();
            scanStatus.setText ("Scanning... (" + juce::String (scanFound) + " found)", juce::dontSendNotification);
        }
        else if (line.startsWith ("blacklisted:") || line.startsWith ("scan failed:") || line.startsWith ("scan process")
                 || line.startsWith ("could not") || line.startsWith ("scan error"))
            ctx.log (line);
    };
    scanJob->onDone = [this] (bool ok, int launches)
    {
        juce::Component::SafePointer<SourcePage> sp (this);
        juce::MessageManager::callAsync ([sp, ok, launches]
        {
            auto safe = sp;
            if (safe == nullptr)
                return;
            safe->scanJob.reset();
            safe->loadKnown();
            safe->updateVisibility();
            safe->ctx.log (juce::String (ok ? "Scan done: "
                                            : safe->scanCancelled ? "Scan cancelled (partial list): "
                                                                  : "Scan INCOMPLETE (child kept failing): ")
                           + juce::String ((int) safe->all.size()) + " plugin(s), " + juce::String (launches) + " launch(es).");
            if (safe->ctx.stateChanged)
                safe->ctx.stateChanged();
        });
    };
    updateVisibility();
    if (ctx.stateChanged)
        ctx.stateChanged();
    scanJob->start();
}

void SourcePage::choose()
{
    chooser = std::make_unique<juce::FileChooser> ("Choose a plugin file (.vst3 or .clap)",
                                                   ctx.plugin != nullptr ? juce::File (ctx.plugin->getEntry().path) : juce::File(),
                                                   "*.vst3;*.clap");
    chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles
                              | juce::FileBrowserComponent::canSelectDirectories,
                          [this] (const juce::FileChooser& fc)
                          {
                              if (fc.getResult() == juce::File())
                                  return;
                              wizard::PluginEntry e;
                              juce::String err;
                              if (wizard::entryFromFile (fc.getResult(), e, err))
                                  choosePlugin (e);
                              else
                                  info.setText ("Cannot use that file: " + err, juce::dontSendNotification);
                          });
}

void SourcePage::choosePlugin (const wizard::PluginEntry& e)
{
    if (ctx.busy || ! ctx.project.isOpen())
        return;
    if (ctx.plugin != nullptr && ctx.plugin->getEntry().identifier == e.identifier && ctx.plugin->getEntry().path == e.path)
    {
        openEditor();
        return;
    }
    closeEditor();
    info.setText ("Loading " + e.name + "...", juce::dontSendNotification);
    juce::String err;
    if (! ctx.loadPlugin (e, {}, false, err))
    {
        ctx.log ("Plugin load failed: " + err);
        info.setText ("Plugin load failed: " + err, juce::dontSendNotification);
        if (ctx.stateChanged)
            ctx.stateChanged();
        return;
    }
    showInfo();
    openEditor();
    rebuildList();
    if (ctx.stateChanged)
        ctx.stateChanged();
}

void SourcePage::showInfo()
{
    updateVisibility();
    if (! ctx.usePlugin())
    {
        info.setText ("Hardware source: the next step selects the audio device and channels.", juce::dontSendNotification);
        return;
    }
    if (ctx.plugin == nullptr)
    {
        info.setText ("No plugin loaded.", juce::dontSendNotification);
        return;
    }
    auto& p = *ctx.plugin;
    const auto e = p.getEntry();
    const int lat = p.getLatencySamples();
    info.setText ("Name: " + e.name + "   Vendor: " + e.vendor + "   Version: " + e.version + "   Format: " + e.format + "\n"
                  + "Path: " + e.path + "\n"
                  + "Channels (default layout): " + juce::String (p.getDefaultNumInputs()) + " in / "
                  + juce::String (p.getDefaultNumOutputs()) + " out   Reported latency: " + juce::String (lat) + " samples\n"
                  + "Parameters: " + juce::String ((int) p.getParameters().size()) + "   Editor: "
                  + (p.hasEditor() ? "plugin editor" : "generic"),
                  juce::dontSendNotification);
}

void SourcePage::openEditor()
{
    if (ctx.plugin == nullptr)
        return;
    if (editor != nullptr)
    {
        editor->toFront (true);
        return;
    }
    juce::Component::SafePointer<SourcePage> self (this);
    editor = std::make_unique<PluginEditorWindow> (*ctx.plugin, ctx.plugin->getEntry().name, [self]
    {
        // Delete the window after its own callback has returned.
        juce::MessageManager::callAsync ([self]
        {
            if (self != nullptr)
            {
                self->closeEditor();
                self->ctx.savePluginState();
                self->showInfo();
            }
        });
    });
}

void SourcePage::closeEditor()
{
    editor.reset();
}

void SourcePage::resized()
{
    auto r = getLocalBounds().reduced (10);
    auto row = r.removeFromTop (26);
    tHardware.setBounds (row.removeFromLeft (230));
    tPlugin.setBounds (row.removeFromLeft (300));
    r.removeFromTop (8);
    auto line = r.removeFromTop (26);
    lFilter.setBounds (line.removeFromLeft (50));
    bEditor.setBounds (line.removeFromRight (110));
    line.removeFromRight (6);
    bChoose.setBounds (line.removeFromRight (110));
    line.removeFromRight (6);
    bScan.setBounds (line.removeFromRight (60));
    line.removeFromRight (6);
    eFilter.setBounds (line);
    r.removeFromTop (6);
    auto bottom = r.removeFromBottom (80);
    info.setBounds (bottom.removeFromTop (60));
    line = bottom;
    lRate.setBounds (line.removeFromLeft (90));
    cRate.setBounds (line.removeFromLeft (120));
    line.removeFromLeft (10);
    bCancelScan.setBounds (line.removeFromLeft (100));
    line.removeFromLeft (6);
    bResetBlacklist.setBounds (line.removeFromLeft (120));
    line.removeFromLeft (10);
    scanStatus.setBounds (line);
    table.setBounds (r);
}

//==============================================================================
// AudioPage

AudioPage::AudioPage (AppContext& c)
    : WizardPage (c),
      selector (c.deviceManager, 0, 256, 0, 256, false, false, false, false)
{
    addAndMakeVisible (selector);
    for (auto* l : { &lOut, &lIn, &lOut2, &lIn2 })
        addAndMakeVisible (l);
    addAndMakeVisible (cOut);
    addAndMakeVisible (cIn);
    addAndMakeVisible (cOut2);
    addAndMakeVisible (cIn2);
    addAndMakeVisible (info);
    info.setJustificationType (juce::Justification::topLeft);
    cOut.onChange = [this] { if (! updating) applyChannels(); };
    cIn.onChange = [this] { if (! updating) applyChannels(); };
    cOut2.onChange = [this] { if (! updating) applyChannels(); };
    cIn2.onChange = [this] { if (! updating) applyChannels(); };
    ctx.deviceManager.addChangeListener (this);
}

AudioPage::~AudioPage()
{
    ctx.deviceManager.removeChangeListener (this);
}

void AudioPage::resized()
{
    auto r = getLocalBounds().reduced (6);
    selector.setBounds (r.removeFromTop (juce::jmin (r.getHeight() - 180, 330)));
    r.removeFromTop (6);
    auto row = r.removeFromTop (26);
    lOut.setBounds (row.removeFromLeft (110));
    cOut.setBounds (row.removeFromLeft (220));
    row.removeFromLeft (20);
    lIn.setBounds (row.removeFromLeft (100));
    cIn.setBounds (row.removeFromLeft (220));
    r.removeFromTop (4);
    row = r.removeFromTop (26);
    lOut2.setBounds (row.removeFromLeft (110));
    cOut2.setBounds (row.removeFromLeft (220));
    row.removeFromLeft (20);
    lIn2.setBounds (row.removeFromLeft (100));
    cIn2.setBounds (row.removeFromLeft (220));
    r.removeFromTop (6);
    info.setBounds (r);
}

void AudioPage::changeListenerCallback (juce::ChangeBroadcaster*)
{
    refresh();
    ctx.saveConfig();
}

static int firstActive (const juce::BigInteger& m)
{
    return m.isZero() ? 0 : m.findNextSetBit (0);
}

void AudioPage::refresh()
{
    const juce::ScopedValueSetter<bool> guard (updating, true);
    auto* dev = ctx.deviceManager.getCurrentAudioDevice();
    cOut.clear (juce::dontSendNotification);
    cIn.clear (juce::dontSendNotification);
    cOut2.clear (juce::dontSendNotification);
    cIn2.clear (juce::dontSendNotification);
    cOut2.addItem ("none (mono unit)", kNoSecond);
    cIn2.addItem ("none (mono unit)", kNoSecond);
    if (dev == nullptr)
    {
        info.setText ("No audio device open.", juce::dontSendNotification);
    }
    else
    {
        auto on = dev->getOutputChannelNames();
        auto in = dev->getInputChannelNames();
        for (int i = 0; i < on.size(); ++i)
            cOut.addItem (juce::String (i + 1) + ": " + on[i], i + 1);
        for (int i = 0; i < in.size(); ++i)
            cIn.addItem (juce::String (i + 1) + ": " + in[i], i + 1);
        ctx.outChannel = firstActive (dev->getActiveOutputChannels());
        ctx.inChannel = firstActive (dev->getActiveInputChannels());
        cOut.setSelectedId (ctx.outChannel + 1, juce::dontSendNotification);
        cIn.setSelectedId (ctx.inChannel + 1, juce::dontSendNotification);
        // The second pair (stereo link take): the second active channel, if any.
        for (int i = 0; i < on.size(); ++i)
            cOut2.addItem (juce::String (i + 1) + ": " + on[i], i + 1);
        for (int i = 0; i < in.size(); ++i)
            cIn2.addItem (juce::String (i + 1) + ": " + in[i], i + 1);
        auto second = [] (const juce::BigInteger& m, int first) { return m.findNextSetBit (first + 1); };
        ctx.outChannel2 = second (dev->getActiveOutputChannels(), ctx.outChannel);
        ctx.inChannel2 = second (dev->getActiveInputChannels(), ctx.inChannel);
        cOut2.setSelectedId (ctx.outChannel2 >= 0 ? ctx.outChannel2 + 1 : kNoSecond, juce::dontSendNotification);
        cIn2.setSelectedId (ctx.inChannel2 >= 0 ? ctx.inChannel2 + 1 : kNoSecond, juce::dontSendNotification);

        const double sr = dev->getCurrentSampleRate();
        auto ms = [sr] (int s) { return juce::String (1000.0 * s / sr, 2); };
        info.setText ("Device type: " + dev->getTypeName() + "   Device: " + dev->getName() + "\n"
                      + "Sample rate: " + juce::String (sr, 0) + " Hz   Buffer size: "
                      + juce::String (dev->getCurrentBufferSizeSamples()) + " samples\n"
                      + "Reported latency: in " + juce::String (dev->getInputLatencyInSamples()) + " samples ("
                      + ms (dev->getInputLatencyInSamples()) + " ms), out " + juce::String (dev->getOutputLatencyInSamples())
                      + " samples (" + ms (dev->getOutputLatencyInSamples()) + " ms)\n"
                      + "Mono capture: one output channel plays, one input channel records. "
                      + "Stereo unit (Channels = 2 on the Unit page): also pick a second output / input channel "
                      + "for the stereo link take (left on 1, right on 2); with 'none' that take is not offered.",
                      juce::dontSendNotification);
        if (ctx.project.isOpen() && ! ctx.project.usePlugin() && ctx.project.sampleRate() != (int) std::lround (sr))
            ctx.project.set ("sample_rate", (int) std::lround (sr));
    }
    if (isShowing() && ctx.project.isOpen() && ! ctx.project.usePlugin())
        ctx.ensureLibrary ([] (bool) {});
    if (ctx.stateChanged)
        ctx.stateChanged();
}

void AudioPage::applyChannels()
{
    auto setup = ctx.deviceManager.getAudioDeviceSetup();
    setup.useDefaultInputChannels = false;
    setup.useDefaultOutputChannels = false;
    setup.inputChannels.clear();
    setup.outputChannels.clear();
    setup.inputChannels.setBit (juce::jmax (0, cIn.getSelectedId() - 1));
    setup.outputChannels.setBit (juce::jmax (0, cOut.getSelectedId() - 1));
    // The device reports active channels as a mask, read back lowest first: a second channel at or
    // below the first would swap the roles and move the mono takes, so it is refused.
    auto second = [this] (juce::ComboBox& c2, juce::ComboBox& c1, juce::BigInteger& mask, const char* what)
    {
        const int id = c2.getSelectedId();
        if (id == kNoSecond || id <= 0)
            return;
        if (id <= c1.getSelectedId())
        {
            ctx.log (juce::String ("Audio: the 2nd ") + what + " must be a higher channel than the first; ignored");
            c2.setSelectedId (kNoSecond, juce::dontSendNotification);
            return;
        }
        mask.setBit (id - 1);
    };
    second (cIn2, cIn, setup.inputChannels, "input");
    second (cOut2, cOut, setup.outputChannels, "output");
    const auto err = ctx.deviceManager.setAudioDeviceSetup (setup, true);
    if (err.isNotEmpty())
        ctx.log ("Audio: " + err);
}
