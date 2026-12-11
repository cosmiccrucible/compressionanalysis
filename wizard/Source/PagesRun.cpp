#include "Pages.h"
#include "Skin.h"
#include <cmath>

namespace
{
    // A take recorded with the compressor switched out (e.g. dist_out, the bypass reference).
    bool compressorOut (const wizard::PlanTake& t) { return t.settings["compressor"].toString() == "out"; }
    constexpr double kOutMaxGrDb = 1.0;   // more GR than this with the compressor out: it is probably still in
}

//==============================================================================
// LoopPage

LoopPage::LoopPage (AppContext& c) : WizardPage (c), panel (c)
{
    addAndMakeVisible (bRun);
    addAndMakeVisible (bStop);
    addAndMakeVisible (panel);
    addAndMakeVisible (result);
    result.setJustificationType (juce::Justification::topLeft);
    bStop.onClick = [this] { panel.abort(); };
    bRun.onClick = [this] { run(); };
}

juce::String LoopPage::instruction() const
{
    if (ctx.usePlugin())
        return "The wizard puts the plugin in bypass and measures it; this runs by itself. Press Next when the verdict is green or amber.";
    return "Patch the chosen output to the chosen input with a cable, or through the unit in HARD BYPASS. Then press Run loop test.";
}

void LoopPage::resized()
{
    auto r = getLocalBounds().reduced (10);
    auto b = r.removeFromTop (28);
    bRun.setBounds (b.removeFromLeft (140));
    b.removeFromLeft (8);
    bStop.setBounds (b.removeFromLeft (80));
    r.removeFromTop (8);
    panel.setBounds (r.removeFromTop (74));
    r.removeFromTop (10 + 40);
    result.setBounds (r);
}

void LoopPage::paint (juce::Graphics& g)
{
    if (verdictText.isNotEmpty())
    {
        auto r = getLocalBounds().reduced (10);
        r.removeFromTop (28 + 8 + 74 + 10);
        auto box = r.removeFromTop (34);
        g.setColour (verdictColour);
        g.fillRoundedRectangle (box.toFloat(), 4.0f);
        g.setColour (juce::Colours::black);
        g.drawText (verdictText, box, juce::Justification::centred);
    }
}

void LoopPage::onShow()
{
    ctx.syncSession (&panel);
    ctx.ensureLibrary ([this] (bool ok)
    {
        if (! ok || running)
            return;
        if (ctx.loopOk())
            showResult();
        else if (ctx.usePlugin() && ctx.plugin != nullptr)
            run();
    });
}

void LoopPage::run()
{
    if (running || ! ctx.project.isOpen())
        return;
    ctx.syncSession (&panel);
    ctx.ensureLibrary ([this] (bool ok)
    {
        if (! ok || running)
        {
            if (! ok)
                result.setText ("The probe files are not ready.", juce::dontSendNotification);
            return;
        }
        running = true;
        verdictText.clear();
        result.setText ("Running the loop test...", juce::dontSendNotification);
        repaint();
        ctx.setBusy (true);
        if (ctx.stateChanged)
            ctx.stateChanged();
        ctx.session.runLoopTest ([this] (bool, const juce::String& msg)
        {
            running = false;
            ctx.setBusy (false);
            if (ctx.session.loopJson().existsAsFile())
                showResult();
            else
                result.setText (msg, juce::dontSendNotification);
            if (ctx.stateChanged)
                ctx.stateChanged();
        });
    });
}

void LoopPage::showResult()
{
    const auto v = juce::JSON::parse (ctx.session.loopJson());
    if (! v.isObject())
    {
        result.setText ("Cannot read " + ctx.session.loopJson().getFullPathName(), juce::dontSendNotification);
        return;
    }
    juce::String s;
    auto num = [&] (const char* k, const char* label, const char* unit, int dp)
    {
        if (v.hasProperty (k))
            s << label << ": " << juce::String ((double) v[k], dp) << " " << unit << "\n";
    };
    num ("latency_samples", "Latency", "samples", 0);
    num ("latency_ms", "Latency", "ms", 2);
    num ("drift_ppm", "Drift", "ppm", 2);
    num ("loop_gain_db", "Loop gain", "dB", 2);
    num ("noise_floor_db", "Noise floor", "dBFS", 1);
    num ("peak_db", "Peak", "dBFS", 1);
    num ("headroom_db", "Headroom", "dB", 1);
    num ("snr_db", "SNR", "dB", 1);
    s << "Clipped: " << (v["clipped"] ? "yes" : "no") << "\n";
    const auto verdict = v["verdict"].toString();
    if (auto* arr = v["reasons"].getArray())
        for (auto& r : *arr)
            s << " - " << r.toString() << "\n";
    result.setText (s, juce::dontSendNotification);
    verdictText = "Verdict: " + verdict.toUpperCase();
    verdictColour = verdict == "ok" ? juce::Colours::limegreen : verdict == "warn" ? juce::Colours::orange : juce::Colours::red;
    repaint();
}

//==============================================================================
// SessionPage

SessionPage::SessionPage (AppContext& c) : WizardPage (c), panel (c)
{
    addAndMakeVisible (table);
    table.getHeader().addColumn ("#", 1, 30);
    table.getHeader().addColumn ("Take", 2, 150);
    table.getHeader().addColumn ("Purpose", 3, 230);
    table.getHeader().addColumn ("Settings", 4, 250);
    table.getHeader().addColumn ("Status", 5, 130);
    table.getHeader().addColumn ("Time", 6, 60);
    table.getHeader().addColumn ("Use", 7, 40);
    table.setHeaderHeight (22);
    table.setRowHeight (20);
    notice.setColour (juce::Label::textColourId, juce::Colours::orange);
    for (auto* l : { &progressLabel, &notice, &cardTitle, &cardText })
        addAndMakeVisible (l);
    cardText.setJustificationType (juce::Justification::topLeft);
    addAndMakeVisible (progressBar);
    for (auto* b : { &bStart, &bPause, &bStop, &bRetake, &bKnobs, &bRecheck, &bRecord, &bNextTake, &bSkip })
        addAndMakeVisible (b);
    addAndMakeVisible (panel);

    bStart.onClick = [this] { startRun(); };
    bRetake.onClick = [this]
    {
        const auto& takes = ctx.session.plan().takes;
        const int row = table.getSelectedRow();
        if (ctx.session.autoRunning() || ! juce::isPositiveAndBelow (row, (int) takes.size()))
            return;
        const auto& t = takes[(size_t) row];
        juce::String why;
        if (! ctx.session.retakeAllowed (t, why))
        {
            userNotice = "Cannot retake " + t.id + ": " + why + ".";
            refresh();
            return;
        }
        if (ctx.plugin == nullptr)
        {
            userNotice = "No plugin is loaded. Choose one on the Source page.";
            refresh();
            return;
        }
        userNotice.clear();
        ctx.syncSession (&panel);
        ctx.setBusy (true);
        ctx.session.startAutoFor (t.id);
        refresh();
    };
    bPause.onClick = [this]
    {
        if (ctx.session.autoPaused())
            ctx.session.resume();
        else
            ctx.session.pause();
        refresh();
    };
    bStop.onClick = [this]
    {
        if (ctx.session.autoRunning())
            ctx.session.stop();
        else if (stage == Stage::Resting)
        {
            stage = Stage::Checked;          // cancel the rest period
            hwBusy = false;
            ctx.setBusy (false);
            refresh();
        }
        else
            panel.abort();
    };
    bKnobs.onClick = [this] { stage = Stage::Calibrating; cardCalibrate(); };
    bRecheck.onClick = [this] { cardCalibrate(); };
    bRecord.onClick = [this] { cardRecord(); };
    bNextTake.onClick = [this] { stage = Stage::Idle; cardId.clear(); refresh(); };
    bSkip.onClick = [this]
    {
        if (auto* t = cardTake())
        {
            ctx.project.setTakeStatus (t->id, wizard::TakeStatus::Skipped, "skipped by the user");
            stage = Stage::Idle;
            cardId.clear();
            refresh();
        }
    };

    ctx.session.onChanged = [this] { refresh(); };
    ctx.session.onAutoFinished = [this]
    {
        ctx.setBusy (false);
        refresh();
        if (ctx.stateChanged)
            ctx.stateChanged();
        // Every required take is done: go straight to Results, which builds the model and opens the report.
        if (isDone() && ctx.autoOpenReport && ctx.showResults)
        {
            auto alive = ctx.ctxAlive;
            juce::MessageManager::callAsync ([this, alive] { if (*alive && ! ctx.busy && isDone() && ctx.showResults) ctx.showResults(); });
        }
    };
}

juce::String SessionPage::instruction() const
{
    if (ctx.usePlugin())
        return "Tick the optional takes you want, then press Start. The wizard sets every knob, calibrates and records all takes by itself.";
    return "Follow the card below for each take: set the knobs, check the calibration, record. Analysis runs in the background.";
}

void SessionPage::onShow()
{
    ctx.syncSession (&panel);
    juce::String err;
    if (ctx.session.plan().takes.empty() && ctx.project.planFile().existsAsFile())
        ctx.session.loadPlan (err);
    ctx.session.refreshSessionProbes();
    table.updateContent();
    startTimerHz (4);
    refresh();
}

void SessionPage::timerCallback()
{
    if (stage == Stage::Resting)
    {
        if (juce::Time::getMillisecondCounterHiRes() >= restEndMs)
            cardDoRecord();
        else if (++tick % 4 == 0)
            cardUpdate();
        return;
    }
    if (++tick % 4 == 0)
        refresh();
}

double SessionPage::restSeconds() const
{
    const auto rel = ctx.project.questionnaire()["release"];
    return ((bool) rel["auto"] || (bool) rel["opto"]) ? 60.0 : 5.0;   // opto / auto units need longer to recover
}

const wizard::PlanTake* SessionPage::cardTake() const
{
    return cardId.isEmpty() ? nullptr : ctx.session.plan().find (cardId);
}

void SessionPage::paintRowBackground (juce::Graphics& g, int row, int, int, bool selected)
{
    g.fillAll (selected ? skin::selection : (row % 2 ? juce::Colour (0xff121212) : juce::Colour (0xff0e0e0e)));
}

void SessionPage::paintCell (juce::Graphics& g, int row, int col, int w, int h, bool)
{
    const auto& takes = ctx.session.plan().takes;
    if (! juce::isPositiveAndBelow (row, (int) takes.size()))
        return;
    const auto& t = takes[(size_t) row];
    const auto st = ctx.session.status (t);
    juce::String why;
    const bool locked = ! ctx.session.canStart (t, why) && st == wizard::TakeStatus::Pending;
    juce::String text;
    switch (col)
    {
        case 1: text = juce::String (t.index); break;
        case 2: text = t.id; break;
        case 3: text = t.purpose; break;
        case 4: text = ctx.session.settingsSummary (t, true); break;
        case 5:
            text = wizard::toString (st);
            if (st == wizard::TakeStatus::Failed || st == wizard::TakeStatus::Skipped)
                text << ": " << ctx.project.takeMessage (t.id);
            else if (st == wizard::TakeStatus::Done && ctx.project.takeMessage (t.id).isNotEmpty())
                text << (ctx.project.takeMessage (t.id).startsWith ("calibration") ? " (" : " (warning: ")
                     << ctx.project.takeMessage (t.id) << ")";
            else if (st == wizard::TakeStatus::Pending && ctx.project.takeMessage (t.id).isNotEmpty())
                text << ": " << ctx.project.takeMessage (t.id);
            else if (locked)
                text = "waiting (phase 2)";
            break;
        case 6:
        {
            const double actual = (double) ctx.project.takeField (t.id, "duration_s");
            const double secs = (st == wizard::TakeStatus::Done || st == wizard::TakeStatus::Analysing) && actual > 0.0 ? actual : t.estDuration;
            text = secs >= 90.0 ? juce::String (secs / 60.0, 1) + "m" : juce::String ((int) std::lround (secs)) + "s";
            break;
        }
        default: break;
    }
    juce::Colour colour = juce::Colours::white;
    if (locked || (t.optional && ! ctx.project.takeSelected (t.id, t.defaultSelected)))
        colour = juce::Colours::grey;
    else if (st == wizard::TakeStatus::Done)
        colour = juce::Colours::lightgreen;
    else if (st == wizard::TakeStatus::Failed)
        colour = juce::Colours::salmon;
    else if (st == wizard::TakeStatus::Running || st == wizard::TakeStatus::Analysing)
        colour = juce::Colours::yellow;
    g.setColour (colour);
    g.drawText (text, 4, 0, w - 6, h, juce::Justification::centredLeft, true);
}

juce::String SessionPage::getCellTooltip (int row, int col)
{
    const auto& takes = ctx.session.plan().takes;
    if (col != 4 || ! juce::isPositiveAndBelow (row, (int) takes.size()))
        return {};
    return ctx.session.settingsSummary (takes[(size_t) row]);
}

juce::Component* SessionPage::refreshComponentForCell (int row, int col, bool, juce::Component* existing)
{
    struct UseToggle : juce::ToggleButton
    {
        int row = -1;
    };
    const auto& takes = ctx.session.plan().takes;
    if (col != 7 || ! juce::isPositiveAndBelow (row, (int) takes.size()) || ! takes[(size_t) row].optional)
    {
        delete existing;
        return nullptr;
    }
    auto* t = dynamic_cast<UseToggle*> (existing);
    if (t == nullptr)
    {
        delete existing;
        t = new UseToggle();
    }
    t->row = row;
    t->setToggleState (ctx.project.takeSelected (takes[(size_t) row].id, takes[(size_t) row].defaultSelected), juce::dontSendNotification);
    t->setEnabled (! ctx.session.autoRunning() && ! hwBusy);
    t->onClick = [this, t] { toggleUse (t->row); };
    return t;
}

void SessionPage::toggleUse (int row)
{
    const auto& takes = ctx.session.plan().takes;
    if (! juce::isPositiveAndBelow (row, (int) takes.size()) || ctx.session.autoRunning() || hwBusy)
        return;
    const auto& t = takes[(size_t) row];
    ctx.project.setTakeSelected (t.id, ! ctx.project.takeSelected (t.id, t.defaultSelected));   // saved in project.json
    ctx.session.refreshSessionProbes();   // a newly ticked take may need a probe the loaded generation lacks
    refresh();
}

void SessionPage::selectedRowsChanged (int lastRow)
{
    // Hardware: choosing a row makes it the card's take (retake or out-of-order).
    const auto& takes = ctx.session.plan().takes;
    if (ctx.usePlugin() || hwBusy || ! juce::isPositiveAndBelow (lastRow, (int) takes.size()))
        return;
    const auto& t = takes[(size_t) lastRow];
    juce::String why;
    if (! ctx.session.retakeAllowed (t, why))
    {
        userNotice = "Take " + t.id + " cannot be selected now: " + why + ".";
        refresh();
        return;
    }
    userNotice.clear();
    cardStart (t);
    refresh();
}

void SessionPage::startRun()
{
    if (ctx.usePlugin() && ctx.plugin == nullptr)
    {
        userNotice = "No plugin is loaded. Choose one on the Source page first.";
        refresh();
        return;
    }
    userNotice.clear();
    ctx.syncSession (&panel);
    ctx.setBusy (true);
    ctx.session.startAuto();
    refresh();
}

void SessionPage::cardStart (const wizard::PlanTake& t)
{
    cardId = t.id;
    calib = {};
    juce::String why;
    if (! ctx.session.canStart (t, why))
        stage = Stage::Waiting;
    else
        stage = Stage::SetKnobs;
}

void SessionPage::cardCalibrate()
{
    auto* t = cardTake();
    if (t == nullptr || hwBusy)
        return;
    hwBusy = true;
    ctx.setBusy (true);
    stage = Stage::Calibrating;
    const auto id = t->id;
    ctx.syncSession (&panel);
    ctx.session.calibrate (*t, [this, id] (wizard::CalibResult c)
    {
        hwBusy = false;
        ctx.setBusy (false);
        if (cardId == id)
        {
            calib = c;
            stage = Stage::Checked;
        }
        refresh();
        if (ctx.stateChanged)
            ctx.stateChanged();
    });
    refresh();
}

void SessionPage::cardRecord()
{
    auto* t = cardTake();
    if (t == nullptr)
        return;
    if (stage == Stage::Resting)
    {
        cardDoRecord();   // "Skip rest"
        return;
    }
    if (hwBusy)
        return;
    // Rest first: the calibration tone has just driven the unit; let it settle (longer for opto / auto).
    // No GR is expected with the compressor out: only GR (the compressor is still in) or a real failure
    // (no markers / no signal / clipping) makes the take an override.
    restOverride = compressorOut (*t) && ! calib.suggestNull ? calib.grDb > kOutMaxGrDb : calib.verdict == "fail";
    restEndMs = juce::Time::getMillisecondCounterHiRes() + restSeconds() * 1000.0;
    stage = Stage::Resting;
    hwBusy = true;
    ctx.setBusy (true);
    tick = 0;
    refresh();
}

void SessionPage::cardDoRecord()
{
    auto* t = cardTake();
    if (t == nullptr || stage != Stage::Resting)
        return;
    stage = Stage::Recording;
    const bool override_ = restOverride;
    ctx.syncSession (&panel);
    ctx.session.recordTake (*t, calib, override_, [this] (bool ok, const juce::String&)
    {
        hwBusy = false;
        ctx.setBusy (false);
        stage = ok ? Stage::Recorded : Stage::SetKnobs;   // the failure text comes from the session (lastFailure)
        refresh();
        if (ctx.stateChanged)
            ctx.stateChanged();
    });
    refresh();
}

void SessionPage::refresh()
{
    if (ctx.stateChanged)
        ctx.stateChanged();
    table.updateContent();
    table.repaint();
    const auto p = ctx.session.progress();
    progressValue = p.total > 0 ? (double) (p.done + p.failed + p.skipped) / (double) p.total : 0.0;
    juce::String eta = p.remainingS >= 90.0 ? juce::String (p.remainingS / 60.0, 1) + " min" : juce::String ((int) p.remainingS) + " s";
    progressLabel.setText (juce::String (p.done) + " of " + juce::String (p.total) + " takes done"
                               + (p.failed > 0 ? ", " + juce::String (p.failed) + " failed" : juce::String())
                               + (p.skipped > 0 ? ", " + juce::String (p.skipped) + " skipped" : juce::String())
                               + (ctx.session.analysesBusy() ? "   (analysing in the background)" : juce::String())
                               + "   estimated time left: " + eta,
                           juce::dontSendNotification);

    // Priority: a phase-2 failure, the user's last action message, then the memory-screen verdict.
    notice.setText (ctx.session.phase2Error().isNotEmpty() ? "Phase-2 probes failed: " + ctx.session.phase2Error() + " (Start retries)"
                    : userNotice.isNotEmpty() ? userNotice
                    : ctx.session.replanRunning() ? juce::String ("Revising the plan after the memory screen...")
                    : ctx.session.screenNotice(),
                    juce::dontSendNotification);

    const bool plugin = ctx.usePlugin();
    panel.setPluginMode (plugin);
    for (auto* b : { &bStart, &bPause, &bRetake })
        b->setVisible (plugin);
    for (auto* b : { &bKnobs, &bRecheck, &bRecord, &bNextTake, &bSkip })
        b->setVisible (! plugin);
    cardTitle.setVisible (! plugin);
    cardText.setVisible (! plugin);

    if (plugin)
    {
        const bool running = ctx.session.autoRunning();
        juce::String why;
        bStart.setEnabled (! running && ctx.session.nextPending() != nullptr && ctx.loopOk());
        bStart.setButtonText (ctx.session.nextPending() != nullptr && p.failed > 0 && p.done > 0 ? "Start (retries failed takes)" : "Start");
        bPause.setEnabled (running);
        bPause.setButtonText (ctx.session.autoPaused() ? "Resume" : "Pause");
        bStop.setEnabled (running);
        {
            const auto& takes = ctx.session.plan().takes;
            const int row = table.getSelectedRow();
            bool can = false;
            if (! running && juce::isPositiveAndBelow (row, (int) takes.size()))
            {
                const auto& t = takes[(size_t) row];
                const auto st = ctx.session.status (t);
                juce::String w;
                can = (st == wizard::TakeStatus::Done || st == wizard::TakeStatus::Failed || ctx.session.hasRecording (t))
                      && ctx.session.retakeAllowed (t, w) && ctx.loopOk();
            }
            bRetake.setEnabled (can);
        }
        return;
    }

    // Hardware card.
    if (cardId.isEmpty() && ! hwBusy)
        if (const auto* n = ctx.session.nextPending())
            cardStart (*n);
    if (stage == Stage::Waiting && ! hwBusy)
        if (auto* t = cardTake())
        {
            juce::String why;
            if (ctx.session.canStart (*t, why))
                stage = Stage::SetKnobs;
        }
    cardUpdate();
}

void SessionPage::cardUpdate()
{
    const auto* t = cardTake();
    bKnobs.setEnabled (false);
    bRecheck.setEnabled (false);
    bRecord.setEnabled (false);
    bNextTake.setEnabled (false);
    bSkip.setEnabled (false);
    bStop.setEnabled (hwBusy);
    if (t == nullptr)
    {
        cardTitle.setText (ctx.session.allSettled() ? "All takes are done. Press Next." : "No take to do right now.",
                           juce::dontSendNotification);
        cardText.setText ({}, juce::dontSendNotification);
        return;
    }
    cardTitle.setText ("Take " + juce::String (t->index) + ": " + t->id + "  -  " + t->purpose, juce::dontSendNotification);
    juce::String text;
    juce::String why;
    switch (stage)
    {
        case Stage::Waiting:
            ctx.session.canStart (*t, why);
            text = "Waiting: " + why + ".";
            break;
        case Stage::SetKnobs:
            text = t->instructions + "\nSettings: " + ctx.session.settingsSummary (*t)
                   + "\nSet the unit to these settings, then press the button.";
            if (ctx.session.lastFailure (*t).isNotEmpty())
                text = "The last attempt failed: " + ctx.session.lastFailure (*t) + "\n\n" + text;   // stays visible
            bKnobs.setEnabled (! hwBusy);
            bSkip.setEnabled (t->optional && ! hwBusy);
            break;
        case Stage::Calibrating:
            text = "Playing the calibration tone...";
            break;
        case Stage::Checked:
        {
            if (! calib.valid)
            {
                text = "Calibration failed: " + calib.error + "\nAdjust and press Re-check.";
                bRecheck.setEnabled (true);
                break;
            }
            bRecheck.setEnabled (true);
            bRecord.setEnabled (true);
            // suggestNull: no markers / no signal / clipping - a real failure, shown with the normal verdict.
            if (compressorOut (*t) && ! calib.suggestNull)
            {
                // Compressor out (bypass reference): no gain reduction is the expected result, not a failure.
                text = "Compressor out: no gain reduction is expected (measured " + juce::String (calib.grDb, 1) + " dB).";
                if (calib.grDb > kOutMaxGrDb)
                    text << "\nThe unit still compresses: check that the compressor is switched out, then Re-check.";
                bRecord.setButtonText (calib.grDb > kOutMaxGrDb ? "Accept and record" : "Record");
                bSkip.setEnabled (t->optional);
                break;
            }
            text = "Compression at the reference level: " + juce::String (calib.grDb, 1) + " dB.   Verdict: "
                   + calib.verdict.toUpperCase();
            if (calib.suggestion.isNotEmpty())
                text << "\nSuggestion: " << calib.suggestion;
            for (auto& r : calib.reasons)
                text << "\n - " << r;
            bRecord.setButtonText (calib.verdict == "ok" ? "Record" : calib.verdict == "warn" ? "Accept and record" : "Override and record");
            bSkip.setEnabled (t->optional);
            break;
        }
        case Stage::Resting:
        {
            const double left = juce::jmax (0.0, (restEndMs - juce::Time::getMillisecondCounterHiRes()) / 1000.0);
            text = "Resting before the take so the unit can settle after the calibration tone: "
                   + juce::String ((int) std::ceil (left)) + " s left.\nPress 'Skip rest' to record now, or Stop to go back.";
            bRecord.setEnabled (true);
            bRecord.setButtonText ("Skip rest");
            bStop.setEnabled (true);
            break;
        }
        case Stage::Recording:
            text = "Recording the take...";
            break;
        case Stage::Recorded:
            text = "Recorded. Analysis runs in the background.";
            bNextTake.setEnabled (true);
            break;
        default:
            break;
    }
    cardText.setText (text, juce::dontSendNotification);
}

void SessionPage::resized()
{
    auto r = getLocalBounds().reduced (8);
    table.setBounds (r.removeFromTop (juce::jmax (120, r.getHeight() * 40 / 100)));
    r.removeFromTop (6);
    progressBar.setBounds (r.removeFromTop (18));
    progressLabel.setBounds (r.removeFromTop (22));
    notice.setBounds (r.removeFromTop (36));   // room for two lines (the memory-screen verdict)
    r.removeFromTop (4);
    auto b = r.removeFromTop (28);
    bStart.setBounds (b.removeFromLeft (200));
    b.removeFromLeft (6);
    bPause.setBounds (b.removeFromLeft (90));
    b.removeFromLeft (6);
    bRetake.setBounds (b.removeFromLeft (190));
    bStop.setBounds (b.removeFromRight (90));
    cardTitle.setBounds (r.removeFromTop (22));
    auto card = r.removeFromTop (juce::jmax (70, r.getHeight() - 84));
    auto buttons = card.removeFromBottom (28);
    cardText.setBounds (card);
    bKnobs.setBounds (buttons.removeFromLeft (250));
    buttons.removeFromLeft (6);
    bRecheck.setBounds (buttons.removeFromLeft (110));
    buttons.removeFromLeft (6);
    bRecord.setBounds (buttons.removeFromLeft (160));
    buttons.removeFromLeft (6);
    bNextTake.setBounds (buttons.removeFromLeft (130));
    buttons.removeFromLeft (6);
    bSkip.setBounds (buttons.removeFromLeft (150));
    r.removeFromTop (4);
    panel.setBounds (r.removeFromTop (74));
}

//==============================================================================
// ResultsPage

ResultsPage::ResultsPage (AppContext& c) : WizardPage (c)
{
    addAndMakeVisible (banner);
    addAndMakeVisible (bRun);
    addAndMakeVisible (bOpen);
    addAndMakeVisible (bReport);
    addAndMakeVisible (status);
    addAndMakeVisible (table);
    table.setMultiLine (true);
    table.setReadOnly (true);
    table.setFont (juce::Font (juce::FontOptions (juce::Font::getDefaultMonospacedFontName(), 12.0f, juce::Font::plain)));
    bRun.onClick = [this] { runFinalize(); };
    bOpen.onClick = [this] { ctx.project.deliverablesDir().startAsProcess(); };
    bReport.onClick = [this] { if (reportFile().existsAsFile()) reportFile().startAsProcess(); };
    bOpen.setEnabled (false);
    bReport.setEnabled (false);

    addAndMakeVisible (analogLabel);
    addAndMakeVisible (cTol);
    addAndMakeVisible (seedLabel);
    addAndMakeVisible (bReroll);
    for (int i = 1; i <= 10; ++i)
        cTol.addItem (juce::String ((double) i * 0.5, 1) + " %", i);
    cTol.setSelectedId (10, juce::dontSendNotification);
    cTol.onChange = [this]
    {
        if (haveAnalog)
            runAnalog ({ "--tolerance", juce::String ((double) cTol.getSelectedId() * 0.005, 3) });
    };
    bReroll.onClick = [this] { runAnalog ({ "--reroll" }); };
    refreshAnalog();
}

void ResultsPage::Banner::paint (juce::Graphics& g)
{
    if (state == Idle)
        return;
    const auto fill = state == Complete ? juce::Colour (0xff1f7a3a)
                    : state == Warnings ? juce::Colour (0xff9a6a12)
                    : state == Failed   ? juce::Colour (0xff9a2525)
                                        : juce::Colour (0xff3a342c);   // building: warm neutral (was slate blue)
    auto r = getLocalBounds().toFloat().reduced (1.0f);
    g.setColour (fill);
    g.fillRoundedRectangle (r, 8.0f);
    g.setColour (fill.brighter (0.5f));
    g.drawRoundedRectangle (r, 8.0f, 1.5f);

    auto area = getLocalBounds().reduced (18, 10);
    const juce::String icon = state == Complete ? juce::String (juce::CharPointer_UTF8 ("\xe2\x9c\x93"))   // check mark
                            : state == Failed   ? juce::String ("!")
                            : state == Warnings ? juce::String ("!")
                                                : juce::String();
    if (icon.isNotEmpty())
    {
        auto ic = area.removeFromLeft (area.getHeight());
        g.setColour (juce::Colours::white.withAlpha (0.18f));
        g.fillEllipse (ic.toFloat().reduced (4.0f));
        g.setColour (juce::Colours::white);
        g.setFont (juce::FontOptions ((float) ic.getHeight() * 0.6f, juce::Font::bold));
        g.drawText (icon, ic, juce::Justification::centred);
        area.removeFromLeft (14);
    }
    g.setColour (juce::Colours::white);
    g.setFont (juce::FontOptions (26.0f, juce::Font::bold));
    g.drawText (heading, area.removeFromTop (area.getHeight() / 2 + 6), juce::Justification::bottomLeft);
    g.setColour (juce::Colours::white.withAlpha (0.85f));
    g.setFont (juce::FontOptions (14.0f));
    g.drawFittedText (detail, area, juce::Justification::topLeft, 2);
}

// Showing the page does not build: building takes minutes, and a resumed project is usually reopened to
// record more. Only the Build model button, or the end of an automatic run (requestBuild), builds.
void ResultsPage::onShow()
{
    const bool build = std::exchange (buildOnShow, false);
    if (running)
        return;
    if (build)
    {
        runFinalize();
        return;
    }
    if (shownFor != ctx.project.dir())
        showPrevious();
}

void ResultsPage::showPrevious()
{
    shownFor = ctx.project.dir();
    const auto summary = ctx.project.deliverablesDir().getChildFile ("summary.json");
    const auto sv = ctx.project.isOpen() ? juce::JSON::parse (summary) : juce::var();
    previousModel = sv.isObject() && (bool) sv["export"]["ok"];
    if (previousModel)
    {
        banner.set (Banner::Previous, "Model built earlier",
                    "Built " + summary.getLastModificationTime().toString (true, true, false)
                    + ". Press Build model to rebuild it from the current takes (several minutes).");
        status.setText ("Showing the last build. The deliverables are in " + ctx.project.deliverablesDir().getFullPathName(),
                        juce::dontSendNotification);
        showSummary();
    }
    else
    {
        banner.set (Banner::Previous, "No model built yet",
                    "Press Build model when the takes are done. Building takes several minutes.");
        status.setText ({}, juce::dontSendNotification);
        table.setText ({}, false);
    }
    bOpen.setEnabled (ctx.project.isOpen() && ctx.project.deliverablesDir().isDirectory());
    bReport.setEnabled (ctx.project.isOpen() && reportFile().existsAsFile());
    refreshAnalog();
    if (ctx.stateChanged)
        ctx.stateChanged();
}

void ResultsPage::runFinalize()
{
    if (running || ! ctx.project.isOpen())
        return;
    running = true;
    shownFor = ctx.project.dir();
    previousModel = false;
    bRun.setEnabled (false);
    bReport.setEnabled (false);
    refreshAnalog();
    banner.set (Banner::Working, "Building the model...", "Waiting for the last analyses, then writing the model, the report and the DSP module.");
    status.setText ("Waiting for the analyses to finish...", juce::dontSendNotification);
    if (ctx.stateChanged)
        ctx.stateChanged();
    ctx.syncSession (nullptr);
    ctx.session.whenAnalysesDone ([this]
    {
        status.setText ("Building the model and the report...", juce::dontSendNotification);
        ctx.project.deliverablesDir().getChildFile ("summary.json").deleteFile();   // a stale summary must not pass for a new one
        ctx.fg.push ({ "finalize", "--project", ctx.project.dir().getFullPathName(), "--json" },
                     [this] (int code, const juce::StringArray&)
                     {
                         running = false;
                         bRun.setEnabled (true);
                         ctx.project.reloadKeys ({ "analog_tolerance", "analog_seed" });   // finalize stored the seed
                         const auto summary = ctx.project.deliverablesDir().getChildFile ("summary.json");
                         const auto where = ctx.project.deliverablesDir().getFullPathName();
                         const bool haveReport = reportFile().existsAsFile();
                         const auto sv = juce::JSON::parse (summary);
                         const bool exported = sv.isObject() && (bool) sv["export"]["ok"];
                         if (sv.isObject() && ! exported)
                         {
                             const auto why = sv["export"]["reason"].toString();
                             banner.set (Banner::Failed, "The model could not be built",
                                         (why.isNotEmpty() ? "Reason: " + why + ". " : juce::String())
                                         + "Go back to the Session page, finish the takes, then press Build model.");
                             status.setText ("finalize finished with exit " + juce::String (code) + "; see the log.", juce::dontSendNotification);
                             showSummary();
                         }
                         else if (code != 0 && ! summary.existsAsFile())
                         {
                             banner.set (Banner::Failed, "The model could not be built",
                                         "finalize failed (exit " + juce::String (code) + "). See the log, fix the takes it names, then press Build model.");
                             status.setText ("finalize failed (exit " + juce::String (code) + "); see the log.", juce::dontSendNotification);
                         }
                         else
                         {
                             if (code == 0)
                                 banner.set (Banner::Complete, "Analysis complete",
                                             "The model, report and DSP module are in " + where
                                             + (haveReport && ctx.autoOpenReport ? ". The report has opened in your browser." : "."));
                             else
                                 banner.set (Banner::Warnings, "Analysis complete, with warnings",
                                             "Deliverables were written to " + where + ", but some checks did not pass. Read the report and the log.");
                             status.setText (code == 0 ? "Done. The deliverables are in " + where
                                                       : "finalize finished with exit " + juce::String (code) + "; see the log.",
                                             juce::dontSendNotification);
                             showSummary();
                             if (haveReport && ctx.autoOpenReport)
                                 reportFile().startAsProcess();
                         }
                         bOpen.setEnabled (ctx.project.deliverablesDir().isDirectory());
                         bReport.setEnabled (haveReport);
                         refreshAnalog();
                         if (ctx.stateChanged)
                             ctx.stateChanged();
                     },
                     0,
                     [this] (const juce::String& line) { showProgress (line); });
    });
}

// A new tolerance or Re-roll: the engine re-applies the variant to the finalized model(s) and re-exports
// them; nothing is analysed or fitted again.
void ResultsPage::runAnalog (const juce::StringArray& extraArgs)
{
    if (running || analogRunning || ! haveAnalog || ! ctx.project.isOpen())
        return;
    if (extraArgs.size() == 2 && extraArgs[0] == "--tolerance")
        ctx.project.set ("analog_tolerance", extraArgs[1].getDoubleValue());
    analogRunning = true;
    refreshAnalog();
    status.setText ("Applying the analogue stereo variant and re-exporting the DSP module...", juce::dontSendNotification);
    if (ctx.stateChanged)
        ctx.stateChanged();
    juce::StringArray args { "analog-stereo", "--project", ctx.project.dir().getFullPathName(), "--json" };
    args.addArray (extraArgs);
    ctx.fg.push (args, [this] (int code, const juce::StringArray&)
                 {
                     analogRunning = false;
                     ctx.project.reloadKeys ({ "analog_tolerance", "analog_seed" });
                     showSummary();
                     refreshAnalog();
                     status.setText (code == 0 ? "Analogue stereo updated: " + seedLabel.getText() + ". The model, report and DSP module were re-exported."
                                               : "analog-stereo failed (exit " + juce::String (code) + "); see the log.",
                                     juce::dontSendNotification);
                     if (ctx.stateChanged)
                         ctx.stateChanged();
                 });
}

// The row follows summary.json: it needs a finalized model and is disabled while a command runs.
void ResultsPage::refreshAnalog()
{
    juce::var a;
    if (ctx.project.isOpen())
        a = juce::JSON::parse (ctx.project.deliverablesDir().getChildFile ("summary.json"))["analog_summary"];
    haveAnalog = a.isObject() && a.hasProperty ("seed") && (bool) a["has_offsets"];
    if (haveAnalog)
    {
        cTol.setSelectedId (juce::jlimit (1, 10, juce::roundToInt ((double) a["tolerance"] * 200.0)), juce::dontSendNotification);
        seedLabel.setText ("Seed " + juce::String ((juce::int64) a["seed"]), juce::dontSendNotification);
    }
    else
        seedLabel.setText ("Seed -", juce::dontSendNotification);
    const bool on = haveAnalog && ! running && ! analogRunning;
    cTol.setEnabled (on);
    bReroll.setEnabled (on);
}

// finalize prints "PROGRESS <stage> <fraction 0-1> <text>"; the latest one is the Working banner's detail.
void ResultsPage::showProgress (const juce::String& line)
{
    if (! running || banner.state != Banner::Working || ! line.startsWith ("PROGRESS "))
        return;
    const auto stage = line.fromFirstOccurrenceOf ("PROGRESS ", false, false).upToFirstOccurrenceOf (" ", false, false);
    const auto rest1 = line.fromFirstOccurrenceOf ("PROGRESS " + stage + " ", false, false);
    const auto frac = rest1.upToFirstOccurrenceOf (" ", false, false).getDoubleValue();
    const auto text = rest1.fromFirstOccurrenceOf (" ", false, false);
    const juce::String label = stage == "analyse" ? "Analysing the takes"
                             : stage == "fit"     ? "Fitting the release memory"
                             : stage == "refine"  ? "Fitting detector, hysteresis, GR distortion and stereo link"
                             : stage == "export"  ? "Writing the model, report and DSP module"
                                                  : stage;
    const auto detail = label + " (" + juce::String (juce::roundToInt (juce::jlimit (0.0, 1.0, frac) * 100.0)) + " %): " + text;
    banner.set (Banner::Working, "Building the model...", detail);
    status.setText (detail, juce::dontSendNotification);
}

namespace
{
    void flatten (const juce::var& v, const juce::String& prefix, juce::StringArray& lines)
    {
        if (auto* o = v.getDynamicObject())
        {
            for (auto& nv : o->getProperties())
                flatten (nv.value, prefix.isEmpty() ? nv.name.toString() : prefix + "." + nv.name.toString(), lines);
        }
        else if (auto* a = v.getArray())
        {
            bool scalars = true;
            for (auto& e : *a)
                scalars = scalars && ! e.isObject() && ! e.isArray();
            if (scalars)
            {
                juce::StringArray s;
                for (auto& e : *a)
                    s.add (e.toString());
                lines.add (prefix.paddedRight (' ', 34) + s.joinIntoString (", "));
            }
            else
                for (int i = 0; i < a->size(); ++i)
                    flatten ((*a)[i], prefix + "[" + juce::String (i) + "]", lines);
        }
        else
        {
            lines.add (prefix.paddedRight (' ', 34) + (v.isDouble() ? juce::String ((double) v, 4) : v.toString()));
        }
    }
}

void ResultsPage::showSummary()
{
    const auto v = juce::JSON::parse (ctx.project.deliverablesDir().getChildFile ("summary.json"));
    juce::StringArray lines;
    if (v.isVoid())
        lines.add ("(summary.json is missing or unreadable)");
    else
    {
        // Revision 10: the topology the model was built with and how it was decided
        const auto topo = v["topology"];
        if (topo.isObject() && topo["value"].toString().isNotEmpty())
        {
            juce::String t = "Topology: " + topo["value"].toString() + " (" + topo["source"].toString() + ")";
            if (topo["source"].toString() == "ambiguous")
                t << " - declare it on the Unit page and build again";
            if (topo["source"].toString() == "ambiguous" && topo["static_preferred"].toString() == "feedback")
                t << " (the static fit preferred feedback)";
            lines.add (t);
            lines.add ({});
        }
        flatten (v, {}, lines);
    }
    table.setText (lines.joinIntoString ("\n"), false);
}

void ResultsPage::resized()
{
    auto r = getLocalBounds().reduced (10);
    banner.setBounds (r.removeFromTop (86));
    r.removeFromTop (8);
    auto b = r.removeFromTop (28);
    bReport.setBounds (b.removeFromLeft (160));
    b.removeFromLeft (8);
    bOpen.setBounds (b.removeFromLeft (290));
    b.removeFromLeft (8);
    bRun.setBounds (b.removeFromLeft (150));
    r.removeFromTop (6);
    auto a = r.removeFromTop (28);
    analogLabel.setBounds (a.removeFromLeft (120));
    cTol.setBounds (a.removeFromLeft (90));
    a.removeFromLeft (12);
    seedLabel.setBounds (a.removeFromLeft (150));
    bReroll.setBounds (a.removeFromLeft (110));
    r.removeFromTop (6);
    status.setBounds (r.removeFromTop (24));
    r.removeFromTop (4);
    table.setBounds (r);
}
