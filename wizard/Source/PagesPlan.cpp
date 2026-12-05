#include "Pages.h"

//==============================================================================
// QuestionnairePage

namespace
{
    // A reference field: blank, "none", "n/a", "-" or a non-positive number all mean the unit
    // does not have that control (returns void). "auto" / "opto" are kept when allowed.
    juce::var parseRefField (const juce::String& raw, bool allowWords)
    {
        const auto t = raw.trim();
        if (allowWords && (t.equalsIgnoreCase ("auto") || t.equalsIgnoreCase ("opto")))
            return t.toLowerCase();
        if (! t.containsAnyOf ("0123456789"))
            return {};
        const double v = t.getDoubleValue();
        return v > 0.0 ? juce::var (v) : juce::var();
    }

    juce::Array<juce::var> parseNumbers (const juce::String& text)
    {
        juce::Array<juce::var> out;
        for (auto& t : juce::StringArray::fromTokens (text, ",; ", ""))
            if (t.trim().isNotEmpty() && (t.containsAnyOf ("0123456789")))
                out.add (t.trim().getDoubleValue());
        return out;
    }

    juce::String joinNumbers (const juce::var& arr)
    {
        juce::StringArray s;
        if (auto* a = arr.getArray())
            for (auto& v : *a)
                s.add (juce::String ((double) v));
        return s.joinIntoString (", ");
    }

    juce::var sub (juce::var& q, const juce::String& key)
    {
        auto o = wizard::getProp (q, key);
        if (! o.isObject())
        {
            o = wizard::makeObject();
            wizard::setProp (q, key, o);
        }
        return o;
    }

    juce::String minutes (double seconds)
    {
        if (seconds < 90.0)
            return juce::String ((int) std::lround (seconds)) + " s";
        return juce::String (seconds / 60.0, 1) + " min";
    }
}

QuestionnairePage::QuestionnairePage (AppContext& c) : WizardPage (c)
{
    for (auto* l : { &lName, &lNotes, &lChan, &lFixed, &lAttack, &lRatio, &lModes, &lRef, &lRefA, &lRefR, &lRefRatio, &lSize, &lTopo, &lTopoHint, &preview })
        addAndMakeVisible (l);
    lTopoHint.setText ("Auto: decided from the dynamics when the model is built; it can stay ambiguous (feed-forward is kept). "
                       "Feed-forward: the detector listens to the input. Feedback: the detector listens to the output - "
                       "typical for the LA-2A, LA-3A and other opto levelers. Declare it when you know the design. "
                       "It does not change the plan.", juce::dontSendNotification);
    lTopoHint.setFont (juce::Font (juce::FontOptions (11.0f)));
    lTopoHint.setColour (juce::Label::textColourId, juce::Colours::grey);
    lTopoHint.setMinimumHorizontalScale (1.0f);
    addAndMakeVisible (cTopo);
    cTopo.addItem ("Auto", 1);
    cTopo.addItem ("Feed-forward (sidechain from input)", 2);
    cTopo.addItem ("Feedback (sidechain from output)", 3);
    cTopo.setSelectedId (1, juce::dontSendNotification);
    cTopo.onChange = [this] { if (! loading) { commit(); markOutOfDate(); } };
    for (auto* e : { &eRelMin, &eRelMax, &eAttMin, &eAttMax, &eRatMin, &eRatMax })
        e->setTextToShowWhenEmpty ("min / max", juce::Colours::grey);
    for (auto* cm : { &cRelMode, &cAttMode, &cRatMode })
    {
        addAndMakeVisible (cm);
        cm->addItem ("none", 1);
        cm->addItem ("positions", 2);
        cm->addItem ("continuous", 3);
        cm->setSelectedId (1, juce::dontSendNotification);
        cm->onChange = [this] { updateAxisVisibility(); if (! loading) { commit(); markOutOfDate(); } };
    }
    for (auto* e : { &eName, &eNotes, &eFixed, &eAttack, &eRatio, &eModes, &eRefA, &eRefR, &eRefRatio,
                     &eRelMin, &eRelMax, &eAttMin, &eAttMax, &eRatMin, &eRatMax })
    {
        addAndMakeVisible (e);
        e->setMultiLine (false);
        // Text is committed on Enter or when the field loses focus, not on every keystroke.
        e->onReturnKey = [this] { if (! loading) { commit(); markOutOfDate(); } };
        e->onFocusLost = [this] { if (! loading) { commit(); markOutOfDate(); } };
    }
    eFixed.setTextToShowWhenEmpty ("e.g. 0.1, 0.3, 0.6, 1.2", juce::Colours::grey);
    eRefR.setTextToShowWhenEmpty ("first position", juce::Colours::grey);
    eRefRatio.setTextToShowWhenEmpty ("4", juce::Colours::grey);
    addAndMakeVisible (planText);
    planText.setMultiLine (true);
    planText.setReadOnly (true);
    planText.setScrollbarsShown (true);
    planText.setFont (juce::Font (juce::FontOptions (juce::Font::getDefaultMonospacedFontName(), 12.0f, juce::Font::plain)));
    addAndMakeVisible (cChan);
    addAndMakeVisible (cSize);
    cChan.addItem ("1 (mono)", 1);
    cChan.addItem ("2 (stereo)", 2);
    cSize.addItem ("quick", 1);
    cSize.addItem ("full", 2);
    for (auto* t : { &tAuto, &tOpto, &tAttackSweep, &tDistortion, &tCross, &tDynFixed })
    {
        addAndMakeVisible (t);
        t->onClick = [this] { if (! loading) { commit(); markOutOfDate(); } };
    }
    cChan.onChange = [this] { if (! loading) { chanTouched = true; commit(); markOutOfDate(); } };
    cSize.onChange = [this] { if (! loading) { commit(); markOutOfDate(); } };
    addAndMakeVisible (bPlan);
    bPlan.onClick = [this] { commit(); runPlan(); };
    preview.setJustificationType (juce::Justification::topLeft);
}

void QuestionnairePage::onShow()
{
    load();
    ctx.ensureLibrary ([this] (bool ok)
    {
        if (! ok)
            planText.setText ("The probe files are not ready (see the banner at the top).", false);
        else if (ctx.session.plan().takes.empty() && ! planRunning)
            runPlan();          // first visit: make the plan so there is something to look at
        else
            showPlan();
        if (ctx.stateChanged)
            ctx.stateChanged();
    });
}

void QuestionnairePage::load()
{
    if (! ctx.project.isOpen())
        return;
    const juce::ScopedValueSetter<bool> g (loading, true);
    chanTouched = false;
    const auto q = ctx.project.questionnaire();
    eName.setText (q["unit"]["name"].toString(), false);
    eNotes.setText (q["unit"]["notes"].toString(), false);
    cChan.setSelectedId (q["channels"].toString() == "stereo" || (int) q["channels"] == 2 ? 2 : 1, juce::dontSendNotification);
    cSize.setSelectedId (q["plan_size"].toString() == "quick" ? 1 : 2, juce::dontSendNotification);
    {
        const auto topo = q["topology"].toString().toLowerCase();
        cTopo.setSelectedId (topo == "feedforward" ? 2 : topo == "feedback" ? 3 : 1, juce::dontSendNotification);
    }
    auto axisLoad = [&] (const juce::var& axis, const char* posKey, juce::ComboBox& mode, juce::TextEditor& pos,
                         juce::TextEditor& mn, juce::TextEditor& mx)
    {
        const auto cont = axis["continuous"];
        const auto positions = axis[posKey];
        pos.setText (joinNumbers (positions), false);
        if (cont.isObject())
        {
            mn.setText (cont["min"].toString(), false);
            mx.setText (cont["max"].toString(), false);
            mode.setSelectedId (3, juce::dontSendNotification);
        }
        else
        {
            mn.setText ({}, false);
            mx.setText ({}, false);
            mode.setSelectedId (positions.getArray() != nullptr && positions.getArray()->size() > 0 ? 2 : 1, juce::dontSendNotification);
        }
    };
    axisLoad (q["release"], "fixed_positions_s", cRelMode, eFixed, eRelMin, eRelMax);
    axisLoad (q["attack"], "positions_ms", cAttMode, eAttack, eAttMin, eAttMax);
    axisLoad (q["ratio"], "positions", cRatMode, eRatio, eRatMin, eRatMax);
    updateAxisVisibility();
    tAuto.setToggleState ((bool) q["release"]["auto"], juce::dontSendNotification);
    tOpto.setToggleState ((bool) q["release"]["opto"], juce::dontSendNotification);
    juce::StringArray modes;
    if (auto* a = q["modes"].getArray())
        for (auto& m : *a)
            modes.add (m.toString());
    eModes.setText (modes.joinIntoString (", "), false);
    eRefA.setText (q["reference"]["attack_ms"].isVoid() ? juce::String() : q["reference"]["attack_ms"].toString(), false);
    eRefR.setText (q["reference"]["release"].isVoid() ? juce::String() : q["reference"]["release"].toString(), false);
    eRefRatio.setText (q["reference"]["ratio"].isVoid() ? juce::String() : q["reference"]["ratio"].toString(), false);
    tAttackSweep.setToggleState ((bool) q["optional"]["attack_sweep"], juce::dontSendNotification);
    tDistortion.setToggleState ((bool) q["optional"]["distortion"], juce::dontSendNotification);
    tCross.setToggleState ((bool) q["optional"]["cross_check"], juce::dontSendNotification);
    tDynFixed.setToggleState ((bool) q["optional"]["dynamics_on_fixed"], juce::dontSendNotification);
}

void QuestionnairePage::commit()
{
    if (! ctx.project.isOpen())
        return;
    auto q = ctx.project.questionnaire();
    auto unit = sub (q, "unit");
    wizard::setProp (unit, "name", eName.getText());
    wizard::setProp (unit, "notes", eNotes.getText());
    wizard::setProp (q, "channels", cChan.getSelectedId() == 2 ? 2 : 1);
    if (chanTouched)
        wizard::setProp (q, "channels_set", true);   // the user chose it: a plugin's bus layout no longer overrides it
    wizard::setProp (q, "plan_size", cSize.getSelectedId() == 1 ? "quick" : "full");
    wizard::setProp (q, "topology", cTopo.getSelectedId() == 2 ? "feedforward" : cTopo.getSelectedId() == 3 ? "feedback" : "auto");
    auto axisCommit = [&] (juce::var axis, const char* posKey, juce::ComboBox& mode, juce::TextEditor& pos,
                           juce::TextEditor& mn, juce::TextEditor& mx) -> juce::Array<juce::var>
    {
        juce::Array<juce::var> positions;
        juce::var cont;
        if (mode.getSelectedId() == 2)
            positions = parseNumbers (pos.getText());
        else if (mode.getSelectedId() == 3)
        {
            cont = wizard::makeObject();
            wizard::setProp (cont, "min", mn.getText().getDoubleValue());
            wizard::setProp (cont, "max", mx.getText().getDoubleValue());
        }
        wizard::setProp (axis, posKey, positions);
        wizard::setProp (axis, "continuous", cont);
        return positions;
    };
    auto rel = sub (q, "release");
    auto fixed = axisCommit (rel, "fixed_positions_s", cRelMode, eFixed, eRelMin, eRelMax);
    wizard::setProp (rel, "auto", tAuto.getToggleState());
    wizard::setProp (rel, "opto", tOpto.getToggleState());
    axisCommit (sub (q, "attack"), "positions_ms", cAttMode, eAttack, eAttMin, eAttMax);
    auto ratios = axisCommit (sub (q, "ratio"), "positions", cRatMode, eRatio, eRatMin, eRatMax);
    juce::Array<juce::var> modes;
    for (auto& m : juce::StringArray::fromTokens (eModes.getText(), ",", ""))
        if (m.trim().isNotEmpty())
            modes.add (m.trim());
    wizard::setProp (q, "modes", modes);
    auto ref = sub (q, "reference");
    // Blank means the unit does not have that control: nothing is set or documented.
    // If a sweep is given but the reference is blank, use the sweep's first position.
    const auto ra = parseRefField (eRefA.getText(), false);
    auto atkPositions = q["attack"]["positions_ms"];
    if (! ra.isVoid())
        wizard::setProp (ref, "attack_ms", ra);
    else if (atkPositions.isArray() && atkPositions.size() > 0)
        wizard::setProp (ref, "attack_ms", atkPositions[0]);
    else if (q["attack"]["continuous"].isObject())
        wizard::setProp (ref, "attack_ms", q["attack"]["continuous"]["min"]);
    else
        wizard::setProp (ref, "attack_ms", juce::var());
    const auto rr = parseRefField (eRefR.getText(), true);
    if (! rr.isVoid())
        wizard::setProp (ref, "release", rr);
    else if (fixed.size() > 0)
        wizard::setProp (ref, "release", fixed[0]);
    else if (tAuto.getToggleState() && ! tOpto.getToggleState())
        wizard::setProp (ref, "release", "auto");
    else
        wizard::setProp (ref, "release", juce::var());
    const auto rrt = parseRefField (eRefRatio.getText(), false);
    wizard::setProp (ref, "ratio", ! rrt.isVoid() ? rrt
                                   : (ratios.size() > 0 ? ratios[0] : juce::var()));
    auto opt = sub (q, "optional");
    wizard::setProp (opt, "attack_sweep", tAttackSweep.getToggleState());
    wizard::setProp (opt, "distortion", tDistortion.getToggleState());
    wizard::setProp (opt, "cross_check", tCross.getToggleState());
    wizard::setProp (opt, "dynamics_on_fixed", tDynFixed.getToggleState());
    ctx.project.setQuestionnaire (q);
    if (ctx.stateChanged)
        ctx.stateChanged();
}

void QuestionnairePage::updateAxisVisibility()
{
    auto apply = [] (juce::ComboBox& mode, juce::TextEditor& pos, juce::TextEditor& mn, juce::TextEditor& mx)
    {
        pos.setVisible (mode.getSelectedId() == 2);
        mn.setVisible (mode.getSelectedId() == 3);
        mx.setVisible (mode.getSelectedId() == 3);
    };
    apply (cRelMode, eFixed, eRelMin, eRelMax);
    apply (cAttMode, eAttack, eAttMin, eAttMax);
    apply (cRatMode, eRatio, eRatMin, eRatMax);
}

void QuestionnairePage::markOutOfDate()
{
    showPlan();
    if (ctx.stateChanged)
        ctx.stateChanged();
}

void QuestionnairePage::runPlan (std::function<void (bool)> then)
{
    if (planRunning)
        return;
    planRunning = true;
    planText.setText ("Updating the plan...", false);
    if (ctx.stateChanged)
        ctx.stateChanged();
    ctx.runPlan ([this, then] (bool ok, const juce::String& msg)
    {
        planRunning = false;
        if (! ok)
            planText.setText ("The plan could not be made: " + msg, false);
        else
            showPlan();
        if (ctx.stateChanged)
            ctx.stateChanged();
        if (then)
            then (ok);
    });
}

// Next: replan if the form changed, then ask what to do with takes recorded under the old plan.
void QuestionnairePage::leaveForward (std::function<void()> proceed)
{
    commit();
    auto afterPlan = [this, proceed] { askAboutMismatches (proceed); };
    if (! ctx.planUpToDate())
        runPlan ([afterPlan] (bool ok) { if (ok) afterPlan(); });
    else
        afterPlan();
}

void QuestionnairePage::askAboutMismatches (std::function<void()> proceed)
{
    ctx.syncSession (nullptr);
    const auto ids = ctx.session.mismatchedTakes();
    if (ids.empty())
    {
        proceed();
        return;
    }
    juce::Component::SafePointer<QuestionnairePage> safe (this);
    juce::AlertWindow::showOkCancelBox (juce::MessageBoxIconType::QuestionIcon, "The plan changed",
                                        juce::String ((int) ids.size()) + " recorded take(s) no longer match the plan; mark them for retake?",
                                        "Mark for retake", "Keep them", this,
                                        juce::ModalCallbackFunction::create ([safe, proceed] (int result)
                                        {
                                            if (safe == nullptr)
                                                return;
                                            if (result == 1)
                                                safe->ctx.session.resetMismatched();
                                            proceed();
                                        }));
}

void QuestionnairePage::showPlan()
{
    const auto& plan = ctx.session.plan();
    int optional = 0;
    for (auto& t : plan.takes)
        optional += t.optional ? 1 : 0;
    juce::String s;
    if (! ctx.planUpToDate())
        s << "The form changed since this plan was made. Press 'Update plan' or Next to update it.\n\n";
    s << juce::String ((int) plan.takes.size()) << " takes (" << juce::String (optional) << " optional), about "
      << minutes (plan.totalEstimate()) << " of recording on hardware (plugins render faster).\n\n";
    for (auto& t : plan.takes)
        s << juce::String (t.index).paddedLeft ('0', 2) << "  " << t.id.paddedRight (' ', 18) << (t.optional ? "(opt) " : "      ")
          << t.purpose << "  [" << minutes (t.estDuration) << "]\n";
    planText.setText (s, false);
}

void QuestionnairePage::resized()
{
    auto r = getLocalBounds().reduced (8);
    auto left = r.removeFromLeft (470);
    r.removeFromLeft (8);
    auto row = [&] (juce::Label& l, juce::TextEditor& e)
    {
        auto line = left.removeFromTop (24);
        l.setBounds (line.removeFromLeft (90));
        e.setBounds (line);
        left.removeFromTop (3);
    };
    auto wide = [&] (juce::Label& l, juce::TextEditor& e)
    {
        l.setBounds (left.removeFromTop (20));
        e.setBounds (left.removeFromTop (24));
        left.removeFromTop (3);
    };
    row (lName, eName);
    row (lNotes, eNotes);
    auto line = left.removeFromTop (24);
    lChan.setBounds (line.removeFromLeft (90));
    cChan.setBounds (line.removeFromLeft (100));
    line.removeFromLeft (20);
    lSize.setBounds (line.removeFromLeft (70));
    cSize.setBounds (line.removeFromLeft (100));
    left.removeFromTop (6);
    auto axis = [&] (juce::Label& l, juce::ComboBox& c, juce::TextEditor& pos, juce::TextEditor& mn, juce::TextEditor& mx)
    {
        l.setBounds (left.removeFromTop (20));
        auto line2 = left.removeFromTop (24);
        c.setBounds (line2.removeFromLeft (110));
        line2.removeFromLeft (6);
        pos.setBounds (line2);
        const int half = line2.getWidth() / 2;
        mn.setBounds (line2.removeFromLeft (half - 3));
        line2.removeFromLeft (6);
        mx.setBounds (line2);
        left.removeFromTop (3);
    };
    axis (lFixed, cRelMode, eFixed, eRelMin, eRelMax);
    tAuto.setBounds (left.removeFromTop (22));
    tOpto.setBounds (left.removeFromTop (22));
    left.removeFromTop (3);
    axis (lAttack, cAttMode, eAttack, eAttMin, eAttMax);
    axis (lRatio, cRatMode, eRatio, eRatMin, eRatMax);
    wide (lModes, eModes);
    lRef.setBounds (left.removeFromTop (20));
    line = left.removeFromTop (24);
    lRefA.setBounds (line.removeFromLeft (60));
    eRefA.setBounds (line.removeFromLeft (50));
    line.removeFromLeft (8);
    lRefR.setBounds (line.removeFromLeft (110));
    eRefR.setBounds (line.removeFromLeft (80));
    line.removeFromLeft (8);
    lRefRatio.setBounds (line.removeFromLeft (40));
    eRefRatio.setBounds (line.removeFromLeft (50));
    left.removeFromTop (6);
    for (auto* t : { &tAttackSweep, &tDistortion, &tCross, &tDynFixed })
        t->setBounds (left.removeFromTop (22));
    left.removeFromTop (6);
    bPlan.setBounds (left.removeFromTop (26).removeFromLeft (140));
    preview.setBounds ({});
    // the detector topology sits above the plan (the left column is full)
    line = r.removeFromTop (24);
    lTopo.setBounds (line.removeFromLeft (70));
    cTopo.setBounds (line.removeFromLeft (260));
    lTopoHint.setBounds (r.removeFromTop (44));
    r.removeFromTop (4);
    planText.setBounds (r);
}

//==============================================================================
// RolesPage

RolesPage::RolesPage (AppContext& c) : WizardPage (c)
{
    addAndMakeVisible (warn);
    addAndMakeVisible (bGuess);
    addAndMakeVisible (bEditor);
    warn.setColour (juce::Label::textColourId, juce::Colours::orange);
    bGuess.onClick = [this]
    {
        if (ctx.plugin == nullptr)
            return;
        ctx.roles = wizard::guessRoles (ctx.plugin->getParameters());
        ctx.saveRoles();
        rebuild();
    };
    bEditor.onClick = [this] { if (ctx.openEditor) ctx.openEditor(); };
}

void RolesPage::onShow()
{
    rebuild();
    startTimerHz (2);
}

void RolesPage::rebuild()
{
    const juce::ScopedValueSetter<bool> g (updating, true);
    for (auto* r : rows)
    {
        removeChildComponent (&r->label);
        removeChildComponent (&r->combo);
        removeChildComponent (&r->value);
    }
    rows.clear();
    if (ctx.plugin == nullptr)
    {
        warn.setText ("No plugin loaded.", juce::dontSendNotification);
        return;
    }
    params = ctx.plugin->getParameters();
    const auto desc = juce::StringArray { "threshold", "ratio", "attack", "release", "auto_release (switch)",
                                          "mode", "bypass", "makeup", "mix", "input" };
    int k = 0;
    for (auto& role : wizard::roleNames())
    {
        auto* row = new Row();
        row->role = role;
        row->label.setText (desc[k++], juce::dontSendNotification);
        row->combo.addItem ("(not mapped)", 1);
        for (auto& p : params)
            if (p.automatable || ctx.roles.get (role) == p.index)
                row->combo.addItem (p.name + (p.numSteps > 0 && p.numSteps < 20 ? "  [" + juce::String (p.numSteps) + " steps]" : juce::String()),
                                    p.index + 2);
        row->combo.setSelectedId (ctx.roles.has (role) ? ctx.roles.get (role) + 2 : 1, juce::dontSendNotification);
        const int idx = rows.size();
        row->combo.onChange = [this, idx] { if (! updating) roleChanged (idx); };
        addAndMakeVisible (row->label);
        addAndMakeVisible (row->combo);
        addAndMakeVisible (row->value);
        rows.add (row);
    }
    refreshTexts();
    resized();
}

void RolesPage::roleChanged (int idx)
{
    auto* row = rows[idx];
    const int id = row->combo.getSelectedId();
    ctx.roles.set (row->role, id <= 1 ? -1 : id - 2);
    ctx.saveRoles();
    refreshTexts();
}

void RolesPage::refreshTexts()
{
    if (ctx.plugin == nullptr)
        return;
    for (auto* r : rows)
        r->value.setText (ctx.roles.has (r->role) ? "now: " + wizard::roleText (*ctx.plugin, ctx.roles, r->role) : juce::String(),
                          juce::dontSendNotification);
    warn.setText (ctx.roles.has ("bypass") || ctx.roles.has ("threshold")
                      ? juce::String()
                      : "Neither bypass nor threshold is mapped: the loop test will measure the plugin as it is, and the "
                        "wizard cannot set the compressor out / adjust the threshold.",
                  juce::dontSendNotification);
}

void RolesPage::resized()
{
    auto r = getLocalBounds().reduced (10);
    for (auto* row : rows)
    {
        auto line = r.removeFromTop (28);
        row->label.setBounds (line.removeFromLeft (150));
        row->combo.setBounds (line.removeFromLeft (340));
        line.removeFromLeft (10);
        row->value.setBounds (line);
        r.removeFromTop (4);
    }
    r.removeFromTop (6);
    warn.setBounds (r.removeFromTop (40));
    auto b = r.removeFromTop (28);
    bGuess.setBounds (b.removeFromLeft (130));
    b.removeFromLeft (8);
    bEditor.setBounds (b.removeFromLeft (130));
}
