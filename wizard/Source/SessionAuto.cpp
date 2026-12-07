#include "SessionController.h"
#include <cmath>

// The unattended plugin run: per take set the roles, calibrate, render the take, queue the analysis.
// The threshold-setting take (plan "sets_threshold", normally the screen; old plans: the reference) searches the
// threshold for about 10 dB of gain reduction (up to 8 extra renders); every other take reuses that threshold and
// only runs the calibration as a check. After the screen takes the run waits for the replan (see autoNext).
namespace wizard
{
struct BisectState
{
    int renders = 0;
    bool search = true;          // false: calibration is only a check (the threshold is reused)
    bool inited = false, dirMore = true, nameIsThreshold = true;
    int paramIndex = -1;
    double u = 0.5, uLow = 0.0, uHigh = 1.0, grLow = 0.0, grHigh = 0.0;
    bool haveLow = false, haveHigh = false;
    double bestU = 0.5, bestErr = 1.0e9;
    CalibResult bestCalib;
};

namespace { constexpr double kTargetGr = 10.0, kGoodBandDb = 3.0; }

void SessionController::startAuto()
{
    if (autoOn || deps.plugin == nullptr)
        return;
    // A failed phase-2 generation is retried on every Start once the references are done, and a ready
    // one is checked against the plan (a take ticked since may need a probe it lacks).
    refreshSessionProbes();
    forced.clear();
    autoList.clear();
    for (auto& t : thePlan.takes)
        if (isActive (t) && (status (t) == TakeStatus::Pending || status (t) == TakeStatus::Failed))
            autoList.push_back (t.id);
    if (autoList.empty())
    {
        if (onAutoFinished)
            onAutoFinished();
        return;
    }
    autoPos = 0;
    autoOn = true;
    stopFlag = pauseFlag = pausedNow = false;
    log ("Unattended run: " + juce::String ((int) autoList.size()) + " take(s).");
    changed();
    autoNext();
}

void SessionController::startAutoFor (const juce::String& takeId)
{
    if (autoOn || deps.plugin == nullptr)
        return;
    const auto* t = thePlan.find (takeId);
    juce::String why;
    if (t == nullptr)
        return;
    if (! retakeAllowed (*t, why))
    {
        log ("Retake of " + takeId + " not started: " + why + ".");
        if (onAutoFinished)
            onAutoFinished();
        return;
    }
    forced.clear();
    forced.insert (takeId);
    autoList = { takeId };
    autoPos = 0;
    autoOn = true;
    stopFlag = pauseFlag = pausedNow = false;
    log ("Retake of " + takeId + ".");
    changed();
    autoNext();
}

void SessionController::pause()
{
    if (autoOn)
    {
        pauseFlag = true;
        log ("Pause requested: the run stops after the current take.");
        changed();
    }
}

void SessionController::resume()
{
    pauseFlag = false;
    if (autoOn && pausedNow)
    {
        pausedNow = false;
        changed();
        autoNext();
    }
}

void SessionController::stop()
{
    if (! autoOn)
        return;
    stopFlag = true;
    pauseFlag = false;
    autoTimer.stopTimer();
    if (takeActive)
    {
        // In the middle of a calibration / render: end both; the take's own callbacks finish the run.
        if (deps.runner != nullptr && deps.runner->isRunning())
            abortCurrent();
        if (deps.fg != nullptr)
            deps.fg->cancelTag (kEngineTag);   // only this session's jobs, not the startup check or the library build
    }
    else
        finishAuto();
}

void SessionController::finishAuto()
{
    autoTimer.stopTimer();
    autoOn = false;
    pausedNow = false;
    currentId.clear();
    forced.clear();
    log (stopFlag ? "Run stopped." : "Run finished.");
    changed();
    if (onAutoFinished)
        onAutoFinished();
}

void SessionController::autoNext()
{
    if (stopFlag)
    {
        finishAuto();
        return;
    }
    if (pauseFlag)
    {
        pausedNow = true;
        log ("Run paused.");
        changed();
        return;
    }
    const PlanTake* next = nullptr;
    while (autoPos < autoList.size())
    {
        const auto* t = thePlan.find (autoList[autoPos]);
        if (t != nullptr && isActive (*t) && (forced.count (t->id) > 0 || status (*t) != TakeStatus::Done))
        {
            next = t;
            break;
        }
        ++autoPos;
    }
    if (next == nullptr && forced.empty() && replanBlocksOthers())
    {
        // Every listed take is done but the revised plan may add more: wait for it.
        if (! replanActive)
            checkReplan();
        currentId.clear();
        autoTimer.fn = [this] { autoTimer.stopTimer(); autoNext(); };
        autoTimer.startTimer (500);
        return;
    }
    if (next == nullptr && forced.empty())
    {
        rebuildAutoList();   // a replan may have added takes after the list was made
        while (autoPos < autoList.size())
        {
            const auto* t = thePlan.find (autoList[autoPos]);
            if (t != nullptr && isActive (*t) && status (*t) != TakeStatus::Done)
            {
                next = t;
                break;
            }
            ++autoPos;
        }
    }
    if (next == nullptr)
    {
        finishAuto();
        return;
    }
    juce::String why;
    if (! canStart (*next, why))
    {
        // Memory screen: the screen take is recorded; wait for its analysis and the revised plan, then go on
        // with whatever the new plan says (rebuildAutoList adds / drops takes).
        if (replanBlocksOthers())
        {
            if (! replanActive)
                checkReplan();
            currentId.clear();
            autoTimer.fn = [this] { autoTimer.stopTimer(); autoNext(); };
            autoTimer.startTimer (500);
            return;
        }
        // Phase 2: wait for the reference analysis and the probes, or leave the take Pending with the reason.
        // It is never marked Skipped: the next Start runs it.
        if (phase2 == Phase2::None && referenceDone())
            refreshSessionProbes();
        juce::String hopeless;
        if (phase2Hopeless (hopeless))
        {
            deps.project->setTakeStatus (next->id, TakeStatus::Pending, "not run: " + hopeless);
            log ("Take " + next->id + " not run: " + hopeless + ". Press Start again to retry.");
            ++autoPos;
            changed();
            autoNext();
            return;
        }
        currentId.clear();
        autoTimer.fn = [this] { autoTimer.stopTimer(); autoNext(); };
        autoTimer.startTimer (500);
        return;
    }
    currentId = next->id;
    const auto taskCopy = *next;
    auto flag = alive;
    ++autoPos;
    runPluginTake (taskCopy, [this, flag, taskCopy] (bool ok, const juce::String& msg)
    {
        if (! *flag)
            return;
        currentId.clear();
        if (! ok)
            log ("Take " + taskCopy.id + (stopFlag ? " stopped" : " FAILED") + (msg.isNotEmpty() ? ": " + msg : juce::String()));
        changed();
        autoNext();
    });
}

void SessionController::bisectStep (const PlanTake& t, std::shared_ptr<BisectState> st, CalibResult c,
                                    std::function<void (CalibResult)> proceed)
{
    if (stopping())
    {
        c.valid = false;
        c.aborted = true;
        c.error = "stopped";
        proceed (c);
        return;
    }
    if (! c.valid)
    {
        proceed (c);
        return;
    }
    auto& plug = *deps.plugin;
    auto& roles = *deps.roles;
    log ("  calibration render " + juce::String (st->renders + 1) + ": GR " + juce::String (c.grDb, 1) + " dB, verdict "
         + c.verdict + (c.suggestion.isNotEmpty() ? " (" + c.suggestion + ")" : juce::String()));
    if (c.verdict != "ok" && c.suggestNull)
    {
        // No signal, clipping or markers not found: no threshold move can help.
        c.valid = false;
        c.error = c.suggestion.isNotEmpty() ? c.suggestion : juce::String ("calibration found no usable signal; check routing or reduce the level");
        log ("  calibration stopped: " + c.error);
        proceed (c);
        return;
    }
    if (! st->search)
    {
        // The threshold is the reference take's: the calibration is only a check and is recorded.
        if (c.verdict != "ok" && t.settings["compressor"].toString() != "out")
            log ("  WARNING: calibration check verdict " + c.verdict + " (GR " + juce::String (c.grDb, 1)
                 + " dB) with the reference threshold; recording anyway.");
        proceed (c);
        return;
    }

    if (! st->inited)
    {
        st->inited = true;
        st->paramIndex = roles.get ("threshold");
        for (auto& p : plug.getParameters())
            if (p.index == st->paramIndex)
            {
                st->dirMore = ! thresholdHighIsLessByText (plug, p);   // u = amount of compression
                st->nameIsThreshold = thresholdHighIsLess (p);
            }
        const double tcur = plug.getParamNormalized (st->paramIndex);
        st->u = st->dirMore ? tcur : 1.0 - tcur;
    }
    // Both the measurement and the threshold value it belongs to are remembered: the take records the
    // GR and verdict of the threshold that is actually used.
    const double err = std::abs (c.grDb - kTargetGr);
    if (err < st->bestErr)
    {
        st->bestErr = err;
        st->bestU = st->u;
        st->bestCalib = c;
    }
    auto setU = [&] (double u)
    {
        plug.setParamNormalized (st->paramIndex, (float) (st->dirMore ? u : 1.0 - u));
    };
    // The reference is aimed at 10 dB of gain reduction: an "ok" verdict at the edge of the band is not
    // enough, every later take reuses this threshold.
    if (c.verdict == "ok" && err <= kGoodBandDb)
    {
        proceed (c);
        return;
    }
    if (st->renders >= logLevelBisectRenders)
    {
        setU (st->bestU);
        log ("  threshold search ended without reaching +/-3 dB; using the best step (GR "
             + juce::String (st->bestCalib.grDb, 1) + " dB, threshold now "
             + roleText (plug, roles, "threshold") + ")");
        proceed (st->bestCalib);
        return;
    }
    if (c.grDb < kTargetGr)
    {
        st->uLow = st->u;
        st->grLow = c.grDb;
        st->haveLow = true;
    }
    else
    {
        st->uHigh = st->u;
        st->grHigh = c.grDb;
        st->haveHigh = true;
    }
    const double w = st->uHigh - st->uLow;
    if (w < 1.0e-3)
    {
        setU (st->bestU);
        log ("  threshold search converged without an ok verdict; using the best step.");
        proceed (st->bestCalib);
        return;
    }
    double next = 0.5 * (st->uLow + st->uHigh);
    bool fromSuggestion = false;
    if (st->renders == 0 && c.suggestDb != 0.0)
    {
        // First step: the engine's suggested change in dB, when the parameter text is in dB.
        double curDb = 0.0;
        if (parseParamText (roleText (plug, roles, "threshold"), {}, "threshold", curDb))
        {
            const double targetDb = st->nameIsThreshold ? curDb + c.suggestDb : curDb - c.suggestDb;
            setRoleValue (plug, roles, "threshold", targetDb);
            const double norm = plug.getParamNormalized (st->paramIndex);
            const double cand = st->dirMore ? norm : 1.0 - norm;
            if (cand > st->uLow + 1.0e-4 && cand < st->uHigh - 1.0e-4 && std::abs (cand - st->u) > 1.0e-4)
            {
                next = cand;
                fromSuggestion = true;
            }
        }
    }
    if (! fromSuggestion && st->haveLow && st->haveHigh && std::abs (st->grHigh - st->grLow) > 1.0e-9)
    {
        next = st->uLow + (kTargetGr - st->grLow) * w / (st->grHigh - st->grLow);
        next = juce::jlimit (st->uLow + 0.05 * w, st->uHigh - 0.05 * w, next);
    }
    ++st->renders;
    st->u = next;
    setU (next);
    log ("  threshold -> " + roleText (plug, roles, "threshold") + " (normalized "
         + juce::String (plug.getParamNormalized (st->paramIndex), 3) + (fromSuggestion ? ", engine suggestion" : "") + ")");
    auto flag = alive;
    const auto taskCopy = t;
    calibrate (taskCopy, [this, flag, taskCopy, st, proceed] (CalibResult nc)
    {
        if (*flag)
            bisectStep (taskCopy, st, nc, proceed);
    });
}

void SessionController::runPluginTake (const PlanTake& t, DoneFn done)
{
    auto& P = *deps.project;
    juce::String why;
    if (! retakeAllowed (t, why))
    {
        failures[t.id] = why;
        done (false, why);
        return;
    }
    log ("Take " + juce::String (t.index) + " " + t.id + " (" + t.purpose + ")");
    P.takeDir (t).createDirectory();
    beginWork (t, "calibrating");
    takeActive = true;
    lastProblems.clear();
    auto achieved = makeObject();
    juce::StringArray required;
    applyTakeSettings (t, achieved, lastProblems, required);
    if (! required.isEmpty())
    {
        takeActive = false;
        const auto msg = "settings could not be applied: " + required.joinIntoString ("; ");
        endWork (t, false, msg);
        done (false, msg);
        return;
    }
    auto st = std::make_shared<BisectState>();
    const bool haveThr = deps.roles->has ("threshold") && t.settings["compressor"].toString() != "out";
    // The threshold search runs on the plan's sets_threshold take (the screen); old plans: the reference take.
    const bool source = isThresholdSource (t);
    const double refNorm = source ? -1.0 : referenceThreshold (t);
    // A take with no threshold_norm to reuse yet (source not recorded, or no role recorded it) searches by itself;
    // it stores nothing extra: only a threshold source records threshold_norm (recordTake).
    // Hardware has no knob readback, so a threshold move cannot be detected there (see wizard-design.md, Revision 6).
    st->search = haveThr && (source || refNorm < 0.0);
    if (haveThr && ! st->search)
    {
        deps.plugin->setParamNormalized (deps.roles->get ("threshold"), (float) refNorm);
        const auto* src = thresholdSourceFor (t);
        log ("  threshold reused from take " + (src != nullptr ? src->id : juce::String ("?")) + ": "
             + roleText (*deps.plugin, *deps.roles, "threshold"));
    }
    else if (! haveThr && t.settings["compressor"].toString() != "out")
        log ("  no threshold role: the calibration is only a check.");
    auto flag = alive;
    const auto taskCopy = t;
    auto proceed = [this, flag, taskCopy, done] (CalibResult c)
    {
        if (! *flag)
            return;
        if (! c.valid)
        {
            takeActive = false;
            endWork (taskCopy, c.aborted || stopping(), c.error);
            done (false, c.error);
            return;
        }
        if (stopping())
        {
            takeActive = false;
            endWork (taskCopy, true, {});
            done (false, "stopped");
            return;
        }
        recordTake (taskCopy, c, false, done);
    };
    calibrate (t, [this, flag, taskCopy, st, proceed] (CalibResult c)
    {
        if (*flag)
            bisectStep (taskCopy, st, c, proceed);
    });
}
}
