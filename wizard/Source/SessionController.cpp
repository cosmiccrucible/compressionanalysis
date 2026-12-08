#include "SessionController.h"
#include <algorithm>
#include <cmath>

namespace wizard
{
namespace
{
    juce::var cloneVar (const juce::var& v) { return juce::JSON::parse (juce::JSON::toString (v, true)); }

    // FNV-1a over the file's bytes (identifies "this plan.json").
    juce::String fileDigest (const juce::File& f)
    {
        juce::MemoryBlock mb;
        if (! f.loadFileAsData (mb))
            return {};
        juce::uint64 h = 1469598103934665603ull;
        auto* p = static_cast<const juce::uint8*> (mb.getData());
        for (size_t i = 0; i < mb.getSize(); ++i)
            h = (h ^ p[i]) * 1099511628211ull;
        return juce::String::toHexString ((juce::int64) h) + "/" + juce::String ((juce::int64) mb.getSize());
    }
}

SessionController::SessionController()
{
    waitTimer.fn = [this]
    {
        if (bgPending > 0)
            return;
        waitTimer.stopTimer();
        auto w = std::move (waiters);
        waiters.clear();
        for (auto& f : w)
            f();
    };
}

SessionController::~SessionController()
{
    *alive = false;
    waitTimer.stopTimer();
    autoTimer.stopTimer();
    replanTimer.stopTimer();
}

//==============================================================================
// Plan and status

// Start-up housekeeping: calibration.tmp folders of interrupted takes, and probe generations that
// neither the current session nor any take.json refers to.
void SessionController::cleanupStale()
{
    if (autoOn || takeActive || phase2 == Phase2::Running)
        return;
    auto& P = *deps.project;
    juce::String allTakeJson;
    for (auto& t : thePlan.takes)
    {
        P.takeDir (t).getChildFile ("calibration.tmp").deleteRecursively();
        allTakeJson << P.takeDir (t).getChildFile ("take.json").loadFileAsString();
    }
    const int cur = P.getInt ("session_gen", 0);
    for (auto& d : P.sessionProbesDir().findChildFiles (juce::File::findDirectories, false, "gen_*"))
    {
        const int n = d.getFileName().fromFirstOccurrenceOf ("gen_", false, false).getIntValue();
        if (n != cur && ! allTakeJson.contains ("gen_" + juce::String (n) + "\\"))
        {
            log ("Removing the unused probe generation " + d.getFullPathName());
            d.deleteRecursively();
        }
    }
}

juce::String SessionController::sigFor (const PlanTake& t) const
{
    return juce::JSON::toString (t.settings, true) + "|" + t.probe + "|" + juce::String (deps.sampleRate);
}

bool SessionController::hasRecording (const PlanTake& t) const
{
    return deps.project->takeDir (t).getChildFile ("recorded.wav").existsAsFile();
}

std::vector<juce::String> SessionController::mismatchedTakes() const
{
    std::vector<juce::String> out;
    auto& P = *deps.project;
    for (auto& t : thePlan.takes)
    {
        const auto old = P.takeField (t.id, "sig").toString();
        if (P.takeStatus (t.id) != TakeStatus::Pending && old.isNotEmpty() && old != sigFor (t))
            out.push_back (t.id);
    }
    return out;
}

void SessionController::resetMismatched()
{
    auto& P = *deps.project;
    for (auto& id : mismatchedTakes())
    {
        const auto* t = thePlan.find (id);
        if (t == nullptr)
            continue;
        bumpTake (id);
        P.setTakeStatus (id, TakeStatus::Pending, "plan changed; retake needed");
        if (t->reference)
            invalidatePhase2 (*t);
    }
    changed();
}

// The library version a recording was made with: take.json's library_version (missing = 1). A phase-2 take
// was recorded with a probe of a session generation, which can be older than the static library: its
// library.json (parent of the <kind> folder of probe_wav) is the truth, so the smaller of the two counts.
static int recordedProbeVersion (const juce::var& takeJson)
{
    int v = takeJson.hasProperty ("library_version") ? juce::jmax (1, (int) takeJson["library_version"]) : 1;
    if ((int) takeJson["phase"] >= 2)
    {
        const auto wavPath = takeJson["probe_wav"].toString();
        if (wavPath.isNotEmpty())
        {
            const auto genLib = juce::JSON::parse (juce::File (wavPath).getParentDirectory().getParentDirectory().getChildFile ("library.json"));
            if (genLib.isObject() && genLib.hasProperty ("library_version"))
                v = juce::jmin (v, juce::jmax (1, (int) genLib["library_version"]));   // missing / 0 counts as 1
        }
    }
    return v;
}

std::vector<SessionController::OutdatedTake> SessionController::outdatedTakes() const
{
    std::vector<OutdatedTake> out;
    if (deps.project == nullptr)
        return out;
    auto& P = *deps.project;
    for (auto& t : thePlan.takes)
    {
        if (! isActive (t) || ! hasRecording (t))
            continue;
        const auto st = P.takeStatus (t.id);
        if (st != TakeStatus::Done && st != TakeStatus::Failed && st != TakeStatus::Analysing)
            continue;   // Pending is queued already
        const auto rev = ProbeLibrary::revisionOf (t.probe);
        const auto tj = juce::JSON::parse (P.takeDir (t).getChildFile ("take.json"));
        if (! tj.isObject())
            continue;
        const int rec = recordedProbeVersion (tj);
        if (rec >= rev.version)
            continue;
        OutdatedTake o;
        o.id = t.id;
        o.recordedVersion = rec;
        o.neededVersion = rev.version;
        o.change = rev.change;
        o.reference = t.reference;
        o.recommended = rev.recommended && ! t.reference;
        out.push_back (o);
    }
    return out;
}

void SessionController::queueRetakes (const std::vector<juce::String>& ids)
{
    auto& P = *deps.project;
    for (auto& id : ids)
    {
        const auto* t = thePlan.find (id);
        if (t == nullptr || P.takeStatus (id) == TakeStatus::Running)
            continue;
        bumpTake (id);
        deferredAnalysis.erase (std::remove (deferredAnalysis.begin(), deferredAnalysis.end(), id), deferredAnalysis.end());
        P.setTakeStatus (id, TakeStatus::Pending, "retake required (probe updated)");
        failures.erase (id);
        log ("Take " + id + ": retake required, its probe '" + t->probe + "' was updated after it was recorded.");
    }
    // refreshSessionProbes() does nothing while a reference is not Done, so the loaded generation would stay in use.
    // Forget it when it cannot serve a queued take, or when a reference is queued (its probes come from the old
    // reference): canStart then waits for the reference / a new generation. Done takes alone never get here.
    if (phase2 == Phase2::Ready)
    {
        bool refQueued = false;
        for (auto& id : ids)
            if (const auto* t = thePlan.find (id))
                refQueued = refQueued || t->reference;
        juce::String err;
        if (refQueued)
        {
            phase2 = Phase2::None;
            log ("A reference take is queued for retake: the phase-2 probes wait for it.");
        }
        else if (! loadSessionLibs (err))
        {
            phase2 = Phase2::None;
            log ("The phase-2 probes can no longer be used (" + err + ").");
        }
    }
    rebuildAutoList();
    refreshSessionProbes();
    changed();
}

// Another project was opened or created: nothing of the previous project's plan may remain.
void SessionController::clearPlan()
{
    // Every calibration / analysis still running belongs to the old project: its callback must see a stale
    // epoch and drop the result instead of writing it into the new project.
    for (auto& t : thePlan.takes)
        bumpTake (t.id);
    for (auto& e : takeEpochs)
        ++e.second;
    inFlight.clear();      // the new project's Analysing takes are re-queued by its loadPlan
    ++projectEpoch;
    forced.clear();
    thePlan = Plan();
    ++planEpoch;
    ++phase2Epoch;
    planDigest.clear();
    phase2 = Phase2::None;
    phase2Err.clear();
    phase2Announced = false;
    sessionLibs.clear();
    deferredAnalysis.clear();
    failures.clear();
    prevStatus.clear();
    replanFailedKey.clear();
    screenNoticeText.clear();
    changed();
}

// Loads plan.json. Statuses are NOT reset here: a take whose settings no longer match is reported by
// mismatchedTakes() and only reset (after the user agreed) by resetMismatched().
bool SessionController::loadPlan (juce::String& error)
{
    auto& P = *deps.project;
    if (! thePlan.load (P.planFile(), error))
        return false;
    ++planEpoch;
    planDigest = fileDigest (P.planFile());
    cleanupStale();
    for (auto& t : thePlan.takes)
        if (P.takeStatus (t.id) == TakeStatus::Running)
        {
            bumpTake (t.id);
            const auto ps = P.takeField (t.id, "prev_status").toString();
            if (ps.isNotEmpty() && hasRecording (t))
                P.setTakeStatus (t.id, takeStatusFromString (ps), P.takeField (t.id, "prev_message").toString());   // the earlier take survived
            else
                P.setTakeStatus (t.id, TakeStatus::Pending, "interrupted");
            clearPrev (t.id);
        }
    // Probes first: an Analysing phase-2 take must not be analysed against missing or stale probes.
    refreshSessionProbes();
    for (auto& t : thePlan.takes)
        if (P.takeStatus (t.id) == TakeStatus::Analysing && inFlight.count (t.id) == 0)
        {
            if (! hasRecording (t))
                P.setTakeStatus (t.id, TakeStatus::Pending, "interrupted");
            else if (t.phase < 2 || phase2 == Phase2::Ready)
                queueAnalysis (t);
            else
                deferredAnalysis.push_back (t.id);
        }
    // A revised plan that was already produced for these screen analyses: show its verdict again.
    screenNoticeText.clear();
    if (! thePlan.replanAfter.empty() && P.getString ("replan_key") == replanKey())
        screenNoticeText = buildScreenNotice();
    checkReplan();
    return true;
}


//==============================================================================
// Threshold source

const PlanTake* SessionController::thresholdSourceFor (const PlanTake& t) const
{
    const auto slug = modeSlug (t.mode);
    for (auto& r : thePlan.takes)
        if (r.setsThreshold && modeSlug (r.mode) == slug)
            return &r;
    for (auto& r : thePlan.takes)   // old plans, or a mode without its own screen: the mode's reference take
        if (r.reference && modeSlug (r.mode) == slug)
            return &r;
    return nullptr;
}

bool SessionController::isThresholdSource (const PlanTake& t) const
{
    const auto* s = thresholdSourceFor (t);
    return s != nullptr && s->id == t.id;
}

// A retake of the threshold-setting take moved the threshold: every other take of the mode was recorded
// with the old one. The reference take also drops the phase-2 probes made from it.
void SessionController::invalidateDownstreamOfThreshold (const PlanTake& source)
{
    auto& P = *deps.project;
    const auto slug = modeSlug (source.mode);
    for (auto& t : thePlan.takes)
    {
        if (t.id == source.id || modeSlug (t.mode) != slug || ! hasRecording (t))
            continue;
        const auto st = P.takeStatus (t.id);
        if (st == TakeStatus::Running)
            continue;
        bumpTake (t.id);
        deferredAnalysis.erase (std::remove (deferredAnalysis.begin(), deferredAnalysis.end(), t.id), deferredAnalysis.end());
        P.setTakeStatus (t.id, TakeStatus::Pending, "retake required (threshold changed)");
        log ("Take " + t.id + ": retake required, the threshold moved when " + source.id + " was retaken.");
        if (t.reference)
            invalidatePhase2 (t);
    }
    changed();
}

//==============================================================================
// Memory screen replan

// Identifies "these screen analyses, this plan": stored in project.json once the replan for them ran.
juce::String SessionController::replanKey() const
{
    juce::String s;
    for (auto& id : thePlan.replanAfter)
        s << id << "@" << deps.project->takeField (id, "analysed_at").toString() << ";";
    return s + planDigest;
}

bool SessionController::replanPending() const
{
    if (thePlan.replanAfter.empty() || deps.project == nullptr)
        return false;
    return deps.project->getString ("replan_key") != replanKey();
}

bool SessionController::replanBlocksOthers() const
{
    if (replanActive)
        return true;
    if (! replanPending() || replanFailedKey == replanKey())
        return false;
    for (auto& id : thePlan.replanAfter)
    {
        const auto* t = thePlan.find (id);
        if (t == nullptr)
            return false;
        const auto st = status (*t);
        if (st != TakeStatus::Done && st != TakeStatus::Analysing)   // the screen is not recorded: nothing to wait for
            return false;
    }
    return true;
}

void SessionController::checkReplan()
{
    if (replanActive || ! replanPending() || replanFailedKey == replanKey() || deps.fg == nullptr)
        return;
    for (auto& id : thePlan.replanAfter)
    {
        const auto* t = thePlan.find (id);
        if (t == nullptr || status (*t) != TakeStatus::Done || inFlight.count (id) > 0)
            return;   // not all screen takes are analysed yet
    }
    bool rendering = takeActive;
    for (auto& t : thePlan.takes)
        if (status (t) == TakeStatus::Running)
            rendering = true;
    if (rendering)
    {
        replanTimer.fn = [this] { replanTimer.stopTimer(); checkReplan(); };
        replanTimer.startTimer (700);
        return;
    }
    startReplan();
}

void SessionController::startReplan()
{
    auto& P = *deps.project;
    replanActive = true;
    const auto key = replanKey();
    const int ep = planEpoch;
    const auto digestAtStart = planDigest;
    const auto tmp = P.dir().getChildFile ("plan.replan.tmp.json");
    tmp.deleteFile();
    log ("Memory screen analysed: re-running the plan...");
    changed();
    auto flag = alive;
    const auto libDir = deps.library != nullptr ? deps.library->dir().getFullPathName() : juce::String();
    deps.fg->push ({ "plan", "--questionnaire", P.projectFile().getFullPathName(), "--library", libDir,
                     "--out", tmp.getFullPathName(), "--json" },
                   [this, flag, ep, key, digestAtStart, tmp] (int code, const juce::StringArray& lines)
                   {
                       if (! *flag)
                           return;
                       auto& Pr = *deps.project;
                       auto fail = [&] (const juce::String& why)
                       {
                           tmp.deleteFile();
                           replanFailedKey = key;
                           finishReplan (false, why);
                       };
                       if (code == -2)
                       {
                           // Cancelled (not a failure): try again shortly, never remember it as failed.
                           tmp.deleteFile();
                           replanActive = false;
                           log ("Replan was cancelled; it is retried.");
                           changed();
                           replanTimer.fn = [this] { replanTimer.stopTimer(); checkReplan(); };
                           replanTimer.startTimer (700);
                           return;
                       }
                       if (ep != planEpoch || fileDigest (Pr.planFile()) != digestAtStart)
                       {
                           tmp.deleteFile();
                           replanActive = false;
                           log ("Replan result ignored: the plan changed meanwhile.");
                           changed();
                           checkReplan();
                           return;
                       }
                       if (code != 0 || ! tmp.existsAsFile())
                       {
                           auto why = engineResult (lines)["error"].toString();
                           fail (why.isEmpty() ? "plan failed (exit " + juce::String (code) + ")" : why);
                           return;
                       }
                       Plan np;
                       juce::String perr;
                       if (! np.load (tmp, perr))
                       {
                           fail (perr);
                           return;
                       }
                       bool rendering = takeActive;
                       for (auto& t : thePlan.takes)
                           if (status (t) == TakeStatus::Running)
                               rendering = true;
                       if (rendering)
                       {
                           tmp.deleteFile();
                           replanActive = false;
                           log ("Replan result dropped: a take started rendering; it is retried afterwards.");
                           checkReplan();
                           return;
                       }
                       // Statuses and messages live in project.json by take id, and Project::takeDir finds a take's
                       // folder by id whatever its number, so a shifted index needs no renaming.
                       if (! tmp.moveFileTo (Pr.planFile()))
                       {
                           fail ("cannot replace plan.json");
                           return;
                       }
                       juce::String lerr;
                       if (! loadPlan (lerr))
                       {
                           fail (lerr);
                           return;
                       }
                       replanActive = false;
                       replanFailedKey.clear();
                       Pr.set ("replan_key", replanKey());
                       screenNoticeText = buildScreenNotice();
                       log (screenNoticeText.isNotEmpty() ? screenNoticeText : juce::String ("Plan revised after the memory screen."));
                       rebuildAutoList();
                       int req = 0, opt = 0;
                       for (auto& t : thePlan.takes)
                           (t.optional ? opt : req)++;
                       log ("Revised plan: " + juce::String ((int) thePlan.takes.size()) + " takes (" + juce::String (req)
                            + " required, " + juce::String (opt) + " optional).");
                       changed();
                   }, kReplanTag);   // its own tag: Stop (cancelTag (kEngineTag)) does not cancel the replan
}

void SessionController::finishReplan (bool ok, const juce::String& why)
{
    replanActive = false;
    if (! ok)
    {
        screenNoticeText = "Memory screen: the plan could not be revised (" + why + "). Continuing with the original plan.";
        log (screenNoticeText);
    }
    changed();
}

// The auto list was made before the replan: keep what was already processed, then append whatever the revised
// plan needs (new required takes, takes that became optional drop out through isActive).
void SessionController::rebuildAutoList()
{
    if (! autoOn || ! forced.empty())
        return;
    std::vector<juce::String> list (autoList.begin(), autoList.begin() + (std::ptrdiff_t) std::min (autoPos, autoList.size()));
    for (auto& t : thePlan.takes)
        if (isActive (t) && (status (t) == TakeStatus::Pending || status (t) == TakeStatus::Failed)
            && std::find (list.begin(), list.end(), t.id) == list.end())
            list.push_back (t.id);
    autoPos = std::min (autoPos, list.size());
    autoList = std::move (list);
}

// Plain-words verdict of the memory screen(s) of the current plan.
juce::String SessionController::buildScreenNotice() const
{
    if (! thePlan.screenVerdicts.isObject())
        return {};
    juce::StringArray parts;
    bool anyMemory = false, anyNone = false;
    auto* obj = thePlan.screenVerdicts.getDynamicObject();
    const bool several = obj != nullptr && obj->getProperties().size() > 1;
    if (obj != nullptr)
        for (auto& nv : obj->getProperties())
        {
            const auto v = nv.value;
            const auto verdict = v["verdict"].toString();
            juce::String label = "Memory screen";
            if (several)
                if (const auto* t = thePlan.find (nv.name.toString()))
                    label << " (" << (t->settings["release_behaviour"].toString().isNotEmpty() ? t->settings["release_behaviour"].toString() + " release" : t->id) << ")";
            const auto metrics = [&]
            {
                juce::StringArray m;
                if (v.hasProperty ("duration_ratio") && ! v["duration_ratio"].isVoid())
                    m.add ("long/short recovery " + juce::String ((double) v["duration_ratio"], 1) + "x");
                if (v.hasProperty ("history_ratio") && ! v["history_ratio"].isVoid())
                    m.add ("after-hit " + juce::String ((double) v["history_ratio"], 1) + "x");
                return m.joinIntoString (", ");
            }();
            if (verdict == "memory")
            {
                anyMemory = true;
                parts.add (label + ": release memory detected (" + metrics + ").");
            }
            else if (verdict == "none")
            {
                anyNone = true;
                parts.add (label + ": no release memory detected.");
            }
            else
            {
                anyMemory = true;
                parts.add (label + ": inconclusive (" + metrics + "); treated as memory.");
            }
        }
    if (parts.isEmpty())
        return {};
    juce::ignoreUnused (anyMemory, anyNone);
    bool dynRequired = false, dynOptional = false;
    for (auto& t : thePlan.takes)
        if (t.probe.startsWith ("dynamics"))
            (t.optional ? dynOptional : dynRequired) = true;
    if (dynRequired)
        parts.add ("The detailed dynamics take is included.");
    else if (dynOptional)
        parts.add ("The dynamics take is optional.");
    return parts.joinIntoString (" ");
}

bool SessionController::isActive (const PlanTake& t) const
{
    return ! t.optional || deps.project->takeSelected (t.id, t.defaultSelected);   // no stored choice: the plan's default_selected
}

TakeStatus SessionController::status (const PlanTake& t) const { return deps.project->takeStatus (t.id); }

bool SessionController::referenceDone() const
{
    // Every active reference take (one per mode) must be analysed.
    bool any = false;
    for (auto& t : thePlan.takes)
        if (t.reference && isActive (t))
        {
            if (status (t) != TakeStatus::Done)
                return false;
            any = true;
        }
    return any;
}

SessionProgress SessionController::progress() const
{
    SessionProgress p;
    double remainingEst = 0.0;
    for (auto& t : thePlan.takes)
    {
        if (! isActive (t))
            continue;
        ++p.total;
        const auto st = status (t);
        if (st == TakeStatus::Done)
            ++p.done;
        else if (st == TakeStatus::Failed)
            ++p.failed;
        else if (st == TakeStatus::Skipped)
            ++p.skipped;
        else if (st != TakeStatus::Analysing)
            remainingEst += t.estDuration + kTakeOverheadS;
    }
    const double ratio = sumEst > 0.0 ? sumActual / sumEst : (deps.plugin != nullptr ? 0.15 : 1.0);
    p.remainingS = remainingEst * ratio;
    return p;
}

bool SessionController::allSettled() const
{
    if (bgPending > 0)
        return false;
    for (auto& t : thePlan.takes)
    {
        if (! isActive (t))
            continue;
        const auto st = status (t);
        if (st == TakeStatus::Pending || st == TakeStatus::Running || st == TakeStatus::Analysing)
            return false;
        if (! t.optional && st != TakeStatus::Done)   // a required take that failed or was skipped is not settled
            return false;
    }
    return ! thePlan.takes.empty();
}

const PlanTake* SessionController::nextPending() const
{
    for (auto& t : thePlan.takes)
        if (isActive (t) && (status (t) == TakeStatus::Pending || status (t) == TakeStatus::Failed))
            return &t;
    return nullptr;
}

juce::String SessionController::settingsSummary (const PlanTake& t, bool diffOnly) const
{
    const PlanTake* ref = nullptr;
    if (diffOnly && ! t.reference)
        for (auto& r : thePlan.takes)
            if (r.reference && modeSlug (r.mode) == modeSlug (t.mode))
            {
                ref = &r;
                break;
            }
    juce::StringArray parts;
    if (auto* o = t.settings.getDynamicObject())
        for (auto& nv : o->getProperties())
        {
            if (nv.value.isVoid())
                continue;
            if (ref != nullptr && ref->settings[nv.name].toString() == nv.value.toString())
                continue;
            parts.add (nv.name.toString() + "=" + nv.value.toString());
        }
    return parts.joinIntoString (" ");
}

bool SessionController::canStart (const PlanTake& t, juce::String& why) const
{
    if (replanBlocksOthers() && std::find (thePlan.replanAfter.begin(), thePlan.replanAfter.end(), t.id) == thePlan.replanAfter.end())
    {
        why = replanActive ? "revising the plan after the memory screen..." : "analysing the memory screen";
        return false;
    }
    if (t.phase < 2 || phase2 == Phase2::Ready)
        return true;
    if (phase2 == Phase2::Failed)
        why = "the phase-2 probes could not be generated: " + phase2Err;
    else if (phase2 == Phase2::Running)
        why = "generating the phase-2 probes...";
    else
        why = "waiting for the reference take to be analysed";
    return false;
}

void SessionController::resetTake (const PlanTake& t)
{
    bumpTake (t.id);
    deps.project->setTakeStatus (t.id, TakeStatus::Pending, hasRecording (t) ? "retake requested" : "");
    failures.erase (t.id);
    changed();
}

bool SessionController::retakeAllowed (const PlanTake& t, juce::String& why) const
{
    const auto st = status (t);
    if (st == TakeStatus::Analysing || inFlight.count (t.id) > 0)
        why = "the analysis of the previous recording is still running";
    else if (st == TakeStatus::Running || takeActive)
        why = "a take is being recorded";
    else
        return true;
    return false;
}

juce::String SessionController::lastFailure (const PlanTake& t) const
{
    auto it = failures.find (t.id);
    return it == failures.end() ? juce::String() : it->second;
}

// Marks the take as being worked on. Remembers the state it had so that an aborted or failed retake
// can put it back untouched.
void SessionController::beginWork (const PlanTake& t, const juce::String& message)
{
    auto& P = *deps.project;
    if (P.takeStatus (t.id) != TakeStatus::Running)
    {
        prevStatus[t.id] = { P.takeStatus (t.id), P.takeMessage (t.id) };
        // Also on disk: after a crash the earlier take can be put back (loadPlan).
        P.setTakeField (t.id, "prev_status", toString (P.takeStatus (t.id)));
        P.setTakeField (t.id, "prev_message", P.takeMessage (t.id));
    }
    failures.erase (t.id);
    P.setTakeStatus (t.id, TakeStatus::Running, message);
    changed();
}

void SessionController::clearPrev (const juce::String& id)
{
    prevStatus.erase (id);
    deps.project->setTakeField (id, "prev_status", juce::var());
    deps.project->setTakeField (id, "prev_message", juce::var());
}

void SessionController::endWork (const PlanTake& t, bool aborted, const juce::String& message)
{
    auto& P = *deps.project;
    auto it = prevStatus.find (t.id);
    if (hasRecording (t) && it != prevStatus.end() && it->second.status != TakeStatus::Running
        && it->second.status != TakeStatus::Analysing)
        P.setTakeStatus (t.id, it->second.status, it->second.message);   // the earlier take stays as it was
    else
        P.setTakeStatus (t.id, aborted ? TakeStatus::Pending : TakeStatus::Failed, aborted ? juce::String() : message);
    clearPrev (t.id);
    if (! aborted)
        failures[t.id] = message;
    changed();
}

bool SessionController::resolveProbe (const PlanTake& t, ProbeInfo& out, juce::String& err) const
{
    const ProbeInfo* p = nullptr;
    auto findSession = [&] () -> const ProbeInfo*
    {
        auto it = sessionLibs.find (modeSlug (t.mode));
        if (it == sessionLibs.end())
            it = sessionLibs.find ({});
        return it != sessionLibs.end() ? it->second.find (t.probe) : nullptr;
    };
    if (t.phase >= 2)
        p = findSession();
    if (p == nullptr && deps.library != nullptr)
        p = deps.library->find (t.probe);
    if (p == nullptr)
        p = findSession();
    if (p == nullptr || ! p->wav.existsAsFile() || ! p->manifest.existsAsFile())
    {
        err = "probe '" + t.probe + "' is not in the library";
        return false;
    }
    out = *p;
    return true;
}

//==============================================================================
// Phase 2

void SessionController::refreshSessionProbes()
{
    if (! referenceDone() || phase2 == Phase2::Running)
        return;
    juce::String err;
    if (phase2 == Phase2::Ready)
    {
        // A replan or a newly ticked take can need probes the loaded generation lacks (one made before
        // Revision 8 has no hysteresis / detector / stereo link probe): check again, make a new one if so.
        if (loadSessionLibs (err))
            return;
        log ("The phase-2 probes no longer cover the plan (" + err + "); generating a new set.");
        phase2 = Phase2::None;
    }
    if (loadSessionLibs (err))
    {
        phase2 = Phase2::Ready;
        phase2BecameReady();
        changed();
        return;
    }
    startPhase2();
}

juce::String SessionController::modeSlug (const juce::var& mode)
{
    juce::String s, in = mode.isVoid() ? juce::String() : mode.toString().toLowerCase();
    for (auto c : in)
        s << (juce::CharacterFunctions::isLetterOrDigit (c) && c < 128 ? juce::String::charToString (c) : juce::String ("_"));
    return s;
}

// The generation in use is recorded in project.json ("session_gen"); the probes live in
// session_probes/gen_N/ (per mode: gen_N/<slug>/), each generation written once and never modified,
// so a take.json never points at files that were rewritten later.
bool SessionController::loadSessionLibs (juce::String& err)
{
    sessionLibs.clear();
    const int gen = deps.project->getInt ("session_gen", 0);
    if (gen <= 0)
    {
        err = "no phase-2 probes generated yet";
        return false;
    }
    const auto base = deps.project->sessionProbesDir().getChildFile ("gen_" + juce::String (gen));
    juce::StringArray slugs;
    for (auto& t : thePlan.takes)
        if (t.phase >= 2 && isActive (t))
            slugs.addIfNotAlreadyThere (modeSlug (t.mode));
    if (slugs.isEmpty())
        slugs.add ({});
    for (auto& slug : slugs)
    {
        ProbeLibrary lib;
        if (! lib.load (slug.isEmpty() ? base : base.getChildFile (slug), err))
        {
            sessionLibs.clear();
            return false;
        }
        if (lib.sampleRate() != deps.sampleRate)
        {
            err = "the phase-2 probes were made at " + juce::String (lib.sampleRate()) + " Hz, the project rate is "
                  + juce::String (deps.sampleRate) + " Hz";
            sessionLibs.clear();
            return false;
        }
        // A generation made before Revision 8 has no hysteresis / detector / stereo link probes: make a new one.
        for (auto& t : thePlan.takes)
            if (t.phase >= 2 && isActive (t) && modeSlug (t.mode) == slug
                && (t.probe == "hysteresis" || t.probe == "detector" || t.probe == "stereo_link")
                && lib.find (t.probe) == nullptr)
            {
                err = "the phase-2 probes lack '" + t.probe + "' (made before this plan)";
                sessionLibs.clear();
                return false;
            }
        // A generation older than a probe's last change cannot serve a take that is still to be recorded.
        // Done takes alone never force a new generation.
        for (auto& t : thePlan.takes)
            if (t.phase >= 2 && isActive (t) && modeSlug (t.mode) == slug
                && (status (t) == TakeStatus::Pending || status (t) == TakeStatus::Failed)
                && juce::jmax (1, lib.libraryVersion()) < ProbeLibrary::revisionOf (t.probe).version)
            {
                err = "the phase-2 probes predate the " + t.probe + " update";
                sessionLibs.clear();
                return false;
            }
        sessionLibs[slug] = std::move (lib);
    }
    return true;
}

// A reference take was just re-recorded. The probes made from the old reference are stale: forget them
// (they stay on disk, old take.json files point at them) and mark the takes recorded with them as
// needing a retake. Nothing is re-analysed against the new probes.
void SessionController::invalidatePhase2 (const PlanTake& ref)
{
    auto& P = *deps.project;
    ++phase2Epoch;
    sessionLibs.clear();
    phase2 = Phase2::None;
    phase2Err.clear();
    P.set ("session_gen", 0);
    const auto slug = modeSlug (ref.mode);
    for (auto& t : thePlan.takes)
    {
        if (t.phase < 2 || modeSlug (t.mode) != slug)
            continue;
        bumpTake (t.id);   // an analysis still running against the old probes is ignored
        deferredAnalysis.erase (std::remove (deferredAnalysis.begin(), deferredAnalysis.end(), t.id), deferredAnalysis.end());
        const auto st = P.takeStatus (t.id);
        if (hasRecording (t) && (st == TakeStatus::Done || st == TakeStatus::Failed || st == TakeStatus::Analysing))
        {
            P.setTakeStatus (t.id, TakeStatus::Pending, "retake required (probes changed)");
            log ("Take " + t.id + ": retake required, its probe was made from the old reference.");
        }
    }
    changed();
}

void SessionController::phase2BecameReady()
{
    // Takes that failed only because their probe was missing from the old generation can run now.
    for (auto& t : thePlan.takes)
        if (t.phase >= 2 && status (t) == TakeStatus::Failed && ! hasRecording (t)
            && deps.project->takeMessage (t.id).endsWith ("is not in the library"))
        {
            deps.project->setTakeStatus (t.id, TakeStatus::Pending, {});
            failures.erase (t.id);
        }
    auto list = std::move (deferredAnalysis);
    deferredAnalysis.clear();
    for (auto& id : list)
        if (const auto* t = thePlan.find (id))
            if (status (*t) == TakeStatus::Analysing && hasRecording (*t) && inFlight.count (id) == 0)
                queueAnalysis (*t);
}

void SessionController::startPhase2()
{
    auto& P = *deps.project;
    int gen = 1;
    {
        auto dirs = P.sessionProbesDir().findChildFiles (juce::File::findDirectories, false, "gen_*");
        for (auto& d : dirs)
            gen = juce::jmax (gen, d.getFileName().fromFirstOccurrenceOf ("gen_", false, false).getIntValue() + 1);
    }
    const auto out = P.sessionProbesDir().getChildFile ("gen_" + juce::String (gen));
    phase2 = Phase2::Running;
    log ("Generating the phase-2 probes from the reference model(s) into " + out.getFullPathName() + "...");
    changed();
    auto flag = alive;
    const int ep = phase2Epoch;
    juce::StringArray args { "make-session-probes", "--project", P.dir().getFullPathName(), "--out", out.getFullPathName(),
                             "--sr", juce::String (deps.sampleRate), "--json" };
    if (deps.phase2ArgsHook)
        deps.phase2ArgsHook (args);
    deps.bg->push (args,
                   [this, flag, ep, gen] (int code, const juce::StringArray& lines)
                   {
                       if (! *flag || ep != phase2Epoch)
                           return;   // superseded by a reference retake or a plan change
                       juce::String err;
                       if (code == 0)
                           deps.project->set ("session_gen", gen);
                       if (code == 0 && loadSessionLibs (err))
                       {
                           phase2 = Phase2::Ready;
                           phase2Err.clear();
                           log ("Phase-2 probes ready (generation " + juce::String (gen) + ").");
                           phase2BecameReady();
                       }
                       else
                       {
                           deps.project->set ("session_gen", 0);
                           phase2 = Phase2::Failed;
                           // The engine's own error text, from the RESULT line or the last "error:" line.
                           phase2Err = engineResult (lines)["error"].toString();
                           for (int i = lines.size(); --i >= 0 && phase2Err.isEmpty();)
                               if (lines[i].startsWith ("error:"))
                                   phase2Err = lines[i].fromFirstOccurrenceOf ("error:", false, false).trim();
                           if (phase2Err.isEmpty())
                               phase2Err = "make-session-probes exit " + juce::String (code) + " " + err;
                           log ("make-session-probes failed (exit " + juce::String (code) + "): " + phase2Err);
                           for (auto& id : deferredAnalysis)
                               deps.project->setTakeStatus (id, TakeStatus::Pending, "interrupted; the phase-2 probes are unavailable");
                           deferredAnalysis.clear();
                       }
                       changed();
                   });
}

// True when a phase-2 take cannot become startable in this run (the probes failed, or a reference
// take is neither done nor on its way).
bool SessionController::phase2Hopeless (juce::String& why) const
{
    if (phase2 == Phase2::Failed)
    {
        why = "the phase-2 probes could not be generated: " + phase2Err;
        return true;
    }
    for (auto& t : thePlan.takes)
        if (t.reference && isActive (t))
        {
            const auto st = status (t);
            if (st != TakeStatus::Done && st != TakeStatus::Analysing && st != TakeStatus::Running
                && ! (st == TakeStatus::Pending && autoOn && ! stopFlag
                      && std::find (autoList.begin() + (std::ptrdiff_t) std::min (autoPos, autoList.size()), autoList.end(), t.id) != autoList.end()))
            {
                why = "the reference take " + t.id + " is not done";
                return true;
            }
        }
    return false;
}

double SessionController::referenceThreshold (const PlanTake& t) const
{
    // The normalized threshold the take reuses: the one recorded by its mode's threshold source take.
    if (const auto* r = thresholdSourceFor (t))
    {
        const auto v = deps.project->takeField (r->id, "threshold_norm");
        if (v.isDouble() || v.isInt())
            return (double) v;
    }
    return -1.0;
}

//==============================================================================
// Analysis

void SessionController::whenAnalysesDone (std::function<void()> cb)
{
    if (bgPending == 0)
    {
        cb();
        return;
    }
    waiters.push_back (std::move (cb));
    waitTimer.startTimer (300);
}

void SessionController::queueAnalysis (const PlanTake& t)
{
    auto& P = *deps.project;
    ProbeInfo probe;
    juce::String err;
    const auto dir = P.takeDir (t);
    if (t.phase >= 2 && phase2 != Phase2::Ready)
    {
        // The phase-2 probes are being (re)generated: analyse when they are ready (phase2BecameReady).
        P.setTakeStatus (t.id, TakeStatus::Analysing, "waiting for the phase-2 probes");
        if (std::find (deferredAnalysis.begin(), deferredAnalysis.end(), t.id) == deferredAnalysis.end())
            deferredAnalysis.push_back (t.id);
        changed();
        return;
    }
    if (! resolveProbe (t, probe, err))
    {
        P.setTakeStatus (t.id, TakeStatus::Failed, err);
        changed();
        return;
    }
    dir.getChildFile ("analysis").deleteRecursively();
    P.setTakeStatus (t.id, TakeStatus::Analysing, "analysing");
    ++bgPending;
    inFlight.insert (t.id);
    changed();
    const auto rec = dir.getChildFile ("recorded.wav");
    deps.bg->push ({ "check-markers", probe.wav.getFullPathName(), rec.getFullPathName(), "--manifest",
                     probe.manifest.getFullPathName(), "--out", dir.getChildFile ("markers.json").getFullPathName() },
                   [this, id = t.id] (int code, const juce::StringArray&)
                   { if (code != 0) log ("check-markers (" + id + ") exit " + juce::String (code) + "; analysis continues"); });
    auto flag = alive;
    const auto taskCopy = t;
    const int ep = epochOf (t.id);
    const int pe = projectEpoch;
    deps.bg->push ({ "analyze-take", "--project", P.dir().getFullPathName(), "--take", dir.getFullPathName(), "--json" },
                   [this, flag, taskCopy, dir, ep, pe] (int code, const juce::StringArray& lines)
                   {
                       if (! *flag)
                           return;
                       --bgPending;
                       if (pe == projectEpoch)   // an old project's analysis must not clear the new project's entry
                           inFlight.erase (taskCopy.id);
                       if (ep != epochOf (taskCopy.id))
                       {
                           log ("Analysis of " + taskCopy.id + " ignored: the take or its probes changed meanwhile.");
                           changed();
                           return;
                       }
                       auto& Pr = *deps.project;
                       auto v = juce::JSON::parse (dir.getChildFile ("analysis").getChildFile ("take_summary.json"));
                       if (! v.isObject())
                           v = engineResult (lines);
                       const bool ok = (code == 0) && v.isObject() && (bool) v["ok"];
                       if (ok)
                       {
                           juce::StringArray w;
                           const auto cn = Pr.takeField (taskCopy.id, "calib_note").toString();
                           if (cn.isNotEmpty())
                               w.add (cn);   // e.g. "calibration warn: 3.2 dB GR"
                           if (v["warnings"].isArray())
                               for (auto& x : *v["warnings"].getArray())
                                   w.add (x.toString());
                           const auto warn = w.joinIntoString ("; ");
                           Pr.setTakeField (taskCopy.id, "analysed_at", juce::String (juce::Time::currentTimeMillis()));
                           Pr.setTakeStatus (taskCopy.id, TakeStatus::Done, warn);
                           log ("Take " + taskCopy.id + " analysed." + (warn.isNotEmpty() ? " WARNING: " + warn : juce::String()));
                       }
                       else
                       {
                           juce::String why = v.isObject() ? v["message"].toString() : juce::String();
                           if (why.isEmpty() && v.isObject() && v["reasons"].isArray())
                           {
                               juce::StringArray r;
                               for (auto& x : *v["reasons"].getArray())
                                   r.add (x.toString());
                               why = r.joinIntoString ("; ");
                           }
                           if (why.isEmpty())
                               why = "analysis not ok (exit " + juce::String (code) + ")";
                           Pr.setTakeStatus (taskCopy.id, TakeStatus::Failed, why);
                           log ("Take " + taskCopy.id + " analysis FAILED: " + why);
                       }
                       if (ok && taskCopy.reference)
                           refreshSessionProbes();
                       // The compressor-out distortion take finished: re-analyse the matching compressor-in
                       // take so its warning reflects the bypass.
                       if (ok && taskCopy.probe.startsWith ("distortion") && taskCopy.settings["compressor"].toString() == "out")
                           for (auto& o : thePlan.takes)
                               if (o.id != taskCopy.id && o.probe == taskCopy.probe && modeSlug (o.mode) == modeSlug (taskCopy.mode)
                                   && o.settings["compressor"].toString() != "out" && Pr.takeStatus (o.id) == TakeStatus::Done
                                   && hasRecording (o) && inFlight.count (o.id) == 0)
                               {
                                   log ("Re-analysing " + o.id + " now that the compressor-out take exists.");
                                   queueAnalysis (o);
                               }
                       changed();
                       if (ok)
                           checkReplan();   // memory screen: once every screen take is analysed the plan is revised
                   });
}

//==============================================================================
// Settings

// Sets every role the take needs. 'problems' collects warnings (a value that could only be approximated);
// 'required' collects what could not be set at all where the take is meaningless without it (the take then fails).
void SessionController::applyTakeSettings (const PlanTake& t, juce::var& achieved, juce::StringArray& problems,
                                           juce::StringArray& required)
{
    auto& plug = *deps.plugin;
    auto& roles = *deps.roles;
    // needed: the take cannot be recorded without this role. strict: a missed text match is also fatal.
    auto setRole = [&] (const juce::String& role, const juce::var& target, bool quietIfUnmapped, bool needed, bool strict) -> bool
    {
        if (! roles.has (role))
        {
            if (needed)
                required.add ("the role '" + role + "' is not mapped but this take needs it");
            else if (! quietIfUnmapped)
                problems.add ("role '" + role + "' is not mapped; setting not applied");
            return false;
        }
        const auto r = setRoleValue (plug, roles, role, target);
        setProp (achieved, role, r.text);
        if (! r.ok || r.message.isNotEmpty())
            problems.add (role + ": " + r.message);
        if (needed && strict && ! r.ok)
            required.add ("could not set '" + role + "' to " + target.toString() + ": " + r.message);
        log ("  set " + role + " -> " + r.text + (r.ok ? juce::String() : "   (MISSED: " + r.message + ")"));
        return r.ok;
    };
    const auto& s = t.settings;
    auto isNum = [] (const juce::var& v) { return v.isDouble() || v.isInt() || v.isInt64(); };

    setRole ("auto_gain", false, true, false, false);   // auto make-up gain would hide the gain reduction
    const auto comp = s["compressor"].toString();
    if (comp == "out")
        setRole ("bypass", true, false, true, true);
    else if (comp == "in")
        setRole ("bypass", false, true, false, false);

    const auto behaviour = s["release_behaviour"].toString();
    if (behaviour == "auto")
    {
        if (roles.has ("auto_release"))
            setRole ("auto_release", true, false, true, true);
        else if (roles.has ("release"))
            setRole ("release", "Auto", false, true, true);   // Auto as a position of the release knob
        else
            required.add ("release behaviour 'auto' needs an auto_release or release role");
    }
    else if (behaviour == "fixed" || behaviour == "opto")
        setRole ("auto_release", false, true, false, false);

    if (isNum (s["threshold"]))   setRole ("threshold", s["threshold"], false, false, false);
    if (isNum (s["ratio"]))       setRole ("ratio", s["ratio"], false, false, false);
    if (isNum (s["attack_ms"]))   setRole ("attack", s["attack_ms"], false, t.probe.startsWith ("attack"), false);
    if (isNum (s["release_s"]) && behaviour != "auto")
        setRole ("release", s["release_s"], false, behaviour == "fixed", false);
    if (isNum (s["makeup_db"]))
        setRole ("makeup", s["makeup_db"], false, false, false);
    else
        setRole ("makeup", 0.0, true, false, false);      // no make-up bias unless the plan asks for it
    setRole ("mix", 100.0, true, false, false);           // fully wet
    if (! s["mode"].isVoid() && s["mode"].toString().isNotEmpty())
        setRole ("mode", s["mode"], false, false, false);
    else if (! t.mode.isVoid() && t.mode.toString().isNotEmpty())
        setRole ("mode", t.mode, false, false, false);
}

juce::var SessionController::collectAchieved() const
{
    auto a = makeObject();
    if (deps.plugin != nullptr && deps.roles != nullptr)
        for (auto& r : roleNames())
            if (deps.roles->has (r))
                setProp (a, r, roleText (*deps.plugin, *deps.roles, r));
    return a;
}

juce::var SessionController::buildSettingsJson (const PlanTake& t, const juce::var& achieved) const
{
    auto s = cloneVar (t.settings);
    if (! s.isObject())
        s = makeObject();
    if (! t.mode.isVoid() && ! s.hasProperty ("mode"))
        setProp (s, "mode", t.mode);
    setProp (s, "take_id", t.id);
    setProp (s, "source", deps.plugin != nullptr ? "plugin" : "hardware");
    if (deps.plugin != nullptr)
    {
        setProp (s, "achieved", achieved);
        setProp (s, "plugin", pluginInfoBlock (*deps.plugin));
    }
    return s;
}

void SessionController::writeTakeJson (const PlanTake& t, const ProbeInfo& probe, const juce::var& achieved,
                                       const juce::StringArray& problems, const CalibResult& calib, bool overridden,
                                       const juce::String& state, double renderSeconds, int xruns)
{
    auto& P = *deps.project;
    auto j = makeObject();
    setProp (j, "id", t.id);
    setProp (j, "index", t.index);
    setProp (j, "phase", t.phase);
    setProp (j, "probe", t.probe);
    setProp (j, "probe_wav", probe.wav.getFullPathName());
    setProp (j, "probe_manifest", probe.manifest.getFullPathName());
    setProp (j, "library_version", deps.library != nullptr ? deps.library->libraryVersion() : 1);
    setProp (j, "sample_rate", deps.sampleRate);
    setProp (j, "reference", t.reference);
    setProp (j, "optional", t.optional);
    setProp (j, "mode", t.mode);
    setProp (j, "purpose", t.purpose);
    setProp (j, "settings", cloneVar (t.settings));
    setProp (j, "achieved", achieved);
    juce::Array<juce::var> pr;
    for (auto& p : problems)
        pr.add (p);
    setProp (j, "settings_problems", pr);
    setProp (j, "source", deps.plugin != nullptr ? "plugin" : "hardware");
    if (deps.plugin != nullptr)
        setProp (j, "plugin", pluginInfoBlock (*deps.plugin));
    auto c = makeObject();
    setProp (c, "verdict", calib.verdict);
    setProp (c, "gr_db", calib.grDb);
    setProp (c, "overridden", overridden);
    setProp (c, "valid", calib.valid);
    setProp (j, "calibration", c);
    setProp (j, "state", state);
    setProp (j, "record_seconds", renderSeconds);
    setProp (j, "xruns", xruns);
    setProp (j, "timestamp", nowIso());
    setProp (j, "app", "CompLensWizard");
    writeJsonFile (P.takeDir (t).getChildFile ("take.json"), j);
}

//==============================================================================
// Calibration and recording

void SessionController::calibrate (const PlanTake& t, std::function<void (CalibResult)> cb)
{
    CalibResult bad;
    const auto* cp = deps.library != nullptr ? deps.library->find ("calibration") : nullptr;
    if (cp == nullptr)
    {
        bad.error = "the calibration probe is not in the probe library";
        cb (bad);
        return;
    }
    // Written to calibration.tmp; it replaces calibration/ only when a take is recorded (retake safety).
    const auto dir = deps.project->takeDir (t).getChildFile ("calibration.tmp");
    dir.createDirectory();
    const auto rec = dir.getChildFile ("recorded.wav");
    const auto json = dir.getChildFile ("calibration.json");
    rec.deleteFile();
    json.deleteFile();
    const auto cpCopy = *cp;
    auto flag = alive;
    const int ep = epochOf (t.id);
    const auto id = t.id;
    juce::String err;
    deps.runner->setChannels (1);   // the calibration probe is mono; the stereo take is calibrated on its L channel
    const bool started = deps.runner->begin (cpCopy.wav, rec, 1.0,
        [this, flag, cb, cpCopy, rec, json, ep, id] (TakeRunner::Result r, int, const juce::String& msg)
        {
            if (! *flag)
                return;
            CalibResult c;
            if (r != TakeRunner::Result::Ok)
            {
                c.error = msg;
                c.aborted = r == TakeRunner::Result::Aborted;
                cb (c);
                return;
            }
            if (ep != epochOf (id) || stopping())
            {
                c.aborted = true;
                c.error = stopping() ? "stopped" : "superseded: the plan or the reference changed";
                cb (c);
                return;
            }
            juce::StringArray args { "analyze-calibration", cpCopy.wav.getFullPathName(), rec.getFullPathName(),
                                     "--manifest", cpCopy.manifest.getFullPathName() };
            if (loopJson().existsAsFile())
                args.addArray ({ "--loop", loopJson().getFullPathName() });
            args.addArray ({ "--out", json.getFullPathName(), "--json" });
            deps.fg->push (args, [this, flag, cb, json, ep, id] (int code, const juce::StringArray& lines)
            {
                if (! *flag)
                    return;
                CalibResult res;
                if (code == -2 || ep != epochOf (id) || stopping())
                {
                    res.aborted = true;
                    res.error = stopping() || code == -2 ? "stopped" : "superseded: the plan or the reference changed";
                    cb (res);
                    return;
                }
                auto v = json.existsAsFile() ? juce::JSON::parse (json) : engineResult (lines);
                if ((code != 0 && code != 2) || ! v.isObject() || v["verdict"].toString().isEmpty())
                {
                    res.error = "analyze-calibration failed (exit " + juce::String (code) + ")";
                    cb (res);
                    return;
                }
                res.valid = true;
                res.verdict = v["verdict"].toString();
                res.grDb = (double) v["gr_db"];
                res.suggestNull = v["suggest_threshold_change_db"].isVoid();
                res.suggestDb = res.suggestNull ? 0.0 : (double) v["suggest_threshold_change_db"];
                res.suggestion = v["suggestion"].toString();
                if (v["reasons"].isArray())
                    for (auto& x : *v["reasons"].getArray())
                        res.reasons.add (x.toString());
                cb (res);
            }, kEngineTag);
        }, err);
    if (! started)
    {
        bad.error = err;
        cb (bad);
    }
}

void SessionController::abortCurrent()
{
    if (deps.runner != nullptr)
        deps.runner->abort();
}

// Records the take. Nothing of an earlier recording is touched until the new one is complete: the runner
// writes recorded.wav through a temp file, and the old analysis, markers, calibration and take.json are
// replaced only in the Ok branch. An aborted or failed retake leaves the earlier take as it was.
void SessionController::recordTake (const PlanTake& t, const CalibResult& calib, bool overridden, DoneFn done)
{
    auto& P = *deps.project;
    juce::String err;
    if (! retakeAllowed (t, err) && status (t) != TakeStatus::Running)
    {
        failures[t.id] = err;
        done (false, err);
        return;
    }
    ProbeInfo probe;
    beginWork (t, "recording");
    if (! resolveProbe (t, probe, err))
    {
        endWork (t, false, err);
        done (false, err);
        return;
    }
    const auto dir = P.takeDir (t);
    dir.createDirectory();
    const auto rec = dir.getChildFile ("recorded.wav");
    const auto achieved = collectAchieved();
    if (deps.plugin == nullptr)
        lastProblems.clear();
    if (overridden)
        log ("OVERRIDE: take " + t.id + " will be recorded with calibration verdict " + calib.verdict
             + " (GR " + juce::String (calib.grDb, 1) + " dB)");
    takeActive = true;
    const double t0 = juce::Time::getMillisecondCounterHiRes();
    auto flag = alive;
    const auto taskCopy = t;
    const auto achievedCopy = achieved;
    const int ep = epochOf (t.id);
    deps.runner->setChannels (t.probe == "stereo_link" ? 2 : 1);   // the stereo link take is the only 2-channel one
    const bool started = deps.runner->begin (probe.wav, rec, 2.0,
        [this, flag, taskCopy, probe, achievedCopy, calib, overridden, t0, done, ep] (TakeRunner::Result r, int xruns, const juce::String& msg)
        {
            if (! *flag)
                return;
            takeActive = false;
            auto& Pr = *deps.project;
            if (r != TakeRunner::Result::Ok)
            {
                endWork (taskCopy, r == TakeRunner::Result::Aborted, msg);
                done (false, msg);
                return;
            }
            const auto tdir = Pr.takeDir (taskCopy);
            const double secs = (juce::Time::getMillisecondCounterHiRes() - t0) / 1000.0;
            if (taskCopy.reference)
                invalidatePhase2 (taskCopy);   // the reference changed: the phase-2 probes made from it are stale
            // The new recording is complete: only now replace what belonged to the old one.
            tdir.getChildFile ("analysis").deleteRecursively();
            tdir.getChildFile ("markers.json").deleteFile();
            const auto calTmp = tdir.getChildFile ("calibration.tmp");
            if (calTmp.isDirectory())
            {
                tdir.getChildFile ("calibration").deleteRecursively();
                calTmp.moveFileTo (tdir.getChildFile ("calibration"));
            }
            writeJsonFile (tdir.getChildFile ("settings.json"), buildSettingsJson (taskCopy, achievedCopy));
            writeTakeJson (taskCopy, probe, achievedCopy, lastProblems, calib, overridden, "recorded", secs, xruns);
            if (deps.plugin != nullptr)
            {
                juce::String serr;
                if (! writeStateJson (tdir.getChildFile ("plugin_state.json"), *deps.plugin, serr))
                    log ("plugin_state.json not written: " + serr);
                if (isThresholdSource (taskCopy) && deps.roles != nullptr && deps.roles->has ("threshold"))
                {
                    const auto before = Pr.takeField (taskCopy.id, "threshold_norm");
                    const double now = (double) deps.plugin->getParamNormalized (deps.roles->get ("threshold"));
                    Pr.setTakeField (taskCopy.id, "threshold_norm", now);
                    // A retake of the sets_threshold take that moved the threshold: the others were recorded with the old one.
                    if (taskCopy.setsThreshold && (before.isDouble() || before.isInt()) && std::abs ((double) before - now) > kThresholdMoveTol)
                        invalidateDownstreamOfThreshold (taskCopy);
                }
            }
            Pr.setTakeField (taskCopy.id, "sig", sigFor (taskCopy));
            Pr.setTakeField (taskCopy.id, "duration_s", secs);
            clearPrev (taskCopy.id);
            failures.erase (taskCopy.id);
            // A non-reference take whose check calibration was not ok says so in its status message.
            juce::String note;
            if (deps.plugin != nullptr && ! isThresholdSource (taskCopy) && taskCopy.settings["compressor"].toString() != "out"
                && calib.valid && calib.verdict != "ok")
                note = "calibration " + calib.verdict + ": " + juce::String (calib.grDb, 1) + " dB GR"
                       + (calib.verdict == "fail" ? "; retake recommended" : "");
            Pr.setTakeField (taskCopy.id, "calib_note", note);
            sumActual += secs;
            sumEst += taskCopy.estDuration + kTakeOverheadS;
            if (xruns > 0)
                log ("WARNING: " + juce::String (xruns) + " xruns during take " + taskCopy.id + "; consider a retake.");
            juce::ignoreUnused (ep);
            queueAnalysis (taskCopy);
            done (true, msg);
        }, err);
    if (! started)
    {
        takeActive = false;
        endWork (t, false, err);
        done (false, err);
    }
}

//==============================================================================
// Loop test

void SessionController::applyNeutralState()
{
    if (deps.plugin == nullptr || deps.roles == nullptr)
        return;
    auto& roles = *deps.roles;
    if (roles.has ("bypass"))
    {
        const auto r = setRoleValue (*deps.plugin, roles, "bypass", true);
        log ("Loop: bypass -> " + r.text + (r.message.isNotEmpty() ? " (" + r.message + ")" : juce::String()));
    }
    else if (roles.has ("threshold"))
    {
        for (auto& p : deps.plugin->getParameters())
            if (p.index == roles.get ("threshold"))
            {
                deps.plugin->setParamNormalized (p.index, thresholdHighIsLessByText (*deps.plugin, p) ? 1.0f : 0.0f);
                log ("Loop: no bypass role, threshold set to its least-compressing end ("
                     + roleText (*deps.plugin, roles, "threshold") + ")");
            }
    }
    else
        log ("WARNING: no bypass or threshold role: the loop test measures the plugin in its current state.");
}

bool SessionController::loopResultValid (juce::String& why) const
{
    const auto json = loopJson();
    if (! json.existsAsFile())
    {
        why = "no loop result";
        return false;
    }
    const auto v = juce::JSON::parse (deps.project->loopDir().getChildFile ("loop_test_meta.json"));
    if (! v.isObject())
    {
        why = "no loop_test_meta.json";
        return false;
    }
    const juce::String src = deps.project->usePlugin() ? "plugin" : "hardware";
    if (v["source"].toString() != src)
    {
        why = "measured with source " + v["source"].toString();
        return false;
    }
    if ((int) v["sample_rate"] != deps.sampleRate)
    {
        why = "measured at " + v["sample_rate"].toString() + " Hz, current rate is " + juce::String (deps.sampleRate);
        return false;
    }
    if (deps.plugin != nullptr && v["plugin_identifier"].toString() != deps.plugin->getEntry().identifier)
    {
        why = "measured with plugin " + v["plugin_name"].toString();
        return false;
    }
    const auto verdict = juce::JSON::parse (json)["verdict"].toString();
    if (verdict != "ok" && verdict != "warn")
    {
        why = "verdict " + verdict;
        return false;
    }
    return true;
}

void SessionController::runLoopTest (DoneFn done)
{
    auto& P = *deps.project;
    const auto dir = P.loopDir();
    dir.createDirectory();
    loopJson().deleteFile();
    dir.getChildFile ("loop_test_meta.json").deleteFile();
    auto flag = alive;

    auto go = [this, flag, dir, done] (juce::File wav, juce::File man)
    {
        applyNeutralState();
        juce::String err;
        const auto rec = dir.getChildFile ("recorded.wav");
        deps.runner->setChannels (1);
        const bool started = deps.runner->begin (wav, rec, 1.0,
            [this, flag, wav, man, rec, done] (TakeRunner::Result r, int xruns, const juce::String& msg)
            {
                if (! *flag)
                    return;
                if (r != TakeRunner::Result::Ok)
                {
                    done (false, msg);
                    return;
                }
                if (xruns > 0)
                    log ("warning: " + juce::String (xruns) + " xruns during the loop test");
                deps.fg->push ({ "analyze-loop", wav.getFullPathName(), rec.getFullPathName(), "--manifest",
                                 man.getFullPathName(), "--out", loopJson().getFullPathName() },
                               [this, flag, done] (int code, const juce::StringArray&)
                               {
                                   if (! *flag)
                                       return;
                                   if ((code != 0 && code != 2) || ! loopJson().existsAsFile())
                                   {
                                       done (false, "analyze-loop failed (exit " + juce::String (code) + ")");
                                       return;
                                   }
                                   auto meta = makeObject();
                                   setProp (meta, "source", deps.plugin != nullptr ? "plugin" : "hardware");
                                   setProp (meta, "sample_rate", deps.sampleRate);
                                   if (deps.plugin != nullptr)
                                   {
                                       setProp (meta, "plugin_identifier", deps.plugin->getEntry().identifier);
                                       setProp (meta, "plugin_name", deps.plugin->getEntry().name);
                                   }
                                   writeJsonFile (deps.project->loopDir().getChildFile ("loop_test_meta.json"), meta);
                                   const auto verdict = juce::JSON::parse (loopJson())["verdict"].toString();
                                   done (verdict == "ok" || verdict == "warn", "loop verdict " + verdict);
                               });
            }, err);
        if (! started)
            done (false, err);
    };

    const auto* lp = deps.library != nullptr ? deps.library->find ("loop") : nullptr;
    if (lp != nullptr && lp->wav.existsAsFile() && lp->manifest.existsAsFile())
    {
        go (lp->wav, lp->manifest);
        return;
    }
    // No library loop probe: generate one.
    deps.fg->push ({ "make-loop-test", "--out", dir.getFullPathName(), "--sr", juce::String (deps.sampleRate) },
                   [this, flag, dir, done, go] (int code, const juce::StringArray&)
                   {
                       if (! *flag)
                           return;
                       if (code != 0)
                       {
                           done (false, "make-loop-test failed (exit " + juce::String (code) + ")");
                           return;
                       }
                       go (dir.getChildFile ("loop.wav"), dir.getChildFile ("loop.json"));
                   });
}
}
