#include "SelfTest.h"
#include "EngineClient.h"
#include "PluginHost.h"
#include "PluginRoles.h"
#include "ProbeLibrary.h"
#include "Project.h"
#include "SessionController.h"
#include "TakeRunner.h"
#include <cmath>

// Scenario tests of the session transitions that a plain "run everything" session never exercises:
//  a  a reference retake that is aborted mid-render leaves the earlier take, analysis and probes untouched
//  b  a completed reference retake: phase-2 takes become Pending "retake required", the probes are
//     regenerated into a new gen_N folder (the old one is untouched), Start reruns the phase-2 takes
//  c  a failing make-session-probes leaves the phase-2 takes Pending (never Skipped); a later Start recovers
//  d  Stop during a calibration ends the run within seconds and leaves the take Pending
//  e  the auto-gain role is forced off: the first calibration of the reference reads a positive GR
//  i  takes recorded with an outdated probe (dynamics, reference) are listed; queueing the dynamics take only makes it
//     Pending, regenerates the phase-2 probes (new gen_N) and keeps everything else Done
//  g  a retake of the screen (sets_threshold) take that moves the threshold makes the other takes "retake
//     required"; the replan that follows keeps those statuses (needs an engine with the memory screen)
namespace wizard
{
namespace
{
    constexpr int kRate = 48000;

    struct Snap
    {
        TakeStatus status = TakeStatus::Pending;
        juce::String message, takeJson, summaryJson, markers;
        juce::int64 wavSize = -1;
        juce::String wavHash;   // MD5 of the content
        juce::int64 wavMod = 0;
        bool operator== (const Snap& o) const
        {
            return status == o.status && message == o.message && takeJson == o.takeJson && summaryJson == o.summaryJson
                   && markers == o.markers && wavSize == o.wavSize && wavHash == o.wavHash && wavMod == o.wavMod;
        }
    };

    // (MD5 is in juce_cryptography, not linked) FNV-1a over the file's bytes (the content, not the path).
    juce::String contentHash (const juce::File& f)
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

    struct Poller : juce::Timer
    {
        std::function<void()> fn;
        void timerCallback() override { if (fn) fn(); }
    };

    class ScenarioTest
    {
    public:
        ScenarioTest (const juce::File& out, const EngineConfig& cfg, const juce::String& pluginPath, const juce::String& onlyWhich,
                      PrintFn p, std::function<void (int)> fin)
            : outDir (out), pluginFile (pluginPath), only (onlyWhich), print (std::move (p)), finished (std::move (fin))
        {
            fgClient.config = cfg;
            bgClient.config = cfg;
            fg.log = [this] (const juce::String& l) { print ("  | " + l); };
            bg.log = fg.log;
        }

        void start()
        {
            t0 = juce::Time::getMillisecondCounterHiRes();
            outDir.createDirectory();
            print ("CompLensWizard scenario self-test, project " + outDir.getFullPathName());
            print ("plugin: " + pluginFile + (only.isEmpty() ? juce::String() : "   only: " + only));
            juce::String err;
            if (! project.open (outDir, true, err))
                return fail (err);
            project.setUsePlugin (true);
            project.set ("sample_rate", kRate);
            auto q = Project::defaultQuestionnaire();
            auto unit = q["unit"];
            setProp (unit, "name", "scenarios");
            juce::Array<juce::var> fixed;
            fixed.add (0.1);
            fixed.add (0.6);
            auto rel = q["release"];
            setProp (rel, "fixed_positions_s", fixed);
            auto ref = q["reference"];
            setProp (ref, "release", 0.1);
            auto opt = q["optional"];
            setProp (opt, "cross_check", false);
            setProp (opt, "dynamics_on_fixed", true);   // scenario i needs a phase-2 dynamics take
            setProp (q, "plan_size", "quick");
            project.setQuestionnaire (q);
            ensureLibrary();
        }

    private:
        //----------------------------------------------------------------------
        // setup
        void fail (const juce::String& why)
        {
            print ("FAIL  " + why);
            failures++;
            finish();
        }

        void check (bool ok, const juce::String& what)
        {
            print (juce::String (ok ? "PASS  " : "FAIL  ") + what);
            if (! ok)
                failures++;
        }

        void ensureLibrary()
        {
            bool exists = false;
            const auto dir = ProbeLibrary::libraryDirFor (kRate, exists);
            juce::String err;
            if (exists && library.load (dir, err) && library.hasAll (ProbeLibrary::phase1Ids()))
                return makePlan();
            fg.push ({ "probe-library", "--out", dir.getFullPathName(), "--sr", juce::String (kRate), "--json" },
                     [this, dir] (int code, const juce::StringArray&)
                     {
                         juce::String e;
                         if (code != 0 || ! library.load (dir, e) || ! library.hasAll (ProbeLibrary::phase1Ids()))
                             return fail ("probe-library failed (exit " + juce::String (code) + ") " + e);
                         makePlan();
                     });
        }

        void makePlan()
        {
            fg.push ({ "plan", "--questionnaire", project.projectFile().getFullPathName(), "--library",
                       library.dir().getFullPathName(), "--out", project.planFile().getFullPathName(), "--json" },
                     [this] (int code, const juce::StringArray&)
                     {
                         if (code != 0)
                             return fail ("plan failed (exit " + juce::String (code) + ")");
                         loadPlugin();
                     });
        }

        void loadPlugin()
        {
            juce::String err;
            PluginEntry entry;
            if (! entryFromFile (juce::File (pluginFile), entry, err))
                return fail (err);
            plugin = loadHostedPlugin (entry, kRate, err);
            if (plugin == nullptr)
                return fail ("plugin load: " + err);
            roles = guessRoles (plugin->getParameters());
            juce::StringArray rs;
            for (auto& r : roleNames())
                rs.add (r + "=" + (roles.has (r) ? roleText (*plugin, roles, r) : juce::String ("-")));
            print ("plugin " + entry.name + " [" + entry.format + "], roles: " + rs.joinIntoString (", "));
            project.set ("roles", rolesToVar (roles, plugin->getParameters()));
            runner.setPlugin (plugin.get(), kRate, print, false);
            auto& d = session.deps;
            d.project = &project;
            d.fg = &fg;
            d.bg = &bg;
            d.library = &library;
            d.plugin = plugin.get();
            d.roles = &roles;
            d.runner = &runner;
            d.sampleRate = kRate;
            d.log = [this] (const juce::String& s)
            {
                print (s);
                if (std::isnan (firstGr) && s.contains ("calibration render 1: GR "))
                    firstGr = s.fromFirstOccurrenceOf ("calibration render 1: GR ", false, false).getDoubleValue();
            };
            if (! session.loadPlan (err))
                return fail ("plan: " + err);
            session.runLoopTest ([this] (bool ok, const juce::String& msg)
            {
                print (juce::String (ok ? "PASS  " : "FAIL  ") + "loop test: " + msg);
                if (! ok)
                    return fail ("loop test");
                buildScenarios();
                runNext();
            });
        }

        //----------------------------------------------------------------------
        // helpers
        void waitUntil (std::function<bool()> cond, double timeoutS, std::function<void (bool)> then, int ms = 40)
        {
            const double deadline = juce::Time::getMillisecondCounterHiRes() + timeoutS * 1000.0;
            poll.fn = [this, cond, deadline, then]
            {
                const bool ok = cond();
                if (ok || juce::Time::getMillisecondCounterHiRes() >= deadline)
                {
                    poll.stopTimer();
                    juce::MessageManager::callAsync ([then, ok] { then (ok); });
                }
            };
            poll.startTimer (ms);
        }

        Snap snap (const juce::String& id) const
        {
            Snap s;
            const auto* t = session.plan().find (id);
            if (t == nullptr)
                return s;
            const auto dir = project.takeDir (*t);
            s.status = project.takeStatus (id);
            s.message = project.takeMessage (id);
            s.takeJson = dir.getChildFile ("take.json").loadFileAsString();
            s.summaryJson = dir.getChildFile ("analysis").getChildFile ("take_summary.json").loadFileAsString();
            s.markers = dir.getChildFile ("markers.json").loadFileAsString();
            const auto wav = dir.getChildFile ("recorded.wav");
            if (wav.existsAsFile())
            {
                s.wavSize = wav.getSize();
                s.wavHash = contentHash (wav);
                s.wavMod = wav.getLastModificationTime().toMilliseconds();
            }
            return s;
        }

        juce::StringArray probeTree() const
        {
            juce::StringArray out;
            const auto base = project.sessionProbesDir();
            for (auto& f : base.findChildFiles (juce::File::findFiles, true))
                out.add (f.getRelativePathFrom (base) + "|" + juce::String (f.getSize()) + "|"
                         + juce::String (f.getLastModificationTime().toMilliseconds()));
            out.sort (false);
            return out;
        }

        bool allActiveDone() const
        {
            for (auto& t : session.plan().takes)
                if (session.isActive (t) && session.status (t) != TakeStatus::Done)
                    return false;
            return true;
        }

        // The run is over and every analysis finished.
        void afterRun (std::function<void()> then)
        {
            session.onAutoFinished = [this, then]
            {
                session.whenAnalysesDone (then);
            };
        }

        std::vector<const PlanTake*> phase2Takes() const
        {
            std::vector<const PlanTake*> v;
            for (auto& t : session.plan().takes)
                if (t.phase >= 2 && session.isActive (t))
                    v.push_back (&t);
            return v;
        }

        //----------------------------------------------------------------------
        // scenarios
        using Next = std::function<void()>;
        struct Scenario { juce::String name; std::function<void (Next)> run; };

        void buildScenarios()
        {
            if (only == "e")
            {
                scenarios.push_back ({ "e  auto gain forced off (first calibration)", [this] (Next n) { scenarioE (n, true); } });
                return;
            }
            if (only == "g")
            {
                scenarios.push_back ({ "0  full session", [this] (Next n) { scenarioFull (n); } });
                scenarios.push_back ({ "g  screen retake moves the threshold: downstream takes retake required, replan keeps statuses", [this] (Next n) { scenarioG (n); } });
                return;
            }
            if (only == "i")
            {
                scenarios.push_back ({ "0  full session", [this] (Next n) { scenarioFull (n); } });
                scenarios.push_back ({ "i  outdated probes: retake queued for the changed dynamics take only, new probe generation", [this] (Next n) { scenarioI (n); } });
                return;
            }
            if (only == "h")
            {
                scenarios.push_back ({ "0  full session", [this] (Next n) { scenarioFull (n); } });
                scenarios.push_back ({ "h  old-style project gets a plan with the screen inserted", [this] (Next n) { scenarioH (n); } });
                return;
            }
            scenarios.push_back ({ "0  full session", [this] (Next n) { scenarioFull (n); } });
            scenarios.push_back ({ "a  aborted reference retake leaves everything as it was", [this] (Next n) { scenarioA (n); } });
            scenarios.push_back ({ "b  completed reference retake: retake required, new probe generation, Start reruns", [this] (Next n) { scenarioB (n); } });
            scenarios.push_back ({ "c  make-session-probes failure: phase-2 takes stay Pending, a later Start recovers", [this] (Next n) { scenarioC (n); } });
            scenarios.push_back ({ "d  Stop during a calibration", [this] (Next n) { scenarioD (n); } });
            scenarios.push_back ({ "f  crash recovery and start-up cleanup", [this] (Next n) { scenarioF (n); } });
            scenarios.push_back ({ "i  outdated probes: retake queued for the changed dynamics take only, new probe generation", [this] (Next n) { scenarioI (n); } });
            scenarios.push_back ({ "e  auto gain forced off (first calibration)", [this] (Next n) { scenarioE (n, false); } });
            scenarios.push_back ({ "g  screen retake moves the threshold: downstream takes retake required, replan keeps statuses", [this] (Next n) { scenarioG (n); } });
            scenarios.push_back ({ "h  old-style project gets a plan with the screen inserted", [this] (Next n) { scenarioH (n); } });
        }

        void runNext()
        {
            if (idx >= scenarios.size())
                return finish();
            auto& s = scenarios[idx++];
            print ("");
            print ("=== scenario " + s.name);
            const double t1 = juce::Time::getMillisecondCounterHiRes();
            s.run ([this, t1]
            {
                print ("    (" + juce::String ((juce::Time::getMillisecondCounterHiRes() - t1) / 1000.0, 1) + " s)");
                runNext();
            });
        }

        void scenarioFull (Next next)
        {
            afterRun ([this, next]
            {
                check (allActiveDone(), "the full session finished with every active take Done");
                for (auto& t : session.plan().takes)
                {
                    const auto gr = (double) juce::JSON::parse (project.takeDir (t).getChildFile ("take.json"))["calibration"]["gr_db"];
                    print ("      " + t.id.paddedRight (' ', 10) + " GR " + juce::String (gr, 1).paddedLeft (' ', 5) + " dB  "
                           + toString (session.status (t)) + "  " + project.takeMessage (t.id));
                    if (t.reference)
                        check (std::abs (gr - 10.0) <= 3.0, "the reference take's GR is within +/-3 dB of 10 (" + juce::String (gr, 1) + ")");
                }
                check (project.getInt ("session_gen") >= 1, "phase-2 probes were generated (session_gen "
                                                              + juce::String (project.getInt ("session_gen")) + ")");
                if (! session.plan().replanAfter.empty())
                {
                    check (! session.replanPending() && ! session.replanRunning(), "the memory-screen replan ran (no replan pending)");
                    print ("      screen notice: " + session.screenNotice());
                }
                else
                    print ("      (the plan has no replan_after: engine without the memory screen)");
                next();
            });
            session.startAuto();
        }

        // The screen (sets_threshold) take is retaken and lands on another threshold: every other recorded take of
        // the mode must become Pending "retake required (threshold changed)", keep its files, and the replan that the
        // new screen analysis triggers must not change those statuses.
        void scenarioG (Next next)
        {
            const PlanTake* src = nullptr;
            for (auto& t : session.plan().takes)
                if (t.setsThreshold)
                    src = &t;
            if (src == nullptr)
            {
                print ("SKIP  the plan has no sets_threshold take (engine without the memory screen)");
                return next();
            }
            const auto srcId = src->id;
            const auto stored = project.takeField (srcId, "threshold_norm");
            check (stored.isDouble() || stored.isInt(), "the sets_threshold take " + srcId + " recorded a threshold_norm");
            if (! (stored.isDouble() || stored.isInt()))
                return next();
            // Pretend the earlier recording used a clearly different threshold, so the retake "moves" it.
            const double faked = (double) stored > 0.5 ? (double) stored - 0.2 : (double) stored + 0.2;
            project.setTakeField (srcId, "threshold_norm", faked);
            std::map<juce::String, Snap> before;
            for (auto& t : session.plan().takes)
                if (t.id != srcId && session.hasRecording (t))
                    before[t.id] = snap (t.id);
            check (! before.empty(), "other takes are recorded before the screen retake (" + juce::String ((int) before.size()) + ")");
            afterRun ([this, next, srcId, before]
            {
                waitUntil ([this] { return ! session.replanRunning() && ! session.replanPending(); }, 120.0,
                           [this, next, srcId, before] (bool settled)
                           {
                               check (settled, "the replan after the screen retake finished");
                               check (session.status (*session.plan().find (srcId)) == TakeStatus::Done, srcId + " is Done again");
                               bool allReq = true, filesKept = true;
                               for (auto& kv : before)
                               {
                                   const auto s = snap (kv.first);
                                   if (s.status != TakeStatus::Pending || ! s.message.contains ("retake required (threshold changed)"))
                                   {
                                       allReq = false;
                                       print ("      " + kv.first + ": " + toString (s.status) + " '" + s.message + "'");
                                   }
                                   if (s.wavHash != kv.second.wavHash || s.wavSize != kv.second.wavSize)
                                       filesKept = false;
                               }
                               check (allReq, "every other recorded take is Pending 'retake required (threshold changed)' (replan kept it)");
                               check (filesKept, "their recordings were kept through the retake and the replan");
                               next();
                           });
            });
            session.startAutoFor (srcId);
        }

        // A project whose takes were recorded with probes that changed since (dynamics: library 5, main: 4) is
        // opened. The dynamics take (recorded with a version 4 generation) is recommended for retake, the
        // reference (version 3) is listed but not recommended. Queueing only the dynamics take makes it Pending
        // "retake required (probe updated)", leaves every other take and the reference Done, advances session_gen
        // to a new generation that becomes Ready, and keeps the old generation (Done takes still point into it).
        void scenarioI (Next next)
        {
            auto begin = [this, next]
            {
                const PlanTake* dyn = nullptr;
                const PlanTake* ref = nullptr;
                for (auto& t : session.plan().takes)
                {
                    if (! session.isActive (t))
                        continue;
                    if (t.phase >= 2 && t.probe == "dynamics" && dyn == nullptr)
                        dyn = &t;
                    if (t.reference && ref == nullptr)
                        ref = &t;
                }
                check (dyn != nullptr, "the plan has an active phase-2 dynamics take");
                check (ref != nullptr, "the plan has an active reference take");
                if (dyn == nullptr || ref == nullptr)
                    return next();
                const PlanTake* mainTake = nullptr;   // a non-reference phase-1 take recorded with the main probe
                for (auto& t : session.plan().takes)
                    if (session.isActive (t) && ! t.reference && t.phase < 2 && (t.probe == "main" || t.probe == "main_long")
                        && session.hasRecording (t) && mainTake == nullptr)
                        mainTake = &t;
                check (mainTake != nullptr, "the plan has a non-reference main take with a recording");
                if (mainTake == nullptr)
                    return next();
                const auto dynId = dyn->id, refId = ref->id, mainId = mainTake->id;
                std::map<juce::String, Snap> before;
                for (auto& t : session.plan().takes)
                    before[t.id] = snap (t.id);
                // Rewrite the recorded versions: the dynamics take and its generation to 4, the reference to 3.
                auto setVersion = [] (const juce::File& f, int v)
                {
                    auto j = juce::JSON::parse (f);
                    if (! j.isObject())
                        return false;
                    setProp (j, "library_version", v);
                    return writeJsonFile (f, j);
                };
                const auto dynJson = project.takeDir (*dyn).getChildFile ("take.json");
                const auto wavPath = juce::JSON::parse (dynJson)["probe_wav"].toString();
                auto oldGen = juce::File (wavPath).getParentDirectory();
                while (oldGen.getParentDirectory() != oldGen && ! oldGen.getFileName().startsWith ("gen_"))
                    oldGen = oldGen.getParentDirectory();
                const auto genLib = juce::File (wavPath).getParentDirectory().getParentDirectory().getChildFile ("library.json");
                check (setVersion (dynJson, 4) && setVersion (genLib, 4) && setVersion (project.takeDir (*ref).getChildFile ("take.json"), 3)
                           && setVersion (project.takeDir (*mainTake).getChildFile ("take.json"), 3),
                       "rewrote the recorded versions (dynamics + generation 4, reference 3, " + mainId + " 3)");
                const int genBefore = project.getInt ("session_gen");
                const auto outdated = session.outdatedTakes();
                const SessionController::OutdatedTake* od = nullptr;
                const SessionController::OutdatedTake* orf = nullptr;
                const SessionController::OutdatedTake* om = nullptr;
                for (auto& o : outdated)
                {
                    if (o.id == dynId)
                        od = &o;
                    if (o.id == refId)
                        orf = &o;
                    if (o.id == mainId)
                        om = &o;
                }
                for (auto& o : outdated)
                    print ("      outdated: " + o.id + " v" + juce::String (o.recordedVersion) + " < v" + juce::String (o.neededVersion)
                           + (o.recommended ? " recommended" : "") + (o.reference ? " reference" : "") + "  " + o.change);
                check (od != nullptr && od->recommended && ! od->reference && od->recordedVersion == 4 && od->neededVersion == 5,
                       "outdatedTakes lists the dynamics take as recommended (4 < 5)");
                check (orf != nullptr && ! orf->recommended && orf->reference && orf->recordedVersion == 3 && orf->neededVersion == 4,
                       "outdatedTakes lists the reference as not recommended (3 < 4)");
                check (om != nullptr && ! om->recommended && ! om->reference && om->recordedVersion == 3 && om->neededVersion == 4,
                       "outdatedTakes lists " + mainId + " as neither recommended nor a reference (3 < 4)");
                check (outdated.size() == 3, "nothing else is outdated (" + juce::String ((int) outdated.size()) + " listed)");
                session.queueRetakes ({ dynId });
                check (session.status (*session.plan().find (dynId)) == TakeStatus::Pending
                           && project.takeMessage (dynId) == "retake required (probe updated)",
                       dynId + " is Pending 'retake required (probe updated)'");
                bool othersKept = true;
                for (auto& t : session.plan().takes)
                    if (t.id != dynId && session.isActive (t))
                    {
                        const auto s = snap (t.id);
                        const auto& b = before.at (t.id);
                        if (s.status != b.status || s.message != b.message || s.wavHash != b.wavHash)
                        {
                            othersKept = false;
                            print ("      " + t.id + ": " + toString (s.status) + " '" + s.message + "'");
                        }
                    }
                check (othersKept, "every other take and the reference keep their status and recording");
                check (snap (dynId).wavHash == before.at (dynId).wavHash, "the dynamics recording was kept");
                check (! session.phase2Ready(), "the old generation is no longer in use right after queueing the dynamics take");
                waitUntil ([this] { return session.phase2Ready(); }, 180.0, [this, next, genBefore, oldGen, refId] (bool ready)
                {
                    const int genAfter = project.getInt ("session_gen");
                    check (genAfter > genBefore, "session_gen advanced " + juce::String (genBefore) + " -> " + juce::String (genAfter));
                    check (ready, "the new phase-2 generation is Ready");
                    check (oldGen.isDirectory(), "the old generation folder still exists (" + oldGen.getFileName() + ")");
                    // Queueing a reference while the probes are Ready: they must not stay usable (they come from the old reference).
                    const auto* r = session.plan().find (refId);
                    const auto refStatus = project.takeStatus (refId);
                    const auto refMsg = project.takeMessage (refId);
                    session.queueRetakes ({ refId });
                    check (r != nullptr && ! session.phase2Ready(), "after queueing a reference the phase-2 probes are no longer Ready");
                    // Put the reference back (nothing was recorded) and reload the probes.
                    project.setTakeStatus (refId, refStatus, refMsg);
                    session.refreshSessionProbes();
                    check (session.phase2Ready() || session.phase2Generating(), "with the reference Done again the probes load or regenerate");
                    next();
                });
            };
            if (allActiveDone())
                return begin();
            afterRun ([this, begin]
            {
                check (allActiveDone(), "every active take is Done before the probe update");
                begin();
            });
            session.startAuto();
        }

        void scenarioA (Next next)
        {
            const auto before = snap ("ref");
            const auto probesBefore = probeTree();
            const int genBefore = project.getInt ("session_gen");
            check (before.status == TakeStatus::Done && before.wavSize > 0, "ref is Done with a recording before the retake");
            afterRun ([this, next, before, probesBefore, genBefore]
            {
                const auto after = snap ("ref");
                check (after.status == TakeStatus::Done, "ref status is still Done after the aborted retake");
                check (after.wavSize == before.wavSize && after.wavHash == before.wavHash && after.wavMod == before.wavMod,
                       "recorded.wav is byte-identical and was not rewritten");
                check (after.summaryJson == before.summaryJson && after.summaryJson.isNotEmpty(), "analysis/take_summary.json is intact");
                check (after.takeJson == before.takeJson, "take.json is intact");
                check (after.markers == before.markers, "markers.json is intact");
                check (after.message == before.message, "status message is unchanged");
                check (probeTree() == probesBefore, "session_probes is unchanged");
                check (project.getInt ("session_gen") == genBefore && session.phase2Ready(), "the phase-2 probes are still the current generation");
                check (allActiveDone(), "no other take changed status");
                next();
            });
            session.startAutoFor ("ref");
            waitUntil ([this] { return project.takeMessage ("ref") == "recording"; }, 120.0, [this] (bool ok)
            {
                check (ok, "the retake reached the recording stage");
                session.stop();
            });
        }

        void scenarioB (Next next)
        {
            const int genBefore = project.getInt ("session_gen");
            const auto treeBefore = probeTree();
            std::map<juce::String, Snap> p2before;
            for (auto* t : phase2Takes())
                p2before[t->id] = snap (t->id);
            afterRun ([this, next, genBefore, treeBefore, p2before]
            {
                waitUntil ([this] { return session.phase2Ready(); }, 180.0, [this, next, genBefore, treeBefore, p2before] (bool ready)
                {
                    check (ready, "the phase-2 probes were regenerated");
                    const int genAfter = project.getInt ("session_gen");
                    check (genAfter == genBefore + 1, "session_gen advanced " + juce::String (genBefore) + " -> " + juce::String (genAfter));
                    const auto newDir = project.sessionProbesDir().getChildFile ("gen_" + juce::String (genAfter));
                    check (newDir.getChildFile ("library.json").existsAsFile(), "the engine wrote library.json into " + newDir.getFullPathName());
                    bool oldIntact = true;
                    const auto treeNow = probeTree();
                    for (auto& e : treeBefore)
                        if (! treeNow.contains (e))
                            oldIntact = false;
                    check (oldIntact, "every file of the old generation is untouched (" + juce::String (treeBefore.size()) + " files)");
                    bool allPending = true, filesKept = true;
                    for (auto* t : phase2Takes())
                    {
                        const auto s = snap (t->id);
                        if (s.status != TakeStatus::Pending || ! s.message.contains ("retake required (probes changed)"))
                        {
                            allPending = false;
                            print ("      " + t->id + ": " + toString (s.status) + " '" + s.message + "'");
                        }
                        const auto& b = p2before.at (t->id);
                        if (s.wavHash != b.wavHash || s.wavSize != b.wavSize || s.takeJson != b.takeJson)
                            filesKept = false;
                    }
                    check (allPending, "every phase-2 take is Pending with 'retake required (probes changed)'");
                    check (filesKept, "their old recordings and take.json were kept");
                    afterRun ([this, next, genAfter]
                    {
                        check (allActiveDone(), "Start reran the phase-2 takes; every active take is Done");
                        bool inNew = true;
                        for (auto* t : phase2Takes())
                            if (! project.takeDir (*t).getChildFile ("take.json").loadFileAsString().contains ("gen_" + juce::String (genAfter)))
                                inNew = false;
                        check (inNew, "every phase-2 take.json points into gen_" + juce::String (genAfter));
                        next();
                    });
                    session.startAuto();
                });
            });
            session.startAutoFor ("ref");
        }

        void scenarioC (Next next)
        {
            // A wrong --sr: the engine makes probes at 12345 Hz, which the app must reject (rate check).
            session.deps.phase2ArgsHook = [] (juce::StringArray& a)
            {
                const int i = a.indexOf ("--sr");
                if (i >= 0 && i + 1 < a.size())
                    a.set (i + 1, "12345");
            };
            afterRun ([this, next]
            {
                waitUntil ([this] { return session.phase2Failed(); }, 180.0, [this, next] (bool failed)
                {
                    check (failed, "make-session-probes failure detected (error: " + session.phase2Error() + ")");
                    bool allPending = true;
                    for (auto* t : phase2Takes())
                        if (session.status (*t) != TakeStatus::Pending)
                            allPending = false;
                    check (allPending, "the phase-2 takes are Pending after the failure");
                    afterRun ([this, next]
                    {
                        bool pendingNotSkipped = true;
                        for (auto* t : phase2Takes())
                        {
                            const auto st = session.status (*t);
                            if (st != TakeStatus::Pending || ! project.takeMessage (t->id).startsWith ("not run"))
                            {
                                pendingNotSkipped = false;
                                print ("      " + t->id + ": " + toString (st) + " '" + project.takeMessage (t->id) + "'");
                            }
                        }
                        check (pendingNotSkipped, "Start with probes still failing: takes stay Pending 'not run: ...' (never Skipped)");
                        check (! session.autoRunning(), "the run ended");
                        session.deps.phase2ArgsHook = nullptr;   // the fault is gone
                        afterRun ([this, next]
                        {
                            check (allActiveDone(), "a later Start regenerated the probes and every take is Done");
                            check (session.phase2Ready(), "phase 2 is Ready again");
                            next();
                        });
                        session.startAuto();
                    });
                    session.startAuto();
                });
            });
            session.startAutoFor ("ref");
        }

        void scenarioD (Next next)
        {
            const auto* rel = session.plan().find ("rel_0.6");
            if (rel == nullptr)
            {
                check (false, "rel_0.6 exists in the plan");
                return next();
            }
            const auto before = snap ("rel_0.6");
            session.resetTake (*rel);   // retake requested: Pending, the old recording stays
            check (session.status (*rel) == TakeStatus::Pending && before.wavSize > 0, "rel_0.6 is Pending with an old recording");
            auto stopAt = std::make_shared<double> (0.0);
            afterRun ([this, next, stopAt, before]
            {
                const double secs = (juce::Time::getMillisecondCounterHiRes() - *stopAt) / 1000.0;
                print ("      the run ended " + juce::String (secs, 2) + " s after Stop");
                check (secs < 5.0, "the run ended within 5 s of Stop");
                check (session.status (*session.plan().find ("rel_0.6")) == TakeStatus::Pending, "rel_0.6 is Pending again");
                check (! fg.isBusy() && ! session.takeBusy() && ! session.autoRunning(), "no engine job, take or run left behind");
                const auto after = snap ("rel_0.6");
                check (after.wavHash == before.wavHash && after.wavMod == before.wavMod, "the old recording was not touched");
                next();
            });
            session.startAuto();
            waitUntil ([this] { return project.takeMessage ("rel_0.6") == "calibrating" && fg.isBusy(); }, 120.0,
                       [this, stopAt] (bool ok)
                       {
                           check (ok, "reached the analyze-calibration engine job");
                           *stopAt = juce::Time::getMillisecondCounterHiRes();
                           session.stop();
                       }, 10);
        }

        void scenarioF (Next next)
        {
            const auto* rel = session.plan().find ("rel_0.6");
            if (rel == nullptr)
            {
                check (false, "rel_0.6 exists in the plan");
                return next();
            }
            // A crash during a retake: Running on disk, the earlier state saved as prev_status.
            const auto dir = project.takeDir (*rel);
            dir.getChildFile ("calibration.tmp").createDirectory();
            const auto junk = project.sessionProbesDir().getChildFile ("gen_99");
            junk.createDirectory();
            junk.getChildFile ("x.txt").replaceWithText ("x");
            project.setTakeField (rel->id, "prev_status", "done");
            project.setTakeField (rel->id, "prev_message", "earlier message");
            project.setTakeStatus (rel->id, TakeStatus::Running, "recording");
            juce::String err;
            session.loadPlan (err);
            check (session.status (*rel) == TakeStatus::Done && project.takeMessage (rel->id) == "earlier message",
                   "after a crash the earlier take state is restored (not 'interrupted')");
            check (! dir.getChildFile ("calibration.tmp").exists(), "the stale calibration.tmp was removed");
            check (! junk.exists(), "an unreferenced probe generation was removed");
            check (project.sessionProbesDir().getChildFile ("gen_" + juce::String (project.getInt ("session_gen"))).isDirectory(),
                   "the current probe generation was kept");
            next();
        }

        // An old project (no screen, take folders numbered without it) is given a plan with the screen inserted at
        // index 1: every other take's index shifts. The recordings must still be found by id, the statuses kept and no
        // duplicate NN_id folder may appear.
        void scenarioH (Next next)
        {
            auto countDirs = [this] { return project.takesDir().findChildFiles (juce::File::findDirectories, false).size(); };
            if (session.plan().find ("screen") == nullptr)
            {
                print ("SKIP  the plan has no screen take");
                return next();
            }
            const auto original = project.planFile().loadFileAsString();
            auto v = juce::JSON::parse (original);
            juce::Array<juce::var> oldTakes;
            int oldIdx = 1;
            for (auto& t : *v["takes"].getArray())
            {
                if (t["id"].toString() == "screen")
                    continue;
                auto c = juce::JSON::parse (juce::JSON::toString (t, true));
                setProp (c, "index", oldIdx++);
                oldTakes.add (c);
            }
            auto oldPlan = juce::JSON::parse (original);
            setProp (oldPlan, "takes", oldTakes);
            setProp (oldPlan, "replan_after", juce::Array<juce::var>());
            // The old project: no screen folder, the other folders numbered 01, 02, ...
            if (const auto* scr = session.plan().find ("screen"))
                project.takeDir (*scr).deleteRecursively();
            project.setTakeStatus ("screen", TakeStatus::Pending, "");
            std::vector<juce::String> ids;
            for (auto& t : session.plan().takes)
                if (t.id != "screen")
                {
                    const auto dir = project.takeDir (t);
                    if (dir.isDirectory())
                        ids.push_back (t.id);
                }
            int n = 1;
            for (auto& id : ids)
            {
                const auto* t = session.plan().find (id);
                auto dir = project.takeDir (*t);
                const auto target = project.takesDir().getChildFile (juce::String (n++).paddedLeft ('0', 2) + "_" + id);
                if (dir != target)
                    dir.moveFileTo (target);
            }
            writeJsonFile (project.planFile(), oldPlan);
            juce::String err;
            check (session.loadPlan (err), "the old-style plan loads");
            std::map<juce::String, Snap> before;
            std::map<juce::String, juce::String> dirName;
            for (auto& id : ids)
            {
                const auto* t = session.plan().find (id);
                before[id] = snap (id);
                dirName[id] = project.takeDir (*t).getFileName();
            }
            const int dirsBefore = countDirs();
            check (! before.empty(), "recorded takes exist in the old-style project (" + juce::String ((int) before.size()) + ")");
            // The new plan: the screen is inserted, every index shifts.
            project.planFile().replaceWithText (original, false, false, nullptr);
            check (session.loadPlan (err), "the plan with the screen inserted loads");
            bool found = true, same = true, folder = true;
            for (auto& id : ids)
            {
                const auto* t = session.plan().find (id);
                if (t == nullptr || ! session.hasRecording (*t))
                {
                    found = false;
                    print ("      " + id + ": recording not found");
                    continue;
                }
                const auto s = snap (id);
                const auto& b = before[id];
                if (s.status != b.status || s.message != b.message || s.wavHash != b.wavHash || s.takeJson != b.takeJson)
                    same = false;
                if (project.takeDir (*t).getFileName() != dirName[id])
                    folder = false;
            }
            check (found, "every recording is still found after the indices shifted");
            check (same, "statuses, messages, recordings and take.json are unchanged");
            check (folder, "each take still resolves to its old folder");
            check (countDirs() == dirsBefore, "no duplicate take folder was created (" + juce::String (countDirs()) + " folders)");
            next();
        }

        void scenarioE (Next next, bool required)
        {
            if (! roles.has ("auto_gain"))
            {
                if (required)
                    check (false, "the plugin has an auto gain parameter");
                else
                    print ("SKIP  this plugin has no auto gain parameter");
                return next();
            }
            check (true, "auto_gain role guessed: parameter " + juce::String (roles.get ("auto_gain")));
            firstGr = std::nan ("");
            afterRun ([this, next]
            {
                const auto* ref = session.plan().find ("ref");
                print ("      first calibration GR " + juce::String (firstGr, 2) + " dB, auto gain now '"
                       + roleText (*plugin, roles, "auto_gain") + "'");
                check (! std::isnan (firstGr) && firstGr > 0.0, "the first calibration GR is positive");
                check (! std::isnan (firstGr) && std::abs (firstGr - 10.0) < 8.0, "...and within 8 dB of the 10 dB target");
                check (ref != nullptr && session.status (*ref) == TakeStatus::Done, "ref was recorded and analysed");
                next();
            });
            session.startAutoFor ("ref");
        }

        void finish()
        {
            print ("");
            print (failures == 0 ? "SCENARIO SELFTEST PASSED" : "SCENARIO SELFTEST FAILED (" + juce::String (failures) + " failed check(s))");
            auto cb = finished;
            auto* self = this;
            const int code = failures == 0 ? 0 : 1;
            juce::MessageManager::callAsync ([cb, code, self]
            {
                delete self;
                if (cb)
                    cb (code);
            });
        }

        juce::File outDir;
        juce::String pluginFile, only;
        PrintFn print;
        std::function<void (int)> finished;
        EngineClient fgClient, bgClient;
        EngineQueue fg { fgClient }, bg { bgClient };
        Project project;
        ProbeLibrary library;
        std::unique_ptr<HostedPlugin> plugin;
        RoleMap roles;
        PluginRenderRunner runner;
        SessionController session;
        Poller poll;
        std::vector<Scenario> scenarios;
        size_t idx = 0;
        int failures = 0;
        double t0 = 0.0;
        double firstGr = std::nan ("");
    };
}

void startScenarioSelfTest (const juce::File& outDir, const EngineConfig& cfg, const juce::String& pluginPath,
                            const juce::String& only, const PrintFn& print, std::function<void (int)> finished)
{
    auto* t = new ScenarioTest (outDir, cfg, pluginPath, only, print, std::move (finished));
    t->start();
}
}
