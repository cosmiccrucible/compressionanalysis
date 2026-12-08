#pragma once

#include <functional>
#include <set>
#include "EngineClient.h"
#include "PluginHost.h"
#include "PluginRoles.h"
#include "ProbeLibrary.h"
#include "Project.h"
#include "TakeRunner.h"

// The capture session logic: loop test, per-take calibration / record / analysis, the
// unattended plugin run, phase-2 probe generation. GUI-free; used by the Session page and by
// the headless --selftest-session. Message thread only; everything is asynchronous.
namespace wizard
{
    struct SessionDeps
    {
        Project* project = nullptr;
        EngineQueue* fg = nullptr;          // foreground engine jobs (calibration, loop, plan, finalize)
        EngineQueue* bg = nullptr;          // background analysis
        ProbeLibrary* library = nullptr;    // phase-1 probes for the current rate
        HostedPlugin* plugin = nullptr;     // null = hardware
        RoleMap* roles = nullptr;
        TakeRunner* runner = nullptr;
        LogFn log;
        int sampleRate = 48000;
        // Test hook (scenario self-tests): may rewrite the make-session-probes arguments, e.g. to inject a failure.
        std::function<void (juce::StringArray&)> phase2ArgsHook;
    };

    struct CalibResult
    {
        bool valid = false;              // the engine produced a verdict
        juce::String verdict;            // ok / warn / fail
        double grDb = 0.0;
        double suggestDb = 0.0;
        bool suggestNull = false;        // engine gave no threshold suggestion (no signal / clipping / markers)
        bool aborted = false;            // stopped or superseded, not a failure of the take
        juce::String suggestion, error;
        juce::StringArray reasons;
    };

    struct SessionProgress
    {
        int total = 0, done = 0, failed = 0, skipped = 0;
        double remainingS = 0.0;
    };

    class SessionController
    {
    public:
        using DoneFn = std::function<void (bool ok, const juce::String& message)>;

        SessionDeps deps;
        std::function<void()> onChanged;        // statuses / progress changed
        std::function<void()> onAutoFinished;   // the unattended run ended (completed, stopped or paused out)

        SessionController();

        // ---- plan and status ----
        bool loadPlan (juce::String& error);      // plan.json; resets statuses of takes whose settings changed
        void clearPlan();                          // another project: forget the previous plan and its probes
        const Plan& plan() const { return thePlan; }
        bool isActive (const PlanTake&) const;     // required, or optional and ticked
        TakeStatus status (const PlanTake&) const;
        SessionProgress progress() const;
        bool allSettled() const;                   // every active take done / failed / skipped, analyses finished
        const PlanTake* nextPending() const;       // first active pending / failed take, plan order
        // All settings of the take; with diffOnly only the keys that differ from the mode's reference take.
        juce::String settingsSummary (const PlanTake&, bool diffOnly = false) const;
        bool canStart (const PlanTake&, juce::String& whyNot) const;   // phase-2 gate
        bool referenceDone() const;
        bool phase2Ready() const { return phase2 == Phase2::Ready; }
        juce::String phase2Error() const { return phase2 == Phase2::Failed ? phase2Err : juce::String(); }
        void refreshSessionProbes();               // load / generate phase-2 probes when the reference is done
        void resetTake (const PlanTake&);          // back to pending (marks the take as needing a retake)
        // False (with a reason) while the take's previous recording is still being analysed or recorded.
        bool retakeAllowed (const PlanTake&, juce::String& whyNot) const;
        bool hasRecording (const PlanTake&) const;
        // Recorded takes whose plan settings / probe / rate no longer match what was recorded.
        std::vector<juce::String> mismatchedTakes() const;
        void resetMismatched();                    // marks them Pending "plan changed; retake needed"
        // Active recorded takes (Done / Failed / Analysing) whose probe changed after they were recorded.
        struct OutdatedTake
        {
            juce::String id;
            int recordedVersion = 1, neededVersion = 1;
            juce::String change;
            bool recommended = false;   // never true for a reference (re-recording it also re-records its phase-2 takes)
            bool reference = false;
        };
        std::vector<OutdatedTake> outdatedTakes() const;
        // Marks these takes Pending "retake required (probe updated)" (their recordings stay), then checks the phase-2 probes.
        void queueRetakes (const std::vector<juce::String>& ids);
        juce::String lastFailure (const PlanTake&) const;   // why the last attempt at this take failed ("" = none)
        void clearFailure (const PlanTake& t) { failures.erase (t.id); }
        bool phase2Generating() const { return phase2 == Phase2::Running; }
        bool phase2Failed() const { return phase2 == Phase2::Failed; }

        // ---- threshold source and memory screen ----
        // The take whose calibration searches the threshold (bisection): the plan's sets_threshold take of
        // the take's mode, else (old plans) the reference take of the mode. Everything else reuses its threshold.
        bool isThresholdSource (const PlanTake&) const;
        const PlanTake* thresholdSourceFor (const PlanTake&) const;
        // A retake of a sets_threshold take that moves threshold_norm by more than this (normalized units)
        // makes the other takes of the mode "retake required".
        static constexpr double kThresholdMoveTol = 0.01;
        // Memory screen: when every replan_after take is done and analysed the plan command is run again.
        bool replanPending() const;                // replan wanted for the current analyses and not yet done
        bool replanBlocksOthers() const;           // the screen is recorded: the other takes wait for the replan
        bool replanRunning() const { return replanActive; }
        juce::String screenNotice() const { return screenNoticeText; }   // the verdict in plain words ("" = none yet)
        void checkReplan();                        // starts the replan when it is due and nothing is rendering

        // ---- analysis ----
        bool analysesBusy() const { return bgPending > 0; }
        void whenAnalysesDone (std::function<void()> cb);

        // ---- loop test ----
        juce::File loopJson() const { return deps.project->loopDir().getChildFile ("loop_test.json"); }
        void runLoopTest (DoneFn done);
        bool loopResultValid (juce::String& why) const;

        // ---- one take, step by step (hardware card; also used by the plugin run) ----
        void calibrate (const PlanTake&, std::function<void (CalibResult)> done);
        // Writes take.json + settings.json, records the take, queues the analysis.
        void recordTake (const PlanTake&, const CalibResult&, bool overridden, DoneFn done);
        void abortCurrent();

        // ---- unattended plugin run ----
        void startAuto();
        void startAutoFor (const juce::String& takeId);   // one take, even if it is Done (retake)
        void pause();
        void resume();
        void stop();
        bool autoRunning() const { return autoOn; }
        bool autoPaused() const { return pausedNow; }
        juce::String currentTakeId() const { return currentId; }
        bool takeBusy() const { return takeActive; }

        // Plugin: sets bypass on (or the threshold to its least-compressing end).
        void applyNeutralState();

        int logLevelBisectRenders = 8;
        static constexpr int kReplanTag = 8;   // the memory-screen replan; not cancelled by Stop
        static constexpr int kEngineTag = 7;   // tag of the session's own jobs on the foreground engine queue

    private:
        enum class Phase2 { None, Running, Ready, Failed };
        struct LambdaTimer : juce::Timer
        {
            std::function<void()> fn;
            void timerCallback() override { if (fn) fn(); }
        };

        void log (const juce::String& s) const { if (deps.log) deps.log (s); }
        void changed() { if (onChanged) onChanged(); }
        bool resolveProbe (const PlanTake&, ProbeInfo&, juce::String& err) const;
        void applyTakeSettings (const PlanTake&, juce::var& achieved, juce::StringArray& problems, juce::StringArray& required);
        juce::var buildSettingsJson (const PlanTake&, const juce::var& achieved) const;
        void writeTakeJson (const PlanTake&, const ProbeInfo&, const juce::var& achieved, const juce::StringArray& problems,
                            const CalibResult&, bool overridden, const juce::String& state, double renderSeconds, int xruns);
        juce::var collectAchieved() const;
        void queueAnalysis (const PlanTake&);
        void startPhase2();
        void invalidatePhase2 (const PlanTake& referenceTake);   // reference re-recorded: probes are stale, dependents need a retake
        void phase2BecameReady();                                // queue the analyses that waited for the probes
        juce::String sigFor (const PlanTake&) const;
        void bumpTake (const juce::String& id) { ++takeEpochs[id]; }
        int epochOf (const juce::String& id) const { auto it = takeEpochs.find (id); return it == takeEpochs.end() ? 0 : it->second; }
        void beginWork (const PlanTake&, const juce::String& message);
        void clearPrev (const juce::String& id);
        void cleanupStale();
        void endWork (const PlanTake&, bool aborted, const juce::String& message);   // restores the previous state of a retake
        bool stopping() const { return autoOn && stopFlag; }
        bool phase2Hopeless (juce::String& why) const;
        double referenceThreshold (const PlanTake&) const;   // normalized threshold of this take's reference, -1 if unknown
        void autoNext();
        void finishAuto();
        void startReplan();
        void finishReplan (bool ok, const juce::String& why);
        juce::String replanKey() const;
        juce::String buildScreenNotice() const;
        void invalidateDownstreamOfThreshold (const PlanTake& source);
        void rebuildAutoList();
        void runPluginTake (const PlanTake&, DoneFn done);
        void bisectStep (const PlanTake&, std::shared_ptr<struct BisectState>, CalibResult last,
                         std::function<void (CalibResult)> proceed);

        Plan thePlan;
        Phase2 phase2 = Phase2::None;
        juce::String phase2Err;
        std::map<juce::String, ProbeLibrary> sessionLibs;   // key: mode slug, "" = single library
        static juce::String modeSlug (const juce::var& mode);
        bool loadSessionLibs (juce::String& err);
        int bgPending = 0;
        std::map<juce::String, int> takeEpochs;
        int phase2Epoch = 0;
        struct Prev { TakeStatus status = TakeStatus::Pending; juce::String message; };
        std::map<juce::String, Prev> prevStatus;
        std::map<juce::String, juce::String> failures;
        std::set<juce::String> inFlight, forced;
        std::vector<juce::String> deferredAnalysis;
        std::vector<std::function<void()>> waiters;
        LambdaTimer waitTimer, autoTimer, replanTimer;
        int projectEpoch = 0;              // bumped by clearPlan (another project opened)
        int planEpoch = 0;                 // bumped whenever a plan is loaded; a stale replan result is dropped
        juce::String planDigest;           // MD5 of plan.json as loaded
        bool replanActive = false;
        juce::String replanFailedKey;      // a failed replan is not retried for the same analyses
        juce::String screenNoticeText;

        bool autoOn = false, stopFlag = false, pauseFlag = false, pausedNow = false, takeActive = false;
        juce::String currentId;
        std::vector<juce::String> autoList;
        size_t autoPos = 0;
        double sumEst = 0.0, sumActual = 0.0;   // this run: estimate vs measured, for the ETA
        double takeStartMs = 0.0;
        juce::StringArray lastProblems;
        juce::var lastAchieved;
        std::shared_ptr<bool> alive = std::make_shared<bool> (true);
        bool phase2Announced = false;
    public:
        ~SessionController();
    };
}
