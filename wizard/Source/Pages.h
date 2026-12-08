#pragma once

#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_gui_basics/juce_gui_basics.h>
#include "DuplexTake.h"
#include "EngineClient.h"
#include "PluginHost.h"
#include "PluginRenderTake.h"
#include "PluginRoles.h"
#include "ProbeLibrary.h"
#include "Project.h"
#include "SessionController.h"
#include "TakeRunner.h"

// State shared by all pages. Owned by MainComponent.
struct AppContext
{
    juce::AudioDeviceManager deviceManager;
    juce::ApplicationProperties props;
    EngineClient engine, engineBg;
    EngineQueue fg { engine }, bg { engineBg };   // foreground / background engine jobs
    wizard::Project project;
    wizard::ProbeLibrary library;
    std::unique_ptr<wizard::HostedPlugin> plugin;
    wizard::RoleMap roles;
    wizard::SessionController session;

    int outChannel = 0;   // absolute device channel index
    int inChannel = 0;
    int outChannel2 = -1; // second pair (stereo link take), -1 = none
    int inChannel2 = -1;
    bool engineOk = false;
    juce::String engineError;
    juce::String libraryStatus;   // non-empty while probe files are being prepared / failed
    bool libraryFailed = false;
    bool busy = false;            // a page is running a take / job and navigation is locked
    bool autoOpenReport = true;   // open deliverables\report.html in the browser when the model is built (off in screenshot mode)
    juce::File lastProjectDir;

    std::function<void()> busyChanged;
    std::function<void()> projectChanged;   // a project was opened / created
    std::function<void()> stateChanged;     // anything the nav bar depends on
    std::function<void()> closeEditors;     // called before the plugin is replaced or unloaded
    std::function<void()> openEditor;       // opens (or raises) the plugin editor window
    std::function<void()> showResults;      // jumps to the Results page (after an automatic run completes)
    std::function<void (const juce::String&)> logFn;

    AppContext();
    ~AppContext() { *ctxAlive = false; }
    std::shared_ptr<bool> ctxAlive = std::make_shared<bool> (true);
    // CLAP get/setState pump Win32 messages: never call savePluginState from inside a click handler.
    void savePluginStateDeferred();
    void log (const juce::String& s) const { if (logFn) logFn (s); }
    void setBusy (bool b) { busy = b; if (busyChanged) busyChanged(); }
    void saveConfig();
    void loadConfig();
    void applyEngineConfig (const juce::String& python, const juce::String& labdir);

    bool usePlugin() const { return project.isOpen() && project.usePlugin(); }
    int currentRate() const;   // plugin: project rate; hardware: device rate
    juce::File pluginCacheFile()    { return props.getUserSettings()->getFile().getSiblingFile ("plugin_cache.xml"); }
    juce::File pluginDeadMansFile() { return props.getUserSettings()->getFile().getSiblingFile ("plugin_scan_deadmans.txt"); }

    // Opens / creates a project folder and restores source, rate, plugin, roles. False + error.
    bool openProject (const juce::File& dir, juce::String& error);

    // Plugin: load (synchronously), keep as the project's plugin, guess roles. 'restoreRoles'
    // takes the roles from project.json instead of guessing.
    bool loadPlugin (const wizard::PluginEntry&, const juce::String& stateBase64, bool restoreRoles, juce::String& error);
    void savePluginState();
    void saveRoles();
    void unloadPlugin();

    // Probe library for the current rate: loads it, or runs probe-library (progress in libraryStatus).
    void ensureLibrary (std::function<void (bool ok)> done);
    bool libraryReady() const { return library.isLoaded() && library.sampleRate() == currentRate(); }
    void runEngineCheck();

    // Points the session controller at the current project / plugin / runner.
    void syncSession (TakeRunner* runner);
    bool loopOk();

    // Plan (re)generation from the questionnaire; calls done(ok, message) when finished.
    void runPlan (std::function<void (bool ok, const juce::String& message)> done);
    juce::String questionnaireSig() const;
    bool stereoIo() const;               // the stereo link take can be recorded (plan request flag)
    void applyChannelDefault();          // plugin: Channels follows the bus layout unless the user set it
    bool planUpToDate() const;
    // After an existing project opened: when recorded takes used a probe that changed since, asks once per
    // library version whether to update the plan and queue retakes. Does nothing unless the session is idle.
    void askAboutOutdatedProbes();
    juce::File loopDir() const { return project.loopDir(); }

private:
    std::vector<std::function<void (bool)>> libraryWaiters;
    bool libraryRunning = false;
};

// Peak bar (dBFS, -60..0).
class LevelBar : public juce::Component
{
public:
    void setPeak (float linear);
    void paint (juce::Graphics&) override;
private:
    float db = -100.0f;
};

// Progress + elapsed/remaining + live input peak + xruns for one duplex take or render.
class TakePanel : public juce::Component, public TakeRunner, private juce::Timer
{
public:
    explicit TakePanel (AppContext&);
    ~TakePanel() override;

    bool begin (const juce::File& playWav, const juce::File& recordWav, double tailSeconds,
                DoneFn done, juce::String& error) override;
    void abort() override;
    bool isRunning() const override { return running; }
    void resized() override;
    void setIdleText (const juce::String&);
    void setPluginMode (bool);   // hides the hardware-only input meter

private:
    void timerCallback() override;
    void teardown();
    void finish (Result, const juce::String& message);

    AppContext& ctx;
    DuplexTake take;
    PluginRenderRunner pluginRunner;
    bool pluginRun = false;
    juce::File outFile;
    DoneFn onDone;
    bool running = false;
    double progress = 0.0;
    juce::ProgressBar bar { progress };
    LevelBar meter;
    juce::Label timeLabel, peakLabel;
    int xrunBase = 0;
    float peakDbHold = -100.0f;
    int restartBase = 0;
};

class PluginEditorWindow : public juce::DocumentWindow
{
public:
    PluginEditorWindow (wizard::HostedPlugin&, const juce::String& title, std::function<void()> onClose);
    ~PluginEditorWindow() override { clearContentComponent(); }
    void closeButtonPressed() override { if (onClose) onClose(); }
private:
    std::function<void()> onClose;
};

// One wizard step.
class WizardPage : public juce::Component
{
public:
    explicit WizardPage (AppContext& c) : ctx (c) {}
    virtual juce::String title() const = 0;
    virtual juce::String instruction() const = 0;   // short "what to do now"
    virtual bool isDone() const = 0;                // enables Next
    virtual bool isSkipped() const { return false; }
    virtual bool isBusy() const { return false; }   // locks Back / Next
    virtual void onShow() {}
    virtual void onHide() {}
    // Next was pressed: do any commit work (replanning ...), then call proceed() to move on.
    virtual void leaveForward (std::function<void()> proceed) { proceed(); }
protected:
    AppContext& ctx;
};

// 1. Project folder
class ProjectPage : public WizardPage
{
public:
    explicit ProjectPage (AppContext&);
    juce::String title() const override { return "Project"; }
    juce::String instruction() const override;
    bool isDone() const override { return ctx.project.isOpen(); }
    void onShow() override { refreshText(); }
    void resized() override;
    void openFolder (const juce::File&);
private:
    void refreshText();
    juce::TextButton bChoose { "Choose or create project folder..." }, bResume;
    juce::Label path, info;
    std::unique_ptr<juce::FileChooser> chooser;
};

// 2. Source
class SourcePage : public WizardPage, private juce::TableListBoxModel
{
public:
    explicit SourcePage (AppContext&);
    ~SourcePage() override;
    juce::String title() const override { return "Source"; }
    juce::String instruction() const override;
    bool isDone() const override;
    bool isBusy() const override { return scanJob != nullptr; }
    void onShow() override;
    void resized() override;
    void closeEditor();
    void openEditor();
private:
    int getNumRows() override { return (int) shown.size(); }
    void paintRowBackground (juce::Graphics&, int row, int w, int h, bool selected) override;
    void paintCell (juce::Graphics&, int row, int col, int w, int h, bool selected) override;
    void selectedRowsChanged (int lastRow) override;

    void setUsePlugin (bool);
    void scan();
    void loadKnown();
    void rebuildList();
    void choose();
    void choosePlugin (const wizard::PluginEntry&);
    void showInfo();
    void updateVisibility();

    juce::ToggleButton tHardware { "Hardware (audio device)" }, tPlugin { "Plugin (VST3 / CLAP, offline render)" };
    juce::Label lRate { {}, "Sample rate" }, lFilter { {}, "Filter" }, scanStatus;
    juce::TextEditor eFilter;
    juce::ComboBox cRate;
    juce::TableListBox table { {}, this };
    juce::TextButton bScan { "Scan" }, bCancelScan { "Cancel scan" }, bResetBlacklist { "Reset blacklist" },
                     bChoose { "Choose file..." }, bEditor { "Open editor" };
    juce::Label info;
    std::vector<wizard::PluginEntry> all;
    std::vector<int> shown;
    std::unique_ptr<juce::FileChooser> chooser;
    std::unique_ptr<PluginEditorWindow> editor;
    std::unique_ptr<wizard::PluginScanJob> scanJob;
    int scanFound = 0;
    bool scanCancelled = false;
    bool updating = false;
};

// 3. Audio (hardware only)
class AudioPage : public WizardPage, private juce::ChangeListener
{
public:
    explicit AudioPage (AppContext&);
    ~AudioPage() override;
    juce::String title() const override { return "Audio"; }
    juce::String instruction() const override { return "Pick the audio device (ASIO preferred) and the output / input channel the unit is patched to."; }
    bool isDone() const override { return ctx.deviceManager.getCurrentAudioDevice() != nullptr; }
    bool isSkipped() const override { return ctx.usePlugin(); }
    void onShow() override { refresh(); }
    void resized() override;
private:
    void changeListenerCallback (juce::ChangeBroadcaster*) override;
    void refresh();
    void applyChannels();

    juce::AudioDeviceSelectorComponent selector;
    static constexpr int kNoSecond = 1000;   // combo id of "none" for the second pair
    juce::Label lOut { {}, "Output channel" }, lIn { {}, "Input channel" },
                lOut2 { {}, "2nd output (R)" }, lIn2 { {}, "2nd input (R)" };
    juce::ComboBox cOut, cIn, cOut2, cIn2;
    juce::Label info;
    bool updating = false;
};

// 4. Unit questionnaire + plan preview
class QuestionnairePage : public WizardPage, private juce::Timer
{
public:
    explicit QuestionnairePage (AppContext&);
    ~QuestionnairePage() override { stopTimer(); }
    juce::String title() const override { return "Unit"; }
    juce::String instruction() const override { return "Describe the unit's controls. Leave a control blank (or 'none') if the unit does not have it - e.g. an LA-2A has only gain and peak reduction. The plan below updates when you press Update plan or Next; check it, then press Next."; }
    // Next is allowed once a plan exists; pressing it replans when the form changed (leaveForward).
    bool isDone() const override { return ctx.project.isOpen() && ! ctx.session.plan().takes.empty() && ! planRunning; }
    bool isBusy() const override { return planRunning; }
    void onShow() override;
    void resized() override;
    void leaveForward (std::function<void()> proceed) override;
private:
    void timerCallback() override { stopTimer(); }
    void load();
    void commit();          // form -> project.json questionnaire (text fields: on Enter / focus loss)
    void markOutOfDate();
    void runPlan (std::function<void (bool ok)> then = {});
    void showPlan();
    void askAboutMismatches (std::function<void()> proceed);

    juce::Label lName { {}, "Unit name" }, lNotes { {}, "Notes" }, lChan { {}, "Channels" },
                lFixed { {}, "Release control: none / positions (s, comma separated) / continuous (min, max s)" },
                lAttack { {}, "Attack control: none / positions (ms) / continuous (min, max ms)" }, lRatio { {}, "Ratio control: none / positions / continuous (min, max)" },
                lModes { {}, "Modes (comma separated, empty = none)" },
                lRef { {}, "Reference setting (blank = the unit has no such control)" }, lRefA { {}, "attack ms" }, lRefR { {}, "release (s or auto)" }, lRefRatio { {}, "ratio" },
                lSize { {}, "Plan size" }, lTopo { {}, "Topology" }, lTopoHint, preview;
    juce::TextEditor eName, eNotes, eFixed, eAttack, eRatio, eModes, eRefA, eRefR, eRefRatio, planText;
    juce::TextEditor eRelMin, eRelMax, eAttMin, eAttMax, eRatMin, eRatMax;   // continuous ranges
    juce::ComboBox cChan, cSize, cRelMode, cAttMode, cRatMode;                // none / positions / continuous
    juce::ComboBox cTopo;                                                     // detector topology: auto / feedforward / feedback
    void updateAxisVisibility();
    juce::ToggleButton tAuto { "Auto release (position or switch)" }, tOpto { "Opto / program-dependent release (no release control)" },
                       tAttackSweep { "Attack sweep" }, tDistortion { "Distortion (THD during GR)" },
                       tCross { "Cross-check (Auto on / off)" }, tDynFixed { "Dynamics probe on fixed positions" };
    juce::TextButton bPlan { "Update plan" };
    bool loading = false, planRunning = false, chanTouched = false;
};

// 5. Parameter roles (plugin only)
class RolesPage : public WizardPage, private juce::Timer
{
public:
    explicit RolesPage (AppContext&);
    ~RolesPage() override { stopTimer(); }
    juce::String title() const override { return "Roles"; }
    juce::String instruction() const override { return "Check which plugin parameter is the threshold, ratio, attack, release ... The guesses are usually right; fix any that are not."; }
    // Roles are saved in project.json for the project's plugin (loaded now, or its state is saved).
    bool isDone() const override
    {
        if (! ctx.project.isOpen())
            return false;
        auto* o = ctx.project.root()["roles"].getDynamicObject();
        return o != nullptr && o->getProperties().size() > 0
               && (ctx.plugin != nullptr || ctx.project.pluginStateFile().existsAsFile());
    }
    bool isSkipped() const override { return ! ctx.usePlugin(); }
    void onShow() override;
    void onHide() override { stopTimer(); }
    void resized() override;
private:
    void timerCallback() override { refreshTexts(); }
    void rebuild();
    void refreshTexts();
    void roleChanged (int roleIdx);

    struct Row
    {
        juce::String role;
        juce::Label label;
        juce::ComboBox combo;
        juce::Label value;
    };
    juce::OwnedArray<Row> rows;
    std::vector<wizard::HostedParam> params;
    juce::Label warn;
    juce::TextButton bGuess { "Guess again" }, bEditor { "Open editor" };
    bool updating = false;
};

// 6. Loop test
class LoopPage : public WizardPage
{
public:
    explicit LoopPage (AppContext&);
    juce::String title() const override { return "Loop test"; }
    juce::String instruction() const override;
    bool isDone() const override { return const_cast<AppContext&> (ctx).loopOk(); }
    bool isBusy() const override { return running; }
    void onShow() override;
    void resized() override;
    void paint (juce::Graphics&) override;
private:
    void run();
    void showResult();

    juce::TextButton bRun { "Run loop test" }, bStop { "Stop" };
    TakePanel panel;
    juce::Label result;
    juce::Colour verdictColour = juce::Colours::grey;
    juce::String verdictText;
    bool running = false;
};

// 7. Session
class SessionPage : public WizardPage, private juce::TableListBoxModel, private juce::Timer
{
public:
    explicit SessionPage (AppContext&);
    ~SessionPage() override { stopTimer(); }
    juce::String title() const override { return "Session"; }
    juce::String instruction() const override;
    bool isDone() const override { return ctx.session.allSettled() && ctx.session.referenceDone(); }
    bool isBusy() const override { return ctx.session.autoRunning() || hwBusy; }
    void onShow() override;
    void onHide() override { stopTimer(); }
    void resized() override;
    void refresh();
    void startRun();   // the Start button (plugin)
    // Another project was opened: the hardware card's take and calibration belonged to the old one.
    void projectOpened()
    {
        if (hwBusy)
            return;
        cardId.clear();
        stage = Stage::Idle;
        calib = {};
        restOverride = false;
        userNotice.clear();
    }
private:
    int getNumRows() override { return (int) ctx.session.plan().takes.size(); }
    juce::Component* refreshComponentForCell (int row, int col, bool selected, juce::Component* existing) override;
    void toggleUse (int row);
    void paintRowBackground (juce::Graphics&, int row, int w, int h, bool selected) override;
    void paintCell (juce::Graphics&, int row, int col, int w, int h, bool selected) override;
    juce::String getCellTooltip (int row, int col) override;
    void selectedRowsChanged (int lastRow) override;
    void timerCallback() override;

    // hardware card
    enum class Stage { Idle, SetKnobs, Calibrating, Checked, Resting, Recording, Recorded, Waiting };
    void cardStart (const wizard::PlanTake&);
    void cardCalibrate();
    void cardRecord();        // starts the rest period, then records
    void cardDoRecord();
    double restSeconds() const;
    void cardUpdate();
    const wizard::PlanTake* cardTake() const;

    juce::TableListBox table { {}, this };
    juce::Label progressLabel, notice, cardTitle, cardText;
    double progressValue = 0.0;
    juce::ProgressBar progressBar { progressValue };
    juce::TextButton bStart { "Start" }, bPause { "Pause" }, bStop { "Stop" }, bRetake { "Retake selected" };
    juce::TextButton bKnobs { "I've set the knobs -> Next" }, bRecheck { "Re-check" }, bRecord { "Record" },
                     bNextTake { "Next take" }, bSkip { "Skip this take" };
    TakePanel panel;
    juce::String cardId;
    Stage stage = Stage::Idle;
    wizard::CalibResult calib;
    bool hwBusy = false;
    juce::String userNotice;     // a short message from the last button press (shown while no phase-2 error)
    double restEndMs = 0.0;
    bool restOverride = false;
    int tick = 0;
};

// 8. Results
class ResultsPage : public WizardPage
{
public:
    explicit ResultsPage (AppContext&);
    juce::String title() const override { return "Results"; }
    juce::String instruction() const override { return "Press Build model to build the model from the takes (several minutes). When it is done, the report opens in your browser and everything is in the deliverables folder."; }
    bool isDone() const override { return banner.state == Banner::Complete || banner.state == Banner::Warnings || previousModel; }
    bool isBusy() const override { return running || analogRunning; }
    void onShow() override;
    void resized() override;
    void requestBuild() { buildOnShow = true; }   // the next onShow builds (an automatic run just finished)
    void showPrevious();                          // the last build's summary, without building (also on project open)
private:
    void runFinalize();
    void runAnalog (const juce::StringArray& extraArgs);   // analog-stereo: new tolerance or seed, no refit
    void refreshAnalog();                                   // the Analogue stereo row from summary.json
    void showProgress (const juce::String& line);
    void showSummary();
    juce::File reportFile() const { return ctx.project.deliverablesDir().getChildFile ("report.html"); }

    // Big coloured status box so the end of the process is obvious.
    struct Banner : public juce::Component
    {
        enum State { Idle, Working, Complete, Warnings, Failed, Previous } state = Idle;   // Previous: an earlier build, or none
        juce::String heading, detail;
        void set (State s, const juce::String& h, const juce::String& d) { state = s; heading = h; detail = d; repaint(); }
        void paint (juce::Graphics&) override;
    };

    Banner banner;
    juce::TextButton bRun { "Build model" }, bOpen { "Open deliverables folder" }, bReport { "Open report" };
    juce::Label status;
    juce::TextEditor table;
    bool running = false;
    bool buildOnShow = false, previousModel = false;
    juce::File shownFor;                                    // the project the banner describes

    // Analogue stereo row: tolerance (0.5 - 5 % in 0.5 % steps), the seed of the stored variant, Re-roll.
    juce::Label analogLabel { {}, "Analogue stereo" }, seedLabel;
    juce::ComboBox cTol;
    juce::TextButton bReroll { "Re-roll" };
    bool analogRunning = false, haveAnalog = false;
};

// Settings dialog content: python path and compressor-lab folder.
class SettingsComponent : public juce::Component
{
public:
    explicit SettingsComponent (AppContext&);
    void resized() override;
private:
    void browse (juce::TextEditor&, bool folder);
    void apply();
    AppContext& ctx;
    juce::Label lPython { {}, "Python executable" }, lLab { {}, "compressor-lab folder" }, status;
    juce::TextEditor ePython, eLab;
    juce::TextButton bPython { "..." }, bLab { "..." }, bTest { "Apply and test engine" };
    std::unique_ptr<juce::FileChooser> chooser;
};
