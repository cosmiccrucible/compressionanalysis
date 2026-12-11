#include "Screenshots.h"
#include "MainComponent.h"

namespace wizard
{
class ScreenshotRunner : private juce::Timer
{
public:
    ScreenshotRunner (const juce::File& out, const juce::File& demo, const juce::String& plugin,
                      std::function<void (const juce::String&)> p, std::function<void (int)> fin)
        : outDir (out), demoDir (demo), pluginPath (plugin), print (std::move (p)), finished (std::move (fin))
    {
    }

    void start()
    {
        outDir.createDirectory();
        main = std::make_unique<MainComponent>();
        main->setSize (1280, 960);
        ctx().autoOpenReport = false;
        build();
        startTimer (200);
    }

private:
    struct Step
    {
        juce::String name;
        std::function<void()> enter;
        std::function<bool()> done;   // may take the snapshot as a side effect
        double timeoutMs = 90000.0;
    };

    AppContext& ctx() { return main->ctx; }
    double elapsed() const { return juce::Time::getMillisecondCounterHiRes() - enteredMs; }
    void add (const juce::String& name, std::function<void()> enter, std::function<bool()> done, double timeout = 90000.0)
    {
        steps.push_back ({ name, std::move (enter), std::move (done), timeout });
    }

    void snap (juce::Component& c, const juce::String& name)
    {
        auto img = c.createComponentSnapshot (c.getLocalBounds(), true, 1.0f);
        const auto f = outDir.getChildFile (name + ".png");
        f.deleteFile();
        if (auto os = std::unique_ptr<juce::FileOutputStream> (f.createOutputStream()))
        {
            juce::PNGImageFormat png;
            png.writeImageToStream (img, *os);
            print ("PNG " + f.getFullPathName());
        }
        else
            print ("cannot write " + f.getFullPathName());
    }

    void pages (const juce::String& prefix)
    {
        for (int i = 0; i < 8; ++i)
        {
            const double minWait = (i == 3 || i == 7) ? 3500.0 : 1500.0;
            add (prefix + "_" + juce::String (i + 1).paddedLeft ('0', 2),
                 [this, i] { main->showPage (i); },
                 [this, i, minWait, prefix]
                 {
                     if (elapsed() < minWait || main->pages[i]->isBusy() || ctx().fg.isBusy())
                         return false;
                     snap (*main, prefix + "_" + juce::String (i + 1).paddedLeft ('0', 2) + "_" + main->pages[i]->title().toLowerCase().replace (" ", "_"));
                     return true;
                 });
        }
    }

    void build()
    {
        add ("startup", [] {}, [this] { return elapsed() > 800 && ! ctx().fg.isBusy(); });

        add ("open empty", [this]
             {
                 juce::String err;
                 if (! ctx().openProject (outDir.getChildFile ("empty_project"), err))
                     print ("open empty: " + err);
             },
             [this] { return elapsed() > 500; });
        pages ("empty");

        // A laptop-sized window: the Unit page scrolls inside the frame instead of being cut off.
        add ("small window", [this] { main->setSize (1100, 700); main->showPage (3); },
             [this]
             {
                 if (elapsed() < 1500 || ctx().fg.isBusy())
                     return false;
                 snap (*main, "small_04_unit");
                 main->setSize (1280, 960);
                 return true;
             });

        if (demoDir != juce::File())
        {
            add ("open demo", [this]
                 {
                     juce::String err;
                     if (! ctx().openProject (demoDir, err))
                         print ("open demo: " + err);
                 },
                 [this] { return elapsed() > 2500; });
            pages ("demo");
        }

        add ("settings", [this]
             {
                 SettingsComponent sc (ctx());
                 sc.setSize (560, 190);
                 snap (sc, "settings");
             },
             [] { return true; });

        // A question box, as the outdated-probe and plan-changed prompts show it (amber icon, skinned buttons).
        add ("alert", [this]
             {
                 juce::AlertWindow aw ("The plan changed", "Recorded takes no longer match the plan. Retake them now?",
                                       juce::MessageBoxIconType::QuestionIcon);
                 aw.addButton ("Retake", 1);
                 aw.addButton ("Keep recordings", 0);
                 snap (aw, "alert_question");
             },
             [] { return true; });

        // Hardware project: the session card at its first stage.
        add ("hardware project", [this]
             {
                 hwPlanDone = false;
                 juce::String err;
                 const bool isNew = ! outDir.getChildFile ("hw_project").getChildFile ("project.json").existsAsFile();
                 if (! ctx().openProject (outDir.getChildFile ("hw_project"), err))
                     print ("open hw: " + err);
                 // A new project lands on Source (page index 1); the step tabs allow back, and forward past done pages.
                 if (! isNew)
                     print ("new project check skipped: hw_project already exists");
                 else
                 {
                     juce::String tabs;
                     for (int i = 0; i < 8; ++i)
                         tabs << (main->canGoTo (i) ? "1" : "0");
                     print ("new project page " + juce::String (main->current) + " (expected 1), tabs reachable " + tabs);
                 }
                 auto q = Project::defaultQuestionnaire();
                 auto rel = q["release"];
                 juce::Array<juce::var> fixed;
                 fixed.add (0.1);
                 fixed.add (0.6);
                 setProp (rel, "fixed_positions_s", fixed);
                 auto ref = q["reference"];
                 setProp (ref, "release", 0.1);
                 setProp (q, "plan_size", "quick");
                 ctx().project.setQuestionnaire (q);
                 ctx().runPlan ([this] (bool ok, const juce::String& msg)
                                { hwPlanDone = true; print (juce::String ("hw plan ") + (ok ? "ok" : "FAILED " + msg)); });
             },
             [this] { return hwPlanDone; });
        add ("hardware card", [this] { main->showPage (6); },
             [this]
             {
                 if (elapsed() < 2000)
                     return false;
                 snap (*main, "hwcard_session_card");
                 return true;
             });

        // Plugin project mid-run.
        add ("plugin project", [this]
             {
                 juce::String err;
                 if (! ctx().openProject (outDir.getChildFile ("mid_project"), err))
                     print ("open mid: " + err);
                 ctx().project.setUsePlugin (true);
                 ctx().project.set ("sample_rate", 48000);
                 auto q = Project::defaultQuestionnaire();
                 auto rel = q["release"];
                 juce::Array<juce::var> fixed;
                 fixed.add (0.1);
                 fixed.add (0.6);
                 setProp (rel, "fixed_positions_s", fixed);
                 auto ref = q["reference"];
                 setProp (ref, "release", 0.1);
                 setProp (q, "plan_size", "quick");
                 ctx().project.setQuestionnaire (q);
                 PluginEntry e;
                 if (! entryFromFile (juce::File (pluginPath), e, err) || ! ctx().loadPlugin (e, {}, false, err))
                     print ("plugin: " + err);
                 midPlanDone = false;
                 ctx().runPlan ([this] (bool ok, const juce::String& msg)
                                { midPlanDone = true; print (juce::String ("mid plan ") + (ok ? "ok" : "FAILED " + msg)); });
             },
             [this] { return midPlanDone; });
        add ("plugin loop", [this] { main->showPage (5); },
             [this] { return elapsed() > 2000 && ! main->pages[5]->isBusy() && ctx().loopOk(); });
        add ("plugin session start", [this] { main->showPage (6); main->session.startRun(); },
             [this]
             {
                 if (elapsed() < 22000)
                     return false;
                 snap (*main, "plugin_session_midrun");
                 return true;
             });
        add ("plugin stop", [this] { ctx().session.stop(); }, [this] { return ! ctx().session.autoRunning(); }, 60000.0);
        add ("end", [] {}, [this] { return elapsed() > 500; });
    }

    void timerCallback() override
    {
        if (pos >= steps.size())
            return finish (0);
        auto& s = steps[pos];
        if (! entered)
        {
            print ("step: " + s.name);
            enteredMs = juce::Time::getMillisecondCounterHiRes();
            entered = true;
            if (s.enter)
                s.enter();
            return;
        }
        if (s.done() || elapsed() > s.timeoutMs)
        {
            if (elapsed() > s.timeoutMs)
                print ("step timed out: " + s.name);
            ++pos;
            entered = false;
        }
    }

    void finish (int code)
    {
        stopTimer();
        auto cb = finished;
        auto* self = this;
        juce::MessageManager::callAsync ([cb, code, self]
        {
            self->main.reset();
            delete self;
            if (cb)
                cb (code);
        });
    }

    juce::File outDir, demoDir;
    juce::String pluginPath;
    std::function<void (const juce::String&)> print;
    std::function<void (int)> finished;
    std::unique_ptr<MainComponent> main;
    std::vector<Step> steps;
    size_t pos = 0;
    bool entered = false, hwPlanDone = false, midPlanDone = false;
    double enteredMs = 0.0;
};

void startScreenshots (const juce::File& outDir, const juce::File& demoProject, const juce::String& pluginPath,
                       std::function<void (const juce::String&)> print, std::function<void (int)> finished)
{
    auto* r = new ScreenshotRunner (outDir, demoProject, pluginPath, std::move (print), std::move (finished));
    r->start();
}
}
