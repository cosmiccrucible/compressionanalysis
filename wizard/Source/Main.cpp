#include <juce_gui_basics/juce_gui_basics.h>
#include "MainComponent.h"
#include "SelfTest.h"
#include "PluginHost.h"
#include "Screenshots.h"
#include "Skin.h"
#include <cstdio>
#include <iostream>

#if JUCE_WINDOWS
 #include <windows.h>
#endif

namespace
{
    // The exe is a GUI-subsystem app. For the headless modes, attach to the parent
    // console when stdout is not already redirected so results are visible.
    void prepareConsole()
    {
#if JUCE_WINDOWS
        HANDLE h = GetStdHandle (STD_OUTPUT_HANDLE);
        if (h == nullptr || h == INVALID_HANDLE_VALUE)
        {
            if (AttachConsole (ATTACH_PARENT_PROCESS))
            {
                FILE* f = nullptr;
                freopen_s (&f, "CONOUT$", "w", stdout);
                freopen_s (&f, "CONOUT$", "w", stderr);
            }
        }
#endif
    }
}

class CompLensWizardApplication : public juce::JUCEApplication
{
public:
    const juce::String getApplicationName() override    { return "CompLensWizard"; }
    const juce::String getApplicationVersion() override { return "0.1.0"; }
    bool moreThanOneInstanceAllowed() override          { return true; }

    void initialise (const juce::String& commandLine) override
    {
        juce::LookAndFeel::setDefaultLookAndFeel (&look);

        auto args = juce::StringArray::fromTokens (commandLine, true);
        args.removeEmptyStrings();
        for (auto& a : args)
            a = a.unquoted();

        if (args.contains ("--screenshot-pages"))
        {
            prepareConsole();
            const auto out = juce::File::getCurrentWorkingDirectory().getChildFile (valueOf (args, "--screenshot-pages"));
            const auto proj = valueOf (args, "--project");
            auto plugin = valueOf (args, "--plugin");
            if (plugin.isEmpty())
                plugin = "D:\\Coding\\NAMHISEModule\\compressionanalysis\\validationvsts\\BUSTERse.vst3";
            wizard::startScreenshots (out, proj.isEmpty() ? juce::File() : juce::File::getCurrentWorkingDirectory().getChildFile (proj), plugin,
                                      [] (const juce::String& s) { std::cout << s.toStdString() << std::endl; },
                                      [this] (int code) { setApplicationReturnValue (code); quit(); });
            return;
        }
        if (args.contains ("--selftest-scenarios"))
        {
            prepareConsole();
            startScenarios (args);
            return;
        }
        if (args.contains ("--selftest-session"))
        {
            prepareConsole();
            startSession (args);
            return;
        }
        if (args.contains ("--selftest") || args.contains ("--list-devices") || args.contains ("--list-plugins")
            || args.contains ("--scan-plugins"))
        {
            prepareConsole();
            setApplicationReturnValue (runHeadless (args));
            quit();
            return;
        }
        window = std::make_unique<MainWindow> (getApplicationName());
    }

    void shutdown() override
    {
        window = nullptr;
        juce::LookAndFeel::setDefaultLookAndFeel (nullptr);
    }
    void systemRequestedQuit() override { quit(); }

private:
    static juce::String valueOf (const juce::StringArray& args, const juce::String& flag)
    {
        const int i = args.indexOf (flag);
        return (i >= 0 && i + 1 < args.size()) ? args[i + 1] : juce::String();
    }

    void startScenarios (const juce::StringArray& args)
    {
        const auto dir = valueOf (args, "--selftest-scenarios");
        const auto plugin = valueOf (args, "--plugin");
        if (dir.isEmpty() || plugin.isEmpty())
        {
            std::cout << "usage: CompLensWizard --selftest-scenarios <dir> --plugin <path.vst3|.clap> [--only e] [--python P] [--labdir L]" << std::endl;
            setApplicationReturnValue (1);
            quit();
            return;
        }
        EngineConfig cfg;
        if (valueOf (args, "--python").isNotEmpty())
            cfg.python = valueOf (args, "--python");
        if (valueOf (args, "--labdir").isNotEmpty())
            cfg.labdir = valueOf (args, "--labdir");
        const juce::File outDir = juce::File::getCurrentWorkingDirectory().getChildFile (dir);
        outDir.createDirectory();
        sessionLog = outDir.getChildFile ("selftest-scenarios.log");
        sessionLog.deleteFile();
        wizard::startScenarioSelfTest (outDir, cfg, plugin, valueOf (args, "--only"),
            [this] (const juce::String& s)
            {
                std::cout << s.toStdString() << std::endl;
                sessionLog.appendText (s + "\n");
            },
            [this] (int code)
            {
                setApplicationReturnValue (code);
                quit();
            });
    }

    void startSession (const juce::StringArray& args)
    {
        const auto dir = valueOf (args, "--selftest-session");
        const auto plugin = valueOf (args, "--plugin");
        if (dir.isEmpty() || plugin.isEmpty())
        {
            std::cout << "usage: CompLensWizard --selftest-session <dir> --plugin <path.vst3|.clap> [--python P] [--labdir L]" << std::endl;
            setApplicationReturnValue (1);
            quit();
            return;
        }
        EngineConfig cfg;
        if (valueOf (args, "--python").isNotEmpty())
            cfg.python = valueOf (args, "--python");
        if (valueOf (args, "--labdir").isNotEmpty())
            cfg.labdir = valueOf (args, "--labdir");
        const juce::File outDir = juce::File::getCurrentWorkingDirectory().getChildFile (dir);
        outDir.createDirectory();
        sessionLog = outDir.getChildFile ("selftest-session.log");
        sessionLog.deleteFile();
        wizard::startSessionSelfTest (outDir, cfg, plugin,
            [this] (const juce::String& s)
            {
                std::cout << s.toStdString() << std::endl;
                sessionLog.appendText (s + "\n");
            },
            [this] (int code)
            {
                setApplicationReturnValue (code);
                quit();
            });
    }

    int runHeadless (const juce::StringArray& args)
    {
        juce::File logFile;
        const bool selftest = args.contains ("--selftest");
        if (selftest)
        {
            const auto out = valueOf (args, "--selftest");
            if (out.isEmpty())
            {
                std::cout << "usage: CompLensWizard --selftest <outdir> [--python P] [--labdir L] [--plugin <path.vst3|.clap>]" << std::endl;
                return 1;
            }
            const juce::File outDir = juce::File::getCurrentWorkingDirectory().getChildFile (out);
            outDir.createDirectory();
            logFile = outDir.getChildFile ("selftest.log");
            logFile.deleteFile();
        }
        auto print = [&logFile] (const juce::String& s)
        {
            std::cout << s.toStdString() << std::endl;
            if (logFile != juce::File())
                logFile.appendText (s + "\n");
        };

        if (args.contains ("--scan-plugins"))
        {
            const auto cache = valueOf (args, "--scan-plugins");
            if (cache.isEmpty())
            {
                std::cout << "usage: CompLensWizard --scan-plugins <cache.xml> [--deadmans <file>] [--fresh]" << std::endl;
                return 1;
            }
            const auto dm = valueOf (args, "--deadmans");
            return wizard::scanPluginsToCache (juce::File::getCurrentWorkingDirectory().getChildFile (cache),
                                               dm.isEmpty() ? juce::File()
                                                            : juce::File::getCurrentWorkingDirectory().getChildFile (dm),
                                               args.contains ("--fresh"), print);
        }
        if (args.contains ("--list-plugins"))
            return wizard::listPlugins (print);
        if (! selftest)
            return wizard::listDevices (print);

        EngineConfig cfg;
        if (valueOf (args, "--python").isNotEmpty())
            cfg.python = valueOf (args, "--python");
        if (valueOf (args, "--labdir").isNotEmpty())
            cfg.labdir = valueOf (args, "--labdir");
        const juce::File outDir = juce::File::getCurrentWorkingDirectory().getChildFile (valueOf (args, "--selftest"));
        if (valueOf (args, "--plugin").isNotEmpty())
            return wizard::runPluginSelfTest (outDir, cfg, valueOf (args, "--plugin"), print);
        return wizard::runSelfTest (outDir, cfg, print);
    }

    class MainWindow : public juce::DocumentWindow
    {
    public:
        explicit MainWindow (const juce::String& name)
            : DocumentWindow (name, juce::Colours::darkgrey, DocumentWindow::allButtons)
        {
            setUsingNativeTitleBar (true);
            setContentOwned (new MainComponent(), true);
            setResizable (true, true);
            setResizeLimits (1000, 640, 8192, 8192);   // short windows scroll the page (MainComponent::pageView)
            // first launch: the 1280x960 design size, shrunk to fit a small (laptop) screen
            if (auto* d = juce::Desktop::getInstance().getDisplays().getPrimaryDisplay())
            {
                const auto area = d->userArea;
                setSize (juce::jmin (getWidth(), area.getWidth() - 40), juce::jmin (getHeight(), area.getHeight() - 40));
            }
            centreWithSize (getWidth(), getHeight());
            setVisible (true);
        }
        void closeButtonPressed() override { juce::JUCEApplication::getInstance()->systemRequestedQuit(); }
    };

    skin::WizardLook look;
    std::unique_ptr<MainWindow> window;
    juce::File sessionLog;
};

START_JUCE_APPLICATION (CompLensWizardApplication)
