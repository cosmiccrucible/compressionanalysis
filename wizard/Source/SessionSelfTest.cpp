#include "SelfTest.h"
#include "EngineClient.h"
#include "PluginHost.h"
#include "PluginRoles.h"
#include "ProbeLibrary.h"
#include "Project.h"
#include "SessionController.h"
#include "TakeRunner.h"

namespace wizard
{
namespace
{
    class SessionSelfTest
    {
    public:
        SessionSelfTest (const juce::File& out, const EngineConfig& cfg, const juce::String& pluginPath,
                         PrintFn p, std::function<void (int)> fin)
            : outDir (out), pluginFile (pluginPath), print (std::move (p)), finished (std::move (fin))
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
            print ("CompLensWizard session self-test, project " + outDir.getFullPathName());
            print ("plugin: " + pluginFile);
            juce::String err;
            if (! project.open (outDir, true, err))
                return fail (err);
            project.setUsePlugin (true);
            project.set ("sample_rate", kRate);
            auto q = Project::defaultQuestionnaire();
            auto unit = q["unit"];
            setProp (unit, "name", "selftest");
            auto rel = q["release"];
            juce::Array<juce::var> fixed;
            fixed.add (0.1);
            fixed.add (0.6);
            setProp (rel, "fixed_positions_s", fixed);
            auto ref = q["reference"];
            setProp (ref, "release", 0.1);
            auto opt = q["optional"];
            setProp (opt, "cross_check", false);
            setProp (q, "plan_size", "quick");
            // Optional override for other unit types (e.g. an LA-2A style unit with blank controls).
            const auto qOverride = juce::SystemStats::getEnvironmentVariable ("COMPLENS_SELFTEST_QUESTIONNAIRE", {});
            if (qOverride.isNotEmpty())
            {
                const auto parsed = juce::JSON::parse (juce::File (qOverride).loadFileAsString());
                if (! parsed.isObject())
                    return fail ("cannot read questionnaire " + qOverride);
                q = parsed.hasProperty ("questionnaire") ? parsed["questionnaire"] : parsed;
                print ("questionnaire from " + qOverride);
            }
            project.setQuestionnaire (q);
            stage ("project");

            ensureLibrary();
        }

    private:
        static constexpr int kRate = 48000;

        void fail (const juce::String& why)
        {
            print ("FAIL  " + why);
            finish (1);
        }

        void stage (const juce::String& name)
        {
            const double now = juce::Time::getMillisecondCounterHiRes();
            const auto secs = juce::String ((now - t0) / 1000.0, 1);
            print ("[" + secs.paddedLeft (' ', 7) + " s] " + name);
            timings.add (name.paddedRight (' ', 40) + secs.paddedLeft (' ', 8) + " s since start");
        }

        void ensureLibrary()
        {
            bool exists = false;
            const auto dir = ProbeLibrary::libraryDirFor (kRate, exists);
            juce::String err;
            if (exists && library.load (dir, err) && library.hasAll (ProbeLibrary::phase1Ids()))
            {
                stage ("probe library found: " + dir.getFullPathName());
                loadPlugin();
                return;
            }
            print ("preparing the probe library in " + dir.getFullPathName());
            fg.push ({ "probe-library", "--out", dir.getFullPathName(), "--sr", juce::String (kRate), "--json" },
                     [this, dir] (int code, const juce::StringArray&)
                     {
                         juce::String e;
                         if (code != 0 || ! library.load (dir, e) || ! library.hasAll (ProbeLibrary::phase1Ids()))
                             return fail ("probe-library failed (exit " + juce::String (code) + ") " + e);
                         stage ("probe library generated");
                         loadPlugin();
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
                         startSession();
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
                rs.add (r + "=" + (roles.has (r) ? roleText (*plugin, roles, r) + " [" + juce::String (roles.get (r)) + "]" : juce::String ("-")));
            print ("plugin " + entry.name + " [" + entry.format + "], roles: " + rs.joinIntoString (", "));
            juce::StringArray names;
            for (auto& p : plugin->getParameters())
                names.add (p.name + (p.numSteps > 0 ? "(" + juce::String (p.numSteps) + ")" : juce::String()));
            print ("parameters: " + names.joinIntoString (" | "));
            project.set ("roles", rolesToVar (roles, plugin->getParameters()));

            // As in the app: Channels follows the plugin's bus layout unless the questionnaire set it, and the
            // stereo link take is offered when the plugin has a stereo main bus.
            const bool stereoBus = plugin->getDefaultNumInputs() >= 2 && plugin->getDefaultNumOutputs() >= 2;
            auto q = project.questionnaire();
            if (! (bool) q["channels_set"])
            {
                setProp (q, "channels", stereoBus ? 2 : 1);
                project.setQuestionnaire (q);
            }
            project.set ("stereo_io", stereoBus);
            print ("channels " + juce::String ((int) project.questionnaire()["channels"]) + ", stereo_io "
                   + juce::String (stereoBus ? "true" : "false") + " (plugin main bus "
                   + juce::String (plugin->getDefaultNumInputs()) + " in / " + juce::String (plugin->getDefaultNumOutputs()) + " out)");
            project.save();
            makePlan();
        }

        void startSession()
        {
            juce::String err;
            runner.setPlugin (plugin.get(), kRate, print, false);
            auto& d = session.deps;
            d.project = &project;
            d.fg = &fg;
            d.bg = &bg;
            d.library = &library;
            d.plugin = plugin.get();
            d.roles = &roles;
            d.runner = &runner;
            d.log = print;
            d.sampleRate = kRate;
            if (! session.loadPlan (err))
                return fail ("plan: " + err);
            int opt = 0;
            for (auto& t : session.plan().takes)
                opt += t.optional ? 1 : 0;
            stage ("plan: " + juce::String ((int) session.plan().takes.size()) + " takes (" + juce::String (opt)
                   + " optional), estimated " + juce::String (session.plan().totalEstimate() / 60.0, 1) + " min on hardware");
            session.runLoopTest ([this] (bool ok, const juce::String& msg)
            {
                print (juce::String (ok ? "PASS  " : "FAIL  ") + "loop test: " + msg);
                stage ("loop test");
                if (! ok)
                    return fail ("loop test");
                session.onAutoFinished = [this] { afterRun(); };
                session.startAuto();
            });
        }

        void afterRun()
        {
            stage ("takes rendered, waiting for the analyses");
            session.whenAnalysesDone ([this]
            {
                stage ("analyses done");
                project.deliverablesDir().getChildFile ("summary.json").deleteFile();
                // A small fit budget keeps the self-test short; the app itself uses the engine default.
                fg.push ({ "finalize", "--project", project.dir().getFullPathName(), "--fit-budget", "15", "--json" },
                         [this] (int code, const juce::StringArray&)
                         {
                             print ("finalize exit " + juce::String (code));
                             stage ("finalize");
                             report();
                         },
                         0,
                         [this] (const juce::String& l)
                         {
                             if (l.startsWith ("PROGRESS "))
                             {
                                 ++progressLines;
                                 lastProgress = l;
                             }
                         });
            });
        }

        void tree (const juce::File& dir, const juce::String& indent, int depth)
        {
            for (auto& f : dir.findChildFiles (juce::File::findFilesAndDirectories, false))
            {
                print (indent + f.getFileName() + (f.isDirectory() ? "\\" : "  (" + juce::File::descriptionOfSizeInBytes (f.getSize()) + ")"));
                if (f.isDirectory() && depth > 0)
                    tree (f, indent + "  ", depth - 1);
            }
        }

        void report()
        {
            print ("");
            print ("memory screen:");
            if (auto* o = session.plan().screenVerdicts.getDynamicObject())
                for (auto& nv : o->getProperties())
                    print ("  " + nv.name.toString() + ": verdict " + nv.value["verdict"].toString()
                           + ", duration_ratio " + nv.value["duration_ratio"].toString()
                           + ", history_ratio " + nv.value["history_ratio"].toString()
                           + ", residual_diff_db " + nv.value["residual_diff_db"].toString());
            else
                print ("  (no screen verdicts in the plan)");
            print ("  notice: " + (session.screenNotice().isNotEmpty() ? session.screenNotice() : juce::String ("(none)")));
            print ("final take table (after the replan):");
            bool allOk = true;
            for (auto& t : session.plan().takes)
            {
                const auto st = session.status (t);
                const bool required = ! t.optional;
                if (required && st != TakeStatus::Done)
                    allOk = false;
                print ("  " + juce::String (t.index).paddedLeft ('0', 2) + " " + t.id.paddedRight (' ', 22)
                       + juce::String (required ? "required" : "optional").paddedRight (' ', 10)
                       + toString (st).paddedRight (' ', 10)
                       + (juce::String ((double) project.takeField (t.id, "duration_s"), 1) + " s").paddedLeft (' ', 9)
                       + "  GR " + juce::String ((double) juce::JSON::parse (project.takeDir (t).getChildFile ("take.json"))["calibration"]["gr_db"], 1).paddedLeft (' ', 5)
                       + " dB  " + project.takeMessage (t.id));
            }
            print ("");
            print ("timings:");
            for (auto& s : timings)
                print ("  " + s);
            print ("");
            print ("deliverables:");
            tree (project.deliverablesDir(), "  ", 2);
            const bool summary = project.deliverablesDir().getChildFile ("summary.json").existsAsFile();
            print (juce::String (summary ? "PASS  " : "FAIL  ") + "deliverables\\summary.json exists");
            print (juce::String (allOk ? "PASS  " : "FAIL  ") + "every non-optional take is done");
            print ("");
            print ("release behaviours (summary.json):");
            const auto sv = juce::JSON::parse (project.deliverablesDir().getChildFile ("summary.json"));
            const auto rb = sv["release_behaviours"];
            auto num = [] (const juce::var& v) { return v.isDouble() || v.isInt() ? juce::String ((double) v, 3) : juce::String ("-"); };
            int nBeh = 0;
            if (auto* arr = rb["behaviours"].getArray())
                for (auto& b : *arr)
                {
                    ++nBeh;
                    juce::StringArray flags;
                    if (auto* fa = b["flags"].getArray())
                        for (auto& f : *fa)
                            flags.add (f.toString());
                    print ("  " + (b["behaviour"].toString() + ((bool) b["default"] ? "*" : "")).paddedRight (' ', 7)
                           + juce::String ((bool) b["measured"] ? "measured" : "inferred").paddedRight (' ', 10)
                           + b["source"].toString().paddedRight (' ', 40)
                           + b["form"].toString().paddedRight (' ', 22)
                           + "obj " + num (b["objective"]) + " vs plain " + num (b["plain_objective"])
                           + "  gate " + b["gate"].toString()
                           + "  flags " + (flags.isEmpty() ? juce::String ("-") : flags.joinIntoString ("; "))
                           + "  " + b["device"].toString() + " " + num (b["seconds"]) + " s");
                }
            print ("  default behaviour: " + rb["default"].toString() + ", fit device " + rb["device"].toString()
                   + ", fit time " + num (rb["fit_seconds"]) + " s, budget " + num (rb["fit_budget_s"]) + " s/variant");
            print ("  progress lines seen: " + juce::String (progressLines) + ", last: " + lastProgress);
            printRevision8 (sv);
            const bool analogOk = printAnalog (sv);
            print (juce::String (nBeh == 3 ? "PASS  " : "FAIL  ") + "summary.json has the three release behaviours");
            print (juce::String (progressLines > 0 ? "PASS  " : "FAIL  ") + "finalize reported PROGRESS lines");
            print (juce::String (analogOk ? "PASS  " : "FAIL  ") + "summary.json has the analogue stereo summary (tolerance, seed, offsets)");
            const bool ok = summary && allOk && nBeh == 3 && progressLines > 0 && analogOk;
            print (ok ? "SESSION SELFTEST PASSED" : "SESSION SELFTEST FAILED");
            finish (ok ? 0 : 1);
        }

        // Revision 8 sections of summary.json: detector response, hysteresis, GR distortion, stereo link.
        void printRevision8 (const juce::var& sv)
        {
            auto num = [] (const juce::var& v, int dp = 3) { return v.isDouble() || v.isInt() ? juce::String ((double) v, dp) : juce::String ("-"); };
            auto list = [] (const juce::var& v)
            {
                juce::StringArray s;
                if (auto* a = v.getArray())
                    for (auto& e : *a)
                        s.add (e.isDouble() ? juce::String ((double) e, 5) : e.toString());
                return s.isEmpty() ? juce::String ("-") : "[" + s.joinIntoString (", ") + "]";
            };
            print ("");
            print ("Revision 8 measurements (summary.json):");
            const auto det = sv["detector"];
            print ("  detector response : " + ((bool) det["measured"]
                   ? "measured, error " + num (det["error_current"], 4) + " -> " + num (det["error_best"], 4)
                     + ", improved " + det["improved"].toString() + ", applied " + juce::JSON::toString (det["applied"], true)
                   : "not measured. " + det["note"].toString()));
            const auto hy = sv["hysteresis"];
            print ("  hysteresis        : " + ((bool) hy["measured"]
                   ? "measured, verdict " + hy["verdict"].toString() + ", fitted h " + num (hy["h_db"], 2) + " dB (error "
                     + num (hy["error_db"], 3) + " vs " + num (hy["error_at_zero_db"], 3) + " at 0), significant "
                     + hy["significant"].toString() + ", applied " + hy["applied"].toString()
                     + ", apparent loop " + num (hy["apparent_db"], 2) + " dB"
                   : "not measured. " + hy["note"].toString()));
            const auto gd = sv["gr_distortion"];
            print ("  GR distortion     : " + ((bool) gd["measured"]
                   ? "measured, enabled " + gd["enabled"].toString() + ", k2 " + list (gd["k2"])
                     + ", k3 " + list (gd["k3"]) + ", explained " + num (gd["explained"], 3)
                     + ", bypass " + gd["bypass_used"].toString() + ". " + gd["note"].toString()
                   : "not measured. " + gd["note"].toString()));
            const auto sl = sv["stereo_link"];
            print ("  stereo link       : " + ((bool) sl["measured"]
                   ? "measured, detected " + sl["detected"].toString() + ", ambiguous " + sl["ambiguous"].toString()
                     + ", applied " + (sl["applied"].isVoid() ? juce::String ("(default kept)") : sl["applied"].toString()) + ", margin " + num (sl["margin_db"], 2) + " dB. " + sl["note"].toString()
                   : "not measured. " + sl["note"].toString()));
        }

        // Revision 9: the analogue stereo summary of summary.json. True when it holds a tolerance, a seed < 2^24 and offsets.
        bool printAnalog (const juce::var& sv)
        {
            const auto an = sv["analog_summary"];
            print ("");
            print ("Revision 9 analogue stereo (summary.json):");
            if (! an.isObject() || an.hasProperty ("error") || ! an.hasProperty ("seed"))
            {
                print ("  analogue stereo   : missing" + (an.isObject() ? ". " + an["error"].toString() : juce::String()));
                return false;
            }
            const double seed = (double) an["seed"];
            print ("  tolerance " + juce::String ((double) an["tolerance"] * 100.0, 2) + " %, seed " + juce::String ((juce::int64) seed)
                   + ", switch default " + (juce::String) ((bool) an["default_on"] ? "on" : "off")
                   + ", offsets " + (juce::String) ((bool) an["has_offsets"] ? "stored" : "missing"));
            if (auto* terms = an["terms"].getArray())
                for (auto& t : *terms)
                    print ("  " + t["term"].toString().paddedRight (' ', 16) + "L " + juce::String ((double) t["L"], 3).paddedLeft (' ', 8)
                           + " " + t["unit"].toString() + "   R " + juce::String ((double) t["R"], 3).paddedLeft (' ', 8) + " " + t["unit"].toString());
            return (bool) an["has_offsets"] && seed >= 0.0 && seed < 16777216.0 && (double) an["tolerance"] > 0.0;
        }

        void finish (int code)
        {
            auto cb = finished;
            auto* self = this;
            juce::MessageManager::callAsync ([cb, code, self]
            {
                delete self;   // after the engine callbacks have unwound
                if (cb)
                    cb (code);
            });
        }

        juce::File outDir;
        juce::String pluginFile;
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
        double t0 = 0.0;
        juce::StringArray timings;
        int progressLines = 0;
        juce::String lastProgress;
    };
}

void startSessionSelfTest (const juce::File& outDir, const EngineConfig& cfg, const juce::String& pluginPath,
                           const PrintFn& print, std::function<void (int)> finished)
{
    auto* t = new SessionSelfTest (outDir, cfg, pluginPath, print, std::move (finished));
    t->start();
}
}
