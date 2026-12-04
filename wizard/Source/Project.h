#pragma once

#include <juce_core/juce_core.h>
#include <vector>

// Project folder state (project.json) and the engine plan (plan.json). No GUI dependency.
//
//   <project>/project.json  plan.json  plugin/plugin_state.json  loop/  session_probes/
//   <project>/takes/<NN>_<id>/{take.json, settings.json, recorded.wav, calibration/, analysis/}
//   <project>/deliverables/
namespace wizard
{
    juce::var makeObject();
    inline void setProp (juce::var& obj, const juce::String& key, const juce::var& value)
    {
        if (auto* o = obj.getDynamicObject())
            o->setProperty (key, value);
    }
    // var[String] is ambiguous in JUCE; this is the String-keyed lookup.
    inline juce::var getProp (const juce::var& obj, const juce::String& key)
    {
        return obj.getProperty (juce::Identifier (key), juce::var());
    }
    juce::String nowIso();   // local time, ISO 8601 with seconds

    // est_duration_s is the probe length only: calibration tone + tail + settling per take.
    constexpr double kTakeOverheadS = 16.0;

    struct PlanTake
    {
        int index = 0;
        juce::String id;
        int phase = 1;
        juce::String probe;       // probe id in a library (main, main_long, dynamics_generic, dynamics, ...)
        juce::var mode;
        bool reference = false;
        bool setsThreshold = false;   // the threshold search (bisection) runs on this take; the others reuse its threshold
        bool optional = false;
        bool defaultSelected = true;  // plan "default_selected": an optional take starts ticked unless this is false
        juce::var settings;       // roles: threshold, ratio, attack_ms, release_s, release_behaviour, mode, compressor, makeup_db
        juce::String purpose, instructions;
        double estDuration = 0.0; // seconds

        juce::String dirName() const { return juce::String (index).paddedLeft ('0', 2) + "_" + id; }
    };

    struct Plan
    {
        int sampleRate = 0;
        std::vector<PlanTake> takes;
        double estTotal = 0.0;
        std::vector<juce::String> replanAfter;   // take ids; when all are done and analysed the plan is re-run
        juce::var screenVerdicts;                // {take_id: {verdict, duration_ratio, history_ratio, residual_diff_db}} or void

        bool load (const juce::File& planJson, juce::String& error);
        const PlanTake* find (const juce::String& id) const;
        double totalEstimate() const;   // est_total_s, or the sum of the takes
    };

    enum class TakeStatus { Pending, Running, Analysing, Done, Failed, Skipped };
    juce::String toString (TakeStatus);
    TakeStatus takeStatusFromString (const juce::String&);

    class Project
    {
    public:
        // Opens <dir>/project.json, creating it (and the folder) when 'create' is set and it is
        // missing. Returns false with error on failure.
        bool open (const juce::File& dir, bool create, juce::String& error);
        void close();
        bool isOpen() const noexcept { return opened; }
        bool existedOnOpen() const noexcept { return existed; }

        juce::File dir() const                 { return folder; }
        juce::File projectFile() const         { return folder.getChildFile ("project.json"); }
        juce::File planFile() const            { return folder.getChildFile ("plan.json"); }
        juce::File loopDir() const             { return folder.getChildFile ("loop"); }
        juce::File takesDir() const            { return folder.getChildFile ("takes"); }
        juce::File sessionProbesDir() const    { return folder.getChildFile ("session_probes"); }
        juce::File deliverablesDir() const     { return folder.getChildFile ("deliverables"); }
        juce::File pluginStateFile() const     { return folder.getChildFile ("plugin").getChildFile ("plugin_state.json"); }
        juce::File referenceModelFile() const  { return folder.getChildFile ("reference_model.json"); }
        // The take's folder: an existing takes/<digits>_<id> (whatever its number), preferring one that holds a
        // take.json / recording, else the plan's NN_id name. Plan renumbering never orphans a recorded take.
        juce::File takeDir (const PlanTake& t) const;

        // The whole project.json object; call save() after changing it through the setters.
        juce::var& root() { return data; }
        bool save();
        // Re-reads the named keys from project.json into the open project (no save): the engine writes
        // analog_tolerance / analog_seed while finalize and analog-stereo run.
        void reloadKeys (const juce::StringArray& keys);

        juce::String getString (const juce::String& key, const juce::String& def = {}) const;
        int getInt (const juce::String& key, int def = 0) const;
        void set (const juce::String& key, const juce::var& v);

        bool usePlugin() const { return getString ("source", "hardware") == "plugin"; }
        void setUsePlugin (bool b) { set ("source", b ? "plugin" : "hardware"); }
        int sampleRate() const { return getInt ("sample_rate", 48000); }

        juce::var questionnaire() const { return data["questionnaire"]; }
        void setQuestionnaire (const juce::var& q) { set ("questionnaire", q); }
        static juce::var defaultQuestionnaire();

        // Per-take state, keyed by take id: {status, message, selected, analysis, ...}.
        TakeStatus takeStatus (const juce::String& id) const;
        juce::String takeMessage (const juce::String& id) const;
        void setTakeStatus (const juce::String& id, TakeStatus s, const juce::String& message = {});
        bool takeSelected (const juce::String& id, bool planDefault = true) const;   // no stored choice = the plan's default_selected
        void setTakeSelected (const juce::String& id, bool selected);
        juce::var takeField (const juce::String& id, const juce::String& key) const;
        void setTakeField (const juce::String& id, const juce::String& key, const juce::var& v);

    private:
        juce::var takeEntry (const juce::String& id);   // shares the stored object

        juce::File folder;
        juce::var data;
        bool opened = false, existed = false;
    };

    // Writes a JSON file (temp file then replace). False on failure.
    bool writeJsonFile (const juce::File&, const juce::var&);
}
