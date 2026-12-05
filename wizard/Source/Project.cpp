#include "Project.h"

namespace wizard
{
juce::var makeObject() { return juce::var (new juce::DynamicObject()); }

juce::String nowIso()
{
    return juce::Time::getCurrentTime().formatted ("%Y-%m-%dT%H:%M:%S");
}

bool writeJsonFile (const juce::File& f, const juce::var& v)
{
    f.getParentDirectory().createDirectory();
    return f.replaceWithText (juce::JSON::toString (v, false), false, false, "\n");
}

juce::String toString (TakeStatus s)
{
    switch (s)
    {
        case TakeStatus::Pending:   return "pending";
        case TakeStatus::Running:   return "running";
        case TakeStatus::Analysing: return "analysing";
        case TakeStatus::Done:      return "done";
        case TakeStatus::Failed:    return "failed";
        case TakeStatus::Skipped:   return "skipped";
    }
    return "pending";
}

TakeStatus takeStatusFromString (const juce::String& s)
{
    for (auto st : { TakeStatus::Running, TakeStatus::Analysing, TakeStatus::Done, TakeStatus::Failed, TakeStatus::Skipped })
        if (toString (st) == s)
            return st;
    return TakeStatus::Pending;
}

//==============================================================================
// Plan

bool Plan::load (const juce::File& planJson, juce::String& error)
{
    takes.clear();
    replanAfter.clear();
    screenVerdicts = juce::var();
    const auto v = juce::JSON::parse (planJson);
    if (! v.isObject() || ! v["takes"].isArray())
    {
        error = "Cannot read the plan " + planJson.getFullPathName();
        return false;
    }
    sampleRate = (int) v["sample_rate"];
    estTotal = (double) v["est_total_s"];
    for (auto& t : *v["takes"].getArray())
    {
        PlanTake p;
        p.index = (int) t["index"];
        p.id = t["id"].toString();
        p.phase = t.hasProperty ("phase") ? (int) t["phase"] : 1;
        p.probe = t["probe"].toString();
        p.mode = t["mode"];
        p.reference = (bool) t["reference"];
        p.setsThreshold = (bool) t["sets_threshold"];
        p.optional = (bool) t["optional"];
        p.defaultSelected = t.hasProperty ("default_selected") ? (bool) t["default_selected"] : true;
        p.settings = t["settings"];
        p.purpose = t["purpose"].toString();
        p.instructions = t["instructions"].toString();
        p.estDuration = (double) t["est_duration_s"];
        if (p.id.isEmpty())
            continue;
        takes.push_back (p);
    }
    if (v["replan_after"].isArray())
        for (auto& x : *v["replan_after"].getArray())
            replanAfter.push_back (x.toString());
    if (v["screen_verdicts"].isObject())
        screenVerdicts = v["screen_verdicts"];
    if (takes.empty())
    {
        error = "The plan has no takes.";
        return false;
    }
    return true;
}

const PlanTake* Plan::find (const juce::String& id) const
{
    for (auto& t : takes)
        if (t.id == id)
            return &t;
    return nullptr;
}

double Plan::totalEstimate() const
{
    if (estTotal > 0.0)
        return estTotal + kTakeOverheadS * (double) takes.size();
    double s = 0.0;
    for (auto& t : takes)
        s += t.estDuration + kTakeOverheadS;
    return s;
}

//==============================================================================
// Project

juce::File Project::takeDir (const PlanTake& t) const
{
    const auto planned = takesDir().getChildFile (t.dirName());
    auto holds = [] (const juce::File& d) { return d.getChildFile ("take.json").existsAsFile() || d.getChildFile ("recorded.wav").existsAsFile(); };
    if (holds (planned))
        return planned;
    juce::File firstAny;
    for (auto& d : takesDir().findChildFiles (juce::File::findDirectories, false))
    {
        const auto n = d.getFileName();
        const auto pre = n.upToFirstOccurrenceOf ("_", false, false);
        if (pre.isEmpty() || ! pre.containsOnly ("0123456789") || n.fromFirstOccurrenceOf ("_", false, false) != t.id)
            continue;
        if (holds (d))
            return d;
        if (firstAny == juce::File())
            firstAny = d;
    }
    if (planned.isDirectory() || firstAny == juce::File())
        return planned;
    return firstAny;
}

juce::var Project::defaultQuestionnaire()
{
    auto q = makeObject();
    setProp (q, "version", 1);
    auto unit = makeObject();
    setProp (unit, "name", "");
    setProp (unit, "notes", "");
    setProp (q, "unit", unit);
    setProp (q, "channels", 1);   // 1 or 2; a plugin project fills it from the bus layout unless "channels_set"
    auto rel = makeObject();
    setProp (rel, "fixed_positions_s", juce::Array<juce::var>());
    setProp (rel, "continuous", juce::var());
    setProp (rel, "auto", false);
    setProp (rel, "opto", false);
    setProp (q, "release", rel);
    auto att = makeObject();
    juce::Array<juce::var> ap;
    for (double a : { 0.1, 0.3, 1.0, 3.0, 10.0, 30.0 })
        ap.add (a);
    setProp (att, "positions_ms", ap);
    setProp (att, "continuous", juce::var());
    setProp (q, "attack", att);
    auto ratio = makeObject();
    setProp (ratio, "positions", juce::Array<juce::var>());
    setProp (ratio, "continuous", juce::var());
    setProp (q, "ratio", ratio);
    setProp (q, "modes", juce::Array<juce::var>());
    auto ref = makeObject();
    setProp (ref, "attack_ms", 1);
    setProp (ref, "release", juce::var());   // first release position once there is one
    setProp (ref, "ratio", 4);
    setProp (q, "reference", ref);
    auto opt = makeObject();
    setProp (opt, "attack_sweep", true);
    setProp (opt, "distortion", true);
    setProp (opt, "cross_check", true);
    setProp (opt, "dynamics_on_fixed", false);
    setProp (q, "optional", opt);
    setProp (q, "plan_size", "full");
    setProp (q, "topology", "auto");      // analysis only (auto | feedforward | feedback), not part of the plan signature
    return q;
}

bool Project::open (const juce::File& dir, bool create, juce::String& error)
{
    close();
    const auto pj = dir.getChildFile ("project.json");
    if (pj.existsAsFile())
    {
        const auto v = juce::JSON::parse (pj);
        if (! v.isObject())
        {
            error = "Cannot read " + pj.getFullPathName() + " (not valid JSON).";
            return false;
        }
        data = v;
        existed = true;
    }
    else
    {
        if (! create)
        {
            error = "No project.json in " + dir.getFullPathName();
            return false;
        }
        if (! dir.createDirectory())
        {
            error = "Cannot create " + dir.getFullPathName();
            return false;
        }
        data = makeObject();
        setProp (data, "version", 1);
        setProp (data, "name", dir.getFileName());
        setProp (data, "created", nowIso());
        setProp (data, "source", "hardware");
        setProp (data, "sample_rate", 48000);
        setProp (data, "questionnaire", defaultQuestionnaire());
        setProp (data, "takes", makeObject());
        existed = false;
    }
    if (! data["takes"].isObject())
        setProp (data, "takes", makeObject());
    if (! data["questionnaire"].isObject())
        setProp (data, "questionnaire", defaultQuestionnaire());
    folder = dir;
    opened = true;
    if (! existed && ! save())
    {
        error = "Cannot write " + pj.getFullPathName();
        close();
        return false;
    }
    return true;
}

void Project::close()
{
    opened = false;
    existed = false;
    data = juce::var();
    folder = juce::File();
}

bool Project::save()
{
    if (! opened)
        return false;
    return writeJsonFile (projectFile(), data);
}

void Project::reloadKeys (const juce::StringArray& keys)
{
    if (! opened)
        return;
    const auto v = juce::JSON::parse (projectFile());
    if (! v.isObject())
        return;
    for (auto& k : keys)
        if (v.hasProperty (juce::Identifier (k)))
            setProp (data, k, getProp (v, k));
}

juce::String Project::getString (const juce::String& key, const juce::String& def) const
{
    const auto v = getProp (data, key);
    return v.isVoid() ? def : v.toString();
}

int Project::getInt (const juce::String& key, int def) const
{
    const auto v = getProp (data, key);
    return v.isVoid() ? def : (int) v;
}

void Project::set (const juce::String& key, const juce::var& v)
{
    setProp (data, key, v);
    save();
}

juce::var Project::takeEntry (const juce::String& id)
{
    auto takes = data["takes"];
    if (! takes.isObject())
    {
        takes = makeObject();
        setProp (data, "takes", takes);
    }
    auto e = getProp (takes, id);
    if (! e.isObject())
    {
        e = makeObject();
        setProp (takes, id, e);
    }
    return e;
}

TakeStatus Project::takeStatus (const juce::String& id) const
{
    return takeStatusFromString (getProp (getProp (getProp (data, "takes"), id), "status").toString());
}

juce::String Project::takeMessage (const juce::String& id) const
{
    return getProp (getProp (getProp (data, "takes"), id), "message").toString();
}

void Project::setTakeStatus (const juce::String& id, TakeStatus s, const juce::String& message)
{
    auto e = takeEntry (id);
    setProp (e, "status", toString (s));
    setProp (e, "message", message);
    setProp (e, "updated", nowIso());
    save();
}

bool Project::takeSelected (const juce::String& id, bool planDefault) const
{
    const auto v = getProp (getProp (getProp (data, "takes"), id), "selected");
    return v.isVoid() ? planDefault : (bool) v;
}

void Project::setTakeSelected (const juce::String& id, bool selected)
{
    { auto e = takeEntry (id); setProp (e, "selected", selected); }
    save();
}

juce::var Project::takeField (const juce::String& id, const juce::String& key) const
{
    return getProp (getProp (getProp (data, "takes"), id), key);
}

void Project::setTakeField (const juce::String& id, const juce::String& key, const juce::var& v)
{
    { auto e = takeEntry (id); setProp (e, key, v); }
    save();
}
}
