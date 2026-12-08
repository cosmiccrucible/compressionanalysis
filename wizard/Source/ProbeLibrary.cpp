#include "ProbeLibrary.h"

namespace wizard
{
bool ProbeLibrary::load (const juce::File& dir, juce::String& error)
{
    clear();
    const auto f = dir.getChildFile ("library.json");
    const auto v = juce::JSON::parse (f);
    if (! v.isObject() || ! v["probes"].isObject())
    {
        error = "Cannot read " + f.getFullPathName();
        return false;
    }
    folder = dir;
    rate = (int) v["sample_rate"];
    version = (int) v["library_version"];
    if (rate <= 0)
        rate = dir.getFileName().getIntValue();
    auto resolve = [&dir] (const juce::String& p) -> juce::File
    {
        if (p.isEmpty())
            return {};
        return juce::File::isAbsolutePath (p) ? juce::File (p) : dir.getChildFile (p);
    };
    if (auto* o = v["probes"].getDynamicObject())
        for (auto& nv : o->getProperties())
        {
            ProbeInfo p;
            p.id = nv.name.toString();
            p.wav = resolve (nv.value["wav"].toString());
            p.manifest = resolve (nv.value["manifest"].toString());
            p.durationS = (double) nv.value["duration_s"];
            p.kind = nv.value["kind"].toString();
            p.purpose = nv.value["purpose"].toString();
            probes[p.id] = p;
        }
    return ! probes.empty();
}

const ProbeInfo* ProbeLibrary::find (const juce::String& id) const
{
    auto it = probes.find (id);
    return it == probes.end() ? nullptr : &it->second;
}

bool ProbeLibrary::hasAll (const juce::StringArray& ids) const
{
    for (auto& id : ids)
    {
        const auto* p = find (id);
        if (p == nullptr || ! p->wav.existsAsFile() || ! p->manifest.existsAsFile())
            return false;
    }
    return true;
}

// Mirrors wizard_engine.PROBE_REVISIONS: update both together with kLibraryVersion.
ProbeRevision ProbeLibrary::revisionOf (const juce::String& probeId)
{
    if (probeId == "main" || probeId == "main_long")
        return { 4, "the top steps of the level sweeps clipped at full scale", false };
    if (probeId == "dynamics_generic" || probeId == "dynamics")
        return { 5, "adds the partial-release ladder that tells feedback from feed-forward", true };
    return { 1, "", false };
}

bool ProbeLibrary::isWritable (const juce::File& dir)
{
    if (! dir.createDirectory())
        return false;
    const auto probe = dir.getChildFile (".write_test.tmp");
    const bool ok = probe.replaceWithText ("x");
    probe.deleteFile();
    return ok;
}

juce::File ProbeLibrary::libraryDirFor (int rate, bool& exists)
{
    const auto sub = juce::String ("probes") + juce::File::getSeparatorString() + juce::String (rate);
    const auto exeDir = juce::File::getSpecialLocation (juce::File::currentExecutableFile).getParentDirectory().getChildFile (sub);
    const auto localApp = juce::SystemStats::getEnvironmentVariable ("LOCALAPPDATA", {});
    const auto userBase = localApp.isNotEmpty() ? juce::File (localApp)
                                                : juce::File::getSpecialLocation (juce::File::userApplicationDataDirectory);
    const auto userDir = userBase.getChildFile ("CompLensWizard").getChildFile (sub);
    // A library counts only when it is the version this app expects (the engine's LIBRARY_VERSION).
    auto current = [rate] (const juce::File& dir)
    {
        const auto v = juce::JSON::parse (dir.getChildFile ("library.json"));
        return v.isObject() && (int) v["library_version"] == kLibraryVersion
               && ((int) v["sample_rate"] == rate || (int) v["sample_rate"] == 0);
    };
    if (current (exeDir))
    {
        exists = true;
        return exeDir;
    }
    if (current (userDir))
    {
        exists = true;
        return userDir;
    }
    exists = false;
    return isWritable (exeDir) ? exeDir : userDir;
}
}
