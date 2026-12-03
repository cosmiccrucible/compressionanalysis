// Console smoke test for the wizard's CLAP host. Never opens an audio device.
// Usage: ClapSmoke            run the offline tests
//        ClapSmoke --gui      also open the Pro-C 2 editor in a window for 5 s

#include "ClapHost.h"

#include <juce_audio_basics/juce_audio_basics.h>
#include <juce_gui_basics/juce_gui_basics.h>

#include <cmath>
#include <iostream>

using namespace wizard;

static int failures = 0;

static void check (bool ok, const juce::String& what)
{
    std::cout << (ok ? "  [PASS] " : "  [FAIL] ") << what << std::endl;
    if (! ok)
        ++failures;
}

static void say (const juce::String& s) { std::cout << s << std::endl; }

static const juce::File proC2 ("C:\\Program Files\\Common Files\\CLAP\\FabFilter\\FabFilter Pro-C 2.clap");
static const juce::File byod ("C:\\Program Files\\Common Files\\CLAP\\BYOD.clap");

struct Rms { double in = 0, out = 0; };

// 1 kHz sine at -6 dBFS peak, offline, blockSize chunks. Same signal on every channel.
static Rms render (HostedPlugin& p, double sr, int block, double seconds)
{
    const int nch = juce::jmax (p.getPreparedInputs(), p.getPreparedOutputs());
    const int total = (int) (sr * seconds);
    juce::AudioBuffer<float> buf (nch, block);
    double sumIn = 0, sumOut = 0;
    int64_t count = 0;
    for (int pos = 0; pos < total; pos += block)
    {
        const int n = juce::jmin (block, total - pos);
        buf.setSize (nch, n, false, false, true);
        for (int i = 0; i < n; ++i)
        {
            const float s = (float) (0.5 * std::sin (juce::MathConstants<double>::twoPi * 1000.0 * (pos + i) / sr));
            for (int c = 0; c < nch; ++c)
                buf.setSample (c, i, s);
        }
        for (int i = 0; i < n; ++i)
            sumIn += (double) buf.getSample (0, i) * buf.getSample (0, i);
        p.process (buf);
        for (int i = 0; i < n; ++i)
            sumOut += (double) buf.getSample (0, i) * buf.getSample (0, i);
        count += n;
    }
    return { std::sqrt (sumIn / (double) count), std::sqrt (sumOut / (double) count) };
}

static juce::String db (double rms) { return juce::String (20.0 * std::log10 (juce::jmax (rms, 1.0e-9)), 2) + " dB"; }

static std::unique_ptr<HostedPlugin> load (const juce::File& f)
{
    juce::String err;
    auto p = loadClapPlugin (f.getFullPathName(), {}, err);
    if (p == nullptr)
        say ("  load error: " + err);
    return p;
}

static int findParam (const std::vector<HostedParam>& ps, const juce::String& needle)
{
    for (auto& hp : ps)
        if (hp.name.containsIgnoreCase (needle) && hp.numSteps == 0)
            return hp.index;
    return -1;
}

static void testPlugin (const juce::File& file, const juce::String& thresholdName)
{
    say ("\n=== " + file.getFileName() + " ===");
    const double sr = 48000.0;
    const int block = 512;

    auto p = load (file);
    check (p != nullptr, "load first plugin");
    if (p == nullptr)
        return;

    auto e = p->getEntry();
    say ("entry: " + e.name + " | " + e.vendor + " | " + e.version + " | " + e.identifier);
    say ("default ins/outs: " + juce::String (p->getDefaultNumInputs()) + "/" + juce::String (p->getDefaultNumOutputs()));

    auto params = p->getParameters();
    say ("params: " + juce::String ((int) params.size()));
    for (auto& hp : params)
        say ("  [" + juce::String (hp.index) + "] id=" + hp.id + " '" + hp.name + "' steps=" + juce::String (hp.numSteps)
            + (hp.isBypass ? " BYPASS" : "") + (hp.automatable ? "" : " (not automatable)")
            + " text=" + p->getParamText (hp.index, p->getParamNormalized (hp.index)));

    juce::String err;
    check (p->prepare (sr, block, err), "prepare 48k/512 " + err);
    say ("prepared ins/outs: " + juce::String (p->getPreparedInputs()) + "/" + juce::String (p->getPreparedOutputs())
         + " latency=" + juce::String (p->getLatencySamples()));
    auto base = render (*p, sr, block, 5.0);
    say ("baseline (defaults) in " + db (base.in) + "  out " + db (base.out));
    check (base.out > 1.0e-4, "output is not silent");
    p->release();
    p->release();   // safe twice
    p.reset();

    const int ti = findParam (params, thresholdName);
    say ("threshold param index: " + juce::String (ti));
    if (ti >= 0)
    {
        // (a) set before prepare: params->flush path
        {
            auto q = load (file);
            q->setParamNormalized (ti, 0.0f);
            say ("  after set(min) before prepare: norm=" + juce::String (q->getParamNormalized (ti), 4)
                 + " text=" + q->getParamText (ti, q->getParamNormalized (ti)));
            check (q->getParamNormalized (ti) < 0.001f, "read back min immediately (before prepare)");
            check (q->prepare (sr, block, err), "prepare " + err);
            auto r = render (*q, sr, block, 5.0);
            say ("  before-prepare path: out " + db (r.out) + " (baseline " + db (base.out) + ")");
            check (r.out < base.out * 0.9, "flush path: output lower than baseline");
        }
        // (b) set after prepare: event path
        {
            auto q = load (file);
            check (q->prepare (sr, block, err), "prepare " + err);
            q->setParamNormalized (ti, 0.0f);
            say ("  after set(min) after prepare: norm=" + juce::String (q->getParamNormalized (ti), 4)
                 + " text=" + q->getParamText (ti, q->getParamNormalized (ti)));
            check (q->getParamNormalized (ti) < 0.001f, "read back min immediately (after prepare)");
            auto r = render (*q, sr, block, 5.0);
            say ("  after-prepare path: out " + db (r.out) + " (baseline " + db (base.out) + ")");
            check (r.out < base.out * 0.9, "event path: output lower than baseline");
            say ("  read back after process: norm=" + juce::String (q->getParamNormalized (ti), 4));
        }
    }
    else
    {
        say ("  (no '" + thresholdName + "' parameter: compression checks skipped)");
    }

    // State round trip
    {
        auto q = load (file);
        int pi = ti >= 0 ? ti : -1;
        if (pi < 0)
            for (auto& hp : params)
                if (hp.numSteps == 0 && ! hp.isBypass && hp.automatable) { pi = hp.index; break; }
        check (pi >= 0, "found a parameter for the state test");
        if (pi >= 0)
        {
            q->setParamNormalized (pi, 0.25f);
            auto saved = q->getState();
            say ("state size: " + juce::String ((int) saved.getSize()) + " bytes");
            check (saved.getSize() > 0, "getState returns data");
            const float atSave = q->getParamNormalized (pi);
            q->setParamNormalized (pi, 0.9f);
            const float changed = q->getParamNormalized (pi);
            check (q->setState (saved), "setState ok");
            const float restored = q->getParamNormalized (pi);
            say ("  param " + juce::String (pi) + ": saved " + juce::String (atSave, 4) + " changed " + juce::String (changed, 4)
                 + " restored " + juce::String (restored, 4));
            check (std::abs (restored - atSave) < 0.01f && std::abs (changed - atSave) > 0.1f, "parameter restored by setState (same instance, no extra waiting)");

            // Fresh instance restore
            auto fresh = load (file);
            const float freshDefault = fresh->getParamNormalized (pi);
            check (fresh->setState (saved), "fresh instance setState ok");
            const float freshRestored = fresh->getParamNormalized (pi);
            say ("  fresh instance: default " + juce::String (freshDefault, 4) + " restored " + juce::String (freshRestored, 4));
            check (std::abs (freshRestored - atSave) < 0.01f, "parameter restored on a fresh instance");
        }
    }

    // release / reload / render / destroy
    {
        auto q = load (file);
        check (q->prepare (sr, block, err), "prepare " + err);
        auto r1 = render (*q, sr, block, 1.0);
        q->release();
        check (q->prepare (sr, block, err), "re-prepare after release " + err);
        auto r2 = render (*q, sr, block, 1.0);
        say ("  render, release, re-prepare, render: " + db (r1.out) + " / " + db (r2.out));
        q.reset();
        auto q2 = load (file);
        check (q2 != nullptr && q2->prepare (sr, block, err), "reload after destroy + prepare");
        if (q2 != nullptr)
        {
            auto r3 = render (*q2, sr, block, 1.0);
            say ("  reloaded render: out " + db (r3.out));
            check (r3.out > 1.0e-4, "reloaded plugin renders");
        }
    }
    check (true, "destroyed cleanly");
}

class GuiWindow : public juce::DocumentWindow
{
public:
    GuiWindow() : DocumentWindow ("ClapSmoke editor", juce::Colours::darkgrey, DocumentWindow::closeButton) {}
    void closeButtonPressed() override {}
};

static void runGui()
{
    say ("\n=== --gui: Pro-C 2 editor for 5 s ===");
    auto p = load (proC2);
    if (p == nullptr)
    {
        ++failures;
        return;
    }
    juce::String err;
    p->prepare (48000.0, 512, err);
    {
        auto ed = p->createEditorComponent();
        check (ed != nullptr, "createEditorComponent");
        if (ed == nullptr)
            return;
        say ("editor class: " + juce::String (typeid (*ed).name()));
        say ("editor size: " + juce::String (ed->getWidth()) + " x " + juce::String (ed->getHeight()));
        check (ed->getWidth() > 0 && ed->getHeight() > 0, "editor has non-zero size");

        auto* edRaw = ed.get();
        GuiWindow win;
        win.setUsingNativeTitleBar (true);
        win.setContentOwned (ed.release(), true);
        win.setResizable (false, false);
        win.centreWithSize (win.getWidth(), win.getHeight());
        win.setVisible (true);
        say ("window content size: " + juce::String (edRaw->getWidth()) + " x " + juce::String (edRaw->getHeight())
             + ", window " + juce::String (win.getWidth()) + " x " + juce::String (win.getHeight()));
        juce::MessageManager::getInstance()->runDispatchLoopUntil (3000);
        say ("after 3 s: editor size " + juce::String (edRaw->getWidth()) + " x " + juce::String (edRaw->getHeight())
             + ", showing=" + juce::String ((int) edRaw->isShowing()) + ", peer=" + juce::String ((int) (edRaw->getPeer() != nullptr)));
        // exercise a parameter edit through the host while the GUI is open
        p->setParamNormalized (0, p->getParamNormalized (0));
        juce::MessageManager::getInstance()->runDispatchLoopUntil (2000);
        say ("closing window");
    }   // window + editor destroyed before the plugin
    p->release();
    p.reset();
    check (true, "gui closed, plugin destroyed without crash");
}

int main (int argc, char** argv)
{
    juce::ScopedJuceInitialiser_GUI juceInit;

    bool gui = false, probe = false;
    for (int i = 1; i < argc; ++i)
        if (juce::String (argv[i]) == "--gui")
            gui = true;
        else if (juce::String (argv[i]) == "--probe")
            probe = true;

    say ("=== scan default CLAP folders ===");
    int total = 0;
    for (auto& folder : defaultClapFolders())
    {
        say ("folder: " + folder.getFullPathName() + (folder.isDirectory() ? "" : "  (missing)"));
        for (auto& f : folder.findChildFiles (juce::File::findFiles, true, "*.clap"))
        {
            juce::String err;
            auto entries = scanClapFile (f, err);
            if (entries.empty())
                say ("  " + f.getFileName() + ": NO ENTRIES " + err);
            for (auto& e : entries)
            {
                say ("  " + f.getFileName() + " -> " + e.format + " | " + e.name + " | " + e.vendor + " | "
                     + e.version + " | " + e.identifier);
                ++total;
            }
        }
    }
    check (total > 0, "scan found plugins (" + juce::String (total) + ")");

    if (probe)
    {
        juce::String err;
        for (int mode = 0; mode < 2; ++mode)
        {
            auto a = load (byod);
            if (mode == 1) { a->prepare (48000.0, 512, err); }
            a->setParamNormalized (6, 0.25f);
            if (mode == 1) render (*a, 48000.0, 512, 0.2);
            juce::MessageManager::getInstance()->runDispatchLoopUntil (400);
            auto st = a->getState();
            auto b = load (byod);
            b->setState (st);
            say ("probe mode " + juce::String (mode) + ": src " + juce::String (a->getParamNormalized (6), 4)
                 + " fresh-instance-after-setState " + juce::String (b->getParamNormalized (6), 4)
                 + " (default " + juce::String (load (byod)->getParamNormalized (6), 4) + ")");
        }
    }
    else if (gui)
        runGui();
    else
    {
        testPlugin (proC2, "threshold");
        testPlugin (byod, "threshold");
    }

    say ("\nfailures: " + juce::String (failures));
    return failures == 0 ? 0 : 1;
}
