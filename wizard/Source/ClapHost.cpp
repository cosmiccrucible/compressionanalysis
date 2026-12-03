#include "ClapHost.h"

#include <juce_gui_extra/juce_gui_extra.h>

#include <clap/clap.h>

#include <atomic>
#include <cstring>
#include <map>
#include <mutex>

#if JUCE_WINDOWS
 #ifndef NOMINMAX
  #define NOMINMAX 1
 #endif
 #ifndef WIN32_LEAN_AND_MEAN
  #define WIN32_LEAN_AND_MEAN 1
 #endif
 #include <windows.h>
#endif

namespace wizard
{
namespace
{

//==============================================================================
// Shared DLL handle, one per file, kept loaded while any instance lives.
//==============================================================================
class ClapLib
{
public:
    static std::shared_ptr<ClapLib> acquire (const juce::String& path, juce::String& err)
    {
        static std::mutex m;
        static std::map<juce::String, std::weak_ptr<ClapLib>> cache;
        std::lock_guard<std::mutex> lock (m);

        const auto key = juce::File (path).getFullPathName().toLowerCase();
        if (auto existing = cache[key].lock())
            return existing;

        std::shared_ptr<ClapLib> lib (new ClapLib());
        if (! lib->open (path, err))
            return nullptr;

        cache[key] = lib;
        return lib;
    }

    ~ClapLib()
    {
        if (initialised && entry != nullptr)
            entry->deinit();
        factory = nullptr;
        unload();
    }

    const clap_plugin_entry_t* entry = nullptr;
    const clap_plugin_factory_t* factory = nullptr;

#if JUCE_WINDOWS
    HMODULE nativeModule() const noexcept { return module; }
#endif

private:
    ClapLib() = default;

    bool open (const juce::String& path, juce::String& err)
    {
        const juce::File f (path);
        if (! f.existsAsFile())
        {
            err = "CLAP file not found: " + path;
            return false;
        }

        const void* sym = nullptr;
#if JUCE_WINDOWS
        module = LoadLibraryExW (f.getFullPathName().toWideCharPointer(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (module == nullptr)
        {
            err = "LoadLibrary failed (error " + juce::String ((int) GetLastError()) + "): " + path;
            return false;
        }
        sym = reinterpret_cast<const void*> (GetProcAddress (module, "clap_entry"));
#else
        if (! dll.open (f.getFullPathName()))
        {
            err = "Cannot load " + path;
            return false;
        }
        sym = dll.getFunction ("clap_entry");
#endif
        if (sym == nullptr)
        {
            err = "No clap_entry symbol in " + path;
            unload();
            return false;
        }

        entry = static_cast<const clap_plugin_entry_t*> (sym);
        if (! clap_version_is_compatible (entry->clap_version))
        {
            err = "Incompatible CLAP version in " + path;
            entry = nullptr;
            unload();
            return false;
        }

        if (! entry->init (f.getFullPathName().toUTF8()))
        {
            err = "clap_entry.init failed for " + path;
            entry = nullptr;
            unload();
            return false;
        }
        initialised = true;

        factory = static_cast<const clap_plugin_factory_t*> (entry->get_factory (CLAP_PLUGIN_FACTORY_ID));
        if (factory == nullptr)
        {
            err = "No plugin factory in " + path;
            entry->deinit();
            initialised = false;
            entry = nullptr;
            unload();
            return false;
        }
        return true;
    }

    void unload()
    {
#if JUCE_WINDOWS
        if (module != nullptr)
            FreeLibrary (module);
        module = nullptr;
#else
        dll.close();
#endif
    }

    bool initialised = false;
#if JUCE_WINDOWS
    HMODULE module = nullptr;
#else
    juce::DynamicLibrary dll;
#endif
};

//==============================================================================
class ClapGuiEditor;
class ClapPlugin;

// State shared between the plugin object and host callbacks (which can outlive it
// for a moment through queued callAsync lambdas, hence the liveness flag).
struct HostShared : public std::enable_shared_from_this<HostShared>
{
    clap_host_t host {};
    std::atomic<bool> alive { true };
    std::atomic<bool> inProcess { false };
    const clap_plugin_t* plugin = nullptr;
    ClapPlugin* owner = nullptr;
    ClapGuiEditor* editor = nullptr;
    std::atomic<bool> stateDirty { false };
    std::atomic<bool> latencyChanged { false };
    std::atomic<bool> restartRequested { false };
    std::atomic<bool> callbackPending { false };   // plugin called request_callback, on_main_thread not yet run
};

//==============================================================================
// Editor hosting the plugin GUI through the CLAP gui extension.
//==============================================================================
class ClapGuiEditor : public juce::Component
{
public:
    ClapGuiEditor (std::shared_ptr<HostShared> s, const clap_plugin_t* p, const clap_plugin_gui_t* g)
        : shared (std::move (s)), plugin (p), gui (g)
    {
        if (! tryEmbedded())
            tryFloating();
        if (created)
            shared->editor = this;
    }

    ~ClapGuiEditor() override
    {
        shutdown();
        if (shared->editor == this)
            shared->editor = nullptr;
    }

    bool isOk() const noexcept { return created; }
    bool isEmbedded() const noexcept { return ! floating; }

    // Safe to call more than once; also called by the plugin before it is destroyed.
    void shutdown()
    {
        if (created)
        {
            if (floating)
                gui->hide (plugin);
            gui->destroy (plugin);
            created = false;
        }
#if JUCE_WINDOWS
        hwndComp.setHWND (nullptr);   // destroys the container window
#endif
    }

    // Plugin asked for a new size (physical pixels). Returns true if we accept.
    bool requestResize (uint32_t w, uint32_t h)
    {
        if (! created || floating)
            return false;
        const juce::ScopedValueSetter<bool> guard (inPluginResize, true);
        pluginW = w;
        pluginH = h;
        const auto s = getScale();
        setSize (juce::jmax (1, (int) std::ceil ((double) w / s)),
                 juce::jmax (1, (int) std::ceil ((double) h / s)));
        return true;   // no set_size echo: the plugin already sized itself
    }

    void onClosed (bool wasDestroyed)
    {
        if (wasDestroyed && created)
        {
            gui->destroy (plugin);   // spec: host must call destroy() to acknowledge
            created = false;         // shutdown() is then a no-op
        }
        if (floating)
        {
            floatingShown = false;
            updateFloatingUi();
        }
    }

    void requestShow()
    {
        if (created && floating)
        {
            gui->show (plugin);
            floatingShown = true;
            updateFloatingUi();
        }
    }

    void requestHide()
    {
        if (created && floating)
        {
            gui->hide (plugin);
            floatingShown = false;
            updateFloatingUi();
        }
    }

    void resized() override
    {
        if (floating)
        {
            auto r = getLocalBounds().reduced (8);
            info.setBounds (r.removeFromTop (r.getHeight() / 2));
            showButton.setBounds (r.withSizeKeepingCentre (juce::jmin (r.getWidth(), 140), 26));
            return;
        }
#if JUCE_WINDOWS
        hwndComp.setBounds (getLocalBounds());
#endif
        if (created && ! inPluginResize && canResize)
        {
            const auto s = getScale();
            uint32_t w = (uint32_t) juce::jmax (1, juce::roundToInt (getWidth() * s));
            uint32_t h = (uint32_t) juce::jmax (1, juce::roundToInt (getHeight() * s));
            if (gui->adjust_size != nullptr)
                gui->adjust_size (plugin, &w, &h);
            if (w != pluginW || h != pluginH)
            {
                pluginW = w;
                pluginH = h;
                gui->set_size (plugin, w, h);
            }
        }
    }

    void parentHierarchyChanged() override
    {
        if (floating && created && ! floatingEverShown && getPeer() != nullptr)
        {
            floatingEverShown = true;
#if JUCE_WINDOWS
            if (gui->set_transient != nullptr)
            {
                clap_window_t w {};
                w.api = CLAP_WINDOW_API_WIN32;
                w.win32 = getPeer()->getNativeHandle();
                gui->set_transient (plugin, &w);
            }
#endif
            if (gui->suggest_title != nullptr)
                gui->suggest_title (plugin, "Plugin editor");
            requestShow();
        }
    }

private:
    double getScale() const
    {
        if (auto* p = getPeer())
            return p->getPlatformScaleFactor();
        return displayScale();
    }

    static double displayScale()
    {
        if (auto* d = juce::Desktop::getInstance().getDisplays().getPrimaryDisplay())
            return d->scale > 0.0 ? d->scale : 1.0;
        return 1.0;
    }

    bool tryEmbedded()
    {
#if JUCE_WINDOWS
        if (gui->is_api_supported == nullptr || gui->create == nullptr || gui->set_parent == nullptr
            || gui->get_size == nullptr || gui->show == nullptr || gui->destroy == nullptr)
            return false;
        if (! gui->is_api_supported (plugin, CLAP_WINDOW_API_WIN32, false))
            return false;
        if (! gui->create (plugin, CLAP_WINDOW_API_WIN32, false))
            return false;

        const double scale = displayScale();
        if (gui->set_scale != nullptr)
            gui->set_scale (plugin, scale);

        uint32_t w = 0, h = 0;
        if (! gui->get_size (plugin, &w, &h) || w == 0 || h == 0)
        {
            gui->destroy (plugin);
            return false;
        }

        HWND container = createContainer ((int) w, (int) h);
        if (container == nullptr)
        {
            gui->destroy (plugin);
            return false;
        }

        clap_window_t win {};
        win.api = CLAP_WINDOW_API_WIN32;
        win.win32 = container;
        if (! gui->set_parent (plugin, &win))
        {
            gui->destroy (plugin);
            DestroyWindow (container);
            return false;
        }

        // The plugin may have changed its size after being parented.
        uint32_t w2 = 0, h2 = 0;
        if (gui->get_size (plugin, &w2, &h2) && w2 > 0 && h2 > 0)
        {
            w = w2;
            h = h2;
        }

        created = true;
        floating = false;
        pluginW = w;
        pluginH = h;
        canResize = gui->can_resize != nullptr && gui->can_resize (plugin);

        hwndComp.setHWND (container);
        addAndMakeVisible (hwndComp);
        {
            const juce::ScopedValueSetter<bool> guard (inPluginResize, true);
            setSize (juce::jmax (1, (int) std::ceil ((double) w / scale)),
                     juce::jmax (1, (int) std::ceil ((double) h / scale)));
        }
        gui->show (plugin);
        return true;
#else
        return false;
#endif
    }

    bool tryFloating()
    {
        if (gui->is_api_supported == nullptr || gui->create == nullptr || gui->show == nullptr)
            return false;

        const char* api = CLAP_WINDOW_API_WIN32;
        bool fl = true;
        if (gui->get_preferred_api != nullptr)
        {
            const char* a = nullptr;
            if (gui->get_preferred_api (plugin, &a, &fl) && a != nullptr)
                api = a;
        }
        if (! gui->is_api_supported (plugin, api, true))
            return false;
        if (! gui->create (plugin, api, true))
            return false;

        created = true;
        floating = true;

        info.setJustificationType (juce::Justification::centred);
        addAndMakeVisible (info);
        showButton.setButtonText ("Show editor");
        showButton.onClick = [this] { requestShow(); };
        addAndMakeVisible (showButton);
        updateFloatingUi();
        setSize (360, 90);
        return true;
    }

    void updateFloatingUi()
    {
        info.setText (floatingShown ? "The plugin editor is open in its own window."
                                    : "The plugin editor window is closed.",
                      juce::dontSendNotification);
        showButton.setEnabled (! floatingShown);
    }

#if JUCE_WINDOWS
    static LRESULT CALLBACK containerProc (HWND h, UINT m, WPARAM w, LPARAM l)
    {
        return DefWindowProcW (h, m, w, l);
    }

    static HWND createContainer (int w, int h)
    {
        static const wchar_t* className = L"CompLensClapHostContainer";
        static bool registered = false;
        HINSTANCE inst = GetModuleHandleW (nullptr);
        if (! registered)
        {
            WNDCLASSEXW wc {};
            wc.cbSize = sizeof (wc);
            wc.lpfnWndProc = containerProc;
            wc.hInstance = inst;
            wc.lpszClassName = className;
            wc.hCursor = LoadCursorW (nullptr, MAKEINTRESOURCEW (32512));
            RegisterClassExW (&wc);
            registered = true;
        }
        return CreateWindowExW (0, className, L"", WS_POPUP | WS_CLIPCHILDREN | WS_CLIPSIBLINGS,
                                0, 0, w, h, nullptr, nullptr, inst, nullptr);
    }

    juce::HWNDComponent hwndComp;
#endif

    std::shared_ptr<HostShared> shared;
    const clap_plugin_t* plugin;
    const clap_plugin_gui_t* gui;

    bool created = false;
    bool floating = false;
    bool floatingShown = false;
    bool floatingEverShown = false;
    bool canResize = false;
    bool inPluginResize = false;
    uint32_t pluginW = 0, pluginH = 0;

    juce::Label info;
    juce::TextButton showButton;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ClapGuiEditor)
};

//==============================================================================
// Host callbacks
//==============================================================================
HostShared* sharedOf (const clap_host_t* h) { return h != nullptr ? static_cast<HostShared*> (h->host_data) : nullptr; }

void runOnMain (const clap_host_t* h, std::function<void (HostShared&)> fn)
{
    auto* raw = sharedOf (h);
    if (raw == nullptr)
        return;
    std::weak_ptr<HostShared> weak = raw->weak_from_this();
    juce::MessageManager::callAsync ([weak, fn = std::move (fn)]
    {
        if (auto s = weak.lock())
            if (s->alive.load())
                fn (*s);
    });
}

void CLAP_ABI hostRequestRestart (const clap_host_t* h)
{
    if (auto* s = sharedOf (h))
        s->restartRequested = true;   // offline host: the plugin is re-activated on the next prepare()
}

void CLAP_ABI hostRequestProcess (const clap_host_t*) {}

void CLAP_ABI hostRequestCallback (const clap_host_t* h)
{
    if (auto* sh = sharedOf (h))
        sh->callbackPending = true;
    runOnMain (h, [] (HostShared& s)
    {
        if (s.callbackPending.exchange (false) && s.plugin != nullptr && s.plugin->on_main_thread != nullptr)
            s.plugin->on_main_thread (s.plugin);
    });
}

void CLAP_ABI hostLog (const clap_host_t*, clap_log_severity severity, const char* msg)
{
    juce::ignoreUnused (severity, msg);
    DBG ("[clap " << (int) severity << "] " << juce::String::fromUTF8 (msg != nullptr ? msg : ""));
}

const clap_host_log_t hostLogExt { hostLog };

void CLAP_ABI hostParamsRescan (const clap_host_t*, clap_param_rescan_flags) {}   // values are always read live
void CLAP_ABI hostParamsClear (const clap_host_t*, clap_id, clap_param_clear_flags) {}
void flushIfIdle (HostShared& s);   // defined after ClapPlugin
void CLAP_ABI hostParamsRequestFlush (const clap_host_t* h)
{
    runOnMain (h, [] (HostShared& s) { flushIfIdle (s); });
}
const clap_host_params_t hostParamsExt { hostParamsRescan, hostParamsClear, hostParamsRequestFlush };

void CLAP_ABI hostStateMarkDirty (const clap_host_t* h)
{
    if (auto* s = sharedOf (h))
        s->stateDirty = true;
}
const clap_host_state_t hostStateExt { hostStateMarkDirty };

void CLAP_ABI hostLatencyChanged (const clap_host_t* h)
{
    if (auto* s = sharedOf (h))
        s->latencyChanged = true;
}
const clap_host_latency_t hostLatencyExt { hostLatencyChanged };

bool CLAP_ABI hostIsMainThread (const clap_host_t* h)
{
    auto* s = sharedOf (h);
    if (s != nullptr && s->inProcess.load())
        return false;   // while inside process() this thread plays the audio thread
    auto* mm = juce::MessageManager::getInstanceWithoutCreating();
    return mm != nullptr && mm->isThisTheMessageThread();
}

bool CLAP_ABI hostIsAudioThread (const clap_host_t* h)
{
    auto* s = sharedOf (h);
    auto* mm = juce::MessageManager::getInstanceWithoutCreating();
    return s != nullptr && s->inProcess.load() && mm != nullptr && mm->isThisTheMessageThread();
}
const clap_host_thread_check_t hostThreadCheckExt { hostIsMainThread, hostIsAudioThread };

void CLAP_ABI hostGuiResizeHintsChanged (const clap_host_t*) {}

bool CLAP_ABI hostGuiRequestResize (const clap_host_t* h, uint32_t w, uint32_t hh)
{
    // [thread-safe] in the spec: off the message thread, defer to it.
    auto* mm = juce::MessageManager::getInstanceWithoutCreating();
    if (mm == nullptr || ! mm->isThisTheMessageThread())
    {
        runOnMain (h, [w, hh] (HostShared& sh) { if (sh.editor != nullptr) sh.editor->requestResize (w, hh); });
        return true;
    }
    auto* s = sharedOf (h);
    if (s == nullptr || s->editor == nullptr)
        return false;
    return s->editor->requestResize (w, hh);
}

bool CLAP_ABI hostGuiRequestShow (const clap_host_t* h)
{
    runOnMain (h, [] (HostShared& s) { if (s.editor != nullptr) s.editor->requestShow(); });
    return true;
}

bool CLAP_ABI hostGuiRequestHide (const clap_host_t* h)
{
    runOnMain (h, [] (HostShared& s) { if (s.editor != nullptr) s.editor->requestHide(); });
    return true;
}

void CLAP_ABI hostGuiClosed (const clap_host_t* h, bool wasDestroyed)
{
    runOnMain (h, [wasDestroyed] (HostShared& sh) { if (sh.editor != nullptr) sh.editor->onClosed (wasDestroyed); });
}
const clap_host_gui_t hostGuiExt { hostGuiResizeHintsChanged, hostGuiRequestResize, hostGuiRequestShow,
                                   hostGuiRequestHide, hostGuiClosed };

bool CLAP_ABI hostAudioPortsRescanFlagSupported (const clap_host_t*, uint32_t) { return false; }
void CLAP_ABI hostAudioPortsRescan (const clap_host_t*, uint32_t) {}
const clap_host_audio_ports_t hostAudioPortsExt { hostAudioPortsRescanFlagSupported, hostAudioPortsRescan };

const void* CLAP_ABI hostGetExtension (const clap_host_t*, const char* id)
{
    if (id == nullptr)
        return nullptr;
    if (! std::strcmp (id, CLAP_EXT_LOG))            return &hostLogExt;
    if (! std::strcmp (id, CLAP_EXT_PARAMS))         return &hostParamsExt;
    if (! std::strcmp (id, CLAP_EXT_STATE))          return &hostStateExt;
    if (! std::strcmp (id, CLAP_EXT_LATENCY))        return &hostLatencyExt;
    if (! std::strcmp (id, CLAP_EXT_THREAD_CHECK))   return &hostThreadCheckExt;
    if (! std::strcmp (id, CLAP_EXT_GUI))            return &hostGuiExt;
    if (! std::strcmp (id, CLAP_EXT_AUDIO_PORTS))    return &hostAudioPortsExt;
    return nullptr;
}

//==============================================================================
// Simple generic parameter editor (used when the plugin has no GUI extension)
//==============================================================================
class GenericParamEditor : public juce::Component
{
public:
    explicit GenericParamEditor (HostedPlugin& p) : plugin (p)
    {
        params = plugin.getParameters();
        addAndMakeVisible (viewport);
        viewport.setViewedComponent (&content, false);

        int y = 4;
        for (auto& hp : params)
        {
            if (! hp.automatable)   // hidden / read-only parameters stay out of the generic editor
                continue;
            auto row = std::make_unique<Row>();
            row->index = hp.index;
            row->name.setText (hp.name, juce::dontSendNotification);
            row->slider.setSliderStyle (juce::Slider::LinearHorizontal);
            row->slider.setTextBoxStyle (juce::Slider::NoTextBox, true, 0, 0);
            row->slider.setRange (0.0, 1.0, hp.numSteps > 1 ? 1.0 / (hp.numSteps - 1) : 0.0);
            row->slider.setValue (plugin.getParamNormalized (hp.index), juce::dontSendNotification);
            row->text.setText (plugin.getParamText (hp.index, (float) row->slider.getValue()), juce::dontSendNotification);
            auto* r = row.get();
            row->slider.onValueChange = [this, r]
            {
                plugin.setParamNormalized (r->index, (float) r->slider.getValue());
                r->text.setText (plugin.getParamText (r->index, plugin.getParamNormalized (r->index)),
                                 juce::dontSendNotification);
            };
            content.addAndMakeVisible (row->name);
            content.addAndMakeVisible (row->slider);
            content.addAndMakeVisible (row->text);
            row->setBoundsFor (y, 480);
            y += rowHeight;
            rows.push_back (std::move (row));
        }
        content.setSize (480, y + 4);
        setSize (500, juce::jlimit (60, 600, y + 8));
    }

    void resized() override
    {
        viewport.setBounds (getLocalBounds());
        content.setSize (juce::jmax (300, viewport.getMaximumVisibleWidth()), content.getHeight());
        int y = 4;
        for (auto& r : rows)
        {
            r->setBoundsFor (y, content.getWidth());
            y += rowHeight;
        }
    }

private:
    static constexpr int rowHeight = 26;

    struct Row
    {
        int index = 0;
        juce::Label name, text;
        juce::Slider slider;
        void setBoundsFor (int y, int width)
        {
            name.setBounds (4, y, width * 3 / 10, rowHeight - 2);
            slider.setBounds (width * 3 / 10 + 8, y, width * 4 / 10 - 8, rowHeight - 2);
            text.setBounds (width * 7 / 10 + 4, y, width * 3 / 10 - 8, rowHeight - 2);
        }
    };

    HostedPlugin& plugin;
    std::vector<HostedParam> params;
    juce::Viewport viewport;
    juce::Component content;
    std::vector<std::unique_ptr<Row>> rows;
};

//==============================================================================
// The hosted plugin
//==============================================================================
class ClapPlugin : public HostedPlugin
{
public:
    ClapPlugin (std::shared_ptr<ClapLib> l, const PluginEntry& e)
        : lib (std::move (l)), entry (e)
    {
        shared = std::make_shared<HostShared>();
        shared->owner = this;
        auto& h = shared->host;
        h.clap_version = CLAP_VERSION;
        h.host_data = shared.get();
        h.name = "CompLensWizard";
        h.vendor = "CompLens";
        h.url = "";
        h.version = "0.1.0";
        h.get_extension = hostGetExtension;
        h.request_restart = hostRequestRestart;
        h.request_process = hostRequestProcess;
        h.request_callback = hostRequestCallback;
    }

    ~ClapPlugin() override
    {
        release();
        if (shared->editor != nullptr)
            shared->editor->shutdown();   // the editor must be gone before the plugin
        if (plugin != nullptr)
            plugin->destroy (plugin);
        plugin = nullptr;
        shared->plugin = nullptr;
        shared->alive = false;
        shared->owner = nullptr;
        // lib (declared first) is released last: entry deinit + FreeLibrary after destroy.
    }

    bool create (juce::String& err)
    {
        const auto id = entry.identifier.fromFirstOccurrenceOf ("CLAP-", false, false);
        plugin = lib->factory->create_plugin (lib->factory, &shared->host, id.toRawUTF8());
        if (plugin == nullptr)
        {
            err = "create_plugin failed for " + id;
            return false;
        }
        shared->plugin = plugin;
        if (! plugin->init (plugin))
        {
            err = "plugin init failed for " + id;
            plugin->destroy (plugin);
            plugin = nullptr;
            shared->plugin = nullptr;
            return false;
        }

        extParams = static_cast<const clap_plugin_params_t*> (plugin->get_extension (plugin, CLAP_EXT_PARAMS));
        extState = static_cast<const clap_plugin_state_t*> (plugin->get_extension (plugin, CLAP_EXT_STATE));
        extLatency = static_cast<const clap_plugin_latency_t*> (plugin->get_extension (plugin, CLAP_EXT_LATENCY));
        extPorts = static_cast<const clap_plugin_audio_ports_t*> (plugin->get_extension (plugin, CLAP_EXT_AUDIO_PORTS));
        extGui = static_cast<const clap_plugin_gui_t*> (plugin->get_extension (plugin, CLAP_EXT_GUI));

        readPorts();
        readParams();
        return true;
    }

    PluginEntry getEntry() const override { return entry; }
    int getDefaultNumInputs() const override { return defaultIns; }
    int getDefaultNumOutputs() const override { return defaultOuts; }

    int getLatencySamples() const override
    {
        if (active && extLatency != nullptr && extLatency->get != nullptr)
            return (int) extLatency->get (plugin);
        return latency;
    }

    //==========================================================================
    bool prepare (double sampleRate, int maxBlockSize, juce::String& err) override
    {
        release();
        if (plugin == nullptr)
        {
            err = "plugin not created";
            return false;
        }
        if (extPorts == nullptr || mainIn < 0 || mainOut < 0)
        {
            err = "plugin has no main audio input/output port";
            return false;
        }
        const int inCh = (int) inPorts[(size_t) mainIn].channel_count;
        const int outCh = (int) outPorts[(size_t) mainOut].channel_count;
        if (inCh < 1 || inCh > 2 || outCh < 1 || outCh > 2)
        {
            err = "unsupported main port layout (" + juce::String (inCh) + " in / " + juce::String (outCh)
                  + " out); only mono or stereo main ports are supported";
            return false;
        }
        if (sampleRate <= 0.0 || maxBlockSize < 1)
        {
            err = "invalid sample rate or block size";
            return false;
        }

        preparedIns = inCh;      // mono if the port is mono, else the 2 channels of a stereo port
        preparedOuts = outCh;
        maxBlock = maxBlockSize;

        // Scratch buffers: one channel range per port, main port first channel offsets recorded.
        int inTotal = 0, outTotal = 0;
        for (auto& p : inPorts)  inTotal += (int) p.channel_count;
        for (auto& p : outPorts) outTotal += (int) p.channel_count;
        inScratch.setSize (juce::jmax (1, inTotal), maxBlock);
        outScratch.setSize (juce::jmax (1, outTotal), maxBlock);
        inScratch.clear();
        outScratch.clear();

        inBufs.assign (inPorts.size(), {});
        outBufs.assign (outPorts.size(), {});
        inPtrs.assign ((size_t) juce::jmax (1, inTotal), nullptr);
        outPtrs.assign ((size_t) juce::jmax (1, outTotal), nullptr);
        int off = 0;
        mainInOffset = mainOutOffset = 0;
        for (size_t i = 0; i < inPorts.size(); ++i)
        {
            if ((int) i == mainIn)
                mainInOffset = off;
            for (uint32_t c = 0; c < inPorts[i].channel_count; ++c)
                inPtrs[(size_t) off + c] = inScratch.getWritePointer (off + (int) c);
            inBufs[i].data32 = &inPtrs[(size_t) off];
            inBufs[i].channel_count = inPorts[i].channel_count;
            off += (int) inPorts[i].channel_count;
        }
        off = 0;
        for (size_t i = 0; i < outPorts.size(); ++i)
        {
            if ((int) i == mainOut)
                mainOutOffset = off;
            for (uint32_t c = 0; c < outPorts[i].channel_count; ++c)
                outPtrs[(size_t) off + c] = outScratch.getWritePointer (off + (int) c);
            outBufs[i].data32 = &outPtrs[(size_t) off];
            outBufs[i].channel_count = outPorts[i].channel_count;
            off += (int) outPorts[i].channel_count;
        }

        if (! plugin->activate (plugin, sampleRate, 1, (uint32_t) maxBlockSize))
        {
            err = "plugin activate failed";
            return false;
        }
        activated = true;

        // start_processing runs on the "audio thread", which is this (message) thread.
        shared->inProcess = true;
        const bool started = plugin->start_processing == nullptr || plugin->start_processing (plugin);
        shared->inProcess = false;
        if (! started)
        {
            plugin->deactivate (plugin);
            activated = false;
            err = "plugin start_processing failed";
            return false;
        }
        processing = true;
        active = true;
        steadyTime = 0;
        if (extLatency != nullptr && extLatency->get != nullptr)
            latency = (int) extLatency->get (plugin);
        return true;
    }

    int getPreparedInputs() const override { return active ? preparedIns : 0; }
    int getPreparedOutputs() const override { return active ? preparedOuts : 0; }

    void process (juce::AudioBuffer<float>& buffer) override
    {
        if (! active)
            return;

        const int n = buffer.getNumSamples();
        const int bufCh = buffer.getNumChannels();
        if (bufCh < 1)
            return;

        // Events queued by setParamNormalized go to the first chunk at time 0.
        std::vector<clap_event_param_value_t> events;
        events.swap (pendingEvents);
        std::fill (pendingFlag.begin(), pendingFlag.end(), (char) 0);

        clap_input_events_t inEvents { &events, inEventsSize, inEventsGet };
        clap_output_events_t outEvents { this, outEventsPush };

        shared->inProcess = true;
        for (int done = 0; done < n; done += maxBlock)
        {
            const int chunk = juce::jmin (maxBlock, n - done);
            for (int c = 0; c < preparedIns; ++c)
                inScratch.copyFrom (mainInOffset + c, 0, buffer, juce::jmin (c, bufCh - 1), done, chunk);

            clap_process_t p {};
            p.steady_time = steadyTime;
            p.frames_count = (uint32_t) chunk;
            p.transport = nullptr;
            p.audio_inputs = inBufs.data();
            p.audio_inputs_count = (uint32_t) inBufs.size();
            p.audio_outputs = outBufs.data();
            p.audio_outputs_count = (uint32_t) outBufs.size();
            p.in_events = &inEvents;
            p.out_events = &outEvents;

            const auto status = plugin->process (plugin, &p);
            steadyTime += chunk;

            if (status == CLAP_PROCESS_ERROR)
            {
                // Pass the dry signal through rather than returning stale scratch data.
                for (int c = 0; c < preparedOuts; ++c)
                    outScratch.copyFrom (mainOutOffset + c, 0, inScratch, mainInOffset + juce::jmin (c, preparedIns - 1), 0, chunk);
            }
            for (int c = 0; c < preparedOuts && c < bufCh; ++c)
                buffer.copyFrom (c, done, outScratch, mainOutOffset + c, 0, chunk);

            events.clear();   // delivered with the first chunk only
        }
        shared->inProcess = false;
    }

    void release() override
    {
        if (! active && ! activated)
            return;
        shared->inProcess = true;
        if (processing && plugin->stop_processing != nullptr)
            plugin->stop_processing (plugin);
        shared->inProcess = false;
        processing = false;
        if (activated)
            plugin->deactivate (plugin);
        activated = false;
        active = false;
    }

    //==========================================================================
    std::vector<HostedParam> getParameters() const override
    {
        std::vector<HostedParam> out;
        out.reserve (infos.size());
        for (size_t i = 0; i < infos.size(); ++i)
        {
            const auto& pi = infos[i];
            HostedParam hp;
            hp.index = (int) i;
            hp.id = juce::String ((juce::int64) pi.id);
            hp.name = pi.name;
            hp.numSteps = numStepsOf (pi);
            hp.automatable = (pi.flags & CLAP_PARAM_IS_AUTOMATABLE) != 0 && (pi.flags & CLAP_PARAM_IS_READONLY) == 0
                            && (pi.flags & CLAP_PARAM_IS_HIDDEN) == 0;
            hp.isBypass = (pi.flags & CLAP_PARAM_IS_BYPASS) != 0;
            out.push_back (hp);
        }
        return out;
    }

    float getParamNormalized (int index) const override
    {
        if (! validIndex (index))
            return 0.0f;
        const auto& pi = infos[(size_t) index];
        double plain = cache[(size_t) index];
        if (! pendingFlag[(size_t) index] && plugin != nullptr && extParams != nullptr && extParams->get_value != nullptr)
        {
            double v = 0.0;
            if (extParams->get_value (plugin, pi.id, &v))
                plain = v;
        }
        return (float) toNormalized (pi, plain);
    }

    void setParamNormalized (int index, float value) override
    {
        if (! validIndex (index) || plugin == nullptr)
            return;
        const auto& pi = infos[(size_t) index];
        const double plain = toPlain (pi, (double) juce::jlimit (0.0f, 1.0f, value));
        cache[(size_t) index] = plain;

        clap_event_param_value_t ev {};
        ev.header.size = sizeof (ev);
        ev.header.time = 0;
        ev.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
        ev.header.type = CLAP_EVENT_PARAM_VALUE;
        ev.header.flags = 0;
        ev.param_id = pi.id;
        ev.cookie = pi.cookie;
        ev.note_id = -1;
        ev.port_index = -1;
        ev.channel = -1;
        ev.key = -1;
        ev.value = plain;

        bool replaced = false;
        for (auto& e : pendingEvents)
            if (e.param_id == pi.id)
            {
                e = ev;
                replaced = true;
                break;
            }
        if (! replaced)
            pendingEvents.push_back (ev);
        pendingFlag[(size_t) index] = 1;
        paramsSetSinceState = true;

        if (! active)
            flushPending();   // not processing: deliver now through params->flush
    }

    juce::String getParamText (int index, float normalized) const override
    {
        if (! validIndex (index))
            return {};
        const auto& pi = infos[(size_t) index];
        const double plain = toPlain (pi, (double) juce::jlimit (0.0f, 1.0f, normalized));
        if (plugin != nullptr && extParams != nullptr && extParams->value_to_text != nullptr)
        {
            char buf[256] = {};
            if (extParams->value_to_text (plugin, pi.id, plain, buf, (uint32_t) sizeof (buf)) && buf[0] != 0)
                return juce::String::fromUTF8 (buf);
        }
        return juce::String (plain, 3);
    }

    //==========================================================================
    juce::MemoryBlock getState() override
    {
        juce::MemoryBlock mb;
        if (plugin == nullptr || extState == nullptr || extState->save == nullptr)
            return mb;
        if (paramsSetSinceState)
        {
            // JUCE-based plugins (e.g. BYOD) copy parameter changes into their state tree
            // asynchronously on the message thread; let that run before saving.
            auto keep = shared;
            pumpMessages (keep, moduleHandle(), 150);
            if (! keep->alive.load())
                return mb;   // destroyed while pumping: touch nothing of ours
            paramsSetSinceState = false;
        }
        clap_ostream_t os { &mb, ostreamWrite };
        if (! extState->save (plugin, &os))
            mb.reset();
        return mb;
    }

    bool setState (const juce::MemoryBlock& data) override
    {
        if (plugin == nullptr || extState == nullptr || extState->load == nullptr)
            return false;
        StreamSrc src { &data, 0 };
        clap_istream_t is { &src, istreamRead };

        if (paramsSetSinceState)
        {
            auto keep = shared;
            pumpMessages (keep, moduleHandle(), 150);   // let async parameter->state copies land before they can overwrite the load
            if (! keep->alive.load())
                return false;
            paramsSetSinceState = false;
        }
        pendingEvents.clear();
        std::fill (pendingFlag.begin(), pendingFlag.end(), (char) 0);
        const bool ok = extState->load (plugin, &is);
        refreshCache();
        return ok;
    }

    //==========================================================================
    bool hasEditor() const override { return true; }

    std::unique_ptr<juce::Component> createEditorComponent() override
    {
        if (extGui != nullptr && shared->editor == nullptr)
        {
            auto ed = std::make_unique<ClapGuiEditor> (shared, plugin, extGui);
            if (ed->isOk())
                return ed;
        }
        return std::make_unique<GenericParamEditor> (*this);
    }

    //==========================================================================
    bool isActive() const noexcept { return active; }

    void flushPending()
    {
        if (plugin == nullptr || active || pendingEvents.empty())
            return;
        if (extParams == nullptr || extParams->flush == nullptr)
            return;   // stays queued; delivered with the first process() call
        std::vector<clap_event_param_value_t> events;
        events.swap (pendingEvents);
        std::fill (pendingFlag.begin(), pendingFlag.end(), (char) 0);
        clap_input_events_t inEvents { &events, inEventsSize, inEventsGet };
        clap_output_events_t outEvents { this, outEventsPush };
        extParams->flush (plugin, &inEvents, &outEvents);
    }

private:
    struct PInfo
    {
        clap_id id = 0;
        uint32_t flags = 0;
        void* cookie = nullptr;
        juce::String name;
        double mn = 0, mx = 1, def = 0;
    };

    struct StreamSrc { const juce::MemoryBlock* mb; size_t pos; };

    static int64_t CLAP_ABI ostreamWrite (const clap_ostream_t* st, const void* data, uint64_t size)
    {
        static_cast<juce::MemoryBlock*> (st->ctx)->append (data, (size_t) size);
        return (int64_t) size;
    }

    static int64_t CLAP_ABI istreamRead (const clap_istream_t* st, void* buf, uint64_t size)
    {
        auto* sr = static_cast<StreamSrc*> (st->ctx);
        const size_t left = sr->mb->getSize() - sr->pos;
        const size_t n = juce::jmin ((size_t) size, left);
        if (n > 0)
            std::memcpy (buf, static_cast<const char*> (sr->mb->getData()) + sr->pos, n);
        sr->pos += n;
        return (int64_t) n;
    }

    void* moduleHandle() const noexcept
    {
#if JUCE_WINDOWS
        return (void*) lib->nativeModule();
#else
        return nullptr;
#endif
    }

    // Dispatches pending messages for the plugin DLL's own windows only (its JUCE/internal
    // message window, used for async callbacks) for about ms milliseconds. Never touches the
    // wizard's windows or the global queue; a WM_QUIT found here is re-posted and ends the pump.
    // Static: must not touch `this` afterwards. Nothing dispatched here may call back into the
    // wizard synchronously (inPump is shared by all instances).
    static void pumpMessages (const std::shared_ptr<HostShared>& keep, void* moduleH, int ms)
    {
#if JUCE_WINDOWS
        static bool inPump = false;
        if (inPump || moduleH == nullptr)
            return;
        const juce::ScopedValueSetter<bool> guard (inPump, true);

        struct Ctx { HMODULE mod; std::vector<HWND> wins; } ctx { (HMODULE) moduleH, {} };
        const auto end = juce::Time::getMillisecondCounter() + (juce::uint32) ms;
        do
        {
            ctx.wins.clear();
            EnumThreadWindows (GetCurrentThreadId(),
                               [] (HWND h, LPARAM lp) -> BOOL
                               {
                                   auto* c = reinterpret_cast<Ctx*> (lp);
                                   if ((HMODULE) GetWindowLongPtrW (h, GWLP_HINSTANCE) == c->mod)
                                       c->wins.push_back (h);
                                   return TRUE;
                               },
                               (LPARAM) &ctx);
            // JUCE's internal message window is message-only, which EnumThreadWindows does not list.
            for (HWND h = FindWindowExW (HWND_MESSAGE, nullptr, nullptr, nullptr); h != nullptr;
                 h = FindWindowExW (HWND_MESSAGE, h, nullptr, nullptr))
                if (GetWindowThreadProcessId (h, nullptr) == GetCurrentThreadId()
                    && (HMODULE) GetWindowLongPtrW (h, GWLP_HINSTANCE) == ctx.mod)
                    ctx.wins.push_back (h);
            for (HWND h : ctx.wins)
            {
                MSG m;
                while (IsWindow (h) && PeekMessageW (&m, h, 0, 0, PM_REMOVE))
                {
                    if (m.message == WM_QUIT)
                    {
                        PostQuitMessage ((int) m.wParam);   // put it back for the app's own loop
                        return;
                    }
                    TranslateMessage (&m);
                    DispatchMessageW (&m);
                }
            }
            // Plugins that defer work to request_callback (CLAP on_main_thread): run it now instead
            // of waiting for the wizard's own message queue, which we deliberately do not pump.
            if (keep->callbackPending.exchange (false) && keep->plugin != nullptr && keep->plugin->on_main_thread != nullptr)
            {
                keep->plugin->on_main_thread (keep->plugin);
                if (! keep->alive.load())
                    return;
            }
            juce::Thread::sleep (5);
        } while (juce::Time::getMillisecondCounter() < end);
#else
        juce::ignoreUnused (keep, moduleH, ms);
#endif
    }

    bool validIndex (int i) const noexcept { return i >= 0 && (size_t) i < infos.size(); }

    static int numStepsOf (const PInfo& pi)
    {
        if ((pi.flags & CLAP_PARAM_IS_STEPPED) == 0)
            return 0;
        return juce::jmax (1, (int) std::llround (pi.mx - pi.mn) + 1);
    }

    static double toNormalized (const PInfo& pi, double plain)
    {
        const double range = pi.mx - pi.mn;
        if (range <= 0.0)
            return 0.0;
        return juce::jlimit (0.0, 1.0, (plain - pi.mn) / range);
    }

    static double toPlain (const PInfo& pi, double norm)
    {
        double v = pi.mn + norm * (pi.mx - pi.mn);
        if (pi.flags & CLAP_PARAM_IS_STEPPED)
            v = std::round (v);
        return juce::jlimit (pi.mn, juce::jmax (pi.mn, pi.mx), v);
    }

    void readPorts()
    {
        inPorts.clear();
        outPorts.clear();
        mainIn = mainOut = -1;
        defaultIns = defaultOuts = 0;
        if (extPorts == nullptr || extPorts->count == nullptr || extPorts->get == nullptr)
            return;
        for (int dir = 0; dir < 2; ++dir)
        {
            const bool isInput = dir == 0;
            auto& list = isInput ? inPorts : outPorts;
            const uint32_t n = extPorts->count (plugin, isInput);
            for (uint32_t i = 0; i < n; ++i)
            {
                clap_audio_port_info_t info {};
                if (extPorts->get (plugin, i, isInput, &info))
                    list.push_back (info);
                else
                {
                    info = {};
                    list.push_back (info);
                }
            }
            int& mainIdx = isInput ? mainIn : mainOut;
            for (size_t i = 0; i < list.size(); ++i)
                if (list[i].flags & CLAP_AUDIO_PORT_IS_MAIN)
                {
                    mainIdx = (int) i;
                    break;
                }
            if (mainIdx < 0 && ! list.empty())
                mainIdx = 0;
        }
        if (mainIn >= 0)  defaultIns = (int) inPorts[(size_t) mainIn].channel_count;
        if (mainOut >= 0) defaultOuts = (int) outPorts[(size_t) mainOut].channel_count;
    }

    void readParams()
    {
        infos.clear();
        if (extParams == nullptr || extParams->count == nullptr || extParams->get_info == nullptr)
            return;
        const uint32_t n = extParams->count (plugin);
        for (uint32_t i = 0; i < n; ++i)
        {
            clap_param_info_t ci {};
            if (! extParams->get_info (plugin, i, &ci))
                continue;
            PInfo pi;
            pi.id = ci.id;
            pi.flags = ci.flags;
            pi.cookie = ci.cookie;
            pi.name = juce::String::fromUTF8 (ci.name);
            pi.mn = ci.min_value;
            pi.mx = ci.max_value;
            pi.def = ci.default_value;
            infos.push_back (pi);
        }
        cache.assign (infos.size(), 0.0);
        pendingFlag.assign (infos.size(), 0);
        refreshCache();
    }

    void refreshCache()
    {
        for (size_t i = 0; i < infos.size(); ++i)
        {
            double v = infos[i].def;
            if (extParams != nullptr && extParams->get_value != nullptr)
                extParams->get_value (plugin, infos[i].id, &v);
            cache[i] = v;
        }
    }

    static uint32_t CLAP_ABI inEventsSize (const clap_input_events_t* l)
    {
        return (uint32_t) static_cast<std::vector<clap_event_param_value_t>*> (l->ctx)->size();
    }

    static const clap_event_header_t* CLAP_ABI inEventsGet (const clap_input_events_t* l, uint32_t i)
    {
        auto& v = *static_cast<std::vector<clap_event_param_value_t>*> (l->ctx);
        return i < v.size() ? &v[i].header : nullptr;
    }

    // Out-events sink: remembers parameter changes the plugin reports (e.g. GUI edits).
    static bool CLAP_ABI outEventsPush (const clap_output_events_t* l, const clap_event_header_t* h)
    {
        auto* self = static_cast<ClapPlugin*> (l->ctx);
        if (h != nullptr && h->space_id == CLAP_CORE_EVENT_SPACE_ID && h->type == CLAP_EVENT_PARAM_VALUE
            && h->size >= sizeof (clap_event_param_value_t))
        {
            const auto* pv = reinterpret_cast<const clap_event_param_value_t*> (h);
            for (size_t i = 0; i < self->infos.size(); ++i)
                if (self->infos[i].id == pv->param_id)
                {
                    if (! self->pendingFlag[i])
                        self->cache[i] = pv->value;
                    break;
                }
        }
        return true;
    }

    std::shared_ptr<ClapLib> lib;   // first member: destroyed last
    PluginEntry entry;
    std::shared_ptr<HostShared> shared;
    const clap_plugin_t* plugin = nullptr;
    const clap_plugin_params_t* extParams = nullptr;
    const clap_plugin_state_t* extState = nullptr;
    const clap_plugin_latency_t* extLatency = nullptr;
    const clap_plugin_audio_ports_t* extPorts = nullptr;
    const clap_plugin_gui_t* extGui = nullptr;

    std::vector<clap_audio_port_info_t> inPorts, outPorts;
    int mainIn = -1, mainOut = -1;
    int defaultIns = 0, defaultOuts = 0;

    std::vector<PInfo> infos;
    std::vector<double> cache;
    std::vector<char> pendingFlag;
    std::vector<clap_event_param_value_t> pendingEvents;

    bool paramsSetSinceState = false;
    bool active = false, activated = false, processing = false;
    int preparedIns = 0, preparedOuts = 0, maxBlock = 0, latency = 0;
    int mainInOffset = 0, mainOutOffset = 0;
    juce::int64 steadyTime = 0;
    juce::AudioBuffer<float> inScratch, outScratch;
    std::vector<clap_audio_buffer_t> inBufs, outBufs;
    std::vector<float*> inPtrs, outPtrs;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ClapPlugin)
};

void flushIfIdle (HostShared& s)
{
    if (s.owner != nullptr && ! s.owner->isActive())
        s.owner->flushPending();
}

} // namespace

//==============================================================================
std::vector<PluginEntry> scanClapFile (const juce::File& clapFile, juce::String& err)
{
    std::vector<PluginEntry> out;
    auto lib = ClapLib::acquire (clapFile.getFullPathName(), err);
    if (lib == nullptr)
        return out;

    const uint32_t n = lib->factory->get_plugin_count (lib->factory);
    for (uint32_t i = 0; i < n; ++i)
    {
        const auto* d = lib->factory->get_plugin_descriptor (lib->factory, i);
        if (d == nullptr || d->id == nullptr || ! clap_version_is_compatible (d->clap_version))
            continue;
        PluginEntry e;
        e.format = "CLAP";
        e.name = juce::String::fromUTF8 (d->name != nullptr ? d->name : d->id);
        e.vendor = juce::String::fromUTF8 (d->vendor != nullptr ? d->vendor : "");
        e.version = juce::String::fromUTF8 (d->version != nullptr ? d->version : "");
        e.path = clapFile.getFullPathName();
        e.identifier = "CLAP-" + juce::String::fromUTF8 (d->id);
        out.push_back (e);
    }
    return out;   // lib released here: deinit + unload unless an instance keeps it
}

juce::Array<juce::File> defaultClapFolders()
{
    juce::Array<juce::File> r;
#if JUCE_WINDOWS
    r.add (juce::File ("C:\\Program Files\\Common Files\\CLAP"));
    const auto local = juce::SystemStats::getEnvironmentVariable ("LOCALAPPDATA", {});
    if (local.isNotEmpty())
    {
        const auto f = juce::File (local).getChildFile ("Programs").getChildFile ("Common").getChildFile ("CLAP");
        if (f.isDirectory())
            r.add (f);
    }
#elif JUCE_MAC
    r.add (juce::File ("/Library/Audio/Plug-Ins/CLAP"));
    r.add (juce::File ("~/Library/Audio/Plug-Ins/CLAP"));
#else
    r.add (juce::File ("/usr/lib/clap"));
    r.add (juce::File ("~/.clap"));
#endif
    return r;
}

std::unique_ptr<HostedPlugin> loadClapPlugin (const juce::String& path, const juce::String& identifier, juce::String& err)
{
    auto lib = ClapLib::acquire (path, err);
    if (lib == nullptr)
        return nullptr;

    PluginEntry chosen;
    bool found = false;
    const uint32_t n = lib->factory->get_plugin_count (lib->factory);
    for (uint32_t i = 0; i < n && ! found; ++i)
    {
        const auto* d = lib->factory->get_plugin_descriptor (lib->factory, i);
        if (d == nullptr || d->id == nullptr || ! clap_version_is_compatible (d->clap_version))
            continue;
        const auto id = "CLAP-" + juce::String::fromUTF8 (d->id);
        if (identifier.isNotEmpty() && id != identifier)
            continue;
        chosen.format = "CLAP";
        chosen.name = juce::String::fromUTF8 (d->name != nullptr ? d->name : d->id);
        chosen.vendor = juce::String::fromUTF8 (d->vendor != nullptr ? d->vendor : "");
        chosen.version = juce::String::fromUTF8 (d->version != nullptr ? d->version : "");
        chosen.path = path;
        chosen.identifier = id;
        found = true;
    }
    if (! found)
    {
        err = identifier.isEmpty() ? "No plugins in " + path : "Plugin " + identifier + " not found in " + path;
        return nullptr;
    }

    auto plugin = std::make_unique<ClapPlugin> (lib, chosen);
    if (! plugin->create (err))
        return nullptr;
    return plugin;
}

} // namespace wizard
