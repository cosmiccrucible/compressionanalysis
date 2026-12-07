# CompLens Capture Wizard

Native JUCE app (Windows x64). A guided, linear wizard that captures a compressor (a real unit through
an audio interface, or a VST3 / CLAP plugin rendered offline) and drives the Python engine
(`compressor-lab\complens`) to build the model, report and HISE export. Design:
`..\docs\wizard-design.md` ("Revision 5 - guided flow").

## Build

Needs Visual Studio Build Tools (C++), CMake 3.22+, JUCE 8.0.4 (fetched, or point at a checkout), the
header-only CLAP SDK 1.2.2 (fetched) and optionally the Steinberg ASIO SDK.

```powershell
$cm = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
& $cm -S compressionanalysis\wizard -B scratch\build-wizard -G "Visual Studio 18 2026" -A x64 `
  -DFETCHCONTENT_SOURCE_DIR_JUCE=D:/Coding/NAMHISEModule/build-vst/_deps/juce-src `
  -DFETCHCONTENT_SOURCE_DIR_CLAP=D:/Coding/NAMHISEModule/scratch/build-clap-smoke/_deps/clap-src `
  -DCOMPLENS_ASIO_SDK_DIR=D:/Coding/asiosdk_2.3.3_2019-06-14
& $cm --build scratch\build-wizard --config Release --parallel
```

- Omit the `FETCHCONTENT_SOURCE_DIR_*` options to download JUCE / clap from GitHub.
- `COMPLENS_ASIO_SDK_DIR` must contain `common\iasiodrv.h`. Empty = ASIO off. Never copy SDK files here.
- `COMPLENS_WITH_CLAP` (default ON when `Source\ClapHost.cpp` exists) hosts `.clap` plugins.
- A POST_BUILD step runs `complens probe-library` for 48 kHz into `<exe dir>\probes\48000`
  (cache variables `COMPLENS_PYTHON`, default `D:/Coding/NAMHISEModule/.venv/Scripts/python.exe`, and
  `COMPLENS_LABDIR`, default `..\compressor-lab`). Skipped with a message if python is missing; it never
  fails the build, and the engine step is idempotent.

Exe: `scratch\build-wizard\CompLensWizard_artefacts\Release\CompLensWizard.exe`

## The guided flow

Back / Next bar and a step indicator on every page; each page says what to do now. Next is enabled only
when the page's work is done. Back never deletes data. Opening an existing project lands on the Unit page
(or an earlier page that is not done), never on Results.

1. **Project** - choose or create the project folder (an existing `project.json` resumes; "Resume <last>").
2. **Source** - Hardware or Plugin. Plugin: filtered list (Name / Vendor / Format = VST3 or CLAP) from the
   scan cache; the editor opens as soon as a plugin is chosen or restored; sample-rate combo. **Scan** runs
   the out-of-process scan worker (VST3 folders + validationvsts, and `C:\Program Files\Common Files\CLAP`).
3. **Audio** (hardware only, skipped for plugins) - device and channels.
4. **Unit** - the questionnaire (release fixed positions / Auto / opto, attack and ratio positions, modes,
   optional probes, quick / full). Written to `project.json` "questionnaire"; `complens plan` runs by itself
   and the take list with its estimated time is shown.
5. **Roles** (plugin only) - parameter roles (threshold, ratio, attack, release, auto_release, mode, bypass,
   makeup, mix, input), auto-guessed from names (bypass flag, "thresh", "peak reduction" / "input" as a
   threshold stand-in, "rel", "att", "auto" ...). Combos correct the guesses and show the live text value.
6. **Loop test** - hardware: patch cable or unit in hard bypass. Plugin: the wizard sets bypass (or the
   least-compressing threshold) and runs it by itself. Uses the library `loop` probe.
7. **Session** - the plan as a table (status, duration, optional "Use" checkbox). Phase-2 takes are greyed
   until the reference take is analysed; then `make-session-probes` runs by itself.
   - Hardware: one card per take: knobs to set -> calibration tone and verdict (Re-check, Accept on warn,
     Override on fail, logged) -> record -> `check-markers` + `analyze-take` in the background -> next take.
   - Plugin: **Start** runs all selected takes unattended (Pause / Stop). Per take: roles from the take
     settings (compressor "out" = bypass on), calibration render, threshold search (up to 8 renders toward
     about 10 dB GR, each step logged), render, `take.json` + `settings.json` (with the achieved parameter
     texts), analysis. A failed take is marked and the run continues.
8. **Results** - shows the last build's `summary.json`. **Build model** waits for the analyses, runs
   `complens finalize` and opens `deliverables\`; showing the page never builds by itself, except at the end
   of an automatic plugin run.

The gear button (Settings) holds the Python path and the compressor-lab folder. The engine is checked at
start; only a red banner appears if it fails. "Preparing probe files..." shows while the library for the
current rate is generated (`<exe dir>\probes\<rate>`, or `%LOCALAPPDATA%\CompLensWizard\probes\<rate>` when
the exe folder is not writable). The user never browses for a probe.

## Project folder

```text
<project>\project.json   questionnaire, source, rate, plugin identity, roles, per-take status
          plan.json      from complens plan
          plugin\plugin_state.json
          loop\          recorded.wav, loop_test.json, loop_test_meta.json
          session_probes\  phase-2 probes + library.json
          reference_model.json   (written by analyze-take for the reference take)
          takes\<NN>_<id>\take.json settings.json recorded.wav markers.json calibration\ analysis\
          deliverables\  model.json report.html hise\ summary.json
```

Per-take status (`pending / running / analysing / done / failed / skipped`) lives in `project.json`. A take
whose plan settings changed is reset to pending; interrupted takes go back to pending, and takes still
analysing are re-analysed on resume.

## Headless modes

The exe is GUI-subsystem: use `Start-Process -Wait -PassThru` (with `-RedirectStandardOutput`).

```powershell
# simulated device (DuplexTake) + engine; exit 0 = pass; log in <outdir>\selftest.log
Start-Process CompLensWizard.exe -Wait -PassThru -ArgumentList '--selftest','scratch\wizard-selftest'
#   optional: --python <exe> --labdir <compressor-lab> --plugin <path.vst3>  (old single-probe plugin check)
# full unattended plugin session in a project folder: plan -> loop -> all takes -> finalize.
# Passes if deliverables\summary.json exists and every non-optional take is done. Log: <dir>\selftest-session.log
Start-Process CompLensWizard.exe -Wait -PassThru -ArgumentList '--selftest-session','scratch\sess','--plugin','D:\...\FetSnap.vst3'
Start-Process CompLensWizard.exe -Wait -PassThru -ArgumentList '--list-devices'
Start-Process CompLensWizard.exe -Wait -PassThru -ArgumentList '--list-plugins'
# scan worker used by the Scan button: --scan-plugins <cache.xml> [--deadmans <file>] [--fresh]
```

## Source

- `Main`, `MainComponent` - app, navigation bar, banner, settings dialog.
- `Pages.*` (`Pages.cpp` context / take panel / settings, `PagesSetup.cpp` project / source / audio,
  `PagesPlan.cpp` questionnaire / roles, `PagesRun.cpp` loop / session / results).
- `SessionController`, `SessionAuto.cpp` - GUI-free session logic (loop, calibration, record, analysis queue,
  phase 2, unattended run, threshold search); used by the pages and by `--selftest-session`.
- `Project`, `ProbeLibrary`, `EngineClient` (`EngineQueue`, `engineResult` for the `RESULT <json>` line).
- `HostedPlugin.h` (interface), `PluginHost.*` (VST3 wrapper, scan, cache, state, snapshots),
  `ClapHost.*` (CLAP), `PluginRoles.*` (role guess and unit-aware `setRoleValue`),
  `PluginRenderTake`, `TakeRunner` (offline render runner), `DuplexTake` (hardware).
- `SelfTest`, `SessionSelfTest` - headless tests.

## Behaviour notes

- Hardware takes record with a 2 s tail (the probes carry their own settling); plugin renders are offline,
  mono in/out if accepted else stereo with the signal on both inputs, no latency compensation (the markers
  measure it). The app refuses to play when the device rate differs from the probe rate.
- `setRoleValue` matches parameter text: stepped parameters scan every step, continuous ones bracket on a
  64-point sample then bisect on the numeric part of the text (ms / s, "4:1", "Auto", "Not Bypassed" ...).
  A miss sets the closest value and is listed in `take.json` `settings_problems`; the achieved texts are in
  `take.json` / `settings.json` `achieved`.
- Not done: live GR meters during calibration, a dBu calibration field, stereo link take UI.
