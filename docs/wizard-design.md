# CompLens Capture Wizard - design draft (2026-12-02)

Status: revision 5 (guided flow, probe library, project layout, CLAP, automatic plugin sweep). M1 and the VST3 source are built. Nothing built yet.

## Decisions (user, 2026-12-02)

- **Stack:** native JUCE C++ app (GUI, audio I/O, plugin hosting, live meters)
  plus the existing CompLens Python package as the analysis engine, driven
  through its CLI with JSON in and out.
- **Audience:** the user first, Windows only. Linux / LV2 and macOS later.
- **Outputs:** model JSON and report; HISE scriptnode module; standalone
  VST3/CLAP plugin of the captured unit; plain header-only C++ DSP class.
- **GPU:** port the opto / release / static fitters to torch so many knob
  positions fit quickly on CUDA. CPU fallback stays and must give the same
  answer within tolerance.
- **Stereo:** one channel gets the full probe set, plus one stereo link take
  (signal on L only, then on both) to measure how L's detector compresses R.
  The model gets a link amount; channel mismatch is not modelled.
- **Mix knob and sidechain HPF:** recorded at fixed positions only (mix 100 %,
  SC HPF off). The exported plugin adds them as plain DSP (dry/wet blend, HPF
  in the detector path), not verified against the unit.
- **Release behaviours are a set, not a pick-one.** A unit can have fixed
  release positions and an Auto position (SSL), a continuous knob and an auto
  switch, opto-only behaviour (LA-2A), or several of these at once. The wizard
  captures every release behaviour the unit has. The model holds one release
  section with switchable behaviours:
  - `fixed`: a dual release with a knob law over the release control;
  - `auto`: the `opto_combine max` form;
  - `opto`: the opto sum form.
- **The model is a superset of the hardware.** It responds the way the
  hardware would if it had the option, rather than copying the exact panel:
  - a continuous release knob even where the hardware is stepped
    (interpolated from the knob law);
  - an Auto switch usable with any attack;
  - release times past the measured positions (extrapolated).
  Every extrapolated or interpolated region is marked "not measured" in the
  report and in the plugin UI, so it is clear what was captured and what was
  inferred.
- **Mode switches:** each mode is captured as its own setting. The export is
  one model with a switch that selects the per-mode parameter set.
- **Plugin knobs:** for a plugin source the wizard maps the plugin's
  parameters to the plan, sets them for each take and records the exact
  values. The user can override in the editor.
- **Input-stage colouration** (transformers, tubes) is out of scope; the NAM
  path covers it. The THD-during-GR probe measures only what the gain element
  adds.

## Why this split

| need | JUCE side | Python side |
|---|---|---|
| ASIO, WASAPI, duplex record with sample-locked playback | AudioDeviceManager | - |
| VST3 / LV2 hosting, plugin editor windows | AudioPluginFormatManager | - |
| CLAP hosting | clap-host bridge (JUCE has no CLAP host) | - |
| live GR / level meters during calibration | yes | - |
| probe generation, split, analysis, fitting, export | calls engine | existing `complens` |
| GPU fitters | - | torch CUDA |
| playable plugin and C++ class | builds from exported code | code generators |

Licensing: JUCE (GPLv3 or commercial) and the Steinberg ASIO SDK (GPLv3 or
proprietary licence). Fine for a personal tool; decide before any release.

## Architecture

```text
CompLensWizard.exe (JUCE)
 ├─ Wizard pages (one per step, resumable)
 ├─ AudioEngine: device, routing, duplex player/recorder, loop latency
 ├─ PluginHost: VST3, LV2 (later), CLAP via bridge; offline render path
 ├─ Meters: input / output / live GR vs bypass reference
 ├─ Project: <project>/project.json + one folder per take (current layout)
 └─ EngineClient: runs  python -m complens <cmd> ... --json ; streams progress
Engine (private venv under %LOCALAPPDATA%\CompLens\engine)
 └─ complens + numpy + pedalboard (optional) + torch (CUDA or CPU)
```

The take folder layout stays what `split-session` and `analyze*` read today
(`00_calibration`, `01_main`, `01_attack`, `01_distortion`, `02_dynamics`,
`settings.json`). The wizard records each probe directly, so it does not need
the long single-take split. Marker alignment (`check-markers`) still runs on
every take to measure the loop delay and drift.

## First-run bootstrap ("install everything")

1. Download a pinned `uv` binary and create the engine venv with a pinned
   Python.
2. Install `complens` and its pinned requirements from a lock file shipped
   with the app. Then install the optional `fast` extra (numba) as a separate,
   best-effort step: without it the audio-rate compressor loop runs in pure
   Python (about 20x slower, same results), so a failed numba install must not
   fail the bootstrap.
3. GPU probe: check `nvidia-smi` and the driver version, then install torch
   cu128 (or the matching build). With no NVIDIA GPU, install torch CPU. Run a
   short fitter self-test on both devices and store the result.
4. Run `complens selftest --quick`; show a pass/fail page with the log.
5. ASIO: the app ships with ASIO support compiled in. It cannot install vendor
   drivers; it lists the drivers it finds and links to ASIO4ALL / FlexASIO
   when none are present.

Every step is idempotent and has a "repair" button. No admin rights are
needed: everything goes under the user profile.

## Wizard flow

### 0. Project
Name, unit make / model, serial or plugin version, notes, panel photo(s).

### 1. Source: hardware or plugin
- **Hardware:** choose the device (ASIO / WASAPI), sample rate (48 kHz
  default) and output / input channels.
  - Loop test with the unit in hard bypass or a cable: latency, gain,
    noise floor and clipping headroom. This is stored and reused as the
    bypass reference.
  - Optional dBu calibration with a meter, so the report can relate
    dBFS to the panel.
- **Plugin:** scan and pick VST3 / CLAP (LV2 later), open its editor, render
  offline (deterministic, faster than real time). A real-time path for plugins
  that behave differently offline comes later. The wizard reads the plugin's
  parameter list and the user maps each one to a role (threshold, ratio,
  attack, release, mode, mix, SC HPF, bypass, ignore); that map drives the
  plan.

### 2. Unit questionnaire (decides which probes and models)
- Release behaviours present (tick all that apply): fixed positions, a
  continuous knob, an Auto position or switch, and program-dependent (opto,
  no release control). Each ticked behaviour adds its probes to the plan.
  Fixed positions get main takes per position (the knob law). Auto gets the
  main and dynamics takes. Opto gets dynamics with the full burst / gap grid.
  When both fixed and auto exist, one cross-check take per auto setting
  measures the switch: same knobs, Auto on and off.
- Controls present: threshold or input, ratio (stepped or continuous),
  attack, release, knee, make-up, mix, sidechain HPF, stereo link, mode
  switches (e.g. Compress/Limit). Mix and SC HPF are recorded only to note
  the fixed positions used (100 %, off).
- Mono or stereo unit. Stereo adds the link take to the plan.
- Which controls to map (the knob sweep), and how many positions. The
  wizard proposes a plan like `make_ssl_knob_session.py` and the session
  length.
- Optional probes: THD during GR, attack sweep, cross-checks.

### 3. Per take (repeated for each item in the plan)
1. **Settings card:**
   - Hardware: shows the knob positions to set, with fields to confirm the
     actual values and a photo button.
   - Plugin: the wizard applies the values and reads them back.
   - Saved as `settings.json` before recording, with a `mode` field when the
     unit has mode switches.
2. **Calibration:** plays the 1 kHz reference tone and shows live GR against
   the loop bypass reference.
   - Green when GR at the reference level falls in the probe's useful band.
     The threshold must sit inside the probe's level sweep with at least
     about 10 dB of sweep above it, and with no input or output clipping.
   - Amber or red otherwise, with a suggestion: "raise the threshold 3 dB"
     or "lower the interface output".
   - The record button stays disabled until the result is green or the user
     overrides it, and the override is logged.
3. **Record:** the probe plays while the input records, with a progress bar
   and a level meter. A 60 s silent tail is added so the unit is back at rest
   before the next take (lesson from the SSL session).
4. **Check:** markers are aligned (NCC and drift), clipping, noise floor and
   hum are checked, and the plateau "settled" rule is applied for attack takes.
   A bad take offers a retake.
5. **Quick look:** the analysis runs in the background, and the GR curve and
   timing summary show up while the next take is set up.

Probe order per setting: calibration, main, then dynamics (if the release type
needs it), attack (optional), and distortion in/out (optional, with the
COMPRESSOR switch the only change between the two). Once per mode: the
stereo link take for stereo units (`03_link`: the calibration tone and a short
level sweep on L only, then on L+R, recording both outputs).

### 4. Fit
- Main static and timing fit for each setting, then one release fit for each
  behaviour ticked in step 2 (fixed: dual plus knob law; auto: max form;
  opto: sum form), then the link amount from `03_link`, then knob laws across
  settings, kept separate for each mode (attack tau per position,
  release per position, threshold / ratio mapping), on the GPU.
- Model comparison table (as in the FINDINGS files), with the recommended
  model and the reason for it, given separately for each release behaviour.
- **Behaviour check:** for each ticked auto or opto behaviour, test whether
  the capture shows any program dependence before using the heavier form.
  1. Exercise gate: check that the take actually reached the regime. The
     dynamics bursts must reach at least about 6 dB of GR and cover short and
     long bursts. If not, report "not exercised, retake at higher drive",
     not "no effect".
  2. Evidence, from the dynamics probe:
     - release time against burst length (t90 at 0.2 s vs 20 s);
     - the slow-branch depth;
     - the gap residual;
     - train build-up.
  3. Model test: the plain fixed (dual) fit against the auto / opto fit, on
     held-out RMSE and pseudo-BIC.
  - If the evidence and the model test both say "no memory", the wizard
    shows the numbers and proposes the fixed model for that position. Its
    release time is fitted, so an "Auto" that is just one fixed time is
    stored as fixed. The user accepts or keeps the heavier form; either
    choice is logged in the report.
  - The behaviour switch keeps its slot, so the exported Auto position still
    exists. It is backed by the simpler model and labelled "no program
    dependence measured".
- Coverage map: the knob ranges and behaviour combinations that were
  measured, interpolated or extrapolated. It feeds the "not measured"
  markings in the export.

### 5. Validate
Held-out segments, programme material through both the unit and the model,
an A/B player, and a null test when the source is a plugin.

### 6. Export
- `model.json` and the HTML report.
- HISE node (the existing exporter, after opto / max support is added).
- A header-only C++ class.
- A VST3 / CLAP plugin built from a template project with the knob laws
  mapped to its controls, a release-behaviour switch (Fixed / Auto / Opto,
  offering all three even when the hardware has fewer), a continuous release
  knob, a mode switch, a stereo link amount, and plain
  mix and SC HPF controls (marked as not measured). This needs the MSVC + CMake build tools; the
  wizard checks for them and says what is missing.

## Engine work this needs

1. A `--json` progress and result protocol on every CLI command, plus a
   `plan` command that turns a questionnaire into a take list.
2. Live-calibration helpers: a reference GR band per probe, and a
   threshold-in-sweep check.
3. Torch fitters (opto, release, static) with a CPU/GPU parity test.
4. Knob-law fitting across settings, per mode (new).
4b. Link probe and its analysis: a link amount from the L-only take (new).
5. A release section with switchable behaviours (fixed dual, max combiner,
   opto sum) in the model, the C++ core, node format v3 and the exporter.
   Opto and max are currently refused. Switching behaviour at run time must
   carry the detector state across without a gain jump.
5b. A coverage map: knob ranges and behaviour combinations marked measured,
   interpolated or extrapolated.
6. Generators for the header-only C++ class and the plugin template.

## Milestones

| # | deliverable | proves |
|---|---|---|
| M1 | JUCE shell: device selection (ASIO), loop test, records one probe into the take layout, calls `complens analyze` | audio path and engine bridge |
| M2 | bootstrap installer (uv venv, torch CUDA/CPU, selftest) | "installs everything" |
| M3 | questionnaire, plan, per-take loop with settings cards, live calibration and checks; resumable project | the full hardware capture flow |
| M4 | VST3 hosting with offline render; CLAP bridge | plugin capture |
| M5 | GPU fitters and knob laws | fast multi-setting fits |
| M6 | opto/max in the C++ core and exporters; C++ class; plugin template | all four outputs |
| M7 | validate page, A/B, report polish | end to end |

## Still open

- Auto with a release knob: on some units Auto ignores the release knob, and
  on others it scales the release. The cross-check take shows which, but for
  units with only one auto setting the scaling is extrapolated. Default:
  Auto's fast branch follows the release knob in the model, marked "not
  measured".

- Real-time capture for plugins that behave differently offline: how to
  detect it (render the calibration both ways and compare?).
- Session length budget: the full SSL plan with modes and link takes runs
  about 45 min per mode. Should the wizard offer a "quick" plan with fewer
  knob positions?

## Revision 5 - guided flow (user, 2026-12-02)

The user does as little as possible. Decisions:
- Probe files ship with the app or are generated automatically. The wizard picks each probe itself; the user never browses for one.
- The user chooses one project folder. Recordings, settings and analyses go in it; the final model and DSP go in `deliverables/`.
- A linear wizard with Back / Next buttons, where every page says what to do.
- Plugin scan folders default to `C:\Program Files\Common Files\VST3` and `...\CLAP`. The plugin editor opens as soon as a plugin is chosen.
- CLAP is hosted this round, through the wizard's own minimal CLAP host.
- Plugin source: the user maps parameters to roles once, then the whole session renders unattended. The wizard sets every knob and auto-adjusts the threshold to land in the calibration band.

### Page sequence

1. Welcome / project. Choose or create the project folder. An existing `project.json` resumes the session.
2. Source. Hardware or Plugin. For a plugin: pick it (filtered list) and its editor opens; pick the sample rate.
3. Audio (hardware only). Device, channels.
4. Unit questionnaire, written to `project.json` under "questionnaire" (schema below).
5. Parameter roles (plugin only). Roles are auto-guessed from parameter names; the user confirms. Each role shows the parameter's current text value.
6. Loop test. Hardware: cable or unit in hard bypass. Plugin: the wizard sets bypass (or threshold at maximum) itself.
7. Session. The plan's take list, with status per take. Hardware: one card per take (knobs to set, Next, calibration, record, check). Plugin: Start, then all takes run unattended, with Pause / Stop.
8. Results. Runs the finaliser, then shows the summary and opens `deliverables/`.

Next is enabled only when the page's work is done. Back never deletes data.

### Probe library

- Phase-1 probes are unit-independent: `calibration` (short 1 kHz reference tone), `loop`, `main`, `main_long` (long-release plus slow-static variant for opto / vari-mu), and `dynamics_generic`.
- They live in `<exe dir>/probes/<rate>/` with a `library.json` index. A post-build step generates the 48 kHz set. Other rates are generated on first use, into the same folder if it is writable, else into `%LOCALAPPDATA%\CompLensWizard\probes\<rate>\`.
- Phase-2 probes are tailored to the unit: `dynamics`, `attack` and `distortion`, whose levels come from the reference model. The engine generates them into `<project>/session_probes/` right after the reference take is analysed. No user action is needed.

### Project folder

```text
<project>/
  project.json            questionnaire, source, plugin identity, role map, rate, plan state
  plan.json               engine plan (take list)
  plugin/plugin_state.json
  loop/                   recorded.wav, loop_test.json, loop_test_meta.json
  session_probes/         phase-2 probes + library.json
  takes/<NN>_<take id>/   take.json, settings.json, recorded.wav,
                          calibration/{recorded.wav, calibration.json}, analysis/
  deliverables/           model.json, report.html, hise/ (export), summary.json,
                          later cpp/ and plugin/
```

Probe WAVs are not copied into takes. `take.json` records the probe id, the absolute probe paths and the library version.

### Questionnaire schema (`project.json` "questionnaire")

```json
{"version": 1,
 "unit": {"name": "", "notes": ""},
 "channels": "mono",
 "release": {"fixed_positions_s": [0.1, 0.3, 0.6, 1.2], "continuous": null,
             "auto": true, "opto": false},
 "attack":  {"positions_ms": [0.1, 0.3, 1, 3, 10, 30], "continuous": null},
 "ratio":   {"positions": [], "continuous": null},
 "modes": [],
 "reference": {"attack_ms": 1, "release": 0.1, "ratio": 4},
 "optional": {"attack_sweep": true, "distortion": true, "cross_check": true,
              "dynamics_on_fixed": false},
 "plan_size": "full"}
```

- `continuous` is `{"min": x, "max": y}`.
- `release.fixed_positions_s` can be empty; `release` in `reference` can be `"auto"`.
- An opto unit has `opto: true` and no fixed positions.

### Plan schema (`plan.json`, from `complens plan`)

```json
{"version": 1, "sample_rate": 48000,
 "takes": [{"index": 1, "id": "ref", "phase": 1, "probe": "main", "mode": null,
            "reference": true, "optional": false,
            "settings": {"release_behaviour": "fixed", "release_s": 0.1, "attack_ms": 1,
                         "ratio": 4, "compressor": "in"},
            "purpose": "reference setting", "instructions": "Set ...",
            "est_duration_s": 330}],
 "est_total_s": 0}
```

Settings keys are roles: threshold, ratio, attack_ms, release_s, release_behaviour (fixed / auto / opto), mode, compressor (in / out), makeup_db.

### Per-take calibration

Before every take, the `calibration` tone plays through the current setting. `complens analyze-calibration` turns the result into:
- GR at the reference level;
- a verdict: ok for 4-18 dB GR, warn for 1-4 or 18-25 dB, fail below 1 or above 25 dB;
- a suggested threshold / input change.

Hardware: the card shows the verdict and suggestion; record is allowed on ok or warn, and fail needs an explicit override. Plugin: when a threshold role is mapped, the wizard bisects the threshold parameter until the verdict is ok, up to 8 renders. Otherwise it records with the warning.

### Plugin abstraction

`wizard/Source/HostedPlugin.h` defines one interface for VST3 (a wrapped juce::AudioPluginInstance) and CLAP (own host, `ClapHost.*`). Rendering, role mapping, state and editor windows use only that interface.

## Revision 6 - memory screen (user, 2026-12-03)

**Why:** the LA-3A (UADx) test showed a clear program-dependent release in the dynamics take: t90 went from 135 ms after a 50 ms burst to 370 ms after a 10 s burst, and recovery 0.5 s after a hard hit was 3x slower than rested. But nothing in the report said so, and whether to record the 11-minute dynamics take was decided only by the questionnaire.

**User direction:** a few short exploratory probes at the start detect whether memory exists. The in-depth dynamics probe runs in the main session only if memory is detected.

### Flow

1. The plan always starts with a **screen take** (`screen`, probe `screen`, phase 1, about 60 s) at the reference setting. If the unit has an auto release that is not the reference, a second one follows (`screen_auto`, at release_behaviour auto).
2. The first take of the session sets the threshold (`"sets_threshold": true`, the bisection to 10 dB GR that the reference take did until now). Later takes, including `ref`, reuse `threshold_norm`. A retake of the threshold-setting take that moves the threshold invalidates later takes, like a reference retake does today. Hardware takes cannot detect a threshold move (no knob readback), so on hardware a screen retake only re-plans.
3. When every screen take is analysed, the app runs `plan` again. The engine reads the screen verdicts from the project and:
   - chooses the reference probe: main_long if the reference behaviour shows memory or is inconclusive, else main;
   - for each behaviour, includes the dynamics take as **required** if memory is detected or the result is inconclusive. If no memory is detected, the take stays in the plan as **optional**, not ticked by default, with purpose "no memory detected - tick to measure anyway";
   - a fixed reference with memory (e.g. a 1176-style program dependence) adds `dyn_r<ref>` as required, whatever `dynamics_on_fixed` says;
   - takes already recorded keep their plan entries unchanged (ids, probe, settings).
4. In an automatic plugin run, the session waits for the screen analysis and the replan before it starts `ref`.

### Screen probe (library id `screen`, kind `screen`, no model needed)

The levels are relative to the calibration tone (-18 dBFS RMS, which is calibrated to about 10 dB GR). The pilot is about 27 dB below the tone, like the dynamics probe.
- **Duration pair, at the calibration level:**
  - a short burst (0.1 s), then a tail;
  - a long burst (5 s), then a tail of 12 s or more.
- **History pair, at the mid level (calibration - 6 dB):**
  - a rested probe burst (0.2 s), then a tail;
  - a hard hit (calibration level + 6 dB, 3 s), then a 0.5 s pilot gap, then the same probe burst, then a tail.
- Rests are long enough for a 7 s opto tail. The whole probe is at most 75 s, with markers.

The probe reuses `dynamics_probe` / `dynamics` machinery where that fits.

### Verdict (`analysis/memory_screen.json`)

Metrics:
- `duration_ratio` = t90(long) / t90(short);
- `history_ratio` = t90(probe after the hit) / t90(rested probe);
- `residual_diff_db` = GR 1 s after the long burst minus GR 1 s after the short burst.

| Verdict | Rule |
|---|---|
| `memory` | any ratio >= 1.5, or the residual difference >= 0.5 dB |
| `none` | both ratios < 1.2 and the residual difference < 0.2 dB |
| `inconclusive` | anything else; treated like memory for planning |

The thresholds are provisional and are validated on LALA, UADx LA-3A, BUSTERse, Pro-C 2 and FetSnap.

### Report

`finalize` adds a "Release memory" section:
- the screen verdict and metrics per behaviour, and recovery plots (short vs long, rested vs after the hit);
- if a dynamics take ran: its duration table (t90 / t99 vs burst length) and gap table, with a plain-language conclusion;
- if auto/opto was selected but the verdict is `none`: a note that the fixed-release model is used (the exercise gate);
- if memory was detected: a note that the model does not reproduce it yet (M6).

`summary.json` gets `memory`. The dynamics report's "memory flags" is renamed "cells not starting from rest".

## Revision 7 - M6: memory release fitting and the switchable release (user, 2026-12-04)

**User decisions:** build the switchable release (fixed / auto / opto inside one model) in this round, and port the opto fitter to the GPU first.

**Starting point:**
- `model.py` already has `release_mode = "opto"`: K parallel branches, with dose, level-attack, history, creep and histmid variants. `opto_combine = "max"` is the SSL-style auto form.
- `opto_fit.py` fits both (`fit-opto`, v1 and v2 joint) with a numpy closed-form simulator. That takes 15-90 min with 20 worker processes.
- The C++ core (`hise/ThirdParty/src/CompLensCore.h`), node format v2 and the `export.py` header generator only support single / program / dual / auto(legacy), and refuse opto.
- The wizard's `finalize` uses only the reference take.

### Phase 1 - GPU fitter (`complens/opto_torch.py`)
- Batched torch simulator for the opto sum and max forms, with every variant the numpy simulator supports. It runs on a population of parameter vectors at once, with control-rate closed form per constant-level segment and a stepped loop only where the numpy code steps.
  - Parity with `opto_fit` predictions: <= 1e-4 dB in float64 and <= 1e-3 dB in float32 on GPU.
- Fitter:
  - batched global search (CMA-ES or an evolutionary population) in log-parameter space;
  - then a gradient polish through autograd (L-BFGS or Adam), with bounds;
  - the same objectives as `opto_fit` (`rmse`, `logtime_t90`), with identical values for identical parameters.
- Same result structure as `opto_fit`, so its reports and model writers are reused.
- `device="auto"`: CUDA if available, else torch CPU.
- Adapter from a wizard project: the dynamics take (reduced dynamics probe) plus the reference take give the trace(s) and the static model.
- CLI: `fit-opto --engine torch` (the default when CUDA is present).
- Targets on the RTX 4070 Ti:
  - LA-2A session 2, K=3 +dose and the v2 best variant: objective within 2 % of the existing best (or better), <= 3 min each;
  - SSL mono, max form: objective within 2 % of the existing max-form fit;
  - CPU fallback: works, time reported.

### Phase 2 - switchable release in the model, C++ core and exporters
- **Model:** `CompressorParams.release_behaviours`: `{name: block}` for `fixed`, `auto` and `opto`.
  - A block holds the release fields of one behaviour: release_mode and its tau/lin/hold fields, the opto_* fields, and its own attack override if the fit has one.
  - Each block also holds `measured` (bool), `source` (take id or "inferred") and `fit` (metrics).
  - `release_default` names the behaviour that is active at load.
  - Empty `release_behaviours` = today's single behaviour, bit-identical.
- **Runtime switch:** `UniversalCompressor.set_release_behaviour(name)`, and the same in C++ by index.
  - At a switch, the new behaviour's state is initialised so its output GR equals the current GR. There is no gain step (<= 0.01 dB at the switch sample).
  - Then it follows its own law.
  - History / dose states are carried between opto variants and reset otherwise. Document the mapping per form.
- **Node format v3:** the behaviour blocks plus a Release parameter. v2 files still load.
- **CompLensCore.h:**
  - opto sum and max forms with every variant;
  - the behaviour switch;
  - ASCII only; never build HISE.
- **export.py:** the C++ header and the HISE scriptnode export support every behaviour and expose Release as a discrete parameter with names.
- **Parity:** a standalone C++ test driver (cl.exe, like `scratch\tmp\stubcheck`) renders probe audio through CompLensCore with a model JSON. GR RMS difference against the Python UniversalCompressor must be <= 0.05 dB for:
  - single, dual and legacy auto;
  - opto K=3 +dose +lvl +hist;
  - the max form;
  - a switch every 2 s across three behaviours (no step > 0.01 dB).

### Phase 3 - wizard integration (after 1 and 2)
- **`finalize`** fits each analysed dynamics take on the GPU:
  - dyn_opto -> sum form;
  - dyn_auto -> max form;
  - dyn_r<x> -> program-dependent fixed, if it shows memory.
- **Gate:** each fit is checked against the plain fit on the same trace (t90 log error and the held-out random segment). The memory model is used only if it wins by a set margin; otherwise the plain release is used, with a report note.
- **Superset model:**
  - fixed comes from ref and rel_* takes, auto and opto from their fits;
  - a behaviour the unit lacks is inferred and marked `measured: false`, "not measured":
    - fixed is inferred from the plain (single / combined exponential) fit of the dynamics take, because the fast branch of an opto fit often sits on a bound; with no dynamics take it is the reference model's release;
    - opto and auto are inferred from templates (LA-2A K=3 +dose, SSL mono max form): the fastest release branch is set to the fixed release time, the slower branches keep the template's absolute times (raised to at least 3x the fast branch, capped at the fit bounds), charge constants are unchanged and the model's own attack is used (no attack override).
- **Report:**
  - a "Release behaviours" table (measured / inferred, metrics, t90 vs burst length predicted vs measured);
  - the "Release memory" note becomes "modelled" when the gate passes.
- **App:** finalize reports progress lines, and the Results page shows the fit stage. GPU use is logged.

## Revision 8 - hysteresis, gain-reduction distortion, detector response, stereo link (user, 2026-12-04)

**User request:** implement hysteresis and gain-reduction (GR) distortion in the DSP; GR distortion gets a toggle in the DSP; measure the detector's frequency response; detect the stereo link type, and make the link method selectable in the DSP (the detected type is the default).

**Starting point:**
- `hysteresis_db` exists in `CompressorParams` and the analyser reports an apparent loop from the staircase, but no DSP path applies it (model.py ~1126, METHODOLOGY section 8).
- The distortion probe (`dist_in` / `dist_out`, `distortion_probe.py`) measures GR-element harmonics (method 1 `m1_in` with a bypass take, method 2 `m2` single take), but the model has no GR-dependent distortion; only the static output stage (tanh / table / clip).
- Stereo link: Python and `CompLensCore.h` implement max / mean (RMS of the channels) / sum / independent, and the runtime node (node_format) carries all four. `export.py`'s SNEX / header generator maps only max / mean / independent (sum becomes independent: a bug). Wizard probes are mono; the old analyser's stereo test only tells linked (max) from independent.
- Detector: peak / RMS and the RMS window are fitted from the main probe; there is no direct frequency-response measurement (METHODOLOGY section 13 item 1).

### DSP contract (Python model, C++ core, node, exports)
- **Hysteresis** (`hysteresis_db` = h >= 0): a play (backlash) operator on the detector level in dB, per channel, after linking and before the gain computer:
  `lvl_eff = min(max(lvl_eff, lvl_db - h/2), lvl_db + h/2)`, initialised to the first sample's level. h = 0 is bit-identical to today. It applies to every topology and release mode. Baked (not a user control).
- **GR distortion** (new fields): `gr_dist_enabled` (bool), `gr_dist_k2` = [a, b], `gr_dist_k3` = [a, b], `gr_dist_dc_hz` (default 5.0).
  - In the gain cell, per channel, with v = g * x (the gain-reduced signal before makeup, mix and the output stage) and G = the current GR in dB (>= 0):
    `c2 = k2[0]*G + k2[1]*G^2`, `c3 = k3[0]*G + k3[1]*G^2`, `d = c2*v^2 + c3*v^3`; d passes through a one-pole DC blocker at `gr_dist_dc_hz`; the cell output is `v + d`.
  - So for a sine of amplitude A at the cell: relative H2 = c2*A/2, relative H3 = c3*A^2/4 (in phase with the fundamental; the sign carries polarity).
  - Disabled or all coefficients 0 = bit-identical to today.
  - **Toggle:** a runtime parameter "GR Distortion" (0 off / 1 on) in the node, the SNEX / header exports and the standalone plugin. Its default is `gr_dist_enabled`. In the runtime node it is index 14, after Release Type (13); in every export profile it is appended as the last parameter (clone: 13, or after the Release selector when the model has behaviours), so no existing index moves.
- **Stereo link selectable:** the "Stereo Link" parameter covers all four modes everywhere. Exported SNEX / header parameter values stay backward compatible: 0 max, 1 mean, 2 independent, 3 sum (appended). The runtime node keeps its own order, documented. The model's `stereo_link` is the default.
- **Node format v4:** v3 plus `hysteresis_db` and the GR-distortion block (enabled, k2[2], k3[2], dc_hz). v1-v3 files still load; plain models encode bit-identically apart from the version field and the appended block.
- **Parity** (tools/cpp_parity): Python vs C++ with hysteresis on, GR distortion on and off, and each stereo link on a stereo probe. GR RMS difference <= 0.05 dB; output-sample RMS difference <= -80 dB relative to the signal.

### Measurement (new probes and analyses)
- **Hysteresis probe** (`hysteresis_probe.py`): 1 kHz staircase from 10 dB below the threshold up to about 15 dB GR and back down, 2 dB steps, run twice with two dwell lengths (short and long, so release memory and true hysteresis can be told apart). About 2 min. Analysis: the settled up/down GR per step, the loop width per dwell length, and `fit_hysteresis(simulate, trace)`: h fitted by simulating the full model (with its release behaviour) over h, so a slow or memory release is not counted as hysteresis.
- **GR distortion fit** (`gr_distortion_fit.py`): from the distortion analysis (method 1 when a bypass take exists, else method 2), fit k2 and k3 to the in-phase part of the relative H2 / H3 versus (G, A at the cell). Report the quadrature residual and the fit quality. `gr_dist_enabled` defaults to on when the fit explains the measured harmonics and they are above the noise floor; otherwise off with zero coefficients.
- **Detector frequency response** (`detector_probe.py`): a 1 kHz carrier at a level giving about 8 dB GR, amplitude-modulated by +-1.5 dB at log-spaced rates from 0.3 Hz to 100 Hz (at least 6 cycles per rate), with settling between rates. Analysis: the demodulated GR(t), and per rate the complex transfer GR-modulation / level-modulation (dB/dB). Compared with the model simulated on the same probe; `fit_detector(simulate, trace)` refines detector type, RMS window and detector release. The model is changed only when the fit improves the transfer error by a set margin; otherwise the result is reported only.
- **Stereo link probe** (`stereo_link_probe.py`), 2 channels: L at the reference level (about 10 dB GR) with R stepped from silent to equal (-inf, -12, -6, -3, 0 dB relative), once with the same tone (correlated) and once with a different tone (uncorrelated), then mirrored. A quiet pilot tone on the silent channel (far below threshold) measures that channel's gain. Per-channel GR comes from narrow-band demodulation at each tone. Classification: predict each channel's GR for max / mean / sum / independent from the reference model's static curve and detector; the best fit is the detected link, with per-candidate errors and a confidence margin.

### Wizard integration (after the DSP and measurement parts)
- Probe library version 3: `hysteresis`, `detector` and `stereo_link` probes.
- Plan: `hyst` and `det` takes (optional, ticked by default) after the reference; `stereo` (optional) only for a stereo unit. The questionnaire gets `channels` (1 or 2). Plugins default from their bus layout. Hardware needs a second output / input pair on the Audio page; without it the take is not offered.
- finalize: fit hysteresis, GR distortion (from dist_in / dist_out), the detector and the stereo link into the final model; report sections for each, with measured / not-measured labels.

## Revision 9 - Analogue Stereo: component-tolerance L/R variant (user, 2026-12-04)

**User request:** when the model is generated, also create a slightly different variant that simulates component tolerances, so L and R do not compress exactly the same. An "Analogue Stereo" switch in the DSP turns it on; off restores the single model. Tolerance up to 5 %, with a seed and a re-roll. The switch is off by default. A 5 % part tolerance does not translate to 5 % on every parameter: map it through the circuit.

### Tolerance model (`complens/analog_stereo.py`)
- **Input:** the part tolerance t (0 < t <= 0.05, wizard default 0.05), an integer seed, and the model (for its topology: opto or not).
- **Part draws:** each "part" is an independent deviation p from a truncated normal, sigma t/2, clipped to +-t (numpy `default_rng(seed)`, `standard_normal`, in the fixed order of the table below; a draw outside +-2 sigma is clipped, not redrawn, so the stream is fixed). Each parameter's L-R difference D is the sum of its parts times the sensitivities in the table. Every draw is made for every model, also when a parameter is unused, so the same seed gives the same offsets on every model.
- **Mirroring:** L gets +D/2 and R gets -D/2 (in dB for level terms, in log for scale terms: scale = exp(+-D/2)). The mean of L and R is the measured model, so the variant never moves the model away from what was measured.

| # | Per-channel term | Circuit origin | D (difference L-R) | Worst case at t = 5 % |
|---|---|---|---|---|
| 1 | `threshold_db` offset (dB, added to the level in dB before the gain computer) | sidechain gain / threshold divider, two resistors | 8.686 * (p1 - p2) | +-0.87 dB (sigma about 0.31 dB) |
| 2 | `gr_scale` (multiplies the GR in dB, i.e. the ratio / control-path gain and the gain-cell constant) | control-path divider, two resistors, plus the gain element: VCA constant spread 0.8 % (THAT 2180: 6.0-6.1 mV/dB), opto / FET / tube element m * t | ln: (p3 - p4) + e, e = 0.008 * u (u standard normal clipped to +-1, scaled by t / 0.05) for non-opto, e = 2 * p5 for opto | about +-11 % (non-opto), +-20 % (opto) |
| 3 | `gain_db` offset (output level) | makeup / output stage gain resistors; a gain-G stage moves by (1 - 1/G) of the resistor error, G about 2 | 0.5 * 8.686 * (p6 - p7) | +-0.43 dB |
| 4 | `attack_scale` (attack time constants) | timing R and C: tau = RC | ln: p8 + p9 (opto: 2 * (p8 + p9), the cell's own spread) | +-10 % (opto +-20 %) |
| 5 | `release_scale` (release time constants) | timing R and C | ln: p10 + p11 (opto: 2 *) | +-10 % (opto +-20 %) |
| 6 | `detector_scale` (RMS window, detector release) | detector RC | ln: p12 + p13 | +-10 % |
| 7 | `gr_dist_scale` (multiplies k2 and k3) | gain-element symmetry / bias trim | ln: 4 * p14 | +-20 % |
| 8 | `drive_scale` (output-stage drive) | output stage gain resistors | ln: 0.5 * (p15 - p16) | +-5 % |
| 9 | `hyst_scale` (multiplies hysteresis_db) | element memory / bias | ln: 2 * p17 | +-10 % |

Sources for the magnitudes (anecdotal where noted): RC timing tracks the R and C tolerances directly; THAT 2180 gain constant 6.0-6.1 mV/dB and the THAT note that a stereo RMS detector needs a trim; opto cells vary widely even within a batch and are matched in pairs for stereo (GroupDIY, Kenetek, Sound on Sound review of the RND Optofet). The opto doubling stands for a matched pair, not a random pair.

### Model fields
- `analog_stereo` (bool, default false): the switch default (the user wants it off).
- `analog_tolerance` (float, 0 = no variant), `analog_seed` (int).
- `analog_offsets`: `{"L": {...}, "R": {...}}` with the nine terms of the table (`threshold_db`, `gr_scale`, `gain_db`, `attack_scale`, `release_scale`, `detector_scale`, `gr_dist_scale`, `drive_scale`, `hyst_scale`), stored explicitly (made by `analog_stereo.make_offsets(model, tolerance, seed)`), so the C++ core and the exports need no random numbers. Empty = no variant.

### DSP contract (Python model, C++ core, node, exports)
- With the switch on and offsets present, channel c of a 2-channel stream uses its offsets; channel 0 is L, channel 1 is R. Mono streams and channels beyond 2 use no offsets.
- **Where each term acts:**
  - detector_scale: before the link, on that channel's detector (rms_window_ms, detector_release_ms).
  - threshold_db: added to the per-channel level in dB after the link and the hysteresis, before the gain computer.
  - attack_scale / release_scale: that channel's ballistics coefficients are built with every attack-type time scaled by attack_scale (attack_ms, opto_charge_ms) and every release-type time scaled by release_scale (release_ms, release_taus_ms tau values, release_fast_ms, release_slow_ms, release_memory_ms, hold_ms, opto_release_ms); linear rates (release_lin_db_s, opto_lin_db_s) are divided by release_scale. This applies to every release behaviour.
  - gr_scale: the gain cell uses G_c = gr_scale * GR (also in the GR distortion and the auto makeup terms, and in the GR the feedback detector sees).
  - gain_db: added to the output gain.
  - gr_dist_scale: multiplies the k2 and k3 coefficients.
  - drive_scale: multiplies the output-stage drive.
  - hyst_scale: multiplies hysteresis_db.
- **Switch off, or no offsets: bit-identical to today** (Python, C++, node, exports).
- **Toggle:** a runtime parameter "Analogue Stereo" (0 off / 1 on), default `analog_stereo`. In the runtime node it is index 15, after GR Distortion (14); in every export profile it is appended as the last parameter, after GR Distortion, so no existing index moves.
- **Node format v5:** v4 plus the analogue block [count, enabled, tolerance, seed, 9 x L, 9 x R]. Lowest-version encoding: v5 only when the model has offsets.
- **Parity:** Python vs C++ on a stereo probe with the switch on (all terms non-zero, each release mode, both a linked and the independent link), GR RMS difference <= 0.05 dB, output RMS difference <= -80 dB; switch off is bit-identical to the v4 output.

### Wizard
- The variant is generated at finalize for every model: tolerance from project.json `analog_tolerance` (default 0.05), seed from project.json `analog_seed` (a new random seed when absent, then stored). The DSP default stays off.
- Results page: "Analogue stereo" row showing the tolerance (0.5-5 %, editable) and the seed, with a "Re-roll" button. Re-roll or a new tolerance runs a new engine command `analog-stereo --project P [--tolerance T] [--seed S | --reroll]` that rewrites the offsets in the deliverable models and re-exports them, without refitting.
- The report gets an "Analogue stereo" section: tolerance, seed, and the L / R offsets in plain units (dB, %).
- **Implementation details** (the contract above holds; these fill in what it left open):
  - Tolerance is a fraction everywhere (`--tolerance 0.03` = 3 %), clamped to [0.005, 0.05] (project.json and the command line); the Results page shows it as 0.5 - 5 % in 0.5 % steps (a drop-down).
  - A seed is an integer in [0, 2**24) (the node stores it as float32). A seed outside the range, or a tolerance that is not a finite number, is an error: from the command line the command fails, from project.json finalize stops with the message. Only an absent seed is drawn at random. `--reroll` draws a seed that differs from the current one. `--seed` and `--reroll` exclude each other.
  - The seed is stored back only into an existing project.json (the app always has one); without one it is kept in the model only. project.json keys other than `analog_tolerance` / `analog_seed` are left as they are.
  - One tolerance and one seed apply to every deliverable model of a project (the main model and each mode), so the same seed gives the same offsets on all of them.
  - `analog-stereo` works from `deliverables/summary.json` (the model, report and export entries): it rewrites each model JSON, replaces the report's "Analogue stereo" section (between HTML comment markers; inserted when missing), re-exports the node, headers and README with the node name and profile of the earlier export (recorded in the summary entry as `node_name` / `profile`, else read from the existing node file), and updates `summary.json`. It checks that every model field other than `analog_*` is unchanged and fails otherwise.
  - The summary carries `analog_summary` (tolerance, seed, `has_offsets`, `default_on`, the stored `offsets` and the readable per-term `terms` list: dB for threshold and gain, % deviation for the scale terms), at the top level and in each deliverable entry. The app row reads the top-level one.

## Revision 10 - feedback topology: declared, fitted and detected (user, 2026-12-05)

Problem. The LA-3A plugin (an output-driven opto design) is fitted as feed-forward.
- **Static-only choice.** The topology is chosen only by comparing the FF and FB static-curve RMSE
  (`analysis.py`). The static curve of a feedback compressor is matched almost exactly by a
  feed-forward one with a different ratio/knee, so that margin (0.43 dB on the LA-3A) judges knee
  shape, not topology.
- **Feed-forward-only dynamic fits.** `fit_dynamics.simulate_dynamics` and the opto fit
  (`opto_fit.target_series`) only model a detector that reads the input, so a feedback choice would
  lose the dynamic and opto fits.
- **The DSP is fine.** `model.py`, `CompLensCore.h` and the SNEX header already run feedback,
  including opto.

1. **Declared topology.**
   - The questionnaire gets `topology`: `auto` (default) | `feedforward` | `feedback`.
   - The wizard's unit setup page gets a "Detector topology" combo: Auto / Feed-forward (sidechain
     from input) / Feedback (sidechain from output). Its hint text gives the LA-2A, LA-3A and other
     opto levelers as typical feedback designs.
   - It does not change the take plan or the plan signature, since it is analysis only.
   - A declared topology is used for the static fit and all dynamic fits. Both static RMSEs are
     still reported.
2. **Feedback in the dynamic fits.** The detector signal is the one `model.py` uses in feedback
   mode: the gain-cell output fed back with a one-sample (one control-step) delay. The executor
   must take the exact definition from `model.py` (before or after makeup / output stage) and
   state it.
   - **`fit_dynamics.simulate_dynamics`:** a closed loop at control rate. The detector reads
     input level minus the previous step's GR, in the same domain as `model.py`. Every release
     mode, including opto, gets the loop.
   - **Opto fit, teacher-forced target.** For feedback, `target_series` / `segment_target` /
     `build_trace` / `build_main_trace` compute the static target from the recorded output
     converted back to the gain-cell output, i.e. the signal a feedback detector actually saw.
     - The conversion removes the makeup, the auto makeup and the output-stage gain, as in
       `analysis.py`'s `det = o - g0 - auto*gr`.
     - The target stays a precomputed series, so the numpy and torch engines and the optimiser
       are unchanged.
     - Cache and trace signatures include the topology.
   - **Closed-loop validation.** The free-running model in the existing validation and
     control-rate agreement runs the closed loop (`model.py` in feedback mode). Any
     teacher-forcing bias therefore shows up in the reported errors.
3. **Auto detection uses dynamics.** With `auto`, finalize fits both topologies: static, then
   dynamics (opto or non-opto as now), then closed-loop validation on the dynamics takes.
   - **Decision rule:** feedback is chosen when its closed-loop validation GR RMSE is at least
     15 % and at least 0.1 dB lower than feed-forward's; the reverse rule picks feed-forward.
     *Amended (user, 2026-12-05):* the floor is 0.02 dB, and when both topologies have a held-out
     closed-loop RMSE the winner must also be lower there.
     *Amended (partial-release evidence):* the whole-take RMSE dilutes the few seconds in which the
     topologies differ (they are equivalent while the output stays above threshold; they differ on
     releases that end still compressing). The dynamics probe therefore has release-ladder cells
     (`ladder_a` drive, `ladder_b` hold at a 3 dB level, then the pilot; 4 cells, +96 s, probe
     library version 5, `dynamics_generic_v5`), and `closed_loop_validation` also reports
     `partial_rms_db` / `partial_samples` (ladder holds, `step_down`'s step B, random drops that end
     compressing) and `full_rms_db` / `full_samples` (the full releases). In auto, when both
     topologies have at least 4 s of partial-release samples (`TOPO_PARTIAL_MIN_S`) the partial
     margin decides with the same thresholds (15 %, 0.02 dB) provided the winner's whole-take RMSE
     is not worse by more than 0.02 dB (`TOPO_WHOLE_TOL_DB`) and (when both topologies have one)
     its held-out RMSE is not worse at all; source `detected`, `evidence` `partial_release`. If the partial margin
     clears the thresholds but that guard fails the result is `ambiguous` (feed-forward kept) with
     both sets of figures in the reason; the whole-take rule does not then detect the other
     topology. If the partial margin does not clear the thresholds the whole-take rule applies
     unchanged. A ladder hold or `step_down` step B that does not compress (measured end GR of 1 dB
     or less) counts as a full release, not a partial one.
   - **Ambiguous otherwise:** the result is "ambiguous", the fit keeps feed-forward (today's
     behaviour), and the report says so and suggests declaring the topology.
   - **Cost:** auto roughly doubles the dynamic-fit time. A declared topology fits once.
4. **Report and summary.**
   - A "Topology" section shows: source (declared / detected / ambiguous); static RMSE FF/FB;
     dynamic validation RMSE FF/FB when both were fitted; the decision with its margin.
   - summary.json gets `topology` {value, source, static_rmse, dynamic_rmse, margin}, and
     `partial_rmse` {feedforward, feedback, seconds} and `evidence` (`partial_release` |
     `whole_take` | null); the section lists the partial-release figures when present.
   - The Results page shows "Topology: feedback (declared)" or similar in the existing summary
     text.
5. **Acceptance.**
   - **Synthetic ground truth.** Synthetic units are rendered from the model: FF single, FB single,
     FF opto, FB opto (levels and times like the LA-3A fit).
     - Declared runs recover the parameters, or the closed-loop GR RMSE is within the current
       FF-on-FF tolerances.
     - Auto picks FB for FB units and FF for FF units, or reports ambiguous; it never picks the
       wrong one.
   - **No change for feed-forward and old projects.** With topology `feedforward` declared, or
     absent on an FF-fitted project, results are identical to before for the existing test
     fixtures.
   - **LA3A plugin copy** (`scratch\rev8\userproj\LA3A Plugin`):
     - finalize with `feedback` declared, and with `auto`;
     - report FF vs FB closed-loop errors and the decision.
   - **Gates:** full suite, app build with 0 warnings, session and scenario selftests.

## Outdated probes on project open (2026-12-08)

- A take's `take.json` records the probe id and `library_version` (missing or 0 = 1). `ProbeLibrary::revisionOf (id)` (mirrors `wizard_engine.PROBE_REVISIONS`) gives the library version in which a probe's content last changed: `main` / `main_long` 4 (the top sweep steps clipped), `dynamics_generic` / `dynamics` 5 (partial-release ladder). A phase-2 take also has the version of its probe generation (`gen_N/.../library.json`); the smaller of the two counts.
- `SessionController::outdatedTakes()` lists active takes with a recording (Done, Failed or Analysing, not Pending) whose recorded version is below the probe's revision. References are never "recommended" (re-recording one re-records every phase-2 take of its mode).
- When an existing project opens and the session is idle, the wizard asks once per library version (`project.json` `probe_update_asked`) whether to update the plan and queue retakes. The message lists every outdated take in three groups: Recommended (`dynamics`), Optional (other non-reference takes, e.g. `main` takes recorded with the clipped sweep; retaking them affects no other take) and References (with the number of phase-2 takes each re-records). Buttons: "Update plan, queue recommended", "Also re-record the optional takes" (all three groups), "Not now"; with no recommended take an OK/Cancel "Re-record them" (optional + references). Every async step checks that the same project is still open. On yes it re-runs the plan, then `queueRetakes` marks only those takes Pending "retake required (probe updated)". Their recordings stay until the retake replaces them; every other take keeps its status.
- `loadSessionLibs` rejects a probe generation older than the revision of a phase-2 take that is still Pending or Failed ("the phase-2 probes predate the <probe> update"), so `refreshSessionProbes` makes a new `gen_N`. Done takes alone never trigger it. `queueRetakes` also drops a Ready generation at once when a reference is queued (phase-2 takes then wait for the reference, as after any reference retake) or when the loaded generation cannot serve a queued take; the old generation stays while a take.json points into it. Scenario `i` of `--selftest-scenarios` covers this.
