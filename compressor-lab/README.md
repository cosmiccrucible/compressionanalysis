# CompLens

CompLens measures an unknown compressor, fits a universal compressor model,
validates the fit against the original recording, and exports the result as
deployable HISE DSP code.

The tool is source agnostic. It works from a probe WAV and a rendered WAV, so it
can analyse a plugin, a hardware unit, a HISE network, or a synthetic reference
compressor with the same pipeline.

## Why a probe file

A compressor is a stateful, level-dependent, program-dependent system. A single
impulse or a single sine sweep is not enough. CompLens generates a deterministic
test programme, records exactly what the compressor was asked to do, and then
analyses the result against that timeline. This avoids unreliable assumptions
about test levels, latency, or the host's rendering path.

The probe includes:

- low-level noise for latency alignment and polarity;
- an RMS-referenced sine level reference;
- ascending and descending static staircases;
- a fine knee scan around the expected threshold;
- equal-RMS sine, triangle, square, two-tone and noise crest tests;
- short and long attack bursts;
- four release bursts with long recovery tails;
- octave-spaced sidechain tones from 40 Hz to 16 kHz;
- a slow up/down level sweep for apparent hysteresis;
- stepped sine distortion tests and low/high two-tone IMD tests;
- stereo linked/independent tests;
- a short programme-like noise section.

At 48 kHz the full probe is about three minutes. `--quick` reduces the durations
for iteration; use the full probe for a final model.

## Install

CompLens needs Python 3.10 or newer and numpy. No scipy, matplotlib, soundfile,
or plugin host is required.

Optional speed-up: `pip install numba` (or `pip install -e .[fast]`) compiles the audio-rate
compressor loop, about 20x faster (the first call in a process spends a few seconds compiling; the
result is cached on disk). Without numba, or with the environment variable `COMPLENS_NUMBA=0`,
the same loop runs in pure Python with identical results; the wizard works either way and does not
need a GPU.

```powershell
cd compressor-lab
python -m complens --help
```

On Windows the bundled DeepSeek runtime can run it directly:

```powershell
& "C:\Users\Administrator\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe" -m complens --help
```

The repository also ships `bin\complens.cmd` as a thin launcher.

## Workflow

### 1. Generate a probe

```powershell
python -m complens probe --out captures\la2a
```

This writes `probe.wav` (32-bit float), `probe.json` (the timeline) and
`settings.template.json`. Keep them together.

For a faster rough measurement:

```powershell
python -m complens probe --out captures\la2a --quick
```

For optical and vari-mu units with long recovery tails (LA-2A, Fairchild,
Tube-Tech, Manley):

```powershell
python -m complens probe --out captures\la2a --long-release
```

`--long-release` uses 15 s release tails and enables the programme-noise
section. See [`docs/EDGE_CASES.md`](docs/EDGE_CASES.md) for the LA-2A and
Fairchild capture plans.

For a unit whose release is comparable to the 1.2 s static step, use a slow
staircase. This is a diagnostic mode, not the default: it makes the probe about
nine minutes long.

```powershell
python -m complens probe --out captures\la2a --slow-static
```

### 2. Render it through the compressor

Import `probe.wav` into the DAW or plugin host, bypass all other processing,
and render the compressor output to `processed.wav` at the same sample rate and
channel count. Do not normalise, trim, time-shift, or resample. Offline bounce
is preferred. If the compressor has a dry/wet control, set it to 100 % wet.
If it has a bypass, leave it active (not bypassed).

The analyser detects and removes constant latency automatically. It reports the
latency and polarity in `analysis.json`.

### 3. Record the front-panel settings

`probe` writes `settings.template.json` next to the probe. Copy it to
`settings.json`, fill in the values, and leave it in the capture folder. The
analyser picks it up automatically; `--settings path.json` overrides it.

```json
{
  "threshold": -18.0,
  "ratio": 4.0,
  "attack_ms": 10.0,
  "release_ms": 120.0,
  "knee": 6.0,
  "makeup_db": 0.0,
  "detector": "peak",
  "topology": "feedforward",
  "sidechain_hpf_hz": null,
  "sidechain_lpf_hz": null,
  "stereo_link": "max"
}
```

The values are stored in `analysis.json` and shown in the HTML report. They are
your labels, not inputs to the DSP; the analyser still measures the actual
behaviour. They are what makes the batch control-law report meaningful.
`threshold`/`knee` and `threshold_db`/`knee_db` are both accepted by the batch
mapper.

Unknown values can be `null` or omitted entirely. The batch mapper ignores
blank and non-numeric entries, so a partial settings file is fine. Never guess
a value just to fill the file: a wrong label is worse than a blank one. The
analyser will still recover the actual ratio, threshold, knee, detector and
topology from the audio.

### 4. Analyse

```powershell
python -m complens analyze captures\la2a\probe.wav `
  captures\la2a\processed.wav `
  --out captures\la2a\analysis --export
```

Use `--profile la2a` (or `fairchild`, `fet`, `vca`) when exporting to get the
right control surface instead of the generic clone controls.

For a release-inclusive validation, add `--validate-seconds 0`. For the
waveform-level dynamic fitting stage (WP4), add `--fit-dynamics`:

```powershell
python -m complens analyze captures\bus\probe.wav `
  captures\bus\processed.wav `
  --out captures\bus\analysis --export --profile vca `
  --validate-seconds 0 --fit-dynamics
```

For amplifier isolation, render the same probe once more with the compressor
bypassed (or at minimum gain reduction) and pass it with `--bypass`:

```powershell
python -m complens analyze captures\la2a\probe.wav `
  captures\la2a\processed.wav `
  --bypass captures\la2a\bypass.wav `
  --out captures\la2a\analysis --export
```

Outputs:

- `analysis.json` - all measurements, confidence, fitted model, validation;
- `model.json` - the universal model on its own;
- `report.html` - a self-contained visual report;
- `hise/UniversalCompressor.h` - portable C++17 core;
- `hise/universal_compressor.h` - HISE SNEX node;
- `hise/universal_compressor.xml` - scriptnode network.

### 5. Inspect and refine

Open `report.html`. Check the static curve, knee, attack and release envelopes,
sidechain response, and distortion fingerprint. The validation section reports
how well the fitted model reproduces the measured recording.

If the result is poor, the most common causes are:

- the compressor was rendered with a different sample rate;
- the capture host reset the plugin state between chunks, producing a periodic
  release (see [Known traps](#known-traps));
- the host applied latency compensation and then trimmed the start;
- the compressor had a dry/wet mix below 100 %;
- the settings changed during the render;
- the probe was normalised or limited by the host.

### 6. Use the model in HISE

See `docs/HISE_INTEGRATION.md`. The short version:

1. Copy `hise/universal_compressor.h` to
   `DspNetworks/CodeLibrary/snex_node/universal_compressor.h`.
2. Copy `hise/universal_compressor.xml` to `DspNetworks/Networks/`.
3. Open the network in HISE, compile it, and wire it into a container.
4. Compile the network to C++ for the final plugin (or use the network
   directly during development).

SNEX is compiled to native code by HISE's C++ exporter. It is the recommended
deployment path because it is efficient and does not require rebuilding HISE.
The portable C++ header is for a custom HISE node, a project DLL, or another
host.

The generated portable C++17 core was compiled with MSVC 2022 (`/O2`) and
measured on 20 s of stereo 48 kHz programme material: **0.052 s**, or about
**384x realtime / 0.26 % of one core**. Its output matched the Python reference
with correlation 1.000000 and a maximum absolute difference of 8.4e-5.

The HISE SNEX path was also compiled into a network DLL with the HISE build in
this workspace and measured: **337x realtime** in 512-sample blocks / **400x**
for one large block, matching the Python reference with correlation 0.99996 and
a maximum difference of 0.0106. HISE wrapper and host buffer costs are
additional.

### Adjustable controls

The generated module is not a fixed preset. The default `clone` profile exposes:

`Threshold`, `Ratio`, `Knee`, `Attack`, `Release`, `Makeup`, `Mix`,
`Detector`, `Topology`, `SC HPF`, `SC LPF`, `Stereo Link`, `Output Drive`.

Other profiles replace this list. `la2a` exposes only `Input Drive`,
`Peak Reduction` and `Output Gain`; `fairchild` exposes input, threshold,
ratio, attack, release/time constant, output and stereo mode.

The native C++ class exposes the same values through its `Parameters` struct
and convenience setters (`setThresholdDb`, `setRatio`, `setKneeDb`,
`setAttackMs`, `setReleaseMs`, `setMakeupDb`, `setMix`, `setDetectorMode`,
`setTopology`, `setStereoLink`, `setSidechainFilter`, `setOutputStage`).

By default the export is a **clone**: the measured `over -> GR` curve and the
fitted sidechain/release personality are baked in, while threshold, attack,
release, makeup, mix, detector, topology, sidechain frequencies, stereo link
and output drive remain live. Ratio changes scale the measured curve and knee
changes blend towards the parametric knee, so the controls behave sensibly
without destroying the measured character.

If you need every control to be fully independent and textbook-exact, export
with `--parametric`. This drops the measured curve and uses a pure
threshold/ratio/knee gain computer:

```powershell
python -m complens export model.json --out hise_parametric --parametric
```

### Control profiles

Not every compressor has a ratio knob. Use `--profile` to select the control
surface that matches the hardware:

```powershell
# LA-2A: only input drive, peak reduction and output gain
python -m complens export model.json --out hise_la2a --profile la2a

# Fairchild-style vari-mu: input, threshold, ratio, attack, release,
# output and stereo mode
python -m complens export model.json --out hise_fairchild --profile fairchild

# Other profiles: clone, fet, vca
python -m complens export model.json --out hise_fet --profile fet
```

Hidden parameters stay at the fitted values. For an LA-2A this means ratio,
knee, attack and release are fixed to the measured personality and only the
three real controls are exposed. For a Fairchild, ratio and release/time
constant are real controls, but the measured curve and dual release table
still define the unit's character.

The profile is exported into the network XML, the SNEX `setParameter<P>` table
and the C++ `setParameter(int, float)` mapping.

## What is measured

| Area | Measurement | Output |
| --- | --- | --- |
| Topology | Feed-forward vs feedback static fit and residual margin | `static.topology`, confidence |
| Detector | Equal-RMS crest series, GR spread and correlation | peak / RMS / hybrid |
| Sidechain | Steady-state GR versus frequency, high-pass/low-pass fit | cutoff, Q, response |
| Attack | 10-90 % time and first-order tau for 5-500 ms bursts | table and envelope |
| Release | Single/two-exponential fit, 10-90 % decay, burst-length dependence | tau table, auto ratio |
| Knee | Threshold/ratio/width fit plus measured curve | knee dB, curve table |
| Ratio nonlinearity | Local d(GR)/d(level), measured curve | local ratio table |
| Hysteresis | Ascending vs descending staircase difference | apparent hysteresis dB |
| Amplifier stage | THD vs level, IMD, transfer fingerprint | distortion report |
| Stereo | Per-channel GR with asymmetric L/R material | linked / independent |
| Latency | FFT cross-correlation with fractional delay | samples and ms |

The report's `attack_ms` is the 10-90 % time (about 2.2 times the one-pole time
constant). The JSON model stores the time constant so the generated DSP has the
correct coefficient. `release_ms` is already a time constant.

### Threshold reference

A peak detector's threshold refers to waveform peak. For a sine, the equivalent
RMS threshold is about 3.01 dB lower. The report always states whether the
static fit is in `peak` or `rms` domain. This matters when comparing the fitted
value with a front-panel threshold marking.

### Amplifier isolation

The report separates three things:

1. gain-cell compression, measured from the gain reduction;
2. static amplifier distortion, measured below threshold or from a bypass
   capture;
3. combined distortion above threshold, reported as a fingerprint.

The fitted output-stage shaper is only inserted into the model when it can be
measured in a region where the gain cell is not moving. Otherwise CompLens
reports the distortion but does not double-apply it. For a rigorous separation,
record a second pass with the compressor bypassed or at minimum gain reduction
and add it as a reference capture (see `docs/METHODOLOGY.md`).

## Dynamics probe (programme-dependent release)

A second, separate probe measures how release depends on burst depth, burst
duration and earlier activity (SSL-style Auto, opto memory). `complens
probe-dynamics --out DIR [--model model.json] [--quick]` writes `probe.wav` and
`dynamics.json`; `complens analyze-dynamics probe.wav processed.wav --out DIR`
extracts per-segment gain-reduction envelopes, recovery times and descriptive
release fingerprints. It takes about 21.8 min (full) or 10.7 min (`--quick`) and
fits no model. See [docs/DYNAMICS_PROBE.md](docs/DYNAMICS_PROBE.md).

## Multi-setting captures

A single capture describes one front-panel setting. To characterise a ratio
knob, attack knob, or release switch, create one capture per setting, for
example:

```
captures/mycomp/ratio_2/
  probe.wav
  probe.json
  processed.wav
  settings.json   {"ratio": 2.0}
captures/mycomp/ratio_4/
  ...
```

`complens batch` analyses each folder and writes `batch.json` and `batch.csv`
with measured parameters next to the settings. The delta between the requested
setting and the recovered value exposes non-linear control laws. See
`complens batch --help`.

## VST3 validation

The `validation/` folder contains a capture runner for real plugins. It uses
the optional `pedalboard` host:

```powershell
python -m pip install pedalboard
python validation/run_vst_validation.py --force
```

The runner renders the probe, analyses each capture, writes an HTML report and a
HISE export per capture, and updates `../validation_runs/validation_summary.*`.
For the full-probe validation used below:

```powershell
python validation/run_vst_validation.py --force --fit-dynamics --validate-seconds 0
python validation/validate_model.py
```

`validation/validate_model.py` re-runs model-vs-capture validation over the whole
probe and writes `validation_runs/validation_report.md` with per-segment attack,
release and programme-noise metrics.

The current validation set is an LA-2A emulation (`LALA`), an 1176-style FET
compressor (`FetSnap`) and a VCA bus compressor with auto release
(`BUSTERse`). Results and per-capture reports are written to
`../validation_runs/`. See [`validation/README.md`](validation/README.md).

Real-plugin results, full 213 s probe, per-segment validation:

| Capture | Correlation | GR RMSE | Attack RMSE | Release RMSE | Quality |
| --- | ---: | ---: | ---: | ---: | --- |
| LALA medium | 0.985 | 0.68 dB | 2.24 dB | 0.84 dB | excellent |
| LALA heavy | 0.984 | 0.82 dB | 2.02 dB | 1.60 dB | excellent |
| FetSnap 10 dB | 0.985 | 0.56 dB | 2.87 dB | 0.24 dB | excellent |
| FetSnap 20 dB | 0.986 | 0.97 dB | 1.51 dB | 0.04 dB | excellent |
| BUSTERse fast | 0.974 | 0.62 dB | 1.12 dB | 0.37 dB | good |
| BUSTERse auto | 0.989 | 0.54 dB | 1.86 dB | 0.93 dB | excellent |

These numbers supersede the first validation set. The earlier BUSTERse result
(0.75 correlation, 2.7 dB GR RMSE) was dominated by a capture-host bug: the
renderer called the plugin once per 65536-sample chunk and pedalboard resets a
plugin on every call by default, so the compressor state was cleared every
1.37 s. See [Known traps](#known-traps) and `docs/METHODOLOGY.md`.

The remaining dynamic error is real: the LA-2A optical memory and the FetSnap
programme-dependent release are not fully reproduced by the release-state model.
The waveform optimiser (`--fit-dynamics`) reduces the attack/release envelope
error but does not turn those units into exact circuit models.

### Hardware captures

For remote analogue units, use the two economical session plans in
[`docs/HARDWARE_SESSION_PLAN.md`](docs/HARDWARE_SESSION_PLAN.md): a mono LA-2A
probe and a stereo SSL bus probe, with 4-6 captures per unit. Generate the
probes with:

```powershell
python validation/make_hardware_probes.py --out ..\validation_runs\hardware
```

The plans include a chain-only/bypass capture, a noise floor, a reference
setting and the structural extremes. They are deliberately not full factorial
grids.

## Self test

```powershell
python -m complens selftest --quick --out tests\selftest
```

This renders synthetic compressors with known parameters, runs the full
analyser, checks the recovered topology, detector, threshold, ratio, attack,
release and validation correlation, and writes reports and HISE exports for
inspection. It is not a substitute for testing against the real unit, but it
catches regressions in the measurement code.

## Design notes

- **No black-box plugin hosting.** The capture step is deliberately manual so
  the same tool works with hardware, VST, AU, AAX, and HISE.
- **No scipy dependency.** Fitting uses grid search, variable projection and
  normal equations.
- **The model is a superset, not a preset.** It supports feed-forward or
  feedback detection, peak or RMS, sidechain biquads, a measured gain curve,
  single, dual or memory-based auto release, a limiter/clipper/saturator output
  stage, and stereo linking.
- **The curve table is the universal part.** Threshold, ratio, knee and local
  ratio nonlinearity are all represented by one monotone `over -> GR` table.
  This avoids forcing every compressor into a textbook soft-knee formula. The
  analyser also fits a monotone local-ratio curve `R(over)` and integrates it;
  the integrated table is used when it reproduces the measurement at least as
  well as the direct table.
- **The auto release has explicit state.** `release_mode="auto"` keeps a fast
  and a slow release state plus a memory of how hard the unit has been driven.
  The memory is fitted from a matrix of burst lengths, not from one curve, so
  the release rate can change with programme history.
- **Waveform-level refinement is optional.** `--fit-dynamics` simulates the
  gain computer at control rate against the measured GR envelopes and refines
  attack, release and detector ballistics. A static-staircase guard rejects a
  fit that buys dynamic accuracy by making the static curve worse.

## Repository layout

```
complens/
  audio.py       WAV I/O, envelopes, alignment, spectral helpers
  signals.py     deterministic probe generator and manifest
  analysis.py    measurement and model assembly
  fit.py         static, exponential, sidechain and output-stage fitting
  fit_dynamics.py waveform-level attack/release refinement (WP4)
  model.py       universal compressor reference implementation
  export.py      portable C++, SNEX and scriptnode XML generation
  report.py      self-contained HTML/SVG report
  batch.py       multi-setting control-law analysis
  profiles.py    clone, la2a, fairchild, fet and vca control surfaces
  selftest.py    synthetic end-to-end checks
  cli.py         command line interface
tests/
  test_core.py   unit tests for I/O, fitting, model and export
validation/
  run_vst_validation.py  render + analyse the six VST3 captures
  validate_model.py      full-probe comparison report
  make_summary.py        summary table helper
  make_hardware_probes.py LA-2A / SSL bus hardware probe generator
docs/
  METHODOLOGY.md
  HISE_INTEGRATION.md
  EDGE_CASES.md
  HANDOFF.md
  HARDWARE_SESSION_PLAN.md
examples/
  demo_report.html
  demo_analysis.json
  demo_model.json
  hise_demo/
```

## Known traps

- **Plugin state is not preserved by default in pedalboard.** `Plugin.__call__`
  has `reset=True` by default. Render a multi-chunk capture with
  `reset=False`, or the compressor restarts at every chunk boundary. This was
  the single largest error in the first validation set.
- **The knob is not the model.** A front-panel attack or release marking can be
  a program-dependent control, a normalized value, or an internal calibration.
  Compare measured behaviour, not printed numbers.
- **Hybrid detector.** The report can classify a unit as `hybrid`, but the
  runtime model has only a peak and an RMS detector. The static curve is fitted
  in the domain of the detector the model will use; fitting a hybrid unit in the
  RMS domain and then running a peak detector over-compresses by about 3 dB.
- **Auto-makeup is a level effect.** For an 1176-style unit the output can rise
  as gain reduction increases. The attack/release envelopes remove this term
  from the level; otherwise fast bursts report negative gain reduction.
- **Topology from the static curve alone is ambiguous.** A feed-forward soft
  knee can approximate a feedback curve. Use the reported margin as confidence,
  not proof.
- **Validation excerpt length matters.** A 60 s excerpt covers the static,
  knee, crest and attack tests. Release and programme-noise behaviour is only
  included with `--validate-seconds 0`.

## Status and limits

This is a measurement and system-identification toolkit, not a magic "clone any
plugin" button. The model captures the dominant static and dynamic behaviour
well. It does not model every possible circuit: transformer hysteresis,
frequency-dependent feedback, oversampling, internal sidechain EQ curves with
multiple bells, and sample-rate-dependent aliasing are reported or approximated,
not perfectly reproduced. Use the report's validation metrics to decide whether
the clone is good enough for the intended source material. The full-probe
validation is deliberately strict: optical and FET programme-dependent release
remain approximations even when the output correlation is above 0.98.
