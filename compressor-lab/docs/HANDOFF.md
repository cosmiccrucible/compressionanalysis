# CompLens handoff and improvement plan

This document is for the next agent. It assumes no prior conversation context.
It records what changed in the model-v2 phase, the capture bug that invalidated
the first validation set, and what is still worth doing.

## 1. What exists now

CompLens is a Python toolkit that:

- generates a deterministic measurement probe (fast, slow-static and
  long-release variants);
- analyses an input/output WAV pair from any compressor;
- fits a universal compressor model;
- validates the model against the capture, over a 60 s excerpt or the full
  probe, with global and per-segment metrics;
- refines attack/release/detector parameters against the measured gain-reduction
  envelopes (`--fit-dynamics`);
- exports a portable C++17 core, a HISE SNEX node and a scriptnode network;
- supports control profiles for clone, LA-2A, Fairchild, FET and VCA units;
- renders VST3 plugins through the optional `pedalboard` host.

The main entry point is `python -m complens` from `compressor-lab/`.

Important files:

| File | Purpose |
| --- | --- |
| `complens/signals.py` | Probe generation and manifest, slow-static mode |
| `complens/audio.py` | WAV I/O, alignment, envelopes, spectral helpers |
| `complens/analysis.py` | Measurement pipeline, model assembly, validation |
| `complens/fit.py` | Static, ratio-curve, exponential and auto-release fits |
| `complens/fit_dynamics.py` | Control-rate waveform/envelope optimiser |
| `complens/model.py` | Universal compressor reference implementation |
| `complens/export.py` | C++, SNEX and network XML generation |
| `complens/profiles.py` | Control surfaces for different compressor families |
| `complens/report.py` | Self-contained HTML/SVG report |
| `complens/plugin_host.py` | Optional VST3 capture host (state-safe) |
| `validation/run_vst_validation.py` | Real-plugin capture and analysis runner |
| `validation/validate_model.py` | Full-probe comparison report |
| `validation/make_hardware_probes.py` | LA-2A / SSL bus hardware probe generator |
| `docs/METHODOLOGY.md` | Measurement methodology |
| `docs/EDGE_CASES.md` | LA-2A, Fairchild and vari-mu design notes |
| `docs/HARDWARE_SESSION_PLAN.md` | Remote LA-2A and SSL bus capture plan |

Current tests:

```powershell
python -m unittest discover -s tests -p 'test_*.py' -q   # 17 tests
python -m complens selftest --quick --out tests/selftest  # 14/14 checks
```

## 2. The critical finding: the capture host was resetting the plugin

The first validation set concluded that BUSTERse exposed a model weakness. That
conclusion was wrong. `pedalboard.Plugin.__call__` has `reset=True` by default.
The old `render_vst3` looped over 65536-sample chunks and called the plugin once
per chunk, so the compressor state was cleared every 1.37 s. The capture
contained a periodic gain release, which looked exactly like program-dependent
behaviour and corrupted the static curve, the release fit and the validation
correlation.

`render_vst3` now resets once and passes `reset=False` on every subsequent
block. Every external capture workflow must preserve state the same way. If a
capture shows a periodic release whose period equals the host chunk size, fix
the host before touching the model.

The fix also changed the best-fit topology of LALA from feedback to
feed-forward and removed the LALA-heavy 6.7 dB GR error. Do not compare results
against the pre-fix numbers.

## 3. Validation state

The validation WAVs are not checked in. Recreate them with:

```powershell
python validation/run_vst_validation.py --force --fit-dynamics --validate-seconds 0
```

Full 213 s probe, per-segment validation, with `--fit-dynamics`:

| Capture | Correlation | GR RMSE | Attack RMSE | Release RMSE | Quality |
| --- | ---: | ---: | ---: | ---: | --- |
| LALA medium | 0.985 | 0.68 dB | 2.24 dB | 0.84 dB | excellent |
| LALA heavy | 0.984 | 0.82 dB | 2.02 dB | 1.60 dB | excellent |
| FetSnap 10 dB | 0.985 | 0.56 dB | 2.87 dB | 0.24 dB | excellent |
| FetSnap 20 dB | 0.986 | 0.97 dB | 1.51 dB | 0.04 dB | excellent |
| BUSTERse fast | 0.974 | 0.62 dB | 1.12 dB | 0.37 dB | good |
| BUSTERse auto | 0.989 | 0.54 dB | 1.86 dB | 0.93 dB | excellent |

The global metrics are strong for all six. The remaining error is real and is
concentrated in the time-domain envelopes: the LA-2A optical memory and the
FetSnap programme-dependent release are approximated by the release-state model,
not simulated at circuit level. A global correlation above 0.98 does not mean
the release tail is identical; use the per-segment table in
`validation_runs/validation_report.md`.

## 4. What the model-v2 phase implemented

### WP1 - Slow static capture

`ProbeConfig(slow_static=True)` and `complens probe --slow-static` use 6 s
static steps and 2 s gaps (about nine minutes of probe). This is useful for
optical/vari-mu units and as a diagnostic. It is not needed for the BUSTERse
VCA once the capture host preserves state: the default staircase gives about
0.07 dB static fit RMSE, the slow staircase about 0.19 dB.

### WP2 - Auto-release state

`CompressorParams.release_mode="auto"` adds:

```text
release_fast_ms, release_slow_ms
release_memory_ms, release_auto_depth, release_auto_curve
```

The model keeps two release states and a memory of recent gain reduction. The
memory selects the mix between fast and slow. It is fitted from the whole burst
matrix (50/200/1000/2000 ms) in `fit.fit_auto_release`, and selected only when
its residual is at least 30 % lower than the best single/dual description. In
the current validation set all six captures select `single` after the release
envelope is smoothed; the auto state remains available for units with a clear
burst-length dependence. The C++ and SNEX exports carry the same state
(`releaseAuto`, `releaseMemoryMs`, `releaseAutoDepth`, `releaseAutoCurve`,
`memory`/`mem0`/`mem1`).

### WP3 - Local-ratio gain law

`fit.fit_ratio_curve` differentiates the measured `over -> GR` table into a
local ratio `R(over)`, enforces a monotone ratio, smooths it, and integrates it
back to GR. The integrated table is used only when its residual is no worse than
the direct table; the report records which gain law was used. This removes the
noisy derivative and gives a physically meaningful ratio at every level without
a high-order polynomial.

### WP4 - Waveform optimiser

`complens/fit_dynamics.py` simulates the gain computer at control rate
(default 2 kHz) against the measured GR envelopes of the attack bursts, release
tails and programme-noise section. Coordinate descent in log-time refines
attack, release, memory and detector ballistics. A static-staircase guard
rejects a fit that buys dynamic accuracy by making the static curve carry over
between steps. Enable with `--fit-dynamics`.

### WP5 - Full validation

`_validate_model` now reports:

- global output correlation and RMSE;
- steady-segment GR RMSE and max error;
- attack-envelope RMSE and correlation per burst;
- release-envelope RMSE, offset-free shape RMSE and correlation per burst;
- programme-noise short-time GR RMSE and correlation;
- the validation excerpt length and whether it is the full probe.

`validation/validate_model.py` re-runs this from a saved analysis and writes
`validation_runs/validation_report.md`.

### WP6 - HISE export

The generated C++ and SNEX include the auto-release fields and state. The
profile parameter order is unchanged; the new values are hidden/baked. The
generated headers are structurally tested (brace balance, no duplicate
declarations, one `float over =` in SNEX).

SNEX has now been compiled and exercised with the HISE build in the workspace
(HISE 2024 `HISE.exe` + MSVC 2022). The first compile exposed three
compatibility requirements that the structural tests did not catch:

1. The network's root container ID must equal the network/file name, but the
   inner SNEX node ID must be unique. The old XML used the same ID for the
   network, root container and child, and HISE rejected it with
   `duplicate ID: universal_compressor`.
2. A static SNEX wrapper calls `handleHiseEvent(HiseEvent&)` even for an
   effect node. The generated node must provide it.
3. The same wrapper also calls `processFrame(...)`. The generated node now
   factors its per-sample logic into `processSample()` and provides both
   `process()` and `processFrame()`.

After those fixes, HISE `compile_networks` generates the network C++ and MSBuild
produces `DemoProject2.dll`. The DLL loads, registers one node
(`universal_compressor`) and processes audio. On 20 s of stereo 48 kHz
programme material it matched the Python reference with correlation 0.99996,
maximum absolute error 0.0106 (at a 4 kHz burst onset) and RMS error 0.0023.
The small residual is float/SNEX `Math` precision, not a structural error.
Throughput was 337x realtime in 512-sample blocks (0.30 % of one core) and about
400x for one large block.

The test project is `hise_test_project/` in the workspace root. It contains the
generated XML/SNEX, the compiled DLL and a test-only `complens_process` export
that was added to the generated `Main.cpp` for the direct audio comparison. A
normal HISE deployment does not need that export.

The portable header was also compiled with MSVC 2022 (`/O2 /std:c++17`), which
caught two real generator bugs:

1. `_f()` emitted invalid C++ literals such as `0f` and `1f` instead of
   `0.0f` and `1.0f`.
2. `Parameters` used `outputGainDb` in `processBlock` and `setMakeupDb` but
   never declared it.

Both are fixed and covered by a regression test. A 20 s stereo programme
processed through the compiled header matched the Python reference with
correlation 1.0 and a maximum absolute difference of 8e-5 (float32 rounding).
See the "DSP performance" section below.

### DSP performance (measured)

The portable C++17 header, generated from the BUSTERse model (64-point measured
curve, one sidechain high-pass, peak detector, single release), was compiled
with MSVC 2022 `/O2 /std:c++17` and run on 20 s of stereo 48 kHz programme-like
material:

```text
portable C++: audio 20.0 s, median 0.052 s
              realtime factor 384x, one core 0.260%

HISE SNEX DLL (512-sample blocks): 0.059 s
              realtime factor 337x, one core 0.297%

HISE SNEX DLL (one large block): 0.050 s
              realtime factor 400x, one core 0.250%
```

The same signal through the Python reference took 2.9 s (6.9x realtime), so the
compiled paths are about 50-58x faster. The portable output matched Python to
correlation 1.000000 / 8.4e-5 maximum error; the SNEX output matched to
0.99996 / 0.0106 maximum error. The larger SNEX residual is at a burst onset
and is consistent with float/`Math.exp` precision rather than a logic error.

These are single-machine measurements of the DSP core. They do not include the
HISE wrapper, host buffer copies, parameter modulation or UI. They leave enough
headroom that the 64-point linear curve search is not a practical bottleneck; a
binary search or dense lookup table is available for a low-power target.

## 5. Remaining work

### High value

1. **Optical memory model.** The release-state model is a good approximation,
   but the LA-2A release still has a 0.8-1.6 dB envelope RMSE and a 3.6 dB
   programme RMSE. Add the long-dwell hysteresis test from
   `docs/EDGE_CASES.md` and fit a two-state light-history model.
2. **Programme-noise fit for the auto state.** The current auto parameters come
   from the burst matrix. Fit the memory state against the programme-noise
   section too; the BUSTERse programme RMSE is 3.4-3.8 dB and the LA-2A
   programme RMSE is 3.6 dB.
3. **GR-dependent distortion.** Hold output level and sweep drive, then fit THD
   against gain reduction. This is the Fairchild/LA-2A colour that a static
   output-stage shaper cannot represent.

### Medium value

4. Feedback loop filter/delay for tube loops.
5. Fairchild time-constant tables and extra stereo modes.
6. An AM-sweep detector test to identify the RMS window directly.
7. Lookahead detection.

### Hardware sessions

`docs/HARDWARE_SESSION_PLAN.md` contains the economical LA-2A and SSL bus
capture plans, and `validation/make_hardware_probes.py` generates the two
probes. The plans use 4-6 captures per unit plus a chain-only pass, not a full
grid. Read the session checklist before booking time: warm-up, chain gain,
noise floor and bypass captures matter more than the number of settings.

## 6. Known traps

- `pedalboard` resets a plugin on every call by default. Reset once, then
  `reset=False`. See section 2.
- `auto_makeup` is a static level effect. It must be removed from the
  attack/release envelope (divide by `1 - auto_makeup`) or an 1176-style unit
  reports negative gain reduction. The analyser smooths the envelope after the
  correction so it does not amplify noise.
- `hybrid` is a report classification, not a model detector. The runtime has
  peak and RMS only. The static curve is fitted in the domain of the detector
  the model will use; fitting a hybrid unit in the RMS domain and running a peak
  detector over-compresses by about 3 dB.
- Topology identification from the static curve alone is ambiguous. Report the
  margin, do not overclaim.
- The BUSTERse threshold knob (-6 dB) does not equal the measured probe-domain
  threshold (-32 dB). The plugin has internal gain/calibration. Compare
  behaviour, not knob numbers.
- `validation_runs` has no WAVs checked in. Use `--force` to regenerate.
- The Windows VST3 bundles load only via the inner
  `Contents/x86_64-win/*.vst3` binary. `plugin_host.py` handles this.
- MSVC 2022 and a HISE 2024 build are available in this workspace. The portable
  C++ header compiles and runs at about 384x realtime (0.26 % of one core); the
  HISE SNEX network compiles to a DLL and runs at about 337-400x. Compile both
  after any exporter change: structural tests missed invalid literals, a missing
  `outputGainDb` field, duplicate HISE node IDs, and the required
  `handleHiseEvent` / `processFrame` callbacks.
- All text files must remain ASCII.

## 7. Definition of done for model v2

- `python -m unittest ...` passes. (17/17)
- `python -m complens selftest --quick` passes 14/14.
- LALA medium and FetSnap retain correlation >= 0.98 and GR RMSE <= 1.0 dB.
  (LALA 0.985/0.68, FetSnap 0.985/0.56 and 0.986/0.97)
- BUSTERse Auto and Fast reach correlation >= 0.90 and GR RMSE <= 1.5 dB on a
  full-probe validation. (0.989/0.54 and 0.974/0.62)
- The report states which validation excerpt was used. (yes)
- HISE C++ and SNEX exports generate without duplicate fields; the portable C++
  header compiles with MSVC and matches the Python reference; the HISE SNEX
  network compiles to a DLL, registers the node and processes audio.
  (C++ compiled and numerically verified; SNEX compiled and exercised with HISE)
- The README and validation summary are updated with the new numbers. (yes)

## 8. First session checklist for the next agent

1. Read this file, `docs/METHODOLOGY.md`, `docs/EDGE_CASES.md` and
   `validation/README.md`.
2. Run the unit tests and synthetic self test.
3. Re-render the captures if the WAVs are absent:
   `python validation/run_vst_validation.py --force --fit-dynamics --validate-seconds 0`.
4. Open `validation_runs/validation_report.md` and look at the per-segment
   release and programme rows, not only the global correlation.
5. For the optical work, add the long-dwell test before adding DSP. The current
   auto state is fitted from the burst matrix; a memory model needs its own
   excitation.
6. Keep the old `single`, `program` and `dual` modes working. New fields must
   stay optional and default to the old behaviour.
7. Re-run all six captures and update the summary after any model change. Do
   not compare against the pre-host-fix numbers.
