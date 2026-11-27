# Edge-case compressors: LA-2A, Fairchild and variable-mu designs

The generic CompLens model already covers feed-forward/feedback topology,
peak/RMS detection, sidechain filtering, a measured gain curve, program-dependent
release and an output saturator. Units such as the LA-2A and Fairchild 660/670
need a few additional ideas because their controls and non-linearities do not
map cleanly onto a textbook threshold/ratio/attack/release compressor.

## What is different

### LA-2A style optical compressor

- The front panel has no ratio, attack or release control. Compression amount is
  set by drive / peak reduction and the output level by gain.
- The T4 electroluminescent cell is a memory device. Its attenuation depends on
  light history, not only on the instantaneous sidechain level.
- Release is strongly program dependent: a fast initial recovery followed by a
  long slow tail. The exact split depends on how long and how hard the cell was
  driven.
- The effective ratio is not constant. It rises with gain reduction, and the
  knee is soft and level-dependent.
- The sidechain is normally feedback: the cell is driven from a point that
  follows the gain cell, so the loop closes around the optical attenuator.

The generic static curve table captures the average gain law. The missing part
is a stateful release model and a control profile that exposes drive and output
instead of ratio/attack/release.

### Fairchild 660/670 style variable-mu compressor

- The gain element is a remote-cutoff tube. Its gain law is smooth and
  compressive over a wide range, with a soft knee and a ratio that depends on
  the control voltage and therefore on the programme.
- It is a feedback compressor. The sidechain amplifier drives the variable-mu
  grids, and the loop includes transformer phase shift and tube non-linearity.
- Ratio, threshold and input drive interact. A ratio setting is not a clean
  slope control; it changes the operating point and the harmonic content.
- The time-constant switch selects different attack/release networks. Some
  settings are deliberately programme dependent.
- The 670 adds stereo/dual-mono/latched operation and a matrix of channel
  linking modes.
- Tube and transformer distortion change with gain reduction. Distortion is not
  a fixed output-stage shaper; it is part of the gain-cell behaviour.

## Model extensions needed

### 1. Control profiles

Add a profile layer that decides which controls are exposed and what they mean:

| Profile | Exposed controls | Fixed behaviour |
| --- | --- | --- |
| `clone` | threshold, ratio, knee, attack, release, makeup, mix, detector, topology, sidechain, stereo, drive | measured curve and release |
| `la2a` | input drive, peak reduction, output gain | feedback, optical curve, dual release |
| `fairchild` | input, threshold, ratio, attack, time constant, output, stereo mode | vari-mu curve, feedback, GR-dependent saturation |
| `fet` | input, threshold, ratio, attack, release, output | feed-forward, fast detector |
| `vca` | threshold, ratio, knee, attack, release, makeup | clean gain cell |

The profile is metadata, not a different DSP engine. It selects defaults,
parameter labels, ranges and which values are live. Hidden values stay at the
fitted settings.

For LA-2A, the ratio, knee, attack and release parameters should be fixed or
hidden. The live controls are input drive / peak reduction and output gain.
In the `la2a` profile, Peak Reduction is mapped to the model threshold: lowering
it increases gain reduction. This is a behavioural mapping, not a simulation of
the T4 bias voltage, but it gives the correct control direction and range.
For Fairchild, ratio and time constant are live, but the fitted curve and
release table still define the personality.

### 2. True dual-stage release

The current model supports a measured release table and an effective
program-dependent tau. A proper optical/vari-mu model needs two states:

```
fast envelope + slow envelope + memory/hold
release(t) = w(t) * fast(t) + (1 - w(t)) * slow(t)
```

where `w` depends on how long the cell was driven and on the current gain
reduction. The fast and slow taus come from the release tests. The crossfade
comes from comparing short and long bursts.

This also covers the Fairchild time-constant switch: each switch position gets
its own fast/slow pair and crossfade curve.

Status: the model now implements `release_mode="auto"`: two release states plus
a memory of recent gain reduction, with a fitted memory time, depth and curve.
It is selected automatically when it beats the single/dual description by at
least 30 % on the burst matrix. In the current validation set all six captures
select `single` once the release envelope is smoothed; the auto state remains
available for units with a clear burst-length dependence. A full optical-cell
(light-history) model is still future work.

### 3. Gain-cell distortion versus gain reduction

The current distortion test measures THD versus input level. For a vari-mu or
optical gain cell, distortion changes with **gain reduction**, not just level.
Add a measurement that holds the output level roughly constant while changing
drive, so the gain cell moves through its operating range:

- set a tone at a fixed output level;
- vary input drive / peak reduction in steps;
- measure THD and IMD at each gain-reduction amount;
- fit a `GR -> harmonic profile` table.

The model then applies a gain-cell shaper whose drive is a function of GR,
separate from the fixed output-stage shaper. That is the correct place for
Fairchild tube/transformer colour and for the LA-2A cell's own non-linearity.

### 4. Feedback loop frequency response

The current feedback model uses a one-sample delay. A tube feedback loop has
transformer phase shift and a limited loop bandwidth. For most static and slow
dynamics this is fine, but fast attacks and high ratios can show overshoot or
ringing that the one-sample loop does not reproduce.

Add a loop filter measured from the step response: a first-order or biquad
low-pass in the feedback path, plus an optional loop delay. Fit it from the
overshoot and settling of the attack/release envelopes.

### 5. Sidechain transformer and stereo matrix

A Fairchild-style sidechain can have low-frequency emphasis, transformer phase
shift and a stereo matrix. The current sidechain supports two biquads and
max/mean/independent linking. Add:

- sidechain low-frequency shelf/peak;
- sidechain all-pass/phase;
- stereo modes: linked, dual mono, latched, mid/side.

The sidechain tone test already gives the magnitude response. Phase can be
estimated from the attack timing on asymmetric waveforms if needed.

### 6. Long release capture

The default probe uses a 3 s release tail. Optical units can have a slow tail of
10 s or more. Add a `--long-release` probe option with 12-20 s tails and a
30 s low-level recovery section. Without it, the slow tau is truncated and the
model will sound too fast on sustained material.

### 7. Optical hysteresis and memory

The T4 cell has memory. A slow up/down level sweep with long dwell times can
measure the loop, but a single staircase conflates hysteresis with release.
Add a dedicated test:

- hold a level for 10 s;
- step up, hold, step down, hold;
- repeat at several levels;
- fit a two-state memory model or a `GR -> release-rate` map.

The current `hysteresis_db` report is a conservative indicator, not a model.

## Capture plans

### LA-2A

1. Fix output gain. Capture the probe at three peak-reduction settings, for
   example low, medium and high.
2. Use a long-release probe (12-20 s tails).
3. Add a slow 0.1-0.25 dB/s level sweep with 20 s dwell at the extremes.
4. Add a programme-noise section with 10 s pauses.
5. Record `settings.json` with `peak_reduction`, `output_gain` and any input
   trim. Leave ratio, attack, knee and topology blank.
6. Run `complens batch`. Expect the measured equivalent ratio, threshold and
   release taus to move with peak reduction.
7. Build the clone from one representative setting, expose drive and output,
   and hide ratio/attack/release.

### Fairchild 660/670

1. Capture a grid of threshold/ratio settings, then a grid of time-constant
   switch positions.
2. Use long release tails and programme noise.
3. Capture stereo modes with the asymmetric L/R and noise tests.
4. Add a drive sweep at fixed output to measure GR-dependent THD.
5. Record `settings.json` with threshold, ratio, attack, release/time constant,
   input and output.
6. Fit the dual release states per time-constant position.
7. Validate on a 30-60 s programme-like passage, not only on the probe.

## What the current tool already provides

- feedback topology detection and fitting;
- measured static curve table, which captures a variable-mu gain law better
  than a fixed ratio;
- program-dependent release table and auto-release ratio;
- sidechain high-pass/low-pass fit;
- output-stage distortion fingerprint and optional bypass isolation;
- stereo linked/independent detection;
- batch mapping from front-panel settings to measured behaviour.

The missing pieces are the control profile, true dual-stage release, GR-dependent
gain-cell distortion and long-tail capture. Those are the next implementation
priorities.

## Current implementation status

Implemented:

- `--long-release` and `--slow-static` probe options;
- control profiles (`clone`, `la2a`, `fairchild`, `fet`, `vca`);
- dual-stage release in the Python model, portable C++ and SNEX;
- auto/programme-dependent release with a memory state in all three
  implementations;
- profile-specific network XML and `setParameter` mappings;
- settings metadata and batch control-law mapping;
- a monotone local-ratio gain law and a waveform-level dynamics optimiser.

Still to do:

1. GR-dependent distortion measurement and gain-cell shaper.
2. Feedback loop filter/delay fitting for tube loops.
3. Fairchild time-constant discrete tables and stereo modes beyond
   max/mean/independent.
4. Optical hysteresis/memory state model beyond the release memory state.
5. Validation of each profile against real hardware captures.

## Validation findings

Three real VST3s were captured and analysed: LALA (LA-2A), FetSnap (1176-style)
and BUSTERse (VCA bus with auto release). See `validation/README.md` and
`../validation_runs/`.

The first validation set was corrupted by a capture-host bug: the renderer
reset the plugin at every 65536-sample chunk, which produced a periodic gain
release. After fixing that (see `docs/METHODOLOGY.md`, "Capture host state") and
validating over the full 213 s probe:

- LALA at moderate peak reduction: feed-forward, hybrid detector, correlation
  0.985, GR RMSE 0.68 dB.
- LALA at high peak reduction: correlation 0.984, GR RMSE 0.82 dB. The old
  6.7 dB result was a capture artifact, not a real model failure.
- FetSnap: feed-forward, very fast attack, 0.985-0.986 correlation and
  0.56-0.97 dB GR RMSE. Its static curve still needs the `auto_makeup` term
  because output level rises with drive.
- BUSTERse: 0.974-0.989 correlation and 0.52-0.62 dB GR RMSE. The broad soft
  knee and the Auto/Fast release switch are reproduced well once the state is
  preserved. The earlier "needs work" conclusion was wrong.

The remaining full-probe error is in the time-domain envelopes: the LA-2A
optical memory and the FetSnap programme-dependent release are approximated,
not simulated at circuit level. Global correlation above 0.98 does not mean the
release tail is identical.

## Suggested order of work

1. Add the dedicated long-dwell optical memory test and fit a two-state
   hysteresis/light-history model.
2. Add a GR-dependent distortion measurement and gain-cell shaper.
3. Add feedback loop filter/delay fitting.
4. Add Fairchild time-constant tables and stereo modes.
5. Validate each profile against a real capture before calling it a clone.
