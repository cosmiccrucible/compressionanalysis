# Remote hardware session plan: LA-2A and SSL bus compressor

This is a capture plan for Access Analog sessions. It is deliberately smaller
than a full characterisation: one compact probe per unit and 4-6 captures per
unit. The goal is one strong model at a musical reference setting, plus enough
extremes to check the control laws and the mode switches.

Generate the probes with:

```powershell
python validation/make_hardware_probes.py --out ../validation_runs/hardware
```

That writes `la2a/probe.wav` (mono) and `ssl_bus/probe.wav` (stereo), their
manifests, and `capture_plan.json`. The script only generates probe files; it
does not contact the service.

## 1. Economy rules

1. **One unit at a time.** Do not spread a session across many units. The
   LA-2A and the SSL bus need different probes and different questions.
2. **Build the clone from one reference capture.** The other captures are for
   control-law checks and structural confirmation, not for fitting a global
   grid.
3. **Vary one control at a time.** A full factorial is a waste of session time.
   The model's continuous parameters interpolate between a reference and the
   extremes.
4. **Always capture the chain.** A bypass/chain-only pass is mandatory for
   hardware. It measures converter/preamp colour, latency, noise and gain.
5. **Capture a noise floor.** Ten seconds of silence through the chain tells
   you whether the low-level release carrier is usable.
6. **Prepare everything before paying for studio time.** Generate the WAVs,
   print the settings sheets, label the capture folders, and test the analysis
   on an existing capture.

### Fixed-threshold units (LA-2A, 1176, Distressor)

Some popular compressors have no threshold control. Their internal threshold is
fixed, and the operating point is set by **input drive**:

| Unit | Operating-point control | Output control | Fixed/baked |
| --- | --- | --- | --- |
| LA-2A | Peak Reduction (sidechain bias) | Gain | threshold, ratio, attack, release, soft knee |
| 1176 | Input | Output | threshold; attack/release are fixed on some models and knobs on others |
| Distressor | Input | Output | threshold; ratio/attack/release are real controls |

Consequences for the capture plan:

- **Do not list a threshold knob for these units.** Vary the drive control
  instead: Peak Reduction on the LA-2A, Input on the 1176 and Distressor.
- The fitted `threshold_db` in the analysis is an **equivalent
  detector-domain threshold at the probe's calibration**, not a front-panel
  value. There may be no knob to compare it with.
- Keep the output control fixed across the set where possible. If a high-drive
  capture would clip the chain, reduce the chain input or the output control
  and record what changed; do not let the unit clip.
- Input drive and output gain are not fully independent in the model. A single
  capture can identify the gain law and the makeup, but not a separate
  input-stage versus output-stage operating point. That is fine for the basic
  clone; a two-dimensional input/output grid is only needed if you are
  isolating input-stage saturation.
- For the 1176, ratio buttons and (on variable models) attack/release are real
  controls; capture their extremes. For the Distressor, ratio, attack, release
  and detector mode are real controls.

### Separate input-stage NAM or saturation module

The analyser assumes the probe WAV is the signal entering the compressor model.
A NAM before the model changes level, waveform and crest factor, so the NAM's
gain and saturation must not be left inside the compressor fit. Decide which
case applies before the session:

| Case | Capture | Analysis input | DSP cascade |
| --- | --- | --- | --- |
| NAM is an **addition before** the unit (preamp, console, etc.) | probe -> NAM -> unit | the NAM's output | NAM -> compressor, with a level trim |
| NAM models the **unit's own input stage** | probe -> unit (the input stage is inside the unit) | the NAM's output, or the raw probe with no separate NAM | NAM -> compressor only if fitted on the NAM output |
| NAM is an **output stage** after the unit | probe -> unit | the raw probe | compressor -> NAM; disable the compressor output stage if it covers the same nonlinearity |

Rules:

- **Do not add a separate input-stage NAM to a model fitted on the raw unit
  capture.** The fit already contains the unit's input stage. Cascading the NAM
  again double-counts the saturation and shifts the threshold.
- If the NAM is part of the capture chain, use its output as the probe for
  `analyze_capture`. The manifest's nominal levels are labels; the analyser
  measures the actual audio. Time-align the NAM output to the unit output
  first.
- Calibrate levels. The compressor model's `threshold_db` is relative to its
  input. The NAM output must match the level used during fitting; add a trim
  and verify with a sine at the reference setting.
- Set the compressor model's `input_gain_db` to 0 if the NAM already provides
  the input gain. Keep `makeup_db` and `auto_makeup` only for the unit's own
  output stage.
- Disable the compressor model's `output_stage` if the NAM models the same
  output saturation. Keep it if the NAM is input-only.
- Re-check the detector and attack/release after inserting the NAM: a
  nonlinear input stage changes crest factor and can change a peak/RMS
  classification or the measured attack.
- If you can capture both the unit alone and NAM -> unit, compare them. If they
  differ audibly, the NAM is not accurate enough to deconvolve the input stage
  from the compressor fit.

For the LA-2A specifically, the input stage is part of the unit. A capture of
the unit already includes it. Only add a separate NAM if you are fitting the
compressor on the NAM's output; otherwise let the compressor model absorb the
input stage and do not cascade a second one.

## 2. Shared session checklist

Before the session:

- Confirm the exact chain: preamp, converter, any EQ/compressor, and whether the
  unit can be bypassed or set to minimum gain.
- Confirm sample rate (48 kHz is preferred) and that no normalisation or
  limiting is applied.
- Ask the operator to warm up tubes/optical cells before your slot, or budget
  20-30 minutes.
- Set the chain gain so the probe's loudest bursts peak around -6 to -3 dBFS at
  the recorder. The probe uses -12 dBFS burst level to leave headroom; do not
  raise it unless you have confirmed the chain has headroom.
- Bring a folder naming convention:

```text
la2a/
  c0_chain/
  c1_compress_pr50/
  c2_compress_pr70/
  c3_limit_pr50/
  c4_repeat/
ssl_bus/
  c0_chain/
  c1_ref_4to1_10ms_auto/
  ...
```

During the session, for every capture:

1. Set the knobs, photograph the front panel, and record the exact values in
   `settings.json`.
2. Play the probe, record the output, and check the peak meter. If anything
   clips, stop and reduce the chain gain rather than changing the unit's
   controls.
3. Save the raw recorded WAV immediately. Do not trim, normalise or resample.

After the session:

- Back up the raw files before analysis.
- Analyse the reference capture first. If its validation is poor, diagnose the
  chain/noise/clipping before spending more session time.

## 3. LA-2A

### Why it is hard

- The T4 cell is a memory device: release depends on how long and how hard the
  cell was driven, not just the current level.
- There is no ratio, attack, release or threshold control. Peak Reduction is the
  operating-point control; the threshold is fixed internally. The model has to
  infer an equivalent threshold, effective ratio and two-stage release from the
  audio.
- The unit is mono and has a high-impedance input; the chain must be set for
  its normal operating level.
- The Compress/Limit switch changes the circuit behaviour. Treat each mode as a
  separate model.

### Probe: `la2a`

- Mono, 48 kHz.
- 7 static levels from -48 to 0 dBFS in 8 dB steps, 8 s each, 2 s gap. Fewer
  levels than the default, but long enough to approach the slow release.
- 11 knee points from -32 to -12 dBFS in 2 dB steps, 2 s each, 1 s gap.
- 12 s release tails, 1.5 s burst gap.
- Low tail carrier -30 dBFS (not -42) to stay above tube/chain noise.
- High burst level -12 dBFS.
- Includes the slow up/down hysteresis sweep and the programme-noise section.
- Duration about 4.5-5 minutes.

### Captures

| ID | Mode | Peak Reduction | Gain | HF | Purpose |
| --- | --- | ---: | ---: | ---: | --- |
| C0 | bypass/chain | - | - | - | chain colour, latency, noise |
| C1 | Compress | 50 | fixed | fixed | reference model |
| C2 | Compress | 70 | fixed | fixed | high drive, gain law, limiting |
| C3 | Compress | 30 | fixed | fixed | low drive, knee shape |
| C4 | Limit | 50 | fixed | fixed | mode difference |
| C5 | Compress | 50 | fixed | fixed | repeat C1 (drift check) |

Economical subset: **C0, C1, C2, C4** (4 captures). Add C3 and C5 if time
allows. Keep Gain and HF fixed for every capture; if the chain clips at C2,
lower the chain input gain rather than changing the LA-2A's Gain.

Suggested `settings.json` for C1:

```json
{"peak_reduction": 50, "gain": 30, "mode": "compress", "hf": 0}
```

### What to look for in the analysis

- The **release** is the main event. Check whether the auto-release mode is
  selected and whether the release envelope RMSE is reasonable. If the static
  curve looks strange, remember that an LA-2A does not have a clean static
  curve; the programme-noise and release sections are more informative.
- The **topology** should normally come out as feedback, but do not force it;
  report the margin.
- Do not compare the fitted threshold with a front-panel number; the LA-2A has
  no threshold knob. The fitted value is an equivalent detector-domain
  threshold for the probe calibration.
- **Compress vs Limit** should differ in the effective ratio and knee. If the
  model recovers the same parameters for both, the mode switch may not have
  been captured correctly.
- The **C2 high-drive** capture is where the model is most likely to fail. Use
  it as a stress test, not as the reference.

## 4. SSL bus compressor

### Why it is hard

- The Auto release is programme dependent: short bursts release quickly, long
  bursts release slowly. A single time constant cannot reproduce it.
- Ratio, attack and release are stepped switches, so each position is a
  distinct model rather than a continuous knob.
- The VCA gain cell and the sidechain are clean compared with an LA-2A, but the
  broad knee and the Auto release are easy to underfit.
- The unit is stereo and normally used on a bus; stereo linking is part of its
  behaviour.

### Probe: `ssl_bus`

- Stereo, 48 kHz.
- 13 static levels from -48 to 0 dBFS in 4 dB steps, 3 s each, 1 s gap.
- 10 knee points from -28 to -10 dBFS in 2 dB steps, 1.5 s each, 0.5 s gap.
- 8 s release tails, 1.5 s burst gap.
- Low tail carrier -30 dBFS, high burst -12 dBFS.
- Includes the programme-noise section; no hysteresis sweep.
- Duration about 3.5-4 minutes.

### Captures

Keep the makeup gain and any sidechain-HPF switch fixed for the whole set.

| ID | Threshold | Ratio | Attack | Release | Purpose |
| --- | ---: | ---: | ---: | --- | --- |
| C0 | - | - | - | - | chain colour, latency, noise |
| C1 | -10 dB | 4:1 | 10 ms | Auto | reference model |
| C2 | -15 dB (or min) | 4:1 | 10 ms | Auto | high drive, knee, limiting |
| C3 | -10 dB | 10:1 | 10 ms | Auto | ratio extreme |
| C4 | -10 dB | 4:1 | 0.1 ms | Auto | attack extreme |
| C5 | -10 dB | 4:1 | 10 ms | 0.1 s | fixed-release contrast to Auto |
| C6 | -10 dB | 4:1 | 10 ms | Auto | repeat C1 |

Economical subset: **C0, C1, C2, C3, C5** (5 captures). Add C4 if you need the
attack law; add C6 if drift is a concern.

If the unit has a **2:1** position and you care about the musical range, capture
it instead of 10:1. The 10:1 position stresses the gain law more; 2:1 is more
representative of bus use. Do not capture both in the first session.

Suggested `settings.json` for C1:

```json
{"threshold_db": -10, "ratio": "4:1", "attack_ms": 10,
 "release": "auto", "makeup_db": 0, "sidechain_hpf_hz": null}
```

### What to look for in the analysis

- **Auto vs fixed release** is the main question. The auto capture should show
  a release trajectory that depends on burst length; the fixed 0.1 s capture
  should not. If the auto fit does not beat the single/dual fit, inspect the
  release curves before forcing the auto mode.
- **C2** tests the knee and the gain law at high reduction.
- **C3** tests whether the ratio control scales the measured curve correctly.
- **C4** tests the attack measurement; the 0.1 ms position may be faster than
  the probe's time resolution, in which case the attack is reported as
  unresolved rather than wrong.
- Check **stereo linking** from the asymmetric stereo tests in the probe. The
  SSL bus should be linked; if the analysis reports independent, the chain or
  the probe routing is probably wrong.

## 5. Time budget and priority

Playback time is roughly:

| Unit | Probe | Captures | Playback |
| --- | ---: | ---: | ---: |
| LA-2A (economical) | 4.5-5 min | 4 | 18-20 min |
| LA-2A (full set) | 4.5-5 min | 6 | 27-30 min |
| SSL bus (economical) | 3.5-4 min | 5 | 18-20 min |
| SSL bus (full set) | 3.5-4 min | 7 | 25-28 min |

Add 1-2 minutes per capture for setting knobs and checking levels, plus the
chain/noise-floor captures and warm-up. Two separate sessions are safer than
trying to do both units in one sitting.

Priority if time runs short:

1. C0 chain + C1 reference for both units.
2. LA-2A C2 (high drive) + C4 (Limit).
3. SSL C3 (ratio extreme) + C5 (fixed release vs Auto).
4. Everything else.

## 6. Metadata to record for every capture

- Unit make/model/serial, tube age if known.
- Exact knob positions and switch positions.
- Chain: preamp, converter, any EQ/processing, gain settings.
- Sample rate, bit depth, recorder.
- Warm-up time.
- Whether the unit was bypassed for C0.
- Any hum, noise, or level drift noticed during the session.

A wrong label is worse than a blank one. Leave unknown fields null.

## 7. What success looks like

- LA-2A reference: full-probe validation correlation above 0.98 and GR RMSE
  below 1 dB; release mode and envelope are plausible; Limit mode differs from
  Compress.
- SSL reference: correlation above 0.98 and GR RMSE below 1 dB; Auto release
  shows burst-length dependence; ratio extreme remains stable.
- If the reference fails, do not capture more settings. Diagnose the chain,
  noise floor, clipping and probe level first.
