# Measurement methodology

This document explains what CompLens measures, how it measures it, and where
the assumptions are. The goal is a model that is useful for music, not a
mathematical proof that two devices are identical.

## 1. Signal and level conventions

All probe levels are **RMS dBFS for a sine wave**, unless a segment says
otherwise. A sine at `-20 dBFS` therefore has peak amplitude `sqrt(2) * 0.1`.

The analyser measures both RMS and peak of each steady segment. If the detector
is classified as peak, the static curve is fitted in the **peak domain**:
input peak versus output peak. If the detector is RMS, the static curve is
fitted in the RMS domain. This is necessary because a peak detector's threshold
is referenced to the waveform peak, not to its RMS. For a sine the difference is
3.01 dB; for a square it is 0 dB; for a transient it can be much larger.

The report states the domain explicitly. Do not compare a `peak` threshold with
an RMS-referenced front-panel marking without applying the sine correction.

## 2. Latency, polarity and gain

The probe starts with 1 s of silence, then 1 s of low-level pink noise, then a
level reference. The analyser cross-correlates the first few seconds of the
input and the rendered output using an FFT. It finds:

- integer delay,
- fractional delay (parabolic interpolation around the correlation peak),
- polarity,
- normalised correlation confidence.

The recorded file is advanced by the estimated delay and, if necessary,
inverted. A constant makeup gain is estimated from the below-threshold part of
the static staircase. The model stores makeup separately from gain reduction.

Limitations:

- a compressor with a slowly changing latency (lookahead that adapts, or a
  host that changes PDC mid-render) will not align cleanly;
- a compressor that inverts only one channel is reported as a polarity
  mismatch but not repaired per channel;
- if the host trims the beginning of the render, the alignment still works as
  long as enough of the sync noise remains.

### Alignment markers (optional)

For hardware sessions the probe can carry alignment clicks (`complens probe
--markers`, on by default in `validation/make_hardware_probes.py` and
`validation/make_la2a_15min.py`): 0.5 s silence, two clicks 40 ms apart and 5 s
of silence before the probe, and 1 s of silence (the probe already ends on its
own tail), two clicks 60 ms apart and 0.5 s of silence after it. A click is a
1 ms Hann-windowed 4 kHz burst at -30 dBFS peak (below the threshold of a
typically set compressor, so it leaves no gain reduction), on all channels
(no DC, so it survives transformers and AC coupling).
Segment times in the manifest are shifted by the prefix and a `markers` block
holds the exact click sample positions. `complens check-markers probe.wav
recorded.wav` finds each click with a quadrature matched filter (blind to
polarity and carrier phase, sub-sample peak interpolation) and reports the
latency at the start and the end of the file and the clock drift in ppm
((end latency - start latency) / span). The analysers align on the sync noise
(window starting at the sync segment when markers are present), give the same
result with and without markers, store the marker result under `markers` and
warn on drift that moves the end of the file by more than 1 ms or on low
confidence. The recording is band-passed to 1.5-8 kHz (zero phase) before
matching, so hum and low-frequency noise do not hide the -30 dBFS clicks. They never resample. Limits: a compressor that reduces the gain on
the click reshapes it, which biases the absolute latency by up to a few samples
(not the drift); the recording must contain both click pairs.

### Capture host state

A renderer must reset the plugin exactly once, at the start of the capture, and
then keep its state across every internal block. The `pedalboard` Python host
resets a plugin by default on each `Plugin.__call__`; a renderer that loops over
chunks and calls the plugin once per chunk therefore clears the compressor state
at every chunk boundary. The first CompLens validation set used 65536-sample
chunks, so the BUSTERse capture contained a gain release every 1.37 s. That
artifact corrupted the static staircase, the release fit and the validation
correlation, and it looked exactly like program-dependent behaviour.

`complens.plugin_host.render_vst3` now resets once and passes `reset=False` for
every subsequent block. Any external capture workflow must do the same. If a
capture shows a periodic level release with a period equal to the host buffer
or chunk size, the host is resetting state; fix that before analysing the model.

## 3. Static curve, threshold, ratio, knee

The staircase steps a 1 kHz sine from -60 dBFS to 0 dBFS in 3 dB steps, then
back down. A separate fine scan covers the region around the likely threshold in
1 dB steps. Each step is long enough for the attack to settle; the analyser uses
the final 35 % of the step.

For each step it computes detector-domain input `x` and output `y`. A
feed-forward model predicts

```
GR(x) = knee_shape(x - T, R, W)
y = x - GR(x) + makeup
```

A feedback model predicts the same gain computer, but the detector sees the
post-gain-cell output `u`:

```
u = x - GR(u)
y = u + makeup
```

The second equation is solved by fixed-point iteration. Both models are fitted
by a coarse grid over threshold `T`, ratio `R`, knee width `W` and makeup, then
refined by coordinate descent. The topology with the lower RMS error wins. The
margin between the two errors is reported as a confidence indicator. A large
margin is strong evidence; a small margin means the static curve alone cannot
distinguish the topologies.

Knee shapes:

- hard knee (W = 0);
- quadratic knee, continuous in value and slope at both ends of the knee;
- smooth knee, a logistic transition.

The fit reports the best width and the improvement over a hard knee. The final
model also stores the measured `over -> GR` curve, so the knee shape does not
have to match a formula exactly.

Many compressors do not have a threshold control at all: the LA-2A, the 1176
and the Distressor have a fixed internal threshold, and the operating point is
set by input drive (or, on the LA-2A, Peak Reduction). For those units the
fitted `threshold_db` is an **equivalent detector-domain threshold at the
probe's calibration**, not a front-panel value. Vary the drive control to move
the operating point, and do not expect the recovered threshold to match a knob
number. The `la2a` control profile already hides the threshold and maps Peak
Reduction to it; the `fet` profile currently exposes an equivalent threshold,
which is a convenience rather than a physical control on a real 1176.

The local ratio is computed from the slope of the measured curve:

```
R_local = 1 / (1 - dGR/dover)
```

This exposes level-dependent ratio behaviour that a single `R` cannot capture.

### Local-ratio gain law

The runtime can consume the raw measured `over -> GR` table, but that table is a
noisy derivative of a finite staircase. CompLens also fits a monotone local
ratio `R(over)`, makes it non-decreasing, smooths it, and integrates

```
GR(over) = integral of (1 - 1/R(v)) dv
```

to produce an alternative table. The integrated table is used only when its
residual against the measured staircase is no worse than the direct table. This
gives a physically meaningful ratio at every level and avoids a high-order
polynomial, which oscillates and extrapolates badly. The report states which
gain law was used.

### Slow static capture

The default staircase uses 1.2 s steps and 0.3 s gaps, which is enough for most
VCA and FET units. A unit with a release comparable to the step does not settle,
so the measured "static" curve becomes a sequence of partial release
trajectories. `--slow-static` uses 6 s steps and 2 s gaps (about nine minutes of
probe). Use it for optical and vari-mu units, and as a diagnostic before
changing the static equation. On the BUSTERse VCA the default staircase is
sufficient once the capture host preserves state (static fit about 0.07 dB);
the slow staircase gives 0.19 dB.

Some FET and bus compressors add automatic makeup gain as gain reduction
increases. CompLens fits an `auto_makeup` term:

```
output_db = input_db - GR + makeup_db + auto_makeup * GR
```

`auto_makeup = 0` is the normal fixed-makeup compressor. A value near 1 means
the output level stays roughly constant as compression increases; a value above
1 means the output can rise with drive, which is common in 1176-style designs.
The term is fitted from the low-level plateau and the static curve. It is a
static gain effect, but the attack/release envelope must remove it from the
level before computing gain reduction: otherwise an 1176-style unit reports a
negative GR on a fast burst. The analyser divides the level difference by
`1 - auto_makeup` for the envelope; the resulting trajectory is smoothed before
the time-constant fit so the division does not amplify measurement noise.

## 4. Detector: peak or RMS

Five waveforms are normalised to the same RMS and played at -18 dBFS:

- sine (crest 3.01 dB),
- triangle (crest 4.77 dB),
- square (crest 0 dB),
- two-tone 1 kHz + 1.1 kHz (crest about 6 dB),
- pink noise (crest about 10-12 dB).

A peak detector produces more gain reduction as crest factor rises. An RMS
detector is nearly flat. CompLens reports the raw table, the correlation between
crest and GR, and the GR spread. The classification is:

- `rms` when the spread is below 1.5 dB;
- `peak` when the spread is large and the correlation is positive;
- `hybrid` otherwise.

Noise is included in the table but its GR is affected by any sidechain high-pass
filter, so the spread threshold is intentionally generous. This is a
classification, not a precise peak/RMS blend measurement. A detector with a
short RMS window can look partly peak-like on complex material.

The RMS window is not directly identified. The model defaults to 10 ms for a
peak-classified unit and 30 ms for an RMS-classified unit. If you need the exact
window, add a dedicated amplitude-modulation sweep (see future work).

## 5. Attack

The attack test uses 4 kHz bursts at -6 dBFS, with durations 5, 20, 50, 100, 250
and 500 ms. A high carrier frequency gives enough time resolution for short
attacks. The analyser computes the analytic envelope of input and output with a
Hilbert transform, then

```
GR(t) = 20 log10(env_in(t) / env_out(t)) - makeup
```

It reports:

- peak GR,
- final GR,
- 10-90 % attack time,
- first-order tau, `tau = (t90 - t10) / ln(9)`.

The 10-90 % time is the more robust number for a real compressor. The tau is a
convenience for fitting a one-pole model and assumes a first-order rise. A
compressor with a two-stage attack or a feedback loop will not be exactly
first-order; the report table shows the shape.

## 6. Release and program dependence

The release test uses 4 kHz bursts of 50, 200, 1000 and 2000 ms, each followed
by a low-level 4 kHz carrier for 1.5-3 s. The quiet carrier keeps the output
measurable while the gain recovers.

The analyser:

1. estimates the GR at the end of the burst;
2. estimates the steady GR at the end of the tail;
3. fits the decay above that baseline with one or two exponentials;
4. reports the dominant tau, the 10-90 % decay time and the fit residual;
5. fits `GR_at_release -> tau` as a table.

The two-exponential fit uses a coarse tau grid and linear least squares for the
amplitudes (variable projection). A second term is accepted only when its time
constant is well separated and its amplitude is significant, to avoid splitting
a single exponential into two arbitrary terms.

Program dependence is flagged when:

- the two-term fit is justified and the taus differ by more than 1.8x; or
- the tau after a 2 s burst differs from the tau after a 50 ms burst by more
  than 1.8x.

The model supports four release modes:

- `single`: one time constant;
- `program`: an effective tau that changes with gain reduction;
- `dual`: a fast and a slow release component added together, with the
  measured fast fraction and the two measured taus. This is the mode used for
  optical and vari-mu designs when two well separated time constants are found;
- `auto`: two release states plus a memory of how hard the unit has been
  driven. The memory selects a mix between the fast and slow states, so the
  release rate changes with programme history instead of only with the current
  gain reduction.

The dual model is not a full physical simulation of an optical cell. It
reproduces the characteristic fast initial recovery and long slow tail without
pretending that the cell has only one state.

The auto model is fitted from the **whole burst matrix** (50, 200, 1000 and
2000 ms bursts and their tails), not from a single release curve. One burst can
always be explained by a single exponential; the difference between short and
long bursts is what identifies the memory state. The candidate grid covers the
fast and slow taus, the memory time, the auto depth and a memory-to-weight
curve. The auto mode is selected only when its residual is clearly lower
(at least 30 %) than the best single or dual description. In the current
validation set the LALA captures select `single` after the release envelope is
smoothed; the BUSTERse captures also select `single`, because their decay is
close to one exponential once the capture host bug is removed. The auto mode
remains available for units that show a clear burst-length dependence.

### Release shape: exponential, linear or mixed in dB

`single` and `program` release take an optional linear term,
`release_lin_db_s` (dB per second, default 0):

```
gr = c * gr + (1 - c) * target - release_lin_db_s / sample_rate;  gr = max(gr, target)
```

with `c` the usual one-pole coefficient (`release_ms`, or the programme table
tau). In continuous time `dGR/dt = -(r_lin + (GR - target) / tau)`: `r_lin = 0`
is the classic exponential in dB (t90/t50 = 3.32); a very large `release_ms`
(up to 1e6 ms) is a release that is linear in dB, a constant dB/s at every
depth (t90/t50 = 1.80), as measured on LALA; values in between give the mix
seen on BUSTERse, whose release gets faster in dB/s at depth. With
`release_lin_db_s = 0` the output is bit-identical to the model without the
term. `dual` and `auto` mode ignore it (a dual/auto model with a zero fast or
slow time falls back to single and applies it). The term is fitted from a dynamics
probe by `complens fit-release` (see `DYNAMICS_PROBE.md`, "Fitting the release
shape"), not by the main-probe release test, which only measures one depth.

### Opto release: parallel branches with exposure memory

Optical (LA-2A style) cells release faster after short bursts than after long
ones, and the release after a short burst is slower when a hard burst came
seconds before. A single release pole, the combined law above and the dual mode
cannot do this (the release law fit on the LA-2A session 2 dynamics capture
predicts t90 283 ms for every cell against 187-1516 ms measured).
`release_mode = "opto"` models it with K = 2 or 3 parallel branches
(`CompressorParams.opto_weights`, `opto_charge_ms`, `opto_release_ms`,
`opto_dose_k`). With `u` the static target GR in dB (the measured curve at the
detector level) and weights `w_i` that sum to 1, each branch is a one-pole
follower of `w_i * u` with a direction-dependent time constant:

```
if w_i * u > y_i:  y_i += (w_i * u - y_i) * (1 - exp(-1 / (tau_c_i * fs)))
else:              y_i += (w_i * u - y_i) * (1 - exp(-1 / (tau_r_i * fs)))
GR = sum_i y_i
```

Branch 0 charges with `attack_ms` (`opto_charge_ms[0]` is ignored; the fitter
stores `attack_ms` there). A slow branch (large `tau_c`, large `tau_r`, weight
`w_i`) fills slowly during a burst and empties slowly, so its share of the GR
grows with exposure: the release after a long burst is dominated by the slow
branch (t90 grows with burst length) and GR keeps creeping up during long
bursts (attack memory). The "dose" variant (`opto_dose_k > 0`) also stretches
the release of branch 0 by the fill of the slowest branch,
`tau_r0_eff = tau_r0 * (1 + k * y_last / (w_last * 10 dB))` (the reference GR
of 10 dB is the constant `model.OPTO_DOSE_REF_DB`), which gives the history
effect after a hard burst (a fast branch that stays slow for seconds). With
`opto_dose_k = 0` the branches are independent.

Attack refinements (optional, each fitted; all at 0 / false the recursion above
is unchanged bit for bit). The first fit (dynamics probe only, 8 dB GR at most)
gave an attack that is too slow at heavy compression and no train build-up, so
the charge of branch 0 can depend on how far it is from its target and on the
exposure history, with `u0 = w_0 * u`, `m = y_last / (w_last * 10 dB)` (the same
fill as the dose term):

```
f      = (1 + opto_hist_k * m) * (1 + opto_level_k * max(u0 - y_0, 0) / 10 dB)
y_0   += (u0 - y_0) * (1 - exp(-f / (attack_ms * fs / 1000)))      # charging
y_i   += (w_i u - y_i) * (1 - exp(-(1 + opto_hist_k * m) / (tau_c_i * fs)))   # middle branches, only with opto_hist_mid
target of the last branch = w_last * u * (1 + opto_creep)
```

`opto_level_k` (level-dependent attack): a larger overshoot charges faster, as a
brighter EL panel lights the cell faster; this is what makes the first 5-20 ms of a
4 kHz burst at 12-13 dB GR reach 8-11 dB while the same cell needs hundreds of ms for
the last dB (the measured 10-90 % rise grows from 3 to 39 ms with burst length 5 to
500 ms). `opto_hist_k` (history-dependent attack): a filled slow branch speeds the
charge (the burst train builds up). `opto_creep >= 0`: the slowest branch's target
may exceed the static curve, so long exposure can pass the plateau of the 8 s steps.
The static curve is measured on 8 s steps (`static_step` segments), which already
contain part of the slow charge; the creep term lets the model's GR keep rising past
that plateau (the dynamics probe's 20 s bursts do: 7.7 dB measured against 7.4 dB for
the static target). With `opto_creep > 0` the asymptote is `u * (1 + w_last * creep)`.
`hist_k`, `hist_mid` need two or more branches. The control-rate evaluator
(`opto_fit.predict_opto_ext`) keeps the per-segment closed form: the history factor
is a known array (the slowest branch has a closed form), so the history-only attack
is `t + (y0 - t) exp(-cumsum(f) / ta)`; the level term makes the recursion nonlinear,
so the overshoot is stepped exactly until it is below 1e-12 dB (1e-6 dB during the
search) and the remainder uses the closed form.

In opto mode `hold_ms`, `release_ms`, `release_lin_db_s` and the dual/auto
fields are ignored; every other mode is bit-identical to before (the existing
hash tests cover this). Both the fast and the generic audio-rate path and all
channels support it; `fit_dynamics.simulate_dynamics` evaluates the same
recursion at a control rate. The sine reading of the peak detector (-0.20 dB for
5 ms / 1 kHz) is passed to the control-rate simulation with
`model.sine_detector_offset_db`.

`complens fit-opto` (`opto_fit.py`, see `DYNAMICS_PROBE.md`) fits the branch
parameters to a whole dynamics capture and compares them with the memoryless
forms by BIC; its results for the LA-2A sessions are in
`validation_runs/hardware/la2a_15min_s2/opto_fit.md` (v1, dynamics probe only).
`complens fit-opto --joint-main` (v2, `opto_fit_v2.md`) fits the refined variants
jointly on the dynamics probe and the main-probe segments:

- Main-probe data (`opto_fit.build_main_trace`): the steady carriers of `01_main`
  from the reference tone to the distortion steps: static staircase (8 s steps, up
  and down), knee scan, the six 4 kHz attack bursts and four release bursts with
  their 12 s tails, sidechain tones, hysteresis sweeps (cut into 100 ms pieces),
  distortion steps; gaps are simulated as silence. GR is the lock-in amplitude ratio
  at each segment's carrier (2 ms window, aligned capture, 1 ms grid) relative to the
  rested gain at that carrier (1 kHz: median over the last 3 s of the sub-threshold
  steps; 4 kHz: the end of the tail after the 50 ms burst, plus that tail's own,
  near-zero target). Crest waveforms, programme noise, IMD and stereo segments are not
  fitted (the programme noise is the main-probe held-out check, through the
  audio-rate model).
- Static target of a segment (`target_series`): the model's own sidechain filters,
  peak detector and static curve run on the actual probe audio, averaged over the
  last 0.5 s of the segment, i.e. per carrier and waveform (so the sidechain filter
  magnitude and the detector reading, -0.20 dB for 1 kHz, enter automatically). The
  sidechain filter of the main model has no high-frequency emphasis, so at 4 kHz the
  target is about 1.4 dB below the measured GR; this is a static mismatch of the
  main model (it is the same for the dual model) and is not corrected here.
- Joint objective (value squared): log-time weighted dynamics MSE (weight
  1 / (time since level change + 50 ms)) + `t90_mu` x mean ln^2(t90 pred / meas) over
  the matrix and gap cells + `w_main` x the same log-time weighted MSE over the main
  segments (static, knee, distortion steps, attack bursts, release bursts and tails;
  3 ms around segment starts excluded) + `w_pt` x the mean square of 40 point errors
  (mean GR over the last 35 % of each static, knee and distortion step, GR 3..2 ms
  before the end of each attack and release burst). The sidechain tones, hysteresis
  sweeps and reference tone are reported, not fitted (the filter mismatch above would
  bias the dynamics). `w_main = w_pt = 1`; `t90_mu = 3` for the published fit (`--t90-weight`):
  with 1 the full-probe fit is slightly better but the t90 growth between 2 s and 20 s
  bursts is partly lost (`opto_fit_v2_t90w1.md`).
- Held out: the dynamics random segment, the main-probe programme-noise segment
  (audio-rate model) and the other session (own static curve, no refit).
- Recommendation: a variant is eligible when it keeps the v1 release-memory accuracy (mean / max
  abs ln t90 error <= 0.2 / 0.4, held-out random RMSE <= the v1 fit's); among the eligible
  ones the lowest mean rank over held-out RMSE, t90 error, the audio-rate full-probe GR /
  attack / release RMSE of both sessions and the train build-up error. Rank by these, not
  by the pseudo-BIC of the objective.

### SSL-style auto release (VCA bus compressor): parallel branches with a max combiner

A G-series style VCA compressor in auto release (`validation_runs/hardware/ssl_mono`) shows the same
duration memory as an opto cell (0.2 s bursts release in tens of ms plus a small slow part, 2 s and 20 s
bursts release with a 3-4 s tau) but the sum of weighted branches fits it badly (K=2 sum: 0.86 dB
dynamics RMSE; K=3 +dose 0.70). The model that fits is two branches combined with max:
`opto_combine = "max"`, GR = max(fast, slow), both following their own `w_i * target` (w_1 = 1, w_2 about 0.9;
`opto_fit.make_variant("opto_max", 2)`), fast branch release about 60 ms, slow branch charge about 0.6 s and
release about 3.4 s. Optional, default-off and bit-identical when off: `opto_combine` ("sum" default),
`opto_lin_db_s` (extra linear-in-dB release of the slowest branch; did not help on this unit). The level /
history attack terms do nothing when the attack is below the 1 ms control grid.

Rested-gain check: `fit-opto --rest-from-tails` re-runs analyze-dynamics with g0 taken from the end of the
15 s tails after short bursts (`dynamics_rest.json`). A slow release leaves the unit compressed at the end of
the initial rest (here by 1.24 dB), which shifts every GR curve and the t90 values of the slow cells. Check
the "reference burst not starting from 0" flags of the dynamics report before fitting.

The C++ core, the node format (version 3) and the HISE export support `opto` (sum and max forms)
and the switchable release behaviours; see the "Release behaviours" section of HISE_INTEGRATION.md.

## 7. Sidechain filtering

Ten octave-spaced tones from 40 Hz to 16 kHz are played at -9 dBFS RMS. The
analyser measures steady-state gain reduction at each frequency, normalises to
the 1 kHz value, and fits a second-order high-pass or low-pass magnitude:

```
|H_hp(f)| = r / sqrt((1-r)^2 + (r/Q)^2)
|H_lp(f)| = 1 / sqrt((1-r)^2 + (r/Q)^2)
r = (f/fc)^2
```

A flat response is reported when the filter fit is not better than a constant.

Important caveat: this measures the **combined** sidechain and audio-path
frequency response. If the compressor has a fixed output EQ, it is included. To
separate them, capture a bypass or minimum-gain pass and compare. The model can
represent up to two biquads; the exporter uses the fitted high-pass and
low-pass.

## 8. Hysteresis and memory

The staircase runs up and down. For each input level, the analyser interpolates
the ascending and descending GR curves and reports the largest difference as
"apparent hysteresis". This can come from:

- true static hysteresis in the gain element;
- slow release that has not settled between steps;
- thermal or optical memory;
- a program-dependent release.

Because it is not possible to distinguish these from a single staircase, the
number is a conservative indicator. The model has a `hysteresisDb` field but the
current C++/SNEX implementation does not apply it; the measured value is
reported for the user and for future model variants. A proper hysteresis model
needs a dedicated slow-triangle test with much longer dwell times.

## 9. Distortion and amplifier isolation

Stepped 1 kHz sines from -54 to 0 dBFS measure total harmonic distortion (THD)
at the output. Two two-tone tests (1 kHz + 1.1 kHz at -12 dBFS, 19 kHz + 20 kHz
at -8 dBFS) measure intermodulation distortion.

The analyser also builds an instantaneous transfer fingerprint from the quietest
step: it bins input amplitude, takes the median output in each bin, and fits a
normalised `tanh` shaper. The fit is only applied to the model when the source
region is clearly below threshold, so the output stage and the gain computer are
not double counted.

In practice:

- distortion that is constant versus gain reduction is likely the amplifier or
  output transformer;
- distortion that grows with gain reduction is likely the gain cell;
- a hard ceiling in the output is clipping, not soft saturation;
- a compressor with a fixed output EQ will show a frequency-dependent
  distortion fingerprint even at low levels.

For a rigorous separation, render the probe through the bypassed unit (or at
minimum gain reduction) and pass it with `--bypass`. CompLens then measures the
fixed amplifier's THD, IMD and transfer curve independently, and uses that
shaper in the model when it is genuinely non-linear. The bypass pass must use
the same probe, sample rate and output gain as the main pass; the analyser
aligns it automatically.

If no bypass pass is available, the tool still reports the combined
fingerprint and only applies the output-stage table when a below-threshold
region is demonstrably clean.

## 10. Stereo linking

Two tests use a loud left channel and a quiet right channel (and the reverse),
first with a common tone and then with uncorrelated noise. Per-channel gain
reduction is computed from RMS. If both channels receive nearly the same GR, the
detector is linked. If the quiet channel is compressed much less, the detectors
are independent.

The model supports:

- `max` (default linked behaviour),
- `mean` (RMS-linked),
- `independent`.

It cannot distinguish a max link from a sum link from a single asymmetric test;
both produce equal GR on both channels. The report chooses `max` for a linked
result and documents the ambiguity.

## 11. Model and validation

The model is intentionally a superset:

```
input -> optional input gain
      -> sidechain source (input or previous output)
      -> sidechain biquads
      -> peak or RMS detector
      -> measured over -> GR curve (or threshold/ratio/knee)
      -> attack/release smoothing (single, dual, program or auto)
      -> gain cell
      -> output saturator / clipper
      -> dry/wet mix
```

The feedback variant uses the previous output sample as the detector source.
This is a one-sample-delay approximation of an analogue feedback loop. At audio
rates it is stable for normal compressor ratios and captures the static and
dynamic behaviour well. For very high ratios and very short attacks, a
higher-order loop solution may be needed.

Validation renders the fitted model over the original probe and compares it with
the measured output:

- output correlation over the validation excerpt;
- output RMSE;
- steady-segment gain-reduction RMSE and maximum error;
- attack-envelope RMSE and correlation per burst;
- release-envelope RMSE, offset-free shape RMSE and correlation per burst;
- programme-noise short-time GR RMSE and correlation.

The default excerpt is 60 s, which covers the static staircase, knee scan,
crest tests and attack bursts. `--validate-seconds 0` validates the whole
213 s probe, including the release tails, sidechain, distortion and programme
noise. The validation result records the excerpt length, so a number can never
be compared without knowing which part of the probe it covers.

The attack and release envelope metrics are stricter than the global
correlation. A compressor can have a global correlation above 0.98 while its
release trajectory is still visibly different, because the release tails are a
small part of the total energy. Report both.

These numbers are the first thing to check. A high correlation with a low GR
error is a good clone. A high correlation with a large GR error usually means
the output stage or a fixed EQ is dominating the waveform.

## 12. Multi-setting captures and control laws

A single probe captures one setting. To measure a ratio or attack control law,
render the same probe at several front-panel settings, put each capture in its
own folder with a `settings.json`, and run `complens batch`. The batch report
places requested values next to recovered values. A nonlinear ratio control
shows up as a non-linear map between the requested ratio and the fitted ratio;
a nonlinear attack control shows up in the same way.

This is also the right way to measure a knee switch: render one capture with the
switch in each position and compare the fitted knee width and curve.

## 13. Future work

The current implementation covers the requested feature set at a useful level.
The next improvements, in order of value, are:

1. **AM sweep detector response.** A small amplitude modulation on a carrier,
   swept in frequency, gives the detector's complex frequency response and the
   RMS window directly.
2. **Bypass and neutral captures.** Separate fixed audio-path EQ and amplifier
   distortion from the gain cell.
3. **Lookahead detection.** Measure GR before the input onset and report a
   lookahead time.
4. **Hysteresis state model.** Fit a two-state hysteresis loop from a slow
   triangle with long dwell.
5. **Optical memory identification.** The auto release now has an explicit
   memory state, but its parameters are fitted from the burst matrix. Fit the
   memory state to the programme-noise section as well, and add a dedicated
   long-dwell optical test for the LA-2A/Fairchild family.
6. **GR-dependent distortion.** Hold the output level and sweep drive so THD
   can be fitted against gain reduction rather than input level.
7. **Automatic multi-setting capture orchestration.** A plugin host adapter
   could set parameters and render each pass without manual DAW work.
