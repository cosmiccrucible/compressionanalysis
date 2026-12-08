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

The staircase steps a 1 kHz sine from -60 to -6 dB RMS in 3 dB steps and a last step at -4 dB RMS (-1 dBFS peak; library version 4 and later: earlier probes ran to 0 dB RMS and their top steps were clipped at full scale), then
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

### Topology: feed-forward or feedback (declared, fitted, detected)

The static curve cannot tell the two topologies apart. A feedback detector reads the gain-cell
output, so with a ratio `R` and a knee `W` its static GR is a fixed point of
`GR = f(x - GR - T)`; the resulting input/GR curve is again a smooth compressor curve, and a
feed-forward model with another ratio and knee matches it to a few hundredths of a dB. The
static RMSE margin between the two fits therefore judges the knee shape, not the topology (on
the LA-3A plugin it was 0.43 dB). The take analysis stores the static fit, the curve, the
makeup-corrected GR, the local ratio and the attack / release / sidechain measurements for
BOTH topologies (`result["model_by_topology"]`, `static["by_topology"]`); the static-RMSE choice
only decides which one is `result["model"]`.

The fitted ratio of a feedback model is the gain computer's own ratio, acting on the output
inside the loop. A plain loop's overall slope is `1 / (2 - 1/R)`, so it never exceeds 2:1 and an
internal ratio of 85:1 can describe a curve of about 3.3:1 (the LA-3A plugin, with an
auto-makeup term of -0.4). Every static fit therefore also records `effective_ratio`, the
input-to-output slope of the fitted curve past the knee over the measured range (at most the last
18 dB); the summary carries it as `ratio_effective`, and the report headlines it and names the
internal ratio as the feedback figure. For feed-forward without auto-makeup the two are equal.

The dynamics tell them apart: the feedback loop changes the attack and the release shape and
how the GR depends on the level history. Both topologies run in `fit_dynamics.simulate_dynamics`
(control rate) and in `model.py` (audio rate) with the same loop: the detector reads the input
level minus the GR of the previous control step (`model.py` feeds back `dry * 10 ** (-GR / 20)`,
the signal after the gain cell and before the makeup and the output stage, delayed by one
sample).

The opto fit works on precomputed per-segment static targets (closed forms, numpy and torch).
For a feedback unit the target is teacher forced: the detector input is the recorded output
converted back to the gain-cell output (the makeup, the auto makeup and the output-stage gain
removed, `det = o - g0 - auto * gr`), i.e. the input level minus the measured GR, per segment
for the 1 ms dynamics trace and per audio sample (filters, peak detector) for the main-probe
trace. The fit and the caches are keyed on the topology (the main-probe trace of a feedback fit
has a cache file of its own, `maintrace_fb_*`). `feedback_cell_signal` is exact only for a unit
whose output path is the gain cell and the makeup alone (output stage "none", mix 1, GR
distortion off, neutral `gr_scale`); an `auto_makeup` near 1 is unidentifiable (the output level
then no longer carries the GR), and `|1 - auto| < 0.2` falls back to `ge = gr`.

Units. `model.process(record_gr=True)` and the static curve are in gain-CELL dB (`ge`). The
lock-in GR of a capture is the gain CHANGE, `ge * (1 - auto_makeup)`. The fit data are therefore
converted to cell units (`opto_fit.to_cell_units`, a no-op for `auto_makeup` 0, so such fits are
bit-identical to before) and the closed-loop score compares the model's `ge` with the converted
data and reports the error in measured gain-change dB (times `1 - auto`), which keeps the scores
of the feed-forward and the feedback fit of one take comparable. Without it a unit with a large
auto makeup would score half its error in one topology and all of it in the other.

Finalize decides (summary.json `topology`):

* declared (questionnaire `topology`): the declaration is used for the static fit and every
  dynamic fit; both static RMSEs are still reported;
* auto: both topologies are fitted (static, dynamics) and each fitted model is run free (audio
  rate, its own topology, the closed loop for feedback) against the measured GR of the dynamics
  takes. The model validated per topology is the take's gated fit, scored as topology evidence: the
  memory model when its gate passes, else the model built from the gate's plain fit (this is the shipped
  release except when the gate fails and the reference take has the same behaviour, where the reference
  model's release block ships) (`wizard_engine.validation_model`,
  recorded as `closed_loop.validated` = "memory" | "plain:<name>"; `CLOSED_LOOP_CODE` cl-plain-3).
  Feedback is chosen when its validation GR RMSE is at least 15 % and at least 0.02 dB lower
  than feed-forward's and, when both topologies have a held-out figure, its held-out RMSE is lower
  too; feed-forward on the reverse rule. (The floor was 0.1 dB at first; on clean units both fits
  are within about 0.04-0.1 dB, so 0.1 dB could only be met when one topology failed badly. The
  user lowered it on 2026-12-05; the held-out agreement guards the smaller floor.) Otherwise the result is "ambiguous", the
  fit keeps feed-forward and the report suggests declaring the topology (feedback for LA-2A, LA-3A
  and other opto levelers). Auto costs a bit more than twice the dynamic-fit time (the feedback fits add the refinement).

Partial-release evidence (library version 5, `CLOSED_LOOP_CODE` `cl-partial-2`). While the output
stays above threshold a feedback loop that smooths in dB is exactly a feed-forward compressor with
ratio `R' ` (`k' = k / (1 + k)`, `k = 1 - 1 / R`) and every time constant divided by `1 + k =
2 - 1 / R`, so a fit in either topology absorbs the difference. The two differ only when a release
ends below threshold (the loop gain drops to 0 and feedback releases at its raw tau: the "full"
release) or at a level that still compresses (the "partial" release: feedback approaches the new
equilibrium `1 + k` times faster). The dynamics probe releases to the sub-threshold pilot almost
everywhere, so on the whole take those few seconds are diluted (LA-2A: whole-take RMSE 0.512 against
0.512 dB while the partial windows favoured feedback by 14-35 % in limit mode). The probe therefore
carries the release ladder (below) and `closed_loop_validation` scores the partial windows apart:
`partial_rms_db` / `partial_samples` over every `ladder_b` segment, the `step_b` of `step_down`
and every random-sequence piece that is at least 3 dB below the previous one, each only when its
measured GR at its end (median of the last 10 ms, gain-change units) is above 1 dB (the model-free
library probe's hold can sit below the unit's threshold; such a window counts as full);
`full_rms_db` / `full_samples` over the contrasting full releases (the `tail` after each
`ladder_b`, and the candidate windows that end at or below 1 dB GR). Same units and the same mask (transitions and silence excluded) as
`rms_db`. `topology_dynamic_rmse` pools them per topology (sample-weighted RMS over the takes that
have them in both). Opto (T4) units absorb part of the signature in their release model; that is
expected and shows as a smaller partial-window margin.

`decide_topology`, auto: when both topologies have partial-release figures over at least
`TOPO_PARTIAL_MIN_S` = 4 s of samples (1 ms grid), the partial-window margin decides with the same
thresholds (15 % and 0.02 dB), provided the winner's whole-take closed-loop RMSE is not worse than the other's by more than
`TOPO_WHOLE_TOL_DB` = 0.02 dB and, when both topologies have one, its held-out RMSE is not worse
at all (on the synthetic opto units the partial releases favour feed-forward by about 30 % whatever
the truth; only the held-out figure disagrees on the feedback one); the source is `detected`, `evidence` `partial_release` and the reason
names the partial-release figures. When the partial margin clears the thresholds but that guard
fails, the evidence conflicts: the result is `ambiguous` (feed-forward kept, `evidence` `None`) and
the reason gives both the partial and the whole-take figures; the whole-take rule does not run. When
the partial margin does not clear the thresholds (or there are too few seconds) the whole-take rule
above applies unchanged (`evidence` `whole_take` when it detects, `None` when ambiguous). The block
also carries `partial_rmse` {feedforward, feedback, seconds}; declared projects are untouched. A
take recorded with a probe from before library version 5 has no ladder, only `step_down` (5 s in the
reduced preset) and random drops, so it can still reach the 4 s threshold on those alone.

Teacher-forcing bias and its refinement. A constant target per segment is not what the real loop
sees: while the gain charges, the detector input falls and the target with it, so the loop
settles with the rate `(1 + k) / tau` (`k` the local slope of the static GR curve). Fitting a
constant target to the measured transient therefore returns time constants about `tau / (1 + k)`
too short. On a synthetic feedback unit with a true attack of 20 ms the teacher-forced fit gives 9.2 ms
(ratio 4), 7.4 ms (ratio infinity) and 1.0 ms, the fit bound, on a slope-3 curve; the free-running
GR RMSE of those models is 0.20, 0.36 and 4.8 dB. The bias leans the decision towards feed-forward
(a feed-forward model has no such bias) and drives feedback fits to the 1 ms bound.

`opto_fit.closed_loop_refine` removes it for feedback fits (`opto_torch.fit_one` and the joint fit;
the plain comparison fits too): after the teacher-forced search the model runs its own loop
(`simulate_dynamics`, control rate) on snippets of the dynamics trace (every run of driving segments
with its release, rest state at the start, thinned to about 45 000 steps, the random hold-out
excluded) and is scored against the measured GR in cell units with the transient weights of the
fit objective. Nelder-Mead over three log scale factors (attack, the slower charge constants,
the releases; limited to +-3.5 and to the variant bounds) warm-starts from the teacher-forced fit
and runs until the Nelder-Mead tolerance, or past a soft time target (a quarter of the fit budget)
once it has made 100 evaluations; a hard ceiling of one full fit budget (the joint budget for the
joint variant, the per-variant budget for the plain comparison fits) can stop it earlier. It adds
time to each feedback fit. The refined parameters are kept only when they beat the
teacher-forced ones on that score. For a feedback fit the variant's `objective_value` and BIC are
this refinement score (the teacher-forced values stay as `tf_objective_value` / `tf_bic`), so the
variant recommendation and the memory gate rank feedback variants by it; the held-out RMSE and the
t90 error stay teacher-forced numbers at the refined parameters (the longer refined constants make
the teacher-forced t90 look worse than the free-running behaviour is). On the synthetic units above it returns the true 20 ms and 300 ms
and a closed-loop RMSE of 0.000 dB (tests/test_topology.py `RefinementTests`). Limits: the
refinement scores the dynamics trace only (the main-probe part of the joint fit stays
teacher forced); it uses the control-rate loop, which on a steep curve with a fast attack differs
from the audio-rate model by 0.4-0.8 dB (sub-stepping the loop to 16 steps does not change that, so
it is the audio-rate model's own ripple and delay, not the discretisation); and `dual` plain fits
are not refined. The dynamics fit of `fit_dynamics.py` already fits through `simulate_dynamics`
(closed loop for feedback) and needs no refinement. The decision still rests on the free-running
audio-rate validation of the final models, not on the refinement score.

On the LA-3A plugin (auto, quick default budget) the feedback fit went from an attack of 1.0 ms, the
fit bound, and a slow charge constant of 1 ms to 48 ms and 4.8 ms after the refinement (the
refinement score of the three opto variants fell from 0.97 / 0.92 / 0.93 to 0.85 / 0.79 / 0.79 dB),
and its free-running GR RMSE against the measured GR (gain-change dB) is 0.395 dB (held-out 0.252)
against 0.410 dB (held-out 0.272) for the feed-forward fit: a 3 % margin, so the decision is
"ambiguous" and feed-forward is kept. Before the units fix and the refinement the same comparison
read 0.99 dB (feedback) against 0.42 dB (feed-forward).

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

The main probe does not identify the RMS window. The model defaults to 10 ms for a
peak-classified unit and 30 ms for an RMS-classified unit. The detector probe
(below) measures it.

### Detector frequency response (detector probe, `detector_probe.py`)

A 1 kHz carrier at the level that gives about 8 dB of gain reduction (GR), level-modulated
by +-1.5 dB (a sine in dB, so a pure sine in the detector's log domain), at 12 log-spaced rates
from 0.3 to 100 Hz, at least 6 whole cycles per rate and 1.5 s of unmodulated carrier between
the rates (about 95 s with markers). A quiet sub-threshold reference tone gives the rested gain.
Levels come from the reference model's static curve through `LevelPlanner`.

The analysis demodulates the output and the input by lock-in at the carrier (a Hann kernel of two
carrier periods, which nulls the 2 f image), GR(t) = rested gain - (output - input envelope in
dB). Per rate, over the whole cycles after the first, a least-squares fit of sin / cos / constant /
ramp gives the complex amplitudes of the GR modulation and of the measured level modulation; their
ratio is the complex transfer H(f) in dB/dB (a lag has a negative phase). The lowest rates read the
static slope (1 - 1/ratio on a linear curve); the roll-off and phase lag above are the detector and
the gain smoothing together. A first-order fit H(f) = H0 / (1 + j 2 pi f tau) gives the time
constant `tau_ms` and `corner_hz` as a description.

`fit_detector(simulate, trace, candidates)` tells the detector type, the RMS window and the peak
detector release apart: every candidate parameter set is simulated through the full model on the
same probe (`simulate(params)` returns the model's GR trace, or the per-rate transfers), the
transfer error is the rms of |H_sim - H_meas| over the rates, and the result names the best
candidate with its improvement over the current model (`improved` = at least 20 % and 0.01 dB/dB
lower error). The model is changed only when `improved` is true; otherwise the result is reported
only. On synthetic renders peak and RMS are told apart and RMS windows of 10, 30 and 100 ms are
each picked exactly; a window or release that is not in the candidate list is mapped to a
neighbour. The attack and release smoothing of the gain computer sits in series with the detector,
so a first-order `tau_ms` alone is not the detector window; compare simulated and measured
transfers instead.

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

### Release ladder (partial-release cells of the dynamics probe)

`dynamics_probe.release_ladder`, after `steps()`: for each start depth in (deep, mid) and
`ladder_repeats` (2) repeats, `rest` if needed, `ladder_a` (drive at the start depth's level,
`ladder_drive_s` 3 s), `ladder_b` (hold at the `shallow_depth` 3 dB level, `ladder_hold_s` 6 s: the
partial release) and a pilot `tail` (the full release from the shallow level). Group `ladder`, cell
ids `ladder_d12_r0` ...; a start depth whose level equals the shallow level is skipped. Four cells
of 3 + 6 + 15 s add 96 s to both presets (reduced 641 -> 737 s, full 1310 -> 1406 s at the default
15 s tail). The group is a training group (only `random` is held out), `ladder_a` / `ladder_b`
are driving segments of the closed-loop refinement snippets, and the rest-offset estimate ignores
their tails (matrix and carrier tails only). Probe library version 5 (`dynamics_generic_v5`).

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

The staircase of the main probe runs up and down. For each input level, the analyser interpolates
the ascending and descending GR curves and reports the largest difference as "apparent
hysteresis". This can come from:

- true static hysteresis in the gain element;
- slow release that has not settled between steps;
- thermal or optical memory;
- a program-dependent release.

Because it is not possible to tell these apart from a single staircase, that number is only an
indicator. The dedicated hysteresis probe separates them.

### Hysteresis probe (`hysteresis_probe.py`)

A 1 kHz staircase with 2 dB steps from 10 dB below the detector threshold up to about 15 dB of GR
and back (the top step once), run twice: once with a short dwell (0.75 s per step) and once with a
long one (3 s), 2 s at the start level between the two. About 2 min (120 s without markers). Levels
come from the reference model's static curve through `LevelPlanner`; the manifest carries the
alignment markers like the other probes. The step count depends on the unit (a gentle ratio needs
more steps), so the plan works against a 150 s budget including the markers: it widens the step to 3
and then 4 dB, and only if that is still too long reduces the top GR (never below 4 steps up), with a
warning for each change (`plan.warnings`, `plan.step_db`, `plan.top_gr_db`). A valid model is never
refused; the top GR is also limited by the -4 dBFS RMS level cap of the probe.

Analysis (`analyze_hysteresis`): per step the settled GR (a coherent lock-in over the last 0.25 s,
an integer number of carrier periods) relative to the rested gain; the up and down GR per level;
per dwell the loop width, the median over GR from 1 dB to 90 % of the top GR of the input-level
distance between the up and the down branch at equal GR. That horizontal width is exactly the
play-operator width h of the DSP contract (lvl_eff = min(max(lvl_eff, lvl - h/2), lvl + h/2) on the
detector level in dB), whatever the slope of the curve. Verdict: `none` when both widths are below
0.4 dB; `hysteresis` when the loop persists and the long / short width ratio is at least 0.6;
`memory-only` when the ratio is below 0.6 (the loop shrinks with the dwell: a slow release that
has not settled; for a ripple-free detector the ratio of a static loop is 1, and for a pure release
memory about the dwell ratio or less). On synthetic renders a plain model gives `none`, an opto model and a
1.5 s release give `memory-only`, and a play-operator unit gives `hysteresis` with the width within
0.3 dB of h. The verdict is for display only, and the ratio test holds for a ripple-free detector: a real
loop on top of a slow release, and a detector whose ripple blurs the loop, are decided by
`fit_hysteresis`, which is authoritative.

Presence gate (all four new analyses): at the rested steps (hysteresis), the reference segment
(detector) or the reference segment of every tone on both channels (stereo link) the recorded tone
must come back within 30 dB of the played level. Otherwise the result is `valid: false` (hysteresis
verdict `invalid`, detector without rates, stereo link without a link) with the reason naming the
missing channel and tone, and the fits refuse it. A silent take, a disconnected channel or a
noise-only take therefore never gives a confident verdict.

SNR gate (hysteresis and detector): the recorded tone (the rested steps, the reference segment) must
be at least 10 dB above the broadband rms of the recording in the probe's silences (median over the
lead-in and tail windows; the analyses are narrowband, so a broadband floor 10 dB down still leaves
the tone tens of dB above the noise in its own band); otherwise `valid: false` with "too noisy to measure" and the tone and floor
levels (`tone_db`, `floor_db`). The existing gain gate stays. A probe without a long enough silence
skips this gate.

Wiring checks (stereo link): invalid with a reason starting "wiring:" when, in the reference segment,
the L and R gains at a tone differ by more than 12 dB (a dead, attenuated or mixed channel, also a
dead channel fed by crosstalk of -25 dB); when in a silent-B cell B's recording holds the main tone
less than 20 dB below A's (R duplicated from L) or B's pilot is missing; or when in an uncorrelated
cell a channel's own tone is not at least 10 dB above the other channel's tone (L and R swapped).
Crosstalk of -60 dB on a healthy take stays valid.

`fit_hysteresis(simulate, trace)` is the authority. `simulate(h_db)` returns the per-step settled
GR trace of the full model (with its own release behaviour) on the probe with that h
(`settled_from_gr` makes one from a model render's GR), `trace` is the measured one. h is scanned on
a 0.5 dB grid and refined by a golden-section search; the result has h, the error curve, the error
at h = 0 (`error_at_zero`) and `significant` (h >= 0.3 dB and the error lower than at h = 0 by 25 % and 0.05 dB).
Because the release memory is part of the simulation, a slow release leaves h at 0 (not
significant), and a real loop under a slow release is still recovered (tests: h within 0.3 dB for
h = 0.8 .. 4.5 dB and release time constants of 0.1 s and 1 s). Against the model's own play
operator (`hysteresis_db` on `UniversalCompressor`, per sample on the detector level) h = 2 dB is
recovered to 2.00 dB, and a plain model with a matched release gives h = 0, not significant. A model
whose release does not match the unit's (e.g. the unit has a 1.5 s release and the model 100 ms)
leaves a residual error at every h and is not significant either: fit the release first.

## 9. Distortion and amplifier isolation

Stepped 1 kHz sines from -54 to -6 dB RMS and at -4 dB RMS (-1 dBFS peak) measure total harmonic distortion (THD)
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

### Gain-reduction distortion fit (`gr_distortion_fit.py`)

The distortion probe (`distortion_probe.py`) separates the harmonics of the gain-reduction element
from the circuit: method 1 (`m1_in`, a bypass take) or method 2 (`m2`, a single take). The fit
turns them into the gain-cell polynomial of the DSP contract. For a signal v = g x in the cell
(g the GR gain, G the GR in dB, A the sine amplitude at the cell = input amplitude * input gain *
10^(-G/20)):

    c2 = k2[0] G + k2[1] G^2     c3 = k3[0] G + k3[1] G^2     d = c2 v^2 + c3 v^3
    relative H2 = c2 A / 2       relative H3 = c3 A^2 / 4     (in phase with the fundamental)

`gr_distortion_fit(dist, model, reference=...)` fits k2 against the real (in-phase) part of the
phase-referenced H2 and k3 against H3 by weighted linear least squares over all steps of both
carriers (weights 1 / sigma, sigma the per-harmonic noise of the step, never below -100 dBc).

Reference subtraction. The model itself makes harmonics without any GR distortion: the gain ripple of
the detector (large at 100 Hz) and an output stage. `reference_analysis(dist, model, workdir)` renders
the distortion probe through the reference model (GR distortion off; a single-release model gets the
probe's recommended attack and release) and through a bypass copy of it, analyses both like the unit,
and the fit uses measured minus reference per step for the same method, carrier and step: only the
excess is fitted. Without it, pooled on the real DSP the 100 Hz ripple inflated k3 by 1.5 to 4 times.
The CLI does this whenever `--model` is given (it is required); if the reference render fails it
exits with an error (rc 2) unless `--no-reference` is given.

The reference renders carry noise. The single take (method 2) extrapolates its circuit term from the
sub-threshold steps with weights from the measured noise; a noise-free reference weights them
differently, so a saturating output stage (tanh, drive 2) did not cancel and a clean unit with a
single take read as enabled (k3 = [0.231, 0.116]). `noise_sigmas` takes the unit's measured per-carrier
floor (`noise.rss_dbfs`; white noise of sigma = rss * sqrt(n / (6 (nh - 1))) matches the estimator),
`add_matched_noise` adds it to both renders with fixed seeds (the compressed and the bypass render get
different seeds; the silences get the median level). The sigma of an excess value also carries the
reference's own sigma and a relative tolerance of the reference's harmonic (2 % with a bypass take,
10 % for the single take, whose extrapolation repeats only to about 7 %), so a large reference
harmonic cannot leave a significant residue. Clean tanh and table output stages are off with and
without a bypass take, pooled and per carrier; the real k2, k3 are still recovered.

Carrier check. Each carrier is also fitted alone and c2, c3 are compared at G = 5 and 10 dB; if they
differ by more than 30 % the result carries a warning and only the carriers >= 500 Hz are used
(`carrier_fallback`, `carrier_check`). A carrier whose c value is within 2 standard errors of zero is
skipped in the comparison, so a clean unit has nothing to disagree about and no warning. With the
reference subtracted the carriers agree to 0.1 %.

G reference. The analysis GR (`gr_db`) is relative to the mean gain of the first three (far below
threshold) steps; the DSP's G is the absolute GR. The fit adds the model's own GR at those steps
(`g_rested_db`: 0 for a curve that is flat 30 dB below the threshold, as hard and soft knees are; a
curve with a pedestal gives the pedestal), so G is the absolute GR; without a model the relative
GR is used and a warning is given. The result has the coefficients (and their
standard errors), `enabled`, the quadrature (imaginary) residual and, per step, measured against
predicted harmonics (amplitude and dBc).

`enabled` (the default of `gr_dist_enabled`) is true only when all of these hold (steps with at
least 1.5 dB of GR are "active"): at least 6 active steps; at least 3 active steps with an in-phase
H2 or H3 at least 3 sigma (above the noise floor; with a bypass take sigma also includes the spread
between `m1_in` and `m1_out`, so output-stage distortion seen through a changing gain is not
attributed to the gain cell); the fit explains at least 0.8 of the in-phase harmonic energy
(weighted); and the quadrature part is at most 0.5 of the in-phase part (noise alone gives about
1). With a bypass take (method `m1_in`) the input- and output-referenced results must also agree,
per harmonic: the ratio sqrt(sum(w sp^2) / sum(w y^2)) of their in-phase difference to the harmonic
(an amplitude ratio, `spread_h2` / `spread_h3`) must be at most 0.25. A harmonic over it carries
circuit distortion the reference model does not reproduce (seen through the changing gain), so the
gain cell's share of it cannot be separated: its coefficients are set to zero (`harmonics_off`), and
with both harmonics over it the fit is off. The check is per harmonic because a tanh output stage
makes odd harmonics only: pooled with a strong H2 its H3 misfit is diluted. Measured: a synthetic
input stage gives H2 0.065 / H3 0.10 (kept; a stronger input stage relative to the GR distortion can
cross the limit and lose a harmonic, which fails safe); a synthetic unmodelled output stage H3 0.28;
on the real DSP a tanh drive-2 unit against a reference drive of 1.9, 1.75, 1.5 or no stage gives
H3 0.69 to 0.99 (H3 set to zero, k2 kept within 1 %), against the exact drive H3 0.02 (k3 recovered).
With a single take (method 2), which cannot tell an input stage from an output stage, the
sub-threshold steps are checked for circuit distortion (H2 or H3 above max(1e-4, 3 sigma of the
noise) relative to the fundamental, on the last 3 steps at least 4 dB under threshold; a model with
an output stage counts as having it); when present, `enabled` is false with "single take with
output-stage distortion: record a bypass take" and `circuit_distortion` reports the finding. The
wizard always records the bypass take (`dist_out`). Otherwise (not enabled) the proposed fields are
zero and the unit is reported as having none, with the reasons. Tests on synthetic units: k2 and k3
recovered within 10 % with a bypass take (clean circuit or an input stage) and with a single take on
a clean circuit or a mild input stage (below the circuit-distortion floor; H3 within 20 % of the
peak); an unmodelled output stage with a bypass take keeps H2 only; clean units, noise-only takes, a
quadrature-phase distortion and a single take on a circuit with an output stage stay off. Tests on
the real DSP (`gr_dist_*` on `UniversalCompressor`, k2 = [0.004, 0.0003], k3 = [0.03, -0.0005]): the
pooled default with the reference subtracted gives k2 = [0.004, 0.0003] and k3 = [0.02998, -0.0005]
with and without a bypass take, and a soft-knee model is recovered too; a clean model is off at
100 Hz, at 1 kHz and pooled.

Limits. The two coefficients per harmonic are strongly correlated (G and G^2); when the circuit
reference is imperfect the quadratic coefficient moves most, and the fitted curves, not the
individual coefficients, are what is accurate; with a real-DSP tanh output stage and an exact
reference the coefficients are recovered within 3 %. Method 2 extrapolates the circuit term from the
sub-threshold steps in input level, so an output-stage term (which falls with the gain) can leave an
apparent GR distortion; a single take on a distorting circuit is therefore refused (see above). The
spread limit is a heuristic tuned on tanh and synthetic stages (a drive misfit of 1.5 % already
gives H3 0.39 and trips it): a smaller misfit may stay under it and bias k3, so the model's output stage should be fitted before GR
distortion is.

## 10. Stereo linking

Old analyser test: a loud left channel and a quiet right channel (and the reverse), first with a
common tone and then with uncorrelated noise; per-channel GR from RMS tells a linked detector from
independent detectors, and it cannot tell max from mean from sum.

The model supports four links, which act on the per-channel detector values:

- `max` (the louder channel),
- `mean` (RMS of the channel values, sqrt((dL^2 + dR^2) / 2)),
- `sum` (dL + dR),
- `independent`.

### Stereo link probe (`stereo_link_probe.py`)

Two channels. Channel A (L, then R mirrored) plays a 1 kHz tone at the reference level (about 10 dB
of GR, planned from the reference model's static curve); channel B is stepped relative to it:
silent (-inf), -12, -6, -3 and 0 dB, 5 s per step. The sweep is run correlated (the same tone in
phase on both channels) and uncorrelated (B carries 1.25 kHz), then mirrored, with 6 s of silence
between the four sweeps (about 130 s with markers). While B is silent a pilot tone (2.5 kHz, 40 dB
below the reference level) plays on it and measures its gain; a reference segment at the start
(every tone on both channels, 40 dB below the reference level) gives each channel's rested gain per
tone.

Analysis (`analyze_stereo_link`): per cell and channel, the gain at the channel's own tone by
narrow-band demodulation over the last second, minus the rested gain of that tone, is the
channel's GR. For each candidate link the per-channel GR is predicted by rendering the reference
model with that `stereo_link` through `UniversalCompressor` on the probe itself (`simulate_links`:
four renders, so topology, sidechain filters, detector and release are all included, as in
`fit_detector`) and averaging its GR over the same window. Each candidate then gets one free offset:
the mean of predicted minus measured GR is removed before the rms, so that a reference that is
slightly off in threshold, ratio or detector (a roughly constant GR error) does not decide, and the
link is told by the pattern of GR over the cells. The offsets are reported (`offsets`, in dB). The
best offset-free rms error is the detected link, `margin_db` is the second best error minus the best
and `confidence` = 1 - best / second. The result is `ambiguous` when the margin is below
max(0.5 dB, 3 x the pooled cell SE): the SE of a cell's GR is the scatter of 4 sub-windows of its
analysis window over sqrt(4), pooled (rms) over cells and channels; `margin_db`, `se_db` and
`margin_threshold_db` are reported. The classification is given for all cells and for the
correlated and the uncorrelated cells alone (the silent-B cells belong to both), and
`correlation_effect_db` reports how much the measured GR changes between a correlated and an
uncorrelated cell at the same level (about 0 for a link on detector values, large for a unit that
sums audio before its detector, which the model does not describe).

Synthetic renders through the model with each link are classified correctly, correlated and
uncorrelated, with offset-free margins of 0.8 dB (max, mean and sum are the closest: after the offset
is removed they differ only by the pattern over the unequal cells) and 3.3 dB (independent). Tests
with the reference threshold +-2 dB, ratio 3 for a 4:1 unit and an RMS 30 ms unit against a peak
reference all give the right link with margins of 0.56 to 3 dB. The hard cases are a feedback unit and
a feedforward reference of it: a feedback unit with a feedback reference is right but its margin
(0.46 dB) is below the 0.5 dB limit, so it is flagged `ambiguous`, and with a feedforward reference
the sum unit is read as `mean` with a margin of 0.39 dB, flagged `ambiguous` as well (a 0.2 dB floor
would have let it through as a confident wrong answer, so the floor is 0.5 dB). Across the perturbed
cases (reference threshold +-2 dB, ratio 3 and 6, RMS / peak detector mismatch both ways, a 1.5 s
release against 50 ms, soft knee, sidechain high-pass, feedback unit with feedback and with
feedforward reference) every wrong answer is flagged; correct answers with margins of 0.11 to 0.49 dB
are flagged too. The cell SE of noise-free simulations is below 0.02 dB, so the 0.5 dB floor decides;
a noisy recording (-45 dBFS white noise) has a cell SE of 0.2 dB and a threshold of 0.64 dB. The pilot's own detector contribution is ignored (it is in the
simulation, 40 dB below the reference level).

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

The per-sample loop of `UniversalCompressor` (linked, no external sidechain, up to 2 channels)
runs as a numba-compiled kernel (`complens/model_numba.py`) when numba is installed, about 20x
faster than the Python loop (`_process_fast_py` in `model.py`, the fallback). The kernel
reproduces the Python loop operation for operation in float64 and the parity tests
(`tests/test_model_numba.py`) require out and GR to agree to 1e-9 (in practice bit-identical).
Every parameter combination is compiled; none is left on the Python path. The Python loop runs
when numba is missing, when `COMPLENS_NUMBA=0`, or after any numba failure (logged once through
`warnings`; the process then stays on Python). Multi-channel (3+) and external-sidechain
rendering always use the Python loop.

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

1. **AM sweep detector response.** Done in Revision 8: the detector probe
   (section 4) measures the complex transfer GR modulation / level modulation
   over 0.3 .. 100 Hz and `fit_detector` picks the detector type, RMS window and
   peak release against it. Still open: running it on hardware and deciding the
   acceptance margin on real units (the margin is 20 % provisional).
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
