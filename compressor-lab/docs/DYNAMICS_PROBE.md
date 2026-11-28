# Dynamics probe (programme-dependent release)

The main CompLens probe measures one release time per burst. This second probe
exposes release that depends on history: the second release capacitor of an
SSL-style "Auto" release and the photoresistor memory of an opto cell. It
produces data only; no release model is fitted by `analyze-dynamics`.
Background and the spec it implements: `../../docs/reports/Auto release and optocell
models.md` (repo-root `docs/reports/`; sections "Probe additions" and "Fitting
method and metrics").

The existing probe (`complens probe`) is unchanged. The dynamics probe is a
separate WAV, rendered and analysed on its own.

## Run

```powershell
# with a fitted model: input levels are solved per target GR depth
python -m complens probe-dynamics --out captures\unit_dyn --model captures\unit\analysis\model.json
# reduced set (2 depths x 5 durations) for iteration
python -m complens probe-dynamics --out captures\unit_dyn --quick --model model.json
# without a model: fixed input levels, depth unknown
python -m complens probe-dynamics --out captures\unit_dyn

# render captures\unit_dyn\probe.wav through the unit at the same sample rate, then
python -m complens analyze-dynamics captures\unit_dyn\probe.wav processed.wav --out captures\unit_dyn\analysis
```

Options: `--tail` (tail T after each burst, never below 15 s), `--rest` (minimum
pilot rest before each reference burst, default 8 s), `--ref-tail` (pilot tail
after the reference burst; default: the full tail T, see Durations), `--pilot-db` (default -45 dBFS RMS),
`--seed`, `--sr`, `--channels` (default 2, identical L/R), `--bit-depth`
(default 32 = float). `analyze-dynamics` takes `--manifest` (default
`dynamics.json` next to the probe), `--out`, `--g0-mode` and `--channel` (see
Analysis).

Add `--markers` to put alignment clicks around the probe (5.5 s before, 1.5 s
after, so the duration grows by 7 s). The manifest segment times are shifted,
`analyze-dynamics` gives the same cell results as for the plain probe, and the
result gets a `markers` block (latency at both ends, drift in ppm). See
METHODOLOGY.md, "Alignment markers", and `complens check-markers`.

Write the probe and the main-probe captures to different directories: both
write a `probe.wav`.

## Durations (48 kHz, defaults)

| mode | duration |
|---|---|
| full | 1310 s = 21.8 min |
| reduced (`--quick`) | 641 s = 10.7 min |

The CLI prints the total. The fixed floor of T = 15 s after every burst
dominates. The reference burst's tail is the full T (>= 15 s), so it doubles as
the rest before the main burst: with the earlier 5 s reference tail the slow
state of a dual-release model had not decayed and the main burst of most matrix
and carrier cells started from a charged state (`pre_burst_flag`; on the
reduced probe with a dual 50 ms / 2 s model 7 of 12 matrix and carrier cells
were flagged, 0 now). A separate `rest` segment is only added when the
preceding pilot is shorter than `--rest`; it normally is not. Per-group
breakdown for the reduced set: matrix 329 s, gap 71 s, trains 35 s, steps 46 s,
transient bed 25 s, carrier cells 78 s, random 43 s, start-up 13.5 s. Full set:
matrix 898 s, gap 141 s, random 73 s, others as reduced. `--ref-tail 5`
restores the old shorter probe (full 1050 s, reduced 521 s) at the cost of the
rest-state guarantee.

## Level targeting and the detector domain

Segments are specified by target GR depth (dB). With `--model` each depth is
converted to an input level (sine RMS dBFS):

- The model's gain computer compares the *detector* output with `threshold_db`.
  For a sine of RMS level L, a peak detector sees L + 3.01 dB (sine peak is
  RMS + 3.01 dB, minus a small ripple droop from `detector_release_ms`); an RMS
  detector sees L.
- `LevelPlanner` runs the model's own detector recursion (sidechain filters,
  input gain, peak or RMS follower) on a unit sine at the carrier, keeps the
  steady-state detector waveform, and solves
  `mean_i target_gr(L + 3.01 + det_db_i) = depth` by bisection using
  `complens.model.target_gr` (so the measured `curve` is honoured).
- The static curve is taken to map input level to steady-state GR (closed loop
  for feedback units, which is how the analyser measures it).
- Levels are limited to -3.0 dBFS RMS (0 dBFS peak). An unreachable depth is
  clamped and reported (`depth_achieved_db` in the manifest, warning printed).
- `stereo_link`: with `sum` the gain computer sees the sum of the channel
  detectors, so an identical-L/R probe on 2 channels is planned 6.02 dB lower
  (20 log10 channels). `mean`, `max` and `independent` need no correction.
- Pilot check (with `--model`): the build fails when the model's GR at the
  pilot level (same detector chain and link) is >= 0.01 dB and names the
  `--pilot-db` to use. A pilot less than 15 dB below the threshold in the
  detector domain only adds a warning (advice), since a real unit with a softer
  knee may still compress it. Without a model neither can be checked and a
  warning is recorded.

Without `--model`, fixed levels are used, interpolated from 3/6/12/18 dB ->
-30/-24/-18/-12 dBFS RMS. The manifest then has `depth_db: null` and
`level_db` set; the analyser labels cells by input level. `nominal_depth_db`
always holds the matrix label.

## Segments

All tones are 1 kHz sines unless stated, on a phase-continuous pilot of the same
carrier (default -45 dBFS RMS) so the gain is measurable during recovery.
Level changes are 0.5 ms raised-cosine transitions (down as well as up). A
carrier change starts the new sine at the value and slope sign of the old one.

Initial part: 1 s lead-in silence, sync noise and level reference (reused from
the main probe), then `initial_rest` (10 s pilot) which defines the rested gain
g0.

| group | segments (kinds) | purpose |
|---|---|---|
| matrix | `rest`, `ref_burst`, `ref_tail`, `burst`, `tail` per cell | Depth x duration. Full: 3/6/12/18 dB x 50 ms/200 ms/1 s/3 s/10 s/30 s. Reduced: 6/12 dB x 50 ms..10 s. Cells run in a seed-shuffled order that is not monotonic in depth or duration. Separates a slow node that has to charge (slow amplitude grows with duration) from an opto dose (time constant stretches) and from depth-dependent release. |
| (cell detail) | `rest` is only added when the preceding pilot is shorter than `--rest` (a previous tail T counts as rest). `ref_burst` is 50 ms at the cell's depth followed by `ref_tail` (the full T, >= 15 s, so the main burst starts rested); `burst` is the main burst; `tail` is T (>= 15 s). | The reference burst checks the unit is at rest before the cell (memory check). |
| gap | `hard_burst` (deepest depth, 10 s; 5 s reduced), `pilot_gap` g, `probe_burst` (mid depth, 200 ms), `tail`. g = 0.5, 2, 8 s (full adds 30 s) | Reads residual slow state directly: attack/peak/release of the probe burst after a gap. The rested probe burst for comparison is the matrix cell (mid depth, 200 ms). |
| train | 8 x `train_burst` 200 ms with 300 ms `train_gap`; 8 x 50 ms with 150 ms gaps; `tail` | Build-up across repeated bursts (slow node saturating, opto accumulation). |
| step | `step_a`, `step_b`, `tail`: deep 3 s -> mid 5 s (step_down), mid 3 s -> deep 5 s (step_up), no pilot between | Whether release goes toward zero or toward the new target; level-dependent behaviour. |
| transient | `transient_bed`: mid-depth bed 10 s with 5 ms peaks +12 dB above the bed every 1 s (peaks listed in the manifest), `tail` | Transient release with sustained memory present. |
| carrier | the (12 dB, 1 s) matrix cell at 100 Hz and 5 kHz (own rest at that carrier) | Frequency dependence (EL panel, sidechain filtering). Same input level as the 1 kHz cell. |
| random | `random_seq`: seeded piecewise-constant 1 kHz level sequence, segment lengths log-uniform 20 ms..4 s, levels uniform between the pilot and the deepest level; 60 s (30 s reduced); `tail` 5 s | Validation / fitting material. The piece table (offset, duration, level) is in the manifest. |

## Manifest: `dynamics.json`

`kind: "complens_dynamics_probe"`, `version: 1`, `sample_rate`, `channels`,
`seed`, `duration`, `mode`, `carrier_hz`, `pilot_db`, `model` (path, name,
threshold_db, detector, pilot_margin_db, or null), `levels` (nominal depth ->
input level and achieved depth), `warnings`, `config` (every option) and
`segments`. Segments are contiguous and cover the whole file. Each has `id`,
`kind`, `start`, `duration`, `level_db`, `group`, `cell`, `carrier_hz`,
`depth_db` (intended, null without a model), `nominal_depth_db`,
`depth_achieved_db`, plus group extras (`gap_s`, `index`/`count`, `peaks`,
`pieces`, `bed_level_db`).

## Analysis: `analyze-dynamics`

1. Alignment: latency and polarity from the sync noise + level reference with
   the same `estimate_delay` the main analyser uses (integer-sample shift).
2. Gain by lock-in: input and output are demodulated at the carrier and
   low-passed with a rectangular moving average over an integer number of
   carrier periods. `gain = |out| / |in|`;
   `GR_dB(t) = -(20 log10 gain - g0_dB)`. GR is the net gain change, including
   any makeup that tracks GR.
3. g0 is the rested pilot gain at that carrier: the initial rest for 1 kHz, the
   cell's own rest for 100 Hz and 5 kHz. `--g0-mode tail` (default) takes the
   median of the last 3 s of the rest; `after2s` takes the median of everything
   after its first 2 s. The level reference tone leaves slow-release GR that
   decays through the initial rest; on a dual-release test model (50 ms / 2 s)
   `after2s` biased every envelope by 0.11 dB (GR RMSE 0.110 dB, t50 error 7 %)
   and `tail` gave 0.032 dB and 2 %. The report warns when the rest gain spreads
   by more than 0.2 dB (p95 - p5).
4. Time resolution: the window is the larger of 2 periods and about 2 ms,
   rounded up to an integer number of carrier periods. Step-response rise is
   about one window and the -3 dB bandwidth about 0.44 / window (220 Hz at
   2 ms); faster features are not resolved. The window is centred to within
   half a sample. Window by sample rate (samples / ms):

   | carrier | 44.1 kHz | 48 kHz | 96 kHz |
   |---|---|---|---|
   | 100 Hz | 882 / 20 | 960 / 20 | 1920 / 20 |
   | 1 kHz | 441 / 10 | 96 / 2 | 192 / 2 |
   | 5 kHz | 441 / 10 | 96 / 2 | 192 / 2 |

   At 44.1 kHz an integer number of periods needs 441 samples (10 ms) for the
   1 kHz and 5 kHz carriers, so time resolution is five times coarser there.
   Prefer 48 kHz or 96 kHz when attack and short-burst detail matter.

   **Channels:** only one channel is analysed, channel 0 (left) by default;
   `--channel N` selects another. When the files have a second channel the
   analyser also computes its GR over the matrix cells (from 0.1 s before the
   burst to 1 s after its end) and warns if it differs from the analysed channel
   by more than 0.5 dB RMS, naming the `--channel` option to analyse the other
   one.
5. Per cell the results hold: every burst-like segment (pre-burst GR, peak, GR
   at burst end, min), attack times `attack_t50_ms` / `attack_t90_ms` (time from
   the burst start to first cover 50 % / 90 % of the rise from the pre-burst GR
   to the burst's peak GR, so gap and train bursts that start with residual GR
   are measured correctly; from the full-rate envelope; null if the rise is
   below 0.1 dB), post-burst overshoot
   (`post_overshoot_db` = max GR in the first 50 ms after the burst end minus
   the GR at burst end; `post_overshoot_flag` when it exceeds 0.2 dB, listed
   under "Flags" and `fingerprints.post_burst_overshoot`), recovery times t50/t90/t99 (first crossing of
   (1-p) x GR at burst end after the burst end; null if not reached inside the
   window or if the target is below 0.02 dB; the reference is the GR at burst
   end, so when GR is still rising at burst end (overshoot flagged) t50/t90 are
   relative to that smaller end value, not the later peak), GR 1 s after burst end, residual
   GR at the tail end (median of the last min(1 s, 25 %) of the window),
   `incomplete_recovery` (residual > 0.2 dB), the reference burst (start GR,
   peak, end, residual; `memory_flag` if it does not start from 0 +- 0.2 dB),
   `pre_burst_flag` (main burst does not start from 0 +- 0.2 dB), group
   extras, and an NNLS release spectrum for matrix and carrier tails.
6. Envelope: at most 2000 points per cell: `t_s` relative to the principal burst
   start (`t0_abs_s` gives the absolute time of that start), linear over the
   burst portion, log-spaced from 0.5 ms after each burst start (to the burst
   end, so long bursts keep their attack) and after each burst end (to the end
   of the window).
7. Fingerprints (descriptive only): t50/t90/t99 vs duration per depth,
   slow-amplitude proxy (GR 1 s after burst end vs duration), gap-test residual
   vs gap with the rested reference, train build-up, step results, carrier
   comparison, and per matrix tail an NNLS (Lawson-Hanson, numpy) spectrum
   GR(t) = sum a_i exp(-t/tau_i) + constant over 24 taus geometrically spaced
   5 ms..30 s fitted from 5 ms after the burst end; dominant clusters are listed
   with tau and weight in dB.

Outputs in `--out`: `dynamics.json` (`kind: "complens_dynamics_analysis"`; named
`dynamics_results.json` if that would overwrite the manifest) and
`dynamics_report.md`. A capture with incomplete recovery is flagged, not
rejected; a bypass or silent capture produces warnings and null recovery times.

## Limits

- Fundamental-only: output stages that distort the carrier are measured at the
  fundamental.
- The model-planned level for the 100 Hz carrier cell is the 1 kHz level, so
  its GR differs by whatever the unit does at 100 Hz (that is the measurement).
- At 100 Hz the model's per-sample GR ripples at the carrier rate; compare
  extraction against the window-averaged GR there.
- The NNLS tau grid (24 taus, 5 ms..30 s) is strongly collinear, and over a 15 s
  tail the 30 s tau trades off against the constant term. Do not over-interpret
  the weights of long taus or the constant; only the dominant short/medium
  clusters and the fit residual are meaningful.
- The analyser reads one channel per run (default 0, `--channel 1` for the other) and warns if the other channel differs by > 0.5 dB RMS on the matrix cells.
- The analyser reads the whole WAV into memory (float64): about 0.8 GB per file
  for the full probe at 48 kHz.

## Fitting the release shape

`analyze-dynamics` only measures. `complens fit-release` turns its result into a
release model with a linear-in-dB term (`CompressorParams.release_lin_db_s`, see
METHODOLOGY section 6): `dGR/dt = -(r_lin + (GR - target) / tau)`. `r_lin = 0` is
the classic exponential in dB, a very large tau (1e6 ms) is linear in dB.

```powershell
python -m complens fit-release captures\unit_dyn\analysis\dynamics_results.json `
    --model captures\unit\analysis\model.json --out captures\unit_dyn\model_release.json `
    --report captures\unit_dyn\release_fit.md [--no-fit-hold] [--form combined|exponential|linear]
```

(`dynamics_results.json` is the `analyze-dynamics` output; it is named
`dynamics.json` unless the manifest sits in the same directory.)

Data (decimated envelopes in the result, resampled to 1 ms): every matrix cell
with a burst >= 0.2 s (all depths; GR has reached its target), the gap-test probe
bursts, and the release part of a step cell whose second level is lower than the
first (release toward the measured plateau of step B; the step-up cell has no
release and is skipped). Each tail starts at the measured GR at the burst end
(`end_gr_db`; for the step, step A's end GR) with target 0 dB (pilot is below
threshold) or the step-B plateau, and runs until GR is within 0.1 dB of the
target plus 100 ms. Cells are weighted equally; the objective is the RMS over
cells of the per-cell GR RMSE in dB. The model is evaluated in closed form (the
exact solution of the discrete recursion at the probe sample rate), so the fit
takes a few seconds.

Parameters: `release_ms` 1 ms .. 1e6 ms (log grid, 49 points), `release_lin_db_s`
0 .. 2000 dB/s (0 plus a 60-point log grid), optional `hold_ms` 0 .. 100 ms
(fitted by default in the CLI; `--no-fit-hold` keeps the input model's hold;
the Python API `fit_release_shape(..., fit_hold=False)` defaults to off). The best three
distinct grid points are refined with Nelder-Mead on (ln tau, sqrt(r), sqrt(hold)).
The pure exponential (`r = 0`) and pure linear (`tau = 1e6 ms`) forms are fitted
too. The report (markdown, also returned by `fit_release_shape`) lists, for each
form: parameters, overall RMSE, RMSE per matrix depth and for the gap and step
tails, t50/t90 predicted vs measured per depth, and flags for any parameter at
a bound. It also fits (tau, r) separately per depth and flags a systematic depth
trend the two-parameter law cannot follow (one depth > 0.5 dB RMSE while all
others are < 0.2 dB); the per-depth best (tau, r) tell whether a rate-vs-depth
table is needed.

The output model is a copy of the input with `release_mode = "single"`, the
programme table cleared, and `release_ms`, `release_lin_db_s` set (and `hold_ms`
with the default hold fit). A `program` input is converted because the combined law
already carries the depth dependence in `r_lin`; dual/auto fields are left in
place but unused (the new term is ignored in those modes, except a dual/auto
model with a zero fast or slow time, which runs as single and applies it).

Known bias: the fit assumes the sidechain target drops to 0 at the burst end. A
peak detector with a 5 ms release keeps the target up for about 10 ms, which on a
synthetic tau 300 ms / r 20 dB/s model biases the fit to tau +6 %, r +2 %
(1 ms detector: tau +2 %, r +2 %). The tests cover both.

Results on the three plugin captures of 2026-11-28, without the hold fit
(combined / exponential / linear fit RMSE in dB; `scratch\release_shape\` holds
elease_shape` holds
the reports). With the default hold fit: bus_fast tau 80.5 ms, r 144 dB/s,
hold 4.8 ms, RMSE 0.26; bus_auto RMSE 0.35; lala_heavy unchanged (0.11).

| capture | combined (tau ms, r dB/s) | RMSE comb / exp / lin |
|---|---|---|
| bus_auto | 1635, 7.45 | 0.36 / 1.16 / 0.68 |
| bus_fast | 105, 138 | 0.40 / 0.95 / 0.54 |
| lala_heavy | 71974, 4.20 | 0.11 / 1.24 / 0.11 |
