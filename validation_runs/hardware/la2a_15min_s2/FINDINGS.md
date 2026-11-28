# LA-2A session 2 (2026-11-28): heavier setting, release memory confirmed

Recording: one mono take (`session_take.wav`, 745.0 s, peak -2.85 dBFS, no
clipping), split with `split-session`: all three files found, NCC 1.00,
drift 0.00 ppm, cut latency 0.25 s + 0.45 samples (same chain as session 1).
Calibrated for about 10 dB GR on the -18 dBFS tone. Settings (`01_main/settings.json`,
from `panel.png`): Compress mode, Peak Reduction about 55, Gain about 33, meter on GR. Session 1 (light setting) is in `../la2a_15min/`.

## Operating point

| | session 1 | session 2 |
|---|---|---|
| fitted threshold (peak) | -16.8 dB | -25.0 dB |
| ratio / knee | 4.3 / 3.5 dB | 4.35 / 4.5 dB |
| GR at -24 / -18 / -12 / -4 dBFS sine (model) | 0 / 1.6 / 5.8 / 12.3 | 3.0 / 7.5 / 12.3 / 18.9 |
| calibration tone out (in -18 dBFS) | -21.5 dBFS | -25.9 dBFS |
| attack (10-90 %) | 47 ms | 23 ms |
| release (main-probe fit) | dual 36 / 463 ms | dual, 303 ms |
| validation corr / GR RMSE | 0.968 / 0.53 dB | 0.984 / 1.18 dB |
| validation attack / release segment RMSE | 0.68 / 0.38 dB | 1.98 / 0.82 dB |

About 8 dB more Peak Reduction; ratio and knee stay the same, as an LA-2A
should (Peak Reduction moves the threshold). The calibration tone reached
about 7.5 dB GR by the model, a bit under the 10 dB target (the meter reading
creeps up for several seconds on a steady tone).

## Release memory (dynamics probe, fixed levels)

Release after bursts of increasing length, same input level:

| input | burst | GR at end | t50 | t90 | t99 |
|---|---|---|---|---|---|
| -24 dBFS | 0.2 s | 1.5 dB | 26 ms | 187 ms | - |
| | 2 s | 2.8 dB | 75 ms | 560 ms | 1.5 s |
| | 20 s | 3.2 dB | 127 ms | 1250 ms | 3.4 s |
| -18 dBFS | 0.2 s | 6.1 dB | 27 ms | 274 ms | 1.3 s |
| | 2 s | 7.2 dB | 63 ms | 667 ms | 2.7 s |
| | 20 s | 7.7 dB | 116 ms | 1516 ms | 5.1 s |

- t90 grows 5-7x from 0.2 s to 20 s bursts while depth grows only 1-2 dB.
- The release spectra show the same short components every time (5-50 ms)
  plus slow ones whose weight grows with exposure (2-2.6 s component, 0.6 dB
  after 2 s, 1.2 dB after 20 s at -18 dBFS): a multi-scale decay, as in the
  CdS three-regime literature.
- Gap test: a short burst at -24 dBFS 0.5 s after a 5 s hard burst releases
  with t90 1645 ms, 3 s after it 1227 ms, against 187 ms rested: the cell
  remembers the hard burst for seconds (history/dose effect, not only a
  charging node). (Report note: the gap table's "rested reference" row picks
  the -18 dBFS cell; the matching rested cell is -24 dBFS / 0.2 s.)
- Burst train (8 x 200 ms at -24 dBFS): GR builds up by 1.0 dB.
- Attack also has memory and two stages: GR keeps rising during long bursts
  (6.1 dB at 0.2 s, 7.2 at 2 s, 7.7 at 20 s at -18 dBFS).
- Session 1's main-probe bursts showed the same (release tau 36 -> 402 ms from
  50 ms to 2 s bursts).

## Memoryless release law does not fit

`fit-release` (`release_fit.md`): best combined fit is exponential 123 ms,
RMSE 0.46 dB, predicted t90 283 ms for every cell against 187-1516 ms
measured. The linear term goes to zero. As expected: the release depends on
exposure history, which needs the opto-dose model (report
`docs/reports/Auto release and optocell models.md`).

## Next

1. Opto-dose release model in `model.py`: a history state m (charges with GR
   exposure, decays over seconds-tens of seconds) that lengthens the release
   (fast -> slow) and shortens the attack; fit it to this dynamics capture
   (matrix, gap, train, steps) and the main-probe bursts of both sessions.
2. Session 1 knob values are unknown (same Compress mode assumed: same fitted ratio).

## Opto model (`complens fit-opto`, 2026-11-28)

New `release_mode = "opto"` (K parallel branches, branch i follows w_i * target with
its own charge and release time constant; optional dose stretch of the fast branch
release by the fill of the slowest branch; METHODOLOGY section 6). Fitted to the
whole dynamics capture (395 s trace at 1 ms, random segment held out); full report
`opto_fit.md` / `opto_fit.json`, model `model_la2a_opto_v1.json` (was `model_la2a_opto.json` before v2).

Recommended (lowest pseudo-BIC under objective `logtime_t90` = log-time weighted GR
error + t90 term; the t90 term drives the ranking - K=2 +dose has slightly lower
train/held-out RMSE, 0.176 / 0.275 dB, but worse t90): **opto K=3 +dose**, 9 parameters: weights 0.72 / 0.18 / 0.09, charge 44 / 228 /
5644 ms, release 35 / 682 / 5636 ms, dose k 5.2 (stretches the 35 ms release).

| fit on session 2 | params | train RMSE dB | held-out RMSE dB | mean abs ln(t90 pred/meas) |
|---|---|---|---|---|
| single exponential | 2 | 0.246 | 0.350 | 0.68 |
| dual | 4 | 0.219 | 0.320 | 0.49 |
| opto K=2 | 5 | 0.183 | 0.284 | 0.19 |
| opto K=3 +dose | 9 | 0.195 | 0.279 | 0.12 |

t90 (ms), measured / opto K=3 +dose / single exponential: -18 dBFS 0.2 / 2 / 20 s
274 / 226 / 611, 667 / 668 / 611, 1516 / 1286 / 611; -24 dBFS 187 / 226 / 611,
560 / 667 / 610, 1250 / 1284 / 610; gap probe after a 5 s hard burst (0.5 s / 3 s
gap, rested 187) 1646 / 1894 / 611, 1227 / 1126 / 611. The memoryless forms predict
one t90 for every cell; the opto model reproduces the 5-7x growth with burst length
and the history effect. Plain GR RMSE (the literal objective) is dominated by the
15 s near-zero tails, so it hardly constrains t90 (its best fit predicts 540 /
1146-1273 ms for the 0.2 s / 2-20 s cells); hence the second objective.

Not reproduced: the 8 x 200 ms train build-up (1.04 dB measured, 0.15 predicted), the
first-burst GR at -24 dBFS (2.3 dB predicted vs 1.5 measured: attack is faster after
recent activity), and GR above the static curve after 20 s (measured 7.7 / 3.2 dB vs
7.4 / 2.8 dB). The static curve is frozen from the main probe.

Main-probe validation (full probe, session 2) is worse with the opto model than with
the original dual model: corr 0.972 vs 0.984, GR RMSE 1.51 vs 1.18 dB, attack segment
5.75 vs 1.98 dB, release segment 0.73 vs 0.82 dB. The dynamics capture only reaches
8 dB GR; the main probe goes to 14-19 dB and its bursts attack much faster (the
fitted 44 ms attack is too slow there: a 50 ms burst reaches 6.0 of 12.4 dB), i.e.
attack time depends on level. Predicted main-probe release taus (dominant tau, ms)
130 / 98 / 198 / 228 vs measured 303 / 172 / 303 / 402 for 50 / 200 / 1000 / 2000 ms.

Cross-session: session 1's own static curve with the session-2 release parameters
predicts session 1's dynamics trace to 0.130 dB RMSE (held out 0.150; zero GR would
be 0.493), t90 after 20 s / 2 s bursts 1285 / 668 ms vs 1340 / 530 ms measured. Its
main-probe bursts: tau 98 / 85 / 198 / 228 ms vs 36 / 198 / 303 / 402 (the growth is
2.3x against 11x measured). A joint refit (shared parameters) barely moves the
parameters (k 6.5) but makes the session-2 main-probe attack worse (5.89 dB).

### Opto model v2: joint fit with the main probe, attack refinements (2026-11-28)

The v1 model (`model_la2a_opto_v1.json`, `opto_fit.md`) was superseded after it lost the full-probe
validation to the dual model. v2 adds, to the opto recursion, a level-dependent attack of branch 0
(`opto_level_k`: charge time constant divided by `1 + k * overshoot / 10 dB`), a history-dependent
attack (`opto_hist_k`: further divided by `1 + k * m`, m = fill of the slowest branch, optionally also on
the middle branch's charge) and optional plateau creep (`opto_creep`: the slowest branch's target is
`w_last * u * (1 + c)`; the static curve comes from 8 s steps that already contain part of the slow
charge). All are off by default (bit-identical to v1). The fit now uses the dynamics probe and the
main-probe segments together (static staircase, knee scan, 4 kHz attack and release bursts + tails,
distortion steps; 189665 samples and 40 plateau / burst-end points) with the log-time and t90 terms of
v1 (t90 weight 3). Held out: the dynamics random segment, the main-probe programme noise (audio-rate
model) and session 1. Full report: `opto_fit_v2.md` / `opto_fit_v2.json`; the same run with t90
weight 1 is `opto_fit_v2_t90w1.md` (better full-probe numbers, but it loses the 2 s -> 20 s t90 growth:
923 vs 930 ms predicted against 667 / 1516 measured).

Recommended (release memory kept, then lowest mean rank over held-out and full-probe errors): **opto K=3
+dose +lvl +hist**, 11 parameters, `model_la2a_opto.json`: weights 0.83 / 0.12 / 0.045, charge 88 / 112 /
4709 ms, release 13.7 / 1560 / 7762 ms, dose k 15.6, level k 3.8, history k 8.9 (no parameter at a bound).

| session 2, audio-rate model on the full main probe | corr | GR RMSE dB | attack segment | release segment | programme noise RMSE / corr |
|---|---|---|---|---|---|
| original dual | 0.984 | 1.18 | 1.98 | 0.82 | 2.70 / 0.60 |
| opto v1 (dynamics only) | 0.972 | 1.51 | 5.75 | 0.73 | 2.50 / 0.51 |
| **opto v2, K=3 +dose +lvl +hist** | 0.981 | 1.33 | 1.62 | 0.68 | 3.00 / 0.52 |

It beats the dual model on the attack segment (1.62 vs 1.98 dB) and the release segment (0.68 vs 0.82)
and, at control rate, the attack-burst rise times are right (10-90 % rise 3 / 10 / 18 / 26 / 36 / 38 ms
for 5-500 ms bursts against 3 / 9 / 14 / 19 / 29 / 39 measured; v1: 3 / 17 / 40 / 72 / 120 / 154) with
end GR 7.5 / 10.1 / 10.9 / 11.3 / 11.8 / 11.9 dB against 7.8 / 10.7 / 11.7 / 12.1 / 12.5 / 12.8 (v1: 2.8 /
3.7 / 6.7 / 9.0 / 10.6 / 11.2). **It still loses to the dual model on full-probe GR RMSE (1.33 vs 1.18 dB)
and slightly on output correlation (0.981 vs 0.984), and on the programme-noise segment (3.00 vs 2.70
dB, corr 0.52 vs 0.60).** The GR RMSE is carried by the sidechain tones, not by the dynamics: static
steps 0.34 dB (dual 0.35), distortion steps 0.13 (0.31), knee steps 0.28 (0.16), but the five 0.75 s
sidechain tones 3.46 dB (dual 3.05; 40 Hz is 6.4 dB low and 10 kHz 3.9 dB low for every model, the main
model's sidechain filter has no high-frequency emphasis and the 40 Hz ripple is not reproduced). Without
the tones both models are at 0.29 dB. The opto model reaches less of the target within 0.75 s, which is
physically right but costs 0.4 dB against the dual model on those tones. The tone segments were not fitted.
The same static mismatch puts the 4 kHz bursts about 1.4 dB below the measured GR (all models).

Release memory: t90 (ms) after the burst, measured / v1 / v2: -18 dBFS 0.2 / 2 / 20 s 274 / 226 / 216,
667 / 668 / 627, 1516 / 1286 / 1101; -24 dBFS 187 / 226 / 269, 560 / 667 / 626, 1249 / 1284 / 1085; gap
test 1646 / 1894 / 2091 and 1227 / 1126 / 1140; mean abs ln error 0.12 (v1) -> 0.19 (max 0.21 -> 0.36),
held-out random segment 0.279 -> 0.265 dB. So the release memory is kept but the 20 s cells lose about 15 %.
Variants (11 parameters or fewer) that keep v1's t90 accuracy exactly (+creep 0.13, +lvl +hist +creep 0.13) put
the creep at its bound (0.96-0.99) and attack or time constants at bounds; the plain K=3 +dose joint fit
(9 parameters, no refinement) already gets the attack segment to 2.11 dB (the main-probe data does most of
the work), the refinements take it to 1.6 and keep the held-out error down.

Not fixed: the 8 x 200 ms train build-up (measured 1.59 -> 2.63 dB over the train, 1.04 dB; v2 predicts 2.64 ->
2.73, build-up 0.09 dB; v1 0.15). The first burst from rest is too fast: the level term `1 + k * overshoot /
10` cannot be both about 16 ms at 12 dB overshoot (4 kHz bursts) and about 300 ms at 2.7 dB overshoot (this
train); a power law in the overshoot or a separate rested-cell state is needed. The dominant release tau of
the main-probe release bursts is still about 1.5-2x too short (130 / 85 / 149 / 228 ms vs 303 / 172 / 303 /
402; the multi-exponential measure is noisy). Session 1 with session 2's release parameters and its own
static curve (no refit): validation corr 0.970 (dual 0.968), GR RMSE 0.41 (0.53), attack 0.53 (0.68), release
0.33 (0.38): better than the dual model on all four; its dynamics trace 0.140 dB (held out 0.161; v1 0.130 /
0.150, zero GR 0.493).

Cost: one evaluation of the dynamics trace (395 s) and the main-probe trace (276 s) takes 25 ms for K=3 +dose
and 47 ms with the level attack (the overshoot is stepped in a Python loop until it is below 1e-6 dB; 57 ms
at 1e-12); each variant needed about 25000 evaluations (stage 1: 23-42 min with 14 processes on 12 cores) plus
a nested polish; the whole run (7 variants, 2 sessions, 9 models audio-rate) took 88 minutes. Control rate vs the 48 kHz model on the whole
dynamics probe 0.022 dB RMS (max 0.18); on the main probe's sine blocks 0.094 dB RMS for the generic 1 ms loop
(`simulate_dynamics`; 3 ms around segment starts excluded) and 0.111 dB for the per-segment closed form used
in the fit (no detector release; max 6.9 dB in the first 3-6 ms of fast steps, where the 1 ms step is
coarser than the 2-4 ms attack).
