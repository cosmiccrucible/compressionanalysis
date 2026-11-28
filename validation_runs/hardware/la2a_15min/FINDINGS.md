# LA-2A session 2026-11-28: first results

Recording: one mono 24-bit 48 kHz take (`session_take.wav`, 770.7 s, peak
-3.55 dBFS), split with `complens split-session` into the three files.
No loopback/chain pass (interface colour is inside the model; acceptable for a
modern interface). Settings sheet (knob values) not filled in yet.

## Alignment

| file | found at | latency in cut | drift | NCC |
|---|---|---|---|---|
| 00_calibration | 4.12 s | 0.25 s + 0.46 samples | +0.01 ppm | 1.00 |
| 01_main | 42.12 s | 0.25 s + 0.46 samples | -0.00 ppm | 1.00 |
| 02_dynamics | 338.12 s | 0.25 s + 0.45 samples | +0.00 ppm | 1.00 |

Playback and record shared one clock (no drift); no resampling needed.

## Operating point (lower than planned)

The calibration tone (-18 dBFS) came back at -21.5 dBFS, and the fitted model
gives about 1.5 dB GR at -18 dBFS, not the planned 10 dB. GR by input level
(model): -24 dBFS 0.0 dB, -18 dBFS 1.6 dB, -12 dBFS 5.9 dB, -8 dBFS 9.1 dB,
-4 dBFS 12.3 dB. So Peak Reduction was set lower than intended (or the meter
was not in GR mode). The main probe still covers 0-12 dB GR; the dynamics probe
(fixed -24 / -18 dBFS) only reached 0-1.7 dB.

## Main model (`01_main/analysis/`)

Feed-forward, peak detector, threshold -16.8 dB (peak domain), ratio 4.3:1,
knee 3.5 dB, attack 47 ms (10-90 %), release dual 36 / 463 ms, sidechain
low-pass. Full-probe validation: correlation 0.968, GR RMSE 0.53 dB (attack
segment 0.68 dB, release 0.38 dB). HISE export in `01_main/analysis/hise/`.

## The cell has memory (first real evidence)

Main-probe release bursts (-12 dBFS, about 6-7 dB GR):

| burst | GR at end | dominant release tau |
|---|---|---|
| 50 ms | 5.8 dB | 36 ms (+ 0.7 dB at 463 ms) |
| 200 ms | 6.2 dB | 198 ms |
| 1 s | 6.9 dB | 303 ms |
| 2 s | 7.2 dB | 402 ms |

Release slows about 11x from a 50 ms to a 2 s burst while depth changes by only
1.4 dB: duration memory, as in the opto research (Stroe 2018). Attack also
keeps slowing with burst length (tau 1.4 ms for 5 ms bursts to 39 ms for
500 ms), and in the dynamics probe GR keeps rising through a 20 s burst
(1.24 dB after 2 s, 1.74 dB after 20 s at -18 dBFS), with t90 1340 ms after
20 s vs 530 ms after 2 s. None of the plugins (LALA, BUSTERse) showed this.

The release-shape fit on the dynamics capture (`release_fit.md`) is not
meaningful at 1-2 dB depth (exponential 265 ms, RMSE 0.16 dB, rate at 0).

## Next

1. Second short session at the same knob settings (or with Peak Reduction
   re-set and a new main probe): a dynamics probe targeted from this model
   (`probe-dynamics --model 01_main/analysis/model.json`), so the matrix hits
   6 and 12 dB GR. 6.7 min + calibration. Record the knob values.
2. Build the opto-dose release model (history state that stretches release and
   speeds attack) and fit it to the main-probe release bursts plus the new
   dynamics capture.

## Opto model (cross-session check, 2026-11-28)

The opto release model (`release_mode = "opto"`) was fitted on session 2's dynamics
capture (`../la2a_15min_s2/opto_fit.md`, model `model_la2a_opto_v1.json`: K=3 +dose,
release 35 / 682 / 5636 ms). Applied here with this session's own static curve
(threshold -16.8) and no refit it predicts the dynamics trace to 0.130 dB GR RMSE
(held-out random segment 0.150 dB; a zero-GR prediction gives 0.493 dB). The only
cells with measurable GR (-18 dBFS) release as t90 1285 ms (20 s burst, measured
1340) and 668 ms (2 s burst, measured 530). The main-probe release bursts (-12
dBFS) come out at dominant tau 98 / 85 / 198 / 228 ms for 50 / 200 / 1000 / 2000
ms, against 36 / 198 / 303 / 402 measured: right direction, too weak (2.3x growth
vs 11x) and a 50 ms burst only reaches 3.2 of 5.8 dB GR because the 44 ms attack is
slower than the real attack at this level. Full-probe validation of that model on
this session: corr 0.970, GR RMSE 0.42 dB (original 0.53), attack segment 1.95 dB
(original 0.68), release 0.36 dB (original 0.38).

### Opto v2 (joint fit on session 2, applied here without refit, 2026-11-28)

The v2 opto model (`../la2a_15min_s2/model_la2a_opto.json`: K=3 +dose +lvl +hist, level- and
history-dependent attack, fitted on session 2's dynamics probe and main-probe segments; report
`../la2a_15min_s2/opto_fit_v2.md`) with this session's own static curve (threshold -16.8 dB) predicts: dynamics
trace 0.140 dB RMS (held out 0.161; v1 0.130 / 0.150; zero GR 0.493); main-probe attack bursts: 10-90 % rise 4 /
15 / 31 / 50 / 68 / 70 ms for 5-500 ms against 3 / 12 / 25 / 43 / 63 / 87 measured (v1: 3 / 17 / 39 / 71 / 120 /
155) and end GR 2.1 / 4.3 / 5.4 / 5.9 / 6.3 / 6.4 dB against 2.2 / 4.5 / 5.4 / 5.9 / 6.3 / 6.6. Full-probe
validation with the audio-rate model: corr 0.970 (dual 0.968, v1 0.970), GR RMSE 0.41 dB (0.53; v1 0.42),
attack segment 0.53 (0.68; v1 1.95), release segment 0.33 (0.38; v1 0.36): better than the original dual
model on all four, and the attack failure of v1 is gone. The dominant release tau of the release bursts is
still too short and does not grow with burst length as measured (36 / 198 / 303 / 402 ms measured against
85 / 24 / 149 / 172 predicted). The programme-noise segment (held out) is about the same as the dual model
(3.73 dB RMSE, corr 0.28 vs 3.66 / 0.28). The session 1 measurements were not used in the fit.
