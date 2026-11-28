# SSL-style VCA bus compressor, mono capture (2026-11-28): auto release

Unit: Audioscape Comp (G-series style stereo VCA bus compressor), mono capture.
Panel (`01_main/settings.json`, `panel.png`; threshold and attack confirmed by the
user): threshold -15 (panel units, relation to dBFS unknown), ratio 4:1, attack
1 ms, release AUTO, make-up 0; S-C switch unknown (measured sidechain is flat).
Same probe files as the LA-2A sessions. One mono 48 kHz take (2074.6 s, peak
-18.8 dBFS), split with `split-session`; the take ran on after the probes.

## Alignment (`split_report.json`)

| file | found at | NCC start / end | drift ppm |
|---|---|---|---|
| 00_calibration | 4.12 s | 1.00 / 1.00 | 0.000 |
| 01_main | 42.12 s | 1.00 / 1.00 | 0.000 |
| 02_dynamics | 338.12 s | 1.00 / 1.00 | 0.001 |

## Main model (`01_main/analysis/`, frozen)

Feed-forward, peak detector, threshold -29.0 dB (peak domain), ratio 6.5, knee 0,
hysteresis 1.5 dB, attack 0.19 ms tau (0.42 ms 10-90 %), dual release 36 / 2530 ms,
sidechain flat (LPF 15.8 kHz). Full probe: GR RMSE 0.50, attack 0.33, release 1.32,
release shape 2.55, programme noise 3.74 / corr 0.34, output corr 0.979.

Panel against measured: ratio 4 vs 6.5, threshold -15 (panel) vs -29 dB peak,
attack 1 ms vs 0.42 ms 10-90 %. The panel attack is likely a time constant or
another definition; nothing more is claimed. Calibration tone (1 kHz -18 dBFS):
about 12.4 dB GR measured (corrected rest), model 11.7 dB; at -24 dBFS 6.5 dB.

## Rested gain was measured while still compressed

The dynamics analysis took g0 at the end of the initial rest, but the 3.4 s slow
release (t99 about 10 s) had not finished: the 15 s tails after short bursts end
1.24 dB above it (8 tails, spread 0.06 dB). `fit-opto --rest-from-tails`
re-ran the analysis with g0 -6.353 dB (was -7.589) into
`02_dynamics/analysis/dynamics_rest.json`; the original files are untouched and
the fitter prefers the rest file when it exists. Tails still decay slightly at
15 s, so the true rest is perhaps 0.05 dB higher still.

| quantity | original g0 | corrected g0 |
|---|---|---|
| end GR 0.2 / 2 / 20 s at -24 dBFS | 5.74 / 6.00 / 6.01 | 6.98 / 7.24 / 7.25 |
| end GR 0.2 / 2 / 20 s at -18 dBFS | 10.77 / 11.11 / 11.12 | 12.01 / 12.35 / 12.36 |
| t90 0.2 s, -24 / -18 dBFS | 158 / 1132 ms | 3285 / 3992 ms |
| t90 2 s / 20 s, -18 dBFS | 6803 / 7332 ms | 9743 / 10392 ms |
| taus, 0.2 s burst, -18 dBFS | 41 ms (8.8 dB) + 1.5 s (2.1 dB) | 42 ms (9.0 dB) + 3.6 s (2.9 dB) |
| taus, 20 s burst, -18 dBFS | 30 ms + 3.7 s (9.6 dB) | 36 ms (2.0 dB) + 4.5 s (10.3 dB) |
| gap residual 0.5 / 3 s | 8.30 / 4.56 dB | 9.54 / 5.80 dB |
| train build-up | 0.17 dB | 0.17 dB |

So even a 0.2 s burst leaves a slow component (about 24 % of the depth, tau
3.6 s); after 2 s or 20 s it is about 80 %. The main-probe g0 is biased the same
way by about 0.4 dB, and the long-burst plateaus sit 0.7 dB above the frozen
static curve: the main static curve should be re-derived with the corrected rest.

## Release-model comparison

Objective `logtime_t90`, dynamics only; train / held-out (random segment) RMSE dB;
t90 = mean |ln| error; full-probe columns are audio-rate validation.

| model | params | train | held-out | t90 | pseudo-BIC | full GR | attack | release | shape | programme | corr |
|---|---|---|---|---|---|---|---|---|---|---|---|
| main dual (frozen) | - | 1.315 | 1.370 | 0.56 | - | 0.499 | 0.332 | 1.317 | 2.55 | 3.74 / 0.34 | 0.979 |
| dual refit | 4 | 1.272 | 1.192 | 0.51 | 9375 | 0.480 | 0.330 | 1.296 | 2.53 | 3.10 / 0.40 | 0.988 |
| K=2 sum | 5 | 1.171 | 0.771 | 0.66 | 8405 | 0.863 | 1.693 | 2.031 | 2.41 | 3.27 / 0.28 | 0.986 |
| K=2 +dose | 6 | 0.991 | 1.238 | 0.43 | 5517 | 0.643 | 1.502 | 1.255 | 4.35 | 3.59 / 0.15 | 0.990 |
| K=3 | 8 | 1.021 | 0.822 | 0.55 | 7681 | 0.502 | 1.726 | 1.085 | 2.51 | 3.11 / 0.32 | 0.990 |
| K=3 +dose (v1 pipeline pick) | 9 | 1.039 | 1.327 | 0.54 | 5321 | 0.528 | 1.450 | 1.506 | 5.16 | 3.68 / 0.14 | 0.990 |
| **K=2 max** | 6 | 0.550 | 0.457 | 0.44 | -2933 | 0.492 | 0.316 (0.737 at fitted 1 ms) | 0.527 | 1.27 | 2.39 / 0.56 | 0.991 |
| K=2 max +dose | 7 | 0.538 | 0.441 | 0.44 | -3333 | 0.502 | 0.588 | 0.648 | 4.02 | 3.23 / 0.35 | 0.990 |
| K=2 +lin | 6 | 0.870 | 0.821 | 0.47 | 7780 | 0.808 | 1.318 | 2.236 | 2.38 | 3.27 / 0.28 | 0.986 |
| K=3 +dose +lin | 10 | 0.946 | 1.282 | 0.43 | 4234 | 0.573 | 0.801 | 1.285 | 4.65 | 3.81 / 0.15 | 0.991 |

The joint fit with main-probe segments (`opto_fit_v2.md`, K=3 +dose base) gives
held-out about 0.96 dB for every variant; the level / history attack terms change
nothing (real attack 0.2 ms, control grid 1 ms), creep fits the plateau excess but
worsens full-probe GR (0.65). The linear-in-dB release term does not help (rate
0.06-0.4 dB/s, slow release pushed to its bound).

## Recommended model: `model_ssl_opto.json` (K=2, max combiner)

Provenance: this file is NOT what `opto_fit.md` (K=3 +dose) or `opto_fit_v2.md`
(+lvl +hist +histmid) recommend; those pipelines only search sum-combined forms.
It is the `logtime_t90` K=2 max fit from `opto_fit_forms.json` (scratch script
`scratch/ssl/extra_fits.py`, comparison `scratch/ssl/compare.json`) with the
attack set by hand to the main model's 0.19 ms (the fit hit the 1 ms control-grid
bound; branch 0 charges with `attack_ms`, `opto_charge_ms[0]` set to match).

Parameters: `opto_combine max`; fast branch weight 1.0 (physical bound: follows
the full static target), release 59.7 ms; slow branch weight 0.945, charge 637 ms,
release 3375 ms. GR = max of the two branches, which is the SSL auto-release
picture: a fast detector that always follows, and a slow one that charges only
with sustained compression and holds the gain down afterwards.

Against the dual model on the full probe: GR 0.49 vs 0.50, attack 0.32 vs 0.33,
release 0.53 vs 1.32, release shape 1.27 vs 2.55, programme noise 2.39 / 0.56 vs
3.74 / 0.34, corr 0.991 vs 0.979. Overall GR RMSE is a tie; the gain is in the
release, which is what the auto setting changes.

Per cell (end GR measured / predicted; t50; t90, "-" = not reached in 15 s):

| cell | end GR | t50 | t90 |
|---|---|---|---|
| -18 dBFS 0.2 s | 12.01 / 11.68 | 48 / 45 | 3992 / 6233 |
| -18 dBFS 2 s | 12.35 / 11.68 | 2202 / 2219 | 9743 / 10499 |
| -18 dBFS 20 s | 12.36 / 11.68 | 2572 / 2369 | 10392 / 10648 |
| -24 dBFS 0.2 s | 6.98 / 6.53 | 46 / 49 | 3285 / - |
| -24 dBFS 2 s | 7.24 / 6.53 | 2133 / 2428 | 9314 / - |
| -24 dBFS 20 s | 7.25 / 6.53 | 2504 / 2577 | 10062 / - |
| gap 0.5 s | 9.23 / 9.43 | 3263 / 2633 | 10723 / 12501 |
| gap 3 s | 7.22 / 6.53 | 2320 / 1980 | 9823 / - |

## Open

- One setting only: no control law for the knobs (ratio, attack, release positions).
- Ratio 4 vs 6.5 and attack 1 vs 0.42 ms not explained.
- Rested gain known to about 0.1-0.4 dB: future takes should end with 60 s of silence.
- Static curve to re-derive with the corrected rest (plateaus 0.7 dB above it).
- Train build-up (0.17 dB) not reproduced.
- A joint (main-probe) fit of the max form was not run.
- The C++ core / HISE export support neither `opto` nor the max combiner (export refuses).
