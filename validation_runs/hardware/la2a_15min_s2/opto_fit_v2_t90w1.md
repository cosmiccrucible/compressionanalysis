# Opto model v2: joint fit on the dynamics probe and the main probe

Primary session `la2a_15min_s2`, cross session `la2a_15min` (its own static curve, session-2 release parameters, no refit). Training data: the dynamics trace (347760 samples at 1 ms; random segment + tail held out: 34545) and the main-probe segments (steady carriers: static staircase, knee scan, 4 kHz attack and release bursts + tails, distortion steps: 189665 samples at 1 ms, 40 plateau / burst-end points). Held out: the dynamics random segment, the main-probe programme-noise segment (validated with the audio-rate model), sidechain tones / hysteresis sweeps / reference tone (reported, not fitted) and the cross session. The 8 s static steps fix the static curve; the main-probe GR is the carrier lock-in relative to the rested gain (see METHODOLOGY section 6).

Objective (value^2): log-time weighted dynamics MSE (weight 1/(time since level change + 50 ms)) + 1 x mean ln^2(t90 pred/meas) over the 8 matrix and gap cells + 1 x the same log-time weighted MSE over the main-probe segments (3 ms around segment starts excluded) + 1 x the mean square of the plateau / burst-end point errors (last 35 % of each static, knee and distortion step; GR 3..2 ms before the end of each attack and release burst). Search: random multistart in log space + Nelder-Mead, seeded with the v1 fit; stage 2 re-polishes each variant from the optima of the simpler nested variants. Budget: {'n_rand': 2500, 'n_starts': 8, 'nm_iter': 700}. Total run time 93.8 min.

## Variants (session 2, control rate; full-probe validation with the audio-rate UniversalCompressor)

| variant | params | objective | train RMSE dyn / main dB | held-out random dB | t90 mean/max abs ln | S2 corr | S2 GR RMSE | S2 attack | S2 release | S2 programme-noise RMSE / corr | S1 corr | S1 GR RMSE | S1 attack | S1 release | rank score | fit s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1: opto K=3 +dose (dynamics only) | 9 | - | 0.195 / 0.630 | 0.279 | 0.12 / 0.19 | 0.972 | 1.51 | 5.75 | 0.73 | 2.50 / 0.51 | 0.970 | 0.42 | 1.95 | 0.36 | 5.25 | - |
| opto K=3 +dose | 9 | 1.229 | 0.235 / 0.315 | 0.298 | 0.22 / 0.34 | 0.983 | 1.26 | 2.10 | 0.67 | 3.09 / 0.51 | 0.969 | 0.50 | 0.33 | 0.33 | 5.75 | 1632 |
| opto K=3 +dose +lvl | 10 | 1.118 | 0.217 / 0.311 | 0.268 | 0.26 / 0.44 | 0.981 | 1.33 | 2.03 | 0.62 | 2.80 / 0.52 | 0.970 | 0.43 | 0.35 | 0.30 | 4.88 | 3122 |
| opto K=3 +dose +hist | 10 | 1.092 | 0.207 / 0.298 | 0.283 | 0.28 / 0.54 | 0.983 | 1.21 | 1.78 | 0.62 | 3.12 / 0.53 | 0.969 | 0.51 | 0.35 | 0.30 | 4.62 | 1902 |
| opto K=3 +dose +lvl +hist | 11 | 1.033 | 0.197 / 0.298 | 0.261 | 0.31 / 0.53 | 0.982 | 1.25 | 1.68 | 0.62 | 2.91 / 0.54 | 0.970 | 0.45 | 0.61 | 0.30 | 4.38 | 4309 |
| opto K=3 +dose +creep | 10 | 1.201 | 0.218 / 0.274 | 0.292 | 0.14 / 0.27 | 0.982 | 1.23 | 2.13 | 0.70 | 3.09 / 0.51 | 0.968 | 0.49 | 0.31 | 0.35 | 4.75 | 1846 |
| opto K=3 +dose +lvl +hist +creep | 12 | 1.021 | 0.198 / 0.291 | 0.253 | 0.31 / 0.58 | 0.981 | 1.24 | 1.77 | 0.57 | 2.91 / 0.56 | 0.970 | 0.47 | 0.58 | 0.27 | 3.50 | 4876 |
| opto K=3 +dose +lvl +hist +histmid **(recommended)** | 11 | 0.986 | 0.191 / 0.297 | 0.248 | 0.22 / 0.50 | 0.982 | 1.25 | 1.66 | 0.60 | 2.83 / 0.57 | 0.970 | 0.47 | 0.59 | 0.29 | 2.88 | 4547 |

Original dual (memoryless) model, same checks:

| session | corr | GR RMSE dB | attack | release | programme-noise RMSE / corr |
|---|---|---|---|---|---|
| s2 | 0.984 | 1.18 | 1.98 | 0.82 | 2.70 / 0.60 |
| s1 | 0.968 | 0.53 | 0.68 | 0.38 | 3.66 / 0.28 |

## Parameters

- v1: opto K=3 +dose (dynamics only): attack_ms 44.26, tau_r1_ms 34.98, f2 0.2019, tau_c2_ms 228.3, tau_r2_ms 681.6, f3 0.09287, tau_c3_ms 5644, tau_r3_ms 5636, k_dose 5.217
- opto K=3 +dose: attack_ms 7.982, tau_r1_ms 8.973, f2 0.1426, tau_c2_ms 139.3, tau_r2_ms 1813, f3 0.02939, tau_c3_ms 6692, tau_r3_ms 6258, k_dose 39.34
- opto K=3 +dose +lvl: attack_ms 136.1, tau_r1_ms 18.77, f2 0.125, tau_c2_ms 113.5, tau_r2_ms 2632, f3 0.02024, tau_c3_ms 6935, tau_r3_ms 5192, k_dose 16.31, k_lvl 29.13 (at bound: f3 at lower bound (0.02); k_lvl at upper bound (30))
- opto K=3 +dose +hist: attack_ms 206.3, tau_r1_ms 25.22, f2 0.1507, tau_c2_ms 171.8, tau_r2_ms 1249, f3 0.02974, tau_c3_ms 1211, tau_r3_ms 1.288e+04, k_dose 2.627, k_hist 48.99 (at bound: k_hist at upper bound (50))
- opto K=3 +dose +lvl +hist: attack_ms 986.5, tau_r1_ms 35.07, f2 0.1357, tau_c2_ms 196.3, tau_r2_ms 1772, f3 0.02077, tau_c3_ms 1526, tau_r3_ms 1.747e+04, k_dose 1.554, k_lvl 6.393, k_hist 48.77 (at bound: attack_ms at upper bound (1000); f3 at lower bound (0.02); k_hist at upper bound (50))
- opto K=3 +dose +creep: attack_ms 7.716, tau_r1_ms 10.76, f2 0.1519, tau_c2_ms 145.1, tau_r2_ms 1244, f3 0.0323, tau_c3_ms 7559, tau_r3_ms 6344, k_dose 15.82, c_creep 0.9985 (at bound: c_creep at upper bound (1))
- opto K=3 +dose +lvl +hist +creep: attack_ms 979.5, tau_r1_ms 43.62, f2 0.1345, tau_c2_ms 269.5, tau_r2_ms 1263, f3 0.02086, tau_c3_ms 353.4, tau_r3_ms 1.163e+04, k_dose 0.3137, k_lvl 9.362, k_hist 19.49, c_creep 0.7786 (at bound: attack_ms at upper bound (1000))
- opto K=3 +dose +lvl +hist +histmid: attack_ms 996.6, tau_r1_ms 31.3, f2 0.1981, tau_c2_ms 2535, tau_r2_ms 1025, f3 0.02335, tau_c3_ms 554.7, tau_r3_ms 1.469e+04, k_dose 0.9503, k_lvl 9.3, k_hist 41.76 (at bound: attack_ms at upper bound (1000))

**Recommended: opto K=3 +dose +lvl +hist +histmid.** Rule: a variant is eligible when it keeps the release-memory accuracy of the v1 fit (mean / max abs ln t90 error <= 0.2 / 0.4 and held-out random RMSE no worse than v1's); among the eligible variants (none) the lowest mean rank over held-out random RMSE, t90 error, full-probe GR / attack / release RMSE of both sessions and the train build-up error wins (ties -> fewer parameters). The rank score column ranks all variants together.

## t90 (ms) after the burst, matrix cells (predicted, with predicted end GR)

| cell | level dBFS | end GR meas | t90 meas | v1: opto K=3 +dose (dynamics only) | opto K=3 +dose | opto K=3 +dose +lvl | opto K=3 +dose +hist | opto K=3 +dose +lvl +hist | opto K=3 +dose +creep | opto K=3 +dose +lvl +hist +creep | opto K=3 +dose +lvl +hist +histmid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| matrix_d12_t200ms | -18 | 6.14 | 274 | 226 (GR 6.1) | 230 (GR 6.9) | 208 (GR 7.0) | 216 (GR 6.8) | 202 (GR 6.5) | 230 (GR 6.9) | 211 (GR 6.7) | 282 (GR 6.4) |
| matrix_d6_t20000ms | -24 | 3.19 | 1249 | 1284 (GR 2.8) | 1080 (GR 2.8) | 992 (GR 2.8) | 883 (GR 2.8) | 896 (GR 2.8) | 1257 (GR 2.9) | 852 (GR 2.9) | 931 (GR 2.8) |
| matrix_d12_t20000ms | -18 | 7.71 | 1516 | 1286 (GR 7.3) | 1191 (GR 7.3) | 1113 (GR 7.3) | 882 (GR 7.4) | 895 (GR 7.4) | 1301 (GR 7.6) | 851 (GR 7.5) | 930 (GR 7.4) |
| matrix_d6_t200ms | -24 | 1.46 | 187 | 226 (GR 2.3) | 239 (GR 2.7) | 256 (GR 2.6) | 256 (GR 2.6) | 257 (GR 2.5) | 244 (GR 2.7) | 248 (GR 2.3) | 194 (GR 2.2) |
| matrix_d6_t2000ms | -24 | 2.76 | 560 | 667 (GR 2.7) | 759 (GR 2.8) | 696 (GR 2.8) | 808 (GR 2.8) | 805 (GR 2.8) | 685 (GR 2.8) | 849 (GR 2.9) | 924 (GR 2.8) |
| matrix_d12_t2000ms | -18 | 7.18 | 667 | 668 (GR 6.9) | 759 (GR 7.2) | 696 (GR 7.2) | 807 (GR 7.3) | 800 (GR 7.3) | 685 (GR 7.2) | 848 (GR 7.5) | 923 (GR 7.4) |

## Gap test t90 (ms): -24 dBFS 0.2 s probe after a 5 s hard burst (rested: 187 ms)

| cell | level dBFS | end GR meas | t90 meas | v1: opto K=3 +dose (dynamics only) | opto K=3 +dose | opto K=3 +dose +lvl | opto K=3 +dose +hist | opto K=3 +dose +lvl +hist | opto K=3 +dose +creep | opto K=3 +dose +lvl +hist +creep | opto K=3 +dose +lvl +hist +histmid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gap_g500ms | -24 | 3.17 | 1646 | 1894 (GR 3.0) | 2001 (GR 3.2) | 2558 (GR 3.1) | 1923 (GR 3.2) | 2233 (GR 3.2) | 1797 (GR 3.2) | 2140 (GR 3.3) | 1591 (GR 3.2) |
| gap_g3000ms | -24 | 2.35 | 1227 | 1126 (GR 2.6) | 871 (GR 2.8) | 945 (GR 2.7) | 1141 (GR 2.8) | 1089 (GR 2.8) | 984 (GR 2.8) | 1163 (GR 2.8) | 1169 (GR 2.8) |

## Burst train build-up (8 x 200 ms, end GR last - first, dB) and dynamics RMSE per group

measured 1.04 (analysis 1.04)

| variant | build-up pred | matrix | gap | train | step | random (held out) |
|---|---|---|---|---|---|---|
| v1: opto K=3 +dose (dynamics only) | 0.15 | 0.185 | 0.215 | 0.182 | 0.245 | 0.279 |
| opto K=3 +dose | 0.09 | 0.234 | 0.243 | 0.307 | 0.238 | 0.298 |
| opto K=3 +dose +lvl | 0.06 | 0.220 | 0.224 | 0.244 | 0.219 | 0.268 |
| opto K=3 +dose +hist | 0.11 | 0.195 | 0.250 | 0.258 | 0.225 | 0.283 |
| opto K=3 +dose +lvl +hist | 0.10 | 0.186 | 0.243 | 0.207 | 0.217 | 0.261 |
| opto K=3 +dose +creep | 0.10 | 0.210 | 0.236 | 0.302 | 0.227 | 0.292 |
| opto K=3 +dose +lvl +hist +creep | 0.24 | 0.185 | 0.259 | 0.183 | 0.224 | 0.253 |
| opto K=3 +dose +lvl +hist +histmid | 0.21 | 0.182 | 0.240 | 0.182 | 0.213 | 0.248 |

## Main-probe segments, session 2, control rate: RMSE per group (dB) and plateau / burst-end point errors

| variant | static | knee | dist | attack | rel burst | rel tail | plateau RMSE | static pts | knee pts | dist pts | attack ends | rel-burst ends | sc tones (diag) | hyst sweeps (diag) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original dual | 0.34 | 0.30 | 0.62 | 0.64 | 0.71 | 0.40 | 0.55 | 0.31 | 0.14 | 0.29 | 1.20 | 0.58 | 2.83 | 0.44 |
| v1: opto K=3 +dose (dynamics only) | 0.49 | 0.56 | 1.32 | 3.88 | 2.53 | 0.13 | 1.98 | 0.36 | 0.39 | 0.52 | 4.39 | 3.01 | 3.83 | 0.47 |
| opto K=3 +dose | 0.31 | 0.28 | 0.40 | 0.93 | 1.04 | 0.19 | 0.57 | 0.32 | 0.22 | 0.08 | 1.15 | 0.91 | 2.98 | 0.30 |
| opto K=3 +dose +lvl | 0.31 | 0.22 | 0.38 | 0.91 | 0.97 | 0.22 | 0.56 | 0.32 | 0.19 | 0.13 | 1.11 | 0.91 | 2.98 | 0.33 |
| opto K=3 +dose +hist | 0.28 | 0.24 | 0.48 | 0.86 | 1.07 | 0.18 | 0.47 | 0.27 | 0.15 | 0.19 | 0.88 | 0.83 | 2.89 | 0.28 |
| opto K=3 +dose +lvl +hist | 0.29 | 0.20 | 0.48 | 0.83 | 1.01 | 0.20 | 0.43 | 0.28 | 0.15 | 0.20 | 0.74 | 0.80 | 2.88 | 0.29 |
| opto K=3 +dose +creep | 0.25 | 0.25 | 0.41 | 0.98 | 1.04 | 0.16 | 0.55 | 0.23 | 0.16 | 0.11 | 1.14 | 0.93 | 2.96 | 0.33 |
| opto K=3 +dose +lvl +hist +creep | 0.27 | 0.18 | 0.53 | 0.86 | 0.86 | 0.24 | 0.43 | 0.23 | 0.10 | 0.36 | 0.82 | 0.68 | 2.81 | 0.31 |
| opto K=3 +dose +lvl +hist +histmid | 0.30 | 0.18 | 0.55 | 0.70 | 0.93 | 0.20 | 0.41 | 0.28 | 0.14 | 0.26 | 0.71 | 0.71 | 2.84 | 0.28 |

(sc tones are not in the objective: the model's sidechain filter has no high-frequency emphasis, the measured GR at 2.5 / 10 kHz is 1 / 3.5 dB above the 1 kHz static curve; the 4 kHz bursts carry a similar static offset of about 1.4 dB, the same for every variant and for the dual model.)

## Attack bursts (4 kHz, -12 dBFS RMS), session 2: 10-90 % rise time (ms, 1 ms grid) and GR at the end (dB), control rate

| burst ms | meas rise | meas end GR | analysis (Hilbert) attack ms / final GR | v1: opto K=3 +dose (dynamics only) rise / end | opto K=3 +dose rise / end | opto K=3 +dose +lvl rise / end | opto K=3 +dose +hist rise / end | opto K=3 +dose +lvl +hist rise / end | opto K=3 +dose +creep rise / end | opto K=3 +dose +lvl +hist +creep rise / end | opto K=3 +dose +lvl +hist +histmid rise / end |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 3 | 7.8 | 1.9 / 9.3 | 3 / 2.8 | 3 / 5.6 | 3 / 6.1 | 4 / 6.4 | 3 / 7.1 | 3 / 5.7 | 3 / 7.1 | 3 / 7.2 |
| 20 | 9 | 10.7 | 8.1 / 11.4 | 17 / 3.7 | 13 / 9.8 | 11 / 9.4 | 11 / 10.4 | 10 / 10.0 | 13 / 9.8 | 10 / 9.8 | 10 / 9.7 |
| 50 | 14 | 11.7 | 13.7 / 12.3 | 40 / 6.7 | 19 / 10.9 | 22 / 10.6 | 14 / 10.8 | 18 / 10.8 | 19 / 10.9 | 19 / 10.7 | 21 / 10.8 |
| 100 | 19 | 12.1 | 18.4 / 12.8 | 72 / 9.0 | 22 / 11.3 | 32 / 11.3 | 18 / 11.2 | 25 / 11.3 | 22 / 11.2 | 27 / 11.2 | 35 / 11.6 |
| 250 | 29 | 12.5 | 26.7 / 13.2 | 120 / 10.6 | 27 / 11.8 | 46 / 11.9 | 26 / 11.8 | 36 / 11.8 | 30 / 11.8 | 40 / 11.8 | 50 / 12.1 |
| 500 | 39 | 12.8 | 34.5 / 13.6 | 154 / 11.2 | 27 / 12.0 | 46 / 12.1 | 29 / 12.1 | 39 / 12.1 | 33 / 12.0 | 47 / 12.2 | 45 / 12.2 |

## Attack bursts (4 kHz, -12 dBFS RMS), session 1: 10-90 % rise time (ms, 1 ms grid) and GR at the end (dB), control rate

| burst ms | meas rise | meas end GR | analysis (Hilbert) attack ms / final GR | v1: opto K=3 +dose (dynamics only) rise / end | opto K=3 +dose rise / end | opto K=3 +dose +lvl rise / end | opto K=3 +dose +hist rise / end | opto K=3 +dose +lvl +hist rise / end | opto K=3 +dose +creep rise / end | opto K=3 +dose +lvl +hist +creep rise / end | opto K=3 +dose +lvl +hist +histmid rise / end |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 3 | 2.2 | 3.2 / 3.1 | 3 / 1.1 | 4 / 2.4 | 4 / 2.2 | 4 / 2.1 | 4 / 1.9 | 4 / 2.5 | 4 / 1.9 | 4 / 2.1 |
| 20 | 12 | 4.5 | 12.6 / 4.7 | 17 / 1.9 | 13 / 5.2 | 14 / 4.4 | 15 / 4.6 | 15 / 4.0 | 13 / 5.2 | 15 / 3.9 | 15 / 3.9 |
| 50 | 25 | 5.4 | 26.0 / 5.7 | 39 / 3.5 | 19 / 5.8 | 28 / 5.4 | 28 / 5.7 | 32 / 5.2 | 19 / 5.8 | 33 / 5.0 | 32 / 5.0 |
| 100 | 43 | 5.9 | 36.7 / 6.1 | 71 / 4.8 | 22 / 6.0 | 44 / 5.9 | 34 / 6.0 | 53 / 5.8 | 22 / 6.0 | 53 / 5.7 | 55 / 5.7 |
| 250 | 63 | 6.3 | 58.3 / 6.6 | 120 / 5.7 | 27 / 6.3 | 65 / 6.4 | 45 / 6.3 | 81 / 6.3 | 30 / 6.3 | 82 / 6.3 | 94 / 6.3 |
| 500 | 87 | 6.6 | 86.4 / 6.9 | 155 / 6.0 | 27 / 6.4 | 68 / 6.5 | 48 / 6.5 | 85 / 6.5 | 33 / 6.4 | 88 / 6.6 | 96 / 6.6 |

## Release bursts, session 2: dominant tau (ms) as the analysis measures it, audio-rate model

| burst ms | GR end meas | tau meas | original | v1: opto K=3 +dose (dynamics only) | opto K=3 +dose | opto K=3 +dose +lvl | opto K=3 +dose +hist | opto K=3 +dose +lvl +hist | opto K=3 +dose +creep | opto K=3 +dose +lvl +hist +creep | opto K=3 +dose +lvl +hist +histmid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 50 | 12.41 | 303 | 349 (GR 12.0) | 130 (GR 6.0) | 149 (GR 11.2) | 130 (GR 10.7) | 112 (GR 11.1) | 112 (GR 11.1) | 130 (GR 11.0) | 98 (GR 11.1) | 149 (GR 11.0) |
| 200 | 13.03 | 172 | 349 (GR 12.3) | 98 (GR 10.1) | 85 (GR 11.5) | 74 (GR 11.7) | 98 (GR 11.5) | 98 (GR 11.5) | 85 (GR 11.5) | 98 (GR 11.5) | 228 (GR 11.8) |
| 1000 | 13.71 | 303 | 349 (GR 12.3) | 198 (GR 11.3) | 198 (GR 12.0) | 172 (GR 12.1) | 198 (GR 12.2) | 172 (GR 12.2) | 172 (GR 12.0) | 172 (GR 12.4) | 36 (GR 12.2) |
| 2000 | 13.98 | 402 | 349 (GR 12.3) | 228 (GR 11.5) | 263 (GR 12.0) | 228 (GR 12.1) | 228 (GR 12.2) | 198 (GR 12.2) | 228 (GR 12.1) | 198 (GR 12.5) | 303 (GR 12.3) |

## Release bursts, session 1: dominant tau (ms) as the analysis measures it, audio-rate model

| burst ms | GR end meas | tau meas | original | v1: opto K=3 +dose (dynamics only) | opto K=3 +dose | opto K=3 +dose +lvl | opto K=3 +dose +hist | opto K=3 +dose +lvl +hist | opto K=3 +dose +creep | opto K=3 +dose +lvl +hist +creep | opto K=3 +dose +lvl +hist +histmid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 50 | 5.78 | 36 | 349 (GR 5.6) | 98 (GR 3.2) | 85 (GR 6.0) | 85 (GR 5.4) | 85 (GR 5.9) | 98 (GR 5.3) | 74 (GR 5.9) | 85 (GR 5.5) | 98 (GR 5.3) |
| 200 | 6.21 | 198 | 349 (GR 6.6) | 85 (GR 5.4) | 1082 (GR 6.2) | 1655 (GR 6.2) | 85 (GR 6.1) | 85 (GR 6.1) | 21 (GR 6.1) | 85 (GR 6.1) | 130 (GR 6.0) |
| 1000 | 6.92 | 303 | 349 (GR 6.6) | 198 (GR 6.1) | 36 (GR 6.4) | 42 (GR 6.5) | 228 (GR 6.5) | 172 (GR 6.5) | 31 (GR 6.4) | 172 (GR 6.7) | 36 (GR 6.6) |
| 2000 | 7.19 | 402 | 349 (GR 6.6) | 228 (GR 6.2) | 228 (GR 6.5) | 172 (GR 6.5) | 228 (GR 6.6) | 198 (GR 6.6) | 198 (GR 6.5) | 198 (GR 6.7) | 36 (GR 6.6) |

## Cross session (session-1 static curve, session-2 release parameters, no refit), control rate

| variant | dyn train RMSE | dyn held-out | t90 mean abs ln | main train RMSE | main plateau RMSE | attack grp | rel-burst grp | static grp |
|---|---|---|---|---|---|---|---|---|
| v1: opto K=3 +dose (dynamics only) | 0.130 | 0.150 | 0.14 | 0.285 | 0.70 | 1.36 | 0.72 | 0.28 |
| opto K=3 +dose | 0.153 | 0.178 | 0.29 | 0.220 | 0.23 | 0.37 | 0.46 | 0.23 |
| opto K=3 +dose +lvl | 0.146 | 0.168 | 0.29 | 0.205 | 0.16 | 0.14 | 0.34 | 0.22 |
| opto K=3 +dose +hist | 0.138 | 0.156 | 0.42 | 0.187 | 0.16 | 0.14 | 0.23 | 0.20 |
| opto K=3 +dose +lvl +hist | 0.115 | 0.120 | 0.41 | 0.177 | 0.18 | 0.24 | 0.22 | 0.19 |
| opto K=3 +dose +creep | 0.150 | 0.177 | 0.16 | 0.192 | 0.19 | 0.34 | 0.44 | 0.18 |
| opto K=3 +dose +lvl +hist +creep | 0.123 | 0.136 | 0.46 | 0.176 | 0.19 | 0.23 | 0.17 | 0.19 |
| opto K=3 +dose +lvl +hist +histmid | 0.111 | 0.115 | 0.45 | 0.177 | 0.19 | 0.27 | 0.21 | 0.20 |

## Session 2 full-probe validation 'GR RMSE': which segments carry the error

Model GR minus measured GR (dB) at the end (last 35 %) of every static, knee, sidechain-tone and distortion step (the `_validate_model` measurement: RMS ratio of the recorded and the input signal against the audio-rate model's mean GR).

| group | n | original (dual, memoryless) RMSE / mean | v1: opto K=3 +dose (dynamics only) RMSE / mean | opto K=3 +dose +lvl +hist +histmid RMSE / mean |
|---|---|---|---|---|
| static steps (8 s) | 14 | 0.35 / -0.28 | 0.42 / -0.36 | 0.33 / -0.26 |
| knee steps (2 s) | 11 | 0.16 / -0.13 | 0.46 / -0.39 | 0.20 / -0.17 |
| sidechain tones (0.75 s) | 5 | 3.05 / -2.13 | 3.83 / -3.23 | 3.23 / -2.28 |
| distortion steps (0.75 s) | 5 | 0.31 / +0.04 | 0.58 / -0.44 | 0.23 / +0.09 |
| all | 35 | 1.18 / -0.45 | 1.51 / -0.79 | 1.25 / -0.47 |

Largest errors of the recommended model (id, level dBFS, freq Hz, duration s, ref, model, error):

- sc_tone_089: -9.0, 40.0, 0.75, ref 8.94, model 2.81, error -6.13
- sc_tone_097: -9.0, 10000.0, 0.75, ref 18.31, model 14.72, error -3.59
- sc_tone_095: -9.0, 2500.0, 0.75, ref 15.60, model 14.70, error -0.90
- sc_tone_091: -9.0, 160.0, 0.75, ref 13.64, model 12.76, error -0.88
- static_step_023: -16.0, 1000.0, 8.0, ref 9.73, model 9.05, error -0.67
- static_step_025: -24.0, 1000.0, 8.0, ref 3.63, model 2.99, error -0.65
- dist_step_110: -4.0, 1000.0, 0.75, ref 18.24, model 18.74, error +0.49
- static_step_011: -24.0, 1000.0, 8.0, ref 3.29, model 2.84, error -0.45

## Control rate vs audio rate (recommended model)

- dynamics probe, whole trace: RMS 0.0121 dB, max 0.125 dB over 382305 samples
- main probe (sine blocks: static / knee steps, 4 kHz bursts and tails, tones, distortion steps; each block from rest, 3 ms around segment starts excluded), `simulate_dynamics` with per-carrier detector offsets vs UniversalCompressor: RMS 0.0967 dB, max 8.765 dB over 247041 samples; the per-segment closed form used by the fit (no detector release): RMS 0.106 dB, max 8.55 dB (the difference sits in the 5-15 ms after downward level steps)

