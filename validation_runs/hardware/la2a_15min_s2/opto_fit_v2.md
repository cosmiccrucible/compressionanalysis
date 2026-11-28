# Opto model v2: joint fit on the dynamics probe and the main probe

Primary session `la2a_15min_s2`, cross session `la2a_15min` (its own static curve, session-2 release parameters, no refit). Training data: the dynamics trace (347760 samples at 1 ms; random segment + tail held out: 34545) and the main-probe segments (steady carriers: static staircase, knee scan, 4 kHz attack and release bursts + tails, distortion steps: 189665 samples at 1 ms, 40 plateau / burst-end points). Held out: the dynamics random segment, the main-probe programme-noise segment (validated with the audio-rate model), sidechain tones / hysteresis sweeps / reference tone (reported, not fitted) and the cross session. The 8 s static steps fix the static curve; the main-probe GR is the carrier lock-in relative to the rested gain (see METHODOLOGY section 6).

Objective (value^2): log-time weighted dynamics MSE (weight 1/(time since level change + 50 ms)) + 3 x mean ln^2(t90 pred/meas) over the 8 matrix and gap cells + 1 x the same log-time weighted MSE over the main-probe segments (3 ms around segment starts excluded) + 1 x the mean square of the plateau / burst-end point errors (last 35 % of each static, knee and distortion step; GR 3..2 ms before the end of each attack and release burst). Search: random multistart in log space + Nelder-Mead, seeded with the v1 fit; stage 2 re-polishes each variant from the optima of the simpler nested variants. Budget: {'n_rand': 2500, 'n_starts': 8, 'nm_iter': 700}. Total run time 88.4 min.

## Variants (session 2, control rate; full-probe validation with the audio-rate UniversalCompressor)

| variant | params | objective | train RMSE dyn / main dB | held-out random dB | t90 mean/max abs ln | S2 corr | S2 GR RMSE | S2 attack | S2 release | S2 programme-noise RMSE / corr | S1 corr | S1 GR RMSE | S1 attack | S1 release | rank score | fit s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1: opto K=3 +dose (dynamics only) | 9 | - | 0.195 / 0.630 | 0.279 | 0.12 / 0.19 | 0.972 | 1.51 | 5.75 | 0.73 | 2.50 / 0.51 | 0.970 | 0.42 | 1.95 | 0.36 | 5.38 | - |
| opto K=3 +dose | 9 | 1.261 | 0.236 / 0.324 | 0.295 | 0.16 / 0.25 | 0.983 | 1.28 | 2.11 | 0.68 | 3.05 / 0.51 | 0.969 | 0.49 | 0.34 | 0.34 | 5.50 | 1660 |
| opto K=3 +dose +lvl | 10 | 1.172 | 0.214 / 0.314 | 0.261 | 0.19 / 0.34 | 0.982 | 1.34 | 2.05 | 0.66 | 2.75 / 0.52 | 0.970 | 0.43 | 0.36 | 0.32 | 4.62 | 3267 |
| opto K=3 +dose +hist | 10 | 1.160 | 0.196 / 0.324 | 0.282 | 0.21 / 0.36 | 0.982 | 1.27 | 1.60 | 0.67 | 3.19 / 0.51 | 0.970 | 0.44 | 0.46 | 0.33 | 4.25 | 2020 |
| opto K=3 +dose +lvl +hist **(recommended)** | 11 | 1.125 | 0.192 / 0.329 | 0.265 | 0.19 / 0.36 | 0.981 | 1.33 | 1.62 | 0.68 | 3.00 / 0.52 | 0.970 | 0.41 | 0.53 | 0.33 | 4.12 | 4036 |
| opto K=3 +dose +creep | 10 | 1.220 | 0.214 / 0.280 | 0.289 | 0.13 / 0.24 | 0.982 | 1.24 | 2.16 | 0.70 | 3.10 / 0.51 | 0.968 | 0.48 | 0.31 | 0.35 | 4.38 | 1807 |
| opto K=3 +dose +lvl +hist +creep | 12 | 1.061 | 0.177 / 0.329 | 0.251 | 0.13 / 0.26 | 0.979 | 1.30 | 1.93 | 0.72 | 2.83 / 0.57 | 0.968 | 0.47 | 0.65 | 0.35 | 4.38 | 4745 |
| opto K=3 +dose +lvl +hist +histmid | 11 | 1.071 | 0.194 / 0.297 | 0.247 | 0.21 / 0.50 | 0.982 | 1.25 | 1.69 | 0.59 | 2.80 / 0.58 | 0.970 | 0.48 | 0.60 | 0.28 | 3.38 | 4426 |

Original dual (memoryless) model, same checks:

| session | corr | GR RMSE dB | attack | release | programme-noise RMSE / corr |
|---|---|---|---|---|---|
| s2 | 0.984 | 1.18 | 1.98 | 0.82 | 2.70 / 0.60 |
| s1 | 0.968 | 0.53 | 0.68 | 0.38 | 3.66 / 0.28 |

## Parameters

- v1: opto K=3 +dose (dynamics only): attack_ms 44.26, tau_r1_ms 34.98, f2 0.2019, tau_c2_ms 228.3, tau_r2_ms 681.6, f3 0.09287, tau_c3_ms 5644, tau_r3_ms 5636, k_dose 5.217
- opto K=3 +dose: attack_ms 7.83, tau_r1_ms 9.533, f2 0.1338, tau_c2_ms 113.7, tau_r2_ms 1579, f3 0.04635, tau_c3_ms 5673, tau_r3_ms 6445, k_dose 34.22
- opto K=3 +dose +lvl: attack_ms 118, tau_r1_ms 26.51, f2 0.1242, tau_c2_ms 108.5, tau_r2_ms 2033, f3 0.03706, tau_c3_ms 5289, tau_r3_ms 5856, k_dose 8.548, k_lvl 28.36 (at bound: k_lvl at upper bound (30))
- opto K=3 +dose +hist: attack_ms 153.5, tau_r1_ms 6.758, f2 0.1439, tau_c2_ms 156.8, tau_r2_ms 1564, f3 0.03185, tau_c3_ms 5360, tau_r3_ms 1.217e+04, k_dose 30.6, k_hist 48.73 (at bound: k_hist at upper bound (50))
- opto K=3 +dose +lvl +hist: attack_ms 87.79, tau_r1_ms 13.66, f2 0.1294, tau_c2_ms 111.7, tau_r2_ms 1560, f3 0.04457, tau_c3_ms 4709, tau_r3_ms 7762, k_dose 15.59, k_lvl 3.77, k_hist 8.913
- opto K=3 +dose +creep: attack_ms 7.701, tau_r1_ms 10.35, f2 0.1512, tau_c2_ms 136.3, tau_r2_ms 1068, f3 0.03983, tau_c3_ms 6859, tau_r3_ms 6186, k_dose 16.27, c_creep 0.9639 (at bound: c_creep at upper bound (1))
- opto K=3 +dose +lvl +hist +creep: attack_ms 993.9, tau_r1_ms 30, f2 0.1021, tau_c2_ms 3404, tau_r2_ms 2993, f3 0.04991, tau_c3_ms 78.16, tau_r3_ms 1442, k_dose 0.6954, k_lvl 28.01, k_hist 9.676, c_creep 0.9887 (at bound: attack_ms at upper bound (1000); tau_r2_ms at upper bound (3000); k_lvl at upper bound (30); c_creep at upper bound (1))
- opto K=3 +dose +lvl +hist +histmid: attack_ms 992.7, tau_r1_ms 37.01, f2 0.1902, tau_c2_ms 2741, tau_r2_ms 1046, f3 0.02489, tau_c3_ms 457.4, tau_r3_ms 1.455e+04, k_dose 0.5933, k_lvl 8.822, k_hist 41.24 (at bound: attack_ms at upper bound (1000))

**Recommended: opto K=3 +dose +lvl +hist.** Rule: a variant is eligible when it keeps the release-memory accuracy of the v1 fit (mean / max abs ln t90 error <= 0.2 / 0.4 and held-out random RMSE no worse than v1's); among the eligible variants (opto K=3 +dose +lvl, opto K=3 +dose +lvl +hist, opto K=3 +dose +lvl +hist +creep) the lowest mean rank over held-out random RMSE, t90 error, full-probe GR / attack / release RMSE of both sessions and the train build-up error wins (ties -> fewer parameters). The rank score column ranks all variants together.

## t90 (ms) after the burst, matrix cells (predicted, with predicted end GR)

| cell | level dBFS | end GR meas | t90 meas | v1: opto K=3 +dose (dynamics only) | opto K=3 +dose | opto K=3 +dose +lvl | opto K=3 +dose +hist | opto K=3 +dose +lvl +hist | opto K=3 +dose +creep | opto K=3 +dose +lvl +hist +creep | opto K=3 +dose +lvl +hist +histmid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| matrix_d12_t200ms | -18 | 6.14 | 274 | 226 (GR 6.1) | 226 (GR 6.9) | 212 (GR 6.9) | 222 (GR 6.5) | 216 (GR 6.8) | 225 (GR 6.8) | 240 (GR 6.9) | 276 (GR 6.5) |
| matrix_d6_t20000ms | -24 | 3.19 | 1249 | 1284 (GR 2.8) | 1138 (GR 2.8) | 1095 (GR 2.8) | 1048 (GR 2.8) | 1085 (GR 2.8) | 1291 (GR 2.9) | 1262 (GR 3.0) | 925 (GR 2.8) |
| matrix_d12_t20000ms | -18 | 7.71 | 1516 | 1286 (GR 7.3) | 1214 (GR 7.3) | 1127 (GR 7.3) | 1061 (GR 7.3) | 1101 (GR 7.3) | 1327 (GR 7.6) | 1261 (GR 7.7) | 925 (GR 7.4) |
| matrix_d6_t200ms | -24 | 1.46 | 187 | 226 (GR 2.3) | 240 (GR 2.7) | 230 (GR 2.6) | 250 (GR 2.7) | 269 (GR 2.6) | 238 (GR 2.6) | 213 (GR 2.5) | 189 (GR 2.2) |
| matrix_d6_t2000ms | -24 | 2.76 | 560 | 667 (GR 2.7) | 656 (GR 2.8) | 648 (GR 2.8) | 719 (GR 2.8) | 626 (GR 2.8) | 635 (GR 2.8) | 622 (GR 2.8) | 922 (GR 2.8) |
| matrix_d12_t2000ms | -18 | 7.18 | 667 | 668 (GR 6.9) | 659 (GR 7.1) | 651 (GR 7.2) | 715 (GR 7.2) | 627 (GR 7.1) | 636 (GR 7.2) | 622 (GR 7.3) | 921 (GR 7.4) |

## Gap test t90 (ms): -24 dBFS 0.2 s probe after a 5 s hard burst (rested: 187 ms)

| cell | level dBFS | end GR meas | t90 meas | v1: opto K=3 +dose (dynamics only) | opto K=3 +dose | opto K=3 +dose +lvl | opto K=3 +dose +hist | opto K=3 +dose +lvl +hist | opto K=3 +dose +creep | opto K=3 +dose +lvl +hist +creep | opto K=3 +dose +lvl +hist +histmid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gap_g500ms | -24 | 3.17 | 1646 | 1894 (GR 3.0) | 2006 (GR 3.2) | 2311 (GR 3.1) | 1981 (GR 3.2) | 2091 (GR 3.2) | 1814 (GR 3.2) | 2136 (GR 3.3) | 1645 (GR 3.2) |
| gap_g3000ms | -24 | 2.35 | 1227 | 1126 (GR 2.6) | 1030 (GR 2.8) | 1058 (GR 2.7) | 1052 (GR 2.8) | 1140 (GR 2.8) | 1066 (GR 2.8) | 1057 (GR 2.7) | 1182 (GR 2.8) |

## Burst train build-up (8 x 200 ms, end GR last - first, dB) and dynamics RMSE per group

measured 1.04 (analysis 1.04)

| variant | build-up pred | matrix | gap | train | step | random (held out) |
|---|---|---|---|---|---|---|
| v1: opto K=3 +dose (dynamics only) | 0.15 | 0.185 | 0.215 | 0.182 | 0.245 | 0.279 |
| opto K=3 +dose | 0.07 | 0.233 | 0.246 | 0.303 | 0.243 | 0.295 |
| opto K=3 +dose +lvl | 0.06 | 0.216 | 0.222 | 0.234 | 0.222 | 0.261 |
| opto K=3 +dose +hist | 0.09 | 0.189 | 0.212 | 0.256 | 0.211 | 0.282 |
| opto K=3 +dose +lvl +hist | 0.09 | 0.188 | 0.204 | 0.228 | 0.208 | 0.265 |
| opto K=3 +dose +creep | 0.09 | 0.205 | 0.234 | 0.300 | 0.226 | 0.289 |
| opto K=3 +dose +lvl +hist +creep | 0.15 | 0.164 | 0.223 | 0.198 | 0.201 | 0.251 |
| opto K=3 +dose +lvl +hist +histmid | 0.21 | 0.185 | 0.243 | 0.180 | 0.214 | 0.247 |

## Main-probe segments, session 2, control rate: RMSE per group (dB) and plateau / burst-end point errors

| variant | static | knee | dist | attack | rel burst | rel tail | plateau RMSE | static pts | knee pts | dist pts | attack ends | rel-burst ends | sc tones (diag) | hyst sweeps (diag) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original dual | 0.34 | 0.30 | 0.62 | 0.64 | 0.71 | 0.40 | 0.55 | 0.31 | 0.14 | 0.29 | 1.20 | 0.58 | 2.83 | 0.44 |
| v1: opto K=3 +dose (dynamics only) | 0.49 | 0.56 | 1.32 | 3.88 | 2.53 | 0.13 | 1.98 | 0.36 | 0.39 | 0.52 | 4.39 | 3.01 | 3.83 | 0.47 |
| opto K=3 +dose | 0.31 | 0.29 | 0.41 | 0.99 | 1.16 | 0.18 | 0.60 | 0.32 | 0.25 | 0.10 | 1.17 | 1.02 | 3.04 | 0.31 |
| opto K=3 +dose +lvl | 0.31 | 0.24 | 0.38 | 1.01 | 1.10 | 0.18 | 0.59 | 0.32 | 0.23 | 0.07 | 1.12 | 1.04 | 3.04 | 0.33 |
| opto K=3 +dose +hist | 0.30 | 0.25 | 0.44 | 0.86 | 1.32 | 0.19 | 0.46 | 0.29 | 0.21 | 0.10 | 0.74 | 0.92 | 2.97 | 0.28 |
| opto K=3 +dose +lvl +hist | 0.31 | 0.25 | 0.41 | 0.92 | 1.31 | 0.17 | 0.48 | 0.30 | 0.23 | 0.08 | 0.71 | 1.02 | 3.02 | 0.30 |
| opto K=3 +dose +creep | 0.25 | 0.25 | 0.41 | 1.02 | 1.09 | 0.15 | 0.57 | 0.24 | 0.15 | 0.09 | 1.15 | 0.98 | 2.98 | 0.34 |
| opto K=3 +dose +lvl +hist +creep | 0.34 | 0.19 | 0.38 | 0.97 | 1.11 | 0.19 | 0.48 | 0.35 | 0.10 | 0.12 | 0.87 | 0.85 | 2.93 | 0.35 |
| opto K=3 +dose +lvl +hist +histmid | 0.29 | 0.18 | 0.55 | 0.71 | 0.91 | 0.21 | 0.41 | 0.28 | 0.14 | 0.27 | 0.74 | 0.70 | 2.84 | 0.29 |

(sc tones are not in the objective: the model's sidechain filter has no high-frequency emphasis, the measured GR at 2.5 / 10 kHz is 1 / 3.5 dB above the 1 kHz static curve; the 4 kHz bursts carry a similar static offset of about 1.4 dB, the same for every variant and for the dual model.)

## Attack bursts (4 kHz, -12 dBFS RMS), session 2: 10-90 % rise time (ms, 1 ms grid) and GR at the end (dB), control rate

| burst ms | meas rise | meas end GR | analysis (Hilbert) attack ms / final GR | v1: opto K=3 +dose (dynamics only) rise / end | opto K=3 +dose rise / end | opto K=3 +dose +lvl rise / end | opto K=3 +dose +hist rise / end | opto K=3 +dose +lvl +hist rise / end | opto K=3 +dose +creep rise / end | opto K=3 +dose +lvl +hist +creep rise / end | opto K=3 +dose +lvl +hist +histmid rise / end |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 3 | 7.8 | 1.9 / 9.3 | 3 / 2.8 | 3 / 5.7 | 3 / 6.3 | 3 / 6.9 | 3 / 7.5 | 3 / 5.7 | 3 / 7.5 | 3 / 7.1 |
| 20 | 9 | 10.7 | 8.1 / 11.4 | 17 / 3.7 | 13 / 9.9 | 11 / 9.4 | 10 / 10.6 | 10 / 10.1 | 13 / 9.8 | 13 / 9.4 | 10 / 9.6 |
| 50 | 14 | 11.7 | 13.7 / 12.3 | 40 / 6.7 | 19 / 10.9 | 21 / 10.5 | 14 / 10.9 | 18 / 10.9 | 19 / 10.8 | 26 / 10.7 | 21 / 10.8 |
| 100 | 19 | 12.1 | 18.4 / 12.8 | 72 / 9.0 | 22 / 11.3 | 31 / 11.2 | 17 / 11.2 | 26 / 11.3 | 22 / 11.2 | 33 / 11.4 | 34 / 11.5 |
| 250 | 29 | 12.5 | 26.7 / 13.2 | 120 / 10.6 | 26 / 11.7 | 45 / 11.8 | 24 / 11.7 | 36 / 11.8 | 31 / 11.7 | 37 / 11.8 | 49 / 12.1 |
| 500 | 39 | 12.8 | 34.5 / 13.6 | 154 / 11.2 | 26 / 11.8 | 46 / 11.9 | 26 / 12.0 | 38 / 11.9 | 35 / 12.0 | 36 / 11.9 | 44 / 12.2 |

## Attack bursts (4 kHz, -12 dBFS RMS), session 1: 10-90 % rise time (ms, 1 ms grid) and GR at the end (dB), control rate

| burst ms | meas rise | meas end GR | analysis (Hilbert) attack ms / final GR | v1: opto K=3 +dose (dynamics only) rise / end | opto K=3 +dose rise / end | opto K=3 +dose +lvl rise / end | opto K=3 +dose +hist rise / end | opto K=3 +dose +lvl +hist rise / end | opto K=3 +dose +creep rise / end | opto K=3 +dose +lvl +hist +creep rise / end | opto K=3 +dose +lvl +hist +histmid rise / end |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 3 | 2.2 | 3.2 / 3.1 | 3 / 1.1 | 4 / 2.5 | 4 / 2.3 | 4 / 2.0 | 4 / 2.1 | 4 / 2.5 | 4 / 2.2 | 4 / 2.0 |
| 20 | 12 | 4.5 | 12.6 / 4.7 | 17 / 1.9 | 13 / 5.2 | 13 / 4.4 | 15 / 4.5 | 15 / 4.3 | 13 / 5.2 | 16 / 3.6 | 15 / 3.8 |
| 50 | 25 | 5.4 | 26.0 / 5.7 | 39 / 3.5 | 19 / 5.8 | 27 / 5.4 | 28 / 5.7 | 31 / 5.4 | 19 / 5.8 | 34 / 5.1 | 32 / 5.0 |
| 100 | 43 | 5.9 | 36.7 / 6.1 | 71 / 4.8 | 22 / 6.0 | 42 / 5.9 | 37 / 6.0 | 50 / 5.9 | 22 / 6.0 | 52 / 5.9 | 55 / 5.7 |
| 250 | 63 | 6.3 | 58.3 / 6.6 | 120 / 5.7 | 26 / 6.3 | 63 / 6.3 | 48 / 6.3 | 68 / 6.3 | 31 / 6.3 | 68 / 6.3 | 92 / 6.3 |
| 500 | 87 | 6.6 | 86.4 / 6.9 | 155 / 6.0 | 26 / 6.3 | 66 / 6.4 | 52 / 6.4 | 70 / 6.4 | 35 / 6.4 | 69 / 6.4 | 94 / 6.6 |

## Release bursts, session 2: dominant tau (ms) as the analysis measures it, audio-rate model

| burst ms | GR end meas | tau meas | original | v1: opto K=3 +dose (dynamics only) | opto K=3 +dose | opto K=3 +dose +lvl | opto K=3 +dose +hist | opto K=3 +dose +lvl +hist | opto K=3 +dose +creep | opto K=3 +dose +lvl +hist +creep | opto K=3 +dose +lvl +hist +histmid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 50 | 12.41 | 303 | 349 (GR 12.0) | 130 (GR 6.0) | 149 (GR 11.1) | 130 (GR 10.6) | 149 (GR 11.2) | 130 (GR 10.8) | 130 (GR 10.9) | 98 (GR 10.9) | 130 (GR 11.1) |
| 200 | 13.03 | 172 | 349 (GR 12.3) | 98 (GR 10.1) | 85 (GR 11.5) | 98 (GR 11.5) | 98 (GR 11.5) | 85 (GR 11.5) | 74 (GR 11.4) | 130 (GR 11.6) | 198 (GR 11.8) |
| 1000 | 13.71 | 303 | 349 (GR 12.3) | 198 (GR 11.3) | 172 (GR 11.8) | 172 (GR 11.9) | 172 (GR 12.0) | 149 (GR 11.9) | 172 (GR 11.9) | 149 (GR 12.0) | 36 (GR 12.3) |
| 2000 | 13.98 | 402 | 349 (GR 12.3) | 228 (GR 11.5) | 263 (GR 11.9) | 228 (GR 12.0) | 228 (GR 12.1) | 228 (GR 12.0) | 228 (GR 12.1) | 172 (GR 12.2) | 36 (GR 12.3) |

## Release bursts, session 1: dominant tau (ms) as the analysis measures it, audio-rate model

| burst ms | GR end meas | tau meas | original | v1: opto K=3 +dose (dynamics only) | opto K=3 +dose | opto K=3 +dose +lvl | opto K=3 +dose +hist | opto K=3 +dose +lvl +hist | opto K=3 +dose +creep | opto K=3 +dose +lvl +hist +creep | opto K=3 +dose +lvl +hist +histmid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 50 | 5.78 | 36 | 349 (GR 5.6) | 98 (GR 3.2) | 85 (GR 5.9) | 98 (GR 5.4) | 85 (GR 5.6) | 85 (GR 5.2) | 74 (GR 5.8) | 85 (GR 5.3) | 98 (GR 5.4) |
| 200 | 6.21 | 198 | 349 (GR 6.6) | 85 (GR 5.4) | 940 (GR 6.2) | 74 (GR 6.1) | 64 (GR 6.1) | 24 (GR 6.1) | 21 (GR 6.1) | 98 (GR 6.2) | 112 (GR 6.0) |
| 1000 | 6.92 | 303 | 349 (GR 6.6) | 198 (GR 6.1) | 149 (GR 6.4) | 149 (GR 6.4) | 31 (GR 6.4) | 149 (GR 6.4) | 228 (GR 6.4) | 130 (GR 6.4) | 36 (GR 6.6) |
| 2000 | 7.19 | 402 | 349 (GR 6.6) | 228 (GR 6.2) | 198 (GR 6.4) | 172 (GR 6.4) | 198 (GR 6.5) | 172 (GR 6.4) | 198 (GR 6.5) | 172 (GR 6.6) | 36 (GR 6.6) |

## Cross session (session-1 static curve, session-2 release parameters, no refit), control rate

| variant | dyn train RMSE | dyn held-out | t90 mean abs ln | main train RMSE | main plateau RMSE | attack grp | rel-burst grp | static grp |
|---|---|---|---|---|---|---|---|---|
| v1: opto K=3 +dose (dynamics only) | 0.130 | 0.150 | 0.14 | 0.285 | 0.70 | 1.36 | 0.72 | 0.28 |
| opto K=3 +dose | 0.151 | 0.176 | 0.19 | 0.218 | 0.23 | 0.37 | 0.48 | 0.23 |
| opto K=3 +dose +lvl | 0.144 | 0.166 | 0.20 | 0.200 | 0.16 | 0.17 | 0.36 | 0.22 |
| opto K=3 +dose +hist | 0.135 | 0.153 | 0.27 | 0.195 | 0.17 | 0.17 | 0.34 | 0.21 |
| opto K=3 +dose +lvl +hist | 0.140 | 0.161 | 0.19 | 0.198 | 0.16 | 0.21 | 0.30 | 0.22 |
| opto K=3 +dose +creep | 0.149 | 0.176 | 0.11 | 0.189 | 0.18 | 0.32 | 0.44 | 0.18 |
| opto K=3 +dose +lvl +hist +creep | 0.126 | 0.142 | 0.11 | 0.187 | 0.20 | 0.28 | 0.25 | 0.21 |
| opto K=3 +dose +lvl +hist +histmid | 0.112 | 0.118 | 0.46 | 0.177 | 0.20 | 0.27 | 0.20 | 0.20 |

## Session 2 full-probe validation 'GR RMSE': which segments carry the error

Model GR minus measured GR (dB) at the end (last 35 %) of every static, knee, sidechain-tone and distortion step (the `_validate_model` measurement: RMS ratio of the recorded and the input signal against the audio-rate model's mean GR).

| group | n | original (dual, memoryless) RMSE / mean | v1: opto K=3 +dose (dynamics only) RMSE / mean | opto K=3 +dose +lvl +hist RMSE / mean |
|---|---|---|---|---|
| static steps (8 s) | 14 | 0.35 / -0.28 | 0.42 / -0.36 | 0.34 / -0.28 |
| knee steps (2 s) | 11 | 0.16 / -0.13 | 0.46 / -0.39 | 0.28 / -0.24 |
| sidechain tones (0.75 s) | 5 | 3.05 / -2.13 | 3.83 / -3.23 | 3.46 / -2.65 |
| distortion steps (0.75 s) | 5 | 0.31 / +0.04 | 0.58 / -0.44 | 0.13 / -0.11 |
| all | 35 | 1.18 / -0.45 | 1.51 / -0.79 | 1.33 / -0.58 |

Largest errors of the recommended model (id, level dBFS, freq Hz, duration s, ref, model, error):

- sc_tone_089: -9.0, 40.0, 0.75, ref 8.94, model 2.55, error -6.39
- sc_tone_097: -9.0, 10000.0, 0.75, ref 18.31, model 14.38, error -3.93
- sc_tone_091: -9.0, 160.0, 0.75, ref 13.64, model 12.33, error -1.32
- sc_tone_095: -9.0, 2500.0, 0.75, ref 15.60, model 14.31, error -1.28
- static_step_023: -16.0, 1000.0, 8.0, ref 9.73, model 9.06, error -0.66
- static_step_025: -24.0, 1000.0, 8.0, ref 3.63, model 3.00, error -0.64
- static_step_011: -24.0, 1000.0, 8.0, ref 3.29, model 2.84, error -0.45
- static_step_013: -16.0, 1000.0, 8.0, ref 9.37, model 8.92, error -0.44

## Control rate vs audio rate (recommended model)

- dynamics probe, whole trace: RMS 0.0224 dB, max 0.177 dB over 382305 samples
- main probe (sine blocks: static / knee steps, 4 kHz bursts and tails, tones, distortion steps; each block from rest, 3 ms around segment starts excluded), `simulate_dynamics` with per-carrier detector offsets vs UniversalCompressor: RMS 0.0941 dB, max 6.907 dB over 247041 samples; the per-segment closed form used by the fit (no detector release): RMS 0.111 dB, max 6.68 dB (the difference sits in the 5-15 ms after downward level steps)

