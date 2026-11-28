# Opto model fit

Primary session: `la2a_15min_s2`. Trace: 395 s at 1 ms, 347760 training samples (random segment + its tail held out: 34545 samples). Excluded from the objective: 5 ms around level transitions, the level reference and the initial rest (g0 is taken from it). The static target uses the session's main model; the detector's reading of a sine (-0.204 dB) is added to the level, as the audio-rate engine does.

Control-rate simulation vs UniversalCompressor at 48 kHz on the whole probe (recommended model): 0.0124 dB RMS, max 0.092 dB over 382305 samples.

Two objectives were fitted for every variant:

- `rmse`: plain GR RMSE (brief)
- `logtime_t90`: log-time weighted GR MSE + t90 log-ratio term

BIC = n_eff ln(MSE_obj) + k ln(n_eff), MSE_obj the mean square of the objective the variant was fitted with (the plain training MSE for `rmse`), n_eff = training samples x 1 ms / 50 ms (one effective sample per 50 ms: the fastest release components are 5-50 ms and the 1 ms samples within that span are strongly correlated). Recommendation rule (within the log-time/t90 objective): lowest BIC, then the fewest parameters among variants within 10 BIC. 't90 |ln|' is the mean/max absolute ln(predicted/measured t90) over the 8 matrix and gap cells.

## Variants, objective `rmse`

| variant | params | train RMSE dB | held-out RMSE dB | log-time RMSE dB | t90 mean/max abs ln | BIC | dBIC | flags |
|---|---|---|---|---|---|---|---|---|
| single exponential | 2 | 0.242 | 0.344 | 0.648 | 0.77 / 1.20 | -19702 | 6683 | - |
| combined release-shape law | 3 | 0.242 | 0.344 | 0.648 | 0.77 / 1.20 | -19683 | 6701 | release_lin_db_s at lower bound (0.01) |
| dual (fast/slow, shared attack) | 4 | 0.196 | 0.311 | 0.527 | 0.65 / 1.89 | -22640 | 3744 | - |
| opto K=2 | 5 | 0.157 | 0.243 | 0.410 | 0.42 / 0.95 | -25712 | 672 | - |
| opto K=2 +dose | 6 | 0.155 | 0.246 | 0.402 | 0.36 / 0.95 | -25843 | 541 | - |
| opto K=3 | 8 | 0.151 | 0.232 | 0.388 | 0.47 / 1.03 | -26264 | 120 | - |
| opto K=3 +dose | 9 | 0.149 | 0.234 | 0.378 | 0.46 / 1.06 | -26384 | 0 | - |

- single exponential: attack_ms 119.9, release_ms 216
- combined release-shape law: attack_ms 119.9, release_ms 216, release_lin_db_s 0.01
- dual (fast/slow, shared attack): attack_ms 115, fast_ms 64.7, slow_ms 1109, frac 0.6958
- opto K=2: attack_ms 41.83, tau_r1_ms 67.89, w2 0.306, tau_c2_ms 521.8, tau_r2_ms 1306
- opto K=2 +dose: attack_ms 41.66, tau_r1_ms 45.08, w2 0.2864, tau_c2_ms 545.7, tau_r2_ms 1402, k_dose 1.32
- opto K=3: attack_ms 27.42, tau_r1_ms 30.09, f2 0.4474, tau_c2_ms 118.3, tau_r2_ms 292.2, f3 0.1766, tau_c3_ms 846.8, tau_r3_ms 2086
- opto K=3 +dose: attack_ms 30.26, tau_r1_ms 19.82, f2 0.3856, tau_c2_ms 131, tau_r2_ms 354.3, f3 0.1607, tau_c3_ms 917.4, tau_r3_ms 2240, k_dose 2.379

## Variants, objective `logtime_t90`

| variant | params | train RMSE dB | held-out RMSE dB | log-time RMSE dB | t90 mean/max abs ln | BIC | dBIC | flags |
|---|---|---|---|---|---|---|---|---|
| single exponential | 2 | 0.246 | 0.350 | 0.686 | 0.68 / 1.18 | 553 | 12178 | - |
| combined release-shape law | 3 | 0.247 | 0.351 | 0.687 | 0.68 / 1.18 | 568 | 12193 | release_lin_db_s at lower bound (0.01) |
| dual (fast/slow, shared attack) | 4 | 0.219 | 0.320 | 0.551 | 0.49 / 1.15 | -2103 | 9522 | - |
| opto K=2 | 5 | 0.183 | 0.284 | 0.458 | 0.19 / 0.53 | -9181 | 2444 | - |
| opto K=2 +dose | 6 | 0.176 | 0.275 | 0.441 | 0.17 / 0.54 | -9612 | 2013 | - |
| opto K=3 | 8 | 0.196 | 0.284 | 0.440 | 0.15 / 0.28 | -10354 | 1272 | - |
| opto K=3 +dose | 9 | 0.195 | 0.279 | 0.407 | 0.12 / 0.19 | -11625 | 0 | - |

- single exponential: attack_ms 116, release_ms 264.9
- combined release-shape law: attack_ms 116, release_ms 265.8, release_lin_db_s 0.01
- dual (fast/slow, shared attack): attack_ms 96.86, fast_ms 100.8, slow_ms 4388, frac 0.8892
- opto K=2: attack_ms 56.72, tau_r1_ms 91.49, w2 0.1748, tau_c2_ms 1724, tau_r2_ms 2567
- opto K=2 +dose: attack_ms 55.45, tau_r1_ms 76.96, w2 0.1722, tau_c2_ms 1725, tau_r2_ms 2609, k_dose 0.9393
- opto K=3: attack_ms 41.58, tau_r1_ms 66.47, f2 0.2405, tau_c2_ms 413.4, tau_r2_ms 627.3, f3 0.08601, tau_c3_ms 4958, tau_r3_ms 5948
- opto K=3 +dose: attack_ms 44.26, tau_r1_ms 34.98, f2 0.2019, tau_c2_ms 228.3, tau_r2_ms 681.6, f3 0.09287, tau_c3_ms 5644, tau_r3_ms 5636, k_dose 5.217

**Recommended: opto K=3 +dose (objective `logtime_t90`).** Best variant under the plain-RMSE objective: opto K=3 +dose.

## t90 (ms) after the burst, matrix cells, objective `rmse` (predicted, with predicted end GR)

| cell | level dBFS | end GR meas | t90 meas | single exponential | combined release-shape law | dual (fast/slow, shared attack) | opto K=2 | opto K=2 +dose | opto K=3 | opto K=3 +dose |
|---|---|---|---|---|---|---|---|---|---|---|
| matrix_d12_t200ms | -18 | 6.14 | 274 | 498 (GR 5.9) | 497 (GR 5.9) | 1239 (GR 6.0) | 350 (GR 5.8) | 266 (GR 5.8) | 523 (GR 5.8) | 540 (GR 5.9) |
| matrix_d6_t20000ms | -24 | 3.19 | 1249 | 497 (GR 2.8) | 496 (GR 2.8) | 1235 (GR 2.8) | 1461 (GR 2.8) | 1476 (GR 2.8) | 1284 (GR 2.8) | 1273 (GR 2.8) |
| matrix_d12_t20000ms | -18 | 7.71 | 1516 | 497 (GR 7.4) | 496 (GR 7.4) | 1234 (GR 7.4) | 1460 (GR 7.4) | 1475 (GR 7.4) | 1284 (GR 7.4) | 1272 (GR 7.4) |
| matrix_d6_t200ms | -24 | 1.46 | 187 | 498 (GR 2.3) | 496 (GR 2.3) | 1240 (GR 2.3) | 351 (GR 2.2) | 242 (GR 2.3) | 523 (GR 2.2) | 541 (GR 2.3) |
| matrix_d6_t2000ms | -24 | 2.76 | 560 | 497 (GR 2.8) | 496 (GR 2.8) | 1235 (GR 2.8) | 1441 (GR 2.8) | 1450 (GR 2.8) | 1166 (GR 2.8) | 1147 (GR 2.8) |
| matrix_d12_t2000ms | -18 | 7.18 | 667 | 497 (GR 7.4) | 496 (GR 7.4) | 1234 (GR 7.4) | 1440 (GR 7.3) | 1449 (GR 7.3) | 1165 (GR 7.2) | 1146 (GR 7.2) |

## Gap test t90 (ms), objective `rmse`: -24 dBFS 0.2 s probe after a 5 s hard burst (rested: 187 ms)

| cell | level dBFS | end GR meas | t90 meas | single exponential | combined release-shape law | dual (fast/slow, shared attack) | opto K=2 | opto K=2 +dose | opto K=3 | opto K=3 +dose |
|---|---|---|---|---|---|---|---|---|---|---|
| gap_g500ms | -24 | 3.17 | 1646 | 498 (GR 2.4) | 496 (GR 2.4) | 1458 (GR 2.6) | 1886 (GR 3.4) | 1971 (GR 3.4) | 2316 (GR 3.2) | 2320 (GR 3.2) |
| gap_g3000ms | -24 | 2.35 | 1227 | 498 (GR 2.3) | 496 (GR 2.3) | 1268 (GR 2.4) | 774 (GR 2.4) | 773 (GR 2.4) | 974 (GR 2.5) | 1034 (GR 2.5) |

## t90 (ms) after the burst, matrix cells, objective `logtime_t90` (predicted, with predicted end GR)

| cell | level dBFS | end GR meas | t90 meas | single exponential | combined release-shape law | dual (fast/slow, shared attack) | opto K=2 | opto K=2 +dose | opto K=3 | opto K=3 +dose |
|---|---|---|---|---|---|---|---|---|---|---|
| matrix_d12_t200ms | -18 | 6.14 | 274 | 611 (GR 6.0) | 612 (GR 6.0) | 590 (GR 6.4) | 230 (GR 6.0) | 208 (GR 6.1) | 245 (GR 5.7) | 226 (GR 6.1) |
| matrix_d6_t20000ms | -24 | 3.19 | 1249 | 610 (GR 2.8) | 610 (GR 2.8) | 580 (GR 2.8) | 1435 (GR 2.8) | 1420 (GR 2.8) | 1228 (GR 2.8) | 1284 (GR 2.8) |
| matrix_d12_t20000ms | -18 | 7.71 | 1516 | 610 (GR 7.4) | 611 (GR 7.4) | 579 (GR 7.4) | 1434 (GR 7.4) | 1419 (GR 7.4) | 1227 (GR 7.3) | 1286 (GR 7.3) |
| matrix_d6_t200ms | -24 | 1.46 | 187 | 611 (GR 2.3) | 610 (GR 2.3) | 591 (GR 2.5) | 230 (GR 2.3) | 199 (GR 2.3) | 248 (GR 2.2) | 226 (GR 2.3) |
| matrix_d6_t2000ms | -24 | 2.76 | 560 | 610 (GR 2.8) | 610 (GR 2.8) | 580 (GR 2.8) | 636 (GR 2.7) | 608 (GR 2.7) | 724 (GR 2.7) | 667 (GR 2.7) |
| matrix_d12_t2000ms | -18 | 7.18 | 667 | 610 (GR 7.4) | 611 (GR 7.4) | 579 (GR 7.4) | 635 (GR 7.0) | 645 (GR 7.0) | 724 (GR 6.9) | 668 (GR 6.9) |

## Gap test t90 (ms), objective `logtime_t90`: -24 dBFS 0.2 s probe after a 5 s hard burst (rested: 187 ms)

| cell | level dBFS | end GR meas | t90 meas | single exponential | combined release-shape law | dual (fast/slow, shared attack) | opto K=2 | opto K=2 +dose | opto K=3 | opto K=3 +dose |
|---|---|---|---|---|---|---|---|---|---|---|
| gap_g500ms | -24 | 3.17 | 1646 | 611 (GR 2.5) | 610 (GR 2.5) | 1565 (GR 2.6) | 2797 (GR 3.2) | 2810 (GR 3.2) | 1906 (GR 3.0) | 1894 (GR 3.0) |
| gap_g3000ms | -24 | 2.35 | 1227 | 611 (GR 2.3) | 610 (GR 2.3) | 1140 (GR 2.5) | 985 (GR 2.7) | 991 (GR 2.7) | 1150 (GR 2.5) | 1126 (GR 2.6) |

## t50 (ms), matrix cells, recommended objective

| cell | level dBFS | end GR meas | t50 meas | single exponential | combined release-shape law | dual (fast/slow, shared attack) | opto K=2 | opto K=2 +dose | opto K=3 | opto K=3 +dose |
|---|---|---|---|---|---|---|---|---|---|---|
| matrix_d12_t200ms | -18 | 6.14 | 27 | 184 (GR 6.0) | 185 (GR 6.0) | 83 (GR 6.4) | 65 (GR 6.0) | 59 (GR 6.1) | 53 (GR 5.7) | 33 (GR 6.1) |
| matrix_d6_t20000ms | -24 | 3.19 | 127 | 183 (GR 2.8) | 184 (GR 2.8) | 82 (GR 2.8) | 83 (GR 2.8) | 88 (GR 2.8) | 76 (GR 2.8) | 90 (GR 2.8) |
| matrix_d12_t20000ms | -18 | 7.71 | 116 | 183 (GR 7.4) | 184 (GR 7.4) | 82 (GR 7.4) | 83 (GR 7.4) | 116 (GR 7.4) | 76 (GR 7.3) | 163 (GR 7.3) |
| matrix_d6_t200ms | -24 | 1.46 | 26 | 184 (GR 2.3) | 185 (GR 2.3) | 83 (GR 2.5) | 65 (GR 2.3) | 56 (GR 2.3) | 53 (GR 2.2) | 31 (GR 2.3) |
| matrix_d6_t2000ms | -24 | 2.76 | 74 | 183 (GR 2.8) | 184 (GR 2.8) | 82 (GR 2.8) | 76 (GR 2.7) | 76 (GR 2.7) | 68 (GR 2.7) | 49 (GR 2.7) |
| matrix_d12_t2000ms | -18 | 7.18 | 63 | 183 (GR 7.4) | 184 (GR 7.4) | 82 (GR 7.4) | 76 (GR 7.0) | 94 (GR 7.0) | 68 (GR 6.9) | 72 (GR 6.9) |

## RMSE per segment group (dB), objective `rmse`

| variant | matrix | gap | train | step | random (held out) |
|---|---|---|---|---|---|
| single exponential | 0.227 | 0.289 | 0.222 | 0.302 | 0.344 |
| combined release-shape law | 0.227 | 0.290 | 0.222 | 0.302 | 0.344 |
| dual (fast/slow, shared attack) | 0.201 | 0.194 | 0.159 | 0.215 | 0.311 |
| opto K=2 | 0.167 | 0.116 | 0.133 | 0.173 | 0.243 |
| opto K=2 +dose | 0.164 | 0.111 | 0.142 | 0.173 | 0.246 |
| opto K=3 | 0.162 | 0.100 | 0.129 | 0.162 | 0.232 |
| opto K=3 +dose | 0.160 | 0.095 | 0.134 | 0.163 | 0.234 |

Burst train build-up (8 x 200 ms, end GR last - first, dB), objective `rmse`: measured 1.04 (analysis 1.04); predicted: single exponential 0.12; combined release-shape law 0.12; dual (fast/slow, shared attack) 0.12; opto K=2 0.32; opto K=2 +dose 0.31; opto K=3 0.27; opto K=3 +dose 0.27

## RMSE per segment group (dB), objective `logtime_t90`

| variant | matrix | gap | train | step | random (held out) |
|---|---|---|---|---|---|
| single exponential | 0.236 | 0.276 | 0.252 | 0.298 | 0.350 |
| combined release-shape law | 0.236 | 0.277 | 0.252 | 0.298 | 0.351 |
| dual (fast/slow, shared attack) | 0.222 | 0.239 | 0.189 | 0.228 | 0.320 |
| opto K=2 | 0.178 | 0.200 | 0.174 | 0.217 | 0.284 |
| opto K=2 +dose | 0.172 | 0.181 | 0.178 | 0.211 | 0.275 |
| opto K=3 | 0.185 | 0.229 | 0.165 | 0.249 | 0.284 |
| opto K=3 +dose | 0.185 | 0.215 | 0.182 | 0.245 | 0.279 |

Burst train build-up (8 x 200 ms, end GR last - first, dB), objective `logtime_t90`: measured 1.04 (analysis 1.04); predicted: single exponential 0.15; combined release-shape law 0.15; dual (fast/slow, shared attack) 0.05; opto K=2 0.17; opto K=2 +dose 0.17; opto K=3 0.19; opto K=3 +dose 0.15

## Cross-session check

### la2a_15min: its own static curve + release parameters fitted on `la2a_15min_s2` (opto K=3 +dose)

- dynamics trace GR RMSE: train 0.130 dB, held-out 0.150 dB (zero-GR reference: 0.493 dB)
- group RMSE: matrix 0.118, gap 0.169, train 0.043, step 0.176, transient 0.039, random 0.150
- t90 predicted vs measured: matrix_d12_t20000ms 1285 vs 1340 ms (GR end 1.50 vs 1.74); matrix_d12_t2000ms 668 vs 530 ms (GR end 1.41 vs 1.24)
- train build-up: predicted 0.00 dB, measured 0.03 dB

Main-probe release bursts (dominant tau as the analysis measures it, on the model's GR):

| burst ms | GR end meas | GR end pred | dominant tau meas ms | dominant tau pred ms | pred taus ms |
|---|---|---|---|---|---|
| 50 | 5.78 | 3.23 | 36 | 98 | 98 |
| 200 | 6.21 | 5.42 | 198 | 85 | 85 |
| 1000 | 6.92 | 6.07 | 303 | 198 | 198 |
| 2000 | 7.19 | 6.18 | 402 | 228 | 228 |

Main-probe validation with this model: corr 0.970, GR RMSE 0.42 dB, attack 1.95, release 0.36.

## la2a_15min_s2 main-probe release bursts, predicted by its own fit

| burst ms | GR end meas | GR end pred | dominant tau meas ms | dominant tau pred ms | pred taus ms |
|---|---|---|---|---|---|
| 50 | 12.41 | 6.04 | 303 | 130 | 130 |
| 200 | 13.03 | 10.12 | 172 | 98 | 98 |
| 1000 | 13.71 | 11.31 | 303 | 198 | 198 |
| 2000 | 13.98 | 11.51 | 402 | 228 | 228 |

## Joint refit (shared release parameters, per-session static curve)

Variant opto K=3 +dose, objective `logtime_t90`: attack_ms 50.67, tau_r1_ms 36, f2 0.1852, tau_c2_ms 196.4, tau_r2_ms 679.3, f3 0.1015, tau_c3_ms 6702, tau_r3_ms 5713, k_dose 6.541

Flags: -

| session | train RMSE dB | held-out RMSE dB | t90 mean abs ln | matrix | gap | train | step |
|---|---|---|---|---|---|---|---|
| la2a_15min_s2 | 0.211 | 0.291 | 0.12 | 0.198 | 0.244 | 0.184 | 0.269 |
| la2a_15min | 0.130 | 0.148 | 0.06 | 0.118 | 0.169 | 0.042 | 0.175 |

la2a_15min_s2 main-probe validation, joint model: corr 0.971, GR RMSE 1.54 dB, attack 5.89, release 0.73.

la2a_15min main-probe validation, joint model: corr 0.969, GR RMSE 0.44 dB, attack 2.05, release 0.36.

la2a_15min_s2 main-probe release bursts, joint model:

| burst ms | GR end meas | GR end pred | dominant tau meas ms | dominant tau pred ms | pred taus ms |
|---|---|---|---|---|---|
| 50 | 12.41 | 5.65 | 303 | 130 | 130 |
| 200 | 13.03 | 10.12 | 172 | 98 | 98 |
| 1000 | 13.71 | 11.21 | 303 | 172 | 172 |
| 2000 | 13.98 | 11.38 | 402 | 228 | 228 |

la2a_15min main-probe release bursts, joint model:

| burst ms | GR end meas | GR end pred | dominant tau meas ms | dominant tau pred ms | pred taus ms |
|---|---|---|---|---|---|
| 50 | 5.78 | 3.02 | 36 | 98 | 98 |
| 200 | 6.21 | 5.42 | 198 | 85 | 85 |
| 1000 | 6.92 | 6.01 | 303 | 172 | 172 |
| 2000 | 7.19 | 6.11 | 402 | 198 | 198 |

## Main-probe validation (primary session, full probe)

| model | corr | GR RMSE dB | attack RMSE dB | release RMSE dB |
|---|---|---|---|---|
| original (dual, memoryless) | 0.984 | 1.18 | 1.98 | 0.82 |
| opto (opto K=3 +dose) | 0.972 | 1.51 | 5.75 | 0.73 |

