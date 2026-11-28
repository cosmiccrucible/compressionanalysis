# Opto model fit

Primary session: `ssl_mono`. Trace: 395 s at 1 ms, 347760 training samples (random segment + its tail held out: 34545 samples). Excluded from the objective: 5 ms around level transitions, the level reference and the initial rest (g0 is taken from it). The static target uses the session's main model; the detector's reading of a sine (-0.168 dB) is added to the level, as the audio-rate engine does.

Control-rate simulation vs UniversalCompressor at 48 kHz on the whole probe (recommended model): 0.0575 dB RMS, max 1.268 dB over 382305 samples.

Two objectives were fitted for every variant:

- `rmse`: plain GR RMSE (brief)
- `logtime_t90`: log-time weighted GR MSE + t90 log-ratio term

BIC = n_eff ln(MSE_obj) + k ln(n_eff), MSE_obj the mean square of the objective the variant was fitted with (the plain training MSE for `rmse`), n_eff = training samples x 1 ms / 50 ms (one effective sample per 50 ms: the fastest release components are 5-50 ms and the 1 ms samples within that span are strongly correlated). Recommendation rule (within the log-time/t90 objective): lowest BIC, then the fewest parameters among variants within 10 BIC. 't90 |ln|' is the mean/max absolute ln(predicted/measured t90) over the 8 matrix and gap cells.

## Variants, objective `rmse`

| variant | params | train RMSE dB | held-out RMSE dB | log-time RMSE dB | t90 mean/max abs ln | BIC | dBIC | flags |
|---|---|---|---|---|---|---|---|---|
| single exponential | 2 | 0.945 | 1.012 | 2.692 | 0.53 / 1.52 | -763 | 4088 | - |
| combined release-shape law | 3 | 0.910 | 1.063 | 2.691 | 0.58 / 1.52 | -1284 | 3568 | - |
| dual (fast/slow, shared attack) | 4 | 0.932 | 0.936 | 2.632 | 0.55 / 1.52 | -945 | 3907 | - |
| opto K=2 | 5 | 0.861 | 0.793 | 2.116 | 0.60 / 1.52 | -2031 | 2821 | attack_ms at lower bound (1) |
| opto K=2 +dose | 6 | 0.806 | 0.833 | 2.131 | 0.45 / 1.52 | -2948 | 1904 | w2 at lower bound (0.02); k_dose at upper bound (100) |
| opto K=3 | 8 | 0.861 | 0.786 | 2.075 | 0.61 / 1.52 | -2019 | 2833 | attack_ms at lower bound (1); tau_c2_ms at lower bound (1) |
| opto K=3 +dose | 9 | 0.702 | 0.641 | 1.701 | 0.38 / 1.52 | -4852 | 0 | tau_c2_ms at lower bound (1); tau_r2_ms at lower bound (100); f3 at lower bound (0.02); k_dose at upper bound (100) |

- single exponential: attack_ms 221.6, release_ms 2982
- combined release-shape law: attack_ms 218.1, release_ms 3983, release_lin_db_s 0.2368
- dual (fast/slow, shared attack): attack_ms 207, fast_ms 46.92, slow_ms 3328, frac 0.1163
- opto K=2: attack_ms 1, tau_r1_ms 109.2, w2 0.7446, tau_c2_ms 259.6, tau_r2_ms 3966
- opto K=2 +dose: attack_ms 76.12, tau_r1_ms 39.6, w2 0.02, tau_c2_ms 1880, tau_r2_ms 8837, k_dose 100
- opto K=3: attack_ms 1, tau_r1_ms 82.51, f2 0.2018, tau_c2_ms 1, tau_r2_ms 1150, f3 0.7152, tau_c3_ms 274.2, tau_r3_ms 4057
- opto K=3 +dose: attack_ms 102.3, tau_r1_ms 73.25, f2 0.2989, tau_c2_ms 1, tau_r2_ms 100, f3 0.02, tau_c3_ms 1525, tau_r3_ms 5609, k_dose 100

## Variants, objective `logtime_t90`

| variant | params | train RMSE dB | held-out RMSE dB | log-time RMSE dB | t90 mean/max abs ln | BIC | dBIC | flags |
|---|---|---|---|---|---|---|---|---|
| single exponential | 2 | 1.438 | 1.410 | 2.238 | 0.59 / 1.52 | 11988 | 6667 | attack_ms at lower bound (1) |
| combined release-shape law | 3 | 1.448 | 1.447 | 2.233 | 0.65 / 1.52 | 12018 | 6697 | attack_ms at lower bound (1); release_lin_db_s at lower bound (0.01) |
| dual (fast/slow, shared attack) | 4 | 1.272 | 1.192 | 1.841 | 0.51 / 1.52 | 9375 | 4054 | attack_ms at lower bound (1) |
| opto K=2 | 5 | 1.171 | 0.771 | 1.642 | 0.66 / 1.52 | 8405 | 3084 | attack_ms at lower bound (1); tau_r1_ms at upper bound (150) |
| opto K=2 +dose | 6 | 0.991 | 1.238 | 1.347 | 0.43 / 1.52 | 5517 | 196 | attack_ms at lower bound (1); k_dose at upper bound (100) |
| opto K=3 | 8 | 1.021 | 0.822 | 1.577 | 0.55 / 1.52 | 7681 | 2360 | attack_ms at lower bound (1); tau_c2_ms at lower bound (1) |
| opto K=3 +dose | 9 | 1.039 | 1.327 | 1.291 | 0.54 / 1.52 | 5321 | 0 | attack_ms at lower bound (1); tau_r2_ms at upper bound (3000); f3 at lower bound (0.02); k_dose at upper bound (100) |

- single exponential: attack_ms 1, release_ms 1185
- combined release-shape law: attack_ms 1, release_ms 1134, release_lin_db_s 0.01
- dual (fast/slow, shared attack): attack_ms 1, fast_ms 36.88, slow_ms 2952, frac 0.3743
- opto K=2: attack_ms 1, tau_r1_ms 150, w2 0.4694, tau_c2_ms 148.1, tau_r2_ms 8493
- opto K=2 +dose: attack_ms 1.001, tau_r1_ms 12.99, w2 0.1852, tau_c2_ms 978.3, tau_r2_ms 6189, k_dose 99.98
- opto K=3: attack_ms 1.007, tau_r1_ms 60.89, f2 0.5231, tau_c2_ms 1.013, tau_r2_ms 2364, f3 0.2715, tau_c3_ms 300.3, tau_r3_ms 5392
- opto K=3 +dose: attack_ms 1.006, tau_r1_ms 17.13, f2 0.183, tau_c2_ms 185.5, tau_r2_ms 2999, f3 0.02013, tau_c3_ms 2473, tau_r3_ms 4455, k_dose 99.76

**Recommended: opto K=3 +dose (objective `logtime_t90`).** Best variant under the plain-RMSE objective: opto K=3 +dose.

## t90 (ms) after the burst, matrix cells, objective `rmse` (predicted, with predicted end GR)

| cell | level dBFS | end GR meas | t90 meas | single exponential | combined release-shape law | dual (fast/slow, shared attack) | opto K=2 | opto K=2 +dose | opto K=3 | opto K=3 +dose |
|---|---|---|---|---|---|---|---|---|---|---|
| matrix_d12_t200ms | -18 | 12.01 | 3992 | - (GR 7.2) | - (GR 7.3) | - (GR 7.5) | - (GR 7.9) | 2813 (GR 10.7) | - (GR 7.9) | 4301 (GR 10.4) |
| matrix_d6_t20000ms | -24 | 7.25 | 10062 | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) |
| matrix_d12_t20000ms | -18 | 12.36 | 10392 | 9874 (GR 11.7) | 8680 (GR 11.7) | 10610 (GR 11.7) | 11965 (GR 11.7) | 9641 (GR 11.7) | 12074 (GR 11.7) | 10545 (GR 11.7) |
| matrix_d6_t200ms | -24 | 6.98 | 3285 | - (GR 4.2) | - (GR 4.2) | - (GR 4.3) | - (GR 4.5) | - (GR 6.0) | - (GR 4.5) | - (GR 5.9) |
| matrix_d6_t2000ms | -24 | 7.24 | 9314 | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) |
| matrix_d12_t2000ms | -18 | 12.35 | 9743 | 9875 (GR 11.7) | 8680 (GR 11.7) | 10610 (GR 11.7) | 11967 (GR 11.7) | 7549 (GR 11.6) | 12077 (GR 11.7) | 9234 (GR 11.6) |

## Gap test t90 (ms), objective `rmse`: -24 dBFS 0.2 s probe after a 5 s hard burst (rested: 187 ms)

| cell | level dBFS | end GR meas | t90 meas | single exponential | combined release-shape law | dual (fast/slow, shared attack) | opto K=2 | opto K=2 +dose | opto K=3 | opto K=3 +dose |
|---|---|---|---|---|---|---|---|---|---|---|
| gap_g500ms | -24 | 9.23 | 10723 | 11246 (GR 9.8) | 8606 (GR 10.1) | 12601 (GR 9.5) | - (GR 9.3) | 9585 (GR 10.3) | - (GR 9.2) | 11160 (GR 9.6) |
| gap_g3000ms | -24 | 7.22 | 9823 | - (GR 5.8) | - (GR 6.1) | - (GR 5.8) | - (GR 6.3) | - (GR 6.5) | - (GR 6.3) | - (GR 7.3) |

## t90 (ms) after the burst, matrix cells, objective `logtime_t90` (predicted, with predicted end GR)

| cell | level dBFS | end GR meas | t90 meas | single exponential | combined release-shape law | dual (fast/slow, shared attack) | opto K=2 | opto K=2 +dose | opto K=3 | opto K=3 +dose |
|---|---|---|---|---|---|---|---|---|---|---|
| matrix_d12_t200ms | -18 | 12.01 | 3992 | 3923 (GR 11.7) | 3726 (GR 11.7) | 8390 (GR 11.7) | - (GR 10.4) | 3225 (GR 10.1) | 10693 (GR 10.2) | 4343 (GR 10.8) |
| matrix_d6_t20000ms | -24 | 7.25 | 10062 | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) |
| matrix_d12_t20000ms | -18 | 12.36 | 10392 | 3923 (GR 11.7) | 3726 (GR 11.7) | 8390 (GR 11.7) | - (GR 11.7) | 10061 (GR 11.7) | 11318 (GR 11.7) | 5709 (GR 11.7) |
| matrix_d6_t200ms | -24 | 6.98 | 3285 | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 5.9) | - (GR 5.7) | - (GR 5.7) | - (GR 6.1) |
| matrix_d6_t2000ms | -24 | 7.24 | 9314 | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.4) | - (GR 6.5) | - (GR 6.5) |
| matrix_d12_t2000ms | -18 | 12.35 | 9743 | 3923 (GR 11.7) | 3726 (GR 11.7) | 8390 (GR 11.7) | - (GR 11.7) | 9629 (GR 11.4) | 11317 (GR 11.7) | 5209 (GR 11.6) |

## Gap test t90 (ms), objective `logtime_t90`: -24 dBFS 0.2 s probe after a 5 s hard burst (rested: 187 ms)

| cell | level dBFS | end GR meas | t90 meas | single exponential | combined release-shape law | dual (fast/slow, shared attack) | opto K=2 | opto K=2 +dose | opto K=3 | opto K=3 +dose |
|---|---|---|---|---|---|---|---|---|---|---|
| gap_g500ms | -24 | 9.23 | 10723 | 10928 (GR 7.7) | - (GR 7.6) | 12417 (GR 8.5) | - (GR 8.6) | - (GR 8.7) | - (GR 8.7) | 8719 (GR 8.8) |
| gap_g3000ms | -24 | 7.22 | 9823 | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 7.4) | - (GR 6.7) | - (GR 6.7) | - (GR 6.4) |

## t50 (ms), matrix cells, recommended objective

| cell | level dBFS | end GR meas | t50 meas | single exponential | combined release-shape law | dual (fast/slow, shared attack) | opto K=2 | opto K=2 +dose | opto K=3 | opto K=3 +dose |
|---|---|---|---|---|---|---|---|---|---|---|
| matrix_d12_t200ms | -18 | 12.01 | 48 | 907 (GR 11.7) | 867 (GR 11.7) | 878 (GR 11.7) | 318 (GR 10.4) | 317 (GR 10.1) | 741 (GR 10.2) | 272 (GR 10.8) |
| matrix_d6_t20000ms | -24 | 7.25 | 2504 | 991 (GR 6.5) | 946 (GR 6.5) | 1085 (GR 6.5) | 751 (GR 6.5) | 886 (GR 6.5) | 1300 (GR 6.5) | 1038 (GR 6.5) |
| matrix_d12_t20000ms | -18 | 12.36 | 2572 | 907 (GR 11.7) | 867 (GR 11.7) | 878 (GR 11.7) | 482 (GR 11.7) | 1316 (GR 11.7) | 1072 (GR 11.7) | 1473 (GR 11.7) |
| matrix_d6_t200ms | -24 | 6.98 | 46 | 991 (GR 6.5) | 946 (GR 6.5) | 1085 (GR 6.5) | 407 (GR 5.9) | 240 (GR 5.7) | 977 (GR 5.7) | 235 (GR 6.1) |
| matrix_d6_t2000ms | -24 | 7.24 | 2133 | 991 (GR 6.5) | 946 (GR 6.5) | 1085 (GR 6.5) | 751 (GR 6.5) | 777 (GR 6.4) | 1299 (GR 6.5) | 694 (GR 6.5) |
| matrix_d12_t2000ms | -18 | 12.35 | 2202 | 907 (GR 11.7) | 867 (GR 11.7) | 878 (GR 11.7) | 482 (GR 11.7) | 1159 (GR 11.4) | 1071 (GR 11.7) | 979 (GR 11.6) |

## RMSE per segment group (dB), objective `rmse`

| variant | matrix | gap | train | step | random (held out) |
|---|---|---|---|---|---|
| single exponential | 0.964 | 0.957 | 0.817 | 0.964 | 1.012 |
| combined release-shape law | 0.919 | 0.929 | 0.819 | 0.951 | 1.063 |
| dual (fast/slow, shared attack) | 0.958 | 0.943 | 0.785 | 0.916 | 0.936 |
| opto K=2 | 0.870 | 0.930 | 0.657 | 0.866 | 0.793 |
| opto K=2 +dose | 0.822 | 0.680 | 0.915 | 0.827 | 0.833 |
| opto K=3 | 0.870 | 0.926 | 0.653 | 0.864 | 0.786 |
| opto K=3 +dose | 0.714 | 0.616 | 0.664 | 0.735 | 0.641 |

Burst train build-up (8 x 200 ms, end GR last - first, dB), objective `rmse`: measured 0.17 (analysis 0.17); predicted: single exponential 1.99; combined release-shape law 2.02; dual (fast/slow, shared attack) 1.68; opto K=2 1.70; opto K=2 +dose 0.38; opto K=3 1.69; opto K=3 +dose 0.55

## RMSE per segment group (dB), objective `logtime_t90`

| variant | matrix | gap | train | step | random (held out) |
|---|---|---|---|---|---|
| single exponential | 1.455 | 1.673 | 0.977 | 1.456 | 1.410 |
| combined release-shape law | 1.448 | 1.726 | 0.995 | 1.497 | 1.447 |
| dual (fast/slow, shared attack) | 1.384 | 1.260 | 0.591 | 1.041 | 1.192 |
| opto K=2 | 1.199 | 1.245 | 0.844 | 1.100 | 0.771 |
| opto K=2 +dose | 0.931 | 1.240 | 0.926 | 1.101 | 1.238 |
| opto K=3 | 1.067 | 1.106 | 0.586 | 0.923 | 0.822 |
| opto K=3 +dose | 0.962 | 1.346 | 0.966 | 1.182 | 1.327 |

Burst train build-up (8 x 200 ms, end GR last - first, dB), objective `logtime_t90`: measured 0.17 (analysis 0.17); predicted: single exponential 0.00; combined release-shape law 0.00; dual (fast/slow, shared attack) 0.00; opto K=2 0.52; opto K=2 +dose 0.50; opto K=3 0.67; opto K=3 +dose 0.34

## ssl_mono main-probe release bursts, predicted by its own fit

| burst ms | GR end meas | GR end pred | dominant tau meas ms | dominant tau pred ms | pred taus ms |
|---|---|---|---|---|---|
| 50 | 16.66 | 15.38 | 2530 | 940 | 940 |
| 200 | 16.55 | 15.38 | 36 | 708 | 708 |
| 1000 | 16.82 | 16.41 | 2915 | 1247 | 1247 |
| 2000 | 16.88 | 16.50 | 3358 | 1655 | 1655 |

## Main-probe validation (primary session, full probe)

| model | corr | GR RMSE dB | attack RMSE dB | release RMSE dB |
|---|---|---|---|---|
| original (dual, memoryless) | 0.979 | 0.50 | 0.33 | 1.32 |
| opto (opto K=3 +dose) | 0.990 | 0.53 | 1.45 | 1.51 |

