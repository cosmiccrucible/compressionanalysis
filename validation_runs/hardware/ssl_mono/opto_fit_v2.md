# Opto model v2: joint fit on the dynamics probe and the main probe

Primary session `ssl_mono`. Training data: the dynamics trace (347760 samples at 1 ms; random segment + tail held out: 34545) and the main-probe segments (steady carriers: static staircase, knee scan, 4 kHz attack and release bursts + tails, distortion steps: 189665 samples at 1 ms, 40 plateau / burst-end points). Held out: the dynamics random segment, the main-probe programme-noise segment (validated with the audio-rate model), sidechain tones / hysteresis sweeps / reference tone (reported, not fitted) and the cross session. The 8 s static steps fix the static curve; the main-probe GR is the carrier lock-in relative to the rested gain (see METHODOLOGY section 6).

Objective (value^2): log-time weighted dynamics MSE (weight 1/(time since level change + 50 ms)) + 1 x mean ln^2(t90 pred/meas) over the 8 matrix and gap cells + 1 x the same log-time weighted MSE over the main-probe segments (3 ms around segment starts excluded) + 1 x the mean square of the plateau / burst-end point errors (last 35 % of each static, knee and distortion step; GR 3..2 ms before the end of each attack and release burst). Search: random multistart in log space + Nelder-Mead, seeded with the v1 fit; stage 2 re-polishes each variant from the optima of the simpler nested variants. Budget: {'n_rand': 2500, 'n_starts': 8, 'nm_iter': 700}. Total run time 55.9 min.

## Variants (session 2, control rate; full-probe validation with the audio-rate UniversalCompressor)

| variant | params | objective | train RMSE dyn / main dB | held-out random dB | t90 mean/max abs ln | S2 corr | S2 GR RMSE | S2 attack | S2 release | S2 programme-noise RMSE / corr | S1 corr | S1 GR RMSE | S1 attack | S1 release | rank score | fit s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1: opto K=3 +dose (dynamics only) | 9 | - | 1.039 / 1.009 | 1.327 | 0.54 / 1.52 | 0.990 | 0.53 | 1.45 | 1.51 | 3.68 / 0.14 | - | - | - | - | 7.33 | - |
| opto K=3 +dose | 9 | 1.882 | 0.899 / 0.735 | 0.957 | 0.51 / 1.52 | 0.992 | 0.48 | 0.51 | 0.87 | 3.48 / 0.30 | - | - | - | - | 5.00 | 1507 |
| opto K=3 +dose +lvl | 10 | 1.881 | 0.899 / 0.734 | 0.957 | 0.50 / 1.52 | 0.992 | 0.48 | 0.48 | 0.87 | 3.57 / 0.29 | - | - | - | - | 4.17 | 1940 |
| opto K=3 +dose +hist | 10 | 1.881 | 0.900 / 0.734 | 0.959 | 0.50 / 1.52 | 0.992 | 0.48 | 0.47 | 0.87 | 3.71 / 0.28 | - | - | - | - | 4.50 | 2009 |
| opto K=3 +dose +lvl +hist | 11 | 1.881 | 0.899 / 0.734 | 0.957 | 0.50 / 1.52 | 0.992 | 0.48 | 0.47 | 0.87 | 3.67 / 0.29 | - | - | - | - | 3.67 | 2706 |
| opto K=3 +dose +creep | 10 | 1.758 | 0.837 / 0.739 | 0.892 | 0.47 / 1.52 | 0.991 | 0.65 | 0.61 | 0.82 | 3.77 / 0.29 | - | - | - | - | 4.17 | 1763 |
| opto K=3 +dose +lvl +hist +creep | 12 | 1.758 | 0.838 / 0.740 | 0.893 | 0.47 / 1.52 | 0.991 | 0.65 | 0.56 | 0.83 | 3.96 / 0.28 | - | - | - | - | 4.33 | 2978 |
| opto K=3 +dose +lvl +hist +histmid **(recommended)** | 11 | 1.881 | 0.899 / 0.733 | 0.957 | 0.50 / 1.52 | 0.992 | 0.48 | 0.58 | 0.87 | 3.78 / 0.29 | - | - | - | - | 2.83 | 2904 |

Original dual (memoryless) model, same checks:

| session | corr | GR RMSE dB | attack | release | programme-noise RMSE / corr |
|---|---|---|---|---|---|
| s2 | 0.979 | 0.50 | 0.33 | 1.32 | 3.74 / 0.34 |

## Parameters

- v1: opto K=3 +dose (dynamics only): attack_ms 1.006, tau_r1_ms 17.13, f2 0.183, tau_c2_ms 185.5, tau_r2_ms 2999, f3 0.02013, tau_c3_ms 2473, tau_r3_ms 4455, k_dose 99.76 (at bound: attack_ms at lower bound (1); tau_r2_ms at upper bound (3000); f3 at lower bound (0.02); k_dose at upper bound (100))
- opto K=3 +dose: attack_ms 1.008, tau_r1_ms 43.77, f2 0.3734, tau_c2_ms 1.001, tau_r2_ms 100, f3 0.04359, tau_c3_ms 1286, tau_r3_ms 4999, k_dose 99.8 (at bound: attack_ms at lower bound (1); tau_c2_ms at lower bound (1); tau_r2_ms at lower bound (100); k_dose at upper bound (100))
- opto K=3 +dose +lvl: attack_ms 1, tau_r1_ms 43.38, f2 0.3734, tau_c2_ms 1.001, tau_r2_ms 100, f3 0.04478, tau_c3_ms 1268, tau_r3_ms 5005, k_dose 100, k_lvl 30 (at bound: attack_ms at lower bound (1); tau_c2_ms at lower bound (1); tau_r2_ms at lower bound (100); k_dose at upper bound (100); k_lvl at upper bound (30))
- opto K=3 +dose +hist: attack_ms 6.26, tau_r1_ms 43.58, f2 0.3743, tau_c2_ms 1, tau_r2_ms 100, f3 0.04473, tau_c3_ms 1277, tau_r3_ms 4997, k_dose 99.81, k_hist 49.96 (at bound: tau_c2_ms at lower bound (1); tau_r2_ms at lower bound (100); k_dose at upper bound (100); k_hist at upper bound (50))
- opto K=3 +dose +lvl +hist: attack_ms 22.99, tau_r1_ms 43.43, f2 0.3737, tau_c2_ms 1.001, tau_r2_ms 100, f3 0.0446, tau_c3_ms 1268, tau_r3_ms 5006, k_dose 100, k_lvl 30, k_hist 49.99 (at bound: tau_c2_ms at lower bound (1); tau_r2_ms at lower bound (100); k_dose at upper bound (100); k_lvl at upper bound (30); k_hist at upper bound (50))
- opto K=3 +dose +creep: attack_ms 1, tau_r1_ms 21.53, f2 0.4103, tau_c2_ms 1.107, tau_r2_ms 100, f3 0.0956, tau_c3_ms 1021, tau_r3_ms 5387, k_dose 99.91, c_creep 0.5409 (at bound: attack_ms at lower bound (1); tau_r2_ms at lower bound (100); k_dose at upper bound (100))
- opto K=3 +dose +lvl +hist +creep: attack_ms 28.38, tau_r1_ms 21.48, f2 0.41, tau_c2_ms 1.173, tau_r2_ms 100, f3 0.09532, tau_c3_ms 1025, tau_r3_ms 5398, k_dose 99.81, k_lvl 27.87, k_hist 49.63, c_creep 0.5435 (at bound: tau_r2_ms at lower bound (100); k_dose at upper bound (100); k_lvl at upper bound (30); k_hist at upper bound (50))
- opto K=3 +dose +lvl +hist +histmid: attack_ms 21.58, tau_r1_ms 43.45, f2 0.3739, tau_c2_ms 6.079, tau_r2_ms 100, f3 0.04507, tau_c3_ms 1263, tau_r3_ms 5011, k_dose 99.88, k_lvl 28.68, k_hist 49 (at bound: tau_r2_ms at lower bound (100); k_dose at upper bound (100); k_lvl at upper bound (30); k_hist at upper bound (50))

**Recommended: opto K=3 +dose +lvl +hist +histmid.** Rule: a variant is eligible when it keeps the release-memory accuracy of the v1 fit (mean / max abs ln t90 error <= 0.2 / 0.4 and held-out random RMSE no worse than v1's); among the eligible variants (none) the lowest mean rank over held-out random RMSE, t90 error, full-probe GR / attack / release RMSE of both sessions and the train build-up error wins (ties -> fewer parameters). The rank score column ranks all variants together.

## t90 (ms) after the burst, matrix cells (predicted, with predicted end GR)

| cell | level dBFS | end GR meas | t90 meas | v1: opto K=3 +dose (dynamics only) | opto K=3 +dose | opto K=3 +dose +lvl | opto K=3 +dose +hist | opto K=3 +dose +lvl +hist | opto K=3 +dose +creep | opto K=3 +dose +lvl +hist +creep | opto K=3 +dose +lvl +hist +histmid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| matrix_d12_t200ms | -18 | 12.01 | 3992 | 4343 (GR 10.8) | 2766 (GR 11.3) | 2773 (GR 11.3) | 2768 (GR 11.3) | 2775 (GR 11.3) | 3027 (GR 11.0) | 3017 (GR 11.0) | 2781 (GR 11.3) |
| matrix_d6_t20000ms | -24 | 7.25 | 10062 | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.9) | - (GR 6.9) | - (GR 6.5) |
| matrix_d12_t20000ms | -18 | 12.36 | 10392 | 5709 (GR 11.7) | 7629 (GR 11.7) | 7617 (GR 11.7) | 7620 (GR 11.7) | 7620 (GR 11.7) | 8222 (GR 12.3) | 8227 (GR 12.3) | 7625 (GR 11.7) |
| matrix_d6_t200ms | -24 | 6.98 | 3285 | - (GR 6.1) | - (GR 6.3) | - (GR 6.3) | - (GR 6.3) | - (GR 6.3) | - (GR 6.2) | - (GR 6.2) | - (GR 6.3) |
| matrix_d6_t2000ms | -24 | 7.24 | 9314 | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.8) | - (GR 6.8) | - (GR 6.5) |
| matrix_d12_t2000ms | -18 | 12.35 | 9743 | 5209 (GR 11.6) | 6814 (GR 11.6) | 6821 (GR 11.6) | 6815 (GR 11.6) | 6824 (GR 11.6) | 7703 (GR 12.1) | 7702 (GR 12.1) | 6834 (GR 11.6) |

## Gap test t90 (ms): -24 dBFS 0.2 s probe after a 5 s hard burst (rested: 187 ms)

| cell | level dBFS | end GR meas | t90 meas | v1: opto K=3 +dose (dynamics only) | opto K=3 +dose | opto K=3 +dose +lvl | opto K=3 +dose +hist | opto K=3 +dose +lvl +hist | opto K=3 +dose +creep | opto K=3 +dose +lvl +hist +creep | opto K=3 +dose +lvl +hist +histmid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gap_g500ms | -24 | 9.23 | 10723 | 8719 (GR 8.8) | 8876 (GR 9.0) | 8888 (GR 9.0) | 8890 (GR 9.0) | 8890 (GR 9.0) | 13122 (GR 9.4) | 13143 (GR 9.4) | 8905 (GR 9.0) |
| gap_g3000ms | -24 | 7.22 | 9823 | - (GR 6.4) | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.5) | - (GR 6.9) | - (GR 6.9) | - (GR 6.5) |

## Burst train build-up (8 x 200 ms, end GR last - first, dB) and dynamics RMSE per group

measured 0.17 (analysis 0.17)

| variant | build-up pred | matrix | gap | train | step | random (held out) |
|---|---|---|---|---|---|---|
| v1: opto K=3 +dose (dynamics only) | 0.34 | 0.962 | 1.346 | 0.966 | 1.182 | 1.327 |
| opto K=3 +dose | 0.11 | 0.889 | 1.036 | 0.829 | 0.893 | 0.957 |
| opto K=3 +dose +lvl | 0.11 | 0.889 | 1.039 | 0.829 | 0.896 | 0.957 |
| opto K=3 +dose +hist | 0.11 | 0.889 | 1.040 | 0.830 | 0.896 | 0.959 |
| opto K=3 +dose +lvl +hist | 0.11 | 0.889 | 1.039 | 0.828 | 0.896 | 0.957 |
| opto K=3 +dose +creep | 0.40 | 0.814 | 0.959 | 0.782 | 0.875 | 0.892 |
| opto K=3 +dose +lvl +hist +creep | 0.40 | 0.814 | 0.959 | 0.783 | 0.875 | 0.893 |
| opto K=3 +dose +lvl +hist +histmid | 0.11 | 0.889 | 1.039 | 0.828 | 0.896 | 0.957 |

## Main-probe segments, session 2, control rate: RMSE per group (dB) and plateau / burst-end point errors

| variant | static | knee | dist | attack | rel burst | rel tail | plateau RMSE | static pts | knee pts | dist pts | attack ends | rel-burst ends | sc tones (diag) | hyst sweeps (diag) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original dual | 0.69 | 0.39 | 0.49 | 0.05 | 0.12 | 1.41 | 0.45 | 0.62 | 0.40 | 0.43 | 0.11 | 0.13 | 1.11 | 2.45 |
| v1: opto K=3 +dose (dynamics only) | 0.87 | 0.49 | 0.86 | 1.23 | 0.90 | 1.42 | 0.74 | 0.64 | 0.44 | 0.61 | 1.27 | 0.81 | 1.50 | 2.73 |
| opto K=3 +dose | 0.75 | 0.44 | 0.53 | 0.45 | 0.42 | 0.84 | 0.51 | 0.64 | 0.43 | 0.45 | 0.42 | 0.37 | 1.22 | 2.46 |
| opto K=3 +dose +lvl | 0.75 | 0.44 | 0.53 | 0.46 | 0.43 | 0.84 | 0.51 | 0.64 | 0.43 | 0.46 | 0.42 | 0.38 | 1.23 | 2.46 |
| opto K=3 +dose +hist | 0.75 | 0.44 | 0.53 | 0.46 | 0.43 | 0.83 | 0.51 | 0.64 | 0.43 | 0.46 | 0.42 | 0.38 | 1.23 | 2.46 |
| opto K=3 +dose +lvl +hist | 0.75 | 0.44 | 0.53 | 0.46 | 0.43 | 0.84 | 0.51 | 0.64 | 0.43 | 0.46 | 0.42 | 0.38 | 1.23 | 2.46 |
| opto K=3 +dose +creep | 0.80 | 0.31 | 0.45 | 0.53 | 0.53 | 0.75 | 0.52 | 0.73 | 0.32 | 0.24 | 0.40 | 0.45 | 0.99 | 2.54 |
| opto K=3 +dose +lvl +hist +creep | 0.80 | 0.31 | 0.45 | 0.53 | 0.52 | 0.75 | 0.52 | 0.73 | 0.33 | 0.24 | 0.39 | 0.45 | 0.99 | 2.54 |
| opto K=3 +dose +lvl +hist +histmid | 0.75 | 0.44 | 0.53 | 0.46 | 0.43 | 0.84 | 0.51 | 0.64 | 0.43 | 0.46 | 0.41 | 0.38 | 1.23 | 2.46 |

(sc tones are not in the objective: the model's sidechain filter has no high-frequency emphasis, the measured GR at 2.5 / 10 kHz is 1 / 3.5 dB above the 1 kHz static curve; the 4 kHz bursts carry a similar static offset of about 1.4 dB, the same for every variant and for the dual model.)

## Attack bursts (4 kHz, -12 dBFS RMS), session 2: 10-90 % rise time (ms, 1 ms grid) and GR at the end (dB), control rate

| burst ms | meas rise | meas end GR | analysis (Hilbert) attack ms / final GR | v1: opto K=3 +dose (dynamics only) rise / end | opto K=3 +dose rise / end | opto K=3 +dose +lvl rise / end | opto K=3 +dose +hist rise / end | opto K=3 +dose +lvl +hist rise / end | opto K=3 +dose +creep rise / end | opto K=3 +dose +lvl +hist +creep rise / end | opto K=3 +dose +lvl +hist +histmid rise / end |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 2 | 16.1 | 0.4 / 16.4 | 0 / 15.3 | 1 / 15.8 | 1 / 15.8 | 1 / 15.8 | 1 / 15.8 | 1 / 16.1 | 1 / 16.1 | 0 / 16.0 |
| 20 | 2 | 16.6 | 0.3 / 16.7 | 1 / 14.9 | 1 / 16.2 | 1 / 16.2 | 1 / 16.2 | 1 / 16.2 | 1 / 16.3 | 1 / 16.3 | 0 / 16.2 |
| 50 | 2 | 16.5 | 0.4 / 16.6 | 2 / 14.8 | 1 / 16.1 | 1 / 16.1 | 1 / 16.1 | 1 / 16.1 | 1 / 16.1 | 1 / 16.1 | 0 / 16.1 |
| 100 | 2 | 16.6 | 0.4 / 16.7 | 2 / 15.1 | 1 / 16.1 | 1 / 16.1 | 1 / 16.1 | 1 / 16.1 | 2 / 16.0 | 1 / 16.0 | 0 / 16.1 |
| 250 | 2 | 16.6 | 0.5 / 16.7 | 4 / 15.8 | 1 / 16.2 | 1 / 16.1 | 1 / 16.1 | 1 / 16.1 | 2 / 16.1 | 1 / 16.1 | 0 / 16.1 |
| 500 | 2 | 16.7 | 0.4 / 16.8 | 3 / 16.3 | 1 / 16.2 | 1 / 16.2 | 1 / 16.2 | 1 / 16.2 | 2 / 16.5 | 2 / 16.5 | 0 / 16.2 |

## Release bursts, session 2: dominant tau (ms) as the analysis measures it, audio-rate model

| burst ms | GR end meas | tau meas | original | v1: opto K=3 +dose (dynamics only) | opto K=3 +dose | opto K=3 +dose +lvl | opto K=3 +dose +hist | opto K=3 +dose +lvl +hist | opto K=3 +dose +creep | opto K=3 +dose +lvl +hist +creep | opto K=3 +dose +lvl +hist +histmid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 50 | 16.66 | 2530 | 2196 (GR 16.6) | 940 (GR 15.4) | 2196 (GR 16.2) | 2196 (GR 16.2) | 2196 (GR 16.2) | 2196 (GR 16.2) | 1906 (GR 16.2) | 1906 (GR 16.2) | 2196 (GR 16.2) |
| 200 | 16.55 | 36 | 2196 (GR 16.6) | 708 (GR 15.4) | 1436 (GR 16.1) | 1436 (GR 16.1) | 1436 (GR 16.1) | 1436 (GR 16.1) | 1247 (GR 15.7) | 1247 (GR 15.7) | 1436 (GR 16.1) |
| 1000 | 16.82 | 2915 | 2196 (GR 16.6) | 1247 (GR 16.4) | 2530 (GR 16.3) | 2530 (GR 16.3) | 2530 (GR 16.3) | 2530 (GR 16.3) | 2530 (GR 16.7) | 2530 (GR 16.7) | 2530 (GR 16.3) |
| 2000 | 16.88 | 3358 | 2196 (GR 16.6) | 1655 (GR 16.5) | 3358 (GR 16.5) | 3358 (GR 16.5) | 3358 (GR 16.5) | 3358 (GR 16.5) | 2915 (GR 17.2) | 2915 (GR 17.2) | 3358 (GR 16.5) |

## Session 2 full-probe validation 'GR RMSE': which segments carry the error

Model GR minus measured GR (dB) at the end (last 35 %) of every static, knee, sidechain-tone and distortion step (the `_validate_model` measurement: RMS ratio of the recorded and the input signal against the audio-rate model's mean GR).

| group | n | original (dual, memoryless) RMSE / mean | v1: opto K=3 +dose (dynamics only) RMSE / mean | opto K=3 +dose +lvl +hist +histmid RMSE / mean |
|---|---|---|---|---|
| static steps (8 s) | 14 | 0.59 / +0.19 | 0.62 / +0.17 | 0.63 / +0.20 |
| knee steps (2 s) | 11 | 0.30 / +0.05 | 0.31 / -0.00 | 0.30 / +0.01 |
| sidechain tones (0.75 s) | 5 | 0.69 / -0.22 | 0.72 / -0.47 | 0.54 / -0.35 |
| distortion steps (0.75 s) | 5 | 0.30 / -0.13 | 0.41 / -0.30 | 0.21 / -0.09 |
| all | 35 | 0.50 / +0.04 | 0.53 / -0.04 | 0.48 / +0.02 |

Largest errors of the recommended model (id, level dBFS, freq Hz, duration s, ref, model, error):

- static_step_029: -40.0, 1000.0, 8.0, ref -0.43, model 0.78, error +1.21
- static_step_005: -48.0, 1000.0, 8.0, ref 1.29, model 0.12, error -1.17
- sc_tone_097: -9.0, 10000.0, 0.75, ref 19.60, model 18.45, error -1.15
- static_step_007: -40.0, 1000.0, 8.0, ref -0.35, model 0.77, error +1.12
- knee_step_033: -32.0, 1000.0, 2.0, ref 0.02, model 0.96, error +0.94
- static_step_009: -32.0, 1000.0, 8.0, ref 0.10, model 0.97, error +0.88
- static_step_031: -48.0, 1000.0, 8.0, ref -0.60, model 0.01, error +0.61
- static_step_027: -32.0, 1000.0, 8.0, ref 0.61, model 1.02, error +0.41

## Control rate vs audio rate (recommended model)

- dynamics probe, whole trace: RMS 0.0672 dB, max 1.624 dB over 382305 samples
- main probe (sine blocks: static / knee steps, 4 kHz bursts and tails, tones, distortion steps; each block from rest, 3 ms around segment starts excluded), `simulate_dynamics` with per-carrier detector offsets vs UniversalCompressor: RMS 0.1210 dB, max 14.541 dB over 247041 samples; the per-segment closed form used by the fit (no detector release): RMS 0.177 dB, max 14.22 dB (the difference sits in the 5-15 ms after downward level steps)

