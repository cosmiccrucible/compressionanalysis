# Dynamics probe report

- sample rate 48000 Hz; alignment delay 12000 samples, polarity 1, confidence 0.9793
- lock-in window: 1000 Hz 2.0 ms
- rested pilot gain g0: 1000 Hz -1.606 dB (spread 0.089)
- depth: unknown (fixed input levels, no --model)
- WARNING: no --model: input levels are fixed and the GR depth is unknown; the pilot margin below the threshold could not be verified

## Release vs burst duration (1 kHz matrix)

### input -24.0 dBFS

| duration s | end GR dB | attack t50/t90 ms | t50 ms | t90 ms | t99 ms | GR@1s dB | GR@1s frac | residual dB | flags | dominant taus |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.2 | -0.03 | n/a/n/a | n/a | n/a | n/a | -0.02 | n/a | -0.023 |  | 5 ms (0.12 dB) |
| 2 | -0.03 | n/a/n/a | n/a | n/a | n/a | -0.04 | n/a | -0.027 |  | 5 ms (0.27 dB) |
| 20 | -0.04 | n/a/n/a | n/a | n/a | n/a | -0.03 | n/a | -0.028 |  | 5 ms (0.07 dB) |

### input -18.0 dBFS

| duration s | end GR dB | attack t50/t90 ms | t50 ms | t90 ms | t99 ms | GR@1s dB | GR@1s frac | residual dB | flags | dominant taus |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.2 | 0.11 | n/a/n/a | 0.0 | n/a | n/a | -0.01 | -0.062 | -0.022 |  | 552 ms (0.05 dB) |
| 2 | 1.24 | 755.8/1518.5 | 1.2 | 530.4 | n/a | 0.08 | 0.069 | -0.023 |  | 5 ms (0.64 dB), 119 ms (0.64 dB), 690 ms (0.38 dB) |
| 20 | 1.74 | 1125.9/7026.4 | 140.8 | 1340.0 | n/a | 0.30 | 0.169 | -0.009 |  | 100 ms (0.70 dB), 508 ms (0.58 dB), 2.23 s (0.34 dB) |

## Gap test (memory after a hard burst)

Rested reference (matrix_d12_t200ms): peak 0.21 dB, t50 0.0 ms, t90 n/a ms.

| gap s | hard end GR | residual at probe | probe peak | probe t50 ms | probe t90 ms |
|---|---|---|---|---|---|
| 0.5 | 1.55 | 0.450 | 0.52 | 0.2 | 0.8 |
| 3.0 | 1.57 | 0.102 | 0.22 | n/a | n/a |

## Repeated-burst trains

| train | first peak | last peak | first pre | last pre | build-up dB (end GR last - first) | t50 ms (after train) |
|---|---|---|---|---|---|---|
| train_200ms | 0.11 | 0.14 | -0.154 | 0.019 | 0.02 | n/a |

## Partial step

| cell | end GR of step A | end GR of step B | min GR in B | t50 ms | residual |
|---|---|---|---|---|---|
| step_down | 1.45 | -0.01 | -0.11 | n/a | -0.022 |
| step_up | -0.06 | 1.56 | -0.09 | 110.5 | -0.014 |

## Flags

- incomplete recovery (residual > 0.2 dB at tail end): none
- reference burst not starting from 0 +- 0.2 dB: none
- main burst not starting from 0 +- 0.2 dB (reference burst + tail left GR): matrix_d12_t200ms, matrix_d12_t20000ms, matrix_d6_t2000ms
- GR higher after the burst end than just before it (still rising at the end, or overshoot; peak in the first 50 ms exceeds the GR at burst end by > 0.2 dB): matrix_d6_t20000ms (+0.20 dB), matrix_d6_t200ms (+0.22 dB), gap_g500ms (+0.20 dB), gap_g3000ms (+0.30 dB)
