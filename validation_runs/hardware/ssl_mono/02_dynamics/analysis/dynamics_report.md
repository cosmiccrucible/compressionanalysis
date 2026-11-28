# Dynamics probe report

- sample rate 48000 Hz; alignment delay 12000 samples, polarity 1, confidence 0.953
- lock-in window: 1000 Hz 2.0 ms
- rested pilot gain g0: 1000 Hz -7.589 dB (spread 0.719)
- depth: unknown (fixed input levels, no --model)
- WARNING: initial rest gain drifts 0.72 dB (p95-p5); the unit may not have recovered from the level reference
- WARNING: no --model: input levels are fixed and the GR depth is unknown; the pilot margin below the threshold could not be verified

## Release vs burst duration (1 kHz matrix)

### input -24.0 dBFS

| duration s | end GR dB | attack t50/t90 ms | t50 ms | t90 ms | t99 ms | GR@1s dB | GR@1s frac | residual dB | flags | dominant taus |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.2 | 5.74 | 1.2/2.9 | 33.8 | 157.9 | 1023.3 | 0.13 | 0.022 | -1.259 | MEMORY | 44 ms (4.98 dB), 541 ms (0.60 dB) |
| 2 | 6.00 | 1.2/4.1 | 1412.3 | 5392.3 | 6932.7 | 3.45 | 0.574 | -1.009 | MEMORY | 40 ms (1.29 dB), 2.94 s (4.73 dB) |
| 20 | 6.01 | 1.2/4.2 | 1781.8 | 5781.8 | 7465.6 | 3.80 | 0.631 | -0.974 | MEMORY | 48 ms (0.70 dB), 3.10 s (5.12 dB) |

### input -18.0 dBFS

| duration s | end GR dB | attack t50/t90 ms | t50 ms | t90 ms | t99 ms | GR@1s dB | GR@1s frac | residual dB | flags | dominant taus |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.2 | 10.77 | 0.8/2.2 | 39.8 | 1132.0 | 3455.9 | 1.18 | 0.110 | -1.183 | MEMORY | 41 ms (8.84 dB), 1.54 s (2.06 dB) |
| 2 | 11.11 | 0.8/2.6 | 1762.7 | 6802.8 | 9402.1 | 6.79 | 0.611 | -0.773 | MEMORY | 48 ms (1.85 dB), 3.57 s (8.93 dB) |
| 20 | 11.12 | 0.8/2.7 | 2114.8 | 7332.2 | 9993.5 | 7.38 | 0.663 | -0.717 | MEMORY | 30 ms (1.83 dB), 3.70 s (9.62 dB) |

## Gap test (memory after a hard burst)

Rested reference (matrix_d12_t200ms): peak 10.82 dB, t50 39.8 ms, t90 1132.0 ms.

| gap s | hard end GR | residual at probe | probe peak | probe t50 ms | probe t90 ms |
|---|---|---|---|---|---|
| 0.5 | 11.17 | 8.301 | 8.47 | 2605.5 | 7162.8 |
| 3.0 | 11.16 | 4.564 | 6.03 | 1561.3 | 5523.4 |

## Repeated-burst trains

| train | first peak | last peak | first pre | last pre | build-up dB (end GR last - first) | t50 ms (after train) |
|---|---|---|---|---|---|---|
| train_200ms | 5.84 | 5.98 | -0.827 | 3.580 | 0.17 | 982.3 |

## Partial step

| cell | end GR of step A | end GR of step B | min GR in B | t50 ms | residual |
|---|---|---|---|---|---|
| step_down | 11.09 | 5.94 | 5.90 | 1803.8 | -0.959 |
| step_up | 5.94 | 11.13 | 6.91 | 2081.2 | -0.696 |

## Flags

- incomplete recovery (residual > 0.2 dB at tail end): random
- reference burst not starting from 0 +- 0.2 dB: matrix_d12_t200ms, matrix_d6_t20000ms, matrix_d12_t20000ms, matrix_d6_t200ms, matrix_d6_t2000ms, matrix_d12_t2000ms
- main burst not starting from 0 +- 0.2 dB (reference burst + tail left GR): matrix_d12_t200ms, matrix_d6_t20000ms, matrix_d12_t20000ms, matrix_d6_t200ms, matrix_d6_t2000ms, matrix_d12_t2000ms
- GR higher after the burst end than just before it (still rising at the end, or overshoot; peak in the first 50 ms exceeds the GR at burst end by > 0.2 dB): matrix_d12_t20000ms (+0.44 dB), random (+0.31 dB)
