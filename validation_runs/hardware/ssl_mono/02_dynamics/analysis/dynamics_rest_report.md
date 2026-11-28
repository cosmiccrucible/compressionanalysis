> Rest-corrected analysis: g0 -7.589 -> -6.353 dB (the unit shows GR -1.237 dB at the end of 15 s tails after short bursts; see `write_rest_analysis`).

# Dynamics probe report

- sample rate 48000 Hz; alignment delay 12000 samples, polarity 1, confidence 0.953
- lock-in window: 1000 Hz 2.0 ms
- rested pilot gain g0: 1000 Hz -6.353 dB (spread 0.719)
- depth: unknown (fixed input levels, no --model)
- WARNING: initial rest gain drifts 0.72 dB (p95-p5); the unit may not have recovered from the level reference
- WARNING: no --model: input levels are fixed and the GR depth is unknown; the pilot margin below the threshold could not be verified

## Release vs burst duration (1 kHz matrix)

### input -24.0 dBFS

| duration s | end GR dB | attack t50/t90 ms | t50 ms | t90 ms | t99 ms | GR@1s dB | GR@1s frac | residual dB | flags | dominant taus |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.2 | 6.98 | 0.8/2.7 | 46.3 | 3285.4 | 9463.4 | 1.36 | 0.196 | -0.022 | MEMORY | 45 ms (5.07 dB), 3.33 s (1.54 dB) |
| 2 | 7.24 | 0.8/3.4 | 2132.9 | 9314.0 | n/a | 4.68 | 0.647 | 0.228 | INCOMPLETE | 45 ms (1.34 dB), 3.77 s (5.29 dB) |
| 20 | 7.25 | 0.8/3.6 | 2504.2 | 10061.6 | n/a | 5.03 | 0.694 | 0.263 | INCOMPLETE | 52 ms (0.79 dB), 4.00 s (5.72 dB) |

### input -18.0 dBFS

| duration s | end GR dB | attack t50/t90 ms | t50 ms | t90 ms | t99 ms | GR@1s dB | GR@1s frac | residual dB | flags | dominant taus |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.2 | 12.01 | 0.4/2.1 | 47.7 | 3992.3 | 11351.9 | 2.42 | 0.201 | 0.053 | MEMORY | 42 ms (8.96 dB), 3.62 s (2.86 dB) |
| 2 | 12.35 | 0.7/2.3 | 2202.2 | 9743.0 | n/a | 8.03 | 0.650 | 0.463 | INCOMPLETE MEMORY | 54 ms (1.97 dB), 4.17 s (9.41 dB) |
| 20 | 12.36 | 0.6/2.4 | 2572.4 | 10391.7 | 14997.2 | 8.61 | 0.697 | 0.519 | INCOMPLETE MEMORY | 36 ms (2.03 dB), 4.49 s (10.27 dB) |

## Gap test (memory after a hard burst)

Rested reference (matrix_d12_t200ms): peak 12.06 dB, t50 47.7 ms, t90 3992.3 ms.

| gap s | hard end GR | residual at probe | probe peak | probe t50 ms | probe t90 ms |
|---|---|---|---|---|---|
| 0.5 | 12.40 | 9.538 | 9.71 | 3263.5 | 10723.4 |
| 3.0 | 12.39 | 5.800 | 7.27 | 2320.4 | 9823.2 |

## Repeated-burst trains

| train | first peak | last peak | first pre | last pre | build-up dB (end GR last - first) | t50 ms (after train) |
|---|---|---|---|---|---|---|
| train_200ms | 7.08 | 7.22 | 0.409 | 4.816 | 0.17 | 1702.4 |

## Partial step

| cell | end GR of step A | end GR of step B | min GR in B | t50 ms | residual |
|---|---|---|---|---|---|
| step_down | 12.33 | 7.18 | 7.13 | 2545.3 | 0.278 |
| step_up | 7.18 | 12.37 | 8.15 | 2540.7 | 0.540 |

## Flags

- incomplete recovery (residual > 0.2 dB at tail end): matrix_d6_t20000ms, matrix_d12_t20000ms, matrix_d6_t2000ms, matrix_d12_t2000ms, gap_g500ms, gap_g3000ms, train_200ms, step_down, step_up, random
- reference burst not starting from 0 +- 0.2 dB: matrix_d12_t200ms, matrix_d12_t20000ms, matrix_d6_t200ms, matrix_d12_t2000ms
- main burst not starting from 0 +- 0.2 dB (reference burst + tail left GR): matrix_d6_t2000ms, matrix_d12_t2000ms
- GR higher after the burst end than just before it (still rising at the end, or overshoot; peak in the first 50 ms exceeds the GR at burst end by > 0.2 dB): matrix_d12_t20000ms (+0.44 dB), random (+0.31 dB)
