# Dynamics probe report

- sample rate 48000 Hz; alignment delay 12000 samples, polarity 1, confidence 0.9488
- lock-in window: 1000 Hz 2.0 ms
- rested pilot gain g0: 1000 Hz -0.038 dB (spread 0.099)
- depth: unknown (fixed input levels, no --model)
- WARNING: no --model: input levels are fixed and the GR depth is unknown; the pilot margin below the threshold could not be verified

## Release vs burst duration (1 kHz matrix)

### input -24.0 dBFS

| duration s | end GR dB | attack t50/t90 ms | t50 ms | t90 ms | t99 ms | GR@1s dB | GR@1s frac | residual dB | flags | dominant taus |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.2 | 1.46 | 112.2/176.3 | 26.3 | 186.9 | n/a | 0.03 | 0.021 | -0.056 |  | 46 ms (0.80 dB), 400 ms (0.35 dB) |
| 2 | 2.76 | 207.3/1008.8 | 74.5 | 560.0 | 1498.5 | 0.18 | 0.065 | -0.057 |  | 7 ms (0.29 dB), 34 ms (0.77 dB), 150 ms (1.17 dB), 826 ms (0.63 dB) |
| 20 | 3.19 | 240.8/2739.4 | 127.2 | 1249.5 | 3446.7 | 0.48 | 0.151 | -0.039 |  | 70 ms (1.06 dB), 394 ms (1.25 dB), 2.04 s (0.63 dB) |

### input -18.0 dBFS

| duration s | end GR dB | attack t50/t90 ms | t50 ms | t90 ms | t99 ms | GR@1s dB | GR@1s frac | residual dB | flags | dominant taus |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.2 | 6.14 | 25.2/100.2 | 27.2 | 274.2 | 1304.9 | 0.18 | 0.030 | -0.046 |  | 5 ms (1.37 dB), 41 ms (2.74 dB), 191 ms (1.39 dB), 978 ms (0.42 dB) |
| 2 | 7.18 | 34.1/399.7 | 63.4 | 667.4 | 2668.9 | 0.49 | 0.068 | -0.047 |  | 5 ms (1.00 dB), 33 ms (1.83 dB), 81 ms (1.31 dB), 253 ms (2.20 dB) |
| 20 | 7.71 | 36.8/950.2 | 116.1 | 1516.3 | 5137.3 | 1.19 | 0.155 | -0.012 |  | 48 ms (1.74 dB), 192 ms (2.26 dB), 688 ms (1.65 dB), 2.61 s (1.16 dB) |

## Gap test (memory after a hard burst)

Rested reference (matrix_d12_t200ms): peak 6.22 dB, t50 27.2 ms, t90 274.2 ms.

| gap s | hard end GR | residual at probe | probe peak | probe t50 ms | probe t90 ms |
|---|---|---|---|---|---|
| 0.5 | 7.47 | 1.679 | 3.25 | 186.7 | 1645.5 |
| 3.0 | 7.52 | 0.453 | 2.37 | 90.2 | 1226.7 |

## Repeated-burst trains

| train | first peak | last peak | first pre | last pre | build-up dB (end GR last - first) | t50 ms (after train) |
|---|---|---|---|---|---|---|
| train_200ms | 1.61 | 2.65 | 0.138 | 0.672 | 1.04 | 71.9 |

## Partial step

| cell | end GR of step A | end GR of step B | min GR in B | t50 ms | residual |
|---|---|---|---|---|---|
| step_down | 7.40 | 3.18 | 3.09 | 130.9 | -0.032 |
| step_up | 3.00 | 7.55 | 3.07 | 96.3 | -0.025 |

## Flags

- incomplete recovery (residual > 0.2 dB at tail end): none
- reference burst not starting from 0 +- 0.2 dB: none
- main burst not starting from 0 +- 0.2 dB (reference burst + tail left GR): none
- GR higher after the burst end than just before it (still rising at the end, or overshoot; peak in the first 50 ms exceeds the GR at burst end by > 0.2 dB): matrix_d12_t200ms (+0.30 dB), matrix_d12_t20000ms (+0.41 dB)
