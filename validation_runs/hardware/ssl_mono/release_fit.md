# Release shape fit

Input model: release_mode `dual`, release_ms 2722.4, release_lin_db_s 0.00, hold_ms 0.0.
Tails: 9 (matrix cells >= 0.2 s, gap probe bursts, release steps); hold fitted; control grid 1 ms; law discretised at 48000 Hz.

Law: `dGR/dt = -(r_lin + (GR - target) / tau)`; exponential: r_lin = 0; linear: tau = 1e6 ms.

## Fits

| form | release_ms | release_lin_db_s | hold_ms | RMSE dB | flags |
|---|---|---|---|---|---|
| combined | 1183.1 | 0.00 | 0.0 | 2.078 | release_lin_db_s at 0 (exponential limit) |
| exponential | 1183.1 | 0.00 | 0.0 | 2.078 | - |
| linear | 1000000.0 | 5.55 | 0.0 | 2.329 | - |

## RMSE per depth (matrix cells, dB)

| form | 6 dB | 12 dB | gap | step |
|---|---|---|---|---|
| combined | 2.100 | 2.520 | 1.646 | 1.079 |
| exponential | 2.100 | 2.520 | 1.646 | 1.079 |
| linear | 2.074 | 2.891 | 2.260 | 0.792 |

## t50 / t90 per depth (ms; measured vs predicted, median over matrix cells)

| depth | end GR dB | t50 meas | t50 combined | t50 exponential | t50 linear | t90 meas | t90 combined | t90 exponential | t90 linear |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 6.00 | 1412 | 820 | 820 | 540 | 5392 | 2724 | 2724 | 973 |
| 12 | 11.11 | 1763 | 820 | 820 | 1000 | 6803 | 2724 | 2724 | 1800 |

## Best 2-parameter fit per depth (hold as in the combined fit)

| depth | release_ms | release_lin_db_s | RMSE dB |
|---|---|---|---|
| 6 | 195.0 | 0.00 | 1.758 |
| 12 | 1212.0 | 0.00 | 2.519 |

No systematic depth trend flagged (criterion: one depth > 0.5 dB RMSE while all others < 0.2 dB).
- Flag (combined): release_lin_db_s at 0 (exponential limit)
