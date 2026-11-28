# Release shape fit

Input model: release_mode `dual`, release_ms 302.9, release_lin_db_s 0.00, hold_ms 0.0.
Tails: 9 (matrix cells >= 0.2 s, gap probe bursts, release steps); hold fitted; control grid 1 ms; law discretised at 48000 Hz.

Law: `dGR/dt = -(r_lin + (GR - target) / tau)`; exponential: r_lin = 0; linear: tau = 1e6 ms.

## Fits

| form | release_ms | release_lin_db_s | hold_ms | RMSE dB | flags |
|---|---|---|---|---|---|
| combined | 123.1 | 0.00 | 0.0 | 0.462 | release_lin_db_s at 0 (exponential limit) |
| exponential | 123.1 | 0.00 | 0.0 | 0.462 | - |
| linear | 1000000.0 | 31.90 | 0.0 | 0.565 | - |

## RMSE per depth (matrix cells, dB)

| form | 6 dB | 12 dB | gap | step |
|---|---|---|---|---|
| combined | 0.310 | 0.596 | 0.426 | 0.450 |
| exponential | 0.310 | 0.596 | 0.426 | 0.450 |
| linear | 0.447 | 0.712 | 0.537 | 0.417 |

## t50 / t90 per depth (ms; measured vs predicted, median over matrix cells)

| depth | end GR dB | t50 meas | t50 combined | t50 exponential | t50 linear | t90 meas | t90 combined | t90 exponential | t90 linear |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 2.76 | 74 | 85 | 85 | 43 | 560 | 283 | 283 | 78 |
| 12 | 7.18 | 63 | 85 | 85 | 113 | 667 | 283 | 283 | 203 |

## Best 2-parameter fit per depth (hold as in the combined fit)

| depth | release_ms | release_lin_db_s | RMSE dB |
|---|---|---|---|
| 6 | 154.0 | 0.00 | 0.302 |
| 12 | 128.8 | 0.00 | 0.595 |

No systematic depth trend flagged (criterion: one depth > 0.5 dB RMSE while all others < 0.2 dB).
- Flag (combined): release_lin_db_s at 0 (exponential limit)
