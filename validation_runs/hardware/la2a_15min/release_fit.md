# Release shape fit

Input model: release_mode `dual`, release_ms 250.5, release_lin_db_s 0.00, hold_ms 0.0.
Tails: 3 (matrix cells >= 0.2 s, gap probe bursts, release steps); hold fitted; control grid 1 ms; law discretised at 48000 Hz.

Law: `dGR/dt = -(r_lin + (GR - target) / tau)`; exponential: r_lin = 0; linear: tau = 1e6 ms.

## Fits

| form | release_ms | release_lin_db_s | hold_ms | RMSE dB | flags |
|---|---|---|---|---|---|
| combined | 264.6 | 0.00 | 0.0 | 0.157 | release_lin_db_s at 0 (exponential limit) |
| exponential | 264.6 | 0.00 | 0.0 | 0.157 | - |
| linear | 1000000.0 | 3.37 | 0.0 | 0.226 | - |

## RMSE per depth (matrix cells, dB)

| form | 12 dB | gap | step |
|---|---|---|---|
| combined | 0.171 | - | 0.125 |
| exponential | 0.171 | - | 0.125 |
| linear | 0.232 | - | 0.213 |

## t50 / t90 per depth (ms; measured vs predicted, median over matrix cells)

| depth | end GR dB | t50 meas | t50 combined | t50 exponential | t50 linear | t90 meas | t90 combined | t90 exponential | t90 linear |
|---|---|---|---|---|---|---|---|---|---|
| 12 | 1.49 | 71 | 183 | 183 | 221 | 935 | 609 | 609 | 398 |

## Best 2-parameter fit per depth (hold as in the combined fit)

| depth | release_ms | release_lin_db_s | RMSE dB |
|---|---|---|---|
| 12 | 258.9 | 0.00 | 0.171 |

No systematic depth trend flagged (criterion: one depth > 0.5 dB RMSE while all others < 0.2 dB).
- Flag (combined): release_lin_db_s at 0 (exponential limit)
