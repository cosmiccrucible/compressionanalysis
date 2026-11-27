# Dynamics probe captures of the validation plugins (2026-11-28)

First real captures with the dynamics probe (`complens probe-dynamics`, full,
21.8 min, pilot -55 dBFS, depths targeted from each capture's fitted
`validation_runs/<id>/analysis/model.json`). Rendered with pedalboard 0.9.26
through the same plugin settings as `validation/run_vst_validation.py`;
analysed with `complens analyze-dynamics`. Script:
`D:\Coding\NAMHISEModule\scratch\dyn_vst\run_dyn_vst.py`; WAVs and full
reports stay in `scratch\dyn_vst\<id>\` (not committed).

| Capture | Plugin / setting |
|---|---|
| bus_auto | BUSTERse, release Auto, 4:1, attack 10 |
| bus_fast | BUSTERse, release 0.1 s, 4:1, attack 10 |
| lala_heavy | LALA, peak reduction 60 (medium only reaches 7 dB GR; 18 dB clamps at 14.8 dB) |

All captures: no incomplete recovery, no memory or pre-burst flags, alignment
confidence 0.92-0.99.

## 1. No duration memory in any of the three plugins

For every depth, end GR, t50, t90 and the GR 1 s after the burst are identical
from 0.2 s to 30 s bursts (the 50 ms bursts differ only because GR has not
reached its target yet). The gap test (probe burst 0.5-30 s after a hard
burst) gives the rested probe t50 every time, and burst trains show no
build-up beyond the residual GR. So neither BUSTERse "Auto" nor LALA
implements SSL-style slow-node charging or optocell light history. These
plugins cannot be used to develop or validate the memory models in
`docs/reports/Auto release and optocell models.md`; that needs hardware (see
`compressor-lab/docs/HARDWARE_SESSION_PLAN.md`) or a plugin known to model it.

## 2. Release depends on depth, and its shape is not exponential in dB

CompLens models release as a one-pole on GR in dB (exponential in dB:
t90/t50 = 3.32, t99/t50 = 6.64). A release that is linear in dB (constant dB/s)
gives t90/t50 = 1.80, t99/t50 = 1.98. Measured at 1 s bursts:

| Capture | depth | end GR dB | t50 ms | t90/t50 | t99/t50 | mean rate to 50 % |
|---|---|---|---|---|---|---|
| bus_auto | 3 | 3.36 | 218 | 2.37 | 3.18 | 7.7 dB/s |
| bus_auto | 6 | 6.45 | 292 | 2.37 | 3.20 | 11.0 dB/s |
| bus_auto | 12 | 12.56 | 437 | 2.24 | 2.99 | 14.4 dB/s |
| bus_auto | 18 | 18.54 | 630 | 2.04 | 2.66 | 14.7 dB/s |
| bus_fast | 3 | 3.29 | 16 | 1.97 | 2.77 | 102 dB/s |
| bus_fast | 18 | 18.46 | 36 | 1.92 | 2.50 | 254 dB/s |
| lala_heavy | 3 | 3.07 | 362 | 1.81 | 2.12 | 4.2 dB/s |
| lala_heavy | 6 | 6.07 | 708 | 1.81 | 2.04 | 4.3 dB/s |
| lala_heavy | 12 | 12.05 | 1393 | 1.81 | 2.01 | 4.3 dB/s |
| lala_heavy | 14.3 | 14.32 | 1653 | 1.81 | 2.00 | 4.3 dB/s |

- **LALA releases linearly in dB at a constant 4.3 dB/s, independent of depth.**
  The current fit (a single 1906 ms exponential) is the wrong shape at every
  depth: too fast at the start, far too slow at the end.
- **BUSTERse** (both settings) sits between linear and exponential, closer to
  linear at depth; its release gets faster in dB/s as depth grows and saturates
  (Auto ~15 dB/s, 0.1 s ~250 dB/s). The main probe only measures release at one
  level (-6 dB bursts), so the existing `program` tau table is degenerate
  (`bus_auto` stores two near-identical rows) and the analyser picked `single`.

## 3. Other observations

- LALA's GR keeps rising for up to 50 ms after the burst ends by 0.5-1.6 dB
  (post-burst overshoot flag on every cell), and attack is fast (t90 6-21 ms).
  Consistent with a lagging gain cell after the detector; not modelled.
- Carrier dependence: at the same input level, BUSTERse compresses less at
  100 Hz (6.4 dB vs 12.6 dB at 1 kHz: sidechain HPF); LALA compresses more at
  5 kHz (15.1 vs 12.2 dB: the HF pre-emphasis of an LA-2A-style sidechain).
  Release time follows the depth reached, not the carrier.

## 4. Consequence for the release-model work

1. A release-shape model is needed before memory models: either a
   linear-in-dB / dB-per-second release (one parameter, fits LALA exactly) or a
   release whose rate depends on GR depth (a tau-vs-depth table, fitted from
   the dynamics matrix across depths, generalising `program` mode).
   Candidate: dGR/dt = -r(GR) with r tabulated or parametric
   (r = r_lin + GR / tau), which covers linear (tau -> inf), exponential
   (r_lin = 0) and the BUSTERse mix.
2. The SSL-RC and opto-dose memory forms stay on the roadmap but need captures
   that actually show memory (hardware).

## 5. Follow-up (same day): release-shape law added

`release_lin_db_s` (dGR/dt = -(r + (GR - target)/tau)) is in `model.py`, the
`fit-release` CLI and node format v2 / `CompLensCore.h`. Fitted with hold
(default): lala_heavy tau 74 s, r 4.2 dB/s, RMSE 0.11 dB (was 1.26 dB with the
original model on the dynamics tails; t50/t90 within 4 %); bus_fast 80 ms /
144 dB/s / hold 4.8 ms, RMSE 0.26; bus_auto RMSE 0.35. BUSTERse keeps
0.3-0.5 dB residuals because its rate grows with depth (a rate-vs-depth table
would remove most of it). Details: `compressor-lab/docs/DYNAMICS_PROBE.md`
"Fitting the release shape"; scratch reports in `scratch\release_shape\`.
