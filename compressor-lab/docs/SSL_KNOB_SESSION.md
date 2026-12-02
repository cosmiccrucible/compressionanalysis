# SSL-style VCA bus compressor: knob-mapping session

Unit: Audioscape Comp (SSL-style VCA bus compressor), mono. The goal is the map
from panel knob positions to the model's attack and release, so one fitted model
can be driven by the panel values. Fixed for the whole session: threshold -15,
ratio 4, make-up 0, compressor "in", the same interface levels as the `ssl_mono`
session (do not change interface gain). Measured at attack 1 ms / release Auto:
threshold -29 dB (peak domain), ratio 6.5, knee 0, attack 0.42 ms 10-90 %,
sidechain flat.

Generate the files (from `compressor-lab`):

```powershell
..\..\.venv\Scripts\python.exe validation\make_ssl_knob_session.py
```

Output: `validation_runs\hardware\ssl_knobs\` (WAVs are gitignored). It needs
`validation_runs\hardware\ssl_mono` (main probe, dynamics probe, measured model).
The attack probe carrier defaults to 4 kHz (`--carrier-hz 1000` for the old 1 kHz probe; see Notes).

## Files

Every folder is a session folder: one take per folder, saved as
`<folder>\session_take.wav`; `split-session` cuts `<sub>\recorded.wav` out of it.
All files are mono, 48 kHz, 32-bit float with the standard alignment clicks.

| Folder | Probe | Length | Panel: attack / release |
|---|---|---|---|
| `rel_0.1` `rel_0.3` `rel_0.6` `rel_1.2` | `01_main` (the ssl_mono main probe) | 4:52 each | 1 ms / 0.1, 0.3, 0.6, 1.2 s |
| `atk_0.1` `atk_0.3` `atk_1` `atk_3` `atk_10` `atk_30` | `01_attack` (new short attack probe) | 1:06 each | 0.1 ... 30 ms / 0.1 s |
| `xcheck_a30_r0.6` | `01_main` | 4:52 | 30 ms / 0.6 s |
| `dyn_r1.2` (optional) | `02_dynamics` | 6:44 | 1 ms / 1.2 s |
| `dist_in` `dist_out` | `01_distortion` (distortion probe, same file in both) | 1:49 each | 1 ms / 1.2 s; COMPRESSOR in / out |

Each `settings.json` holds the panel values for that take (threshold -15,
ratio 4, makeup 0, attack, release, compressor in/out); check them against what you actually set
and correct them if you could not hit a position exactly.

## The attack probe (`01_attack/probe.wav`, 66 s)

4 kHz sine, sub-threshold bed at -41.59 dBFS RMS (10 dB below the measured
threshold, GR 0, but the tone is present so the gain can be measured). After
5.5 s of marker silence: four steady 3.5 s tones (bed, 6 dB, 12 dB, 6 dB again;
1 s gaps) check that the static curve did not move; then 12 bursts rising from
the bed: 5, 20, 50, 100, 250, 500 ms at -23.44 dBFS (predicted 6.0 dB GR on the
measured model) and the same six at -16.45 dBFS (predicted 12.0 dB). Every burst
is followed by 3 s of bed for recovery (the next burst starts after it).
Peak -13.44 dBFS.

## The distortion probe (`01_distortion/probe.wav`, 109 s)

Measures the harmonic distortion that the gain-reduction (GR) element adds, apart
from the rest of the circuit. Per carrier (100 Hz, then 1 kHz, 8 s of silence
between) one continuous, phase-continuous ascending staircase of 1.5 s sine steps
with 20 ms raised-cosine level changes: 2 dB steps from 30 dB below the threshold
to 3 dB below it, 1 dB steps from 3 dB below the threshold to about 6 dB GR (7 dB
above it), then 2 dB steps to about 14 dB GR. 31 steps at 100 Hz (-62.0 ... -15.0
dBFS RMS, threshold level -32.0, last step 13.5 dB GR predicted) and 30 at 1 kHz
(-61.98 ... -15.97 dBFS, last step 13.4 dB). Levels come from the measured
model's static curve, so the steps sit at the same level-above-threshold on every
carrier; peak -12.0 dBFS. Ascending only: every step is reached by attack, so the
release does not matter, but use release 1.2 s / attack 1 ms for these takes to
keep the low-frequency gain ripple small (the 100 Hz carrier rides on the gain
ripple at short releases; `distortion-vs-release` below measures that from the
main probe, no new recording). The 8 s gap also gives the noise floor used to flag
steps whose distortion is below it.

`dist_in` and `dist_out` are the same file; the **only** change between the two
takes is the COMPRESSOR switch (in for `dist_in`, out for `dist_out`; interface
levels, threshold/ratio/attack/release untouched). The out take (bypass) gives the
rest-of-circuit harmonics at the same input level; it also checks the in/out level
alignment (bypass gain, which `analyze-distortion` reports).

Future option (not built): if the unit has an external key (sidechain) input, the
cleanest separation is a constant-level tone through the audio path while a
separate key signal drives the GR; the GR element then distorts at constant
circuit level and the key sets the GR.

## Playback order

Order chosen to minimise knob changes. Record each take to
`<folder>\session_take.wav` (24 or 32 bit, 48 kHz, no processing).

| # | Folder | Set before playing | Length |
|---|---|---|---|
| 1 | `rel_0.1` | attack 1 ms, release 0.1 s | 4:52 |
| 2 | `atk_1` | none | 1:06 |
| 3 | `atk_0.3` | attack 0.3 | 1:06 |
| 4 | `atk_0.1` | attack 0.1 | 1:06 |
| 5 | `atk_3` | attack 3 | 1:06 |
| 6 | `atk_10` | attack 10 | 1:06 |
| 7 | `atk_30` | attack 30 | 1:06 |
| 8 | `rel_0.3` | attack 1, release 0.3 | 4:52 |
| 9 | `rel_0.6` | release 0.6 | 4:52 |
| 10 | `rel_1.2` | release 1.2 | 4:52 |
| 11 | `dist_in` | none (attack 1, release 1.2, COMPRESSOR in) | 1:49 |
| 12 | `dist_out` | COMPRESSOR out (nothing else) | 1:49 |
| 13 | `dyn_r1.2` (optional) | COMPRESSOR back in (release 1.2 stays) | 6:44 |
| 14 | `xcheck_a30_r0.6` | COMPRESSOR in, attack 30, release 0.6 | 4:52 |

Procedure for each take:

1. Change the knob(s), then **rest about 10 s** before pressing play (the
   compressor's slow release must have settled from the previous take).
2. Start recording, wait **3-4 s**, press play (the start clicks are searched
   within 4 s of the expected position).
3. When the file ends, **leave a few seconds** (3-4 s) before stopping the
   recording so the end clicks are in the take.
4. Save as `<folder>\session_take.wav`. Do not touch any knob during playback.

Playback total: 13 takes without the dynamics probe = 34.6 min; 14 takes with
it = 41.3 min. With rests (11 knob / switch changes x 10 s) and the start/end
margins (about 8 s per take) allow about 38 min without and 45 min with the
optional dynamics take, plus setup. Priority if time is short: the six `atk_*`
takes (1:06 each) and `rel_0.1`, then `rel_0.3` ... `rel_1.2`, then `dist_in` +
`dist_out` (a pair: both or neither), then `xcheck`, then `dyn_r1.2`. Put the
COMPRESSOR switch back to "in" after `dist_out`.

## After the session

From `compressor-lab`, per folder (example `atk_3` and `rel_0.6`; use the
venv python, `..\..\.venv\Scripts\python.exe`):

```powershell
$H = "..\validation_runs\hardware\ssl_knobs"
python -m complens split-session $H\atk_3\session_take.wav --session-dir $H\atk_3
python -m complens analyze-attack $H\atk_3\01_attack\probe.wav $H\atk_3\01_attack\recorded.wav --out $H\atk_3\01_attack\analysis --model $H\..\ssl_mono\01_main\analysis\model.json

python -m complens split-session $H\rel_0.6\session_take.wav --session-dir $H\rel_0.6
python -m complens analyze $H\rel_0.6\01_main\probe.wav $H\rel_0.6\01_main\recorded.wav --out $H\rel_0.6\01_main\analysis --validate-seconds 0
```

For the distortion pair (the take of each folder is cut to `01_distortion\recorded.wav`):

```powershell
python -m complens split-session $H\dist_in\session_take.wav --session-dir $H\dist_in
python -m complens split-session $H\dist_out\session_take.wav --session-dir $H\dist_out
python -m complens analyze-distortion $H\dist_in\01_distortion\probe.wav $H\dist_in\01_distortion\recorded.wav --bypass $H\dist_out\01_distortion\recorded.wav --out $H\dist_in\01_distortion\analysis --model $H\..\ssl_mono\01_main\analysis\model.json
python -m complens distortion-vs-release $H\rel_0.1 $H\rel_0.3 $H\rel_0.6 $H\rel_1.2 --out $H\distortion_vs_release
```

`split-session` exit code 1 means the clicks were not found (take cut short,
wrong file). `analyze-attack` writes `attack.json` and `attack_report.md`:

- per burst: 10-90 % rise of the gain reduction, tau (rise / ln 9), peak and
  end GR, GR at 1 / 3 / 10 / 30 / 100 ms, the GR still present at 0.25 / 0.5 /
  1 / 2 s after the burst and just before the next one (`residual GR`: should
  be near 0, otherwise the 3 s recovery was not enough at that release setting);
- summary per depth (median over the bursts of 50 ms or more that reach a plateau: GR at 70 % of the burst within 3 % of the end GR);
- the static check: GR of the four steady tones against the model's prediction
  (a difference above about 0.5 dB means the static curve moved with the knob);
- with `--model`, the same numbers for the model rendered on the same probe, so
  a measured rise is compared with what the model would give. The reference uses
  the model's static curve and attack but a single exponential release equal to
  `release_ms` in the take's `settings.json` (else 100 ms; override with
  `--ref-release-ms`), so end GR and residual compare with that take's release.

`analyze-distortion` writes `distortion.json` and `distortion_report.md`. Per step
(settled last second, an integer number of carrier periods, Hann window): fundamental
level, GR (against the three lowest steps), complex harmonics H2..H10 as amplitude
and phase relative to the fundamental (referenced to its phase, so takes can be
subtracted), THD, THD+N and the noise floor from the 8 s silence (a THD below twice
the floor is flagged `?`, and a GR-element value below it is shown as `<floor`,
not as distortion). Separation of the GR element:

- method 1 (needs `--bypass`): harmonics of the compressed take minus the bypass
  harmonics (complex) at the same INPUT level (`m1 in`, input-stage reference, the
  headline) and at the compressed take's OUTPUT level (`m1 out`, bypass harmonics
  interpolated versus level). Assumes small, additive stage contributions; the gap
  between `m1 in` and `m1 out` is the uncertainty. The bypass gain and the
  compressed-minus-bypass gain at the lowest steps are reported (more than 0.5 dB
  means the levels moved between the takes: check CHECK in the report);
- method 2 (single take): THD vs GR across the fine steps; the circuit term is the
  complex sub-threshold harmonics (the last 6 steps at least 4 dB below the
  threshold) extrapolated in level with the memoryless law (relative H_k grows as
  level^(k-1)) only for harmonics that follow that law (chi2 check); a harmonic that
  does not follow it is held at its last sub-threshold ABSOLUTE value (its relative
  value then falls with level; listed as "held" in the report), one not 3 sigma
  above the noise gets circuit term 0 (an upper bound with 3 sigma of H2 / H3 circuit
  distortion added is in `m2_upper_bound_db` of `distortion.json`).
  The harmonics analysed are those below 0.49 x the sample rate
  (H2..H10 at 100 Hz and 1 kHz; the report lists them per carrier).

The headline table has GR (dB), the GR-element THD and H2 / H3 per method for each
carrier. `distortion-vs-release` reads the main probe's sidechain tones (40, 160,
630, 2500, 10000 Hz at -9 dBFS) from each `rel_*` folder and writes the THD, H2 and H3
per tone per release setting; the 40 and 160 Hz rows are the low-frequency gain
ripple distortion.

Reading the attack sweep: the knob-to-attack map is the median 10-90 rise per
`atk_*` folder (tau = rise / 2.197). For the release sweep the `rel_*` main
probe analyses give the release time constants; the `xcheck` take checks that
attack 30 ms + release 0.6 s agree with the two sweeps combined.

## Notes

- Resolution: the gain reduction is read from the Hilbert envelope of the
  carrier smoothed over 0.15 ms. With the default 4 kHz carrier a rise below
  about 0.2 ms is reported as about 0.2 ms (a model with a 0.05 ms time constant
  reads 0.22 ms, 0.19 ms reads 0.45 ms, 0.3 ms reads 0.68 ms); a 1 kHz carrier
  floors at about 0.5 ms. Compare against `--model` output rather than the raw
  number for the 0.1 and 0.3 ms knob positions. The sidechain is flat to
  15.8 kHz, so 4 kHz is safe.
- Bursts shorter than a few attack times never reach a plateau (the 5 ms burst
  at the 30 ms knob); they are listed in the report but excluded from the summary.
- The unit's slow release component (about 2.5 s on the Auto setting) may need
  more than the 3 s recovery at release 1.2; check the `residual GR` column.
