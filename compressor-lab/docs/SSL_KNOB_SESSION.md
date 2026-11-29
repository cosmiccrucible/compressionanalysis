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

Each `settings.json` holds the panel values for that take (threshold -15,
ratio 4, makeup 0, attack, release); check them against what you actually set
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
| 11 | `dyn_r1.2` (optional) | none | 6:44 |
| 12 | `xcheck_a30_r0.6` | attack 30, release 0.6 | 4:52 |

Procedure for each take:

1. Change the knob(s), then **rest about 10 s** before pressing play (the
   compressor's slow release must have settled from the previous take).
2. Start recording, wait **3-4 s**, press play (the start clicks are searched
   within 4 s of the expected position).
3. When the file ends, **leave a few seconds** (3-4 s) before stopping the
   recording so the end clicks are in the take.
4. Save as `<folder>\session_take.wav`. Do not touch any knob during playback.

Playback total: 11 takes without the dynamics probe = 30.9 min; 12 takes with
it = 37.7 min. With rests (9 knob changes x 10 s) and the start/end margins
(about 8 s per take) allow about 34 min without and 41 min with the optional
dynamics take, plus setup. Priority if time is short: the six `atk_*` takes
(1:06 each) and `rel_0.1`, then `rel_0.3` ... `rel_1.2`, then `xcheck`,
then `dyn_r1.2`.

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
