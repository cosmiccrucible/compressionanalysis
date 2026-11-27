# LA-2A in 15 minutes: capture plan

One setting, two probes, about 12 minutes of playback and 3 minutes of slack.
The goal is one strong clone at a musical setting plus the release-memory data
the opto model needs. Everything that does not need the LA-2A happens before
the slot.

Generate the files (from `compressor-lab`):

```powershell
..\..\.venv\Scripts\python.exe validation\make_la2a_15min.py
```

Output: `validation_runs\hardware\la2a_15min\` (WAVs are gitignored).

| File | Length | What it measures |
|---|---|---|
| `00_calibration/calibration.wav` | 0:30 | 1 kHz at -18 dBFS RMS (20 s) for setting Peak Reduction, then 10 s silence (noise floor) |
| `01_main/probe.wav` | 4:45 | static curve, knee, crest/detector, attack, release (12 s tails), sidechain tones, distortion, programme noise |
| `02_dynamics/probe.wav` | 6:37 | opto memory: bursts of 0.2 / 2 / 20 s at -24 and -18 dBFS with 15 s tails, gap test, burst train, partial steps, 30 s random sequence |

All files are mono, 48 kHz, 32-bit float. Play them at 48 kHz.

## Before the slot (does not use LA-2A time)

1. Tubes and cell warm: the unit should be on for 20-30 minutes. Note the room
   temperature (opto cells are temperature dependent).
2. Loopback: patch the interface output straight to the input (no LA-2A) and
   record `00_calibration` and `01_main` once. This is the chain capture
   (latency, converter colour, noise).
3. Set the interface so -18 dBFS out is the LA-2A's nominal +4 dBu (0 dBFS
   about +22 dBu). Do not change interface gain after this.
4. Make empty folders `c0_chain`, `c1_ref` and write down: unit and serial,
   T4 type if known, Compress/Limit position, interface, levels.

## In the slot (15 min)

| Time | Step |
|---|---|
| 0:00-1:30 | **Calibrate.** Compress mode, HF/emphasis knob (if present) at its default. Loop `calibration.wav` and turn **Peak Reduction** until the meter (GR mode) reads about **10 dB**. Then set **Gain** so the recorded tone sits near -18 dBFS. Photograph the panel. Do not touch the knobs again. |
| 1:30-2:00 | **Record `calibration.wav` once** (30 s). It documents the setting and the noise floor. |
| 2:00-6:45 | **Record `01_main/probe.wav`** (4:45). Watch the recorder peak during the loud static steps near the start; if it clips, stop, lower Gain 3 dB, write it down and restart this file. |
| 6:45-7:15 | Let the unit rest (the dynamics probe starts with 10 s of rest, but give the cell 30 s after the main probe's last bursts). |
| 7:15-13:55 | **Record `02_dynamics/probe.wav`** (6:37). Do not touch anything; the long tails are the point. |
| 13:55-15:00 | Slack: re-record whatever clipped or was interrupted. If time remains, re-record `calibration.wav` (shows drift after 13 minutes of work). |

Record each file as its own WAV at 48 kHz, 24 or 32 bit, no normalising,
trimming or limiting. Start recording before playback and stop after the file
ends; the analysers find the latency themselves.

Settings sheet (`settings.json` in each capture folder):

```json
{
  "unit": "LA-2A",
  "mode": "compress",
  "peak_reduction": null,
  "gain": null,
  "hf": null,
  "calibration": "1 kHz -18 dBFS -> 10 dB GR on the meter",
  "interface_0dbfs_dbu": 22,
  "room_temp_c": null,
  "warm_up_min": null,
  "notes": ""
}
```

Fill in the knob values you read off the panel; leave unknowns `null`.

## If time is short

Priority order: `calibration` (set the knobs) > `01_main` > `02_dynamics`.
`01_main` alone gives a usable clone. `02_dynamics` is what tells us whether the
optical release has memory (release getting slower after long hard bursts) and
fits the release shape.

## After the session (analysis)

From `compressor-lab`, with the captures copied next to their probes:

```powershell
# 1. Main model (LA-2A control profile, release-inclusive validation)
..\..\.venv\Scripts\python.exe -m complens analyze ..\validation_runs\hardware\la2a_15min\01_main\probe.wav <recorded main.wav> --out ..\validation_runs\hardware\la2a_15min\01_main\analysis --export --profile la2a --validate-seconds 0

# 2. Dynamics: envelopes, recovery times, memory flags
..\..\.venv\Scripts\python.exe -m complens analyze-dynamics ..\validation_runs\hardware\la2a_15min\02_dynamics\probe.wav <recorded dynamics.wav> --out ..\validation_runs\hardware\la2a_15min\02_dynamics\analysis

# 3. Release shape from the dynamics capture, starting from the main model
..\..\.venv\Scripts\python.exe -m complens fit-release ..\validation_runs\hardware\la2a_15min\02_dynamics\analysis\dynamics.json --model ..\validation_runs\hardware\la2a_15min\01_main\analysis\model.json --out ..\validation_runs\hardware\la2a_15min\model_la2a.json --report ..\validation_runs\hardware\la2a_15min\release_fit.md
```

What to look for in `02_dynamics`: if t50 after the 20 s bursts is clearly
longer than after the 0.2 s bursts at the same level, or the gap test shows
slower release after the hard burst, the cell has memory and the opto-dose
model from `docs/reports/Auto release and optocell models.md` is worth
building. If not, the release-shape law already covers it.

## Notes

- The dynamics probe has no fitted model to target depths, so it uses fixed
  input levels: -24 dBFS (labelled 6 dB) and -18 dBFS (labelled 12 dB). With
  the calibration above, -18 dBFS gives about 10 dB GR; the analyser measures
  the actual depth.
- The pilot tone between bursts is -45 dBFS. With 10 dB GR at -18 dBFS it is
  far below the LA-2A's knee; the analyser reports its rested gain.
- Mono only: the LA-2A is a mono unit. For a stereo pair, record one side.
