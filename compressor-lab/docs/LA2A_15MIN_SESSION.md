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
| `00_calibration/calibration.wav` | 0:37 | 1 kHz at -18 dBFS RMS (20 s) for setting Peak Reduction, then 10 s silence (noise floor); alignment clicks before and after |
| `01_main/probe.wav` | 4:52 | static curve, knee, crest/detector, attack, release (12 s tails), sidechain tones, distortion, programme noise |
| `02_dynamics/probe.wav` | 6:44 | opto memory: bursts of 0.2 / 2 / 20 s at -24 and -18 dBFS with 15 s tails, gap test, burst train, partial steps, 30 s random sequence |

All files are mono, 48 kHz, 32-bit float. Play them at 48 kHz.

**Alignment markers.** Every file starts with 0.5 s of silence, two short clicks
40 ms apart and 5 s of silence before the real content, and ends with 1 s of
silence, two clicks 60 ms apart and 0.5 s of silence. The clicks are 1 ms
Hann-windowed 4 kHz bursts at -30 dBFS peak (no DC, so transformers and AC
coupling pass them intact; below the LA-2A's threshold at the calibrated
setting, so they leave no gain reduction, and 5 s plus the 1 s lead-in separate
them from the first measured segment). After the
session `check-markers` finds them in the recording and reports the latency at
the start and at the end of the file and the playback/record clock drift in
ppm. The analysers use the content (sync noise) for alignment and give the same
result as for an unmarked probe; with markers they also report the marker
result and warn if the drift would move the end of the file by more than 1 ms.
Start the recording no more than about 3 s before pressing play and stop it
after the file ends, so both click pairs are in the recording (the start
clicks are searched within 4 s, the end clicks within 2 s). All files share the
same start pattern, so a wrong file is only caught by its missing end clicks.

**Single take.** If the three files were played back to back and recorded as
one long WAV (any gaps, any order), cut it into the per-file recordings with:

```powershell
..\..\.venv\Scripts\python.exe -m complens split-session take.wav --session-dir ..\validation_runs\hardware\la2a_15min
```

It scans the whole take for start-click pairs, checks each against every file's
end clicks (expected at that file's own distance, within 0.5 s) and assigns each
file to its best match. It writes `<sub>/recorded.wav` (same bit depth as the
take, all channels, 0.25 s margin each side, no resampling) and
`split_report.json`, and prints order, latency, drift and NCC per file. Exit
code is non-zero if a file is not found (its end clicks missing, say); the other
files are still cut. Existing `recorded.wav` files are kept unless `--force`.
The files must have different lengths (the end clicks tell them apart); the
cuts work with `check-markers` and the analysers unchanged. `--channel N`
chooses the channel scanned for clicks.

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
| 1:30-2:15 | **Record `calibration.wav` once** (37 s). It documents the setting and the noise floor. |
| 2:15-7:15 | **Record `01_main/probe.wav`** (4:52). Watch the recorder peak during the loud static steps near the start; if it clips, stop, lower Gain 3 dB, write it down and restart this file. |
| 7:15-7:45 | Let the unit rest (the dynamics probe starts with 10 s of rest, but give the cell 30 s after the main probe's last bursts). |
| 7:45-14:29 | **Record `02_dynamics/probe.wav`** (6:44). Do not touch anything; the long tails are the point. |
| 14:29-15:00 | Slack: re-record whatever clipped or was interrupted. If time remains, re-record `calibration.wav` (shows drift after 13 minutes of work). |

Record each file as its own WAV at 48 kHz, 24 or 32 bit, no normalising,
trimming or limiting. Start recording before playback and stop after the file
ends; the analysers find the latency themselves (see the markers paragraph above).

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
# 0. Check the alignment clicks: latency at both ends and clock drift per file.
#    Exit code 1 means the clicks were not found (recording cut short, wrong file).
..\..\.venv\Scripts\python.exe -m complens check-markers ..\validation_runs\hardware\la2a_15min\01_main\probe.wav <recorded main.wav>
..\..\.venv\Scripts\python.exe -m complens check-markers ..\validation_runs\hardware\la2a_15min\02_dynamics\probe.wav <recorded dynamics.wav>
..\..\.venv\Scripts\python.exe -m complens check-markers ..\validation_runs\hardware\la2a_15min\00_calibration\calibration.wav <recorded calibration.wav>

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

Reading `check-markers`: the two latencies should agree to a fraction of a
sample for a clean chain. A drift of a few ppm is normal for two free-running
clocks (10 ppm is 3 ms, about 140 samples, over the 4:52 main probe); the
analysers warn when the drift would move the end of the file by more than
1 ms (about 3.4 ppm over the main probe); below that it does not matter for
the analysis. A compressor that is working on
the clicks reshapes them (at -30 dBFS this only happens if the unit is set to compress very low levels), which can bias the
absolute latency by a few samples; the difference between the start and end
values, and so the drift, is not affected.

## Notes

- The dynamics probe has no fitted model to target depths, so it uses fixed
  input levels: -24 dBFS (labelled 6 dB) and -18 dBFS (labelled 12 dB). With
  the calibration above, -18 dBFS gives about 10 dB GR; the analyser measures
  the actual depth.
- The pilot tone between bursts is -45 dBFS. With 10 dB GR at -18 dBFS it is
  far below the LA-2A's knee; the analyser reports its rested gain.
- Mono only: the LA-2A is a mono unit. For a stereo pair, record one side.
