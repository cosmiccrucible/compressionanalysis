# VST3 validation

This folder validates the whole pipeline against three real VST3 compressors:

| Folder | Plugin | Type |
| --- | --- | --- |
| `LALA.vst3` | LALA | LA-2A-style optical leveling amplifier |
| `FetSnap.vst3` | FetSnap | 1176-style FET compressor |
| `BUSTERse.vst3` | BUSTERse | VCA bus compressor with auto release |

The bundles are in `../../validationvsts`. The test host is
[pedalboard](https://github.com/spotify/pedalboard), which loads the inner
`Contents/x86_64-win/*.vst3` binary. Loading the outer bundle fails on this
Windows build, so `complens/plugin_host.py` resolves the inner binary.

## Install the optional host

```powershell
python -m pip install pedalboard
```

## Run

Generate a long-release probe once:

```powershell
python -c "from complens.signals import ProbeConfig, write_probe; write_probe(r'../validation_runs/probe', ProbeConfig(release_tail_s=10.0, include_program_noise=True, burst_gap_s=1.5))"
```

Then render and analyse all captures:

```powershell
python validation/run_vst_validation.py --force --fit-dynamics --validate-seconds 0
```

Or re-analyse existing captures without re-rendering:

```powershell
python validation/run_vst_validation.py --analyze-only --fit-dynamics --validate-seconds 0
```

`--validate-seconds 0` validates the whole 213 s probe. The default is 60 s,
which covers only the static, knee, crest and attack sections.

For a full-probe comparison report without re-running the analyser:

```powershell
python validation/validate_model.py
```

Outputs:

- `validation_runs/<capture>/processed.wav`
- `validation_runs/<capture>/settings.json` - the front-panel values you set
- `validation_runs/<capture>/analysis/analysis.json`
- `validation_runs/<capture>/analysis/validation_full.json`
- `validation_runs/<capture>/analysis/report.html`
- `validation_runs/<capture>/analysis/hise/` - generated module using the
  matching profile (`la2a`, `fet`, `vca`)
- `validation_runs/validation_summary.md`
- `validation_runs/validation_report.md`

## Hardware captures

For remote analogue units, see
[`../docs/HARDWARE_SESSION_PLAN.md`](../docs/HARDWARE_SESSION_PLAN.md). Generate
the LA-2A and SSL bus probes with:

```powershell
python validation/make_hardware_probes.py --out ../validation_runs/hardware
```

The plans use a chain-only/bypass capture, a noise floor, a reference setting
and 4-6 structural extremes per unit rather than a full grid. The LA-2A probe is
mono; the SSL bus probe is stereo.

## Capture-host requirement

`render_vst3` resets the plugin once and passes `reset=False` for every
subsequent block. This is required: `pedalboard.Plugin.__call__` resets by
default, so a naive chunk loop clears the compressor state at each boundary.
The first validation set used 65536-sample chunks and produced a periodic
release every 1.37 s; that artifact was mistaken for program-dependent
behaviour. Any replacement capture host must preserve state in the same way.

## Settings

### LALA

- `lala_medium`: peak reduction 30 %, gain 20 %, MG +6 dB
- `lala_heavy`: peak reduction 60 %, gain 10 %, MG +6 dB

### FetSnap

- `fet_10`: snap 10 dB, output -12 dB
- `fet_20`: snap 20 dB, output -15 dB, input trim -2 dB

### BUSTERse

- `bus_auto`: threshold -6 dB, ratio 4:1, attack 10 ms, release Auto, makeup 0,
  input trim -1 dB
- `bus_fast`: threshold -6 dB, ratio 4:1, attack 10 ms, release 0.1 s, makeup 0,
  input trim -1 dB

## Results

Model validation uses the full 213 s probe: static staircase, knee scan, crest
tests, attack bursts, release tails, sidechain, distortion, stereo and the
programme-noise section. The figures below are from
`validation_runs/validation_summary.md`; the per-segment table is in
`validation_runs/validation_report.md`.

| capture | topology | detector | threshold | ratio | attack | release | quality | corr | GR RMSE |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| LALA medium | feedforward | hybrid | -13.3 dB | 2.05:1 | 7.9 ms | 940 ms | excellent | 0.985 | 0.68 dB |
| LALA heavy | feedforward | hybrid | -28.5 dB | 2.00:1 | 3.7 ms | 1.91 s | excellent | 0.984 | 0.82 dB |
| FetSnap 10 | feedforward | RMS | -16.6 dB | 4.50:1 | <0.1 ms | 5 ms | excellent | 0.985 | 0.56 dB |
| FetSnap 20 | feedforward | peak | -24.8 dB | 4.10:1 | <0.1 ms | 5.8 ms | excellent | 0.986 | 0.97 dB |
| BUSTER auto | feedforward | hybrid | -32.0 dB | 4.15:1 | 48 ms | 708 ms | excellent | 0.989 | 0.54 dB |
| BUSTER fast | feedforward | hybrid | -28.2 dB | 4.70:1 | 33 ms | 36 ms | good | 0.974 | 0.62 dB |

The BUSTERse Auto and Fast captures now differ in their measured attack and
release trajectories and both are strong models. The earlier conclusion that
BUSTERse exposed a model weakness was wrong: the capture host was resetting the
plugin state every 1.37 s. See the capture-host section above.

The LALA and FetSnap per-segment time-domain metrics are less flattering than
the global correlation. Optical memory and the FetSnap programme-dependent
release are approximated by the auto/single release states, not simulated at
circuit level. The static gain computer, makeup and topology are strong for all
six captures.

LALA heavy is no longer a topology warning: its static curve is fitted well
over the full probe. Topology identification from the static curve alone is
still ambiguous in principle, and the report keeps the FF/FB margin as
confidence rather than proof.

FetSnap is a deliberately difficult case: it has no ratio, attack or release
control, and its static curve shows a strong auto-makeup effect. The analyser
fits an `auto_makeup` term (dB of output gain per dB of gain reduction) and
removes it from the attack/release level before reporting gain reduction. See
`analysis.json` `static.best.auto_makeup`.

## Interpretation

The measured threshold is in the detector domain of the probe, not necessarily
the same calibration as the plugin's front-panel value. A plugin can have an
internal input gain, dBu calibration, or program-dependent behaviour, so compare
the measured value with the validation report rather than expecting the knob
number to match exactly.

The validation folder keeps the analysis JSON, reports and generated HISE
exports, but removes the large probe/processed WAVs. Re-run the commands above
to regenerate the audio locally.
