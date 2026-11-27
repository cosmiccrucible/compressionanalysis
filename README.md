# compressionanalysis

Compressor measurement and modelling for NAM Forge. The tool is **CompLens**
(`compressor-lab/`): it generates a probe WAV, analyses a probe/processed pair
from any compressor (plugin, hardware, HISE network), fits a universal
compressor model, validates it, and exports a portable C++17 core, a HISE SNEX
node and a scriptnode network. Full documentation: `compressor-lab/README.md`
and `compressor-lab/docs/`.

## Layout

```text
compressor-lab/     CompLens Python package, tests, validation scripts, docs
validation_runs/    text outputs of the VST3 validation set (reports, models, exports)
hise_test_project/  minimal HISE project used to compile and benchmark the SNEX node
validationvsts/     third-party VST3s for validation (on disk only, gitignored)
hise/               runtime CompLensComp scriptnode node, core, loader script (hise/README.md)
docs/               design notes (hise-node-design.md)
```

The validation scripts resolve `validation_runs/` and `validationvsts/` as
siblings of `compressor-lab/`, so keep this layout.

## Commands

From `compressor-lab\` with the workspace Python (numpy only):

```powershell
..\..\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -q
..\..\.venv\Scripts\python.exe -m complens selftest --quick --out ..\..\scratch\tmp\complens-selftest
..\..\.venv\Scripts\python.exe -m complens --help
```

VST3 validation (`validation/run_vst_validation.py`) also needs `pedalboard`,
which is not installed in the workspace `.venv`.

## Origin

Imported 2026-11-27 from `D:\Coding\compressionanalysis` (no prior git
history). Not imported: the upstream `HISE/`, `HISE-develop/` and
`hise-cli-master/` copies, and the self-test WAVs. `hise_test_project`'s
README refers to the old `..\HISE` build; in this workspace use `hise-engine`.
WAV renders and model weights are never committed here.
