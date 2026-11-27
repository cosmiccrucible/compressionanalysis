# CompLens runtime HISE node - design

**Status:** design adopted 2026-11-27 (user chose a C++ third-party node).

## Two deployment versions

| | Compiled per model (existing) | Runtime node (this design) |
|---|---|---|
| What | `complens export` bakes one model into `UniversalCompressor.h` / SNEX / XML | one generic scriptnode node, `CompLensComp`, that loads any model at runtime |
| Model source | `model.json` | the same `model.json`, flattened to a float array (`*.node.json`) |
| Change model | re-export, recompile | load another `.node.json` from HiseScript, no recompile |
| GR for meters | `getGainReductionDb()` only | display buffer (meter slot) + modulation output |
| External sidechain | no | yes, channels 3/4 of a 4-channel network |

The Python model (`complens/model.py`, `UniversalCompressor.process`) is the
reference. The runtime core must match it within float32 tolerance, including
the paths the generated C++ header does not implement (feedback topology,
release tau table, external sidechain).

## Files

```text
hise/ThirdParty/src/CompLensCore.h   portable C++17 runtime core, no JUCE, ASCII
hise/ThirdParty/CompLensComp.h       scriptnode third-party node wrapping the core
hise/Scripts/complens_loader.js      HiseScript helper: load a .node.json into the node
compressor-lab/complens/node_format.py   flat model format (encode, field table)
compressor-lab/tests/node_parity/    C++ harness + Python comparison
```

Plugin projects copy `hise/ThirdParty/*` into `DspNetworks/ThirdParty/` (pinned
copy, like the NamA2 nodes).

## Flat model format, version 2 (version 1 still loads)

A `float32` array; HiseScript puts it into the node's SliderPack. SliderPack
values are not clamped to the slider range (`SliderPackData::setFromFloatArray`
only sanitises NaN/inf), but the pack must be resized first
(`setNumSliders(n)`), because only `min(n, numSliders)` values are copied.

| Offset | Content |
|---|---|
| 0 | magic `7031.0` |
| 1 | format version `2.0` (`1.0` for the older layout) |
| 2 | total length N (floats) |
| 3.. | scalar block, fixed order, defined once in `node_format.py` (`SCALARS`) |
| then | curve: count, then 64 x (overDb, grDb) |
| then | release taus: count, then 16 x (grDb, tauMs) |
| then | sidechain filters: count, then 2 x (kind, freqHz, q, gainDb) |
| then | output table: count, range, then 129 values |
| 335 | extension block (version 2 only): `extCount` (`1.0`), `release_lin_db_s` |

Version 1 is offsets 0 .. 334 (335 floats, declared length 335). Version 2 is the
version 1 layout unchanged plus the extension block appended at the end:
`[extCount, release_lin_db_s]` with `extCount = 1` (declared length 337, magic
7031). `release_lin_db_s` is the linear release rate in dB/s used by the single and
program release modes (`model.py`: after the exponential release step,
`gr -= rate / sr`, clamped at the target, only after hold; dual / auto ignore it).
Compatibility rule: the encoder always writes version 2. The decoder accepts
version 1 (335 floats, `release_lin_db_s = 0`) and version 2 (337 floats), and
rejects any other version, a declared length that does not match the version,
`extCount < 1`, and a negative or non-finite `release_lin_db_s`. Floats beyond
the declared length are ignored. A future field is appended to the extension block
and bumps the version; older versions must keep loading.

Enums are stored as floats (topology 0 FF / 1 FB, detector 0 peak / 1 RMS,
stereo link 0 max / 1 mean / 2 sum / 3 independent, release mode, output
stage, sidechain source 0 input / 1 output / 2 external). The decoder rejects
a wrong magic, an unknown version or a short array and keeps the previous model.

The `.node.json` file written by `complens export --node`:

```json
{
  "format": "complens-node", "version": 2,
  "name": "...", "profile": "clone",
  "data": [7031.0, 2.0, ...],
  "parameters": { "Threshold": -31.99, "Ratio": 4.15, ... }
}
```

`parameters` holds the model's default for every node parameter, so the script
can set the knobs after loading.

## Node

- `data::base`-derived, monophonic, `NumSliderPacks = 1` (model),
  `NumDisplayBuffers = 1` (GR meter), all other `Num*` 0.
- `setExternalData` routes by `d.dataType` and per-type index (compiled
  networks forward every network data object; see
  `plugin-template/docs/manual/12-custom-node-meters.md` 2b). The display
  buffer goes to a `display_buffer_base<true>` member.
- Model updates: in `process`, under `DataTryReadLock`, compare the SliderPack
  contents with the last decoded copy; on change decode into a new
  `Parameters`, apply it, then re-apply the last value of every node parameter.
  This makes preset restore order-independent (pack before or after knobs).
  The loader script sets the knobs to `parameters` after loading, so a new
  model starts from its own defaults.
- Parameters (one fixed list, the profile decides which the UI shows):
  Input, Threshold, Ratio, Knee, Attack, Release, Makeup, Mix, Stereo Link,
  SC Source (Input / External), SC HPF, SC LPF, Bypass.
- Gain reduction: per block, minimum applied linear gain of the gain cell
  (1.0 = none) -> `updateBuffer(minGain, numSamples)` and the modulation
  output (`isModNode() == true`, `handleModulation`).
- Sidechain: with SC Source = External and at least 3 channels, the detector
  reads channels 2/3 (3 channels: mono key on channel 2 for both). Fewer
  channels fall back to the input. SC Source "Input" restores the
  model's own detector source.
- `handleHiseEvent(HiseEvent&)` is an empty method (OpaqueNode::create binds it
  unconditionally). Pack debounce: a new pack content is decoded only when
  unchanged across two consecutive checks (second process call; 2 x 256 frames
  in frame mode), so a half-written pack is not decoded.
- The SliderPack must be an external slot: an embedded pack gets
  `ExternalData` with `obj == nullptr` in compiled networks and the node passes
  audio through silently.

## Not decided / risks

- A node with both a SliderPack and a display buffer is untested in compiled
  networks (manual 12 says "a mixed node is untested"). Test stage: compile
  the network, export, check meter and model load in the plugin.
- Unifying the existing per-model export onto `CompLensCore.h` (generated header
  = core + baked array) is a follow-up, so the two versions share one DSP.
