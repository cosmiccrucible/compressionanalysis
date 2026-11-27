# CompLensComp - runtime compressor node for HISE

`CompLensComp` is a scriptnode third-party C++ node that runs any CompLens
compressor model without recompiling. The model is a 337-float array (format
version 2; version 1, 335 floats, still loads) that lives
in the node's SliderPack; a HiseScript helper fills it from a `*.node.json`
file. The node also publishes its gain reduction to a meter display buffer and
to a modulation output, and accepts an external sidechain.

Design: `../docs/hise-node-design.md`. DSP core: `ThirdParty/src/CompLensCore.h`
(portable C++17, no JUCE). Status: written against the HISE sources, **not yet
compiled in HISE** (agents never build HISE). Section 7 is the test plan to run.

Contents of this folder:

```text
ThirdParty/CompLensComp.h       the node
ThirdParty/src/CompLensCore.h   the DSP core (included as "src/CompLensCore.h")
Scripts/complens_loader.js      HiseScript loader (namespace CompLens)
```

## 1. What the node does

- Loads a CompLens model (feedforward/feedback, peak/RMS, fitted gain curve,
  release behaviour, sidechain filters, output stage) from its SliderPack.
- 13 parameters, fixed order: Input, Threshold, Ratio, Knee, Attack, Release,
  Makeup, Mix, Stereo Link, SC Source, SC HPF, SC LPF, Bypass.
- Gain reduction out: display buffer 0 (meter) and the modulation output.
- External sidechain on channels 2/3.

Parameters (names are exact; the loader sets them by name):

| # | Name | Range | Default | Notes |
|---|---|---|---|---|
| 0 | Input | -24..24 dB | 0 | scales the audio (also with an external key) |
| 1 | Threshold | -60..0 dB | -20 | |
| 2 | Ratio | 1..40 | 4 | |
| 3 | Knee | 0..36 dB | 0 | |
| 4 | Attack | 0.01..500 ms | 10 | skewed |
| 5 | Release | 1..1000000 ms | 100 | skewed (centre 300 ms); scales the model's release family |
| 6 | Makeup | -36..36 dB | 0 | |
| 7 | Mix | 0..1 | 1 | |
| 8 | Stereo Link | Max / Mean / Sum / Independent | Max | |
| 9 | SC Source | Input / External | Input | node enum 0 / 1 |
| 10 | SC HPF | 20..2000 Hz | 20 | overrides the model's sidechain highpass |
| 11 | SC LPF | 200..20000 Hz | 20000 | overrides the model's sidechain lowpass |
| 12 | Bypass | Off / On | Off | not part of the .node.json |

**Load with `options`.** HISE initialises every node parameter, so after a load
without `options` the current knob values win over the model defaults. Example:
SC HPF = 20 Hz overrides (removes) the model's own sidechain highpass. Always
call `loadModel` with `options` (section 4), or set the knobs yourself from the
file's `parameters`. The defaults above only matter before a model is loaded;
with `options` the loader sets the knobs to the model's own defaults.

Model behaviour worth knowing:

- Loading a model returns every parameter to the model default inside the core.
  The node then re-applies the last value of every parameter that was set, so
  restoring a preset gives the same result whether the pack or the knobs are
  restored first.
- The SC Source parameter has two states. The file stores the core enum
  (0 input, 1 output, 2 external); the loader maps 2 -> External, anything else
  -> Input. "Input" restores the model's own detector source (a feedback-style
  model keeps its "output" source, core enum 1); only "External" switches the
  detector to the key channels.
- Where the model data lives: with an external SliderPack slot (required, see
  section 2) the data belongs to the Script FX slot / module state, not to the
  network. (Only embedded, internal data is stored in the network as base64,
  `DynamicComplexData.cpp` 100-104, and that case does not work here.) Verify
  in HISE that a saved project / preset restores the pack. Do not edit the pack with the mouse: the
  values are float parameters, not slider positions, and a slider drag corrupts
  the model (a corrupted model that fails validation is ignored and the previous
  model is kept).

## 2. Install

1. Copy `ThirdParty/CompLensComp.h` to `<Project>/DspNetworks/ThirdParty/` and
   `ThirdParty/src/CompLensCore.h` to `<Project>/DspNetworks/ThirdParty/src/`.
   (Pinned copy, like the NamA2 nodes. Keep the `src` sub folder: the node
   includes `"src/CompLensCore.h"`.)
2. Copy `Scripts/complens_loader.js` to `<Project>/Scripts/`.
3. In HISE: "Compile networks as dll" (restart HISE if the DLL was not
   reloaded). The node appears as `project.CompLensComp`.
4. Add the node to the DSP network of a Script FX module. Give the network and the
   node ids you will use in the script (the node id defaults to `CompLensComp1`).
5. The node editor shows a SliderPack widget and a DisplayBuffer widget, each with
   a slot button. The SliderPack **must** be an external slot (`Add new external
   SliderPack`, first one is Slot #1); set the DisplayBuffer to an external slot
   too (section 5). An embedded (internal) pack never loads in a hardcoded
   export: the compiled `data::embedded` / matrix paths pass `ExternalData` with
   `obj == nullptr` (`snex_ExternalData.h` ~1236, ~1352) and the node returns
   early on `obj == nullptr`, which is a silent pass-through.

## 3. Produce the node file

From `compressor-lab` (use the environment that has the `complens` requirements):

```text
python -m complens export model.json --out <dir> --name bus_auto --node
```

This writes `<dir>/bus_auto.node.json` next to the usual C++/SNEX/XML exports.
Format: `{"format": "complens-node", "version": 2, "name", "profile", "data": [337 floats],
"parameters": {...12 knobs...}}`. `complens analyze ... --export --node` writes it to
`<out>/hise/<name>.node.json` as well.

## 4. Load a model from script

```javascript
include("complens_loader.js");

const var nodeFile = FileSystem.getFolder(FileSystem.Documents).getChildFile("bus_auto.node.json");

// processor id of the Script FX, external SliderPack slot index, file, node location
CompLens.loadModel("CompLensFX", 0, nodeFile,
                   {"network": "CompLensNet", "node": "CompLensComp1"});
```

`loadModel(processorId, sliderPackIndex, source, options)`:

- `source`: a File object, an already parsed object, or a string path (absolute,
  or relative to the UserPresets folder). `loadModelFromString(...)` takes the JSON text.
- It checks `format == "complens-node"`, `version == 1` with `data.length == 335` or
  `version == 2` with `data.length == 337`,
  resizes the SliderPack (`setNumSliders`) and calls `setAllValues(data)`, then sets
  each entry of `parameters` on the node by name.
- `options.network` / `options.node` are required for the knobs: a node's
  parameters are reached through the DSP network
  (`Engine.getDspNetworkReference(processorId, networkId).get(nodeId).getParameter(name).setValue(v)`),
  not through `setAttribute`, which only sees the network's root parameters. Without
  `options`, only the data is loaded and a message is printed; the current knob
  values then override the model defaults (section 1), so always pass `options`.
- `options.network` must be the exact network id: `Engine.getDspNetworkReference`
  raises a script error when the processor exists but the network id does not
  (`ScriptingApi.cpp` 2518-2523), and no script API lists network ids, so the
  loader cannot check first. A missing `source` (e.g. a file that was not found)
  is rejected with a message.
- It returns `true` on success.

Root-parameter path (plugins). After "Replace with Hardcoded modules" the node is
no longer reachable from script (`getDspNetworkReference` returns undefined), so
in a real plugin make one network root parameter per node parameter (same
names), and set them through the effect:

```javascript
// in onInit
CompLens.loadModel("CompLensFX", 0, nodeFile, {"rootParameters": true});
// or an explicit map name -> root parameter index:
// {"rootParameters": {"Threshold": 1, "Ratio": 2, ...}}
```

With `true` the loader calls `Synth.getEffect(processorId)`, then
`effect.getAttributeIndex(name)` and `effect.setAttribute(index, value)`
(the root parameters need the same names and ranges as the node parameters;
`ScriptingApiObjects.cpp` 3544-3550 and 3518-3524; `Synth.getEffect`
`ScriptingApi.cpp` 6060-6087, onInit only: outside onInit, or for an unknown id, it raises a script error). For a Script FX the root parameters
are exposed through `withDynamicParametersFromNetwork`
(`DspNetwork.cpp` 1965-1991) and forwarded because `forwardControls` defaults to
true (`DspNetwork.h` 842). **Verify in HISE** that this works for the hardcoded
effect and that root parameter names with spaces ("Stereo Link") resolve; if not,
pass the index map.

Index mapping if you wire the knobs yourself: the parameter order is the table in
section 1; indices are the parameter positions of the node.

## 5. GR meter

The node writes the minimum linear gain of every block (1.0 = no reduction) into
DisplayBuffer 0. Wiring follows `plugin-template/docs/manual/12-custom-node-meters.md`
(section 3) and `11-meters.md`:

1. In the node editor, click the slot button of the display buffer widget and
   choose `Add new external DisplayBuffer` (or an existing slot). Two nodes must not
   share a slot.
2. In the designer, set the meter panel's `meterSource` to the Script FX that holds
   the network, pick `Gain reduction - slot N` in `meterData` (a custom node lists
   both Gain reduction and Level entries; pick Gain reduction), `meterMode =
   GainReduction`, `meterRangeMin = 0`, `meterRangeMax = 20`.
3. Keep the slot number the same after "Replace Scriptnode modules with Hardcoded
   modules" and in the export.

Modulation output: the node is a mod node (drag from the modulation dragger). The
value is the block minimum gain, normalised 0..1, **1.0 = no reduction** (the
opposite sense of `updown_comp`'s output, which is 1 - gain). Invert it if the
target expects "amount of reduction".

## 6. External sidechain

Node side (in the source): with SC Source = External and at least 3 channels the
detector reads channel 2 (and channel 3 if there are 4; with 3 channels channel 2
is a mono key). With fewer channels the detector uses the input. Audio is always
processed on channels 0/1 (mono if the network has 1 channel); channels 2 and up
pass through unmodified. `getFixChannelAmount()` is not defined on purpose, so
the node accepts any channel count (OpaqueNode stores -1 when it is absent,
`OpaqueNode.h` 167-170).

How a Script FX feeds channels to a network (verified in `hi_scripting`,
`ScriptProcessorModules.cpp`, `JavascriptMasterEffect`):

- The Script FX has a routing matrix. `connectionChanged()` (860-882) collects the
  source channels that have a connection, in ascending order, and sets the
  network's channel count to that number (`n->setNumChannels`).
- `renderWholeBuffer()` (1072-1140): when exactly 2 channels are connected the
  normal effect path runs; otherwise it builds a buffer from those source channels
  (`channelIndexes`) and calls the network on it. The buffer points into the host
  buffer, so channels the node does not change stay as they were.

So the 4-channel setup is: connect source channels 0, 1, 2 and 3 in the Script FX's
routing matrix; the network then sees 4 channels (main L/R = 0/1, key L/R = 2/3).
Script equivalent: `Synth.getRoutingMatrix("CompLensFX")`, `setNumChannels(4)`,
`addConnection(i, i)` for i = 0..3 (the Script FX matrix allows up to
`NUM_MAX_CHANNELS` connections, `setNumAllowedConnections` at line 820).

**Not verified** (to be confirmed in HISE, see the test plan):

- Whether the Script FX matrix can be resized to 4 channels in the UI/script
  (`setNumChannels` reports "Can't resize this matrix" if resizing is not allowed;
  the synth class enables it, the master-effect class was not checked).
- How the key audio reaches channels 2/3 of the parent chain. HISE has a routing
  effect (`RouteFX`) that sends a bus to other channels; the exact module chain
  (send from the key track, receive on channels 3/4) was not traced.
- In an exported plugin the plugin must have more than 2 channels:
  `HISE_NUM_PLUGIN_CHANNELS` / `HISE_NUM_FX_PLUGIN_CHANNELS` (`hi_core.h` 211-224),
  and the DAW must offer the sidechain input. Not tested here.

## 7. Test plan (run in HISE)

1. Compile: "Compile networks as dll". Expect no error. `handleHiseEvent` is
   present (OpaqueNode::create binds it unconditionally), so a compile error
   mentioning it means something else is wrong. Likely trouble spots are
   the mixed SliderPack + display buffer node and `DataTryReadLock` usage;
   report the first compiler error.
2. Add `project.CompLensComp` to a Script FX network; confirm both widgets appear
   and the 13 parameters show with the names in section 1.
3. Set the SliderPack to external Slot #1, the display buffer to an external slot.
4. Load `bus_auto.node.json` (`python -m complens export
   validation_runs/bus_auto/analysis/model.json --out <dir> --name bus_auto --node`)
   with `CompLens.loadModel(...)`. Check the console for messages and that the
   knobs moved (Threshold about -32 dB, Ratio about 4.15, SC HPF about 163 Hz for
   that model).
5. Play a loud signal: the GR meter moves, the modulation output moves (connect it
   to a knob or a `control.pma`), and gain reduction is audible. Try Bypass.
6. Load another model while audio plays: no click/crash, new knob defaults.
7. External key: connect 4 channels (section 6), set SC Source = External, feed a
   key on channels 2/3. Compression follows the key, not the program. With SC Source
   = Input it follows the program. Channels 2/3 come out unchanged.
8. Save and reload the HISE project / a preset: model and knobs restored.
9. Export the plugin (hardcoded network) and repeat 4, 5 and 8: meter moves, model
   loads. After "Replace with Hardcoded modules" the loader cannot set node
   parameters (`getDspNetworkReference` returns undefined): expose the knobs as
   network root parameters and load with `{"rootParameters": true}` (section 4),
   the SliderPack being an external slot. This mixed node (SliderPack + display buffer) is untested in compiled
   networks (manual 12, 2b); if the model does not load or the meter is dead in
   the export, report it together with the exported network file.
10. Optional: A/B against the Python render of the same model
    (`python -m complens render model.json in.wav out.wav`); the core should match
    within float tolerance.

Known limits:

- The model check runs on the audio thread once per block (a 1.3 kB compare of the received length, 335 or 337 floats; trailing sliders beyond the declared length are ignored).
  A new pack content is decoded only when it is unchanged across two consecutive
  checks (second process call; 2 x 256 frames in frame mode), so a half-written
  pack (the loader writes while the audio thread reads) is not decoded.
- No denormal flush in the core: it relies on HISE's `ScopedNoDenormals`.
- SC HPF / SC LPF knobs do nothing if both model filter slots are other kinds
  of filter.
- The Release knob does nothing in dual / auto / program release modes when the
  model's release_ms is about 0.
- Release law (format v2): in single and program modes a model may carry a linear
  release rate `release_lin_db_s` (dB/s) next to the exponential tau; the core
  applies both (exponential step, then minus rate/sr, clamped at the target, only
  after hold). The Release knob scales the model's `release_ms` family by
  `knob / release_ms`: tau scales by s and the linear rate by 1/s, so the whole
  release stretches in time. Dual / auto ignore the linear rate. Fitted
  linear-dominant models can have release_ms ~72000 ms, hence the knob range up
  to 1,000,000 ms (centre 300 ms). The Release default in the .node.json is the
  model's release_ms, not clamped to 10000.
- Audio channels are capped at 2 (channels 2 and up pass through).
- `processFrame` works (1-sample blocks) but is slow; use block processing.
- Parameters are written from the message thread without a lock, like the other
  nodes in this workspace.
