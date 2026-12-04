# HISE integration

CompLens produces two deployment forms:

1. **SNEX node + scriptnode network** - the recommended path. HISE compiles
   SNEX to native code during export, so it is fast and does not require a
   custom HISE build.
2. **Portable C++17 header** - for a custom HISE C++ node, a project DLL, or
   another host. This is the leanest option if you already have a C++ build
   workflow.

Both implement the same fitted model.

## Option A: SNEX node and network

### Files

After `complens analyze ... --export`, the `hise/` folder contains:

```
UniversalCompressor.h       portable C++ core (not used by the SNEX path)
universal_compressor.h      SNEX node header
universal_compressor.xml    scriptnode network
```

### Install

1. Copy `universal_compressor.h` into your HISE project:

   ```
   <Project>/DspNetworks/CodeLibrary/snex_node/universal_compressor.h
   ```

   Create the `snex_node` folder if it does not exist.

2. Copy `universal_compressor.xml` into:

   ```
   <Project>/DspNetworks/Networks/universal_compressor.xml
   ```

3. Reload the project or reopen the DSP network list in HISE. The network
   should appear as `universal_compressor`.

4. Open the network. The node is a `core.snex_node` with
   `ClassId = universal_compressor`. Compile it. If HISE reports a compile
   error, open the SNEX editor for the node and check the error line.

### Using it as an effect

The network is a `container.chain` with one stereo SNEX node. Load it into a
Scriptnode FX / Hardcoded Master FX module in your HISE project, or nest it
inside your existing master chain. The node processes up to two channels. Mono
input is duplicated internally for detection but only channel 0 is written.

### Parameters

The default `clone` profile declares these parameters in order. The order must
match the `setParameter<P>` indices in the SNEX header.

Profiles change the list. `la2a` exposes Input Drive, Peak Reduction and Output
Gain only. `fairchild` exposes Input Drive, Threshold, Ratio, Attack,
Release/Time Constant, Output Gain and Stereo Mode. `fet` and `vca` expose their
usual control sets. See `complens/profiles.py` for the canonical definitions.

| Index | ID | Range | Notes |
| --- | --- | --- | --- |
| 0 | Threshold | -60..0 dB | detector-domain threshold |
| 1 | Ratio | 1..40 | gain-computer ratio |
| 2 | Knee | 0..36 dB | soft-knee width |
| 3 | Attack | 0.01..500 ms | one-pole time constant |
| 4 | Release | 1..10000 ms | one-pole time constant |
| 5 | Makeup | -36..36 dB | constant output gain |
| 6 | Mix | 0..1 | dry/wet |
| 7 | Detector | 0/1 | 0 peak, 1 RMS |
| 8 | Topology | 0/1 | 0 feed-forward, 1 feedback |
| 9 | SC HPF | 20..2000 Hz | sidechain high-pass |
| 10 | SC LPF | 200..20000 Hz | sidechain low-pass |
| 11 | Stereo Link | 0..3 | 0 max, 1 mean, 2 independent, 3 sum (appended, so old values keep their meaning); default = the fitted link |
| 12 | Output Drive | 0..12 | 0 disables the saturator |
| 13 | GR Distortion | 0/1 | gain-reduction distortion off / on; default = the model's `gr_dist_enabled` |
| 14 | Analogue Stereo | 0/1 | per-channel component-tolerance variant off / on; default = the model's `analog_stereo` (off) |

`GR Distortion` and, after it, `Analogue Stereo` are appended to the end of every profile (`la2a`,
`fairchild`, `fet` and `vca` too), so existing indices do not change; in the `clone` profile they
are indices 13 and 14. The
`fairchild` Stereo Mode control also covers four values (0 Linked, 1 Dual Mono, 2 Independent,
3 Sum). In the scriptnode `CompLensComp` node the toggles are parameters 14 (GR Distortion, see the
Revision 8 section below) and 15 (Analogue Stereo, see the Revision 9 section), because that node
has Bypass (12) and Release Type (13) in front of them.

If HISE does not create the parameter controls automatically, add them in the
SNEX parameter editor in exactly this order. The `ClassId` and `struct` name
must both be `universal_compressor`.

The profile order is stable. Model-v2 release values are hidden baked
parameters, not new user controls: `releaseMode`, `releaseAuto`,
`releaseFastMs`, `releaseSlowMs`, `releaseMemoryMs`, `releaseAutoDepth` and
`releaseAutoCurve` are set from `model.json` and are not added to the profile
table. A generated export from an auto-release model therefore still has the
same 15 clone controls (or the smaller profile set); only the baked DSP state
changes. Hysteresis (`hysteresis_db`) is baked too and has no control.

For a native wrapper, `UniversalCompressor::setParameter(int, float)` uses the
same index order, so it can be bound directly to a HISE parameter array.

### Hysteresis, GR distortion and the stereo link (Revision 8, node format version 4)

- **Hysteresis**: a play (backlash) operator of width `hysteresis_db` = h (dB) on the detector
  level in dB, per channel, after the stereo link and before the gain computer:
  `lvl_eff = min(max(lvl_eff, lvl_db - h/2), lvl_db + h/2)`, initialised to the first
  sample's level. It applies to every topology and release mode and is baked (no control).
  h = 0 is the unchanged code path. Models written before Revision 8 carry a non-zero
  `hysteresis_db` that was only the analyser's apparent staircase loop (it includes slow release
  and memory); on load it is migrated to `apparent_hysteresis_db` (reported only, never
  applied) and `hysteresis_db` becomes 0, so those models render as before. Only a fitted value
  (`hysteresis_fitted: true`, written by the hysteresis fit) is applied.
- **GR distortion**: in the gain cell with `v = g * x` (the gain-reduced signal before makeup,
  mix and the output stage) and G the current GR in dB (>= 0): `c2 = k2[0]*G + k2[1]*G^2`,
  `c3 = k3[0]*G + k3[1]*G^2`, `d = c2*v^2 + c3*v^3`; `d` passes a one-pole DC blocker at
  `gr_dist_dc_hz` (default 5 Hz) and the cell output is `v + d`. For a sine of amplitude A at the
  cell, the relative H2 is `c2*A/2` and the relative H3 is `c3*A^2/4`. A feedback detector
  observes `v` (without `d`). The runtime parameter **GR Distortion** (0 off / 1 on, default
  `gr_dist_enabled`) switches it; off, or all coefficients 0, leaves the output unchanged. A
  toggle clears the DC tracker, so it leaves no offset. In `UniversalCompressor` (Python) the
  setter is `set_gr_dist(bool)`.
- **Stereo link values**:

  | mode | SNEX / C++ headers and profiles | scriptnode node and node format |
  | --- | --- | --- |
  | max | 0 | 0 |
  | mean (RMS of the channels) | 1 | 1 |
  | independent | 2 | 3 |
  | sum (sum of the channel levels) | 3 | 2 |

  The headers keep the older 0 max, 1 mean, 2 independent and append sum as 3 (earlier
  exports mapped sum to 2, i.e. to independent: fixed). The runtime node keeps its own
  order 0 max, 1 mean, 2 sum, 3 independent (`node_format.STEREO_LINK`, the parameter value
  names in `CompLensComp.h`); `export_stereo_link()` in `profiles.py` is the header order.
- **Node format version 4** (545 floats) = version 3 + `[count (7), hysteresis_db,
  gr_dist_enabled, k2[0], k2[1], k3[0], k3[1], dc_hz]` (`node_format.GRD_FIELDS`). The encoder
  writes the lowest version that holds the model: 2 (no release behaviours), 3 (with
  behaviours), 4 when `hysteresis_db > 0` or the GR distortion is used (enabled or any
  coefficient non-zero); `encode(p, version=4)` forces it. Versions 1 to 3 still decode and
  load. `CompLensComp.h` and `complens_loader.js` accept 335, 337, 537 and 545 floats; the node
  parameter **GR Distortion** is index 14 (after Release Type 13) and the file's `parameters`
  holds its default for a version 4 model.

### Analogue Stereo (Revision 9, node format version 5)

A real stereo unit is built from parts that are only equal within their tolerance, so L and R do
not compress exactly the same. The model can carry a per-channel component-tolerance variant:
`analog_offsets` = `{"L": {...}, "R": {...}}` with nine terms, made by
`complens/analog_stereo.py` (`make_offsets(model, tolerance, seed)`, `apply_variant(...)`) from a
part tolerance (0 < t <= 5 %) and an integer seed through the circuit (a 5 % part is not 5 % on
every parameter; see `docs/wizard-design.md`, "Revision 9", for the table). The variant is off by
default: the runtime parameter **Analogue Stereo** (0 off / 1 on, default = the model's
`analog_stereo`) switches it. With the switch off, or a model without offsets, the output is
bit-identical to a model without them. The mean of L and R is the measured model (dB terms
sum to 0, factors multiply to 1).

| term | unit | acts on |
| --- | --- | --- |
| `threshold_db` | dB | added to the channel's level in dB after the link and the hysteresis, before the gain computer |
| `gr_scale` | factor | the gain cell applies `gr_scale * GR` (also in the GR distortion, the auto makeup and the signal a feedback detector sees); the reported GR is the applied one |
| `gain_db` | dB | added to the output gain |
| `attack_scale` | factor | every attack-type time: `attack_ms`, `opto_charge_ms` |
| `release_scale` | factor | every release-type time: `release_ms`, the tau values of `release_taus_ms`, `release_fast_ms`, `release_slow_ms`, `release_memory_ms`, `hold_ms`, `opto_release_ms`; the linear rates (`release_lin_db_s`, `opto_lin_db_s`) are divided by it |
| `detector_scale` | factor | `rms_window_ms` and `detector_release_ms` of the channel's detector (before the link) |
| `gr_dist_scale` | factor | multiplies `gr_dist_k2` and `gr_dist_k3` |
| `drive_scale` | factor | multiplies the tanh output drive |
| `hyst_scale` | factor | multiplies `hysteresis_db` |

Channel 0 of a stream with two or more channels is L and channel 1 is R; a mono stream and
channels beyond the second use no offsets. The seed and tolerance are stored in the model
(`analog_seed`, `analog_tolerance`) so a variant can be re-rolled; the DSP uses only the stored
offsets and needs no random numbers. In `UniversalCompressor` (Python) the switch is
`set_analog_stereo(bool)` (a change rebuilds the per-channel ballistics coefficients; the
states carry over).

- **Node format version 5** (567 floats) = version 4 + `[count (21), enabled, tolerance, seed,
  9 x L, 9 x R]` (the nine terms in the order above, `model.ANALOG_TERMS`). The encoder writes
  version 5 only when the model has `analog_offsets` (every other model is encoded exactly as
  before); `encode(p, version=5)` forces it (a neutral block for a model without offsets).
  Versions 1 to 4 still decode and load. `enabled` is the default of the node parameter; the
  seed is informational (a float32, exact below 2**24). `CompLensComp.h` and
  `complens_loader.js` accept 335, 337, 537, 545 and 567 floats; the node parameter
  **Analogue Stereo** is index 15 (after GR Distortion 14) and the file's `parameters` holds its
  default for a version 5 model.
- The generated SNEX / C++ headers expose the **Analogue Stereo** parameter (the last index of
  every profile). A model with `analog_offsets` gets the variant **baked in as constants** (the nine
  terms of L and R) and renders it while the switch is on, in both headers: the detector, threshold,
  attack / release coefficient sets (one set per channel, plain and extended release code, program
  tables, hold, linear release, the opto branches), `gr_scale`, gain, GR distortion, drive and
  hysteresis act exactly where they do in the runtime node (`CompLensCore.h`) and in Python. The
  parameter switches the variant at run time (the channel states carry over; the applied GR and gain
  step when it changes); channel 0 is L, channel 1 is R and a mono stream uses no offsets. With the
  switch off the single (shared) model runs: the output is bit-identical to the header of the same
  model without offsets, and a model without offsets generates exactly the text it did before
  (apart from the appended parameter). In the SNEX header the member `geOut0` / `geOut1` is the GR
  the gain cell applies (`gr0` / `gr1` stay the unscaled state); in the C++ header
  `getGainReductionDb()` is the mean of the applied GR of the two channels.
- C++ core and Python agree: `tools/cpp_parity/rev9_parity.py` (GR RMS <= 0.05 dB, output RMS
  <= -80 dB relative to the output, every release mode, the four links, hysteresis / GR
  distortion / tanh / RMS detector; switch off bit-identical to the version 4 build). The same
  script (`--what headers`) tests both generated headers, SNEX compiled as plain C++ against a small
  shim (`header_snex_shim.h`; not HISE's compiler, so the SNEX JIT itself is untested), on models
  reduced to what the headers reproduce exactly, with GR RMS <= 0.05 dB and output <= -70 dB (the float32 headers are already
  near -74 to -84 dB without offsets), plus bit-identity of the
  switch off and of a mono stream.

### Release behaviours (node format version 3)

A model may carry up to three release behaviours (`release_behaviours` in the model:
`fixed`, `auto`, `opto`; `release_default` names the one that is active at load). The
export then replaces the Release time control by a discrete **Release** selector: one
value per behaviour, measured behaviours first, inferred ones labelled (for example
`Fixed (measured)`, `Auto (measured)`, `Opto (inferred)`; the names are listed in
README.txt and, for the scriptnode node, in the `release` entry of `*.node.json`). A
model with a single behaviour keeps the Release time control and its output is
unchanged, except that a model using a linear release, a hold in the SNEX header or a
program release table now generates the extended code (single behaviour) so that it
matches the C++ core.

- Generated headers: `setParameter` for the selector calls `setReleaseBehaviour(index)`
  (C++ header) / the same method in the SNEX struct.
- scriptnode node (`CompLensComp`): the selector is parameter 13, **Release Type**
  (`Release` is already the ms knob there; `GR Distortion` follows as parameter 14). The Release knob scales the release time
  constants of every behaviour by Release / (model Release); the Attack knob is scaled by
  the block attack / model attack. `complens_loader.js` accepts versions 1 to 4 and
  `getReleaseBehaviours(doc)` returns the names.
- State at a switch (no gain step is added by the switch itself): single sets the gain
  reduction and clears the hold; dual splits it as fast = g*f, slow = g*(1-f); legacy
  auto sets fast, slow and memory to g; opto carries and rescales the branch states when
  the old behaviour is opto with the same structure, else distributes g over the branches
  (sum form g*w_i/sum(w), max form g*w_i/max(w)).
- Carry-over notes: a sum-to-max (or max-to-sum) opto switch with the same structure keeps and rescales
  the branch states, and with them the dose and history state, so there is no step but the release
  speed after the switch is that of the new form. Switching during a hold ends the hold (the new
  behaviour starts with hold = 0).
- Attack: every behaviour block carries its resolved attack (a block without its own override
  inherits the model's top-level attack when the file is written). The Attack knob scales it by
  block attack / default attack and is kept across switches, in the core and in both generated
  headers.
- Switch index: an out-of-range index is clamped to 0 .. count-1 (Python, CompLensCore and both
  headers alike); an unknown name raises ValueError in Python.
- Header precision: the extended generated code computes the release coefficient and the
  release recursion in double. The header parity tolerance is 0.02 dB for the whole-file maximum.
- The opto state is kept in double precision in the generated code (float32 stalls the
  slow branches).
- Parity: `tools/cpp_parity/release_parity.py` renders wizard probe audio through the
  Python model, `CompLensCore.h` (MSVC) and the generated headers (`--headers cpp|snex`;
  the SNEX header is compiled as plain C++ through `header_snex_shim.h`).

### Compiling to C++

For a release build, use HISE's network compiler / `compile_networks` workflow.
SNEX is translated to C++ and then compiled with the project. This is the
efficient deployment path: there is no JIT and no interpreter at run time.

### Troubleshooting

- **Class not found**: the header file name and `ClassId` must match the struct
  name, and the file must be in `CodeLibrary/snex_node`.
- **Parameter order wrong**: reorder the XML parameters to match the indices in
  the table above.
- **No sound**: check the network is inside a stereo container and the node is
  not bypassed. The SNEX node writes only the channels it receives.
- **Compile error on `Math`**: HISE builds older than the current develop branch
  may use a different SNEX math surface. The generated code uses only
  `Math.exp`, `Math.log10`, `Math.pow`, `Math.sqrt`, `Math.tanh`, `Math.max`,
  `Math.cos` and `Math.sin`, all of which are present in current HISE.

## Option B: portable C++ core

`UniversalCompressor.h` has no JUCE dependency. It is a normal C++17 class:

```cpp
#include "UniversalCompressor.h"

complens::UniversalCompressor comp;

void prepare(double sampleRate)
{
    comp.prepare(sampleRate, 2);

    complens::Parameters p = comp.getParameters();
    p.thresholdDb = -20.0f;
    p.ratio = 4.0f;
    p.kneeDb = 6.0f;
    p.attackMs = 5.0f;
    p.releaseMs = 120.0f;
    comp.setParameters(p);
}

void process(juce::AudioBuffer<float>& buffer)
{
    comp.processBlock(buffer.getArrayOfWritePointers(),
                      buffer.getNumChannels(),
                      buffer.getNumSamples());
}
```

For HISE, wrap it in a custom `HiseDspBase` node (or a project DLL effect) and
forward `prepare` and `process`:

```cpp
void prepare(PrepareSpecs ps)
{
    comp.prepare(ps.sampleRate, ps.numChannels);
}

template <typename ProcessDataType> void process(ProcessDataType& data)
{
    comp.processBlock(data.getRawDataPointers(),
                      data.getNumChannels(),
                      data.getNumSamples());
}
```

The exact HISE node boilerplate depends on the HISE version and the node type
you derive from. The generated header is deliberately independent of that
boilerplate so it can be dropped into whichever wrapper you use.

### C++ performance notes

Measured on this development machine (MSVC 2022, `/O2 /std:c++17`, 48 kHz,
stereo, BUSTERse model with a 64-point curve and one sidechain high-pass):
20 s of programme material in 0.052 s, or about 384x realtime / 0.26 % of one
core. The compiled output matched the Python reference to float32 precision
(correlation 1.0, maximum absolute error 8.4e-5). This does not include a HISE
wrapper or host buffer copy, so treat it as the cost of the core itself.

The SNEX path was also compiled with the HISE 2024 build in this workspace and
measured through the compiled network DLL: 337x realtime in 512-sample blocks
(0.30 % of one core), 400x for a single large block. It matched the Python
reference with correlation 0.99996 and maximum error 0.0106. The generated node
includes the `handleHiseEvent` and `processFrame` callbacks and unique node IDs
that this HISE build requires.

- One detector calculation per linked frame, not per channel.
- No allocation in `processBlock`.
- One `log10` and one `pow` per sample per channel. If this is measurable in
  your profile, replace them with a dB lookup table or a fast `exp2`/`log2`
  approximation; the rest of the algorithm is unchanged.
- The gain curve is a 64-point table with linear interpolation. The linear
  search is not a bottleneck at the measured headroom; a binary search or a
  denser precomputed table is a straightforward upgrade on a low-power target.
- The sidechain supports up to two biquads.
- The output stage supports tanh, hard clip, or a table.

## Which path is more efficient?

**Native C++ header** is the most efficient: no node wrapper, no scriptnode
dispatch, and the compiler can inline the whole per-sample path.

**SNEX** is close. HISE's C++ exporter turns the SNEX node into C++ and compiles
it with the plugin. For most compressors the difference is below the noise
floor of a profiling run. SNEX is much easier to deploy and update, so it is the
default recommendation.

One accuracy note: the SNEX node implements the output stage as a `tanh`
saturator. If the fitted model contains a measured output-stage table (for
example from a bypass capture), the native C++ header reproduces that table
exactly; the SNEX node approximates it with the fitted drive. Use the C++ path
if the output-stage shape is essential.

Use the native header when:

- you already maintain a custom HISE C++ node or project DLL;
- you need to avoid the SNEX wrapper for CPU or code-size reasons;
- you want to share the same core with a non-HISE host.

Use SNEX when:

- you want a drop-in network without rebuilding HISE;
- you want to iterate on the model in the HISE editor;
- you want HISE's network compiler to bake the final code into the plugin.

## Signal chain placement

The model includes its own makeup gain and output stage. Place it where the
original compressor sat:

- before the cabinet/IR if the original was a pedal;
- after the amp if the original was a studio compressor;
- in the master chain if the original was a bus compressor.

If the original unit's gain staging is part of the sound, capture it with the
same input and output levels you intend to use. The model's `makeupDb` is a
constant fitted from the probe; it is not an automatic gain compensation that
tracks reduction.

## Presets and parameter smoothing

The generated C++ class applies parameter changes immediately. HISE's parameter
system may already smooth modulation. If you hear zipper noise, add a one-pole
smoother around threshold, ratio, attack, release and makeup in the wrapper.
The audio path itself does not allocate or lock.

## Licensing

The generated code is yours to use in your project. HISE itself is GPLv3 or
commercial; the generated SNEX header and C++ core do not change that.
