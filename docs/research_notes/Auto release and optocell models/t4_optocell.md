# T4 / T4A / T4B optical attenuator (LA-2A, LA-3A): EL panel + CdS/CdSe photocell physics and measured dynamics

Scope note: about 15 tool calls. The richest source is the Huddersfield thesis (Stroe, 2018), which has bench measurements of release versus burst duration. Universal Audio pages (blog, webzine, help) returned 404/403, so UA-specific facts rest on Wikipedia, a manual block-diagram page and search summaries. Several key numbers (gamma, trap kinetics, cell count, LA-3A, T4A vs T4B) could not be sourced and are listed under Gaps rather than invented. Local text extractions of the PDFs are in the session scratchpad (thesis.txt, vactrol.txt).

Thesis URL used throughout: https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF (referred to as "Stroe thesis").

## 1. Construction: EL panel drive, number of photocells, resistance-to-gain mapping

### Takeaway
The T4 is an EL panel (driven by a high-voltage tube stage from the side-chain) facing CdS photoresistor(s); the cell resistance is the bottom leg of a divider, so more light gives lower resistance and more attenuation. One secondary report says the T4 holds two CdS cells (gain + meter); Wikipedia mentions one. LA-2A-specific EL drive and afterglow numbers were not found.

### Cited Findings
- Gain reduction comes from an electroluminescent panel driven by the incoming audio level working with a cadmium sulfide photoresistor, called the "T4 cell"; it derives from J. F. Lawrence's early-1950s optical sensors (JPL/Caltech, Titan programme) — [Wikipedia: LA-2A](https://en.wikipedia.org/wiki/LA-2A_Leveling_Amplifier)
- The photocell is the bottom leg of a voltage divider in the gain-reduction path (lower resistance lowers the divider output, so less gain). The EL panel is described as "essentially a night-light": the larger the applied signal, the brighter it glows. The T4 performs both level detection and gain control. — [LA-2A manual block-diagram page (manualsonline, p.13)](https://manualsonline.com/manuals/mfg/inova/la2a.html?p=13)
- Search summary of a UA-related page: the T4 is an EL panel plus dual CdS photoresistors, one controlling gain reduction and the other the VU meter in GR mode. Page itself returned 404 on fetch; treat as unverified, and Wikipedia mentions only one photoresistor — [UA webzine (not retrievable)](https://www.uaudio.com/webzine/2003/july/text/content4.html); [Wikipedia: LA-2A](https://en.wikipedia.org/wiki/LA-2A_Leveling_Amplifier)
- Drive circuit: the EL panel is a high-impedance, low-current capacitor-like device needing high AC voltage, so a pentode driver (after a 12AX7 stage) drives it. The thesis builder says the panel needs "around 60 V RMS to operate efficiently" (the same chapter mislabels it "low impedance"; chapter 2 correctly says high impedance) — [Stroe thesis, ch. 2.1 and 5.1](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF)
- Generic EL panels (not LA-2A-specific): 50-500 V, 60-6000 Hz operating range (Strock 2014); brightness rises with voltage and frequency; colour shifts toward blue at high frequency. The thesis states it is unknown whether LA-2A panels were modified for wider bandwidth — [Stroe thesis, 3.2.2](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF)
- EL phosphor afterglow (prolonged emission decay after voltage removal) depends on the activator (Yano and Nagano 2001, cited). The thesis speculates it contributes to smooth release curves but gives no measured afterglow time — [Stroe thesis, 3.2.2](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF)
- EL panel brightness declines with operating time (Whelan 2013, Surelight, cited), offered as the reason GR meters on EL compressors need re-trimming — [Stroe thesis, 3.2.2](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF)
- Measured: panel brightness is frequency dependent, so gain reduction increases with signal frequency at fixed amplitude (green panel, swept sine) — [Stroe thesis, 6.5](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF)
- Parts used in the originals and clones (Table 2.1, via Sobczyk): UA/UREI used a GSI EL panel with a Silonex NSL-02-042; IGS used a no-name panel with Clairex CL-505L or Silonex NSL5910 — [Stroe thesis, 2.2](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF)
- Static curve of a comparable CdS cell, VTL5C3: ON resistance about 30 kohm at 1 mA, about 5 kohm at 10 mA, about 1.5 kohm at 40 mA (units garbled in extraction; magnitudes plausible); slope R(0.5 mA)/R(5 mA) = 20 (typ. 18.7-20); dynamic range 72-75 dB; cell capacitance 5 pF — [PerkinElmer VTL5C3/5C4 datasheet (qsl.net copy)](https://www.qsl.net/wa1ion/vactrol/vactrol.pdf)

### Inferences
- Divider gain G = Rcell / (Rseries + Rcell), so dB gain reduction is about linear in log(Rcell) once Rcell is well below Rseries; log-resistance or log-conductance is a natural model state.
- The VTL5C3 slope of 20 per decade of LED current gives R ~ I^-1.3 (derived from the datasheet, not a published T4 gamma).
- The EL panel is a capacitive load that emits on each AC half-cycle of the audio-frequency drive, giving a level-detecting light output with frequency-dependent gain; the photocell then integrates it, so the T4 is detector plus gain element in one part.

### Gaps
- Actual LA-2A EL drive voltage/current and measured panel afterglow time constant: not found.
- Cell count (one vs two): conflicting, no primary source.
- LA-3A: nothing found.

## 2. Photoresistor physics: law, rise vs decay, light-history memory, temperature

### Takeaway
CdS/CdSe photoconductors are polycrystalline films with high photoconductive gain; turn-on is fast and turn-off slow and multi-stage (trap-limited recombination), so release lengthens with prior illumination level and duration. Resistance depends on history by about 1.05-1.6 at normal levels (up to 5.5 for old types), more at low light. A CdS physics paper shows three decay regimes.

### Cited Findings
- Illumination causes a very fast resistance drop; darkness gives a slow gradual rise; both are non-linear (PerkinElmer figure) — [Stroe thesis, 3.1.1](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF)
- Manufacturers quote rise/fall as the time to 63 % (1-1/e) of final conductance — [Stroe thesis, 3.1.2](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF); one PerkinElmer-derived source gives response times at 1 fc of typically 5-100 ms (secondary copy, not fetched) — [PerkinElmer photocell introduction (Scribd)](https://www.scribd.com/doc/306913863/PhotocellIntroduction)
- Turn-off response 2.5-1000 ms, turn-on about 10 times faster; CdS about 140 ms reaction at 25 C; CdSe time constant under 20 ms; cooling below -25 C sharply raises response time (a Soviet cell reached about 4 s at -60 C) — [Wikipedia: Resistive opto-isolator](https://en.wikipedia.org/wiki/Resistive_opto-isolator)
- Memory: resistance depends on illumination history, drifts and stabilises within hours (weeks for high-sensitivity cells); Rmax/Rmin about 1.5-1.6 at 0.1 lux and 1.05-1.10 at 1000 lux for PerkinElmer; old low-resistance models up to 5.5 — [Wikipedia: Resistive opto-isolator](https://en.wikipedia.org/wiki/Resistive_opto-isolator)
- PerkinElmer light-history test: R_LH after about 24 h at 30 fc versus R_DH after 24 h dark; ratio larger at low light, negligible above a threshold; reversible; dark-adapted cells reach lower minimum resistance; high light lets cells light-adapt in minutes — [Stroe thesis, 3.1.2](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF); [PerkinElmer photocell introduction (Scribd)](https://www.scribd.com/doc/306913863/PhotocellIntroduction)
- PerkinElmer application note (via thesis): after light removal, resistance rises exponentially (about tripling in a couple of milliseconds) then roughly linearly with time — [Stroe thesis, 3.1.2](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF)
- Lawrence (1964, cited): return to dark approximates a log function when ohms are plotted against time; release depends on the gain reduction that occurred before — [Stroe thesis, 3.1.2](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF)
- Lawrence (1964, cited): attack is faster if gain reduction occurred in the previous 20-30 s; "around 10 us" for 50 % of reduction if previously active, "50 to 100 us" if not. The microsecond units look like a transcription error (likely ms); check the original — [Stroe thesis, 3.1.2](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF)
- CdS physics (arXiv 1806.01894): decay after illumination has three regimes: a fast initial drop (stretched exponential, thermally activated), a near-single-exponential middle stage (activation energy 0.55 eV), and a slow long-time tail (persistent photoconductivity). Read from search snippet only; lab material, not commercial cells — [arXiv:1806.01894](https://arxiv.org/pdf/1806.01894)
- Qualitative explanation in the thesis: more light creates more electron-hole pairs; recombination rate depends on n and p; unequal diffusion can slow recombination, so longer or brighter exposure lengthens recovery. Not a quantitative trap model — [Stroe thesis, 3.2](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF)
- Aging: PerkinElmer estimates about 10 % resistance increase per year; intermittent use slows it; aged cells give a less smooth release ("ripple") — [Stroe thesis, 3.1.1](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF)
- Temperature: VTL5C3 transfer curves are given after 24 h adaptation at 25 C, +50 C and -20 C; response times are specified after 24 h at 40 mA; low temperature slows response — [PerkinElmer datasheet](https://www.qsl.net/wa1ion/vactrol/vactrol.pdf)

### Inferences
- A state model needs a fast gain-reduction state (ms attack) plus a slow trap-population state charged by cumulative light dose and drained over seconds. The log-in-time tail suggests a distribution of trap time constants (stretched exponential or 2-3 exponentials), matching the three-regime CdS result.
- Memory in resistance terms is strongest at low light; in the compressor it shows as longer release after longer or heavier compression.

### Gaps
- No published T4 gamma. Datasheets define gamma as log(R at 10 lux / R at 100 lux) / log(10) (search snippet), but no per-cell number was retrieved.
- No commercial-cell trap parameters; the manufacturer decay-versus-history graphs are images that could not be extracted.

## 3. LA-2A published timing, burst-duration dependence, variants, aging

### Takeaway
Nominal figures: about 10 ms attack, about 60 ms to 50 % release, then 1-15 s to full release, program dependent (Wikipedia, unreferenced to a manual in the text retrieved). The only retrieved measurements (thesis, non-vintage parts) show release growing strongly with burst length and CdSe releasing up to about 15 times faster than CdS. T4A vs T4B was not resolved.

### Cited Findings
- Attack average 10 ms; release about 60 ms to 50 % and 1 to 15 s to full release depending on preceding program — [Wikipedia: LA-2A](https://en.wikipedia.org/wiki/LA-2A_Leveling_Amplifier)
- Ciletti and Hill (1999, cited): fast recovery followed by much slower recovery; under constant compression the release lengthens ("memory effect"). Sweetwater (2002, cited): two-stage release, second stage several seconds, tied to duration and intensity of light — [Stroe thesis, 3.1.2](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF)
- Measured release (ms, 63 % to full level) for 5 s / 1 s / 300 ms above-threshold bursts, same GR on all cells; EL panel driven by LA-2A-style tube driver (thesis Table 6.6). Extraction of the table is jumbled; some CdS row alignment is uncertain — [Stroe thesis, 6.4](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF):
  - CdS + green EL: 1600 / 1200 / 150
  - CdS + tape (reduced area) + green: 1350 / 320 / 150
  - CdS + red: 2200 / 1600 / (not clear)
  - CdS + old-modelled panel: 1560 / 580 / 90
  - CdSe + green: 60 / 30 / 18
  - CdSe + red: 260 / 30 / unmeasurable
  - CdSe + old-modelled: 130 / 32 / 16
- Measured attack (same table): 1st attack (63 % of GR) 65-500 ms, 2nd attack (63 % to full GR) 1.0-2.35 s; thesis states the cells have a two-stage attack. These are far slower than the nominal 10 ms, probably because of the rig's setup and the metric, so do not treat as LA-2A truth — [Stroe thesis, 6.4 and conclusions](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF)
- Thesis conclusions: CdSe releases up to about 15 times faster than CdS; CdS attack fastest with a green panel; CdSe + red was unexpectedly slowest; reducing CdS exposure area raised 1st attack by 16 ms but cut 2nd attack by about 500 ms — [Stroe thesis, 6.4 and 7](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF)
- Reference CdS vactrol timing: VTL5C3 turn-on to 63 % typ. 2.5 ms, turn-off to 100 kohm max 35 ms (after 24 h at 40 mA); older REV 3 sheet quotes 5 ms and 80 ms at 20 mA. VTL5C4: 6.0 ms and 1.5 s (to 100 kohm) — [PerkinElmer datasheet](https://www.qsl.net/wa1ion/vactrol/vactrol.pdf); [older sheet (Farnell)](https://www.farnell.com/datasheets/1674291.pdf)
- Moore, Till and Wakefield (2016, cited): the cell has program-dependent timing (fast release for transients, slower for steady state) and aging alters time constants — [Stroe thesis, 2.1](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF)
- A T4B replacement element is sold by Black Lion Audio; one buyer review says release is "way faster than the normal T4b" (anecdote) — [Thomann listing](https://www.thomann.de/ie/black_lion_audio_t4bla_opto_element.htm)
- A UA help article calls the cell the "T4A" and Sound On Sound's Golden Age Project review calls it "T4B"; sources do not distinguish them (search summaries only; UA page returned 403) — [UA help](https://help.uaudio.com/hc/en-us/articles/215779663); [Sound On Sound review](https://www.soundonsound.com/reviews/golden-age-project-comp-2a-audio-levelar)

### Inferences
- Model release as a fast stage (tens of ms) plus a slow stage whose time constant scales with accumulated light dose; thesis CdS data suggest about 8-10 times longer release going from a 300 ms to a 5 s burst.
- The published "1-15 s full release" fits the thesis range (about 0.1-2.2 s to full after 63 %), with the long tail not captured by the 63 % metric.
- Include a "worn" parameter set (about +10 %/year resistance, ripple).

### Gaps
- T4A vs T4B difference: not found.
- No UA/UREI-published release-vs-burst curves; the 1-15 s figure has no cited primary measurement.

## 4. LA-2A topology and controls

### Takeaway
The manual block diagram shows the side-chain fed from the input transformer, ahead of the gain element, i.e. feed-forward: the signal splits into the signal path (photocell divider into gain tube) and a side-chain (voltage amp, pre-emphasis, driver) that lights the EL panel. Peak Reduction sets side-chain drive, Gain is make-up, Compress/Limit changes the ratio.

### Cited Findings
- Input transformer feeds the side-chain and the gain-reduction circuit; the side-chain has a voltage amplifier, pre-emphasis filter and driver for the EL panel; after gain reduction come Output Gain, a two-stage output amp and the output transformer — [LA-2A manual page](https://manualsonline.com/manuals/mfg/inova/la2a.html?p=13). The fetch summary noted the page does not use the words feedback/feed-forward and the excerpt is truncated.
- Ciletti-schematic description: the input transformer secondary splits to the make-up gain valve grid and to the pentode drive amplifier feeding the EL panel; photocell value sets how much signal reaches the valve via the gain pot — [Stroe thesis, 2.1](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF)
- Controls: Peak Reduction sets side-chain gain (amount of compression); Gain sets make-up gain via a 12AX7; Limit/Compress switch changes the ratio; VU meter shows GR or output — [Wikipedia: LA-2A](https://en.wikipedia.org/wiki/LA-2A_Leveling_Amplifier)

### Inferences
- Feed-forward from the manual excerpt; some descriptions call it feedback, but nothing retrieved supports that.
- Compress/Limit probably alters side-chain gain/shape (commonly quoted as roughly 3:1 vs 100:1), but no source retrieved gives mechanism or numbers.

### Gaps
- Compress/Limit mechanism and ratios; LA-3A topology; groupdiy and DIY-clone documentation (search returned none).

## DSP/model references (not covered in depth)
- Yu and Fazekas (2025), Newton-Raphson sound matching of the LA-2A with a feed-forward digital compressor — [arXiv:2509.10706](https://arxiv.org/abs/2509.10706)
- Eichas and Zolzer, optocoupler dynamic range control circuit model (SPIE). LDR gets below 1 kohm within 5 ms of LED turn-on but resistance is still rising after 500 ms on turn-off (read from a locally cached copy; URL not retained)
- Thompson and Heilemann (DAFx 2026), control-voltage measurement dataset for compressor models (not optical-specific).
