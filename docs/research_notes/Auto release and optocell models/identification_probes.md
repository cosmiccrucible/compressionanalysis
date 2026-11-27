# System-identification methods and probe signals for time-variant, programme-dependent compressor behaviour (input/output measurement only)

Scope note: findings come from sources I could open in full text: Eichas and Zolzer SPIE 2016; Wright and Valimaki DAFx22 (abstract page plus a text extraction of a damaged PDF); the DAFx26 SSL control-voltage paper; Yu and Fazekas AES 2025 (LA-2A, Newton-Raphson); the S6 optical-compressor paper (arXiv 2408.12549); Stroe 2018 optical-cell thesis; the Perkin-Elmer VTL5C3 datasheet. Several named sources (Eichas 1176 AES papers, SignalTrain full text, Audio Precision, Klippel, Ljung) were paywalled, unreadable or returned nothing relevant; see Gaps. Items under "Inferences" are my synthesis, not sourced claims.

Source key:
- EICHAS16 = https://www.hsu-hh.de/ant/wp-content/uploads/sites/699/2017/10/Eichas-Modeling-of-an-optocoupler-based-audio-dynamic-range-control-circuit-99480W.pdf
- DAFX26 = https://www.dafx.de/paper-archive/2026/papers/DAFx26_paper_30.pdf
- YU25 = https://arxiv.org/html/2509.10706v1
- S6 = https://arxiv.org/html/2408.12549v3
- WRIGHT22 = https://www.dafx.de/paper-archive/details/Oz5HVaU0tKAjfD3ivOlv5g (abstract); full PDF https://www.dafx.de/paper-archive/2022/papers/DAFx20in22_paper_35.pdf
- SIGNALTRAIN = https://arxiv.org/abs/1905.11928 ; dataset https://zenodo.org/records/3824876
- STROE = O. Stroe, "Complete Overview and Analysis of an Electro-Luminescent Based Optical Cell", MSc thesis, University of Huddersfield, 2018. Exact URL not recorded (University of Huddersfield repository, eprints.hud.ac.uk); treat as unverified link.
- VTL5C3 = PerkinElmer/Excelitas Vactrol VTL5C3/5C4 datasheet; URL not recorded, unverified.

---

## 1. What test signals do papers and practitioners use to characterise compressor dynamics?

### Takeaway
The literature converges on a small toolkit: (a) a slow dB-linear ramp of a fixed-frequency carrier for the static curve; (b) tone bursts (step up / step down) of several durations for attack/release, with burst-duration variation specifically used to expose programme-dependent (memory) release; (c) amplitude-modulated sine with abrupt and gradual level changes plus a decaying tail for initial dynamic fits; (d) realistic programme material for refinement and validation. Noise and multi-tone appear mainly as training material for neural models, not as structured probes. I found no standard "burst-length matrix with recovery gaps" in the AES/DAFx compressor-modelling literature; the closest are the three-burst-duration set in the SSL CV dataset and Stroe's mark/space matrices for optical cells.

### Cited Findings
- DAFx26 SSL dataset calibration set per control permutation: a slow 1 kHz sine ramp rising -48 dB to 0 dB at 1.6 dB/s (quasi-static; static curve and threshold onset); three tone bursts of different durations on 1 kHz carriers crossing threshold (response captures attack and release; with AUTO release the dependence on burst duration shows the programme-dependent release); a sub-threshold maximum-length sequence (MLS) for time alignment. A global set adds eleven bursts from 4 to 14 dB above threshold in 1 dB steps, each long enough to reach steady state, to scale control voltage to dB — [DAFX26](https://www.dafx.de/paper-archive/2026/papers/DAFx26_paper_30.pdf)
- Same dataset: attack 0.1/0.3/1/3/10/30 ms, release 2/4/10 s. The paper says AUTO release in the SSL FX G384 is a two-pole filter (per schematics) and that effective attack times are accelerated by loop gain so attack trajectories are not ideal exponentials — [DAFX26](https://www.dafx.de/paper-archive/2026/papers/DAFx26_paper_30.pdf)
- Eichas and Zolzer (opto guitar compressor), first identification stage: a sine with time-variant amplitude a(n) varying abruptly between several values, varying gradually, and ending in an exponentially decaying envelope. For characterising the reference they stepped a 1 kHz sine to 1 V and dropped to -40 dBV after 1 s and recorded the output envelope. Circuit attack settled in >100 ms, while release followed the optocoupler (LDR resistance rose to >1 Mohm after 500 ms versus <1 kohm within 5 ms turn-on) — [EICHAS16](https://www.hsu-hh.de/ant/wp-content/uploads/sites/699/2017/10/Eichas-Modeling-of-an-optocoupler-based-audio-dynamic-range-control-circuit-99480W.pdf)
- Eichas and Zolzer refinement signal: roughly 3.1 s decaying bass note, single notes and a decaying chord to 6.9 s, then 1 s of drums; the transient drum part helps identify dynamic parameters — [EICHAS16](https://www.hsu-hh.de/ant/wp-content/uploads/sites/699/2017/10/Eichas-Modeling-of-an-optocoupler-based-audio-dynamic-range-control-circuit-99480W.pdf)
- Stroe (optical cells for LA-2A-style compressor) used a three-segment burst (sub-threshold, above-threshold for a set time, sub-threshold recovery) after Metzler (2005), with above-threshold lengths of 5 s, 1 s and 300 ms to expose memory; also proposed mark times 250/500/750/1000 ms crossed with space times 1/2/3/4 s. Measured 1st attack (63% of GR), 2nd attack (63% to full GR), release (63% to full level). Example, CdSe + green panel release: 60 ms (5 s burst), 30 ms (1 s), 18 ms (300 ms) — [STROE](https://eprints.hud.ac.uk) (URL unverified)
- S6 paper LA-2A input: 195 s mono 48 kHz containing 20 Hz-20 kHz sweeps, white noise with increasing amplitude, instrument recordings and song sections; held-out 3.6 s bass-and-drums snippet for timing tests — [S6](https://arxiv.org/html/2408.12549v3)
- SignalTrain synthetic inputs include sum of sines, noisy sines, ramp up/down, box (gated), box*noise, box+noise, plucks, noisy plucks, sweeps, plus music; the LA-2A recordings vary only Peak Reduction (and Comp/Lim switch) — [SignalTrain](https://arxiv.org/abs/1905.11928), [Zenodo](https://zenodo.org/records/3824876)
- Yu and Fazekas use SignalTrain LA-2A "3c" recordings sharing a 20-minute stimulus of music and synthetic sounds, Peak Reduction 0-100 in steps of 5 — [YU25](https://arxiv.org/html/2509.10706v1)
- Hearing-aid compression practice (ANSI S3.22 lineage): attack/release measured by abruptly stepping input between two levels (e.g. 55 to 80 dB SPL) and timing the output envelope — [NBS report](https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nbsir76-1179.pdf). A forum post describes a gated tone burst, attack as time to 90% of final state — [GroupDIY](https://groupdiy.com/threads/compressor-parameters-measurements.54373) (low authority)

### Inferences
- Candidate minimal probe set for SSL-dual-release / LA-2A-style targets: (1) dB-linear carrier ramp for the static curve; (2) burst matrix: several depths (e.g. 3, 6, 12 dB over threshold) x several durations (about 20 ms to 10+ s) x recovery gap; (3) repeated-burst trains with short gaps; (4) AM sine with random steps and decaying tail; (5) musical programme for validation. No single source lists all five.
- Both DAFX26 and Stroe use burst duration as the way to expose programme dependence, so duration should be a primary design axis.

### Gaps
- No source found for a "swept-attack" method or a multi-tone/noise "dynamic transfer" probe specific to compressors.
- No Audio Precision, Prism Sound or Klippel note on compressor attack/release/memory found (searches returned hearing-aid standards, a Frye manual, Klippel loudspeaker amplitude compression, which is a different topic).
- No Sound On Sound / Acustica / Plugin Alliance tech note with an identification protocol found.
- Eichas, Gerat and Zolzer AES 142 paper 9752 and the 1176LN AES 143 follow-up are paywalled; only abstracts seen (input/output only, Levenberg-Marquardt) — [AES](https://www.aes.org/e-lib/browse.cfm?elib=18628)

---

## 2. Separating attack/release state from the static curve; robust gain-reduction (GR) envelope extraction

### Takeaway
The cleanest approach is sequential: fix the static curve from a quasi-static ramp (attack fast relative to ramp rate), calibrate GR scale, then fit dynamics with bursts whose steady-state plateaus pin the static map. From I/O audio, papers use log-envelope differences (peak picking) or output/input gain in dB. DAFX26 argues directly measured GR (control voltage) is a much better target than waveform proxy losses, but CV access is excluded by the I/O-only constraint here.

### Cited Findings
- A slow ramp reveals the static curve only if attack is fast relative to ramp rate; threshold can be defined operationally as the input level where CV exceeds its baseline by five standard deviations, with a caution that this is not the threshold of an idealised static model because the knee is gradual — [DAFX26](https://www.dafx.de/paper-archive/2026/papers/DAFx26_paper_30.pdf)
- CV-to-dB scale fitted as g_dB = a*CV on steady-state burst plateaus, with gain computed from the audio input-output relationship — [DAFX26](https://www.dafx.de/paper-archive/2026/papers/DAFx26_paper_30.pdf)
- Alignment via a sub-threshold MLS (does not trigger gain reduction); lag chosen to minimise mismatch between measured output and gain-scaled input — [DAFX26](https://www.dafx.de/paper-archive/2026/papers/DAFx26_paper_30.pdf)
- Eichas and Zolzer sequence: static gain matching first (only g_pre and g_post free, static curve stored as a lookup table), cost = sum of absolute differences of log envelopes; envelope by peak picking (split positive/negative parts, find extrema at derivative sign changes, linear interpolation) — [EICHAS16](https://www.hsu-hh.de/ant/wp-content/uploads/sites/699/2017/10/Eichas-Modeling-of-an-optocoupler-based-audio-dynamic-range-control-circuit-99480W.pdf)
- Wright and Valimaki define target GR as g_c[n] = y_dB[n] - x_dB[n]; they apply a DC-blocking pre-filter because SignalTrain LA-2A outputs contain low-frequency oscillating noise, and prefer short-time-energy loss because ESR is sensitive to time misalignment/phase — [WRIGHT22 full text](https://www.dafx.de/paper-archive/2022/papers/DAFx20in22_paper_35.pdf)
- DAFX26: waveform proxy losses are sensitive to phase shift, filtering and noise; in their experiment spread between best and worst models was about 3% for L1 and 13% for MSTE versus about 86% for direct GR loss, so proxies hide gain-error differences — [DAFX26](https://www.dafx.de/paper-archive/2026/papers/DAFx26_paper_30.pdf)
- Opto circuit: attack is dominated by the smoothing capacitor in parallel with the LED (>100 ms circuit versus <5 ms LDR), but release tracks the LDR itself, so release is the part that exposes optocell state — [EICHAS16](https://www.hsu-hh.de/ant/wp-content/uploads/sites/699/2017/10/Eichas-Modeling-of-an-optocoupler-based-audio-dynamic-range-control-circuit-99480W.pdf)

### Inferences
- Hilbert envelope, per-cycle RMS ratio and lock-in (I/Q demodulation at the known carrier) are standard envelope methods, but I found no source evaluating them for compressor GR. With a known tone carrier, synchronous demodulation at the fundamental with a low-pass of a few carrier cycles should be most noise-robust and avoids peak-picking ripple; compressor-induced THD (large for opto cells per Stroe) argues for fundamental-only rather than broadband RMS. Unsourced recommendation.
- GR_dB(t) = 20 log10(out envelope / in envelope); a sub-threshold reference burst at the same carrier gives the linear gain to subtract, separating make-up/static gain from GR.
- Long plateaus at fixed depth give the static value independent of dynamics; short low-depth bursts isolate attack.

### Gaps
- No source quantifying envelope-extractor accuracy (Hilbert vs RMS vs lock-in) for compressor GR traces.
- No paper found validating that an I/O-derived GR ratio approximates the true CV-based GR.

---

## 3. Identification methods for nonlinear state models; identifiability of two-state release; regularisation; validation

### Takeaway
Gray-box identification is staged (static curve, gains, time constants) using Levenberg-Marquardt (Eichas), damped Newton-Raphson (Yu and Fazekas) or gradient descent through differentiable DSP (Wright). Published models use a single-pole release (or one learned, time-varying pole); I found no paper that analyses identifiability of two-time-constant release, and the optical and SSL Auto cases are repeatedly called out as the hard or unmodelled cases.

### Cited Findings
- Eichas and Zolzer: Levenberg-Marquardt in three stages: (1) gains on AM sine, log-envelope absolute-difference cost; (2) all dynamic coefficients (first-order low-passes in level detector and smoothing) at once on the AM sine, then attack and release refined separately on application-specific programme; (3) final refinement with unnormalised time-domain MSE. They warn LM is gradient-based, can hit local minima, and needs a convex-ish cost and good start, which motivates the staged signals. Validated on signals not used in optimisation (ODG, correlation); the last-optimised signal scored better, which they note as an ordering bias — [EICHAS16](https://www.hsu-hh.de/ant/wp-content/uploads/sites/699/2017/10/Eichas-Modeling-of-an-optocoupler-based-audio-dynamic-range-control-circuit-99480W.pdf)
- Yu and Fazekas: damped Newton-Raphson, backtracking line search (Armijo-Goldstein, alpha 0.0001), five-parameter feed-forward compressor fit per Peak Reduction setting, warm-started from the previous setting beginning at PR 100; bounds ratio 1-20, attack 0.1-100 ms, release 10-1000 ms; 12 s chunks with 1 s overlap, loss on last 11 s. Random restarts for PR up to 40 converged to the same solution (loss mostly convex near the optimum); negative curvature common at low PR. Removing the RMS detector (one fewer parameter) slightly lowered final loss because the extra parameter seemed to create a local minimum. A single release parameter captures only an average of the LA-2A's two stages; explicit two-stage and feedback structure are future work. Fitted attack/release varied roughly exponentially with PR; fitted ratio about 4:1 versus stated 3:1; fitted parameters are behavioural approximations — [YU25](https://arxiv.org/html/2509.10706v1)
- Wright and Valimaki: grey-box feed-forward compressor trained end-to-end by gradient descent, with an Elman RNN plus linear layer modulating one-pole time constants (time-variant behaviour) and a GRU for make-up gain; recursive one-pole filters slow training; SignalTrain LA-2A 10 min training and 90 s validation per setting; ESR and MSTE losses compared; accuracy similar to black-box baseline with <10% of per-sample operations — [WRIGHT22](https://www.dafx.de/paper-archive/details/Oz5HVaU0tKAjfD3ivOlv5g), details from [full text](https://www.dafx.de/paper-archive/2022/papers/DAFx20in22_paper_35.pdf)
- S6 (selective state space) on LA-2A/CL 1B: "release time for the LA-2A cannot be known a priori"; fast attack with slow release was the hardest setting; LSTM models failed to compress promptly on LA-2A; LA-2A test MSE S6 2.39e-5, S4D 2.57e-5, ED 3.23e-5, LSTM 4.82e-5; 90/10 split, Adam, early stopping — [S6](https://arxiv.org/html/2408.12549v3)
- DAFX26 differentiable-model experiment: single-pole release, 10:1 ratio only, fixed release, single-example fit without validation split (stated limitations); torchcomp-style fixed single-pole filter versus the SSL's two-pole AUTO release — [DAFX26](https://www.dafx.de/paper-archive/2026/papers/DAFx26_paper_30.pdf)
- UA describes SSL Auto release as program-dependent, multi-stage (descriptive only) — [UA](https://help.uaudio.com/hc/en-us/articles/30847649785748-SSL-4000-G-Bus-Compressor-Manual)
- Optical physics: after light removal LDR resistance shows a fast initial recovery then a much slower one; release depends on exposure duration and intensity (Ciletti and Hill 1999, via Stroe); the Vactrol VTL5C3 datasheet cites "a small light history memory"; Lawrence 1964 (via Stroe) says dark recovery approximates a log function with release dependent on prior GR — [STROE](https://eprints.hud.ac.uk) (URL unverified), VTL5C3 datasheet (URL unverified). LA-2A figures: about 60 ms for first 50% then 1-15 s (UA, via [YU25](https://arxiv.org/html/2509.10706v1)) versus 0.06 s then 0.5-5 s ([S6](https://arxiv.org/html/2408.12549v3)); these conflict and neither is a primary measurement.

### Inferences
- Two-state release identifiability: with one depth and one duration, a two-exponential tail is weakly identifiable (tau_fast, tau_slow and weight trade off, and a log-like tail can be fit by several pairs). A duration x depth matrix with long recovery gaps is needed to separate a slow release stage from a history-dependent state that integrates exposure. This follows from standard exponential-fit conditioning plus the cited optical descriptions; no compressor-specific identifiability analysis found.
- Suggested staging: static curve (frozen) then attack on short bursts then fast release on short bursts after a long rest gap then slow/memory parameters jointly on burst-duration and repeated-burst data then refinement on programme with unnormalised time-domain/log-envelope loss (Eichas pattern). Use bounds and warm starts (Yu).
- Regularisation/validation actually used: bounds, staged freezing, held-out Peak Reduction settings (Wright), unseen timing clip (S6). CMA-ES/GA not used in any opened source; plausible for multimodal tau landscapes but unsourced.

### Gaps
- No paper found on CMA-ES or genetic identification of compressor ballistics.
- No Fisher-information/identifiability analysis for two-time-constant release; Ljung textbook not consulted.
- Eichas 1176LN/AES papers not accessible in full.
- Wright full-text details come from a damaged-PDF text extraction; recheck numbers against the original.

---

## 4. Recovery-tail length; detecting memory (long hard burst versus short; repeated bursts with short gaps)

### Takeaway
Direct evidence for required recovery length is thin. Sources agree release is history-dependent and that opto memory spans seconds to minutes. The standard memory test is same depth, different burst duration, compare release (Stroe: 5 s, 1 s, 300 ms bursts gave 60, 30, 18 ms 63%-release for one cell).

### Cited Findings
- Memory signature: after long compression the release should be slower; attack may differ depending on whether the compressor fully recovered; measurements can reveal a two-stage attack — [STROE](https://eprints.hud.ac.uk) (URL unverified)
- Shorter bursts gave faster release in all cells tested, attributed to longer recombination after longer illumination; all combinations showed two-stage attack; CdSe released much faster than CdS (up to 2000 ms difference) — [STROE](https://eprints.hud.ac.uk) (URL unverified)
- Lawrence 1964 (via Stroe): attack is faster if GR occurred within the last 20-30 s (about 10 us for 50% of GR when previously active versus 50-100 us when not) — [STROE](https://eprints.hud.ac.uk) (URL unverified)
- Perkin-Elmer note (via Stroe): dark adaptation starts immediately after drive removal; high light levels adapt within minutes; the datasheet defines extreme history states by 24 h dark versus 24 h exposure — [STROE](https://eprints.hud.ac.uk), VTL5C3 datasheet (both URL unverified)
- DAFX26 uses AUTO release dependence on burst duration as the demonstration of programme-dependent release; fixed releases 2, 4, 10 s — [DAFX26](https://www.dafx.de/paper-archive/2026/papers/DAFx26_paper_30.pdf)
- S6 excluded the CL 1B 10 s release from timing experiments, indicating practical difficulty at multi-second release — [S6](https://arxiv.org/html/2408.12549v3)

### Inferences
- Recovery gap: to reach rest state within roughly 0.5 dB for an LA-2A-like cell, allow at least the documented slow stage (up to about 15 s) and preferably 30-60 s between trials (Lawrence's 20-30 s history window), with a separate multi-minute recovery test for the "minutes" dark-adaptation scale. The 30-60 s figure is my inference, not measured.
- Memory tests: (a) fixed depth, burst length in {50 ms, 200 ms, 1 s, 5 s, 15 s}, fully rested before each, compare time to 50% and 90% recovery; (b) repeated bursts with gaps shorter than the slow tau (0.5-2 s), comparing Nth release and attack depth with the first; (c) a short probe burst after a long hard burst at varying gaps to read residual state. (a) is supported by Stroe and DAFX26; (b) and (c) are my extension.
- A drive about a decade longer than the slowest suspected time constant is needed to see the slow state saturate; SSL two-pole Auto should saturate at much shorter burst lengths than an opto cell.

### Gaps
- No source quantifies how long a tail must be to reach rest state for LA-2A or SSL; no published repeated-burst short-gap protocol found.

---

## 5. Metrics for comparing modelled versus measured dynamics

### Takeaway
Waveform metrics (ESR, L1, MSTE) are common but poorly discriminative of dynamics; evidence favours GR-envelope error in dB (directly if the control signal is available), dynamic-range descriptors such as Yu and Fazekas' delta-LDR, and listening tests.

### Cited Findings
- DAFX26 compares waveform L1, MSTE and direct L1 on GR in dB; proxies correlate with but are not equivalent to direct GR error (spreads about 3%, 13%, 86%) — [DAFX26](https://www.dafx.de/paper-archive/2026/papers/DAFx26_paper_30.pdf)
- Yu and Fazekas: ESR = (y - y_hat)^T(y - y_hat) / y^T y with pre-emphasis; delta-LDR = LDR(y_hat) - LDR(y), LDR being RMS of the log ratio between a 50 ms short-term and 3 s long-term RMS envelope (positive = less compressed). GRU grey-box had lowest ESR and delta-LDR near zero; CA-2A plugin ESR above 40% at PR 100, delta-LDR about 1 dB — [YU25](https://arxiv.org/html/2509.10706v1)
- S6: MSE, MAE, ESR, RMSE, Spectral Flux Error, multi-resolution STFT error, PEMO-Q PSM; PSM near 1 for most LA-2A models (weakly discriminative), so listening tests used — [S6](https://arxiv.org/html/2408.12549v3)
- Wright and Valimaki: ESR and MSTE with DC-blocking pre-filter — [WRIGHT22 full text](https://www.dafx.de/paper-archive/2022/papers/DAFx20in22_paper_35.pdf)
- Eichas and Zolzer: log-envelope absolute difference for identification; ODG and correlation for validation; ODG saturates for very good or very bad results, unsuitable as an optimisation cost — [EICHAS16](https://www.hsu-hh.de/ant/wp-content/uploads/sites/699/2017/10/Eichas-Modeling-of-an-optocoupler-based-audio-dynamic-range-control-circuit-99480W.pdf)

### Inferences
- For I/O-only work: extract GR_dB(t) from device and model with the same extractor and report envelope RMSE/MAE in dB overall, split by phase (attack window, release 0-200 ms, 0.2-2 s, >2 s after burst end) and held-out programme, plus per-burst-duration error in time-to-50%/90% recovery. Phase-segmented reporting is my recommendation, not a sourced method.

### Gaps
- No perceptual metric validated specifically for compressor release/memory; PSM judged weak in one paper.

---

## Caveats for the report writer
- Stroe thesis and Vactrol datasheet were read from local PDF copies without recorded URLs; statements attributed to Lawrence 1964, Ciletti and Hill 1999 and Perkin-Elmer are second-hand via Stroe.
- The "1-15 s" (UA via Yu25) and "0.5-5 s" (S6) LA-2A slow-stage figures conflict.
- DAFx25/DAFx26/AES 2025 dates are taken from the documents themselves.
