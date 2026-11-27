# DSP models of programme-dependent release and optical (vactrol / LA-2A) compressors

Scope note: the research budget was spent mostly on sources whose full text could be retrieved and read (Parker/D'Angelo, Eichas/Zolzer, Wright/Valimaki, Najnudel et al., Stroe thesis, 4A-2A / SSL-CV arXiv papers). The Giannoulis/Massberg/Reiss JAES paper, the Gerat 1176 AES paper, and the Eichas/Zolzer AES 142 paper were NOT retrievable as full text; their content is limited to abstract-level facts and to how later papers quote them. See each Gaps list.

## 1. Classic compressor design literature (Giannoulis/Massberg/Reiss, Zolzer, McNally, adaptive/auto release)

### Takeaway
The standard "textbook" ballistics are a one-pole smoother with separate attack and release coefficients (switching on whether input exceeds the current output), applied to a level or to the gain reduction, in either linear or log domain. None of the retrievable sources describe a true programme-dependent release in the classic literature; programme dependence shows up in the opto-cell papers (sections 2-3), and in a recent SSL paper that names SSL auto-release as a two-pole, programme-dependent filter that was not modelled.

### Cited Findings
- Giannoulis, Massberg, Reiss, "Digital Dynamic Range Compressor Design - A Tutorial and Analysis", JAES 60(6), pp. 399-408, 2012. Frames compressors as nonlinear systems with memory with no single established design approach; compares RMS vs peak detection; says source code and audio examples are online; notes real digital designs often deviate from a strict topology, adding "character". Abstract-level only - [AES E-Library](https://aes2.org/publications/elibrary-page/?id=16354), [Academia.edu listing](https://www.academia.edu/31481096/Digital_Dynamic_Range_Compressor_Design_A_Tutorial_and_Analysis)
- Equations as restated in Wright & Valimaki (who build on the GMR "log-domain detector" structure). One-pole level detector: yd[n] = alpha*yd[n-1] + (1-alpha)*xd[n] (Eq. 3); step response 1 - alpha^n; alpha = exp(-1/(tau*fs)) (Eq. 5). Attack/release switching form (Eq. 6): yd[n] = alpha_A*yd[n-1] + (1-alpha_A)*xd[n] if xd[n] > yd[n-1], else alpha_R*yd[n-1] + (1-alpha_R)*xd[n]. Attributed to GMR [1] — [Wright & Valimaki, DAFx 2022](https://acris.aalto.fi/ws/portalfiles/portal/89253381/Wright_et_alii_GREY_BOX_MODELLING_OF_DYNAMIC_RANGE_COMPRESSION.pdf)
- Static gain computer (hard knee): y = x for x <= T; T + (x-T)/R for x > T. Soft knee with width W: y = x for 2(x-T) < -W; x + (1/R - 1)(x - T + W/2)^2 / (2W) for 2|x-T| <= W; T + (x-T)/R for 2(x-T) > W. Gain reduction gc = y_dB - x_dB — same source
- In the "log-domain detector" the smoothing acts on the dB gain reduction after the gain computer (blocks: abs, dB, static gain computer, level detector, make-up). The same source: "level detector can be applied directly to the side-chain input, or to the gain envelope produced by the gain computer" — same source
- Faust `compressors.lib` implements GMR-style structure: `peak_compression_gain_mono` with a `prePost` switch that "turns it from a linear return-to-zero detector into a log domain return-to-threshold detector"; ballistics via `si.lag_ud(att,rel)`; quadratic soft knee (level-thresh+knee/2)^2/(2*knee). Open code — [Faust compressors.lib (Debian mirror)](https://sources.debian.org/src/faust/2.30.5~ds0-2/libraries/compressors.lib)
- Colonel & Reiss, "Approximating Ballistics in a Differentiable Dynamic Range Compressor" (QMUL): differentiable compressor with ballistics; learns threshold, ratio, knee, makeup, attack, release by SGD/backprop; evaluated on reverse-engineering parameters from dry/wet pairs — [QMUL PDF (abstract via search)](https://www.eecs.qmul.ac.uk/~josh/documents/2022/21915.pdf). Their Newton-Raphson follow-up (below) writes ballistics as: g[n] = a_at*ghat[n] + (1-a_at)*g[n-1] if ghat[n] < g[n-1], else a_rt*ghat[n] + (1-a_rt)*g[n-1], with a = 1 - exp(-2200*T/t) (note the 2200 factor, i.e. 10-90 % time-constant convention, differs from exp(-1/tau fs)) — [Sound matching an analogue levelling amplifier (arXiv 2509.10706)](https://arxiv.org/html/2509.10706v1)
- Parameter automation (adaptive control of compressor parameters) is a separate GMR paper: "Parameter Automation in a Dynamic Range Compressor", JAES 61(10), pp. 716-726, 2013 (cited by a patent; contents not read) — [search listing](https://typeset.io/pdf/parameter-automation-in-a-dynamic-range-compressor-3ckmp8w0vl.pdf)
- A student reimplementation of an UREI 1176 (Rochester ECE472) uses the Zolzer gain-smoothing form g(n) = (1-k)g(n-1) + k f(n), with k switched between attack and release coefficients — [White & Dick](https://hajim.rochester.edu/ece/sites/zduan/teaching/ece472/projects/2016/White_Dick_paper.pdf) (low-grade source; coursework)

### Inferences
- The attack/release one-pole switch is a "branching" detector. For an opto-like model it gives constant release regardless of GR depth or history, so any programme-dependence must be added explicitly (see sections 2-4).
- The Newton-Raphson 4A-2A paper learned a single release time for the LA-2A that "averages the two-stage release", confirming the classic structure cannot capture two-stage release.

### Gaps
- Primary GMR text (smooth/branching/decoupled peak-detector equations, their proposed programme-dependent release suggestions) not retrieved (qmul.ac.uk SSL error, academia.edu 403, scribd only a landing page). From memory (UNVERIFIED, do not cite) GMR define decoupled, smooth-decoupled, branching and smooth-branching peak detectors; should be re-verified from the PDF.
- Zolzer DAFX, McNally 1984, Reiss & McPherson book: not accessed; no sourced "adaptive release by crest factor / slow envelope" algorithm found.

## 2. Virtual-analog models of opto compressors and vactrols

### Takeaway
Four distinct families exist: (a) heuristic slew/asymmetric-lowpass vactrol models (Parker/D'Angelo); (b) measured-static-curve + switched low-pass gain smoothers fitted by Levenberg-Marquardt (Eichas/Zolzer); (c) physical power-balanced semiconductor model with state-dependent time constants (Najnudel et al., port-Hamiltonian); (d) data-driven/gray-box models trained on LA-2A recordings (Wright/Valimaki, 4A-2A, TCN, S4). Only (c) produces genuinely programme-dependent attack/release from first principles.

### Cited Findings
#### Parker & D'Angelo, Buchla lowpass gate vactrol (DAFx-13)
- Heuristic vactrol model: an integrator-based lowpass whose time constant switches on the sign of the input derivative; datasheet values for VTL5C3/2 approx 12 ms rising (positive-going), 250 ms falling; the chosen time constant is further modulated by the current output value so it responds quicker at high values (as in the datasheet). Structure is a block diagram (Fig. 9); no closed-form equation given. LED current to resistance mapping from datasheet fit: Rf = A/If^1.4 + B with A = 3.464 (A^1.4 units), B = 1136.212 ohm. Full photoconductor transient models explicitly "left for future work" — [Parker & D'Angelo, DAFx-13 PDF](https://www.dafx.de/paper-archive/2013/papers/44.dafx2013_submission_56.pdf), [archive page](https://www.dafx.de/paper-archive/details/uqLQLFI9j52bBmv10UKKMg)
- Fitting: datasheet curves and SPICE comparison (Fig. 8); implemented in Max/Gen~ with demos on the paper website. No error metric reported (qualitative/SPICE agreement) — same source
- Captures: fast-attack/slow-release asymmetry and level-dependent speed (faster at high resistance-drop). Does not capture history/memory or two-stage release.

#### Eichas & Zolzer, optocoupler guitar compressor (SPIE 2016, VTL5C2)
- Measured VTL5C2: turn-on LDR < 1 kOhm within 5 ms (LED 0 to 10 mA); turn-off R > 1 MOhm after 500 ms (about 100x slower). Whole circuit attack > 100 ms steady state due to C3 across the LED; release follows LDR turn-off curve — [Eichas & Zolzer PDF](https://www.hsu-hh.de/ant/wp-content/uploads/sites/699/2017/10/Eichas-Modeling-of-an-optocoupler-based-audio-dynamic-range-control-circuit-99480W.pdf)
- Model: generic side-chain compressor. Level detector xPEAK(n) = (1-c)|x(n-1)| + c|x(n)| (Eq. 9), c switched between attack/release coefficient by whether |x(n-1)| < |x(n)|, and a separate set depending on sign of previous sample (to produce odd harmonics). Static curve = measured lookup table (1 kHz sines, 0.5 s, -80 to +6 dB) with scale parameters g_pre, g_post. Gain smoothing = combination of three first-order lowpasses with different attack/release coefficients and weights (two weights in [0,1]; Fig. 11). Extended with a measured LTI filter (exponential sine sweep) for the input/output capacitors — same source
- Identification: Levenberg-Marquardt, three stages: (1) g_pre, g_post on amplitude-modulated sine with log-envelope difference cost; (2) all dynamic coefficients at once, then attack and release separately on an application-specific signal (guitar/bass/drums); (3) final refinement on unnormalised time-domain MSE. Results (Table 2): ESR 0.9 % on AM sine, 1.9 % on optimisation signal, 1.7-3.3 % on unseen guitar/bass; correlation 0.984-0.996; PEAQ ODG -0.33 to -1.6 — same source
- Captures: asymmetric attack/release with 3-pole smoothing (can approximate two-stage release), static curve exactly. No explicit dependence of release on GR depth or history in the model structure.

#### Najnudel, Muller, Helie, Roze, port-Hamiltonian vactrol (DAFx23)
- Physical photoresistor internal dynamics (Iverson, n-doped, Shockley-Read-Hall): q-' = -f_opt - gamma0- * q- (q+ ...) form (Eq. 4a/4b) with electron/hole charges q-, q+, constant total defect charge, charge neutrality; resistance R(q+,q-) = (mu0+ q+ + mu0- q-)^-1 (Eq. 7); total R_LDR = parallel/series of dark resistance R_d (several orders larger) and light resistance R_l (Eq. 8). Glyph details lost in extraction; see paper for exact signs — [Najnudel et al., DAFx23](https://www.dafx.de/paper-archive/2023/DAFx23_paper_50.pdf)
- LED: Shockley-type dissipative law with params D = [Vt, Vs, Is]; optical coupling f(P_D) = P0*P_D^beta0 + P1*P_D^beta1 (Eq. 12, dual slope), P0 = 1.79e-8 W order, P1 approx 5.63e-5, beta1 = 0.54 (partly garbled in extraction) — same source
- Parameter counts: photoresistor 7-ish (mobilities mu0+/- and R_l, R_d from datasheet; defect charge, gamma0+/-, ... fitted), LED 3, coupling 4 (Table 1, VTL5C3/2) — same source
- Identification: separate least-squares fits: LED I-V; LDR turn-off curve (resistance vs time) and turn-on 3 ms; coupling from static R_LDR vs P_D (800 ms). Fitted turn-on matches measurement closely (Fig. 7c) and static resistance after 800 ms — same source
- Behaviour: embedded in a minimal opto compressor (voltage follower + divider), solved by Newton-Raphson. Result: higher input level gives shorter attack and longer release; attack much sharper than release; simulated attack/release "are program-dependent, as expected" — same source. Not yet tested against real audio signals (authors say so).
- Open code: not stated in the text I read.

#### Data-driven LA-2A models
- Wright & Valimaki grey-box (DAFx 2022). Structure: abs/dB -> static gain computer (hard or soft knee; T, R, W predicted by a hyperconditioning MLP of 2 hidden layers of 20 units, T in (-80,0), R in (1,30), W in (0,30)) -> level detector on gain reduction (normalised 0..80 dB) -> make-up (static gain or GRU hidden 4). Three level detectors: (i) single one-pole (tau via sigmoid, 0..1 s); (ii) switching one-pole with learned attack/release; (iii) RNN-modulated one-pole where an Elman RNN (hidden 4) + linear + sigmoid outputs the time constant per sample from unsmoothed GR (time-varying release). Training on SignalTrain LA-2A (compressor mode, peak reduction 0-100 step 10, 20 min each); losses: ESR and multi-resolution short-time-energy (frames 8/16/32/64); Adam lr 5e-3; DC-block prefilter (1-z^-1)/(1-0.995z^-1). Results (test ESR): GRU-32 baseline 0.023, GRU-8 baseline 0.041; grey-box variants about 0.03-0.095, using under 10 % of baseline ops/sample; one-pole single-parameter detector worst. Larger errors at high peak reduction, attributed to low SNR. Code open: [GreyBoxDRC](https://github.com/Alec-Wright/GreyBoxDRC) (link given in paper) — [DAFx 2022](https://acris.aalto.fi/ws/portalfiles/portal/89253381/Wright_et_alii_GREY_BOX_MODELLING_OF_DYNAMIC_RANGE_COMPRESSION.pdf)
- 4A-2A (Newton-Raphson gray-box, arXiv 2509.10706): feed-forward torchcomp compressor with 5 parameters (threshold, ratio, attack, release, makeup) fitted separately per peak-reduction setting (0-100, step 5) on SignalTrain LA-2A with damped Newton-Raphson (Hessian via autograd, warm start from PR 100 downward; fails below PR 40). Found ratio about 4:1 (vs stated 3:1), attack varying about exponentially with peak reduction, one release time that averages the two-stage release. Optional GRU (8 hidden) make-up gives lowest ESR (4A-2A-G). Compared against UAD LA-2A, CA-2A, CLA-2A. Authors note LA-2A is feedback while the model is feed-forward. Open code (MPL-2.0): [aim-qmul/4a2a](https://github.com/aim-qmul/4a2a) — [arXiv 2509.10706](https://arxiv.org/html/2509.10706v1)
- Steinmetz & Reiss, "Efficient neural networks for real-time modeling of analog DRC", AES 152 (2022, arXiv 2102.06200): sparse-dilation TCN, 4x speed-up, trainable on 1 % of previous data (10 min), SOTA for LA-2A, real-time on CPU; causal TCN-300-C and LSTM-32 perceptually similar in authors' demo — [arXiv](https://arxiv.org/pdf/2102.06200), [demo/code page](https://csteinmetz1.github.io/tcn-audio-effects). Equations not read (black-box).
- S4 state-space model for LA-2A (arXiv 2403.16331): stack of S4D blocks with FiLM conditioning on controls; causal, IIR (arbitrary receptive field) with fewer parameters than TCN; trained on SignalTrain (87,540 s); variants ssm-c16/c32, f4/f8; ssm-c32-f4 best time-domain loss and beats causal TCNs; code/audio at [int0thewind.github.io/s4drc](https://int0thewind.github.io/s4drc/) — [arXiv PDF](https://arxiv.org/pdf/2403.16331)

#### Other vactrol/LDR work found
- Darabundit et al. Uni-Vibe LDR emulation (DAFx19): 3-D wavetables from measured LDR data rather than an analytic model — [DAFx2019 paper 31](https://ccrma.stanford.edu/~champ/files/DAFx2019_paper_31.pdf) (abstract level only)
- VCV Rack forum VTL5C3 empirical model: quadratic fit and separate up/down weights as a slew limiter (heuristic, forum source) — [forum](https://community.vcvrack.com/t/vactrol-vtl5c3-modeling/2653)

### Inferences
- For a hybrid (NAM + DSP) design, the Parker 12 ms / 250 ms asymmetric slew and the Najnudel physical model bracket "simple" and "faithful" ends; Wright's RNN-modulated one-pole is the cheapest published way to learn time-varying release from data (4 hidden units).
- The Najnudel model is the only found source whose equations naturally give memory (state q+, q-) and level-dependent attack/release; its cost is an implicit solve (Newton-Raphson) per sample.

### Gaps
- Gerat/Eichas/Zolzer 1176LN (AES 9852) and Eichas/Zolzer AES 142 (9752) full text not retrieved; only abstract-level (block-oriented model, Levenberg-Marquardt, objective scores plus listening test) — [AES e-lib 19249](https://aes2.org/publications/elibrary-page/?id=19249), [18628](https://aes2.org/publications/elibrary-page/?id=18628).
- Hawley/Colton/Wilson SignalTrain (2019) search returned nothing relevant; dataset facts above come only from Wright and arXiv 2509.10706 descriptions. Simionato/Fasciani and wave-digital-filter compressor models: not found in the budget.
- Najnudel exact equation glyphs (Greek letters) lost in text extraction; Table 1 numbers partially garbled. Re-read the PDF before quoting numerics.

## 3. Programme dependence: what the cell does (memory, burst duration, depth, attack vs history)

### Takeaway
The qualitative physics is well documented: two-stage release (fast then slow, up to seconds), release slows with prior depth/duration of gain reduction ("memory effect"), and attack is faster if gain reduction has occurred recently. Quantitative equations are only available in the Najnudel physical model; the rest is measurement description.

### Cited Findings
- Stroe's thesis (Univ. of Huddersfield, 2018) reports optical cells exhibit a memory effect determined by the amount of compression, a two-stage attack characteristic independent of stimulus, and different timing from the combination of LDR and electroluminescent panel; stimuli used: broadband and band-limited (63 Hz, 1 kHz) pink noise and sine bursts; cell parameter changes altered attack/release and THD — [Stroe thesis](https://eprints.hud.ac.uk/id/eprint/34532/1/Octavian%20Stroe%20FINAL%20THESIS.PDF)
- Quoting the thesis's literature review (secondary, not primary): Lawrence (1964): LDR attack is faster if any gain reduction occurred in the last 20-30 s; about 10 us for 50 % of total GR if previously active vs 50-100 us if not; return to dark approximates a log function (ohms vs time), release time depends on prior GR. Ciletti & Hill (1999): fast then much slower recovery; under constant compression release lengthens ("memory effect") making release programme dependent. PerkinElmer note: after light removal resistance rises exponentially (tripling in a couple of ms) then roughly linearly. Moore, Till, Wakefield (2016): LA-2A cell fast release for transients, slower for steady state; aging changes time constants (about 10 % resistance increase per year per PerkinElmer) — same thesis
- Dark adaptation (light history) changes sensitivity and minimum resistance; PerkinElmer: dark-adapted cell reaches lower minimum resistance, which can slow attack; recovered within minutes of high light — same thesis
- Eichas VTL5C2 measurement: LDR turn-off 100x slower than turn-on (see section 2) — [Eichas & Zolzer](https://www.hsu-hh.de/ant/wp-content/uploads/sites/699/2017/10/Eichas-Modeling-of-an-optocoupler-based-audio-dynamic-range-control-circuit-99480W.pdf)
- Najnudel simulations: higher input voltage gives shorter attack and longer release — [DAFx23](https://www.dafx.de/paper-archive/2023/DAFx23_paper_50.pdf)

### Inferences
- A minimal behavioural model for the notes: release rate should be a decreasing function of a slow "history" state (accumulated GR x time) in addition to instantaneous GR; attack rate an increasing function of recent GR. Nothing retrieved gives fitted numbers for this.

### Gaps
- Primary papers Lawrence 1964, Ciletti & Hill 1999, Moore/Till/Wakefield 2016 not read; numbers are second-hand via the thesis. Stroe's own measured attack/release numbers (chapter 6.4) were not extracted.
- No retrieved paper fits a burst-duration-dependent release law (e.g. release time vs burst length) with an explicit equation.

## 4. SSL / VCA bus compressors, dual and auto release

### Takeaway
Very little DSP-level literature. The one relevant recent paper (SSL G384 control-voltage dataset) explicitly did not model SSL auto-release and describes it as a two-pole, programme-dependent filter; vendor material describes auto-release only as programme dependent and multi-stage.

### Cited Findings
- Thompson & Heilemann, "Evaluating DRC Models Using Control-Voltage Measurements: an Approach and Dataset" (arXiv 2606.18573, DAFx 2026): 1991 SSL Logic FX G384; 219 stereo 30 s clips, 90 control permutations, 19,710 outputs with a 32-bit mono gain-reduction CV per output, about 270 GB, Figshare DOI 10.60593/ur.d.31892026. Model: torchcomp modified with peak detector (max across channels), hard knee, fixed single-pole ballistics, 5 parameters (threshold, ratio, attack, release, makeup); trained on 10:1 ratio and single time-constant release settings only; Adam lr 0.01, 3000 steps, 10 models per loss. Direct L1 on gain reduction gave 0.0869 dB vs 0.149-0.162 dB for waveform proxy losses. The paper says SSL auto-release is a two-pole programme-dependent filter that was not reproduced — [arXiv 2606.18573](https://arxiv.org/html/2606.18573)
- UA's SSL 4000 G Bus manual/marketing: auto-release is programme dependent and multi-stage; the model captures control-voltage summing; this is vendor claim, no equations — [UA help](https://help.uaudio.com/hc/en-us/articles/30847649785748-SSL-4000-G-Bus-Compressor-Manual), [review](https://sonicscoop.com/?p=74970)
- Gu et al. [8 in the SSL paper] used the same Cambridge MT inputs for an earlier SSL model (not read).

### Inferences
- The SSL CV dataset (gain-reduction trajectories ground truth with calibration bursts) is the best identified open resource for fitting a dual/auto-release law; fitting release against CV would avoid audio-domain proxies.

### Gaps
- No paper found giving equations for SSL dual-release or auto-release; Eichas/Moliner/plugin-developer write-ups not found. The Gu et al. SSL paper was not identified or read.
- Dataset licence and whether the SSL model code is released: not stated in retrieved text.

## Quick catalogue (parameters and what is captured)

| Model | Parameters (as reported) | Open | Captures | Fit |
|---|---|---|---|---|
| GMR switching one-pole (log or linear domain) | T, R, W, tau_A, tau_R (+make-up) | Faust lib, GMR code (not verified) | A/R asymmetry only | manual |
| Parker/D'Angelo vactrol | 12 ms / 250 ms slew + level modulation; R = A/I^1.4 + B | demos on paper site | asymmetry, speed-up at high level | datasheet, SPICE |
| Eichas/Zolzer VTL5C2 | g_pre, g_post, attack/release coefficients (level detector, 3-pole smoother, 2 weights), LUT, LTI filter | no | static curve, 3-pole release | Levenberg-Marquardt, ESR 1-3 % |
| Najnudel et al. | about 14 fitted + datasheet constants; states q+, q- | not stated | memory, level-dependent A/R, two-stage dynamics | least squares on LDR/LED measurements |
| Wright/Valimaki | HC-MLP + level detector (1, 2 or RNN-4 hidden) + make-up (static or GRU-4) | yes | learned time-varying release | Adam, ESR/MSTE; ESR 0.03-0.09 |
| 4A-2A | 5 per PR setting | yes | per-setting static + A/R | damped Newton-Raphson |
| TCN / S4 | black-box NN | TCN and S4 demos/code | everything implicitly, noncausal (TCN-N) or causal | Adam |
