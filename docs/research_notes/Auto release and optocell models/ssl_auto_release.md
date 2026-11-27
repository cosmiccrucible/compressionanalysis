# SSL G-series / 4000 bus compressor: Auto release sidechain timing

Scope note: ~14 web tool calls. No primary SSL schematic was retrievable; the only component-level sources are the Gyraf clone page and GroupDIY forum threads that quote it. Several SSL/THAT PDFs returned unreadable compressed bytes (THAT 2180 datasheet, SSL 500 G Comp guide), and the UAD manual returned 403.

## 1. Circuit topology: detector, rectifier, timing network, VCA control; feedback vs feed-forward

### Takeaway
The SSL bus comp sidechain is: input summing (47k) -> a dedicated "dummy" sidechain VCA that tracks the main VCA's gain reduction -> threshold/ratio-scaled full-wave rectifier -> diode (about 0.6 V) -> attack resistor -> release capacitor with discharge resistor -> buffer -> control voltage to main VCAs, sidechain VCA and meter. It is a hybrid, described by Gyraf as "mostly feedback" because the sidechain VCA sits before the detector and receives the same GR control voltage.

### Cited Findings
- Input op-amp (NE5534) outputs are also summed via 47k resistors into the input of the sidechain VCA. The sidechain VCA is common to both main VCAs. Its purpose is to act as a tracking "dummy" VCA paralleling the GR of the main VCAs. — [Gyraf, The SSL Clone](https://gyraf.dk/gy_pd/ssl/ssl.htm)
- Signal after the sidechain VCA is full-wave rectified by two TL074 stages. "The real threshold to be overcome before charging the attack/release caps is the 0.6 V AK voltage across the diode." Threshold is set by a 50k lin pot (range -20 to +20 dBm), and the ratio switch (2:1, 4:1, 10:1) also shifts threshold slightly to compensate level changes. — [Gyraf](https://gyraf.dk/gy_pd/ssl/ssl.htm)
- Rectified DC passes through the bypass switch and a resistor chosen by the attack switch, charging a tantalum capacitor chosen by the release switch; each release tantalum is bypassed by a discharge resistor sized for its release time. — [Gyraf](https://gyraf.dk/gy_pd/ssl/ssl.htm); restated by scott2000 in [GroupDIY 750k thread](https://groupdiy.com/threads/750k-resistor-in-ssl-bus-compressor-clone-for-auto-release.67435/)
- Gyraf's attack list: 0.1, 0.3, 1, 3, 10, 30 ms; release list 0.1, 0.3, 0.6, 1.2 s plus Auto. — [Gyraf](https://gyraf.dk/gy_pd/ssl/ssl.htm)
- The buffered control voltage goes to three places: summed with makeup-gain DC to the main VCAs, summed with threshold DC to the sidechain VCA, and to the GR meter (about 50 uA/dB, 20 dB full scale). VCAs are THAT2180/2181 (stand-ins for dbx 202XT/2150), "current in, current out". — [Gyraf](https://gyraf.dk/gy_pd/ssl/ssl.htm)
- Gyraf verbatim: "a combination of a feed-forward and a feed-back architecture, acting mostly as a feed-back compressor". — [Gyraf](https://gyraf.dk/gy_pd/ssl/ssl.htm)
- GroupDIY: DrFrankencopter argued it is feedback because the VCA in the sidechain precedes the detector; Michael Krusch said it "is already a feedback compressor" using a third VCA. Removing the 470R to the sidechain VCA control (pin 3) or the 100k from the threshold pot defeats the feedback and gives feed-forward behaviour but the threshold control then misbehaves (very high GR). — [GroupDIY mod thread](https://groupdiy.com/threads/ssl-mod-switch-between-feedforward-and-feedback-compression.1479/page-2) (forum, 2004/2009 posters)
- SSL's current Bus Comp Classic marketing: THAT 2181 VCAs in the audio path plus "unique SSL sidechain architecture that incorporates a VCA in its feedback loop". — [search summary of SSL/retailer text, zzounds](https://www.zzounds.com/item--SOLBUSCOMPCLASS) (secondary)
- SSL The Bus+ adds a button that moves the sidechain tap between feed-forward and feedback. — [Sound On Sound, The Bus+](https://www.soundonsound.com/reviews/ssl-the-bus-plus)
- DIYRE notes that in the original the L and R sidechains are independent until the attack/release section, whereas in the GSSL they are summed. — via search snippet of [DIYRE G Bus manual](https://www.manualslib.com/manual/3027704/Diyre-G-Bus.html) (not opened)
- THAT 2180-series are exponential-control VCAs (dB-linear in control voltage). The specific figure (about -6.1 mV/dB) I know from the datasheet but could not retrieve it this session, so it is unsourced here.

### Inferences
- Because the sidechain VCA sees the same control voltage as the main VCAs and sits ahead of the rectifier, the detector sees x(t)*g(t) (g = applied gain). That is a feedback loop through a gain element: GR is applied to the detector input, and steady-state GR for a given input is lower and softer than for a feed-forward detector, with an effective ratio shaped by the loop. A state model: v_c = release/attack capacitor voltage; g_dB = -k*v_c (exponential VCA, dB linear in volts); detector input level L_det_dB = L_in_dB + g_dB; rectifier drive u = max(0, rect(L_det) - V_th) with ratio scaling; dv_c/dt = (u - v_c)/(R_att*C) when u > v_c (diode on), else dv_c/dt = -v_c/(R_dis*C). The detector is a peak-like diode detector on a linear rectified voltage, not a log one, so the attack/release RC acts on the linear control voltage that is then converted exponentially to dB gain.
- Gyraf's 0.6 V diode drop is a hard offset in the charge path; part of "threshold" is this fixed drop, with the rest from the DC offset set by the threshold pot.

### Gaps
- No SSL schematic (SL 4000 G module drawing) was retrieved, so exact buffer, summing and ratio-switch network values are unverified.
- Exact VCA control scale (mV/dB), sidechain VCA threshold-shift mechanics and the meaning of "ratio changes threshold" are not documented in a source I could read.

## 2. Auto release: the two RC time constants and how they are combined

### Takeaway
The only component-level statement found is Gyraf's: Auto combines two time constants, 91k + 6.8 uF and 750k + 0.47 uF. Forum evidence shows the pairing is disputed (swapped between schematic and silkscreen in clones), and the arithmetic gives very different tau sets depending on pairing. How the two branches are electrically combined (diodes, parallel node) is not documented in anything I could read.

### Cited Findings
- Gyraf: "The fifth step on the release is an 'Auto' setting, combining two release time constants (91k+6u8 and 750k+u47). This will give short time constants for short programme peaks ... if compression is going on for a longer time, the slow time constant will set in." Gyraf's data list gives Auto as 2.4 s. — [Gyraf](https://gyraf.dk/gy_pd/ssl/ssl.htm)
- Joerg (Moppel) on Jakob's clone project: the cited document (referred to as "82E27") has 91k on the 0.47 uF and 750k on the 6.8 uF; Jakob's build has them swapped ("was that intentional?"). The thread cites a long constant of 5.1 s and a shorter of about 350 ms, which Joerg calls "a bit large"; asks how the "2.4 sec" Auto figure was derived. No reply on the page. — [GroupDIY Jakob's clone thread](https://groupdiy.com/threads/jakobs-ssl-g-compressor-clone-project.62239/)
- A builder reported the silkscreen puts the 91k across the 0.47 uF and the 750k across the 6.8 uF, contrary to the schematic. — via search snippet, [GroupDIY GSSL help thread / 750k thread results](https://groupdiy.com/threads/750k-resistor-in-ssl-bus-compressor-clone-for-auto-release.67435/) (not opened in full)
- jacko (Nov 2017): the 750k in Auto measures about 100k in-circuit with Auto selected, varies with the attack switch, and his Auto recovers faster than the 1.2 s setting and does not show the expected "floating" behaviour. scott2000 guessed the branches are in parallel (91k||750k is about 80k, not 100k) and reached no conclusion. No diodes mentioned. — [GroupDIY 750k thread](https://groupdiy.com/threads/750k-resistor-in-ssl-bus-compressor-clone-for-auto-release.67435/)
- Reviewer claims Warm Audio Bus Comp's Auto is based on the wrong schematic and does not behave like the original. — [Thomann user review](https://www.thomann.ae/warm_audio_bus_comp_reviews.htm) (hearsay)
- SSL The Bus+ has two Auto modes; the second is "twice as fast", stated as 50 ms (short) and 6 s (long). The standard Auto times are not given. — [Sound On Sound, The Bus+](https://www.soundonsound.com/reviews/ssl-the-bus-plus)
- UAD's 2009 article reportedly says the 4K emulation uses first-order filters for the fixed attacks/releases and one second-order filter for Auto. — search-summary of [UAD webzine](https://www.uaudio.com/webzine/2009/april/doctors.html) (page returned 404 on fetch; unverified)
- Attack interaction: the attack resistor (from the attack switch) is in the charging path to whichever release capacitor is selected, so attack setting changes the charge rate of both Auto caps; jacko's observation that the in-circuit reading varies with the attack switch is consistent with the attack resistor sitting in the node. — [Gyraf](https://gyraf.dk/gy_pd/ssl/ssl.htm), [GroupDIY 750k thread](https://groupdiy.com/threads/750k-resistor-in-ssl-bus-compressor-clone-for-auto-release.67435/)

### Inferences
- Computed (mine, not sourced) tau for each pairing: schematic-as-Gyraf-text (91k x 6.8 uF = 0.62 s; 750k x 0.47 uF = 0.35 s) gives two similar constants, not "short vs long"; the swapped pairing (91k x 0.47 uF = 43 ms; 750k x 6.8 uF = 5.1 s) matches "short peaks fast, sustained slow" and also matches the Bus+ Auto 2 numbers (50 ms / 6 s) and the 5.1 s quoted in the Jakob thread. Gyraf's 91k+6u8 wording is probably a loose listing, not a pairing (my judgement; flag as unresolved). Best-supported working hypothesis: tau_fast ~ 43 ms (91k, 0.47 uF), tau_slow ~ 5.1 s (750k, 6.8 uF).
- A single node with both caps simply paralleled and both resistors paralleled gives one RC (R about 81k, C about 7.3 uF, tau about 0.59 s), which cannot produce two-stage behaviour. A true two-stage Auto needs the caps to charge/discharge through different paths (series resistance or diodes between the caps), so the real topology must include coupling not described in the sources. Two candidate state models: (a) two independent detector nodes v_f, v_s with a combining element (max, or sum through diodes) driving the VCA; (b) a fast cap coupled to a slow cap via a resistor/diode (charge sharing). Pick after any schematic is found.

### Gaps
- Actual wiring of the two branches (diodes, shared node, whether both caps charge through the same attack resistor) is not documented in any readable source.
- Which resistor pairs with which capacitor is contested; no authoritative drawing retrieved. Value of "2.4 s" in Gyraf's data list is unexplained.
- No actual source for the Auto time constants of the original SL 4000 G module (Gyraf is a clone).

## 3. Behaviour: fast recovery for transients, slow for sustained; memory; depth and duration dependence; dB vs voltage; VCA law

### Takeaway
Behaviour is described qualitatively as fast for short peaks and progressively slower for sustained compression, consistent with a slow capacitor that only charges appreciably after long overload ("memory"). Release is exponential in control voltage; because the VCA is exponential, the dB trajectory is a log-of-exponential shape. No published release-vs-burst-length measurements were found.

### Cited Findings
- Gyraf: short time constants for short programme peaks; slow constant takes over when compression lasts longer. — [Gyraf](https://gyraf.dk/gy_pd/ssl/ssl.htm)
- SSL/UAD: Auto release time depends on the duration of the program peak (search snippet from UAD/SSL material). — [UAD SSL 4000 G manual](https://help.uaudio.com/hc/en-us/articles/30847649785748-SSL-4000-G-Bus-Compressor-Manual) (403 on fetch; snippet only)
- Generic (not SSL-specific) description of dual-stage auto release: two or sometimes three time-constant circuits each with its own discharge resistor; the loudest part of the signal (roughly the top two-thirds per the article) charges the fast capacitor; "typically 30 ms" for the fast stage; recovery starts quickly then slows so "the last 4 dB or so of gain reduction is released very slowly", maybe about 700 ms. — [Sound On Sound Q&A on auto release](https://www.soundonsound.com/sound-advice/q-what-does-compressors-auto-release-control-do) (describes the general class, the 700 ms and 30 ms figures are not SSL G measurements)
- Sound On Sound's XLogic G review: auto mode "rarely caught out"; fixed releases 0.1/0.3/0.6/1.2 s. No circuit detail. — [SOS XLogic G-Series](https://www.soundonsound.com/reviews/ssl-xlogic-g-series-compressor)
- jacko's clone, which recovered faster than the 1.2 s setting and lacked the "floating" feel, is a hint that the correct original behaviour includes a slow tail beyond 1.2 s (hearsay). — [GroupDIY 750k thread](https://groupdiy.com/threads/750k-resistor-in-ssl-bus-compressor-clone-for-auto-release.67435/)
- No published measurement of release curves vs burst length, open-source implementation, or DAFx/AES paper on SSL Auto release was found.

### Inferences
- Memory: with tau_s about 5 s, a short burst of duration T charges the slow cap by only about (1 - exp(-T/(R_att*C_s))) of the way, and the attack resistor (0.1 to 30 ms settings imply small R_att) limits it, so a long overload brings v_s to near the drive level while a short transient leaves it near zero; the release is then the max/sum of a fast decaying v_f and a slowly decaying v_s, giving a biexponential tail whose slow amplitude grows with overload duration. Depth: slow-cap charge is proportional to detector excess above threshold, so deeper GR gives a larger slow component.
- Dependence on the attack setting: the slow cap fills faster with short attack settings (smaller R_att), so Auto releases slower after fast-attack settings than after slow attack for identical bursts.
- The control voltage decays exponentially in volts while GR_dB = k*V_c is exponential-law VCA output, so with a dB-linear VCA the GR in dB decays exponentially as well (dB linear in volts); the apparent "linear in dB" feel only appears with a log detector. The feedback loop further alters this: as GR falls, the sidechain VCA passes more signal, raising detector input, so release slows as threshold is approached (explains the "last few dB slow" description) and short bursts overshoot less.
- Suggested model: states v_f, v_s (control volts); u(t) = max(0, ratio_scale*(|x*g|_rect) - V_diode - V_th); dv_f/dt = (u - v_f)/(R_att C_f) if u > v_f else -v_f/(R_f C_f); same for v_s; v_ctrl = combine(v_f, v_s) (max or sum); g_dB = -k*v_ctrl; feedback via g in the detector. Tau candidates per section 2.

### Gaps
- No measurements, plots or DSP write-ups; all behaviour claims about memory are inferred from the RC structure, not measured.
- Which combining rule (max, sum, charge sharing) is used is unknown.
- API 2500 and DBX-202 VCA clones, Rick Jeffs, THAT 2181 application notes were not found/opened (no usable results), so nothing is stated about them.
