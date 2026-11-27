CompLens HISE export
===================

SNEX path (recommended)
1. Copy universal_compressor.h to:
   <Project>/DspNetworks/CodeLibrary/snex_node/universal_compressor.h
2. Copy universal_compressor.xml to:
   <Project>/DspNetworks/Networks/universal_compressor.xml
3. Reload the project and open the universal_compressor network.
4. Compile the network. For a release build, compile the network to C++.

Profile: clone
Parameter order in the network XML must match setParameter<P> in the header:
0 Threshold (-60..0, default -23.9897)
1 Ratio (1..40, default 4)
2 Knee (0..36, default 6)
3 Attack (0.01..500, default 4.8262)
4 Release (1..10000, default 112.475)
5 Makeup (-36..36, default 0)
6 Mix (0..1, default 1)
7 Detector (0..1, default 0)
8 Topology (0..1, default 0)
9 SC HPF (20..2000, default 20)
10 SC LPF (200..20000, default 20000)
11 Stereo Link (0..2, default 0)
12 Output Drive (0..12, default 0)

Native C++ path
Include UniversalCompressor.h, call prepare(sampleRate, channels), then
processBlock(float* const* channels, int numChannels, int numSamples).
The header is C++17 and has no JUCE dependency.

Fitted summary
topology: feedforward
detector: peak
threshold: -23.990 dB (peak domain)
ratio: 4.000
knee: 6.000 dB
attack: 4.826 ms
release: 112.475 ms (single)
makeup: -0.000 dB
sidechain filters: 0
stereo link: max

See docs/HISE_INTEGRATION.md in the CompLens repository for details.
