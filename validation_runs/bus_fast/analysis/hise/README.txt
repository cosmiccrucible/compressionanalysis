CompLens HISE export
===================

SNEX path (recommended)
1. Copy universal_compressor.h to:
   <Project>/DspNetworks/CodeLibrary/snex_node/universal_compressor.h
2. Copy universal_compressor.xml to:
   <Project>/DspNetworks/Networks/universal_compressor.xml
3. Reload the project and open the universal_compressor network.
4. Compile the network. For a release build, compile the network to C++.

Profile: vca
Parameter order in the network XML must match setParameter<P> in the header:
0 Threshold (-60..0, default -28.1897)
1 Ratio (1..40, default 4.7)
2 Knee (0..36, default 23)
3 Attack (0.01..500, default 25.6211)
4 Release (1..10000, default 21.5553)
5 Makeup (-36..36, default -0.1172)
6 Mix (0..1, default 1)

Native C++ path
Include UniversalCompressor.h, call prepare(sampleRate, channels), then
processBlock(float* const* channels, int numChannels, int numSamples).
The header is C++17 and has no JUCE dependency.

Fitted summary
topology: feedforward
detector: peak
threshold: -28.190 dB (peak domain)
ratio: 4.700
knee: 23.000 dB
attack: 25.621 ms
release: 21.555 ms (single)
makeup: -0.117 dB
sidechain filters: 1
stereo link: max

See docs/HISE_INTEGRATION.md in the CompLens repository for details.
