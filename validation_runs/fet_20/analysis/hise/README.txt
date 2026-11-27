CompLens HISE export
===================

SNEX path (recommended)
1. Copy universal_compressor.h to:
   <Project>/DspNetworks/CodeLibrary/snex_node/universal_compressor.h
2. Copy universal_compressor.xml to:
   <Project>/DspNetworks/Networks/universal_compressor.xml
3. Reload the project and open the universal_compressor network.
4. Compile the network. For a release build, compile the network to C++.

Profile: fet
Parameter order in the network XML must match setParameter<P> in the header:
0 Input Drive (-24..24, default 0)
1 Threshold (-60..0, default -24.7897)
2 Ratio (1..40, default 4.1)
3 Attack (0.01..100, default 0)
4 Release (1..5000, default 5.7601)
5 Output Gain (-24..24, default -16.1668)

Native C++ path
Include UniversalCompressor.h, call prepare(sampleRate, channels), then
processBlock(float* const* channels, int numChannels, int numSamples).
The header is C++17 and has no JUCE dependency.

Fitted summary
topology: feedforward
detector: peak
threshold: -24.790 dB (peak domain)
ratio: 4.100
knee: 0.000 dB
attack: 0.000 ms
release: 5.760 ms (single)
makeup: -16.167 dB
sidechain filters: 1
stereo link: independent

See docs/HISE_INTEGRATION.md in the CompLens repository for details.
