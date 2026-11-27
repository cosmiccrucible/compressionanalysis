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
1 Threshold (-60..0, default -16.5652)
2 Ratio (1..40, default 4.5)
3 Attack (0.01..100, default 0)
4 Release (1..5000, default 6.23038)
5 Output Gain (-24..24, default -13.1665)

Native C++ path
Include UniversalCompressor.h, call prepare(sampleRate, channels), then
processBlock(float* const* channels, int numChannels, int numSamples).
The header is C++17 and has no JUCE dependency.

Fitted summary
topology: feedforward
detector: rms
threshold: -16.565 dB (rms domain)
ratio: 4.500
knee: 0.000 dB
attack: 0.000 ms
release: 6.230 ms (single)
makeup: -13.166 dB
sidechain filters: 1
stereo link: independent

See docs/HISE_INTEGRATION.md in the CompLens repository for details.
