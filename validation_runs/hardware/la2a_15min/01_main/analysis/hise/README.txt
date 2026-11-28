CompLens HISE export
===================

SNEX path (recommended)
1. Copy universal_compressor.h to:
   <Project>/DspNetworks/CodeLibrary/snex_node/universal_compressor.h
2. Copy universal_compressor.xml to:
   <Project>/DspNetworks/Networks/universal_compressor.xml
3. Reload the project and open the universal_compressor network.
4. Compile the network. For a release build, compile the network to C++.

Profile: la2a
Parameter order in the network XML must match setParameter<P> in the header:
0 Input Drive (-24..24, default 0)
1 Peak Reduction (-60..0, default -16.7897)
2 Output Gain (-24..24, default -1.5125)

Native C++ path
Include UniversalCompressor.h, call prepare(sampleRate, channels), then
processBlock(float* const* channels, int numChannels, int numSamples).
The header is C++17 and has no JUCE dependency.

Fitted summary
topology: feedforward
detector: peak
threshold: -16.790 dB (peak domain)
ratio: 4.300
knee: 3.500 dB
attack: 21.613 ms
release: 250.488 ms (dual)
makeup: -1.512 dB
sidechain filters: 1
stereo link: max

See docs/HISE_INTEGRATION.md in the CompLens repository for details.
