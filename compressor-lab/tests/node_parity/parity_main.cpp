// Parity harness for CompLensCore.h.
//
// usage: parity_main <model.f32> <in.f32> <out.f32> <gr.f32> <sampleRate>
//                    <channels> <blockSize> [key=value ...]
//
// All files are raw little-endian float32, no header.
//   model.f32  flat model array (complens/node_format.py encode())
//   in.f32     INTERLEAVED audio, <channels> channels
//   out.f32    INTERLEAVED processed audio
//   gr.f32     INTERLEAVED per-sample gain reduction in dB (same layout)
// Optional key=value arguments (applied after loadModel, before processing):
//   sc=<file>:<chs>   interleaved external sidechain file with <chs> channels;
//                     also sets the sidechain source to External
//   input= threshold= ratio= knee= attack= release= makeup= mix=
//   link= scsource= hpf= lpf= compat=0|1
// Prints "minGain <value>" (smallest block minimum gain) and
// "lastgr <value>" to stdout.

#include "../../../hise/ThirdParty/src/CompLensCore.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static bool readFloats(const char* path, std::vector<float>& out)
{
    FILE* f = std::fopen(path, "rb");
    if (!f)
        return false;
    std::fseek(f, 0, SEEK_END);
    const long bytes = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    out.resize(static_cast<size_t>(bytes) / sizeof(float));
    const size_t got = out.empty() ? 0 : std::fread(out.data(), sizeof(float), out.size(), f);
    std::fclose(f);
    return got == out.size();
}

static bool writeFloats(const char* path, const std::vector<float>& v)
{
    FILE* f = std::fopen(path, "wb");
    if (!f)
        return false;
    const size_t put = v.empty() ? 0 : std::fwrite(v.data(), sizeof(float), v.size(), f);
    std::fclose(f);
    return put == v.size();
}

int main(int argc, char** argv)
{
    if (argc < 8)
    {
        std::fprintf(stderr, "usage: parity_main model in out gr sr channels block [key=value ...]\n");
        return 2;
    }
    std::vector<float> model, in, sc;
    if (!readFloats(argv[1], model) || !readFloats(argv[2], in))
    {
        std::fprintf(stderr, "cannot read input files\n");
        return 2;
    }
    const double sr = std::atof(argv[5]);
    const int channels = std::atoi(argv[6]);
    const int block = std::atoi(argv[7]);
    if (channels < 1 || block < 1 || in.size() % static_cast<size_t>(channels) != 0)
    {
        std::fprintf(stderr, "bad channels/block/input size\n");
        return 2;
    }
    const int frames = static_cast<int>(in.size() / static_cast<size_t>(channels));

    complens::runtime::Compressor comp;
    if (!comp.loadModel(model.data(), static_cast<int>(model.size())))
    {
        std::fprintf(stderr, "loadModel failed\n");
        return 3;
    }
    comp.prepare(sr, channels);

    int scChannels = 0;
    for (int a = 8; a < argc; ++a)
    {
        const std::string arg = argv[a];
        const size_t eq = arg.find('=');
        if (eq == std::string::npos)
            continue;
        const std::string key = arg.substr(0, eq);
        const std::string val = arg.substr(eq + 1);
        const float v = static_cast<float>(std::atof(val.c_str()));
        if (key == "sc")
        {
            const size_t colon = val.rfind(':');
            scChannels = std::atoi(val.substr(colon + 1).c_str());
            if (!readFloats(val.substr(0, colon).c_str(), sc) || scChannels < 1
                || sc.size() < static_cast<size_t>(frames) * static_cast<size_t>(scChannels))
            {
                std::fprintf(stderr, "bad sidechain\n");
                return 2;
            }
            comp.setSidechainSource(complens::runtime::kScExternal);
        }
        else if (key == "input") comp.setInputGainDb(v);
        else if (key == "threshold") comp.setThresholdDb(v);
        else if (key == "ratio") comp.setRatio(v);
        else if (key == "knee") comp.setKneeDb(v);
        else if (key == "attack") comp.setAttackMs(v);
        else if (key == "release") comp.setReleaseMs(v);
        else if (key == "makeup") comp.setMakeupDb(v);
        else if (key == "mix") comp.setMix(v);
        else if (key == "link") comp.setStereoLink(static_cast<int>(v));
        else if (key == "scsource") comp.setSidechainSource(static_cast<int>(v));
        else if (key == "hpf") comp.setSidechainHPF(v);
        else if (key == "lpf") comp.setSidechainLPF(v);
        else if (key == "compat") comp.setPythonSlowPathCompat(v != 0.0f);
        else
        {
            std::fprintf(stderr, "unknown key %s\n", key.c_str());
            return 2;
        }
    }

    // De-interleave into planar buffers.
    const size_t nf = static_cast<size_t>(frames);
    std::vector<std::vector<float>> planar(static_cast<size_t>(channels), std::vector<float>(nf));
    for (size_t i = 0; i < nf; ++i)
        for (int c = 0; c < channels; ++c)
            planar[static_cast<size_t>(c)][i] = in[i * static_cast<size_t>(channels) + static_cast<size_t>(c)];
    std::vector<std::vector<float>> scPlanar;
    for (int c = 0; c < scChannels; ++c)
    {
        scPlanar.emplace_back(nf);
        for (size_t i = 0; i < nf; ++i)
            scPlanar[static_cast<size_t>(c)][i] = sc[i * static_cast<size_t>(scChannels) + static_cast<size_t>(c)];
    }

    std::vector<float> gr(in.size());
    std::vector<float> grBlock(static_cast<size_t>(block) * static_cast<size_t>(channels));
    float minGain = 1.0f;
    float* io[complens::runtime::Compressor::kMaxChannels];
    const float* scp[complens::runtime::Compressor::kMaxChannels];
    for (int pos = 0; pos < frames; pos += block)
    {
        const int n = frames - pos < block ? frames - pos : block;
        for (int c = 0; c < channels; ++c)
            io[c] = planar[static_cast<size_t>(c)].data() + pos;
        for (int c = 0; c < scChannels; ++c)
            scp[c] = scPlanar[static_cast<size_t>(c)].data() + pos;
        comp.process(io, channels, scChannels > 0 ? scp : nullptr, scChannels, n, grBlock.data());
        if (comp.getBlockMinGain() < minGain)
            minGain = comp.getBlockMinGain();
        std::memcpy(gr.data() + static_cast<size_t>(pos) * static_cast<size_t>(channels), grBlock.data(),
                    static_cast<size_t>(n) * static_cast<size_t>(channels) * sizeof(float));
    }

    std::vector<float> out(in.size());
    for (size_t i = 0; i < nf; ++i)
        for (int c = 0; c < channels; ++c)
            out[i * static_cast<size_t>(channels) + static_cast<size_t>(c)] = planar[static_cast<size_t>(c)][i];
    if (!writeFloats(argv[3], out) || !writeFloats(argv[4], gr))
    {
        std::fprintf(stderr, "cannot write outputs\n");
        return 2;
    }
    std::printf("minGain %.9g\nlastgr %.9g\n", static_cast<double>(minGain),
                static_cast<double>(comp.getGainReductionDb()));
    return 0;
}
