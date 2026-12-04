// Standalone render driver for CompLensCore.h (release behaviour parity).
//
// usage: cpp_parity <model.f32> <in.wav> <out.wav> <gr.f32> [block=N] [switch=F:I,F:I,...]
//                   [release=ms] [attack=ms] [link=N] [grdist=0|1] [grtoggle=F:V,F:V,...]
//                   [analog=0|1] [antoggle=F:V,F:V,...]
//
//   model.f32   raw little-endian float32 flat model array (complens/node_format.py encode())
//   in.wav      IEEE float32 WAV (1 or 2 channels), any sample rate
//   out.wav     processed audio, IEEE float32 WAV
//   gr.f32      INTERLEAVED per-sample gain reduction in dB (raw float32)
//   block=N     process block size (default 512); blocks are also split at every switch
//   switch=...  release behaviour switches: at frame F (before that sample is processed)
//               call setReleaseBehaviour(I)
//   release=, attack=  node knob values in ms (default: the model's)
//   link=N      node "Stereo Link" parameter: 0 max, 1 mean, 2 sum, 3 independent (default: the model's)
//   grdist=V    node "GR Distortion" toggle, 0 / 1 (default: the model's gr_dist_enabled)
//   grtoggle=.. GR Distortion toggles: at frame F (before that sample) call setGrDistortion(V)
//   analog=V    node "Analogue Stereo" switch, 0 / 1 (default: the model's flag)
//   antoggle=.. Analogue Stereo switches: at frame F (before that sample) call setAnalogStereo(V)
//
// Prints "frames N behaviours B" on success.
#include "../../../hise/ThirdParty/src/CompLensCore.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace
{
bool readFile(const char* path, std::vector<unsigned char>& out)
{
    FILE* f = std::fopen(path, "rb");
    if (!f)
        return false;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    out.resize(static_cast<size_t>(n));
    const size_t got = out.empty() ? 0 : std::fread(out.data(), 1, out.size(), f);
    std::fclose(f);
    return got == out.size();
}

uint32_t rd32(const unsigned char* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | (static_cast<uint32_t>(p[3]) << 24); }
uint16_t rd16(const unsigned char* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }

// Minimal RIFF reader: IEEE float32 (format 3, or extensible with a float subformat) only.
bool readWav(const char* path, std::vector<float>& data, int& channels, int& rate)
{
    std::vector<unsigned char> b;
    if (!readFile(path, b) || b.size() < 12 || std::memcmp(b.data(), "RIFF", 4) != 0
        || std::memcmp(b.data() + 8, "WAVE", 4) != 0)
        return false;
    size_t pos = 12;
    int fmtTag = 0, bits = 0;
    channels = 0;
    rate = 0;
    while (pos + 8 <= b.size())
    {
        const uint32_t sz = rd32(&b[pos + 4]);
        const unsigned char* body = &b[pos + 8];
        if (std::memcmp(&b[pos], "fmt ", 4) == 0 && sz >= 16)
        {
            fmtTag = rd16(body);
            channels = rd16(body + 2);
            rate = static_cast<int>(rd32(body + 4));
            bits = rd16(body + 14);
            if (fmtTag == 0xFFFE && sz >= 26)
                fmtTag = rd16(body + 24);
        }
        else if (std::memcmp(&b[pos], "data", 4) == 0)
        {
            if (fmtTag != 3 || bits != 32 || channels < 1)
                return false;
            const size_t avail = std::min<size_t>(sz, b.size() - (pos + 8));
            data.resize(avail / 4);
            std::memcpy(data.data(), body, data.size() * 4);
            return true;
        }
        pos += 8 + sz + (sz & 1);
    }
    return false;
}

void put32(std::vector<unsigned char>& v, uint32_t x) { for (int i = 0; i < 4; ++i) v.push_back(static_cast<unsigned char>(x >> (8 * i))); }
void put16(std::vector<unsigned char>& v, uint16_t x) { v.push_back(static_cast<unsigned char>(x)); v.push_back(static_cast<unsigned char>(x >> 8)); }

bool writeWav(const char* path, const std::vector<float>& d, int channels, int rate)
{
    std::vector<unsigned char> v;
    const uint32_t bytes = static_cast<uint32_t>(d.size() * 4);
    v.insert(v.end(), { 'R', 'I', 'F', 'F' });
    put32(v, 36 + bytes);
    v.insert(v.end(), { 'W', 'A', 'V', 'E', 'f', 'm', 't', ' ' });
    put32(v, 16); put16(v, 3); put16(v, static_cast<uint16_t>(channels)); put32(v, static_cast<uint32_t>(rate));
    put32(v, static_cast<uint32_t>(rate * channels * 4)); put16(v, static_cast<uint16_t>(channels * 4)); put16(v, 32);
    v.insert(v.end(), { 'd', 'a', 't', 'a' });
    put32(v, bytes);
    FILE* f = std::fopen(path, "wb");
    if (!f)
        return false;
    bool ok = std::fwrite(v.data(), 1, v.size(), f) == v.size();
    ok = ok && (d.empty() || std::fwrite(d.data(), 4, d.size(), f) == d.size());
    std::fclose(f);
    return ok;
}
} // namespace

int main(int argc, char** argv)
{
    if (argc < 5)
    {
        std::fprintf(stderr, "usage: cpp_parity model.f32 in.wav out.wav gr.f32 [block=N] [switch=F:I,...] [release=ms] [attack=ms]\n");
        return 2;
    }
    std::vector<unsigned char> raw;
    if (!readFile(argv[1], raw) || raw.size() % 4 != 0)
    {
        std::fprintf(stderr, "cannot read model\n");
        return 2;
    }
    std::vector<float> model(raw.size() / 4);
    std::memcpy(model.data(), raw.data(), raw.size());
    std::vector<float> in;
    int channels = 0, rate = 0;
    if (!readWav(argv[2], in, channels, rate) || channels > 2)
    {
        std::fprintf(stderr, "cannot read input wav (float32, 1-2 channels)\n");
        return 2;
    }
    int block = 512;
    struct Sw { long frame; int index; };
    std::vector<Sw> switches;
    double release = -1.0, attack = -1.0;
    int link = -1, grdist = -1, analog = -1;
    std::vector<Sw> toggles, antoggles;
    for (int a = 5; a < argc; ++a)
    {
        const std::string arg = argv[a];
        if (arg.rfind("block=", 0) == 0)
            block = std::max(1, std::atoi(arg.c_str() + 6));
        else if (arg.rfind("release=", 0) == 0)
            release = std::atof(arg.c_str() + 8);
        else if (arg.rfind("attack=", 0) == 0)
            attack = std::atof(arg.c_str() + 7);
        else if (arg.rfind("link=", 0) == 0)
            link = std::atoi(arg.c_str() + 5);
        else if (arg.rfind("grdist=", 0) == 0)
            grdist = std::atoi(arg.c_str() + 7);
        else if (arg.rfind("analog=", 0) == 0)
            analog = std::atoi(arg.c_str() + 7);
        else if (arg.rfind("grtoggle=", 0) == 0 || arg.rfind("antoggle=", 0) == 0)
        {
            std::vector<Sw>& dst = arg[0] == 'g' ? toggles : antoggles;
            const char* s = arg.c_str() + 9;
            while (*s)
            {
                char* end = nullptr;
                const long fr = std::strtol(s, &end, 10);
                if (*end != ':')
                    return 2;
                const int v = static_cast<int>(std::strtol(end + 1, &end, 10));
                dst.push_back({ fr, v });
                s = (*end == ',') ? end + 1 : end;
            }
        }
        else if (arg.rfind("switch=", 0) == 0)
        {
            const char* s = arg.c_str() + 7;
            while (*s)
            {
                char* end = nullptr;
                const long fr = std::strtol(s, &end, 10);
                if (*end != ':')
                    return 2;
                const int idx = static_cast<int>(std::strtol(end + 1, &end, 10));
                switches.push_back({ fr, idx });
                s = (*end == ',') ? end + 1 : end;
            }
        }
        else
        {
            std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
            return 2;
        }
    }

    complens::runtime::Compressor comp;
    if (!comp.loadModel(model.data(), static_cast<int>(model.size())))
    {
        std::fprintf(stderr, "loadModel failed\n");
        return 3;
    }
    comp.prepare(static_cast<double>(rate), channels);
    if (release > 0.0)
        comp.setReleaseMs(static_cast<float>(release));
    if (attack > 0.0)
        comp.setAttackMs(static_cast<float>(attack));
    if (link >= 0)
        comp.setStereoLink(link);
    if (grdist >= 0)
        comp.setGrDistortion(grdist != 0);
    if (analog >= 0)
        comp.setAnalogStereo(analog != 0);

    const long frames = static_cast<long>(in.size() / static_cast<size_t>(channels));
    std::vector<std::vector<float>> planar(static_cast<size_t>(channels), std::vector<float>(static_cast<size_t>(frames)));
    for (long i = 0; i < frames; ++i)
        for (int c = 0; c < channels; ++c)
            planar[static_cast<size_t>(c)][static_cast<size_t>(i)] = in[static_cast<size_t>(i * channels + c)];
    std::vector<float> gr(in.size());
    std::vector<float> grBlock(static_cast<size_t>(block) * static_cast<size_t>(channels));
    float* io[2];
    size_t nextSw = 0, nextTg = 0, nextAn = 0;
    for (long pos = 0; pos < frames;)
    {
        while (nextSw < switches.size() && switches[nextSw].frame <= pos)
            comp.setReleaseBehaviour(switches[nextSw++].index);
        while (nextTg < toggles.size() && toggles[nextTg].frame <= pos)
            comp.setGrDistortion(toggles[nextTg++].index != 0);
        while (nextAn < antoggles.size() && antoggles[nextAn].frame <= pos)
            comp.setAnalogStereo(antoggles[nextAn++].index != 0);
        long n = std::min<long>(block, frames - pos);
        if (nextSw < switches.size())
            n = std::min<long>(n, switches[nextSw].frame - pos);
        if (nextTg < toggles.size())
            n = std::min<long>(n, toggles[nextTg].frame - pos);
        if (nextAn < antoggles.size())
            n = std::min<long>(n, antoggles[nextAn].frame - pos);
        for (int c = 0; c < channels; ++c)
            io[c] = planar[static_cast<size_t>(c)].data() + pos;
        comp.process(io, channels, nullptr, 0, static_cast<int>(n), grBlock.data());
        std::memcpy(gr.data() + static_cast<size_t>(pos * channels), grBlock.data(),
                    static_cast<size_t>(n * channels) * sizeof(float));
        pos += n;
    }
    std::vector<float> out(in.size());
    for (long i = 0; i < frames; ++i)
        for (int c = 0; c < channels; ++c)
            out[static_cast<size_t>(i * channels + c)] = planar[static_cast<size_t>(c)][static_cast<size_t>(i)];
    FILE* g = std::fopen(argv[4], "wb");
    if (!g || !writeWav(argv[3], out, channels, rate) || std::fwrite(gr.data(), 4, gr.size(), g) != gr.size())
    {
        std::fprintf(stderr, "cannot write output\n");
        return 2;
    }
    std::fclose(g);
    std::printf("frames %ld behaviours %d\n", frames, comp.getReleaseBehaviourCount());
    return 0;
}
