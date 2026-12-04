// Render driver for a GENERATED SNEX header (complens.export.generate_snex_header), compiled
// as plain C++ against header_snex_shim.h. Same command line as header_driver.cpp:
//   snex_driver <in.wav> <out.wav> <gr.f32> [switch=F:I,F:I,...] [analog=V] [antoggle=F:V,...]
// The per-sample GR is read from the gr0 / gr1 members after each frame (the geOut0 / geOut1
// members, the GR the gain cell applies, when compiled with /DSNEX_HAS_ANALOG). analog=V sets the
// analogStereo member after prepare, antoggle=F:V sets it before frame F. Mono or stereo input.
#include "header_snex_shim.h"
#include "universal_compressor.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct Frame
{
    float* p;
    int n;
    int size() const { return n; }
    float& operator[](int i) { return p[i]; }
};

static bool readAll(const char* path, std::vector<unsigned char>& b)
{
    FILE* f = std::fopen(path, "rb");
    if (!f)
        return false;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    b.resize(static_cast<size_t>(n));
    const size_t got = b.empty() ? 0 : std::fread(b.data(), 1, b.size(), f);
    std::fclose(f);
    return got == b.size();
}

static uint32_t rd32(const unsigned char* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | (static_cast<uint32_t>(p[3]) << 24); }

int main(int argc, char** argv)
{
    if (argc < 4)
        return 2;
    std::vector<unsigned char> b;
    if (!readAll(argv[1], b) || b.size() < 44)
        return 2;
    size_t pos = 12;
    int channels = 0, rate = 0;
    const unsigned char* data = nullptr;
    size_t bytes = 0;
    while (pos + 8 <= b.size())
    {
        const uint32_t sz = rd32(&b[pos + 4]);
        if (std::memcmp(&b[pos], "fmt ", 4) == 0)
        {
            channels = b[pos + 10] | (b[pos + 11] << 8);
            rate = static_cast<int>(rd32(&b[pos + 12]));
        }
        else if (std::memcmp(&b[pos], "data", 4) == 0)
        {
            data = &b[pos + 8];
            bytes = std::min<size_t>(sz, b.size() - pos - 8);
            break;
        }
        pos += 8 + sz + (sz & 1);
    }
    if (!data || channels < 1 || channels > 2)
        return 2;
    const long frames = static_cast<long>(bytes / 4 / static_cast<size_t>(channels));
    std::vector<float> in(static_cast<size_t>(frames * channels));
    std::memcpy(in.data(), data, in.size() * 4);

    struct Sw { long frame; int index; };
    std::vector<Sw> sw, an;
    int analogStart = -1;
    for (int a = 4; a < argc; ++a)
    {
        const std::string arg = argv[a];
        if (arg.rfind("analog=", 0) == 0)
            analogStart = std::atoi(arg.c_str() + 7);
        if (arg.rfind("antoggle=", 0) == 0)
        {
            const char* s = arg.c_str() + 9;
            while (*s)
            {
                char* end = nullptr;
                const long fr = std::strtol(s, &end, 10);
                const int val = static_cast<int>(std::strtol(end + 1, &end, 10));
                an.push_back({ fr, val });
                s = (*end == ',') ? end + 1 : end;
            }
        }
        if (arg.rfind("switch=", 0) == 0)
        {
            const char* s = arg.c_str() + 7;
            while (*s)
            {
                char* end = nullptr;
                const long fr = std::strtol(s, &end, 10);
                const int idx = static_cast<int>(std::strtol(end + 1, &end, 10));
                sw.push_back({ fr, idx });
                s = (*end == ',') ? end + 1 : end;
            }
        }
    }

    universal_compressor<1> comp;
    PrepareSpecs ps;
    ps.sampleRate = static_cast<double>(rate);
    comp.prepare(ps);
    if (analogStart >= 0)
        comp.analogStereo = static_cast<float>(analogStart);
    std::vector<float> gr(in.size()), out(in.size());
    size_t next = 0, nextAn = 0;
    for (long i = 0; i < frames; ++i)
    {
        while (nextAn < an.size() && an[nextAn].frame <= i)
        {
            comp.analogStereo = static_cast<float>(an[nextAn].index);
            ++nextAn;
        }
        while (next < sw.size() && sw[next].frame <= i)
        {
#ifdef CPP_HAS_BEHAVIOURS
            comp.setReleaseBehaviour(sw[next].index);
#endif
            ++next;
        }
        float s[2] = { in[static_cast<size_t>(i * channels)], channels > 1 ? in[static_cast<size_t>(i * channels + 1)] : 0.0f };
        Frame f{ s, channels };
        comp.processFrame(f);
        for (int c = 0; c < channels; ++c)
        {
            out[static_cast<size_t>(i * channels + c)] = s[c];
#ifdef SNEX_HAS_ANALOG
            gr[static_cast<size_t>(i * channels + c)] = c == 0 ? comp.geOut0 : comp.geOut1;
#else
            gr[static_cast<size_t>(i * channels + c)] = c == 0 ? comp.gr0 : comp.gr1;
#endif
        }
    }
    std::vector<unsigned char> v;
    auto p32 = [&](uint32_t x) { for (int k = 0; k < 4; ++k) v.push_back(static_cast<unsigned char>(x >> (8 * k))); };
    auto p16 = [&](uint16_t x) { v.push_back(static_cast<unsigned char>(x)); v.push_back(static_cast<unsigned char>(x >> 8)); };
    const uint32_t nb = static_cast<uint32_t>(out.size() * 4);
    v.insert(v.end(), { 'R', 'I', 'F', 'F' }); p32(36 + nb);
    v.insert(v.end(), { 'W', 'A', 'V', 'E', 'f', 'm', 't', ' ' });
    p32(16); p16(3); p16(static_cast<uint16_t>(channels)); p32(static_cast<uint32_t>(rate));
    p32(static_cast<uint32_t>(rate * channels * 4)); p16(static_cast<uint16_t>(channels * 4)); p16(32);
    v.insert(v.end(), { 'd', 'a', 't', 'a' }); p32(nb);
    FILE* fo = std::fopen(argv[2], "wb");
    FILE* fg = std::fopen(argv[3], "wb");
    if (!fo || !fg)
        return 2;
    std::fwrite(v.data(), 1, v.size(), fo);
    std::fwrite(out.data(), 4, out.size(), fo);
    std::fwrite(gr.data(), 4, gr.size(), fg);
    std::fclose(fo);
    std::fclose(fg);
    return 0;
}
