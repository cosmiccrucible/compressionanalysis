// Minimal stand-in for the HISE / SNEX names a generated universal_compressor.h uses, so the
// header compiles as plain C++17 for the parity test (no HISE). Not part of the product.
#pragma once
#include <algorithm>
#include <cmath>
#include <type_traits>

struct SnexMath
{
    template <class A, class B> static std::common_type_t<A, B> max(A a, B b) { return a > b ? a : b; }
    template <class A, class B> static std::common_type_t<A, B> min(A a, B b) { return a < b ? a : b; }
    template <class T> static T exp(T x) { return std::exp(x); }
    template <class T> static T sqrt(T x) { return std::sqrt(x); }
    template <class T> static T tanh(T x) { return std::tanh(x); }
    template <class T> static T cos(T x) { return std::cos(x); }
    template <class T> static T sin(T x) { return std::sin(x); }
    template <class T> static T log10(T x) { return std::log10(x); }
    template <class A, class B> static std::common_type_t<A, B> pow(A a, B b) { return std::pow(a, b); }
};
static SnexMath Math;

struct PrepareSpecs
{
    double sampleRate = 48000.0;
    int blockSize = 512;
    int numChannels = 2;
};

struct HiseEvent
{
};

#define SNEX_NODE(x)
