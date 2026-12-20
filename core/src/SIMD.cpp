#define RUAPU_IMPLEMENTATION
#include "ruapu.h"

#include "AC/Core/SIMD.hpp"

#define gISA (ac::core::simd::detail::ISA::instance())

namespace ac::core::simd::detail
{
    struct ISA
    {
    public:
        bool sse;
        bool sse2;
        bool avx;
        bool avx2;
        bool avx512;
        bool fma;
        bool neon;
        bool rvv;
        bool lsx;
        bool lasx;
        bool msa;
        bool altivec;
        bool vsx;
    public:
        static const ISA& instance() noexcept
        {
            static const ISA isa{};
            return isa;
        }
    private:
        ISA() noexcept
        {
#if defined(__aarch64__) || defined(_M_ARM64)
            // NEON is mandatory on AArch64 and the other instruction sets do not exist there, so no runtime probe is needed.
            // ruapu probes by executing instructions and catching SIGILL, which kills host processes that route
            // hardware exceptions elsewhere (seen when loading the VapourSynth filter on macOS).
            sse = sse2 = avx = avx2 = avx512 = fma = false;
            rvv = lsx = lasx = msa = altivec = vsx = false;
            neon = true;
#else
            ruapu_init();
            sse = ruapu_supports("sse");
            sse2 = ruapu_supports("sse2");
            avx = ruapu_supports("avx");
            avx2 = ruapu_supports("avx2");
            avx512 = ruapu_supports("avx512f");
            fma = ruapu_supports("fma");
            neon = ruapu_supports("neon");
            rvv = ruapu_supports("v");
            lsx = ruapu_supports("lsx");
            lasx = ruapu_supports("lasx");
            msa = ruapu_supports("msa");
            altivec = ruapu_supports("altivec");
            vsx = ruapu_supports("vsx");
#endif
        }
    };
}

bool ac::core::simd::supportSSE() noexcept
{
    return gISA.sse;
}
bool ac::core::simd::supportSSE2() noexcept
{
    return gISA.sse2;
}
bool ac::core::simd::supportAVX() noexcept
{
    return gISA.avx;
}
bool ac::core::simd::supportAVX2() noexcept
{
    return gISA.avx2;
}
bool ac::core::simd::supportAVX512() noexcept
{
    return gISA.avx512;
}
bool ac::core::simd::supportFMA() noexcept
{
    return gISA.fma;
}
bool ac::core::simd::supportNEON() noexcept
{
    return gISA.neon;
}
bool ac::core::simd::supportRVV() noexcept
{
    return gISA.rvv;
}
bool ac::core::simd::supportLSX() noexcept
{
    return gISA.lsx;
}
bool ac::core::simd::supportLASX() noexcept
{
    return gISA.lasx;
}
bool ac::core::simd::supportMSA() noexcept
{
    return gISA.msa;
}
bool ac::core::simd::supportAltiVec() noexcept
{
    return gISA.altivec;
}
bool ac::core::simd::supportVSX() noexcept
{
    return gISA.vsx;
}
