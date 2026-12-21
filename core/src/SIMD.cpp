#ifdef AC_CORE_WITH_RUAPU
#   define RUAPU_IMPLEMENTATION
#   include "ruapu.h"
#endif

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
#       ifdef AC_CORE_WITH_RUAPU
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
#       else
#       if defined(__x86_64__) || defined(__amd64__) || defined(_M_X64) || defined(_M_AMD64)
            sse = true;
            sse2 = true;
#       else
            sse = false;
            sse2 = false;
#       endif
            avx = false;
            avx2 = false;
            avx512 = false;
            fma = false;
#       if defined(__aarch64__) || defined(__arm64__) || defined(_M_ARM64)
            neon = true;
#       else
            neon = false;
#       endif
            rvv = false;
            lsx = false;
            lasx = false;
            msa = false;
            altivec = false;
            vsx = false;
#       endif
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
