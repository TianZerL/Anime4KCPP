#ifdef AC_CORE_WITH_CPU_FEATURES
#   include <cpu_features_macros.h>
#   if defined(CPU_FEATURES_ARCH_X86)
#       include <cpuinfo_x86.h>
#   elif defined(CPU_FEATURES_ARCH_ARM)
#       include <cpuinfo_arm.h>
#   elif defined(CPU_FEATURES_ARCH_AARCH64)
#       include <cpuinfo_aarch64.h>
#   elif defined(CPU_FEATURES_ARCH_RISCV)
#       include <cpuinfo_riscv.h>
#   elif defined(CPU_FEATURES_ARCH_LOONGARCH)
#       include <cpuinfo_loongarch.h>
#   elif defined(CPU_FEATURES_ARCH_MIPS)
#       include <cpuinfo_mips.h>
#   elif defined(CPU_FEATURES_ARCH_PPC)
#       include <cpuinfo_ppc.h>
#   endif
#endif

#ifdef AC_CORE_WITH_RUAPU
#   define RUAPU_IMPLEMENTATION
#   include <ruapu.h>
#endif

#include "AC/Core/SIMD.hpp"

#define gISA (ac::core::simd::detail::ISA::instance())

namespace ac::core::simd::detail
{
    struct ISA
    {
    public:
        bool sse = false;
        bool sse2 = false;
        bool avx = false;
        bool avx2 = false;
        bool avx512 = false;
        bool fma = false;
        bool neon = false;
        bool rvv = false;
        bool lsx = false;
        bool lasx = false;
        bool msa = false;
        bool altivec = false;
        bool vsx = false;
    public:
        static const ISA& instance() noexcept
        {
            static const ISA isa{};
            return isa;
        }
    private:
        ISA() noexcept
        {
#       if defined(__x86_64__) || defined(__amd64__) || defined(_M_X64) || defined(_M_AMD64) || defined(__SSE__) || (defined(_M_IX86_FP) && _M_IX86_FP >= 1)
            sse |= true;
#       endif
#       if defined(__x86_64__) || defined(__amd64__) || defined(_M_X64) || defined(_M_AMD64) || defined(__SSE2__) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
            sse2 |= true;
#       endif
#       if defined(__AVX__)
            avx |= true;
#       endif
#       if defined(__AVX2__)
            avx2 |= true;
#       endif
#       if defined(__AVX512F__)
            avx512 |= true;
#       endif
#       if defined(__FMA__) || (defined(_MSC_VER) && defined(__AVX2__))
            fma |= true;
#       endif
#       if defined(__aarch64__) || defined(__arm64__) || defined(_M_ARM64) || defined(_M_ARM) || defined(__ARM_NEON) || defined(__ARM_NEON__)
            neon |= true;
#       endif
#       if defined(__riscv_vector)
            rvv |= true;
#       endif
#       if defined(__loongarch_sx)
            lsx |= true;
#       endif
#       if defined(__loongarch_asx)
            lasx |= true;
#       endif
#       if defined(__mips_msa)
            msa |= true;
#       endif
#       if defined(__ALTIVEC__)
            altivec |= true;
#       endif
#       if defined(__VSX__)
            vsx |= true;
#       endif

#       ifdef AC_CORE_WITH_CPU_FEATURES
#       if defined(CPU_FEATURES_ARCH_X86)
            const auto features = cpu_features::GetX86Info().features;
            sse |= static_cast<bool>(features.sse);
            sse2 |= static_cast<bool>(features.sse2);
            avx |= static_cast<bool>(features.avx);
            avx2 |= static_cast<bool>(features.avx2);
            avx512 |= static_cast<bool>(features.avx512f);
            fma |= static_cast<bool>(features.fma3);
#       elif defined(CPU_FEATURES_ARCH_ARM)
            const auto features = cpu_features::GetArmInfo().features;
            neon |= static_cast<bool>(features.neon);
#       elif defined(CPU_FEATURES_ARCH_AARCH64)
            const auto features = cpu_features::GetAarch64Info().features;
            neon |= static_cast<bool>(features.asimd);
#       elif defined(CPU_FEATURES_ARCH_RISCV)
            const auto features = cpu_features::GetRiscvInfo().features;
            rvv |= static_cast<bool>(features.V);
#       elif defined(CPU_FEATURES_ARCH_LOONGARCH)
            const auto features = cpu_features::GetLoongArchInfo().features;
            lsx |= static_cast<bool>(features.LSX);
            lasx |= static_cast<bool>(features.LASX);
#       elif defined(CPU_FEATURES_ARCH_MIPS)
            const auto features = cpu_features::GetMipsInfo().features;
            msa |= static_cast<bool>(features.msa);
#       elif defined(CPU_FEATURES_ARCH_PPC)
            const auto features = cpu_features::GetPPCInfo().features;
            altivec |= static_cast<bool>(features.altivec);
            vsx |= static_cast<bool>(features.vsx);
#       endif
#       endif

#       ifdef AC_CORE_WITH_RUAPU
            ruapu_init();
            sse |= static_cast<bool>(ruapu_supports("sse"));
            sse2 |= static_cast<bool>(ruapu_supports("sse2"));
            avx |= static_cast<bool>(ruapu_supports("avx"));
            avx2 |= static_cast<bool>(ruapu_supports("avx2"));
            avx512 |= static_cast<bool>(ruapu_supports("avx512f"));
            fma |= static_cast<bool>(ruapu_supports("fma"));
            neon |= static_cast<bool>(ruapu_supports("neon"));
            rvv |= static_cast<bool>(ruapu_supports("v"));
            lsx |= static_cast<bool>(ruapu_supports("lsx"));
            lasx |= static_cast<bool>(ruapu_supports("lasx"));
            msa |= static_cast<bool>(ruapu_supports("msa"));
            altivec |= static_cast<bool>(ruapu_supports("altivec"));
            vsx |= static_cast<bool>(ruapu_supports("vsx"));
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
