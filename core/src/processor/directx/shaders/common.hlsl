#ifndef AC_CORE_DIRECTX_SHADERS_COMMON_HLSLI
#define AC_CORE_DIRECTX_SHADERS_COMMON_HLSLI

#define Identity(v) (v)
#define ReLU(v) (max((v), 0.0f))
#define LReLU(v, n) (max((v), (v) * (n)))
#define PReLU(v, n) (max((v), 0.0f) + (n) * min((v), 0.0f))

#endif
