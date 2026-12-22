#include <metal_stdlib>

using namespace metal;

namespace ac
{
    // Image strides are in elements. Intermediate images are half with interleaved channels.
    struct Params
    {
        int srcW;
        int srcH;
        int srcStride;
        int dstStride;
        int res1Stride;
        int res2Stride;
        float scale1;
        float scale2;
    };

    constant constexpr int IDENTITY = 0;
    constant constexpr int RELU = 1;
    constant constexpr int PRELU = 2;

    template<int act>
    inline float activate(const float v, const int n, constant float* const alphas)
    {
        if (act == RELU) return fmax(v, 0.0f);
        if (act == PRELU) return fmax(v, 0.0f) + alphas[n] * fmin(v, 0.0f);
        return v;
    }

    inline float toFloat(const uchar v) { return static_cast<float>(v) / 255.0f; }
    inline float toFloat(const ushort v) { return static_cast<float>(v) / 65535.0f; }
    inline float toFloat(const half v) { return static_cast<float>(v); }
    inline float toFloat(const float v) { return v; }

    template<typename T> inline T fromFloat(const float v);
    template<> inline uchar fromFloat<uchar>(const float v) { return static_cast<uchar>(v * 255.0f + 0.5f); }
    template<> inline ushort fromFloat<ushort>(const float v) { return static_cast<ushort>(v * 65535.0f + 0.5f); }
    template<> inline half fromFloat<half>(const float v) { return static_cast<half>(v); }
    template<> inline float fromFloat<float>(const float v) { return v; }

    inline int index(const int x, const int y, const int w, const int h, const int stride, const int c)
    {
        return clamp(y, 0, h - 1) * stride + clamp(x, 0, w - 1) * c;
    }

    // out[n] = bias[n] + sum over the 3x3 neighbourhood and the cin channels, the same summation order as the CPU and CUDA paths
    template<int cin, int cout>
    inline void conv3x3(device const half* const src, thread float* const out,
        constant float* const kernels, constant float* const biases, constant Params& p, const int x, const int y)
    {
        for (int n = 0; n < cout; n++) out[n] = biases[n];
        for (int j = -1; j <= 1; j++)
        {
            for (int i = -1; i <= 1; i++)
            {
                device const half* const rptr = src + index(x + i, y + j, p.srcW, p.srcH, p.srcStride, cin);
                const int pos = (j + 1) * 3 + (i + 1);
                for (int c = 0; c < cin; c++)
                {
                    const float r = static_cast<float>(rptr[c]);
                    for (int n = 0; n < cout; n++) out[n] += r * kernels[n * cin * 9 + cin * pos + c];
                }
            }
        }
    }
}

template<typename IN, int k, int cout, int act>
kernel void conv_cin1(
    device const IN* const src [[buffer(0)]],
    device half* const dst [[buffer(1)]],
    constant float* const kernels [[buffer(2)]],
    constant float* const biases [[buffer(3)]],
    constant float* const alphas [[buffer(4)]],
    constant ac::Params& p [[buffer(5)]],
    const uint2 gid [[thread_position_in_grid]])
{
    const int x = static_cast<int>(gid.x), y = static_cast<int>(gid.y);
    if (x >= p.srcW || y >= p.srcH) return;

    constexpr int hk = k / 2;
    float r[k * k];
    for (int j = -hk; j <= hk; j++)
        for (int i = -hk; i <= hk; i++)
            r[(j + hk) * k + i + hk] = ac::toFloat(src[ac::index(x + i, y + j, p.srcW, p.srcH, p.srcStride, 1)]);

    device half* const out = dst + y * p.dstStride + x * cout;
    for (int n = 0; n < cout; n++)
    {
        float s = biases[n];
        for (int i = 0; i < k * k; i++) s += r[i] * kernels[n * k * k + i];
        out[n] = static_cast<half>(ac::activate<act>(s, n, alphas));
    }
}

template<int cin, int cout, int act, bool residual>
kernel void conv(
    device const half* const src [[buffer(0)]],
    device half* const dst [[buffer(1)]],
    constant float* const kernels [[buffer(2)]],
    constant float* const biases [[buffer(3)]],
    constant float* const alphas [[buffer(4)]],
    device const half* const res [[buffer(5)]],
    constant ac::Params& p [[buffer(6)]],
    const uint2 gid [[thread_position_in_grid]])
{
    const int x = static_cast<int>(gid.x), y = static_cast<int>(gid.y);
    if (x >= p.srcW || y >= p.srcH) return;

    float s[cout];
    ac::conv3x3<cin, cout>(src, s, kernels, biases, p, x, y);

    device half* const out = dst + y * p.dstStride + x * cout;
    device const half* const rptr = res + y * p.res1Stride + x * cout;
    for (int n = 0; n < cout; n++)
    {
        float v = ac::activate<act>(s[n], n, alphas);
        if (residual) v = v * p.scale1 + static_cast<float>(rptr[n]); // res may alias dst: this pixel is read before it is written
        out[n] = static_cast<half>(v);
    }
}

template<int c, int act1, bool residual1, bool postactive1, int act2, bool residual2, bool postactive2>
kernel void conv3x3_conv1x1(
    device const half* const src [[buffer(0)]],
    device half* const dst [[buffer(1)]],
    constant float* const kernels1 [[buffer(2)]],
    constant float* const biases1 [[buffer(3)]],
    constant float* const alphas1 [[buffer(4)]],
    constant float* const kernels2 [[buffer(5)]],
    constant float* const biases2 [[buffer(6)]],
    constant float* const alphas2 [[buffer(7)]],
    device const half* const res1 [[buffer(8)]],
    device const half* const res2 [[buffer(9)]],
    constant ac::Params& p [[buffer(10)]],
    const uint2 gid [[thread_position_in_grid]])
{
    const int x = static_cast<int>(gid.x), y = static_cast<int>(gid.y);
    if (x >= p.srcW || y >= p.srcH) return;

    float buffer[c];
    ac::conv3x3<c, c>(src, buffer, kernels1, biases1, p, x, y);

    device const half* const r1 = res1 + y * p.res1Stride + x * c;
    for (int n = 0; n < c; n++)
    {
        float v = buffer[n];
        if (!postactive1) v = ac::activate<act1>(v, n, alphas1);
        if (residual1) v = v * p.scale1 + static_cast<float>(r1[n]);
        if (postactive1) v = ac::activate<act1>(v, n, alphas1);
        buffer[n] = v;
    }

    float s[c];
    for (int n = 0; n < c; n++)
    {
        s[n] = biases2[n];
        for (int i = 0; i < c; i++) s[n] += buffer[i] * kernels2[n * c + i];
    }

    device half* const out = dst + y * p.dstStride + x * c;
    device const half* const r2 = res2 + y * p.res2Stride + x * c;
    for (int n = 0; n < c; n++)
    {
        float v = s[n];
        if (!postactive2) v = ac::activate<act2>(v, n, alphas2);
        if (residual2) v = v * p.scale2 + static_cast<float>(r2[n]);
        if (postactive2) v = ac::activate<act2>(v, n, alphas2);
        out[n] = static_cast<half>(v);
    }
}

// 4 outputs shuffled into a 2x2 block; with add the source pixel (nearest neighbour) is added
template<typename OUT, int cin, bool add>
kernel void conv_pixelshuffle(
    device const half* const src [[buffer(0)]],
    device OUT* const dst [[buffer(1)]],
    constant float* const kernels [[buffer(2)]],
    constant float* const biases [[buffer(3)]],
    device const OUT* const res [[buffer(4)]],
    constant ac::Params& p [[buffer(5)]],
    const uint2 gid [[thread_position_in_grid]])
{
    const int x = static_cast<int>(gid.x), y = static_cast<int>(gid.y);
    if (x >= p.srcW || y >= p.srcH) return;

    float s[4];
    ac::conv3x3<cin, 4>(src, s, kernels, biases, p, x, y);

    for (int n = 0; n < 4; n++)
    {
        float v = s[n];
        if (add) v = v * p.scale1 + ac::toFloat(res[y * p.res1Stride + x]);
        dst[(y * 2 + (n >> 1)) * p.dstStride + x * 2 + (n & 1)] = ac::fromFloat<OUT>(saturate(v));
    }
}

// conv3x3 8 to 8 with ReLU, then a 2x2 deconvolution 8 to 1
template<typename OUT>
kernel void conv_deconv2x2(
    device const half* const src [[buffer(0)]],
    device OUT* const dst [[buffer(1)]],
    constant float* const kernels1 [[buffer(2)]],
    constant float* const biases1 [[buffer(3)]],
    constant float* const kernels2 [[buffer(4)]],
    constant ac::Params& p [[buffer(5)]],
    const uint2 gid [[thread_position_in_grid]])
{
    const int x = static_cast<int>(gid.x), y = static_cast<int>(gid.y);
    if (x >= p.srcW || y >= p.srcH) return;

    float s[8];
    ac::conv3x3<8, 8>(src, s, kernels1, biases1, p, x, y);
    for (int n = 0; n < 8; n++) s[n] = fmax(s[n], 0.0f);

    for (int dy = 0; dy < 2; dy++)
    {
        for (int dx = 0; dx < 2; dx++)
        {
            constant float* const kptr = kernels2 + 8 * (dy * 2 + dx);
            float v = 0.0f;
            for (int i = 0; i < 8; i++) v += s[i] * kptr[i];
            dst[(y * 2 + dy) * p.dstStride + x * 2 + dx] = ac::fromFloat<OUT>(saturate(v));
        }
    }
}

// Named instances, the names follow the layers of the OpenCL and CUDA processors.
// Kernels that read the source or write the destination image exist once per element type.

template [[host_name("conv3x3_1to8_relu_uint8")]] kernel decltype(conv_cin1<uchar, 3, 8, ac::RELU>) conv_cin1<uchar, 3, 8, ac::RELU>;
template [[host_name("conv3x3_1to8_relu_uint16")]] kernel decltype(conv_cin1<ushort, 3, 8, ac::RELU>) conv_cin1<ushort, 3, 8, ac::RELU>;
template [[host_name("conv3x3_1to8_relu_float16")]] kernel decltype(conv_cin1<half, 3, 8, ac::RELU>) conv_cin1<half, 3, 8, ac::RELU>;
template [[host_name("conv3x3_1to8_relu_float32")]] kernel decltype(conv_cin1<float, 3, 8, ac::RELU>) conv_cin1<float, 3, 8, ac::RELU>;

template [[host_name("conv3x3_1to8_prelu_uint8")]] kernel decltype(conv_cin1<uchar, 3, 8, ac::PRELU>) conv_cin1<uchar, 3, 8, ac::PRELU>;
template [[host_name("conv3x3_1to8_prelu_uint16")]] kernel decltype(conv_cin1<ushort, 3, 8, ac::PRELU>) conv_cin1<ushort, 3, 8, ac::PRELU>;
template [[host_name("conv3x3_1to8_prelu_float16")]] kernel decltype(conv_cin1<half, 3, 8, ac::PRELU>) conv_cin1<half, 3, 8, ac::PRELU>;
template [[host_name("conv3x3_1to8_prelu_float32")]] kernel decltype(conv_cin1<float, 3, 8, ac::PRELU>) conv_cin1<float, 3, 8, ac::PRELU>;

template [[host_name("conv3x3_1to8_identity_uint8")]] kernel decltype(conv_cin1<uchar, 3, 8, ac::IDENTITY>) conv_cin1<uchar, 3, 8, ac::IDENTITY>;
template [[host_name("conv3x3_1to8_identity_uint16")]] kernel decltype(conv_cin1<ushort, 3, 8, ac::IDENTITY>) conv_cin1<ushort, 3, 8, ac::IDENTITY>;
template [[host_name("conv3x3_1to8_identity_float16")]] kernel decltype(conv_cin1<half, 3, 8, ac::IDENTITY>) conv_cin1<half, 3, 8, ac::IDENTITY>;
template [[host_name("conv3x3_1to8_identity_float32")]] kernel decltype(conv_cin1<float, 3, 8, ac::IDENTITY>) conv_cin1<float, 3, 8, ac::IDENTITY>;

template [[host_name("conv3x3_1to16_identity_uint8")]] kernel decltype(conv_cin1<uchar, 3, 16, ac::IDENTITY>) conv_cin1<uchar, 3, 16, ac::IDENTITY>;
template [[host_name("conv3x3_1to16_identity_uint16")]] kernel decltype(conv_cin1<ushort, 3, 16, ac::IDENTITY>) conv_cin1<ushort, 3, 16, ac::IDENTITY>;
template [[host_name("conv3x3_1to16_identity_float16")]] kernel decltype(conv_cin1<half, 3, 16, ac::IDENTITY>) conv_cin1<half, 3, 16, ac::IDENTITY>;
template [[host_name("conv3x3_1to16_identity_float32")]] kernel decltype(conv_cin1<float, 3, 16, ac::IDENTITY>) conv_cin1<float, 3, 16, ac::IDENTITY>;

template [[host_name("conv3x3_1to32_identity_uint8")]] kernel decltype(conv_cin1<uchar, 3, 32, ac::IDENTITY>) conv_cin1<uchar, 3, 32, ac::IDENTITY>;
template [[host_name("conv3x3_1to32_identity_uint16")]] kernel decltype(conv_cin1<ushort, 3, 32, ac::IDENTITY>) conv_cin1<ushort, 3, 32, ac::IDENTITY>;
template [[host_name("conv3x3_1to32_identity_float16")]] kernel decltype(conv_cin1<half, 3, 32, ac::IDENTITY>) conv_cin1<half, 3, 32, ac::IDENTITY>;
template [[host_name("conv3x3_1to32_identity_float32")]] kernel decltype(conv_cin1<float, 3, 32, ac::IDENTITY>) conv_cin1<float, 3, 32, ac::IDENTITY>;

template [[host_name("conv5x5_1to8_identity_uint8")]] kernel decltype(conv_cin1<uchar, 5, 8, ac::IDENTITY>) conv_cin1<uchar, 5, 8, ac::IDENTITY>;
template [[host_name("conv5x5_1to8_identity_uint16")]] kernel decltype(conv_cin1<ushort, 5, 8, ac::IDENTITY>) conv_cin1<ushort, 5, 8, ac::IDENTITY>;
template [[host_name("conv5x5_1to8_identity_float16")]] kernel decltype(conv_cin1<half, 5, 8, ac::IDENTITY>) conv_cin1<half, 5, 8, ac::IDENTITY>;
template [[host_name("conv5x5_1to8_identity_float32")]] kernel decltype(conv_cin1<float, 5, 8, ac::IDENTITY>) conv_cin1<float, 5, 8, ac::IDENTITY>;

template [[host_name("conv5x5_1to16_identity_uint8")]] kernel decltype(conv_cin1<uchar, 5, 16, ac::IDENTITY>) conv_cin1<uchar, 5, 16, ac::IDENTITY>;
template [[host_name("conv5x5_1to16_identity_uint16")]] kernel decltype(conv_cin1<ushort, 5, 16, ac::IDENTITY>) conv_cin1<ushort, 5, 16, ac::IDENTITY>;
template [[host_name("conv5x5_1to16_identity_float16")]] kernel decltype(conv_cin1<half, 5, 16, ac::IDENTITY>) conv_cin1<half, 5, 16, ac::IDENTITY>;
template [[host_name("conv5x5_1to16_identity_float32")]] kernel decltype(conv_cin1<float, 5, 16, ac::IDENTITY>) conv_cin1<float, 5, 16, ac::IDENTITY>;

template [[host_name("conv3x3_8to8_relu")]] kernel decltype(conv<8, 8, ac::RELU, false>) conv<8, 8, ac::RELU, false>;
template [[host_name("conv3x3_8to8_prelu")]] kernel decltype(conv<8, 8, ac::PRELU, false>) conv<8, 8, ac::PRELU, false>;
template [[host_name("conv3x3_8to8_identity_residual")]] kernel decltype(conv<8, 8, ac::IDENTITY, true>) conv<8, 8, ac::IDENTITY, true>;
template [[host_name("conv3x3_16to16_relu")]] kernel decltype(conv<16, 16, ac::RELU, false>) conv<16, 16, ac::RELU, false>;
template [[host_name("conv3x3_16to16_prelu")]] kernel decltype(conv<16, 16, ac::PRELU, false>) conv<16, 16, ac::PRELU, false>;
template [[host_name("conv3x3_16to16_identity_add")]] kernel decltype(conv<16, 16, ac::IDENTITY, true>) conv<16, 16, ac::IDENTITY, true>;
template [[host_name("conv3x3_32to32_relu")]] kernel decltype(conv<32, 32, ac::RELU, false>) conv<32, 32, ac::RELU, false>;
template [[host_name("conv3x3_32to32_identity_add")]] kernel decltype(conv<32, 32, ac::IDENTITY, true>) conv<32, 32, ac::IDENTITY, true>;

template [[host_name("conv3x3_8to8_identity_residual_conv1x1_8to8_prelu_add")]] kernel decltype(conv3x3_conv1x1<8, ac::IDENTITY, true, false, ac::PRELU, true, false>) conv3x3_conv1x1<8, ac::IDENTITY, true, false, ac::PRELU, true, false>;
template [[host_name("conv3x3_8to8_prelu_conv1x1_8to8_add_prelu")]] kernel decltype(conv3x3_conv1x1<8, ac::PRELU, false, false, ac::PRELU, true, true>) conv3x3_conv1x1<8, ac::PRELU, false, false, ac::PRELU, true, true>;
template [[host_name("conv3x3_16to16_prelu_conv1x1_16to16_add_prelu")]] kernel decltype(conv3x3_conv1x1<16, ac::PRELU, false, false, ac::PRELU, true, true>) conv3x3_conv1x1<16, ac::PRELU, false, false, ac::PRELU, true, true>;

template [[host_name("conv3x3_8to4_identity_pixelshuffle_4to1_add_uint8")]] kernel decltype(conv_pixelshuffle<uchar, 8, true>) conv_pixelshuffle<uchar, 8, true>;
template [[host_name("conv3x3_8to4_identity_pixelshuffle_4to1_add_uint16")]] kernel decltype(conv_pixelshuffle<ushort, 8, true>) conv_pixelshuffle<ushort, 8, true>;
template [[host_name("conv3x3_8to4_identity_pixelshuffle_4to1_add_float16")]] kernel decltype(conv_pixelshuffle<half, 8, true>) conv_pixelshuffle<half, 8, true>;
template [[host_name("conv3x3_8to4_identity_pixelshuffle_4to1_add_float32")]] kernel decltype(conv_pixelshuffle<float, 8, true>) conv_pixelshuffle<float, 8, true>;

template [[host_name("conv3x3_8to4_identity_pixelshuffle_4to1_uint8")]] kernel decltype(conv_pixelshuffle<uchar, 8, false>) conv_pixelshuffle<uchar, 8, false>;
template [[host_name("conv3x3_8to4_identity_pixelshuffle_4to1_uint16")]] kernel decltype(conv_pixelshuffle<ushort, 8, false>) conv_pixelshuffle<ushort, 8, false>;
template [[host_name("conv3x3_8to4_identity_pixelshuffle_4to1_float16")]] kernel decltype(conv_pixelshuffle<half, 8, false>) conv_pixelshuffle<half, 8, false>;
template [[host_name("conv3x3_8to4_identity_pixelshuffle_4to1_float32")]] kernel decltype(conv_pixelshuffle<float, 8, false>) conv_pixelshuffle<float, 8, false>;

template [[host_name("conv3x3_16to4_identity_pixelshuffle_4to1_uint8")]] kernel decltype(conv_pixelshuffle<uchar, 16, false>) conv_pixelshuffle<uchar, 16, false>;
template [[host_name("conv3x3_16to4_identity_pixelshuffle_4to1_uint16")]] kernel decltype(conv_pixelshuffle<ushort, 16, false>) conv_pixelshuffle<ushort, 16, false>;
template [[host_name("conv3x3_16to4_identity_pixelshuffle_4to1_float16")]] kernel decltype(conv_pixelshuffle<half, 16, false>) conv_pixelshuffle<half, 16, false>;
template [[host_name("conv3x3_16to4_identity_pixelshuffle_4to1_float32")]] kernel decltype(conv_pixelshuffle<float, 16, false>) conv_pixelshuffle<float, 16, false>;

template [[host_name("conv3x3_32to4_identity_pixelshuffle_4to1_uint8")]] kernel decltype(conv_pixelshuffle<uchar, 32, false>) conv_pixelshuffle<uchar, 32, false>;
template [[host_name("conv3x3_32to4_identity_pixelshuffle_4to1_uint16")]] kernel decltype(conv_pixelshuffle<ushort, 32, false>) conv_pixelshuffle<ushort, 32, false>;
template [[host_name("conv3x3_32to4_identity_pixelshuffle_4to1_float16")]] kernel decltype(conv_pixelshuffle<half, 32, false>) conv_pixelshuffle<half, 32, false>;
template [[host_name("conv3x3_32to4_identity_pixelshuffle_4to1_float32")]] kernel decltype(conv_pixelshuffle<float, 32, false>) conv_pixelshuffle<float, 32, false>;

template [[host_name("conv3x3_8to8_relu_deconv2x2_8to1_uint8")]] kernel decltype(conv_deconv2x2<uchar>) conv_deconv2x2<uchar>;
template [[host_name("conv3x3_8to8_relu_deconv2x2_8to1_uint16")]] kernel decltype(conv_deconv2x2<ushort>) conv_deconv2x2<ushort>;
template [[host_name("conv3x3_8to8_relu_deconv2x2_8to1_float16")]] kernel decltype(conv_deconv2x2<half>) conv_deconv2x2<half>;
template [[host_name("conv3x3_8to8_relu_deconv2x2_8to1_float32")]] kernel decltype(conv_deconv2x2<float>) conv_deconv2x2<float>;
