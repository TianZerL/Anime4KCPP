//#include "common.hlsl"

Texture2D<float> src : register(t0);
RWTexture2DArray<float4> dst : register(u0);

cbuffer Kernel : register(b0) { float4 kernels[(8 * 3 * 3 * 1) / 4]; };
cbuffer Bias : register(b1) { float4 biases[8 / 4]; };
cbuffer Alpha : register(b2) { float4 alphas[8 / 4]; };

float kernelAt(const uint i) { return kernels[i / 4][i % 4]; }
float biasAt(const uint i) { return biases[i / 4][i % 4]; }
float alphaAt(const uint i) { return alphas[i / 4][i % 4]; }

[numthreads(16, 8, 1)]
void main(const uint3 tid : SV_DispatchThreadID)
{
    uint src_width, src_height;
    src.GetDimensions(src_width, src_height);

    const int2 p = int2(tid.xy);
    if (p.x >= int(src_width) || p.y >= int(src_height)) return;

    const uint x0 = uint(clamp(p.x - 1, 0, int(src_width) - 1));
    const uint x1 = uint(p.x);
    const uint x2 = uint(clamp(p.x + 1, 0, int(src_width) - 1));
    const uint y0 = uint(clamp(p.y - 1, 0, int(src_height) - 1));
    const uint y1 = uint(p.y);
    const uint y2 = uint(clamp(p.y + 1, 0, int(src_height) - 1));

    const float r0 = src.Load(int3(x0, y0, 0));
    const float r1 = src.Load(int3(x1, y0, 0));
    const float r2 = src.Load(int3(x2, y0, 0));
    const float r3 = src.Load(int3(x0, y1, 0));
    const float r4 = src.Load(int3(x1, y1, 0));
    const float r5 = src.Load(int3(x2, y1, 0));
    const float r6 = src.Load(int3(x0, y2, 0));
    const float r7 = src.Load(int3(x1, y2, 0));
    const float r8 = src.Load(int3(x2, y2, 0));

    float4 s;
    {
        [unroll]
        for (uint n = 0; n < 4; n++)
        {
            float v = biasAt(n);

            v = mad(r0, kernelAt(n * 9 + 0), v);
            v = mad(r1, kernelAt(n * 9 + 1), v);
            v = mad(r2, kernelAt(n * 9 + 2), v);
            v = mad(r3, kernelAt(n * 9 + 3), v);
            v = mad(r4, kernelAt(n * 9 + 4), v);
            v = mad(r5, kernelAt(n * 9 + 5), v);
            v = mad(r6, kernelAt(n * 9 + 6), v);
            v = mad(r7, kernelAt(n * 9 + 7), v);
            v = mad(r8, kernelAt(n * 9 + 8), v);

            s[n] = PReLU(v, alphaAt(n));
        }
        dst[int3(p.x, p.y, 0)] = s;
    }
    {
        [unroll]
        for (uint n = 4; n < 8; n++)
        {
            float v = biasAt(n);

            v = mad(r0, kernelAt(n * 9 + 0), v);
            v = mad(r1, kernelAt(n * 9 + 1), v);
            v = mad(r2, kernelAt(n * 9 + 2), v);
            v = mad(r3, kernelAt(n * 9 + 3), v);
            v = mad(r4, kernelAt(n * 9 + 4), v);
            v = mad(r5, kernelAt(n * 9 + 5), v);
            v = mad(r6, kernelAt(n * 9 + 6), v);
            v = mad(r7, kernelAt(n * 9 + 7), v);
            v = mad(r8, kernelAt(n * 9 + 8), v);

            s[n - 4] = PReLU(v, alphaAt(n));
        }
        dst[int3(p.x, p.y, 1)] = s;
    }
}
