//#include "common.hlsl"

Texture2D<float> src : register(t0);
RWTexture2DArray<float4> dst : register(u0);

cbuffer Kernel : register(b0) { float4 kernels[(16 * 5 * 5 * 1) / 4]; };
cbuffer Bias : register(b1) { float4 biases[16 / 4]; };

float kernelAt(const uint i) { return kernels[i / 4][i % 4]; }
float biasAt(const uint i) { return biases[i / 4][i % 4]; }

[numthreads(16, 8, 1)]
void main(const uint3 tid : SV_DispatchThreadID)
{
    uint src_width, src_height;
    src.GetDimensions(src_width, src_height);

    const int2 p = int2(tid.xy);
    if (p.x >= int(src_width) || p.y >= int(src_height)) return;

    const uint x0 = uint(clamp(p.x - 2, 0, int(src_width) - 1));
    const uint x1 = uint(clamp(p.x - 1, 0, int(src_width) - 1));
    const uint x2 = uint(p.x);
    const uint x3 = uint(clamp(p.x + 1, 0, int(src_width) - 1));
    const uint x4 = uint(clamp(p.x + 2, 0, int(src_width) - 1));
    const uint y0 = uint(clamp(p.y - 2, 0, int(src_height) - 1));
    const uint y1 = uint(clamp(p.y - 1, 0, int(src_height) - 1));
    const uint y2 = uint(p.y);
    const uint y3 = uint(clamp(p.y + 1, 0, int(src_height) - 1));
    const uint y4 = uint(clamp(p.y + 2, 0, int(src_height) - 1));

    const float r0 = src.Load(int3(x0, y0, 0));
    const float r1 = src.Load(int3(x1, y0, 0));
    const float r2 = src.Load(int3(x2, y0, 0));
    const float r3 = src.Load(int3(x3, y0, 0));
    const float r4 = src.Load(int3(x4, y0, 0));
    const float r5 = src.Load(int3(x0, y1, 0));
    const float r6 = src.Load(int3(x1, y1, 0));
    const float r7 = src.Load(int3(x2, y1, 0));
    const float r8 = src.Load(int3(x3, y1, 0));
    const float r9 = src.Load(int3(x4, y1, 0));
    const float r10 = src.Load(int3(x0, y2, 0));
    const float r11 = src.Load(int3(x1, y2, 0));
    const float r12 = src.Load(int3(x2, y2, 0));
    const float r13 = src.Load(int3(x3, y2, 0));
    const float r14 = src.Load(int3(x4, y2, 0));
    const float r15 = src.Load(int3(x0, y3, 0));
    const float r16 = src.Load(int3(x1, y3, 0));
    const float r17 = src.Load(int3(x2, y3, 0));
    const float r18 = src.Load(int3(x3, y3, 0));
    const float r19 = src.Load(int3(x4, y3, 0));
    const float r20 = src.Load(int3(x0, y4, 0));
    const float r21 = src.Load(int3(x1, y4, 0));
    const float r22 = src.Load(int3(x2, y4, 0));
    const float r23 = src.Load(int3(x3, y4, 0));
    const float r24 = src.Load(int3(x4, y4, 0));

    const uint n_chunk_count = 16 / 4;

    [unroll]
    for (uint n_chunk = 0; n_chunk < n_chunk_count; n_chunk++)
    {
        float4 s;

        [unroll]
        for (uint n = 0; n < 4; n++)
        {
            const uint k = (n_chunk * 4 + n) * 25;
            float v = biasAt(n_chunk * 4 + n);

            v = mad(r0, kernelAt(k + 0), v);
            v = mad(r1, kernelAt(k + 1), v);
            v = mad(r2, kernelAt(k + 2), v);
            v = mad(r3, kernelAt(k + 3), v);
            v = mad(r4, kernelAt(k + 4), v);
            v = mad(r5, kernelAt(k + 5), v);
            v = mad(r6, kernelAt(k + 6), v);
            v = mad(r7, kernelAt(k + 7), v);
            v = mad(r8, kernelAt(k + 8), v);
            v = mad(r9, kernelAt(k + 9), v);
            v = mad(r10, kernelAt(k + 10), v);
            v = mad(r11, kernelAt(k + 11), v);
            v = mad(r12, kernelAt(k + 12), v);
            v = mad(r13, kernelAt(k + 13), v);
            v = mad(r14, kernelAt(k + 14), v);
            v = mad(r15, kernelAt(k + 15), v);
            v = mad(r16, kernelAt(k + 16), v);
            v = mad(r17, kernelAt(k + 17), v);
            v = mad(r18, kernelAt(k + 18), v);
            v = mad(r19, kernelAt(k + 19), v);
            v = mad(r20, kernelAt(k + 20), v);
            v = mad(r21, kernelAt(k + 21), v);
            v = mad(r22, kernelAt(k + 22), v);
            v = mad(r23, kernelAt(k + 23), v);
            v = mad(r24, kernelAt(k + 24), v);

            s[n] = Identity(v);
        }
        dst[int3(p.x, p.y, n_chunk)] = s;
    }
}
