//#include "common.hlsl"

Texture2DArray<float4> src : register(t0);
RWTexture2DArray<float4> dst : register(u0);

cbuffer Kernel : register(b0) { float4 kernels[(8 * 3 * 3 * 8) / 4]; };
cbuffer Bias : register(b1) { float4 biases[8 / 4]; };

[numthreads(16, 8, 1)]
void main(const uint3 tid : SV_DispatchThreadID)
{
    uint src_width, src_height, src_slices;
    src.GetDimensions(src_width, src_height, src_slices);

    const int2 p = int2(tid.xy);
    if (p.x >= int(src_width) || p.y >= int(src_height)) return;

    const uint x0 = uint(clamp(p.x - 1, 0, int(src_width) - 1));
    const uint x1 = uint(p.x);
    const uint x2 = uint(clamp(p.x + 1, 0, int(src_width) - 1));
    const uint y0 = uint(clamp(p.y - 1, 0, int(src_height) - 1));
    const uint y1 = uint(p.y);
    const uint y2 = uint(clamp(p.y + 1, 0, int(src_height) - 1));

    float4 out_lo = biases[0];
    float4 out_hi = biases[1];
    {
        const float4 r0 = src.Load(int4(x0, y0, 0, 0));
        const float4 r1 = src.Load(int4(x1, y0, 0, 0));
        const float4 r2 = src.Load(int4(x2, y0, 0, 0));
        const float4 r3 = src.Load(int4(x0, y1, 0, 0));
        const float4 r4 = src.Load(int4(x1, y1, 0, 0));
        const float4 r5 = src.Load(int4(x2, y1, 0, 0));
        const float4 r6 = src.Load(int4(x0, y2, 0, 0));
        const float4 r7 = src.Load(int4(x1, y2, 0, 0));
        const float4 r8 = src.Load(int4(x2, y2, 0, 0));
        {
            [unroll]
            for (uint n = 0; n < 4; n++)
            {
                const uint k = n * 9 * 2;
                float4 s =
                    r0 * kernels[k +  0] +
                    r1 * kernels[k +  2] +
                    r2 * kernels[k +  4] +
                    r3 * kernels[k +  6] +
                    r4 * kernels[k +  8] +
                    r5 * kernels[k + 10] +
                    r6 * kernels[k + 12] +
                    r7 * kernels[k + 14] +
                    r8 * kernels[k + 16];
                out_lo[n] += (s.x + s.y) + (s.z + s.w);
            }
        }
        {
            [unroll]
            for (uint n = 0; n < 4; n++)
            {
                const uint k = (n + 4) * 9 * 2;
                float4 s =
                    r0 * kernels[k +  0] +
                    r1 * kernels[k +  2] +
                    r2 * kernels[k +  4] +
                    r3 * kernels[k +  6] +
                    r4 * kernels[k +  8] +
                    r5 * kernels[k + 10] +
                    r6 * kernels[k + 12] +
                    r7 * kernels[k + 14] +
                    r8 * kernels[k + 16];
                out_hi[n] += (s.x + s.y) + (s.z + s.w);
            }
        }
    }
    {
        const float4 r0 = src.Load(int4(x0, y0, 1, 0));
        const float4 r1 = src.Load(int4(x1, y0, 1, 0));
        const float4 r2 = src.Load(int4(x2, y0, 1, 0));
        const float4 r3 = src.Load(int4(x0, y1, 1, 0));
        const float4 r4 = src.Load(int4(x1, y1, 1, 0));
        const float4 r5 = src.Load(int4(x2, y1, 1, 0));
        const float4 r6 = src.Load(int4(x0, y2, 1, 0));
        const float4 r7 = src.Load(int4(x1, y2, 1, 0));
        const float4 r8 = src.Load(int4(x2, y2, 1, 0));
        {
            [unroll]
            for (uint n = 0; n < 4; n++)
            {
                const uint k = n * 9 * 2;
                float4 s =
                    r0 * kernels[k +  1] +
                    r1 * kernels[k +  3] +
                    r2 * kernels[k +  5] +
                    r3 * kernels[k +  7] +
                    r4 * kernels[k +  9] +
                    r5 * kernels[k + 11] +
                    r6 * kernels[k + 13] +
                    r7 * kernels[k + 15] +
                    r8 * kernels[k + 17];
                out_lo[n] += (s.x + s.y) + (s.z + s.w);
            }
        }
        {
            [unroll]
            for (uint n = 0; n < 4; n++)
            {
                const uint k = (n + 4) * 9 * 2;
                float4 s =
                    r0 * kernels[k +  1] +
                    r1 * kernels[k +  3] +
                    r2 * kernels[k +  5] +
                    r3 * kernels[k +  7] +
                    r4 * kernels[k +  9] +
                    r5 * kernels[k + 11] +
                    r6 * kernels[k + 13] +
                    r7 * kernels[k + 15] +
                    r8 * kernels[k + 17];
                out_hi[n] += (s.x + s.y) + (s.z + s.w);
            }
        }
    }
    dst[int3(p.x, p.y, 0)] = ReLU(out_lo);
    dst[int3(p.x, p.y, 1)] = ReLU(out_hi);
}
