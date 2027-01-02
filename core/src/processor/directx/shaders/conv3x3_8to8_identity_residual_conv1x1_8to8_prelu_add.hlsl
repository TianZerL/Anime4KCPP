//#include "common.hlsl"

Texture2DArray<float4> src : register(t0);
Texture2DArray<float4> id : register(t1);
Texture2DArray<float4> feat : register(t2);
RWTexture2DArray<float4> dst : register(u0);

cbuffer Kernel1 : register(b0) { float4 kernels1[(8 * 3 * 3 * 8) / 4]; };
cbuffer Bias1 : register(b1) { float4 biases1[8 / 4]; };
cbuffer Kernel2 : register(b2) { float4 kernels2[(8 * 1 * 1 * 8) / 4]; };
cbuffer Bias2 : register(b3) { float4 biases2[8 / 4]; };
cbuffer Alpha2 : register(b4) { float4 alphas2[8 / 4]; };
cbuffer Params : register(b5) { float scale; };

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

    float4 v_lo = biases1[0];
    float4 v_hi = biases1[1];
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
                    r0 * kernels1[k +  0] + r1 * kernels1[k +  2] + r2 * kernels1[k +  4] +
                    r3 * kernels1[k +  6] + r4 * kernels1[k +  8] + r5 * kernels1[k + 10] +
                    r6 * kernels1[k + 12] + r7 * kernels1[k + 14] + r8 * kernels1[k + 16];
                v_lo[n] += (s.x + s.y) + (s.z + s.w);
            }
        }
        {
            [unroll]
            for (uint n = 0; n < 4; n++)
            {
                const uint k = (n + 4) * 9 * 2;
                float4 s =
                    r0 * kernels1[k +  0] + r1 * kernels1[k +  2] + r2 * kernels1[k +  4] +
                    r3 * kernels1[k +  6] + r4 * kernels1[k +  8] + r5 * kernels1[k + 10] +
                    r6 * kernels1[k + 12] + r7 * kernels1[k + 14] + r8 * kernels1[k + 16];
                v_hi[n] += (s.x + s.y) + (s.z + s.w);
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
                    r0 * kernels1[k +  1] + r1 * kernels1[k +  3] + r2 * kernels1[k +  5] +
                    r3 * kernels1[k +  7] + r4 * kernels1[k +  9] + r5 * kernels1[k + 11] +
                    r6 * kernels1[k + 13] + r7 * kernels1[k + 15] + r8 * kernels1[k + 17];
                v_lo[n] += (s.x + s.y) + (s.z + s.w);
            }
        }
        {
            [unroll]
            for (uint n = 0; n < 4; n++)
            {
                const uint k = (n + 4) * 9 * 2;
                float4 s =
                    r0 * kernels1[k +  1] + r1 * kernels1[k +  3] + r2 * kernels1[k +  5] +
                    r3 * kernels1[k +  7] + r4 * kernels1[k +  9] + r5 * kernels1[k + 11] +
                    r6 * kernels1[k + 13] + r7 * kernels1[k + 15] + r8 * kernels1[k + 17];
                v_hi[n] += (s.x + s.y) + (s.z + s.w);
            }
        }
    }
    v_lo = Identity(v_lo) * scale + id.Load(int4(p.x, p.y, 0, 0));
    v_hi = Identity(v_hi) * scale + id.Load(int4(p.x, p.y, 1, 0));
    {
        float4 out_lo = biases2[0];
        {
            [unroll]
            for (uint n = 0; n < 4; n++)
            {
                const uint k = n * 2;
                const float4 s = v_lo * kernels2[k + 0] + v_hi * kernels2[k + 1];

                out_lo[n] += (s.x + s.y) + (s.z + s.w);
            }
        }
        out_lo = PReLU(out_lo, alphas2[0]) + feat.Load(int4(p.x, p.y, 0, 0));
        dst[int3(p.x, p.y, 0)] = out_lo;
    }
    {
        float4 out_hi = biases2[1];
        {
            [unroll]
            for (uint n = 0; n < 4; n++)
            {
                const uint k = (n + 4) * 2;
                const float4 s = v_lo * kernels2[k + 0] + v_hi * kernels2[k + 1];

                out_hi[n] += (s.x + s.y) + (s.z + s.w);
            }
        }
        out_hi = PReLU(out_hi, alphas2[1]) + feat.Load(int4(p.x, p.y, 1, 0));
        dst[int3(p.x, p.y, 1)] = out_hi;
    }
}
