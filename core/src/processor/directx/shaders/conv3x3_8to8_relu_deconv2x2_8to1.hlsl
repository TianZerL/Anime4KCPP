//#include "common.hlsl"

Texture2DArray<float4> src : register(t0);
RWTexture2D<float> dst : register(u0);

cbuffer Kernel1 : register(b0) { float4 kernels1[(8 * 3 * 3 * 8) / 4]; };
cbuffer Bias1 : register(b1) { float4 biases1[8 / 4]; };
cbuffer Kernel2 : register(b2) { float4 kernels2[(8 * 2 * 2 * 1) / 4]; };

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
    v_lo = ReLU(v_lo);
    v_hi = ReLU(v_hi);
    {
        const float4 out0 = v_lo * kernels2[0] + v_hi * kernels2[1];
        const float4 out1 = v_lo * kernels2[2] + v_hi * kernels2[3];

        const float2 dst_val = clamp(float2(
            (out0.x + out0.y) + (out0.z + out0.w),
            (out1.x + out1.y) + (out1.z + out1.w)
        ), 0.0, 1.0);

        dst[int2(p.x * 2 + 0, p.y * 2 + 0)] = dst_val.x;
        dst[int2(p.x * 2 + 1, p.y * 2 + 0)] = dst_val.y;
    }
    {
        const float4 out2 = v_lo * kernels2[4] + v_hi * kernels2[5];
        const float4 out3 = v_lo * kernels2[6] + v_hi * kernels2[7];

        const float2 dst_val = clamp(float2(
            (out2.x + out2.y) + (out2.z + out2.w),
            (out3.x + out3.y) + (out3.z + out3.w)
        ), 0.0, 1.0);

        dst[int2(p.x * 2 + 0, p.y * 2 + 1)] = dst_val.x;
        dst[int2(p.x * 2 + 1, p.y * 2 + 1)] = dst_val.y;
    }
}
