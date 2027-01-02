//#include "common.hlsl"

Texture2DArray<float4> src : register(t0);
Texture2D<float> id : register(t1);
RWTexture2D<float> dst : register(u0);

cbuffer Kernel : register(b0) { float4 kernels[(8 * 3 * 3 * 4) / 4]; };
cbuffer Bias : register(b1) { float4 biases[4 / 4]; };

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

    float4 out_val = biases[0];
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

        [unroll]
        for (uint n = 0; n < 4; n++)
        {
            const uint k = n * 9 * 2;
            const float4 s =
                r0 * kernels[k +  0] + r1 * kernels[k +  2] + r2 * kernels[k +  4] +
                r3 * kernels[k +  6] + r4 * kernels[k +  8] + r5 * kernels[k + 10] +
                r6 * kernels[k + 12] + r7 * kernels[k + 14] + r8 * kernels[k + 16];

            out_val[n] += (s.x + s.y) + (s.z + s.w);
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

        [unroll]
        for (uint n = 0; n < 4; n++)
        {
            const uint k = n * 9 * 2;
            const float4 s =
                r0 * kernels[k +  1] + r1 * kernels[k +  3] + r2 * kernels[k +  5] +
                r3 * kernels[k +  7] + r4 * kernels[k +  9] + r5 * kernels[k + 11] +
                r6 * kernels[k + 13] + r7 * kernels[k + 15] + r8 * kernels[k + 17];

            out_val[n] += (s.x + s.y) + (s.z + s.w);
        }
    }

    out_val = clamp(Identity(out_val) + id.Load(int3(p.x, p.y, 0)), 0.0, 1.0);

    dst[int2(p.x * 2 + 0, p.y * 2 + 0)] = out_val.x;
    dst[int2(p.x * 2 + 1, p.y * 2 + 0)] = out_val.y;
    dst[int2(p.x * 2 + 0, p.y * 2 + 1)] = out_val.z;
    dst[int2(p.x * 2 + 1, p.y * 2 + 1)] = out_val.w;
}
