//#include "common.hlsl"

Texture2DArray<float4> src : register(t0);
Texture2DArray<float4> feat : register(t1);
RWTexture2DArray<float4> dst : register(u0);

cbuffer Kernel1 : register(b0) { float4 kernels1[(16 * 3 * 3 * 16) / 4]; };
cbuffer Bias1 : register(b1) { float4 biases1[16 / 4]; };
cbuffer Alpha1 : register(b2) { float4 alphas1[16 / 4]; };
cbuffer Kernel2 : register(b3) { float4 kernels2[(16 * 1 * 1 * 16) / 4]; };
cbuffer Bias2 : register(b4) { float4 biases2[16 / 4]; };
cbuffer Alpha2 : register(b5) { float4 alphas2[16 / 4]; };

[numthreads(16, 8, 1)]
void main(const uint3 tid : SV_DispatchThreadID)
{
    uint src_width, src_height, src_slices;
    src.GetDimensions(src_width, src_height, src_slices);

    const int2 p = int2(tid.xy);
    if (p.x >= int(src_width) || p.y >= int(src_height)) return;

    const uint i_chunk_count = 16 / 4;

    const uint x0 = uint(clamp(p.x - 1, 0, int(src_width) - 1));
    const uint x1 = uint(p.x);
    const uint x2 = uint(clamp(p.x + 1, 0, int(src_width) - 1));
    const uint y0 = uint(clamp(p.y - 1, 0, int(src_height) - 1));
    const uint y1 = uint(p.y);
    const uint y2 = uint(clamp(p.y + 1, 0, int(src_height) - 1));

    float4 v0 = biases1[0];
    float4 v1 = biases1[1];
    float4 v2 = biases1[2];
    float4 v3 = biases1[3];

    [loop]
    for (uint i_chunk = 0; i_chunk < i_chunk_count; i_chunk++)
    {
        const float4 r0 = src.Load(int4(x0, y0, i_chunk, 0));
        const float4 r1 = src.Load(int4(x1, y0, i_chunk, 0));
        const float4 r2 = src.Load(int4(x2, y0, i_chunk, 0));
        const float4 r3 = src.Load(int4(x0, y1, i_chunk, 0));
        const float4 r4 = src.Load(int4(x1, y1, i_chunk, 0));
        const float4 r5 = src.Load(int4(x2, y1, i_chunk, 0));
        const float4 r6 = src.Load(int4(x0, y2, i_chunk, 0));
        const float4 r7 = src.Load(int4(x1, y2, i_chunk, 0));
        const float4 r8 = src.Load(int4(x2, y2, i_chunk, 0));
        {
            [unroll]
            for (uint n = 0; n < 4; n++)
            {
                const uint k = (n + 0 * 4) * 9 * i_chunk_count;
                const float4 s =
                    r0 * kernels1[k + i_chunk_count * 0 + i_chunk] +
                    r1 * kernels1[k + i_chunk_count * 1 + i_chunk] +
                    r2 * kernels1[k + i_chunk_count * 2 + i_chunk] +
                    r3 * kernels1[k + i_chunk_count * 3 + i_chunk] +
                    r4 * kernels1[k + i_chunk_count * 4 + i_chunk] +
                    r5 * kernels1[k + i_chunk_count * 5 + i_chunk] +
                    r6 * kernels1[k + i_chunk_count * 6 + i_chunk] +
                    r7 * kernels1[k + i_chunk_count * 7 + i_chunk] +
                    r8 * kernels1[k + i_chunk_count * 8 + i_chunk];

                v0[n] += (s.x + s.y) + (s.z + s.w);
            }
        }
        {
            [unroll]
            for (uint n = 0; n < 4; n++)
            {
                const uint k = (n + 1 * 4) * 9 * i_chunk_count;
                const float4 s =
                    r0 * kernels1[k + i_chunk_count * 0 + i_chunk] +
                    r1 * kernels1[k + i_chunk_count * 1 + i_chunk] +
                    r2 * kernels1[k + i_chunk_count * 2 + i_chunk] +
                    r3 * kernels1[k + i_chunk_count * 3 + i_chunk] +
                    r4 * kernels1[k + i_chunk_count * 4 + i_chunk] +
                    r5 * kernels1[k + i_chunk_count * 5 + i_chunk] +
                    r6 * kernels1[k + i_chunk_count * 6 + i_chunk] +
                    r7 * kernels1[k + i_chunk_count * 7 + i_chunk] +
                    r8 * kernels1[k + i_chunk_count * 8 + i_chunk];

                v1[n] += (s.x + s.y) + (s.z + s.w);
            }
        }
        {
            [unroll]
            for (uint n = 0; n < 4; n++)
            {
                const uint k = (n + 2 * 4) * 9 * i_chunk_count;
                const float4 s =
                    r0 * kernels1[k + i_chunk_count * 0 + i_chunk] +
                    r1 * kernels1[k + i_chunk_count * 1 + i_chunk] +
                    r2 * kernels1[k + i_chunk_count * 2 + i_chunk] +
                    r3 * kernels1[k + i_chunk_count * 3 + i_chunk] +
                    r4 * kernels1[k + i_chunk_count * 4 + i_chunk] +
                    r5 * kernels1[k + i_chunk_count * 5 + i_chunk] +
                    r6 * kernels1[k + i_chunk_count * 6 + i_chunk] +
                    r7 * kernels1[k + i_chunk_count * 7 + i_chunk] +
                    r8 * kernels1[k + i_chunk_count * 8 + i_chunk];

                v2[n] += (s.x + s.y) + (s.z + s.w);
            }
        }
        {
            [unroll]
            for (uint n = 0; n < 4; n++)
            {
                const uint k = (n + 3 * 4) * 9 * i_chunk_count;
                const float4 s =
                    r0 * kernels1[k + i_chunk_count * 0 + i_chunk] +
                    r1 * kernels1[k + i_chunk_count * 1 + i_chunk] +
                    r2 * kernels1[k + i_chunk_count * 2 + i_chunk] +
                    r3 * kernels1[k + i_chunk_count * 3 + i_chunk] +
                    r4 * kernels1[k + i_chunk_count * 4 + i_chunk] +
                    r5 * kernels1[k + i_chunk_count * 5 + i_chunk] +
                    r6 * kernels1[k + i_chunk_count * 6 + i_chunk] +
                    r7 * kernels1[k + i_chunk_count * 7 + i_chunk] +
                    r8 * kernels1[k + i_chunk_count * 8 + i_chunk];

                v3[n] += (s.x + s.y) + (s.z + s.w);
            }
        }
    }
    v0 = PReLU(v0, alphas1[0]);
    v1 = PReLU(v1, alphas1[1]);
    v2 = PReLU(v2, alphas1[2]);
    v3 = PReLU(v3, alphas1[3]);
    {
        float4 out_val = biases2[0];
        {
            [unroll]
            for (uint n = 0; n < 4; n++)
            {
                const uint k = (n + 0) * 4;
                const float4 s = v0 * kernels2[k + 0] + v1 * kernels2[k + 1] + v2 * kernels2[k + 2] + v3 * kernels2[k + 3];

                out_val[n] += (s.x + s.y) + (s.z + s.w);
            }
        }
        out_val = PReLU(out_val + feat.Load(int4(p.x, p.y, 0, 0)), alphas2[0]);
        dst[int3(p.x, p.y, 0)] = out_val;
    }
    {
        float4 out_val = biases2[1];
        {
            [unroll]
            for (uint n = 0; n < 4; n++)
            {
                const uint k = (n + 4) * 4;
                const float4 s = v0 * kernels2[k + 0] + v1 * kernels2[k + 1] + v2 * kernels2[k + 2] + v3 * kernels2[k + 3];

                out_val[n] += (s.x + s.y) + (s.z + s.w);
            }
        }
        out_val = PReLU(out_val + feat.Load(int4(p.x, p.y, 1, 0)), alphas2[1]);
        dst[int3(p.x, p.y, 1)] = out_val;
    }
    {
        float4 out_val = biases2[2];
        {
            [unroll]
            for (uint n = 0; n < 4; n++)
            {
                const uint k = (n + 8) * 4;
                const float4 s = v0 * kernels2[k + 0] + v1 * kernels2[k + 1] + v2 * kernels2[k + 2] + v3 * kernels2[k + 3];

                out_val[n] += (s.x + s.y) + (s.z + s.w);
            }
        }
        out_val = PReLU(out_val + feat.Load(int4(p.x, p.y, 2, 0)), alphas2[2]);
        dst[int3(p.x, p.y, 2)] = out_val;
    }
    {
        float4 out_val = biases2[3];
        {
            [unroll]
            for (uint n = 0; n < 4; n++)
            {
                const uint k = (n + 12) * 4;
                const float4 s = v0 * kernels2[k + 0] + v1 * kernels2[k + 1] + v2 * kernels2[k + 2] + v3 * kernels2[k + 3];

                out_val[n] += (s.x + s.y) + (s.z + s.w);
            }
        }
        out_val = PReLU(out_val + feat.Load(int4(p.x, p.y, 3, 0)), alphas2[3]);
        dst[int3(p.x, p.y, 3)] = out_val;
    }
}
