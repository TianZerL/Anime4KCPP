//#include "common.hlsl"

Texture2DArray<float4> src : register(t0);
RWTexture2D<float> dst : register(u0);

cbuffer Kernel : register(b0) { float4 kernels[(16 * 3 * 3 * 4) / 4]; };
cbuffer Bias : register(b1) { float4 biases[4 / 4]; };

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

    float4 out_val = biases[0];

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

        [unroll]
        for (uint n = 0; n < 4; n++)
        {
            const uint k = n * 9 * i_chunk_count;
            const float4 s =
                r0 * kernels[k + i_chunk_count * 0 + i_chunk] +
                r1 * kernels[k + i_chunk_count * 1 + i_chunk] +
                r2 * kernels[k + i_chunk_count * 2 + i_chunk] +
                r3 * kernels[k + i_chunk_count * 3 + i_chunk] +
                r4 * kernels[k + i_chunk_count * 4 + i_chunk] +
                r5 * kernels[k + i_chunk_count * 5 + i_chunk] +
                r6 * kernels[k + i_chunk_count * 6 + i_chunk] +
                r7 * kernels[k + i_chunk_count * 7 + i_chunk] +
                r8 * kernels[k + i_chunk_count * 8 + i_chunk];

            out_val[n] += (s.x + s.y) + (s.z + s.w);
        }
    }

    out_val = clamp(Identity(out_val), 0.0, 1.0);

    dst[int2(p.x * 2 + 0, p.y * 2 + 0)] = out_val.x;
    dst[int2(p.x * 2 + 1, p.y * 2 + 0)] = out_val.y;
    dst[int2(p.x * 2 + 0, p.y * 2 + 1)] = out_val.z;
    dst[int2(p.x * 2 + 1, p.y * 2 + 1)] = out_val.w;
}
