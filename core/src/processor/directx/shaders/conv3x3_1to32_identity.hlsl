//#include "common.hlsl"

Texture2D<float> src : register(t0);
Buffer<float> kernels : register(t1);
Buffer<float> biases : register(t2);
RWTexture2DArray<float4> dst : register(u0);

[numthreads(16, 8, 1)]
void main(const uint3 tid : SV_DispatchThreadID)
{
    uint src_width, src_height;
    src.GetDimensions(src_width, src_height);

    const int2 p = int2(tid.xy);
    if (p.x >= int(src_width) || p.y >= int(src_height)) return;

    const int x0 = clamp(p.x - 1, 0, int(src_width) - 1);
    const int x1 = p.x;
    const int x2 = clamp(p.x + 1, 0, int(src_width) - 1);
    const int y0 = clamp(p.y - 1, 0, int(src_height) - 1);
    const int y1 = p.y;
    const int y2 = clamp(p.y + 1, 0, int(src_height) - 1);

    const float r0 = src.Load(int3(x0, y0, 0));
    const float r1 = src.Load(int3(x1, y0, 0));
    const float r2 = src.Load(int3(x2, y0, 0));
    const float r3 = src.Load(int3(x0, y1, 0));
    const float r4 = src.Load(int3(x1, y1, 0));
    const float r5 = src.Load(int3(x2, y1, 0));
    const float r6 = src.Load(int3(x0, y2, 0));
    const float r7 = src.Load(int3(x1, y2, 0));
    const float r8 = src.Load(int3(x2, y2, 0));

    const int n_chunk_count = 32 / 4;

    [unroll]
    for (int n_chunk = 0; n_chunk < n_chunk_count; n_chunk++)
    {
        float4 s;

        [unroll]
        for (int n = 0; n < 4; n++)
        {
            const int k = (n_chunk * 4 + n) * 9;
            float v = biases[n_chunk * 4 + n];

            v = mad(r0, kernels[k + 0], v);
            v = mad(r1, kernels[k + 1], v);
            v = mad(r2, kernels[k + 2], v);
            v = mad(r3, kernels[k + 3], v);
            v = mad(r4, kernels[k + 4], v);
            v = mad(r5, kernels[k + 5], v);
            v = mad(r6, kernels[k + 6], v);
            v = mad(r7, kernels[k + 7], v);
            v = mad(r8, kernels[k + 8], v);

            s[n] = Identity(v);
        }
        dst[int3(p.x, p.y, n_chunk)] = s;
    }
}
