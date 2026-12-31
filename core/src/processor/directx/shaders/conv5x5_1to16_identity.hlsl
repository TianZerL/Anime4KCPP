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

    const int x0 = clamp(p.x - 2, 0, int(src_width) - 1);
    const int x1 = clamp(p.x - 1, 0, int(src_width) - 1);
    const int x2 = p.x;
    const int x3 = clamp(p.x + 1, 0, int(src_width) - 1);
    const int x4 = clamp(p.x + 2, 0, int(src_width) - 1);
    const int y0 = clamp(p.y - 2, 0, int(src_height) - 1);
    const int y1 = clamp(p.y - 1, 0, int(src_height) - 1);
    const int y2 = p.y;
    const int y3 = clamp(p.y + 1, 0, int(src_height) - 1);
    const int y4 = clamp(p.y + 2, 0, int(src_height) - 1);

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

    const int n_chunk_count = 16 / 4;

    [unroll]
    for (int n_chunk = 0; n_chunk < n_chunk_count; n_chunk++)
    {
        float4 s;

        [unroll]
        for (int n = 0; n < 4; n++)
        {
            const int k = (n_chunk * 4 + n) * 25;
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
            v = mad(r9, kernels[k + 9], v);
            v = mad(r10, kernels[k + 10], v);
            v = mad(r11, kernels[k + 11], v);
            v = mad(r12, kernels[k + 12], v);
            v = mad(r13, kernels[k + 13], v);
            v = mad(r14, kernels[k + 14], v);
            v = mad(r15, kernels[k + 15], v);
            v = mad(r16, kernels[k + 16], v);
            v = mad(r17, kernels[k + 17], v);
            v = mad(r18, kernels[k + 18], v);
            v = mad(r19, kernels[k + 19], v);
            v = mad(r20, kernels[k + 20], v);
            v = mad(r21, kernels[k + 21], v);
            v = mad(r22, kernels[k + 22], v);
            v = mad(r23, kernels[k + 23], v);
            v = mad(r24, kernels[k + 24], v);

            s[n] = Identity(v);
        }
        dst[int3(p.x, p.y, n_chunk)] = s;
    }
}
