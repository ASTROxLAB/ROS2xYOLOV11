// CUDA kernels compiled at startup via NVRTC for letterbox normalization and mask decoding.

typedef unsigned char u8;

// Bilinear letterbox resize (matching OpenCV fixed-point INTER_LINEAR weights + 114 border),
// BGR -> planar RGB float in [0, 1].
extern "C" __global__ void letterbox_normalize(const u8 *__restrict__ bgr, float *__restrict__ out,
                                               int src_w,
                                               int dst_w, int dst_h, int unpad_w, int unpad_h, int left, int top,
                                               const int *__restrict__ xofs, const short *__restrict__ alpha,
                                               const int *__restrict__ yofs, const short *__restrict__ beta,
                                               int simd_rounding)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h)
        return;

    const int plane = dst_w * dst_h;
    const int o = y * dst_w + x;
    int rx = x - left, ry = y - top;
    if (rx < 0 || ry < 0 || rx >= unpad_w || ry >= unpad_h)
    {
        const float pad = 114.0f / 255.0f;
        out[o] = pad;
        out[plane + o] = pad;
        out[2 * plane + o] = pad;
        return;
    }

    int sx0 = xofs[2 * rx], sx1 = xofs[2 * rx + 1];
    int a0 = alpha[2 * rx], a1 = alpha[2 * rx + 1];
    int sy0 = yofs[2 * ry], sy1 = yofs[2 * ry + 1];
    int b0 = beta[2 * ry], b1 = beta[2 * ry + 1];
    const u8 *r0 = bgr + 3 * sy0 * src_w;
    const u8 *r1 = bgr + 3 * sy1 * src_w;

    u8 v[3];
    for (int c = 0; c < 3; ++c)
    {
        int s0 = r0[3 * sx0 + c] * a0 + r0[3 * sx1 + c] * a1;
        int s1 = r1[3 * sx0 + c] * a0 + r1[3 * sx1 + c] * a1;
        int val;
        if (simd_rounding)
            val = ((((s0 >> 4) * b0) >> 16) + (((s1 >> 4) * b1) >> 16) + 2) >> 2;
        else
            val = (s0 * b0 + s1 * b1 + (1 << 21)) >> 22;
        v[c] = (u8)(val < 0 ? 0 : (val > 255 ? 255 : val));
    }
    out[o] = (float)v[2] / 255.0f;
    out[plane + o] = (float)v[1] / 255.0f;
    out[2 * plane + o] = (float)v[0] / 255.0f;
}

// Per-pixel instance-mask decode from device prototype tensor output1 [32, ph, pw].
extern "C" __global__ void decode_masks(const float *__restrict__ proto,
                                        const float *__restrict__ coeffs,
                                        const float *__restrict__ box_x,
                                        const float *__restrict__ box_y,
                                        const int *__restrict__ bw,
                                        const int *__restrict__ bh,
                                        const int *__restrict__ offset,
                                        u8 *__restrict__ out,
                                        int n_det, int ph, int pw,
                                        float scale, float pad_w, float pad_h, float inv_stride)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= offset[n_det])
        return;

    int lo = 0, hi = n_det;
    while (hi - lo > 1)
    {
        int mid = (lo + hi) >> 1;
        if ((long)offset[mid] <= idx)
            lo = mid;
        else
            hi = mid;
    }
    const int det = lo;
    const int w = bw[det];
    const long local = idx - offset[det];
    const int mx = (int)(local % w);
    const int my = (int)(local / w);

    float gx = __fsub_rn(__fmul_rn(__fadd_rn(__fadd_rn(box_x[det], (float)mx), 0.5f) * scale + pad_w, inv_stride), 0.5f);
    float gy = __fsub_rn(__fmul_rn(__fadd_rn(__fadd_rn(box_y[det], (float)my), 0.5f) * scale + pad_h, inv_stride), 0.5f);

    int x0 = (int)floorf(gx), y0 = (int)floorf(gy);
    float ax = gx - (float)x0, ay = gy - (float)y0;
    int x1 = x0 + 1, y1 = y0 + 1;
    x0 = min(max(x0, 0), pw - 1);
    x1 = min(max(x1, 0), pw - 1);
    y0 = min(max(y0, 0), ph - 1);
    y1 = min(max(y1, 0), ph - 1);

    const int plane = ph * pw;
    const float *c = coeffs + (long)det * 32;
    float l00 = 0.f, l01 = 0.f, l10 = 0.f, l11 = 0.f;
    for (int k = 0; k < 32; ++k)
    {
        const float *pk = proto + (long)k * plane;
        float ck = c[k];
        l00 += ck * pk[y0 * pw + x0];
        l01 += ck * pk[y0 * pw + x1];
        l10 += ck * pk[y1 * pw + x0];
        l11 += ck * pk[y1 * pw + x1];
    }
    float top = l00 * (1.f - ax) + l01 * ax;
    float bot = l10 * (1.f - ax) + l11 * ax;
    float v = top * (1.f - ay) + bot * ay;
    out[idx] = (v > 0.f) ? (u8)255 : (u8)0;
}
