// ─────────────────────────────────────────────────────────────────────────────
//  ⚡ ASTRO_CUDA_KERNELS.CU — JIT-COMPILED CUDA NVRTC PREPROCESSING KERNELS ⚡
// ─────────────────────────────────────────────────────────────────────────────
//  Logic  : LAB-space CLAHE, bilinear letterbox resize, and planar float
//           conversion compiled at startup with NVRTC (--fmad=false for bit parity).
//  Goal   : Self-contained GPU preprocessing without host CPU synchronization.
// ─────────────────────────────────────────────────────────────────────────────

typedef unsigned char u8;

__device__ __forceinline__ u8 sat_u8_rn(float v)
{
    // OpenCV saturate_cast<uchar>(float) == cvRound (round half to even) + clamp
    int r = __float2int_rn(v);
    return (u8)(r < 0 ? 0 : (r > 255 ? 255 : r));
}

__device__ __forceinline__ int reflect101(int p, int len)
{
    // cv::BORDER_REFLECT_101 for the CLAHE padding (only indices past the far edge occur)
    return p < len ? p : 2 * len - 2 - p;
}

// 🎨 BGR -> Lab through a 256^3 lookup table generated with cv::cvtColor on this device (bit-exact).
extern "C" __global__ void bgr_to_lab_lut(const u8 *__restrict__ bgr, u8 *__restrict__ lab,
                                          const u8 *__restrict__ lut, int n_pixels)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pixels)
        return;
    const u8 *p = bgr + 3 * i;
    const u8 *e = lut + 3 * (((unsigned)p[0] << 16) | ((unsigned)p[1] << 8) | (unsigned)p[2]);
    u8 *o = lab + 3 * i;
    o[0] = e[0];
    o[1] = e[1];
    o[2] = e[2];
}

// 📊 One block (256 threads) per tile: L histogram -> clip & redistribute -> cumulative LUT.
//    Mirrors cv::CLAHE (CLAHE_CalcLut_Body) for 8-bit images.
extern "C" __global__ void clahe_tile_lut(const u8 *__restrict__ lab, u8 *__restrict__ luts,
                                          int width, int height, int tiles_x,
                                          int tile_w, int tile_h, int clip_limit, float lut_scale)
{
    __shared__ int hist[256];
    const int tile = blockIdx.x;
    const int tx = tile % tiles_x, ty = tile / tiles_x;
    hist[threadIdx.x] = 0;
    __syncthreads();

    const int n = tile_w * tile_h;
    for (int k = threadIdx.x; k < n; k += blockDim.x)
    {
        int x = reflect101(tx * tile_w + k % tile_w, width);
        int y = reflect101(ty * tile_h + k / tile_w, height);
        atomicAdd(&hist[lab[3 * (y * width + x)]], 1);
    }
    __syncthreads();

    if (threadIdx.x == 0)
    {
        if (clip_limit > 0)
        {
            int clipped = 0;
            for (int i = 0; i < 256; ++i)
            {
                if (hist[i] > clip_limit)
                {
                    clipped += hist[i] - clip_limit;
                    hist[i] = clip_limit;
                }
            }
            int redist_batch = clipped / 256;
            int residual = clipped - redist_batch * 256;
            for (int i = 0; i < 256; ++i)
                hist[i] += redist_batch;
            if (residual != 0)
            {
                int residual_step = 256 / residual;
                if (residual_step < 1)
                    residual_step = 1;
                for (int i = 0; i < 256 && residual > 0; i += residual_step, residual--)
                    hist[i]++;
            }
        }
        int sum = 0;
        u8 *lut = luts + tile * 256;
        for (int i = 0; i < 256; ++i)
        {
            sum += hist[i];
            lut[i] = sat_u8_rn(__fmul_rn((float)sum, lut_scale));
        }
    }
}

// 🔀 Bilinear blend of the 4 neighbouring tile LUTs (CLAHE_Interpolation_Body), then Lab -> BGR
//    through a second 256^3 table generated with cv::cvtColor (bit-exact).
extern "C" __global__ void clahe_apply_lab_to_bgr(const u8 *__restrict__ lab, const u8 *__restrict__ luts,
                                                  const u8 *__restrict__ lab2bgr, u8 *__restrict__ bgr,
                                                  int width, int height, int tiles_x, int tiles_y,
                                                  float inv_tw, float inv_th)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height)
        return;

    float tyf = __fsub_rn(__fmul_rn((float)y, inv_th), 0.5f);
    int ty1 = (int)floorf(tyf);
    int ty2 = ty1 + 1;
    float ya = __fsub_rn(tyf, (float)ty1), ya1 = __fsub_rn(1.0f, ya);
    ty1 = max(ty1, 0);
    ty2 = min(ty2, tiles_y - 1);

    float txf = __fsub_rn(__fmul_rn((float)x, inv_tw), 0.5f);
    int tx1 = (int)floorf(txf);
    int tx2 = tx1 + 1;
    float xa = __fsub_rn(txf, (float)tx1), xa1 = __fsub_rn(1.0f, xa);
    tx1 = max(tx1, 0);
    tx2 = min(tx2, tiles_x - 1);

    const u8 *p = lab + 3 * (y * width + x);
    int v = p[0];
    const u8 *row1 = luts + (ty1 * tiles_x) * 256;
    const u8 *row2 = luts + (ty2 * tiles_x) * 256;
    float top = __fadd_rn(__fmul_rn((float)row1[tx1 * 256 + v], xa1), __fmul_rn((float)row1[tx2 * 256 + v], xa));
    float bot = __fadd_rn(__fmul_rn((float)row2[tx1 * 256 + v], xa1), __fmul_rn((float)row2[tx2 * 256 + v], xa));
    u8 L = sat_u8_rn(__fadd_rn(__fmul_rn(top, ya1), __fmul_rn(bot, ya)));

    const u8 *e = lab2bgr + 3 * (((unsigned)L << 16) | ((unsigned)p[1] << 8) | (unsigned)p[2]);
    u8 *o = bgr + 3 * (y * width + x);
    o[0] = e[0];
    o[1] = e[1];
    o[2] = e[2];
}

// 📐 Letterbox (bilinear resize with OpenCV's fixed-point INTER_LINEAR weights + 114 padding),
//    BGR -> RGB, /255, written straight into the TensorRT input buffer (planar NCHW float).
//    xofs/alpha and yofs/beta are computed on the host exactly like cv::resize does.
//    simd_rounding selects which of OpenCV's two vertical rounding formulas this device's OpenCV uses
//    (chosen at startup by comparing against cv::resize).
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
        int s0 = r0[3 * sx0 + c] * a0 + r0[3 * sx1 + c] * a1; // horizontal pass, weights sum to 2048
        int s1 = r1[3 * sx0 + c] * a0 + r1[3 * sx1 + c] * a1;
        int val;
        if (simd_rounding)
            val = ((((s0 >> 4) * b0) >> 16) + (((s1 >> 4) * b1) >> 16) + 2) >> 2;
        else
            val = (s0 * b0 + s1 * b1 + (1 << 21)) >> 22;
        v[c] = (u8)(val < 0 ? 0 : (val > 255 ? 255 : val));
    }
    out[o] = (float)v[2] / 255.0f;             // R
    out[plane + o] = (float)v[1] / 255.0f;     // G
    out[2 * plane + o] = (float)v[0] / 255.0f; // B
}

// 🎭 Instance-mask decode on the GPU (replaces the per-detection CPU cv::resize in the postprocessor).
//    One thread per packed output pixel: map the box pixel back to the proto grid, bilinearly sample the
//    mask logit field (sum_k coeff[k] * proto[k]) and threshold > 0 (= sigmoid > 0.5). Masks for all N
//    detections are packed back-to-back; offset[d]..offset[d+1] is detection d's mask (bh[d] x bw[d]).
extern "C" __global__ void decode_masks(const float *__restrict__ proto,  // [32, ph, pw], device output1
                                        const float *__restrict__ coeffs, // [N, 32]
                                        const float *__restrict__ box_x,  // [N] box origin x (original px)
                                        const float *__restrict__ box_y,  // [N] box origin y (original px)
                                        const int *__restrict__ bw,       // [N] mask width  (px)
                                        const int *__restrict__ bh,       // [N] mask height (px)
                                        const int *__restrict__ offset,   // [N + 1] prefix sum of bw*bh
                                        u8 *__restrict__ out,             // [offset[N]] packed binary masks
                                        int n_det, int ph, int pw,
                                        float scale, float pad_w, float pad_h, float inv_stride)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= offset[n_det])
        return;

    // Which detection owns this packed pixel (binary search on the prefix sum, N <= 300).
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

    // box pixel center (original image) -> model-input pixel -> proto-grid float coordinate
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
