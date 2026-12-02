/* Third batch of NEON kernels for the H618: bicubic resize, constant padding, adaptive average pooling, and
 * activation backward from the saved OUTPUT (sigmoid, tanh), which needs no exp/divide. float32, contiguous, OpenMP. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#define BLK 1024

/* kind 0 sigmoid: dx = dy*y*(1-y);  kind 1 tanh: dx = dy*(1-y*y) */
int h618_act_bwd_y(const float *dy, const float *y, float *dx, long long n, int kind, int nth)
{
    if (n < 1 || kind < 0 || kind > 1) return -1;
    const long long blocks = (n + BLK - 1) / BLK;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (long long bk = 0; bk < blocks; bk++) {
        long long i = bk * BLK, e = i + BLK < n ? i + BLK : n;
#if defined(__aarch64__)
        const float32x4_t one = vdupq_n_f32(1.f);
        if (kind == 0) for (; i + 4 <= e; i += 4) { float32x4_t v = vld1q_f32(y + i); vst1q_f32(dx + i, vmulq_f32(vld1q_f32(dy + i), vmulq_f32(v, vsubq_f32(one, v)))); }
        else for (; i + 4 <= e; i += 4) { float32x4_t v = vld1q_f32(y + i); vst1q_f32(dx + i, vmulq_f32(vld1q_f32(dy + i), vfmsq_f32(one, v, v))); }
#endif
        for (; i < e; i++) dx[i] = kind == 0 ? dy[i] * y[i] * (1.f - y[i]) : dy[i] * (1.f - y[i] * y[i]);
    }
    return 0;
}

/* ---------------------------------------------------------------- bicubic resize (align_corners = False, A = -0.75), as F.interpolate */
static void cubic_tab(int in, int out, int *idx /* out*4 */, float *wt /* out*4 */)
{
    const float scale = (float)in / (float)out, A = -0.75f;
    for (int o = 0; o < out; o++) {
        const float real = ((float)o + 0.5f) * scale - 0.5f; const float fl = floorf(real); const int i0 = (int)fl; const float t = real - fl;
        const float x1 = t + 1.f, x2 = 1.f - t, x3 = 2.f - t;
        wt[o * 4 + 0] = ((A * x1 - 5.f * A) * x1 + 8.f * A) * x1 - 4.f * A;
        wt[o * 4 + 1] = ((A + 2.f) * t - (A + 3.f)) * t * t + 1.f;
        wt[o * 4 + 2] = ((A + 2.f) * x2 - (A + 3.f)) * x2 * x2 + 1.f;
        wt[o * 4 + 3] = ((A * x3 - 5.f * A) * x3 + 8.f * A) * x3 - 4.f * A;
        for (int k = 0; k < 4; k++) { int p = i0 - 1 + k; idx[o * 4 + k] = p < 0 ? 0 : (p > in - 1 ? in - 1 : p); }
    }
}
int h618_bicubic_fwd(const float *x, float *y, int planes, int H, int W, int OH, int OW, int nth)
{
    if (planes < 1 || H < 1 || W < 1 || OH < 1 || OW < 1) return -1;
    int *ix = (int *)malloc(sizeof(int) * 4 * (OH + OW)); float *wx = (float *)malloc(sizeof(float) * 4 * (OH + OW));
    if (!ix || !wx) { free(ix); free(wx); return -2; }
    int *iy = ix, *jx = ix + 4 * OH; float *wy = wx, *wxx = wx + 4 * OH;
    cubic_tab(H, OH, iy, wy); cubic_tab(W, OW, jx, wxx);
    #pragma omp parallel num_threads(nth)
    {
        float *tmp = (float *)malloc((size_t)H * OW * sizeof(float));      /* horizontal pass of every input row */
        #pragma omp for schedule(static)
        for (int p = 0; p < planes; p++) {
            if (!tmp) continue;
            const float *xp = x + (size_t)p * H * W; float *yp = y + (size_t)p * OH * OW;
            for (int r = 0; r < H; r++) {
                const float *row = xp + (size_t)r * W; float *t = tmp + (size_t)r * OW;
                for (int o = 0; o < OW; o++) { const int *q = jx + 4 * o; const float *w = wxx + 4 * o; t[o] = row[q[0]] * w[0] + row[q[1]] * w[1] + row[q[2]] * w[2] + row[q[3]] * w[3]; }
            }
            for (int o = 0; o < OH; o++) {
                const int *q = iy + 4 * o; const float *w = wy + 4 * o; const float *r0 = tmp + (size_t)q[0] * OW, *r1 = tmp + (size_t)q[1] * OW, *r2 = tmp + (size_t)q[2] * OW, *r3 = tmp + (size_t)q[3] * OW;
                float *out = yp + (size_t)o * OW; int j = 0;
#if defined(__aarch64__)
                const float32x4_t w0 = vdupq_n_f32(w[0]), w1 = vdupq_n_f32(w[1]), w2 = vdupq_n_f32(w[2]), w3 = vdupq_n_f32(w[3]);
                for (; j + 4 <= OW; j += 4) {
                    float32x4_t a = vmulq_f32(vld1q_f32(r0 + j), w0); a = vfmaq_f32(a, vld1q_f32(r1 + j), w1); a = vfmaq_f32(a, vld1q_f32(r2 + j), w2); a = vfmaq_f32(a, vld1q_f32(r3 + j), w3);
                    vst1q_f32(out + j, a);
                }
#endif
                for (; j < OW; j++) out[j] = r0[j] * w[0] + r1[j] * w[1] + r2[j] * w[2] + r3[j] * w[3];
            }
        }
        free(tmp);
    }
    free(ix); free(wx);
    return 0;
}
int h618_bicubic_bwd(const float *dy, float *dx, int planes, int H, int W, int OH, int OW, int nth)
{
    if (planes < 1 || H < 1 || W < 1 || OH < 1 || OW < 1) return -1;
    int *ix = (int *)malloc(sizeof(int) * 4 * (OH + OW)); float *wx = (float *)malloc(sizeof(float) * 4 * (OH + OW));
    if (!ix || !wx) { free(ix); free(wx); return -2; }
    int *iy = ix, *jx = ix + 4 * OH; float *wy = wx, *wxx = wx + 4 * OH;
    cubic_tab(H, OH, iy, wy); cubic_tab(W, OW, jx, wxx);
    #pragma omp parallel num_threads(nth)
    {
        float *tmp = (float *)malloc((size_t)H * OW * sizeof(float));
        #pragma omp for schedule(static)
        for (int p = 0; p < planes; p++) {
            if (!tmp) continue;
            const float *gp = dy + (size_t)p * OH * OW; float *dp = dx + (size_t)p * H * W;
            memset(tmp, 0, (size_t)H * OW * sizeof(float));
            for (int o = 0; o < OH; o++) {                         /* adjoint of the vertical pass */
                const int *q = iy + 4 * o; const float *w = wy + 4 * o; const float *g = gp + (size_t)o * OW;
                for (int k = 0; k < 4; k++) {
                    float *t = tmp + (size_t)q[k] * OW; const float wk = w[k]; int j = 0;
#if defined(__aarch64__)
                    const float32x4_t wv = vdupq_n_f32(wk);
                    for (; j + 4 <= OW; j += 4) vst1q_f32(t + j, vfmaq_f32(vld1q_f32(t + j), vld1q_f32(g + j), wv));
#endif
                    for (; j < OW; j++) t[j] += g[j] * wk;
                }
            }
            memset(dp, 0, (size_t)H * W * sizeof(float));
            for (int r = 0; r < H; r++) {                          /* adjoint of the horizontal pass */
                const float *t = tmp + (size_t)r * OW; float *d = dp + (size_t)r * W;
                for (int o = 0; o < OW; o++) { const int *q = jx + 4 * o; const float *w = wxx + 4 * o; const float v = t[o]; d[q[0]] += v * w[0]; d[q[1]] += v * w[1]; d[q[2]] += v * w[2]; d[q[3]] += v * w[3]; }
            }
        }
        free(tmp);
    }
    free(ix); free(wx);
    return 0;
}

/* ---------------------------------------------------------------- constant padding of the last two dims; non-negative pads */
int h618_pad2d_fwd(const float *x, float *y, int planes, int H, int W, int pt, int pb, int pl, int pr, float v, int nth)
{
    if (planes < 1 || H < 1 || W < 1 || pt < 0 || pb < 0 || pl < 0 || pr < 0) return -1;
    const int OH = H + pt + pb, OW = W + pl + pr;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int p = 0; p < planes; p++) {
        const float *xp = x + (size_t)p * H * W; float *yp = y + (size_t)p * OH * OW;
        for (int r = 0; r < OH; r++) {
            float *o = yp + (size_t)r * OW;
            if (r < pt || r >= pt + H) { for (int j = 0; j < OW; j++) o[j] = v; continue; }
            for (int j = 0; j < pl; j++) o[j] = v;
            memcpy(o + pl, xp + (size_t)(r - pt) * W, (size_t)W * sizeof(float));
            for (int j = pl + W; j < OW; j++) o[j] = v;
        }
    }
    return 0;
}
int h618_pad2d_bwd(const float *dy, float *dx, int planes, int H, int W, int pt, int pb, int pl, int pr, int nth)
{
    if (planes < 1 || H < 1 || W < 1 || pt < 0 || pb < 0 || pl < 0 || pr < 0) return -1;
    const int OH = H + pt + pb, OW = W + pl + pr;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int p = 0; p < planes; p++)
        for (int r = 0; r < H; r++) memcpy(dx + ((size_t)p * H + r) * W, dy + ((size_t)p * OH + r + pt) * OW + pl, (size_t)W * sizeof(float));
    return 0;
}

/* ---------------------------------------------------------------- adaptive average pooling, any output size (bins as torch: floor(o*in/out) .. ceil((o+1)*in/out)) */
static inline int ad_start(int o, int in, int out) { return (int)(((long long)o * in) / out); }
static inline int ad_end(int o, int in, int out) { return (int)((((long long)(o + 1) * in) + out - 1) / out); }
int h618_adaptive_avg_fwd(const float *x, float *y, int planes, int H, int W, int OH, int OW, int nth)
{
    if (planes < 1 || H < 1 || W < 1 || OH < 1 || OW < 1) return -1;
    #pragma omp parallel num_threads(nth)
    {
        float *rs = (float *)malloc((size_t)W * sizeof(float));
        #pragma omp for schedule(static)
        for (int p = 0; p < planes; p++) {
            if (!rs) continue;
            const float *xp = x + (size_t)p * H * W;
            for (int oy = 0; oy < OH; oy++) {
                const int y0 = ad_start(oy, H, OH), y1 = ad_end(oy, H, OH);
                memcpy(rs, xp + (size_t)y0 * W, (size_t)W * sizeof(float));
                for (int r = y0 + 1; r < y1; r++) { const float *row = xp + (size_t)r * W; int j = 0;
#if defined(__aarch64__)
                    for (; j + 4 <= W; j += 4) vst1q_f32(rs + j, vaddq_f32(vld1q_f32(rs + j), vld1q_f32(row + j)));
#endif
                    for (; j < W; j++) rs[j] += row[j]; }
                for (int ox = 0; ox < OW; ox++) {
                    const int x0 = ad_start(ox, W, OW), x1 = ad_end(ox, W, OW); float s = 0.f;
                    for (int j = x0; j < x1; j++) s += rs[j];
                    y[((size_t)p * OH + oy) * OW + ox] = s / (float)((y1 - y0) * (x1 - x0));
                }
            }
        }
        free(rs);
    }
    return 0;
}
int h618_adaptive_avg_bwd(const float *dy, float *dx, int planes, int H, int W, int OH, int OW, int nth)
{
    if (planes < 1 || H < 1 || W < 1 || OH < 1 || OW < 1) return -1;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int p = 0; p < planes; p++) {
        float *dp = dx + (size_t)p * H * W; memset(dp, 0, (size_t)H * W * sizeof(float));
        for (int oy = 0; oy < OH; oy++) {
            const int y0 = ad_start(oy, H, OH), y1 = ad_end(oy, H, OH);
            for (int ox = 0; ox < OW; ox++) {
                const int x0 = ad_start(ox, W, OW), x1 = ad_end(ox, W, OW);
                const float g = dy[((size_t)p * OH + oy) * OW + ox] / (float)((y1 - y0) * (x1 - x0));
                for (int r = y0; r < y1; r++) { float *row = dp + (size_t)r * W; for (int j = x0; j < x1; j++) row[j] += g; }
            }
        }
    }
    return 0;
}

/* ---------------------------------------------------------------- data loading: random crop (with zero padding) + horizontal flip + uint8 -> normalized float, one pass
 * in:  uint8 [N, C, H, W]  (nhwc == 0)  or  [N, H, W, C]  (nhwc != 0);  out: float [N, C, OH, OW]
 * image n is read at offset (dy[n], dx[n]) of the zero-padded (pad on every side) image, mirrored when flip[n].
 * pixel -> pixel * scale[c] + bias[c]; padded pixels are 0 before that, like torchvision's RandomCrop(padding) then Normalize. */
int h618_augment_u8(const uint8_t *in, float *out, int N, int C, int H, int W, int OH, int OW, int pad, const int32_t *dy, const int32_t *dx, const uint8_t *flip,
                    const float *scale, const float *bias, int nhwc, int nth)
{
    if (N < 1 || C < 1 || H < 1 || W < 1 || OH < 1 || OW < 1 || pad < 0) return -1;
    for (int n = 0; n < N; n++) if (dy[n] < 0 || dy[n] + OH > H + 2 * pad || dx[n] < 0 || dx[n] + OW > W + 2 * pad) return -3;
    #pragma omp parallel for num_threads(nth) schedule(static) collapse(2)
    for (int n = 0; n < N; n++)
        for (int c = 0; c < C; c++) {
            const float s = scale[c], b = bias[c];
            for (int y = 0; y < OH; y++) {
                float *o = out + (((size_t)n * C + c) * OH + y) * OW; const int sy = y + dy[n] - pad;
                if (sy < 0 || sy >= H) { for (int x = 0; x < OW; x++) o[x] = b; continue; }
                const int fl = flip[n];
                if (!nhwc) {
                    const uint8_t *row = in + (((size_t)n * C + c) * H + sy) * W; int x = 0;
                    /* output pixel x reads source column sx = (fl ? OW-1-x : x) + dx - pad */
                    const int base = dx[n] - pad;
#if defined(__aarch64__)
                    if (!fl) {
                        const float32x4_t sv = vdupq_n_f32(s), bv = vdupq_n_f32(b);
                        for (; x + 16 <= OW && x + base >= 0 && x + base + 16 <= W; x += 16) {
                            uint8x16_t u = vld1q_u8(row + x + base); uint16x8_t lo = vmovl_u8(vget_low_u8(u)), hi = vmovl_u8(vget_high_u8(u));
                            vst1q_f32(o + x, vfmaq_f32(bv, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), sv)); vst1q_f32(o + x + 4, vfmaq_f32(bv, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))), sv));
                            vst1q_f32(o + x + 8, vfmaq_f32(bv, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), sv)); vst1q_f32(o + x + 12, vfmaq_f32(bv, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))), sv));
                        }
                    } else {
                        const float32x4_t sv = vdupq_n_f32(s), bv = vdupq_n_f32(b);
                        for (; x + 16 <= OW; x += 16) {            /* output x..x+15 reads source (OW-1-x-15+base) .. (OW-1-x+base), reversed */
                            const int lo_src = OW - 1 - x - 15 + base;
                            if (lo_src < 0 || lo_src + 16 > W) break;
                            uint8x16_t u = vld1q_u8(row + lo_src); u = vextq_u8(vrev64q_u8(u), vrev64q_u8(u), 8);
                            uint16x8_t lo = vmovl_u8(vget_low_u8(u)), hi = vmovl_u8(vget_high_u8(u));
                            vst1q_f32(o + x, vfmaq_f32(bv, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), sv)); vst1q_f32(o + x + 4, vfmaq_f32(bv, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))), sv));
                            vst1q_f32(o + x + 8, vfmaq_f32(bv, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), sv)); vst1q_f32(o + x + 12, vfmaq_f32(bv, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))), sv));
                        }
                    }
#endif
                    for (; x < OW; x++) { const int sx = (fl ? OW - 1 - x : x) + base; o[x] = (sx < 0 || sx >= W) ? b : (float)row[sx] * s + b; }
                } else {
                    const uint8_t *img = in + (size_t)n * H * W * C + c;
                    for (int x = 0; x < OW; x++) { const int sx = (fl ? OW - 1 - x : x) + dx[n] - pad; o[x] = (sx < 0 || sx >= W) ? b : (float)img[((size_t)sy * W + sx) * C] * s + b; }
                }
            }
        }
    return 0;
}
