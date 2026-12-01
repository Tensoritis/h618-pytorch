/* Hand-written NEON elementwise/reduction kernels for Cortex-A53 (H618):
 *   fused BatchNorm(train)+ReLU forward / backward, 2x2 stride-2 max-pool forward / backward.
 * NCHW float32. Parallel over channels (or planes) with OpenMP. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static inline float hsum(const float *a) { return a[0] + a[1] + a[2] + a[3]; }

/* sum of v[0..n) as double-safe chunks */
static double sum_row(const float *p, int n)
{
    int i = 0; float s = 0.f;
#if defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    for (; i + 8 <= n; i += 8) { a0 = vaddq_f32(a0, vld1q_f32(p + i)); a1 = vaddq_f32(a1, vld1q_f32(p + i + 4)); }
    s = vaddvq_f32(vaddq_f32(a0, a1));
#endif
    for (; i < n; i++) s += p[i];
    return s;
}
static double sumsq_row(const float *p, int n, float m)
{
    int i = 0; float s = 0.f;
#if defined(__aarch64__)
    float32x4_t mv = vdupq_n_f32(m), a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    for (; i + 8 <= n; i += 8) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(p + i), mv), d1 = vsubq_f32(vld1q_f32(p + i + 4), mv);
        a0 = vfmaq_f32(a0, d0, d0); a1 = vfmaq_f32(a1, d1, d1);
    }
    s = vaddvq_f32(vaddq_f32(a0, a1));
#endif
    for (; i < n; i++) { float d = p[i] - m; s += d * d; }
    return s;
}

int h618_bn_relu_forward(const float *x, const float *gamma, const float *beta, float eps, float *y,
                         float *mean_out, float *invstd_out, int N, int C, int HW, int relu, int nth)
{
    if (N < 1 || C < 1 || HW < 1) return -1;
    const double M = (double)N * HW;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int c = 0; c < C; c++) {
        double s = 0;
        for (int n = 0; n < N; n++) s += sum_row(x + ((size_t)n * C + c) * HW, HW);
        const float mean = (float)(s / M);
        double q = 0;
        for (int n = 0; n < N; n++) q += sumsq_row(x + ((size_t)n * C + c) * HW, HW, mean);
        const float invstd = 1.f / sqrtf((float)(q / M) + eps);
        mean_out[c] = mean; invstd_out[c] = invstd;
        const float a = (gamma ? gamma[c] : 1.f) * invstd, b = (beta ? beta[c] : 0.f) - mean * a;
        for (int n = 0; n < N; n++) {
            const float *xp = x + ((size_t)n * C + c) * HW; float *yp = y + ((size_t)n * C + c) * HW;
            int i = 0;
#if defined(__aarch64__)
            const float32x4_t av = vdupq_n_f32(a), bv = vdupq_n_f32(b), z = vdupq_n_f32(0);
            if (relu) for (; i + 4 <= HW; i += 4) vst1q_f32(yp + i, vmaxq_f32(vfmaq_f32(bv, vld1q_f32(xp + i), av), z));
            else      for (; i + 4 <= HW; i += 4) vst1q_f32(yp + i, vfmaq_f32(bv, vld1q_f32(xp + i), av));
#endif
            for (; i < HW; i++) { float v = xp[i] * a + b; yp[i] = (relu && v < 0.f) ? 0.f : v; }
        }
    }
    return 0;
}

/* y is the forward output (used as the ReLU mask when relu != 0). */
int h618_bn_relu_backward(const float *dy, const float *x, const float *y, const float *gamma,
                          const float *mean, const float *invstd, float *dx, float *dgamma, float *dbeta,
                          int N, int C, int HW, int relu, int nth)
{
    if (N < 1 || C < 1 || HW < 1) return -1;
    const double M = (double)N * HW;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int c = 0; c < C; c++) {
        const float mu = mean[c], is = invstd[c];
        double sg = 0, sgx = 0;
        for (int n = 0; n < N; n++) {
            const size_t o = ((size_t)n * C + c) * HW; const float *d = dy + o, *xp = x + o, *yp = y ? y + o : NULL;
            int i = 0; float s1 = 0.f, s2 = 0.f;
#if defined(__aarch64__)
            float32x4_t a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0); const float32x4_t muv = vdupq_n_f32(mu), z = vdupq_n_f32(0);
            for (; i + 4 <= HW; i += 4) {
                float32x4_t g = vld1q_f32(d + i);
                if (relu) g = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(g), vcgtq_f32(vld1q_f32(yp + i), z)));
                a1 = vaddq_f32(a1, g); a2 = vfmaq_f32(a2, g, vsubq_f32(vld1q_f32(xp + i), muv));
            }
            s1 = vaddvq_f32(a1); s2 = vaddvq_f32(a2);
#endif
            for (; i < HW; i++) { float g = d[i]; if (relu && !(yp[i] > 0.f)) g = 0.f; s1 += g; s2 += g * (xp[i] - mu); }
            sg += s1; sgx += s2;
        }
        const float gam = gamma ? gamma[c] : 1.f;
        const float sdy = (float)sg, sdyx = (float)(sgx * is);          /* sum(g), sum(g*xhat) */
        if (dbeta) dbeta[c] = sdy;
        if (dgamma) dgamma[c] = sdyx;
        const float k = gam * is, m1 = sdy / (float)M, m2 = sdyx / (float)M;
        for (int n = 0; n < N; n++) {
            const size_t o = ((size_t)n * C + c) * HW; const float *d = dy + o, *xp = x + o, *yp = y ? y + o : NULL; float *dxp = dx + o;
            int i = 0;
#if defined(__aarch64__)
            const float32x4_t kv = vdupq_n_f32(k), m1v = vdupq_n_f32(m1), m2v = vdupq_n_f32(m2), muv = vdupq_n_f32(mu), isv = vdupq_n_f32(is), z = vdupq_n_f32(0);
            for (; i + 4 <= HW; i += 4) {
                float32x4_t g = vld1q_f32(d + i);
                if (relu) g = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(g), vcgtq_f32(vld1q_f32(yp + i), z)));
                float32x4_t xh = vmulq_f32(vsubq_f32(vld1q_f32(xp + i), muv), isv);
                float32x4_t t = vsubq_f32(vsubq_f32(g, m1v), vmulq_f32(xh, m2v));
                vst1q_f32(dxp + i, vmulq_f32(t, kv));
            }
#endif
            for (; i < HW; i++) {
                float g = d[i]; if (relu && !(yp[i] > 0.f)) g = 0.f;
                dxp[i] = k * (g - m1 - (xp[i] - mu) * is * m2);
            }
        }
    }
    return 0;
}

/* 2x2 stride-2 max-pool, no padding. idx: 0..3 position inside the window (first max wins, like torch). */
int h618_maxpool2_forward(const float *x, float *y, uint8_t *idx, int planes, int H, int W, int nth)
{
    const int OH = H / 2, OW = W / 2;
    if (planes < 1 || OH < 1 || OW < 1) return -1;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int p = 0; p < planes; p++) {
        for (int oy = 0; oy < OH; oy++) {
            const float *r0 = x + ((size_t)p * H + 2 * oy) * W, *r1 = r0 + W;
            float *o = y + ((size_t)p * OH + oy) * OW; uint8_t *ix = idx + ((size_t)p * OH + oy) * OW;
            int j = 0;
#if defined(__aarch64__)
            for (; j + 4 <= OW; j += 4) {
                float32x4x2_t a = vld2q_f32(r0 + 2 * j), b = vld2q_f32(r1 + 2 * j);
                float32x4_t m = a.val[0]; uint32x4_t id = vdupq_n_u32(0), k;
                k = vcgtq_f32(a.val[1], m); m = vbslq_f32(k, a.val[1], m); id = vbslq_u32(k, vdupq_n_u32(1), id);
                k = vcgtq_f32(b.val[0], m); m = vbslq_f32(k, b.val[0], m); id = vbslq_u32(k, vdupq_n_u32(2), id);
                k = vcgtq_f32(b.val[1], m); m = vbslq_f32(k, b.val[1], m); id = vbslq_u32(k, vdupq_n_u32(3), id);
                vst1q_f32(o + j, m);
                uint16x4_t n16 = vmovn_u32(id); uint8x8_t n8 = vmovn_u16(vcombine_u16(n16, n16));
                vst1_lane_u32((uint32_t *)(ix + j), vreinterpret_u32_u8(n8), 0);
            }
#endif
            for (; j < OW; j++) {
                float m = r0[2 * j]; int id = 0;
                if (r0[2 * j + 1] > m) { m = r0[2 * j + 1]; id = 1; }
                if (r1[2 * j] > m) { m = r1[2 * j]; id = 2; }
                if (r1[2 * j + 1] > m) { m = r1[2 * j + 1]; id = 3; }
                o[j] = m; ix[j] = (uint8_t)id;
            }
        }
    }
    return 0;
}

int h618_maxpool2_backward(const float *dy, const uint8_t *idx, float *dx, int planes, int H, int W, int nth)
{
    const int OH = H / 2, OW = W / 2;
    if (planes < 1 || OH < 1 || OW < 1) return -1;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int p = 0; p < planes; p++) {
        float *d = dx + (size_t)p * H * W;
        memset(d, 0, (size_t)H * W * sizeof(float));
        for (int oy = 0; oy < OH; oy++) {
            const float *g = dy + ((size_t)p * OH + oy) * OW; const uint8_t *ix = idx + ((size_t)p * OH + oy) * OW;
            float *r = d + (size_t)2 * oy * W;
            for (int j = 0; j < OW; j++) { int id = ix[j]; r[(id >> 1) * W + 2 * j + (id & 1)] = g[j]; }
        }
    }
    return 0;
}
