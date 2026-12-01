/* Second batch of NEON kernels for the H618 (Cortex-A53): random numbers, transpose, pixel shuffle, 3x3 box filter,
 * SwiGLU, RMSNorm, masked_fill, cosine similarity, exp/log/sqrt, row sort, gather, general bilinear resize.
 * float32, contiguous. OpenMP. Scalar paths keep it buildable and testable off-ARM. */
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

#if defined(__aarch64__)
static inline float32x4_t vexp4(float32x4_t x)
{
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.3f)), vdupq_n_f32(88.3f));
    float32x4_t fn = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504089f)));
    float32x4_t r = vfmsq_f32(x, fn, vdupq_n_f32(0.693359375f));
    r = vfmsq_f32(r, fn, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t y = vaddq_f32(vfmaq_f32(r, p, r2), vdupq_n_f32(1.f));
    int32x4_t e = vshlq_n_s32(vcvtq_s32_f32(fn), 23);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(y), e));
}
static inline float32x4_t vlog4(float32x4_t x)
{
    int32x4_t xi = vreinterpretq_s32_f32(x);
    int32x4_t ei = vsubq_s32(vshrq_n_s32(xi, 23), vdupq_n_s32(126));
    float32x4_t m = vreinterpretq_f32_s32(vorrq_s32(vandq_s32(xi, vdupq_n_s32(0x007FFFFF)), vdupq_n_s32(0x3F000000)));
    float32x4_t e = vcvtq_f32_s32(ei);
    uint32x4_t small = vcltq_f32(m, vdupq_n_f32(0.707106781186547524f));
    e = vbslq_f32(small, vsubq_f32(e, vdupq_n_f32(1.f)), e);
    m = vbslq_f32(small, vaddq_f32(m, m), m);
    m = vsubq_f32(m, vdupq_n_f32(1.f));
    float32x4_t z = vmulq_f32(m, m);
    float32x4_t y = vdupq_n_f32(7.0376836292e-2f);
    y = vfmaq_f32(vdupq_n_f32(-1.1514610310e-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(1.1676998740e-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(-1.2420140846e-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(1.4249322787e-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(-1.6668057665e-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(2.0000714765e-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(-2.4999993993e-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(3.3333331174e-1f), y, m);
    y = vmulq_f32(vmulq_f32(y, m), z);
    y = vfmaq_f32(y, e, vdupq_n_f32(-2.12194440e-4f));
    y = vfmsq_f32(y, z, vdupq_n_f32(0.5f));
    return vfmaq_f32(vaddq_f32(m, y), e, vdupq_n_f32(0.693359375f));
}
static inline float32x4_t vsigm(float32x4_t x) { return vdivq_f32(vdupq_n_f32(1.f), vaddq_f32(vdupq_n_f32(1.f), vexp4(vnegq_f32(x)))); }
#endif

/* ---------------------------------------------------------------- unary: 0 exp, 1 log, 2 sqrt  (backward: exp g*y, log g/x, sqrt g*0.5/y) */
int h618_unary_fwd(const float *x, float *y, long long n, int kind, int nth)
{
    if (n < 1 || kind < 0 || kind > 2) return -1;
    const long long blocks = (n + BLK - 1) / BLK;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (long long bk = 0; bk < blocks; bk++) {
        long long i = bk * BLK, e = i + BLK < n ? i + BLK : n;
#if defined(__aarch64__)
        if (kind == 0) for (; i + 4 <= e; i += 4) vst1q_f32(y + i, vexp4(vld1q_f32(x + i)));
        else if (kind == 1) for (; i + 4 <= e; i += 4) {   /* x <= 0, denormals, inf, nan: scalar path for exactness */
            float32x4_t v = vld1q_f32(x + i);
            if (vminvq_f32(v) < 1.17549435e-38f || vmaxvq_f32(v) > 3.0e38f || vaddvq_f32(v) != vaddvq_f32(v)) { for (int k = 0; k < 4; k++) y[i + k] = logf(x[i + k]); }
            else vst1q_f32(y + i, vlog4(v));
        }
        else for (; i + 4 <= e; i += 4) vst1q_f32(y + i, vsqrtq_f32(vld1q_f32(x + i)));
#endif
        for (; i < e; i++) y[i] = kind == 0 ? expf(x[i]) : (kind == 1 ? logf(x[i]) : sqrtf(x[i]));
    }
    return 0;
}
int h618_unary_bwd(const float *dy, const float *x, const float *y, float *dx, long long n, int kind, int nth)
{
    if (n < 1 || kind < 0 || kind > 2) return -1;
    const long long blocks = (n + BLK - 1) / BLK;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (long long bk = 0; bk < blocks; bk++) {
        long long i = bk * BLK, e = i + BLK < n ? i + BLK : n;
#if defined(__aarch64__)
        if (kind == 0) for (; i + 4 <= e; i += 4) vst1q_f32(dx + i, vmulq_f32(vld1q_f32(dy + i), vld1q_f32(y + i)));
        else if (kind == 1) for (; i + 4 <= e; i += 4) vst1q_f32(dx + i, vdivq_f32(vld1q_f32(dy + i), vld1q_f32(x + i)));
        else for (; i + 4 <= e; i += 4) vst1q_f32(dx + i, vmulq_f32(vdivq_f32(vld1q_f32(dy + i), vld1q_f32(y + i)), vdupq_n_f32(0.5f)));
#endif
        for (; i < e; i++) dx[i] = kind == 0 ? dy[i] * y[i] : (kind == 1 ? dy[i] / x[i] : dy[i] * 0.5f / y[i]);
    }
    return 0;
}

/* ---------------------------------------------------------------- random numbers (counter-based: same seed and shape = same values)
 * kind 0 uniform [0,1), 1 standard normal (Box-Muller), 2 bernoulli(p) as 0/1 floats */
static inline uint32_t mix32(uint64_t s)
{
    s += 0x9E3779B97F4A7C15ull; s = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9ull; s = (s ^ (s >> 27)) * 0x94D049BB133111EBull; s ^= s >> 31;
    return (uint32_t)(s ^ (s >> 32));
}
#if defined(__aarch64__)
static inline void vsincos(float32x4_t th, float32x4_t *sn, float32x4_t *cs)    /* th in [0, 2pi) */
{
    float32x4_t jf = vrndnq_f32(vmulq_f32(th, vdupq_n_f32(0.63661977236758f)));
    float32x4_t r = vfmsq_f32(th, jf, vdupq_n_f32(1.5707963267949f));
    int32x4_t j = vandq_s32(vcvtq_s32_f32(jf), vdupq_n_s32(3));
    float32x4_t z = vmulq_f32(r, r);
    float32x4_t sp = vdupq_n_f32(-1.9515295891e-4f);
    sp = vfmaq_f32(vdupq_n_f32(8.3321608736e-3f), sp, z); sp = vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), sp, z);
    sp = vfmaq_f32(r, vmulq_f32(vmulq_f32(sp, z), r), vdupq_n_f32(1.f));
    /* cos = 1 - z/2 + z^2 * poly */
    float32x4_t c2 = vdupq_n_f32(2.443315711809948e-5f);
    c2 = vfmaq_f32(vdupq_n_f32(-1.388731625493765e-3f), c2, z); c2 = vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), c2, z);
    float32x4_t cc = vaddq_f32(vfmsq_f32(vdupq_n_f32(1.f), z, vdupq_n_f32(0.5f)), vmulq_f32(vmulq_f32(c2, z), z));
    uint32x4_t odd = vtstq_s32(j, vdupq_n_s32(1));         /* j odd: swap sin/cos */
    float32x4_t s0 = vbslq_f32(odd, cc, sp), c0 = vbslq_f32(odd, sp, cc);
    uint32x4_t sneg = vtstq_s32(j, vdupq_n_s32(2));          /* j in {2,3}: sin negative */
    uint32x4_t cneg = vtstq_s32(vaddq_s32(j, vdupq_n_s32(1)), vdupq_n_s32(2));   /* j in {1,2}: cos negative */
    *sn = vbslq_f32(sneg, vnegq_f32(s0), s0); *cs = vbslq_f32(cneg, vnegq_f32(c0), c0);
}
#endif
int h618_random(float *out, long long n, int kind, float p, uint64_t seed, int nth)
{
    if (n < 1 || kind < 0 || kind > 2) return -1;
    const long long blocks = (n + BLK - 1) / BLK;
    const uint32_t thr = (uint32_t)(p >= 1.f ? 4294967295.0 : (double)p * 4294967296.0);
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (long long bk = 0; bk < blocks; bk++) {
        long long i = bk * BLK, e = i + BLK < n ? i + BLK : n;
        uint32_t st[4];
        for (int l = 0; l < 4; l++) { st[l] = mix32(seed ^ ((uint64_t)bk * 4 + l) * 0xD1B54A32D192ED03ull); if (!st[l]) st[l] = 0x1234567u; }
#if defined(__aarch64__)
        uint32x4_t s = vld1q_u32(st);
#define STEP(v) v = veorq_u32(v, vshlq_n_u32(v, 13)); v = veorq_u32(v, vshrq_n_u32(v, 17)); v = veorq_u32(v, vshlq_n_u32(v, 5))
#define TEMPER(o, v) { uint32x4_t t_ = vmulq_u32(v, vdupq_n_u32(0x2545F491u)); t_ = veorq_u32(t_, vshrq_n_u32(t_, 15)); t_ = vmulq_u32(t_, vdupq_n_u32(0x9E3779B1u)); o = veorq_u32(t_, vshrq_n_u32(t_, 13)); }
        if (kind == 0) for (; i + 4 <= e; i += 4) { STEP(s); uint32x4_t o; TEMPER(o, s); vst1q_f32(out + i, vmulq_f32(vcvtq_f32_u32(vshrq_n_u32(o, 8)), vdupq_n_f32(1.f / 16777216.f))); }
        else if (kind == 2) for (; i + 4 <= e; i += 4) { STEP(s); uint32x4_t o; TEMPER(o, s); vst1q_f32(out + i, vreinterpretq_f32_u32(vandq_u32(vcltq_u32(o, vdupq_n_u32(thr)), vreinterpretq_u32_f32(vdupq_n_f32(1.f))))); }
        else for (; i + 8 <= e; i += 8) {
            uint32x4_t o1, o2; STEP(s); TEMPER(o1, s); STEP(s); TEMPER(o2, s);
            float32x4_t u1 = vmulq_f32(vcvtq_f32_u32(vshrq_n_u32(o1, 8)), vdupq_n_f32(1.f / 16777216.f));
            float32x4_t u2 = vmulq_f32(vcvtq_f32_u32(vshrq_n_u32(o2, 8)), vdupq_n_f32(6.28318530718f / 16777216.f));
            u1 = vmaxq_f32(u1, vdupq_n_f32(1.0e-7f));
            float32x4_t rad = vsqrtq_f32(vmulq_f32(vdupq_n_f32(-2.f), vlog4(u1))), sn, cs; vsincos(u2, &sn, &cs);
            vst1q_f32(out + i, vmulq_f32(rad, cs)); vst1q_f32(out + i + 4, vmulq_f32(rad, sn));
        }
        vst1q_u32(st, s);
#undef STEP
#undef TEMPER
#endif
        for (; i < e; i++) {
            uint32_t v = st[i & 3]; v ^= v << 13; v ^= v >> 17; v ^= v << 5; st[i & 3] = v;
            if (kind == 0) out[i] = (float)(v >> 8) * (1.f / 16777216.f);
            else if (kind == 2) out[i] = v < thr ? 1.f : 0.f;
            else { float u1 = ((float)(v >> 8) + 0.5f) * (1.f / 16777216.f); uint32_t w = mix32(v ^ ((uint64_t)i << 20)); float u2 = (float)(w >> 8) * (1.f / 16777216.f);
                   out[i] = sqrtf(-2.f * logf(u1)) * cosf(6.28318530718f * u2); }
        }
    }
    return 0;
}

/* ---------------------------------------------------------------- transpose of the last two dims: [B, R, C] -> [B, C, R] */
int h618_transpose(const float *x, float *y, int B, int R, int C, int nth)
{
    if (B < 1 || R < 1 || C < 1) return -1;
    const int TB = 32, rb = (R + TB - 1) / TB, cb = (C + TB - 1) / TB;
    #pragma omp parallel for num_threads(nth) schedule(static) collapse(2)
    for (int b = 0; b < B; b++)
        for (int blk = 0; blk < rb * cb; blk++) {
            const int r0 = (blk / cb) * TB, c0 = (blk % cb) * TB, r1 = r0 + TB < R ? r0 + TB : R, c1 = c0 + TB < C ? c0 + TB : C;
            const float *xp = x + (size_t)b * R * C; float *yp = y + (size_t)b * R * C; int r = r0;
#if defined(__aarch64__)
            for (; r + 4 <= r1; r += 4) {
                int c = c0;
                for (; c + 4 <= c1; c += 4) {
                    float32x4_t a0 = vld1q_f32(xp + (size_t)r * C + c), a1 = vld1q_f32(xp + (size_t)(r + 1) * C + c), a2 = vld1q_f32(xp + (size_t)(r + 2) * C + c), a3 = vld1q_f32(xp + (size_t)(r + 3) * C + c);
                    float32x4x2_t t01 = vtrnq_f32(a0, a1), t23 = vtrnq_f32(a2, a3);
                    float32x4_t o0 = vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0])), o1 = vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1]));
                    float32x4_t o2 = vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0])), o3 = vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1]));
                    vst1q_f32(yp + (size_t)c * R + r, o0); vst1q_f32(yp + (size_t)(c + 1) * R + r, o1); vst1q_f32(yp + (size_t)(c + 2) * R + r, o2); vst1q_f32(yp + (size_t)(c + 3) * R + r, o3);
                }
                for (; c < c1; c++) for (int k = 0; k < 4; k++) yp[(size_t)c * R + r + k] = xp[(size_t)(r + k) * C + c];
            }
#endif
            for (; r < r1; r++) for (int c = c0; c < c1; c++) yp[(size_t)c * R + r] = xp[(size_t)r * C + c];
        }
    return 0;
}

/* ---------------------------------------------------------------- pixel shuffle  [N, C*r*r, H, W] <-> [N, C, H*r, W*r] */
int h618_pixel_shuffle(const float *in, float *out, int N, int C, int H, int W, int r, int inverse, int nth)
{
    if (N < 1 || C < 1 || H < 1 || W < 1 || r < 1) return -1;
    #pragma omp parallel for num_threads(nth) schedule(static) collapse(2)
    for (int n = 0; n < N; n++)
        for (int c = 0; c < C; c++)
            for (int h = 0; h < H; h++)
                for (int i = 0; i < r; i++) {
                    /* shuffled layout: plane (n,c) row h*r+i, col w*r+j; packed layout: channel c*r*r + i*r + j, row h, col w */
                    for (int j = 0; j < r; j++) {
                        const size_t pk = (((size_t)n * C * r * r + (size_t)c * r * r + (size_t)i * r + j) * H + h) * W;
                        const size_t sh = (((size_t)n * C + c) * (size_t)H * r + (size_t)h * r + i) * (size_t)W * r;
                        int w = 0;
                        if (!inverse) {
                            for (; w < W; w++) out[sh + (size_t)w * r + j] = in[pk + w];
                        } else {
                            for (; w < W; w++) out[pk + w] = in[sh + (size_t)w * r + j];
                        }
                    }
                }
    return 0;
}

/* ---------------------------------------------------------------- 3x3 box sum / 9 with zero padding, stride 1 (avg_pool2d(k=3,s=1,p=1)); its adjoint is the same operator */
int h618_box3(const float *x, float *y, int planes, int H, int W, int nth)
{
    if (planes < 1 || H < 1 || W < 1) return -1;
    #pragma omp parallel num_threads(nth)
    {
        float *hs = (float *)malloc((size_t)H * W * sizeof(float));
        #pragma omp for schedule(static)
        for (int p = 0; p < planes; p++) {
            if (!hs) continue;
            const float *xp = x + (size_t)p * H * W; float *yp = y + (size_t)p * H * W;
            for (int r = 0; r < H; r++) {                          /* horizontal 3-sum */
                const float *a = xp + (size_t)r * W; float *o = hs + (size_t)r * W; int j = 0;
                o[0] = a[0] + (W > 1 ? a[1] : 0.f);
                j = 1;
#if defined(__aarch64__)
                for (; j + 4 <= W - 1; j += 4) vst1q_f32(o + j, vaddq_f32(vaddq_f32(vld1q_f32(a + j - 1), vld1q_f32(a + j)), vld1q_f32(a + j + 1)));
#endif
                for (; j < W - 1; j++) o[j] = a[j - 1] + a[j] + a[j + 1];
                if (W > 1) o[W - 1] = a[W - 2] + a[W - 1];
            }
            const float k = 1.f / 9.f;
            for (int r = 0; r < H; r++) {
                const float *c = hs + (size_t)r * W, *u = r > 0 ? hs + (size_t)(r - 1) * W : NULL, *d = r + 1 < H ? hs + (size_t)(r + 1) * W : NULL; float *o = yp + (size_t)r * W; int j = 0;
#if defined(__aarch64__)
                const float32x4_t kv = vdupq_n_f32(k), z = vdupq_n_f32(0.f);
                for (; j + 4 <= W; j += 4) {
                    float32x4_t s = vld1q_f32(c + j); if (u) s = vaddq_f32(s, vld1q_f32(u + j)); if (d) s = vaddq_f32(s, vld1q_f32(d + j));
                    vst1q_f32(o + j, vmulq_f32(s, kv)); (void)z;
                }
#endif
                for (; j < W; j++) o[j] = (c[j] + (u ? u[j] : 0.f) + (d ? d[j] : 0.f)) * k;
            }
        }
        free(hs);
    }
    return 0;
}

/* ---------------------------------------------------------------- SwiGLU: y = silu(a) * b */
int h618_swiglu_fwd(const float *a, const float *b, float *y, long long n, int nth)
{
    if (n < 1) return -1;
    const long long blocks = (n + BLK - 1) / BLK;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (long long bk = 0; bk < blocks; bk++) {
        long long i = bk * BLK, e = i + BLK < n ? i + BLK : n;
#if defined(__aarch64__)
        for (; i + 4 <= e; i += 4) { float32x4_t v = vld1q_f32(a + i); vst1q_f32(y + i, vmulq_f32(vmulq_f32(v, vsigm(v)), vld1q_f32(b + i))); }
#endif
        for (; i < e; i++) y[i] = a[i] / (1.f + expf(-a[i])) * b[i];
    }
    return 0;
}
int h618_swiglu_bwd(const float *g, const float *a, const float *b, float *da, float *db, long long n, int nth)
{
    if (n < 1) return -1;
    const long long blocks = (n + BLK - 1) / BLK;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (long long bk = 0; bk < blocks; bk++) {
        long long i = bk * BLK, e = i + BLK < n ? i + BLK : n;
#if defined(__aarch64__)
        for (; i + 4 <= e; i += 4) {
            float32x4_t v = vld1q_f32(a + i), s = vsigm(v), gv = vld1q_f32(g + i), bv = vld1q_f32(b + i);
            vst1q_f32(db + i, vmulq_f32(gv, vmulq_f32(v, s)));
            float32x4_t d = vfmaq_f32(s, vmulq_f32(v, s), vsubq_f32(vdupq_n_f32(1.f), s));   /* s + a s (1-s) */
            vst1q_f32(da + i, vmulq_f32(vmulq_f32(gv, bv), d));
        }
#endif
        for (; i < e; i++) { float s = 1.f / (1.f + expf(-a[i])); db[i] = g[i] * a[i] * s; da[i] = g[i] * b[i] * (s + a[i] * s * (1.f - s)); }
    }
    return 0;
}

/* ---------------------------------------------------------------- RMSNorm over the last dim: y = x * rsqrt(mean(x^2) + eps) * w */
int h618_rmsnorm_fwd(const float *x, const float *w, float *y, float *inv_out, int R, int D, float eps, int nth)
{
    if (R < 1 || D < 1) return -1;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int r = 0; r < R; r++) {
        const float *xp = x + (size_t)r * D; float *yp = y + (size_t)r * D; int i = 0; float s = 0.f;
#if defined(__aarch64__)
        float32x4_t a = vdupq_n_f32(0.f); for (; i + 4 <= D; i += 4) { float32x4_t v = vld1q_f32(xp + i); a = vfmaq_f32(a, v, v); } s = vaddvq_f32(a);
#endif
        for (; i < D; i++) s += xp[i] * xp[i];
        const float inv = 1.f / sqrtf(s / D + eps); inv_out[r] = inv; i = 0;
#if defined(__aarch64__)
        float32x4_t iv = vdupq_n_f32(inv);
        for (; i + 4 <= D; i += 4) vst1q_f32(yp + i, vmulq_f32(vmulq_f32(vld1q_f32(xp + i), iv), vld1q_f32(w + i)));
#endif
        for (; i < D; i++) yp[i] = xp[i] * inv * w[i];
    }
    return 0;
}
int h618_rmsnorm_bwd(const float *g, const float *x, const float *w, const float *inv, float *dx, float *dw, int R, int D, int nth)
{
    if (R < 1 || D < 1) return -1;
    memset(dw, 0, (size_t)D * sizeof(float));
    #pragma omp parallel num_threads(nth)
    {
        float *loc = (float *)calloc((size_t)D, sizeof(float));
        #pragma omp for schedule(static)
        for (int r = 0; r < R; r++) {
            const float *gp = g + (size_t)r * D, *xp = x + (size_t)r * D; float *dp = dx + (size_t)r * D; const float iv = inv[r]; int i = 0; float s = 0.f;
#if defined(__aarch64__)
            float32x4_t a = vdupq_n_f32(0.f);
            for (; i + 4 <= D; i += 4) a = vfmaq_f32(a, vmulq_f32(vld1q_f32(gp + i), vld1q_f32(w + i)), vld1q_f32(xp + i));
            s = vaddvq_f32(a);
#endif
            for (; i < D; i++) s += gp[i] * w[i] * xp[i];
            const float c = s * iv * iv * iv / D; i = 0;
#if defined(__aarch64__)
            float32x4_t cv = vdupq_n_f32(c), ivv = vdupq_n_f32(iv);
            for (; i + 4 <= D; i += 4) {
                float32x4_t xv = vld1q_f32(xp + i), gv = vld1q_f32(gp + i);
                vst1q_f32(dp + i, vfmsq_f32(vmulq_f32(vmulq_f32(gv, vld1q_f32(w + i)), ivv), xv, cv));
                if (loc) vst1q_f32(loc + i, vfmaq_f32(vld1q_f32(loc + i), gv, vmulq_f32(xv, ivv)));
            }
#endif
            for (; i < D; i++) { dp[i] = gp[i] * w[i] * iv - xp[i] * c; if (loc) loc[i] += gp[i] * xp[i] * iv; }
        }
        #pragma omp critical
        { if (loc) for (int i = 0; i < D; i++) dw[i] += loc[i]; }
        free(loc);
    }
    return 0;
}

/* ---------------------------------------------------------------- masked_fill: y = mask[i % period] ? v : x */
int h618_masked_fill(const float *x, const uint8_t *mask, long long period, float v, float *y, long long n, int nth)
{
    if (n < 1 || period < 1) return -1;
    const long long blocks = (n + BLK - 1) / BLK;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (long long bk = 0; bk < blocks; bk++) {
        long long i = bk * BLK, e = i + BLK < n ? i + BLK : n;
        for (; i < e; i++) y[i] = mask[period == n ? i : i % period] ? v : x[i];
    }
    return 0;
}

/* ---------------------------------------------------------------- cosine similarity over the last dim (rows of a and b, eps like torch: each norm clamped at eps) */
int h618_cosine_fwd(const float *a, const float *b, float *out, float *na_out, float *nb_out, int R, int D, float eps, int nth)
{
    if (R < 1 || D < 1) return -1;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int r = 0; r < R; r++) {
        const float *ap = a + (size_t)r * D, *bp = b + (size_t)r * D; int i = 0; float d = 0, sa = 0, sb = 0;
#if defined(__aarch64__)
        float32x4_t d4 = vdupq_n_f32(0), a4 = vdupq_n_f32(0), b4 = vdupq_n_f32(0);
        for (; i + 4 <= D; i += 4) { float32x4_t u = vld1q_f32(ap + i), w = vld1q_f32(bp + i); d4 = vfmaq_f32(d4, u, w); a4 = vfmaq_f32(a4, u, u); b4 = vfmaq_f32(b4, w, w); }
        d = vaddvq_f32(d4); sa = vaddvq_f32(a4); sb = vaddvq_f32(b4);
#endif
        for (; i < D; i++) { d += ap[i] * bp[i]; sa += ap[i] * ap[i]; sb += bp[i] * bp[i]; }
        float na = sqrtf(sa), nb = sqrtf(sb); if (na < eps) na = eps; if (nb < eps) nb = eps;
        na_out[r] = na; nb_out[r] = nb; out[r] = d / (na * nb);
    }
    return 0;
}
/* d cos / da = b/(na nb) - cos * a / na^2   (zero second term when the norm was clamped) */
int h618_cosine_bwd(const float *g, const float *a, const float *b, const float *cosv, const float *na, const float *nb, float eps, float *da, float *db, int R, int D, int nth)
{
    if (R < 1 || D < 1) return -1;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int r = 0; r < R; r++) {
        const float *ap = a + (size_t)r * D, *bp = b + (size_t)r * D; float *dap = da + (size_t)r * D, *dbp = db + (size_t)r * D;
        const float gr = g[r], ia = 1.f / na[r], ib = 1.f / nb[r];
        float sa = 0, sb = 0; for (int i = 0; i < D; i++) { sa += ap[i] * ap[i]; sb += bp[i] * bp[i]; }
        const float ca = sqrtf(sa) < eps ? 0.f : cosv[r] * ia * ia, cb = sqrtf(sb) < eps ? 0.f : cosv[r] * ib * ib;
        const float k = gr * ia * ib, ka = gr * ca, kb = gr * cb; int i = 0;
#if defined(__aarch64__)
        float32x4_t kv = vdupq_n_f32(k), kav = vdupq_n_f32(ka), kbv = vdupq_n_f32(kb);
        for (; i + 4 <= D; i += 4) {
            float32x4_t u = vld1q_f32(ap + i), w = vld1q_f32(bp + i);
            vst1q_f32(dap + i, vfmsq_f32(vmulq_f32(w, kv), u, kav)); vst1q_f32(dbp + i, vfmsq_f32(vmulq_f32(u, kv), w, kbv));
        }
#endif
        for (; i < D; i++) { dap[i] = bp[i] * k - ap[i] * ka; dbp[i] = ap[i] * k - bp[i] * kb; }
    }
    return 0;
}

/* ---------------------------------------------------------------- row sort (last dim): values and int64 indices; ascending or descending; NaN sorts as the largest */
static inline uint32_t skey(float f) { uint32_t u; memcpy(&u, &f, 4); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
typedef struct { uint32_t k; uint32_t i; } kv_t;
static void msort(kv_t *a, kv_t *t, int n)
{
    if (n <= 16) { for (int i = 1; i < n; i++) { kv_t v = a[i]; int j = i - 1; while (j >= 0 && a[j].k > v.k) { a[j + 1] = a[j]; j--; } a[j + 1] = v; } return; }
    const int h = n / 2; msort(a, t, h); msort(a + h, t, n - h);
    int i = 0, j = h, o = 0;
    while (i < h && j < n) t[o++] = (a[j].k < a[i].k) ? a[j++] : a[i++];
    while (i < h) t[o++] = a[i++];
    while (j < n) t[o++] = a[j++];
    memcpy(a, t, (size_t)n * sizeof(kv_t));
}
int h618_sort_rows(const float *x, float *vals, int64_t *idx, int R, int D, int descending, int nth)
{
    if (R < 1 || D < 1) return -1;
    #pragma omp parallel num_threads(nth)
    {
        kv_t *a = (kv_t *)malloc((size_t)D * 2 * sizeof(kv_t)), *t = a ? a + D : NULL;
        #pragma omp for schedule(static)
        for (int r = 0; r < R; r++) {
            if (!a) continue;
            const float *xp = x + (size_t)r * D;
            for (int i = 0; i < D; i++) { uint32_t k = skey(xp[i]); if ((xp[i] != xp[i])) k = 0xFFFFFFFFu; a[i].k = descending ? ~k : k; a[i].i = (uint32_t)i; }
            msort(a, t, D);
            for (int i = 0; i < D; i++) { vals[(size_t)r * D + i] = xp[a[i].i]; idx[(size_t)r * D + i] = a[i].i; }
        }
        free(a);
    }
    return 0;
}

/* ---------------------------------------------------------------- gather / scatter-add along the last dim: out[r, j] = src[r, idx[r, j]] */
int h618_gather_last(const float *src, const int64_t *idx, float *out, long long R, int D, int J, int nth)
{
    if (R < 1 || D < 1 || J < 1) return -1;
    for (long long i = 0; i < R * J; i++) if (idx[i] < 0 || idx[i] >= D) return -3;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (long long r = 0; r < R; r++) { const float *s = src + (size_t)r * D; const int64_t *ix = idx + (size_t)r * J; float *o = out + (size_t)r * J; for (int j = 0; j < J; j++) o[j] = s[ix[j]]; }
    return 0;
}
int h618_scatter_add_last(const float *g, const int64_t *idx, float *dst, long long R, int D, int J, int nth)
{
    if (R < 1 || D < 1 || J < 1) return -1;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (long long r = 0; r < R; r++) {
        float *d = dst + (size_t)r * D; memset(d, 0, (size_t)D * sizeof(float)); const int64_t *ix = idx + (size_t)r * J; const float *gp = g + (size_t)r * J;
        for (int j = 0; j < J; j++) d[ix[j]] += gp[j];
    }
    return 0;
}

/* ---------------------------------------------------------------- bilinear resize to any size (align_corners = False), the way F.interpolate computes it from size= */
static void lerp_tab(int in, int out, int *i0, int *i1, float *l1)
{
    const float scale = (float)in / (float)out;
    for (int o = 0; o < out; o++) {
        float s = ((float)o + 0.5f) * scale - 0.5f; if (s < 0.f) s = 0.f;
        int a = (int)s; if (a > in - 1) a = in - 1; int b = a + 1 < in ? a + 1 : in - 1;
        i0[o] = a; i1[o] = b; l1[o] = s - (float)a;
    }
}
int h618_resize_bilinear_fwd(const float *x, float *y, int planes, int H, int W, int OH, int OW, int nth)
{
    if (planes < 1 || H < 1 || W < 1 || OH < 1 || OW < 1) return -1;
    int *tb = (int *)malloc(sizeof(int) * (2 * OH + 2 * OW)); float *tl = (float *)malloc(sizeof(float) * (OH + OW));
    if (!tb || !tl) { free(tb); free(tl); return -2; }
    int *yi0 = tb, *yi1 = tb + OH, *xi0 = tb + 2 * OH, *xi1 = tb + 2 * OH + OW; float *yl = tl, *xl = tl + OH;
    lerp_tab(H, OH, yi0, yi1, yl); lerp_tab(W, OW, xi0, xi1, xl);
    #pragma omp parallel for num_threads(nth) schedule(static) collapse(2)
    for (int p = 0; p < planes; p++)
        for (int oy = 0; oy < OH; oy++) {
            const float *r0 = x + ((size_t)p * H + yi0[oy]) * W, *r1 = x + ((size_t)p * H + yi1[oy]) * W; float *o = y + ((size_t)p * OH + oy) * OW; const float ly = yl[oy];
            for (int ox = 0; ox < OW; ox++) {
                const float lx = xl[ox], t0 = r0[xi0[ox]] + (r0[xi1[ox]] - r0[xi0[ox]]) * lx, t1 = r1[xi0[ox]] + (r1[xi1[ox]] - r1[xi0[ox]]) * lx;
                o[ox] = t0 + (t1 - t0) * ly;
            }
        }
    free(tb); free(tl);
    return 0;
}
int h618_resize_bilinear_bwd(const float *dy, float *dx, int planes, int H, int W, int OH, int OW, int nth)
{
    if (planes < 1 || H < 1 || W < 1 || OH < 1 || OW < 1) return -1;
    int *tb = (int *)malloc(sizeof(int) * (2 * OH + 2 * OW)); float *tl = (float *)malloc(sizeof(float) * (OH + OW));
    if (!tb || !tl) { free(tb); free(tl); return -2; }
    int *yi0 = tb, *yi1 = tb + OH, *xi0 = tb + 2 * OH, *xi1 = tb + 2 * OH + OW; float *yl = tl, *xl = tl + OH;
    lerp_tab(H, OH, yi0, yi1, yl); lerp_tab(W, OW, xi0, xi1, xl);
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int p = 0; p < planes; p++) {
        float *d = dx + (size_t)p * H * W; memset(d, 0, (size_t)H * W * sizeof(float));
        for (int oy = 0; oy < OH; oy++) {
            float *d0 = d + (size_t)yi0[oy] * W, *d1 = d + (size_t)yi1[oy] * W; const float ly = yl[oy]; const float *g = dy + ((size_t)p * OH + oy) * OW;
            for (int ox = 0; ox < OW; ox++) {
                const float lx = xl[ox], gv = g[ox], a = gv * (1.f - ly), b = gv * ly;
                d0[xi0[ox]] += a * (1.f - lx); d0[xi1[ox]] += a * lx; d1[xi0[ox]] += b * (1.f - lx); d1[xi1[ox]] += b * lx;
            }
        }
    }
    free(tb); free(tl);
    return 0;
}
