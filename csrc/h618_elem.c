/* Hand-written NEON kernels for the many small PyTorch ops that run far below memory bandwidth on a Cortex-A53:
 * activations (sigmoid, tanh, leaky-relu, elu, hardswish, mish, softplus), softmax / log-softmax, dropout,
 * losses (mse, l1, smooth-l1, bce-with-logits), avg/max pooling, nearest/bilinear x2 upsampling,
 * uint8 -> float normalisation, batch-norm over [N, C], embedding, variance, AdamW / SGD steps, gradient-norm.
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

/* ------------------------------------------------------------------ vector math (aarch64) */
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
/* log(x) for x > 0 normal floats (cephes logf), rel error ~1e-7 */
static inline float32x4_t vlog4(float32x4_t x)
{
    int32x4_t xi = vreinterpretq_s32_f32(x);
    int32x4_t ei = vsubq_s32(vshrq_n_s32(xi, 23), vdupq_n_s32(126));
    float32x4_t m = vreinterpretq_f32_s32(vorrq_s32(vandq_s32(xi, vdupq_n_s32(0x007FFFFF)), vdupq_n_s32(0x3F000000)));   /* [0.5, 1) */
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
static inline float32x4_t vrecip(float32x4_t x) { return vdivq_f32(vdupq_n_f32(1.f), x); }
static inline float32x4_t vsigm(float32x4_t x) { return vrecip(vaddq_f32(vdupq_n_f32(1.f), vexp4(vnegq_f32(x)))); }
static inline float32x4_t vtanh(float32x4_t x)
{
    float32x4_t e = vexp4(vmulq_f32(x, vdupq_n_f32(2.f)));
    return vsubq_f32(vdupq_n_f32(1.f), vmulq_f32(vdupq_n_f32(2.f), vrecip(vaddq_f32(e, vdupq_n_f32(1.f)))));
}
/* log(1 + e) for e in [0, inf) */
static inline float32x4_t vlog1p_pos(float32x4_t e)
{
    float32x4_t big = vlog4(vaddq_f32(vdupq_n_f32(1.f), e));
    float32x4_t sm = vsubq_f32(e, vmulq_f32(vmulq_f32(e, e), vdupq_n_f32(0.5f)));
    sm = vfmaq_f32(sm, vmulq_f32(vmulq_f32(e, e), e), vdupq_n_f32(1.f / 3.f));
    return vbslq_f32(vcltq_f32(e, vdupq_n_f32(1e-3f)), sm, big);
}
static inline float32x4_t vsoftplus(float32x4_t x)
{   /* x > 20 -> x */
    float32x4_t e = vexp4(vminq_f32(x, vdupq_n_f32(20.f)));
    return vbslq_f32(vcgtq_f32(x, vdupq_n_f32(20.f)), x, vlog1p_pos(e));
}
#endif

static inline float sc_sigm(float x) { return 1.f / (1.f + expf(-x)); }
static inline float sc_softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }
static inline float sc_mish_t(float x) { float e = expf(x > 20.f ? 20.f : x), n = e * (e + 2.f); return n / (n + 2.f); }

/* ------------------------------------------------------------------ activations
 * kind: 0 sigmoid, 1 tanh, 2 leaky_relu(a), 3 elu(a), 4 hardswish, 5 mish, 6 softplus */
static float act_f(float x, int k, float a)
{
    switch (k) {
    case 0: return sc_sigm(x);
    case 1: return tanhf(x);
    case 2: return x > 0.f ? x : a * x;
    case 3: return x > 0.f ? x : a * expm1f(x);
    case 4: { float t = x + 3.f; t = t < 0.f ? 0.f : (t > 6.f ? 6.f : t); return x * t / 6.f; }
    case 5: return x * sc_mish_t(x);
    default: return sc_softplus(x);
    }
}
static float act_g(float x, int k, float a)
{
    switch (k) {
    case 0: { float s = sc_sigm(x); return s * (1.f - s); }
    case 1: { float t = tanhf(x); return 1.f - t * t; }
    case 2: return x > 0.f ? 1.f : a;
    case 3: return x > 0.f ? 1.f : a * expf(x);
    case 4: return x < -3.f ? 0.f : (x <= 3.f ? (2.f * x + 3.f) / 6.f : 1.f);
    case 5: { float t = sc_mish_t(x), s = sc_sigm(x); return t + x * (1.f - t * t) * s; }
    default: return sc_sigm(x);
    }
}

int h618_act_fwd(const float *x, float *y, long long n, int kind, float a, int nth)
{
    if (n < 1 || kind < 0 || kind > 6) return -1;
    const long long blocks = (n + BLK - 1) / BLK;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (long long bk = 0; bk < blocks; bk++) {
        long long i = bk * BLK, e = i + BLK < n ? i + BLK : n;
#if defined(__aarch64__)
        const float32x4_t zero = vdupq_n_f32(0.f), one = vdupq_n_f32(1.f), av = vdupq_n_f32(a);
#define VL(EXPR) for (; i + 4 <= e; i += 4) { float32x4_t v = vld1q_f32(x + i); vst1q_f32(y + i, EXPR); } break
        switch (kind) {
        case 0: VL(vsigm(v));
        case 1: VL(vtanh(v));
        case 2: VL(vbslq_f32(vcgtq_f32(v, zero), v, vmulq_f32(av, v)));
        case 3: VL(vbslq_f32(vcgtq_f32(v, zero), v, vmulq_f32(av, vsubq_f32(vexp4(vminq_f32(v, zero)), one))));
        case 4: VL(vmulq_f32(vmulq_f32(v, vminq_f32(vmaxq_f32(vaddq_f32(v, vdupq_n_f32(3.f)), zero), vdupq_n_f32(6.f))), vdupq_n_f32(1.f / 6.f)));
        case 5: { for (; i + 4 <= e; i += 4) {
                    float32x4_t v = vld1q_f32(x + i), ex = vexp4(vminq_f32(v, vdupq_n_f32(20.f)));
                    float32x4_t nn = vmulq_f32(ex, vaddq_f32(ex, vdupq_n_f32(2.f)));
                    vst1q_f32(y + i, vmulq_f32(v, vdivq_f32(nn, vaddq_f32(nn, vdupq_n_f32(2.f))))); } break; }
        default: VL(vsoftplus(v));
        }
#undef VL
#endif
        for (; i < e; i++) y[i] = act_f(x[i], kind, a);
    }
    return 0;
}

int h618_act_bwd(const float *dy, const float *x, float *dx, long long n, int kind, float a, int nth)
{
    if (n < 1 || kind < 0 || kind > 6) return -1;
    const long long blocks = (n + BLK - 1) / BLK;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (long long bk = 0; bk < blocks; bk++) {
        long long i = bk * BLK, e = i + BLK < n ? i + BLK : n;
#if defined(__aarch64__)
        const float32x4_t zero = vdupq_n_f32(0.f), one = vdupq_n_f32(1.f), av = vdupq_n_f32(a);
#define VL(EXPR) for (; i + 4 <= e; i += 4) { float32x4_t v = vld1q_f32(x + i), g = vld1q_f32(dy + i); vst1q_f32(dx + i, vmulq_f32(g, EXPR)); } break
        switch (kind) {
        case 0: { for (; i + 4 <= e; i += 4) { float32x4_t s = vsigm(vld1q_f32(x + i)); vst1q_f32(dx + i, vmulq_f32(vld1q_f32(dy + i), vmulq_f32(s, vsubq_f32(one, s)))); } break; }
        case 1: { for (; i + 4 <= e; i += 4) { float32x4_t t = vtanh(vld1q_f32(x + i)); vst1q_f32(dx + i, vmulq_f32(vld1q_f32(dy + i), vsubq_f32(one, vmulq_f32(t, t)))); } break; }
        case 2: VL(vbslq_f32(vcgtq_f32(v, zero), one, av));
        case 3: VL(vbslq_f32(vcgtq_f32(v, zero), one, vmulq_f32(av, vexp4(vminq_f32(v, zero)))));
        case 4: VL(vbslq_f32(vcltq_f32(v, vdupq_n_f32(-3.f)), zero,
                    vbslq_f32(vcleq_f32(v, vdupq_n_f32(3.f)), vmulq_f32(vfmaq_f32(vdupq_n_f32(3.f), v, vdupq_n_f32(2.f)), vdupq_n_f32(1.f / 6.f)), one)));
        case 5: { for (; i + 4 <= e; i += 4) {
                    float32x4_t v = vld1q_f32(x + i), ex = vexp4(vminq_f32(v, vdupq_n_f32(20.f)));
                    float32x4_t nn = vmulq_f32(ex, vaddq_f32(ex, vdupq_n_f32(2.f))), t = vdivq_f32(nn, vaddq_f32(nn, vdupq_n_f32(2.f)));
                    float32x4_t gr = vfmaq_f32(t, vmulq_f32(v, vsubq_f32(one, vmulq_f32(t, t))), vsigm(v));
                    vst1q_f32(dx + i, vmulq_f32(vld1q_f32(dy + i), gr)); } break; }
        default: VL(vsigm(v));
        }
#undef VL
#endif
        for (; i < e; i++) dx[i] = dy[i] * act_g(x[i], kind, a);
    }
    return 0;
}

/* ------------------------------------------------------------------ softmax / log-softmax over the last dim */
static void softmax_row(const float *z, float *y, int D, int log_out)
{
    int i = 0; float mx = z[0];
#if defined(__aarch64__)
    if (D >= 4) { float32x4_t mv = vld1q_f32(z); for (i = 4; i + 4 <= D; i += 4) mv = vmaxq_f32(mv, vld1q_f32(z + i)); mx = vmaxvq_f32(mv); }
    else i = 0;
#endif
    for (; i < D; i++) if (z[i] > mx) mx = z[i];
    double sum = 0.0; i = 0;
#if defined(__aarch64__)
    float32x4_t mxv = vdupq_n_f32(mx);
    while (i + 4 <= D) {
        const int stop = (i + 256 <= D) ? i + 256 : D - (D - i) % 4;
        float32x4_t sv = vdupq_n_f32(0.f);
        for (; i + 4 <= stop; i += 4) { float32x4_t ex = vexp4(vsubq_f32(vld1q_f32(z + i), mxv)); if (!log_out) vst1q_f32(y + i, ex); sv = vaddq_f32(sv, ex); }
        sum += vaddvq_f32(sv);
    }
#endif
    for (; i < D; i++) { float e = expf(z[i] - mx); if (!log_out) y[i] = e; sum += e; }
    if (log_out) {
        const float off = mx + (float)log(sum); i = 0;
#if defined(__aarch64__)
        float32x4_t ov = vdupq_n_f32(off);
        for (; i + 4 <= D; i += 4) vst1q_f32(y + i, vsubq_f32(vld1q_f32(z + i), ov));
#endif
        for (; i < D; i++) y[i] = z[i] - off;
    } else {
        const float inv = (float)(1.0 / sum); i = 0;
#if defined(__aarch64__)
        float32x4_t iv = vdupq_n_f32(inv);
        for (; i + 4 <= D; i += 4) vst1q_f32(y + i, vmulq_f32(vld1q_f32(y + i), iv));
#endif
        for (; i < D; i++) y[i] *= inv;
    }
}
int h618_softmax_fwd(const float *x, float *y, int R, int D, int log_out, int nth)
{
    if (R < 1 || D < 1) return -1;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int r = 0; r < R; r++) softmax_row(x + (size_t)r * D, y + (size_t)r * D, D, log_out);
    return 0;
}
/* softmax: dx = y * (dy - sum(dy*y));  log-softmax: dx = dy - exp(y) * sum(dy) */
int h618_softmax_bwd(const float *dy, const float *y, float *dx, int R, int D, int log_out, int nth)
{
    if (R < 1 || D < 1) return -1;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int r = 0; r < R; r++) {
        const float *g = dy + (size_t)r * D, *yp = y + (size_t)r * D; float *d = dx + (size_t)r * D;
        int i = 0; float s = 0.f;
#if defined(__aarch64__)
        float32x4_t a = vdupq_n_f32(0.f);
        if (log_out) for (; i + 4 <= D; i += 4) a = vaddq_f32(a, vld1q_f32(g + i));
        else         for (; i + 4 <= D; i += 4) a = vfmaq_f32(a, vld1q_f32(g + i), vld1q_f32(yp + i));
        s = vaddvq_f32(a);
#endif
        for (; i < D; i++) s += log_out ? g[i] : g[i] * yp[i];
        i = 0;
#if defined(__aarch64__)
        float32x4_t sv = vdupq_n_f32(s);
        if (log_out) for (; i + 4 <= D; i += 4) vst1q_f32(d + i, vfmsq_f32(vld1q_f32(g + i), vexp4(vld1q_f32(yp + i)), sv));
        else         for (; i + 4 <= D; i += 4) vst1q_f32(d + i, vmulq_f32(vld1q_f32(yp + i), vsubq_f32(vld1q_f32(g + i), sv)));
#endif
        for (; i < D; i++) d[i] = log_out ? g[i] - expf(yp[i]) * s : yp[i] * (g[i] - s);
    }
    return 0;
}

/* ------------------------------------------------------------------ dropout: counter-based, so the mask can be regenerated in backward */
static inline uint32_t mix32(uint64_t s)
{
    s += 0x9E3779B97F4A7C15ull; s = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9ull; s = (s ^ (s >> 27)) * 0x94D049BB133111EBull; return (uint32_t)((s ^ (s >> 31)) >> 16 ^ (s ^ (s >> 31)));
}
/* out = in * mask / (1-p) (mask 1 with probability 1-p); the same call with the same seed gives the same mask */
int h618_dropout(const float *in, float *out, long long n, float p, uint64_t seed, int nth)
{
    if (n < 1 || !(p >= 0.f && p < 1.f)) return -1;
    const uint32_t thresh = (uint32_t)((double)(1.0 - p) * 4294967296.0 > 4294967295.0 ? 4294967295.0 : (double)(1.0 - p) * 4294967296.0);
    const float scale = 1.f / (1.f - p);
    const long long blocks = (n + BLK - 1) / BLK;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (long long bk = 0; bk < blocks; bk++) {
        long long i = bk * BLK, e = i + BLK < n ? i + BLK : n;
        uint32_t st[4];
        for (int l = 0; l < 4; l++) { st[l] = mix32(seed ^ ((uint64_t)bk << 3) ^ (uint64_t)l * 0x51ED270B); if (!st[l]) st[l] = 0x1234567u; }
#if defined(__aarch64__)
        uint32x4_t s = vld1q_u32(st); const uint32x4_t th = vdupq_n_u32(thresh); const float32x4_t sc = vdupq_n_f32(scale);
        for (; i + 4 <= e; i += 4) {
            s = veorq_u32(s, vshlq_n_u32(s, 13)); s = veorq_u32(s, vshrq_n_u32(s, 17)); s = veorq_u32(s, vshlq_n_u32(s, 5));
            uint32x4_t keep = vcltq_u32(s, th);
            float32x4_t v = vmulq_f32(vld1q_f32(in + i), sc);
            vst1q_f32(out + i, vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(v), keep)));
        }
        vst1q_u32(st, s);
#endif
        for (; i < e; i++) {
            uint32_t v = st[i & 3]; v ^= v << 13; v ^= v >> 17; v ^= v << 5; st[i & 3] = v;
            out[i] = v < thresh ? in[i] * scale : 0.f;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ losses (mean reduction), loss and gradient in one pass
 * kind: 0 mse, 1 l1, 2 bce-with-logits, 3 smooth-l1 (beta 1) */
int h618_loss(const float *x, const float *t, float *grad, double *loss, long long n, int kind, int nth)
{
    if (n < 1 || kind < 0 || kind > 3) return -1;
    const long long blocks = (n + BLK - 1) / BLK; double *part = (double *)calloc((size_t)blocks, sizeof(double));
    if (!part) return -2;
    const float inv = 1.f / (float)n;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (long long bk = 0; bk < blocks; bk++) {
        long long i = bk * BLK, e = i + BLK < n ? i + BLK : n; float acc = 0.f;
#if defined(__aarch64__)
        const float32x4_t invv = vdupq_n_f32(inv), zero = vdupq_n_f32(0.f), one = vdupq_n_f32(1.f);
        float32x4_t av = vdupq_n_f32(0.f);
        for (; i + 4 <= e; i += 4) {
            float32x4_t xv = vld1q_f32(x + i), tv = vld1q_f32(t + i), d = vsubq_f32(xv, tv), g, l;
            if (kind == 0) { l = vmulq_f32(d, d); g = vmulq_f32(vaddq_f32(d, d), invv); }
            else if (kind == 1) { l = vabsq_f32(d); g = vmulq_f32(vbslq_f32(vcgtq_f32(d, zero), one, vbslq_f32(vcltq_f32(d, zero), vnegq_f32(one), zero)), invv); }
            else if (kind == 2) {
                float32x4_t ax = vabsq_f32(xv), ex = vexp4(vnegq_f32(ax));
                l = vaddq_f32(vsubq_f32(vmaxq_f32(xv, zero), vmulq_f32(xv, tv)), vlog1p_pos(ex));
                float32x4_t sg = vbslq_f32(vcgeq_f32(xv, zero), vrecip(vaddq_f32(one, ex)), vdivq_f32(ex, vaddq_f32(one, ex)));
                g = vmulq_f32(vsubq_f32(sg, tv), invv);
            } else {
                float32x4_t ad = vabsq_f32(d); uint32x4_t sm = vcltq_f32(ad, one);
                l = vbslq_f32(sm, vmulq_f32(vmulq_f32(d, d), vdupq_n_f32(0.5f)), vsubq_f32(ad, vdupq_n_f32(0.5f)));
                g = vmulq_f32(vbslq_f32(sm, d, vbslq_f32(vcgtq_f32(d, zero), one, vnegq_f32(one))), invv);
            }
            av = vaddq_f32(av, l); vst1q_f32(grad + i, g);
        }
        acc = vaddvq_f32(av);
#endif
        for (; i < e; i++) {
            float d = x[i] - t[i], l, g;
            if (kind == 0) { l = d * d; g = 2.f * d * inv; }
            else if (kind == 1) { l = fabsf(d); g = (d > 0.f ? 1.f : (d < 0.f ? -1.f : 0.f)) * inv; }
            else if (kind == 2) { float ex = expf(-fabsf(x[i])); l = (x[i] > 0.f ? x[i] : 0.f) - x[i] * t[i] + log1pf(ex); g = ((x[i] >= 0.f ? 1.f / (1.f + ex) : ex / (1.f + ex)) - t[i]) * inv; }
            else { float ad = fabsf(d); l = ad < 1.f ? 0.5f * d * d : ad - 0.5f; g = (ad < 1.f ? d : (d > 0.f ? 1.f : -1.f)) * inv; }
            acc += l; grad[i] = g;
        }
        part[bk] = acc;
    }
    double tot = 0; for (long long b = 0; b < blocks; b++) tot += part[b];
    *loss = tot / (double)n; free(part);
    return 0;
}

/* ------------------------------------------------------------------ pooling */
int h618_avgpool2_fwd(const float *x, float *y, int planes, int H, int W, int nth)
{
    const int OH = H / 2, OW = W / 2; if (planes < 1 || OH < 1 || OW < 1) return -1;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int p = 0; p < planes; p++)
        for (int oy = 0; oy < OH; oy++) {
            const float *r0 = x + ((size_t)p * H + 2 * oy) * W, *r1 = r0 + W; float *o = y + ((size_t)p * OH + oy) * OW; int j = 0;
#if defined(__aarch64__)
            for (; j + 4 <= OW; j += 4) {
                float32x4x2_t a = vld2q_f32(r0 + 2 * j), b = vld2q_f32(r1 + 2 * j);
                vst1q_f32(o + j, vmulq_f32(vaddq_f32(vaddq_f32(a.val[0], a.val[1]), vaddq_f32(b.val[0], b.val[1])), vdupq_n_f32(0.25f)));
            }
#endif
            for (; j < OW; j++) o[j] = 0.25f * (r0[2 * j] + r0[2 * j + 1] + r1[2 * j] + r1[2 * j + 1]);
        }
    return 0;
}
int h618_avgpool2_bwd(const float *dy, float *dx, int planes, int H, int W, int nth)
{
    const int OH = H / 2, OW = W / 2; if (planes < 1 || OH < 1 || OW < 1) return -1;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int p = 0; p < planes; p++) {
        float *d = dx + (size_t)p * H * W; if (H % 2 || W % 2) memset(d, 0, (size_t)H * W * sizeof(float));
        for (int oy = 0; oy < OH; oy++) {
            const float *g = dy + ((size_t)p * OH + oy) * OW; float *r0 = d + (size_t)2 * oy * W, *r1 = r0 + W; int j = 0;
#if defined(__aarch64__)
            for (; j + 4 <= OW; j += 4) {
                float32x4_t v = vmulq_f32(vld1q_f32(g + j), vdupq_n_f32(0.25f)); float32x4x2_t o; o.val[0] = v; o.val[1] = v;
                vst2q_f32(r0 + 2 * j, o); vst2q_f32(r1 + 2 * j, o);
            }
#endif
            for (; j < OW; j++) { float v = 0.25f * g[j]; r0[2 * j] = r0[2 * j + 1] = r1[2 * j] = r1[2 * j + 1] = v; }
        }
    }
    return 0;
}
/* generic max-pool, no dilation, floor mode. idx = flat index into the input plane (int32), first max wins, NaN propagates */
int h618_maxpool_fwd(const float *x, float *y, int32_t *idx, int planes, int H, int W, int K, int S, int P, int OH, int OW, int nth)
{
    if (planes < 1 || OH < 1 || OW < 1 || K < 1 || S < 1) return -1;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int p = 0; p < planes; p++) {
        const float *xp = x + (size_t)p * H * W;
        for (int oy = 0; oy < OH; oy++) {
            const int y0 = oy * S - P, y1 = y0 + K < H ? y0 + K : H, ys = y0 < 0 ? 0 : y0;
            for (int ox = 0; ox < OW; ox++) {
                const int x0 = ox * S - P, x1 = x0 + K < W ? x0 + K : W, xs = x0 < 0 ? 0 : x0;
                float m = -INFINITY; int mi = ys * W + xs;
                for (int yy = ys; yy < y1; yy++) {
                    const float *row = xp + (size_t)yy * W;
                    for (int xx = xs; xx < x1; xx++) { float v = row[xx]; if (v > m || v != v) { m = v; mi = yy * W + xx; } }
                }
                y[((size_t)p * OH + oy) * OW + ox] = m; idx[((size_t)p * OH + oy) * OW + ox] = mi;
            }
        }
    }
    return 0;
}
int h618_maxpool_bwd(const float *dy, const int32_t *idx, float *dx, int planes, int H, int W, int OH, int OW, int nth)
{
    if (planes < 1) return -1;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int p = 0; p < planes; p++) {
        float *d = dx + (size_t)p * H * W; memset(d, 0, (size_t)H * W * sizeof(float));
        const float *g = dy + (size_t)p * OH * OW; const int32_t *ix = idx + (size_t)p * OH * OW;
        for (int i = 0; i < OH * OW; i++) d[ix[i]] += g[i];
    }
    return 0;
}

/* ------------------------------------------------------------------ upsampling x2 */
int h618_up_nearest2_fwd(const float *x, float *y, int planes, int H, int W, int nth)
{
    if (planes < 1) return -1;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int p = 0; p < planes; p++)
        for (int iy = 0; iy < H; iy++) {
            const float *r = x + ((size_t)p * H + iy) * W; float *o0 = y + ((size_t)p * 2 * H + 2 * iy) * 2 * W, *o1 = o0 + 2 * W; int j = 0;
#if defined(__aarch64__)
            for (; j + 4 <= W; j += 4) { float32x4x2_t o; o.val[0] = o.val[1] = vld1q_f32(r + j); vst2q_f32(o0 + 2 * j, o); vst2q_f32(o1 + 2 * j, o); }
#endif
            for (; j < W; j++) o0[2 * j] = o0[2 * j + 1] = o1[2 * j] = o1[2 * j + 1] = r[j];
        }
    return 0;
}
int h618_up_nearest2_bwd(const float *dy, float *dx, int planes, int H, int W, int nth)
{
    if (planes < 1) return -1;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int p = 0; p < planes; p++)
        for (int iy = 0; iy < H; iy++) {
            const float *g0 = dy + ((size_t)p * 2 * H + 2 * iy) * 2 * W, *g1 = g0 + 2 * W; float *o = dx + ((size_t)p * H + iy) * W; int j = 0;
#if defined(__aarch64__)
            for (; j + 4 <= W; j += 4) {
                float32x4x2_t a = vld2q_f32(g0 + 2 * j), b = vld2q_f32(g1 + 2 * j);
                vst1q_f32(o + j, vaddq_f32(vaddq_f32(a.val[0], a.val[1]), vaddq_f32(b.val[0], b.val[1])));
            }
#endif
            for (; j < W; j++) o[j] = g0[2 * j] + g0[2 * j + 1] + g1[2 * j] + g1[2 * j + 1];
        }
    return 0;
}
/* bilinear x2, align_corners = False:  out[2i] = .25 x[max(i-1,0)] + .75 x[i],  out[2i+1] = .75 x[i] + .25 x[min(i+1,n-1)] */
static void bil_row(const float *x, float *o, int W)
{
    for (int i = 0; i < W; i++) {
        const float l = x[i > 0 ? i - 1 : 0], c = x[i], r = x[i + 1 < W ? i + 1 : W - 1];
        o[2 * i] = 0.25f * l + 0.75f * c; o[2 * i + 1] = 0.75f * c + 0.25f * r;
    }
}
int h618_up_bilinear2_fwd(const float *x, float *y, int planes, int H, int W, int nth)
{
    if (planes < 1 || H < 1 || W < 1) return -1;
    const int W2 = 2 * W;
    #pragma omp parallel num_threads(nth)
    {
        float *tmp = (float *)malloc((size_t)H * W2 * sizeof(float));
        #pragma omp for schedule(static)
        for (int p = 0; p < planes; p++) {
            if (!tmp) continue;
            for (int iy = 0; iy < H; iy++) bil_row(x + ((size_t)p * H + iy) * W, tmp + (size_t)iy * W2, W);
            for (int iy = 0; iy < H; iy++) {
                const float *c = tmp + (size_t)iy * W2, *u = tmp + (size_t)(iy > 0 ? iy - 1 : 0) * W2, *d = tmp + (size_t)(iy + 1 < H ? iy + 1 : H - 1) * W2;
                float *o0 = y + ((size_t)p * 2 * H + 2 * iy) * W2, *o1 = o0 + W2; int j = 0;
#if defined(__aarch64__)
                const float32x4_t a = vdupq_n_f32(0.25f), b = vdupq_n_f32(0.75f);
                for (; j + 4 <= W2; j += 4) {
                    float32x4_t cv = vmulq_f32(vld1q_f32(c + j), b);
                    vst1q_f32(o0 + j, vfmaq_f32(cv, vld1q_f32(u + j), a)); vst1q_f32(o1 + j, vfmaq_f32(cv, vld1q_f32(d + j), a));
                }
#endif
                for (; j < W2; j++) { o0[j] = 0.25f * u[j] + 0.75f * c[j]; o1[j] = 0.75f * c[j] + 0.25f * d[j]; }
            }
        }
        free(tmp);
    }
    return 0;
}
int h618_up_bilinear2_bwd(const float *dy, float *dx, int planes, int H, int W, int nth)
{
    if (planes < 1 || H < 1 || W < 1) return -1;
    const int W2 = 2 * W;
    #pragma omp parallel num_threads(nth)
    {
        float *tmp = (float *)malloc((size_t)H * W2 * sizeof(float));
        #pragma omp for schedule(static)
        for (int p = 0; p < planes; p++) {
            if (!tmp) continue;
            memset(tmp, 0, (size_t)H * W2 * sizeof(float));
            for (int iy = 0; iy < H; iy++) {            /* adjoint of the vertical pass */
                const float *g0 = dy + ((size_t)p * 2 * H + 2 * iy) * W2, *g1 = g0 + W2;
                float *c = tmp + (size_t)iy * W2, *u = tmp + (size_t)(iy > 0 ? iy - 1 : 0) * W2, *d = tmp + (size_t)(iy + 1 < H ? iy + 1 : H - 1) * W2;
                for (int j = 0; j < W2; j++) { c[j] += 0.75f * (g0[j] + g1[j]); u[j] += 0.25f * g0[j]; d[j] += 0.25f * g1[j]; }
            }
            for (int iy = 0; iy < H; iy++) {            /* adjoint of the horizontal pass */
                const float *g = tmp + (size_t)iy * W2; float *o = dx + ((size_t)p * H + iy) * W;
                for (int i = 0; i < W; i++) o[i] = 0.f;
                for (int i = 0; i < W; i++) {
                    o[i] += 0.75f * (g[2 * i] + g[2 * i + 1]); o[i > 0 ? i - 1 : 0] += 0.25f * g[2 * i]; o[i + 1 < W ? i + 1 : W - 1] += 0.25f * g[2 * i + 1];
                }
            }
        }
        free(tmp);
    }
    return 0;
}

/* ------------------------------------------------------------------ uint8 -> float with per-channel scale and bias
 * out = in * scale[c] + bias[c]; nhwc != 0: in is [N,H,W,C] and out is [N,C,H,W] (decoded-image layout to model layout) */
int h618_u8_normalize(const uint8_t *in, float *out, int N, int C, int HW, int nhwc, const float *scale, const float *bias, int nth)
{
    if (N < 1 || C < 1 || HW < 1) return -1;
    #pragma omp parallel for num_threads(nth) schedule(static) collapse(2)
    for (int n = 0; n < N; n++)
        for (int c = 0; c < C; c++) {
            float *o = out + ((size_t)n * C + c) * HW; const float s = scale[c], b = bias[c]; int i = 0;
            if (!nhwc) {
                const uint8_t *ip = in + ((size_t)n * C + c) * HW;
#if defined(__aarch64__)
                const float32x4_t sv = vdupq_n_f32(s), bv = vdupq_n_f32(b);
                for (; i + 16 <= HW; i += 16) {
                    uint8x16_t u = vld1q_u8(ip + i); uint16x8_t lo = vmovl_u8(vget_low_u8(u)), hi = vmovl_u8(vget_high_u8(u));
                    vst1q_f32(o + i, vfmaq_f32(bv, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), sv));
                    vst1q_f32(o + i + 4, vfmaq_f32(bv, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))), sv));
                    vst1q_f32(o + i + 8, vfmaq_f32(bv, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), sv));
                    vst1q_f32(o + i + 12, vfmaq_f32(bv, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))), sv));
                }
#endif
                for (; i < HW; i++) o[i] = (float)ip[i] * s + b;
            } else {
                const uint8_t *ip = in + (size_t)n * HW * C + c;
#if defined(__aarch64__)
                if (C == 3) {
                    const float32x4_t sv = vdupq_n_f32(s), bv = vdupq_n_f32(b);
                    for (; i + 16 <= HW; i += 16) {
                        uint8x16x3_t u = vld3q_u8(in + (size_t)n * HW * 3 + (size_t)i * 3); uint8x16_t ch = u.val[c];
                        uint16x8_t lo = vmovl_u8(vget_low_u8(ch)), hi = vmovl_u8(vget_high_u8(ch));
                        vst1q_f32(o + i, vfmaq_f32(bv, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), sv));
                        vst1q_f32(o + i + 4, vfmaq_f32(bv, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))), sv));
                        vst1q_f32(o + i + 8, vfmaq_f32(bv, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), sv));
                        vst1q_f32(o + i + 12, vfmaq_f32(bv, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))), sv));
                    }
                }
#endif
                for (; i < HW; i++) o[i] = (float)ip[(size_t)i * C] * s + b;
            }
        }
    return 0;
}

/* ------------------------------------------------------------------ batch-norm over [N, C] (BatchNorm1d, training), vectorised across channels */
int h618_bn1d_fwd(const float *x, const float *gamma, const float *beta, float eps, float *y, float *mean_out, float *invstd_out, int N, int C, int nth)
{
    if (N < 1 || C < 1) return -1;
    const int CB = 16, nb = (C + CB - 1) / CB;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int b = 0; b < nb; b++) {
        const int c0 = b * CB, cn = C - c0 < CB ? C - c0 : CB; double s[16] = {0}, q[16] = {0}; float mu[16], a[16], bb[16];
        for (int n = 0; n < N; n++) { const float *r = x + (size_t)n * C + c0; for (int k = 0; k < cn; k++) s[k] += r[k]; }
        for (int k = 0; k < cn; k++) mu[k] = (float)(s[k] / N);
        for (int n = 0; n < N; n++) { const float *r = x + (size_t)n * C + c0; for (int k = 0; k < cn; k++) { float d = r[k] - mu[k]; q[k] += (double)d * d; } }
        for (int k = 0; k < cn; k++) {
            float is = 1.f / sqrtf((float)(q[k] / N) + eps); mean_out[c0 + k] = mu[k]; invstd_out[c0 + k] = is;
            a[k] = (gamma ? gamma[c0 + k] : 1.f) * is; bb[k] = (beta ? beta[c0 + k] : 0.f) - mu[k] * a[k];
        }
        for (int n = 0; n < N; n++) {
            const float *r = x + (size_t)n * C + c0; float *o = y + (size_t)n * C + c0; int k = 0;
#if defined(__aarch64__)
            for (; k + 4 <= cn; k += 4) vst1q_f32(o + k, vfmaq_f32(vld1q_f32(bb + k), vld1q_f32(r + k), vld1q_f32(a + k)));
#endif
            for (; k < cn; k++) o[k] = r[k] * a[k] + bb[k];
        }
    }
    return 0;
}
int h618_bn1d_bwd(const float *dy, const float *x, const float *gamma, const float *mean, const float *invstd, float *dx, float *dgamma, float *dbeta, int N, int C, int nth)
{
    if (N < 1 || C < 1) return -1;
    const int CB = 16, nb = (C + CB - 1) / CB;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int b = 0; b < nb; b++) {
        const int c0 = b * CB, cn = C - c0 < CB ? C - c0 : CB; double sg[16] = {0}, sgx[16] = {0}; float k1[16], m1[16], m2[16];
        for (int n = 0; n < N; n++) {
            const float *g = dy + (size_t)n * C + c0, *r = x + (size_t)n * C + c0;
            for (int k = 0; k < cn; k++) { sg[k] += g[k]; sgx[k] += (double)g[k] * (r[k] - mean[c0 + k]); }
        }
        for (int k = 0; k < cn; k++) {
            const float is = invstd[c0 + k], sdy = (float)sg[k], sdyx = (float)(sgx[k] * is);
            if (dbeta) dbeta[c0 + k] = sdy;
            if (dgamma) dgamma[c0 + k] = sdyx;
            k1[k] = (gamma ? gamma[c0 + k] : 1.f) * is; m1[k] = sdy / N; m2[k] = sdyx / N;
        }
        for (int n = 0; n < N; n++) {
            const float *g = dy + (size_t)n * C + c0, *r = x + (size_t)n * C + c0; float *d = dx + (size_t)n * C + c0;
            for (int k = 0; k < cn; k++) d[k] = k1[k] * (g[k] - m1[k] - (r[k] - mean[c0 + k]) * invstd[c0 + k] * m2[k]);
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ variance over the last dim */
int h618_var_last(const float *x, float *var_out, float *mean_out, int R, int D, int unbiased, int nth)
{
    if (R < 1 || D < 1) return -1;
    const double den = (double)D - (unbiased ? 1.0 : 0.0);
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int r = 0; r < R; r++) {
        const float *xp = x + (size_t)r * D; int i = 0; double s = 0;
#if defined(__aarch64__)
        float32x4_t a = vdupq_n_f32(0.f); for (; i + 4 <= D; i += 4) a = vaddq_f32(a, vld1q_f32(xp + i)); s = vaddvq_f32(a);
#endif
        for (; i < D; i++) s += xp[i];
        const float m = (float)(s / D); double q = 0; i = 0;
#if defined(__aarch64__)
        float32x4_t mv = vdupq_n_f32(m), qa = vdupq_n_f32(0.f);
        for (; i + 4 <= D; i += 4) { float32x4_t d = vsubq_f32(vld1q_f32(xp + i), mv); qa = vfmaq_f32(qa, d, d); }
        q = vaddvq_f32(qa);
#endif
        for (; i < D; i++) { float d = xp[i] - m; q += (double)d * d; }
        mean_out[r] = m; var_out[r] = den > 0 ? (float)(q / den) : NAN;
    }
    return 0;
}

/* ------------------------------------------------------------------ embedding */
int h618_embedding_fwd(const float *w, const int64_t *ids, float *out, long long n, int D, long long V, int nth)
{
    if (n < 1 || D < 1) return -1;
    for (long long i = 0; i < n; i++) if (ids[i] < 0 || ids[i] >= V) return -3;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (long long i = 0; i < n; i++) memcpy(out + (size_t)i * D, w + (size_t)ids[i] * D, (size_t)D * sizeof(float));
    return 0;
}
/* dW = scatter-add of dy rows. Threads own disjoint column slices of D, so duplicate ids never race. */
int h618_embedding_bwd(const float *dy, const int64_t *ids, float *dw, long long n, int D, long long V, int nth)
{
    if (n < 1 || D < 1) return -1;
    for (long long i = 0; i < n; i++) if (ids[i] < 0 || ids[i] >= V) return -3;
    memset(dw, 0, (size_t)V * D * sizeof(float));
    const int DB = 32, nb = (D + DB - 1) / DB;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int b = 0; b < nb; b++) {
        const int d0 = b * DB, dn = D - d0 < DB ? D - d0 : DB;
        for (long long i = 0; i < n; i++) {
            float *o = dw + (size_t)ids[i] * D + d0; const float *g = dy + (size_t)i * D + d0; int k = 0;
#if defined(__aarch64__)
            for (; k + 4 <= dn; k += 4) vst1q_f32(o + k, vaddq_f32(vld1q_f32(o + k), vld1q_f32(g + k)));
#endif
            for (; k < dn; k++) o[k] += g[k];
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ optimizers and gradient norm (one tensor per call) */
int h618_adamw_step(float *p, const float *g, float *m, float *v, long long n, float lr, float b1, float b2, float eps, float wd, float bc1, float bc2, int nth)
{
    if (n < 1) return -1;
    const long long blocks = (n + BLK - 1) / BLK; const float decay = 1.f - lr * wd, step = lr / bc1, isb2 = 1.f / sqrtf(bc2);
    #pragma omp parallel for num_threads(nth) schedule(static) if(blocks > 8)
    for (long long bk = 0; bk < blocks; bk++) {
        long long i = bk * BLK, e = i + BLK < n ? i + BLK : n;
#if defined(__aarch64__)
        const float32x4_t B1 = vdupq_n_f32(b1), OB1 = vdupq_n_f32(1.f - b1), B2 = vdupq_n_f32(b2), OB2 = vdupq_n_f32(1.f - b2);
        const float32x4_t DEC = vdupq_n_f32(decay), STEP = vdupq_n_f32(step), ISB = vdupq_n_f32(isb2), EPS = vdupq_n_f32(eps);
        for (; i + 4 <= e; i += 4) {
            float32x4_t gv = vld1q_f32(g + i), mv = vfmaq_f32(vmulq_f32(OB1, gv), B1, vld1q_f32(m + i));
            float32x4_t vv = vfmaq_f32(vmulq_f32(vmulq_f32(OB2, gv), gv), B2, vld1q_f32(v + i));
            vst1q_f32(m + i, mv); vst1q_f32(v + i, vv);
            float32x4_t den = vfmaq_f32(EPS, vsqrtq_f32(vv), ISB);
            vst1q_f32(p + i, vfmsq_f32(vmulq_f32(vld1q_f32(p + i), DEC), STEP, vdivq_f32(mv, den)));
        }
#endif
        for (; i < e; i++) {
            float mm = b1 * m[i] + (1.f - b1) * g[i], vv = b2 * v[i] + (1.f - b2) * g[i] * g[i]; m[i] = mm; v[i] = vv;
            p[i] = p[i] * decay - step * (mm / (sqrtf(vv) * isb2 + eps));
        }
    }
    return 0;
}
/* torch.optim.SGD: g += wd*p; buf = momentum*buf + g (first step: buf = g, flag first); p -= lr*(nesterov ? g + momentum*buf : buf) */
int h618_sgd_step(float *p, const float *g, float *buf, long long n, float lr, float momentum, float wd, int nesterov, int first, int nth)
{
    if (n < 1) return -1;
    const long long blocks = (n + BLK - 1) / BLK;
    #pragma omp parallel for num_threads(nth) schedule(static) if(blocks > 8)
    for (long long bk = 0; bk < blocks; bk++) {
        long long i = bk * BLK, e = i + BLK < n ? i + BLK : n;
        for (; i < e; i++) {
            float gg = g[i] + wd * p[i];
            if (momentum != 0.f) { float b = first ? gg : momentum * buf[i] + gg; buf[i] = b; gg = nesterov ? gg + momentum * b : b; }
            p[i] -= lr * gg;
        }
    }
    return 0;
}
int h618_sumsq(const float *x, long long n, double *out, int nth)
{
    if (n < 1) { *out = 0; return 0; }
    const long long blocks = (n + BLK - 1) / BLK; double tot = 0;
    #pragma omp parallel for num_threads(nth) schedule(static) reduction(+:tot) if(blocks > 8)
    for (long long bk = 0; bk < blocks; bk++) {
        long long i = bk * BLK, e = i + BLK < n ? i + BLK : n; float s = 0.f;
#if defined(__aarch64__)
        float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f);
        for (; i + 8 <= e; i += 8) { float32x4_t u = vld1q_f32(x + i), w = vld1q_f32(x + i + 4); a0 = vfmaq_f32(a0, u, u); a1 = vfmaq_f32(a1, w, w); }
        s = vaddvq_f32(vaddq_f32(a0, a1));
#endif
        for (; i < e; i++) s += x[i] * x[i];
        tot += s;
    }
    *out = tot; return 0;
}
int h618_scale(float *x, long long n, float s, int nth)
{
    if (n < 1) return 0;
    const long long blocks = (n + BLK - 1) / BLK;
    #pragma omp parallel for num_threads(nth) schedule(static) if(blocks > 8)
    for (long long bk = 0; bk < blocks; bk++) {
        long long i = bk * BLK, e = i + BLK < n ? i + BLK : n;
#if defined(__aarch64__)
        const float32x4_t sv = vdupq_n_f32(s);
        for (; i + 4 <= e; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), sv));
#endif
        for (; i < e; i++) x[i] *= s;
    }
    return 0;
}
