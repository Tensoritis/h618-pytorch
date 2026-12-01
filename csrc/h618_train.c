/* Hand-written NEON training kernels for Cortex-A53 (H618): forward AND backward of
 *   layer norm, fused softmax cross-entropy, GELU (erf / tanh), SiLU, global average pool.
 * float32, contiguous. OpenMP over rows/planes. Scalar fallbacks keep it buildable (and testable) off-ARM. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__aarch64__)
/* exp(x) for 4 lanes, relative error ~2e-7 (cephes expf polynomial) */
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
#endif

/* ------------------------------------------------------------------ layer norm */
int h618_ln_forward(const float *x, const float *w, const float *b, float eps, float *y,
                    float *mean_out, float *rstd_out, int R, int D, int nth)
{
    if (R < 1 || D < 1) return -1;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int r = 0; r < R; r++) {
        const float *xp = x + (size_t)r * D; float *yp = y + (size_t)r * D;
        int i = 0; float s = 0.f;
#if defined(__aarch64__)
        float32x4_t a = vdupq_n_f32(0);
        for (; i + 4 <= D; i += 4) a = vaddq_f32(a, vld1q_f32(xp + i));
        s = vaddvq_f32(a);
#endif
        for (; i < D; i++) s += xp[i];
        const float m = s / D; i = 0; float q = 0.f;
#if defined(__aarch64__)
        float32x4_t mv = vdupq_n_f32(m), qa = vdupq_n_f32(0);
        for (; i + 4 <= D; i += 4) { float32x4_t d = vsubq_f32(vld1q_f32(xp + i), mv); qa = vfmaq_f32(qa, d, d); }
        q = vaddvq_f32(qa);
#endif
        for (; i < D; i++) { float d = xp[i] - m; q += d * d; }
        const float rs = 1.f / sqrtf(q / D + eps);
        mean_out[r] = m; rstd_out[r] = rs; i = 0;
#if defined(__aarch64__)
        float32x4_t rv = vdupq_n_f32(rs);
        for (; i + 4 <= D; i += 4) {
            float32x4_t v = vmulq_f32(vsubq_f32(vld1q_f32(xp + i), mv), rv);
            if (w) v = vmulq_f32(v, vld1q_f32(w + i));
            if (b) v = vaddq_f32(v, vld1q_f32(b + i));
            vst1q_f32(yp + i, v);
        }
#endif
        for (; i < D; i++) { float v = (xp[i] - m) * rs; if (w) v *= w[i]; if (b) v += b[i]; yp[i] = v; }
    }
    return 0;
}

int h618_ln_backward(const float *dy, const float *x, const float *w, const float *mean, const float *rstd,
                     float *dx, float *dw, float *db, int R, int D, int nth)
{
    if (R < 1 || D < 1) return -1;
    float *part = (dw || db) ? (float *)calloc((size_t)nth * 2 * D, sizeof(float)) : NULL;
    if ((dw || db) && !part) return -2;
    #pragma omp parallel num_threads(nth)
    {
        const int tid = omp_get_thread_num();
        float *pw = part ? part + (size_t)tid * 2 * D : NULL, *pb = pw ? pw + D : NULL;
        #pragma omp for schedule(static)
        for (int r = 0; r < R; r++) {
            const float *g = dy + (size_t)r * D, *xp = x + (size_t)r * D; float *d = dx + (size_t)r * D;
            const float m = mean[r], rs = rstd[r];
            float s1 = 0.f, s2 = 0.f; int i = 0;
#if defined(__aarch64__)
            float32x4_t a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), mv = vdupq_n_f32(m), rv = vdupq_n_f32(rs);
            for (; i + 4 <= D; i += 4) {
                float32x4_t gv = vld1q_f32(g + i), xh = vmulq_f32(vsubq_f32(vld1q_f32(xp + i), mv), rv);
                if (pw) { vst1q_f32(pw + i, vfmaq_f32(vld1q_f32(pw + i), gv, xh)); vst1q_f32(pb + i, vaddq_f32(vld1q_f32(pb + i), gv)); }
                float32x4_t gw = w ? vmulq_f32(gv, vld1q_f32(w + i)) : gv;
                a1 = vaddq_f32(a1, gw); a2 = vfmaq_f32(a2, gw, xh);
            }
            s1 = vaddvq_f32(a1); s2 = vaddvq_f32(a2);
#endif
            for (; i < D; i++) {
                float xh = (xp[i] - m) * rs;
                if (pw) { pw[i] += g[i] * xh; pb[i] += g[i]; }
                float gw = w ? g[i] * w[i] : g[i]; s1 += gw; s2 += gw * xh;
            }
            const float m1 = s1 / D, m2 = s2 / D; i = 0;
#if defined(__aarch64__)
            float32x4_t m1v = vdupq_n_f32(m1), m2v = vdupq_n_f32(m2);
            for (; i + 4 <= D; i += 4) {
                float32x4_t gv = vld1q_f32(g + i), xh = vmulq_f32(vsubq_f32(vld1q_f32(xp + i), mv), rv);
                float32x4_t gw = w ? vmulq_f32(gv, vld1q_f32(w + i)) : gv;
                vst1q_f32(d + i, vmulq_f32(rv, vsubq_f32(vsubq_f32(gw, m1v), vmulq_f32(xh, m2v))));
            }
#endif
            for (; i < D; i++) {
                float xh = (xp[i] - m) * rs, gw = w ? g[i] * w[i] : g[i];
                d[i] = rs * (gw - m1 - xh * m2);
            }
        }
    }
    if (part) {
        for (int i = 0; i < D; i++) {
            float sw = 0.f, sb = 0.f;
            for (int t = 0; t < nth; t++) { sw += part[(size_t)t * 2 * D + i]; sb += part[(size_t)t * 2 * D + D + i]; }
            if (dw) dw[i] = sw;
            if (db) db[i] = sb;
        }
        free(part);
    }
    return 0;
}

/* ------------------------------------------------------------------ fused softmax cross-entropy
 * logits [B][V], labels int64. mean over non-ignored rows. Writes dlogits. Returns loss via *loss. */
int h618_ce_forward_backward(const float *logits, const int64_t *labels, float *dlogits, double *loss,
                             int B, int V, int ignore_index, int nth)
{
    if (B < 1 || V < 1) return -1;
    double *rl = (double *)calloc((size_t)B, sizeof(double)); int *valid = (int *)calloc((size_t)B, sizeof(int));
    if (!rl || !valid) { free(rl); free(valid); return -2; }
    int count = 0;
    for (int r = 0; r < B; r++) if (labels[r] != ignore_index) { if (labels[r] < 0 || labels[r] >= V) { free(rl); free(valid); return -3; } valid[r] = 1; count++; }
    const float inv = count ? 1.f / count : 0.f;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int r = 0; r < B; r++) {
        const float *z = logits + (size_t)r * V; float *d = dlogits + (size_t)r * V;
        if (!valid[r]) { memset(d, 0, (size_t)V * sizeof(float)); continue; }
        int i = 0; float mx = z[0];
#if defined(__aarch64__)
        float32x4_t mv = vdupq_n_f32(-INFINITY);
        for (; i + 4 <= V; i += 4) mv = vmaxq_f32(mv, vld1q_f32(z + i));
        if (V >= 4) mx = vmaxvq_f32(mv);
#endif
        for (; i < V; i++) if (z[i] > mx) mx = z[i];
        double sed = 0.0; i = 0;
#if defined(__aarch64__)
        float32x4_t mxv = vdupq_n_f32(mx);
        while (i + 4 <= V) {                       /* float lanes per 256-element block, double across blocks */
            const int stop = (i + 256 <= V) ? i + 256 : V - (V - i) % 4;
            float32x4_t sv = vdupq_n_f32(0);
            for (; i + 4 <= stop; i += 4) { float32x4_t e = vexp4(vsubq_f32(vld1q_f32(z + i), mxv)); vst1q_f32(d + i, e); sv = vaddq_f32(sv, e); }
            sed += vaddvq_f32(sv);
        }
#endif
        for (; i < V; i++) { float e = expf(z[i] - mx); d[i] = e; sed += e; }
        const float se = (float)sed;
        const float is = inv / se; i = 0;
#if defined(__aarch64__)
        float32x4_t isv = vdupq_n_f32(is);
        for (; i + 4 <= V; i += 4) vst1q_f32(d + i, vmulq_f32(vld1q_f32(d + i), isv));
#endif
        for (; i < V; i++) d[i] *= is;
        const int t = (int)labels[r]; d[t] -= inv;
        rl[r] = (double)mx + log(sed) - (double)z[t];
    }
    double tot = 0; for (int r = 0; r < B; r++) tot += rl[r];
    *loss = count ? tot / count : 0.0; free(rl); free(valid);
    return 0;
}

/* ------------------------------------------------------------------ activations
 * kind: 0 = SiLU, 1 = GELU (erf), 2 = GELU (tanh). */
#if defined(__aarch64__)
static inline float32x4_t vrecip(float32x4_t x) { return vdivq_f32(vdupq_n_f32(1.f), x); }
static inline float32x4_t verf4(float32x4_t x)
{   /* Abramowitz-Stegun 7.1.26, |err| < 1.5e-7 */
    float32x4_t ax = vabsq_f32(x), t = vrecip(vfmaq_f32(vdupq_n_f32(1.f), vdupq_n_f32(0.3275911f), ax));
    float32x4_t p = vdupq_n_f32(1.061405429f);
    p = vfmaq_f32(vdupq_n_f32(-1.453152027f), p, t); p = vfmaq_f32(vdupq_n_f32(1.421413741f), p, t);
    p = vfmaq_f32(vdupq_n_f32(-0.284496736f), p, t); p = vfmaq_f32(vdupq_n_f32(0.254829592f), p, t);
    float32x4_t e = vexp4(vnegq_f32(vmulq_f32(ax, ax)));
    float32x4_t r = vsubq_f32(vdupq_n_f32(1.f), vmulq_f32(vmulq_f32(p, t), e));
    return vbslq_f32(vdupq_n_u32(0x80000000u), x, r);   /* copy sign of x onto r */
}
static inline float32x4_t vtanh4(float32x4_t x)
{   /* tanh(x) = 1 - 2/(exp(2x)+1) */
    return vsubq_f32(vdupq_n_f32(1.f), vmulq_f32(vdupq_n_f32(2.f), vrecip(vaddq_f32(vexp4(vmulq_f32(x, vdupq_n_f32(2.f))), vdupq_n_f32(1.f)))));
}
#endif

static inline float act_f(float x, int kind)
{
    if (kind == 0) return x / (1.f + expf(-x));
    if (kind == 1) return 0.5f * x * (1.f + erff(x * 0.70710678118f));
    float u = 0.79788456080f * (x + 0.044715f * x * x * x); return 0.5f * x * (1.f + tanhf(u));
}
static inline float act_g(float x, int kind)
{
    if (kind == 0) { float s = 1.f / (1.f + expf(-x)); return s * (1.f + x * (1.f - s)); }
    if (kind == 1) return 0.5f * (1.f + erff(x * 0.70710678118f)) + x * 0.39894228040f * expf(-0.5f * x * x);
    float u = 0.79788456080f * (x + 0.044715f * x * x * x), t = tanhf(u);
    return 0.5f * (1.f + t) + 0.5f * x * (1.f - t * t) * 0.79788456080f * (1.f + 3.f * 0.044715f * x * x);
}

int h618_act_forward(const float *x, float *y, long long n, int kind, int nth)
{
    if (n < 1 || kind < 0 || kind > 2) return -1;
    const long long blocks = (n + 1023) / 1024;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (long long bk = 0; bk < blocks; bk++) {
        long long i = bk * 1024, e = i + 1024 < n ? i + 1024 : n;
#if defined(__aarch64__)
        const float32x4_t one = vdupq_n_f32(1.f), half = vdupq_n_f32(0.5f);
        for (; i + 4 <= e; i += 4) {
            float32x4_t v = vld1q_f32(x + i), r;
            if (kind == 0) r = vmulq_f32(v, vrecip(vaddq_f32(one, vexp4(vnegq_f32(v)))));
            else if (kind == 1) r = vmulq_f32(vmulq_f32(half, v), vaddq_f32(one, verf4(vmulq_f32(v, vdupq_n_f32(0.70710678118f)))));
            else {
                float32x4_t v3 = vmulq_f32(vmulq_f32(v, v), v);
                float32x4_t u = vmulq_f32(vdupq_n_f32(0.79788456080f), vfmaq_f32(v, vdupq_n_f32(0.044715f), v3));
                r = vmulq_f32(vmulq_f32(half, v), vaddq_f32(one, vtanh4(u)));
            }
            vst1q_f32(y + i, r);
        }
#endif
        for (; i < e; i++) y[i] = act_f(x[i], kind);
    }
    return 0;
}

int h618_act_backward(const float *dy, const float *x, float *dx, long long n, int kind, int nth)
{
    if (n < 1 || kind < 0 || kind > 2) return -1;
    const long long blocks = (n + 1023) / 1024;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (long long bk = 0; bk < blocks; bk++) {
        long long i = bk * 1024, e = i + 1024 < n ? i + 1024 : n;
#if defined(__aarch64__)
        const float32x4_t one = vdupq_n_f32(1.f), half = vdupq_n_f32(0.5f);
        for (; i + 4 <= e; i += 4) {
            float32x4_t v = vld1q_f32(x + i), g;
            if (kind == 0) {
                float32x4_t s = vrecip(vaddq_f32(one, vexp4(vnegq_f32(v))));
                g = vmulq_f32(s, vfmaq_f32(one, v, vsubq_f32(one, s)));
            } else if (kind == 1) {
                float32x4_t cdf = vmulq_f32(half, vaddq_f32(one, verf4(vmulq_f32(v, vdupq_n_f32(0.70710678118f)))));
                float32x4_t pdf = vmulq_f32(vdupq_n_f32(0.39894228040f), vexp4(vmulq_f32(vmulq_f32(v, v), vdupq_n_f32(-0.5f))));
                g = vfmaq_f32(cdf, v, pdf);
            } else {
                float32x4_t v2 = vmulq_f32(v, v), v3 = vmulq_f32(v2, v);
                float32x4_t u = vmulq_f32(vdupq_n_f32(0.79788456080f), vfmaq_f32(v, vdupq_n_f32(0.044715f), v3));
                float32x4_t t = vtanh4(u), sech2 = vsubq_f32(one, vmulq_f32(t, t));
                float32x4_t du = vmulq_f32(vdupq_n_f32(0.79788456080f), vfmaq_f32(one, vdupq_n_f32(3.f * 0.044715f), v2));
                g = vaddq_f32(vmulq_f32(half, vaddq_f32(one, t)), vmulq_f32(vmulq_f32(vmulq_f32(half, v), sech2), du));
            }
            vst1q_f32(dx + i, vmulq_f32(vld1q_f32(dy + i), g));
        }
#endif
        for (; i < e; i++) dx[i] = dy[i] * act_g(x[i], kind);
    }
    return 0;
}

/* ------------------------------------------------------------------ global average pool */
int h618_gap_forward(const float *x, float *y, int planes, int HW, int nth)
{
    if (planes < 1 || HW < 1) return -1;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int p = 0; p < planes; p++) {
        const float *xp = x + (size_t)p * HW; int i = 0; float s = 0.f;
#if defined(__aarch64__)
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
        for (; i + 8 <= HW; i += 8) { a0 = vaddq_f32(a0, vld1q_f32(xp + i)); a1 = vaddq_f32(a1, vld1q_f32(xp + i + 4)); }
        s = vaddvq_f32(vaddq_f32(a0, a1));
#endif
        for (; i < HW; i++) s += xp[i];
        y[p] = s / HW;
    }
    return 0;
}
int h618_gap_backward(const float *dy, float *dx, int planes, int HW, int nth)
{
    if (planes < 1 || HW < 1) return -1;
    #pragma omp parallel for num_threads(nth) schedule(static)
    for (int p = 0; p < planes; p++) {
        float *d = dx + (size_t)p * HW; const float g = dy[p] / HW; int i = 0;
#if defined(__aarch64__)
        float32x4_t gv = vdupq_n_f32(g);
        for (; i + 4 <= HW; i += 4) vst1q_f32(d + i, gv);
#endif
        for (; i < HW; i++) d[i] = g;
    }
    return 0;
}
