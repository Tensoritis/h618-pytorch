/* h618_conv.c - direct convolution for the Allwinner H618 (4 x Cortex-A53, Armv8.0 NEON).
 *
 * float32, NCHW, groups = 1. The convolution is a matrix product  out[Cout, P] = W[Cout, K] x col[K, P]
 * (K = Cin*KH*KW, P = output pixels) done tile by tile with the library's 12x8 micro-kernel, and the
 * "im2col" matrix is never built: for each 8 output pixels of one output row only a kc x 8 panel is
 * gathered, into a buffer that stays in L1, and is used by every block of 12 output channels.
 *
 *   forward:         out = conv(x, w) [+ bias] [relu]
 *   backward input:  the same kernel on the (zero-dilated) output gradient with flipped weights
 *   backward weight: dW[Cout, K] = dY[Cout, P] x col[P, K]^T, reduction over pixels
 *
 * Build: gcc -O3 -mcpu=cortex-a53 -shared -fPIC -o libh618_conv.so h618_conv.c -lpthread
 * (on other machines the micro-kernel falls back to plain C, which is how the tests run).
 */
#define _GNU_SOURCE
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "h618_kernel_a53.h"

#ifndef KC
#define KC 256          /* reduction block: A panel 12*kc and GC B panels of 8*kc floats fit L1 */
#endif
#define MR 12
#define NR 8
#ifndef GC
#define GC 2            /* pixel groups (of 8) that share one pass over the A panels */
#endif
#define MAXTHREADS 4

/* ------------------------------------------------------------------------------------------ pool */
typedef void (*job_fn)(void *arg, int tid, int nth);
static pthread_mutex_t pool_m = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t pool_go = PTHREAD_COND_INITIALIZER, pool_done = PTHREAD_COND_INITIALIZER;
static pthread_t pool_th[MAXTHREADS - 1];
static int pool_n = 0, pool_gen = 0, pool_pending = 0, pool_nth = 0;
static job_fn pool_fn; static void *pool_arg;

static void *pool_main(void *p)
{
    int tid = (int)(intptr_t)p, seen = 0;
    for (;;) {
        pthread_mutex_lock(&pool_m);
        while (pool_gen == seen) pthread_cond_wait(&pool_go, &pool_m);
        seen = pool_gen;
        job_fn fn = pool_fn; void *arg = pool_arg; int nth = pool_nth;
        pthread_mutex_unlock(&pool_m);
        if (tid < nth) fn(arg, tid, nth);
        pthread_mutex_lock(&pool_m);
        if (--pool_pending == 0) pthread_cond_signal(&pool_done);
        pthread_mutex_unlock(&pool_m);
    }
    return NULL;
}

static void run_parallel(job_fn fn, void *arg, int nth)
{
    if (nth > MAXTHREADS) nth = MAXTHREADS;
    if (nth <= 1) { fn(arg, 0, 1); return; }
    pthread_mutex_lock(&pool_m);
    while (pool_n < nth - 1) {                      /* grow the pool; workers are never removed */
        if (pthread_create(&pool_th[pool_n], NULL, pool_main, (void *)(intptr_t)(pool_n + 1))) break;
        pool_n++;
    }
    if (pool_n < nth - 1) nth = pool_n + 1;
    pool_fn = fn; pool_arg = arg; pool_nth = nth; pool_pending = pool_n;
    pool_gen++;
    pthread_cond_broadcast(&pool_go);
    pthread_mutex_unlock(&pool_m);
    fn(arg, 0, nth);
    pthread_mutex_lock(&pool_m);
    while (pool_pending) pthread_cond_wait(&pool_done, &pool_m);
    pthread_mutex_unlock(&pool_m);
}

static void *xalloc(size_t bytes)
{
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes ? bytes : 64)) return NULL;
    return p;
}

/* c[12][8] += a * b for a possibly partial tile: rows x cols of c are valid. */
static inline void micro_edge(int kc, const float *a, const float *b, float *c, int ldc, int rows, int cols)
{
    float tmp[MR * NR];
    memset(tmp, 0, sizeof tmp);
    for (int r = 0; r < rows; r++) memcpy(tmp + r * NR, c + (ptrdiff_t)r * ldc, (size_t)cols * sizeof(float));
    micro_12x8_f32(kc, a, b, tmp, NR);
    for (int r = 0; r < rows; r++) memcpy(c + (ptrdiff_t)r * ldc, tmp + r * NR, (size_t)cols * sizeof(float));
}

/* ----------------------------------------------------------------------------------- forward */
typedef struct {
    const float *x, *bias; float *out; const float *apack;
    int N, Cin, H, W, Cout, KH, KW, sh, sw, ph, pw, dh, dw, OH, OW, K, relu, nkb, ncb, ngroups, ntiles;
    const int *kci, *kdy, *kdx;
    long ntasks, next;
} fwd_t;

/* B panel for the 8 output pixels pstart .. pstart+nvalid-1 (linear index oy*OW+ox, may wrap rows) */
static void pack_b_panel(const fwd_t *f, const float *xn, int pstart, int nvalid, int k0, int kc, float *dst)
{
    const int oy0 = pstart / f->OW, ox0 = pstart % f->OW;
    const int same_row = (nvalid == NR && ox0 + NR <= f->OW);
    int oyj[NR] = {0}, oxj[NR] = {0};
    if (!same_row)
        for (int j = 0; j < NR; j++) { const int p = pstart + (j < nvalid ? j : 0); oyj[j] = p / f->OW; oxj[j] = p % f->OW; }
    for (int kk = 0; kk < kc; kk++, dst += NR) {
        const int k = k0 + kk;
        if (same_row) {
            const int iy = oy0 * f->sh + f->kdy[k];
            if (iy < 0 || iy >= f->H) { for (int j = 0; j < NR; j++) dst[j] = 0.f; continue; }
            const float *row = xn + f->kci[k] + (ptrdiff_t)iy * f->W;
            if (f->sw == 1) {
                const int ix0 = ox0 + f->kdx[k];
                if (ix0 >= 0 && ix0 + NR <= f->W) {
#if defined(__aarch64__)
                    vst1q_f32(dst, vld1q_f32(row + ix0)); vst1q_f32(dst + 4, vld1q_f32(row + ix0 + 4));
#else
                    for (int j = 0; j < NR; j++) dst[j] = row[ix0 + j];
#endif
                    continue;
                }
            } else if (f->sw == 2) {
                const int ix0 = ox0 * 2 + f->kdx[k];
                if (ix0 >= 0 && ix0 + 16 <= f->W) {
#if defined(__aarch64__)
                    float32x4x2_t u = vld2q_f32(row + ix0), v = vld2q_f32(row + ix0 + 8);
                    vst1q_f32(dst, u.val[0]); vst1q_f32(dst + 4, v.val[0]);
#else
                    for (int j = 0; j < NR; j++) dst[j] = row[ix0 + 2 * j];
#endif
                    continue;
                }
            }
            for (int j = 0; j < NR; j++) {
                const int ix = (ox0 + j) * f->sw + f->kdx[k];
                dst[j] = (ix >= 0 && ix < f->W) ? row[ix] : 0.f;
            }
        } else {
            const float *base = xn + f->kci[k];
            for (int j = 0; j < NR; j++) {
                const int iy = oyj[j] * f->sh + f->kdy[k], ix = oxj[j] * f->sw + f->kdx[k];
                dst[j] = (j < nvalid && iy >= 0 && iy < f->H && ix >= 0 && ix < f->W) ? base[(ptrdiff_t)iy * f->W + ix] : 0.f;
            }
        }
    }
}

static void fwd_worker(void *arg, int tid, int nth)
{
    (void)tid; (void)nth;
    fwd_t *f = (fwd_t *)arg;
    const int P = f->OH * f->OW, Coutpad = f->ncb * MR;
    float *bbuf = xalloc((size_t)GC * KC * NR * sizeof(float));
    if (!bbuf) return;
    for (;;) {
        long t = __atomic_fetch_add(&f->next, 1, __ATOMIC_RELAXED);
        if (t >= f->ntasks) break;
        const int n = (int)(t / f->ntiles), g0 = (int)(t % f->ntiles) * GC;
        const int ng = (f->ngroups - g0 < GC) ? f->ngroups - g0 : GC;
        const int p0 = g0 * NR, p1 = (p0 + ng * NR < P) ? p0 + ng * NR : P;
        const float *xn = f->x + (ptrdiff_t)n * f->Cin * f->H * f->W;
        float *on = f->out + ((ptrdiff_t)n * f->Cout) * P;
        for (int co = 0; co < f->Cout; co++) {
            float *r = on + (ptrdiff_t)co * P, b = f->bias ? f->bias[co] : 0.f;
            for (int p = p0; p < p1; p++) r[p] = b;
        }
        for (int kb = 0; kb < f->nkb; kb++) {
            const int k0 = kb * KC, kc = (f->K - k0 < KC) ? f->K - k0 : KC;
            for (int g = 0; g < ng; g++) {
                const int ps = p0 + g * NR;
                pack_b_panel(f, xn, ps, (P - ps < NR) ? P - ps : NR, k0, kc, bbuf + (size_t)g * KC * NR);
            }
            for (int cb = 0; cb < f->ncb; cb++) {
                const float *ap = f->apack + (size_t)kb * KC * Coutpad + (size_t)cb * MR * kc;
                const int rows = (f->Cout - cb * MR < MR) ? f->Cout - cb * MR : MR;
                for (int g = 0; g < ng; g++) {
                    const int ps = p0 + g * NR, cols = (P - ps < NR) ? P - ps : NR;
                    float *c = on + (ptrdiff_t)cb * MR * P + ps;
                    const float *bp = bbuf + (size_t)g * KC * NR;
                    if (rows == MR && cols == NR) micro_12x8_f32(kc, ap, bp, c, P);
                    else micro_edge(kc, ap, bp, c, P, rows, cols);
                }
            }
        }
        if (f->relu)
            for (int co = 0; co < f->Cout; co++) {
                float *r = on + (ptrdiff_t)co * P;
                for (int p = p0; p < p1; p++) r[p] = r[p] > 0.f ? r[p] : 0.f;
            }
    }
    free(bbuf);
}

/* weights [Cout][K] -> blocks of 12 rows x kc, three 4-row panels each (what micro_12x8_f32 reads) */
static float *pack_weights(const float *w, int Cout, int K, int ncb, int nkb)
{
    const int Coutpad = ncb * MR;
    float *ap = xalloc((size_t)Coutpad * K * sizeof(float));
    if (!ap) return NULL;
    for (int kb = 0; kb < nkb; kb++) {
        const int k0 = kb * KC, kc = (K - k0 < KC) ? K - k0 : KC;
        for (int cb = 0; cb < ncb; cb++) {
            float *dst = ap + (size_t)kb * KC * Coutpad + (size_t)cb * MR * kc;
            for (int q = 0; q < 3; q++)
                for (int k = 0; k < kc; k++)
                    for (int r = 0; r < 4; r++) {
                        const int co = cb * MR + q * 4 + r;
                        *dst++ = co < Cout ? w[(size_t)co * K + k0 + k] : 0.f;
                    }
        }
    }
    return ap;
}

int h618conv_forward(const float *x, const float *w, const float *bias, float *out,
                     int N, int Cin, int H, int W, int Cout, int KH, int KW,
                     int sh, int sw, int ph, int pw, int dh, int dw, int relu, int nthreads)
{
    if (N < 1 || Cin < 1 || Cout < 1 || H < 1 || W < 1 || KH < 1 || KW < 1 || sh < 1 || sw < 1 ||
        dh < 1 || dw < 1 || ph < 0 || pw < 0) return -1;
    fwd_t f;
    memset(&f, 0, sizeof f);
    f.x = x; f.bias = bias; f.out = out;
    f.N = N; f.Cin = Cin; f.H = H; f.W = W; f.Cout = Cout; f.KH = KH; f.KW = KW;
    f.sh = sh; f.sw = sw; f.ph = ph; f.pw = pw; f.dh = dh; f.dw = dw; f.relu = relu;
    const int eh = dh * (KH - 1) + 1, ew = dw * (KW - 1) + 1;
    if (H + 2 * ph < eh || W + 2 * pw < ew) return -1;
    f.OH = (H + 2 * ph - eh) / sh + 1; f.OW = (W + 2 * pw - ew) / sw + 1;
    f.K = Cin * KH * KW;
    f.nkb = (f.K + KC - 1) / KC; f.ncb = (Cout + MR - 1) / MR;
    f.ngroups = (f.OH * f.OW + NR - 1) / NR; f.ntiles = (f.ngroups + GC - 1) / GC;
    int *tab = malloc(3 * (size_t)f.K * sizeof(int));
    if (!tab) return -2;
    int *kci = tab, *kdy = tab + f.K, *kdx = tab + 2 * (size_t)f.K;
    for (int ci = 0, k = 0; ci < Cin; ci++)
        for (int ky = 0; ky < KH; ky++)
            for (int kx = 0; kx < KW; kx++, k++) { kci[k] = ci * H * W; kdy[k] = ky * dh - ph; kdx[k] = kx * dw - pw; }
    f.kci = kci; f.kdy = kdy; f.kdx = kdx;
    float *ap = pack_weights(w, Cout, f.K, f.ncb, f.nkb);
    if (!ap) { free(tab); return -2; }
    f.apack = ap;
    f.ntasks = (long)N * f.ntiles; f.next = 0;
    int nth = nthreads < 1 ? 1 : nthreads;
    if (nth > f.ntasks) nth = (int)f.ntasks;
    run_parallel(fwd_worker, &f, nth);
    free(ap); free(tab);
    return 0;
}

/* ------------------------------------------------------------------------------ backward input */
int h618conv_backward_input(const float *dy, const float *w, float *dx,
                            int N, int Cin, int H, int W, int Cout, int KH, int KW,
                            int sh, int sw, int ph, int pw, int dh, int dw, int OH, int OW, int nthreads)
{
    const int eh = dh * (KH - 1), ew = dw * (KW - 1);
    const int qh = eh - ph, qw = ew - pw;                /* padding of the equivalent forward conv */
    if (qh < 0 || qw < 0 || (H + 2 * ph - eh - 1) / sh + 1 != OH || (W + 2 * pw - ew - 1) / sw + 1 != OW) return -1;
    const int Hd = (OH - 1) * sh + 1 + (H + 2 * ph - eh - 1) % sh, Wd = (OW - 1) * sw + 1 + (W + 2 * pw - ew - 1) % sw;
    const float *src = dy;
    float *dil = NULL;
    if (sh != 1 || sw != 1) {                            /* zero-dilate the gradient by the stride */
        dil = calloc((size_t)N * Cout * Hd * Wd, sizeof(float));
        if (!dil) return -2;
        for (size_t nc = 0; nc < (size_t)N * Cout; nc++)
            for (int oy = 0; oy < OH; oy++)
                for (int ox = 0; ox < OW; ox++)
                    dil[(nc * Hd + (size_t)oy * sh) * Wd + (size_t)ox * sw] = dy[(nc * OH + oy) * OW + ox];
        src = dil;
    }
    const int K = Cout * KH * KW;
    float *wt = malloc((size_t)Cin * K * sizeof(float));  /* wt[ci][co][ky][kx] = w[co][ci][KH-1-ky][KW-1-kx] */
    if (!wt) { free(dil); return -2; }
    for (int ci = 0; ci < Cin; ci++)
        for (int co = 0; co < Cout; co++)
            for (int ky = 0; ky < KH; ky++)
                for (int kx = 0; kx < KW; kx++)
                    wt[(((size_t)ci * Cout + co) * KH + ky) * KW + kx] =
                        w[(((size_t)co * Cin + ci) * KH + (KH - 1 - ky)) * KW + (KW - 1 - kx)];
    int rc = h618conv_forward(src, wt, NULL, dx, N, Cout, Hd, Wd, Cin, KH, KW, 1, 1, qh, qw, dh, dw, 0, nthreads);
    free(wt); free(dil);
    return rc;
}

/* ----------------------------------------------------------------------------- backward weight */
typedef struct {
    const float *xp, *dy; float *dw;
    int N, Cin, Hp, Wp, Cout, K, P, nkg, ncb;
    const int *koff, *pbase;
} bw_t;

static void bw_worker(void *arg, int tid, int nth)
{
    bw_t *b = (bw_t *)arg;
    const int per = (b->nkg + nth - 1) / nth, g0 = tid * per, g1 = (g0 + per < b->nkg) ? g0 + per : b->nkg;
    if (g0 >= g1) return;
    const int Coutpad = b->ncb * MR;
    float *abuf = xalloc((size_t)Coutpad * KC * sizeof(float)), *bbuf = xalloc((size_t)KC * NR * sizeof(float));
    if (!abuf || !bbuf) { free(abuf); free(bbuf); return; }
    for (int n = 0; n < b->N; n++) {
        const float *xn = b->xp + (size_t)n * b->Cin * b->Hp * b->Wp, *dn = b->dy + (size_t)n * b->Cout * b->P;
        for (int p0 = 0; p0 < b->P; p0 += KC) {
            const int kc = (b->P - p0 < KC) ? b->P - p0 : KC;
            for (int cb = 0; cb < b->ncb; cb++) {            /* A: 12 output channels x kc pixels */
                float *dst = abuf + (size_t)cb * MR * kc;
                for (int q = 0; q < 3; q++) {
                    const int c0 = cb * MR + q * 4;
                    for (int k = 0; k < kc; k++)
                        for (int r = 0; r < 4; r++)
                            *dst++ = (c0 + r < b->Cout) ? dn[(size_t)(c0 + r) * b->P + p0 + k] : 0.f;
                }
            }
            for (int kg = g0; kg < g1; kg++) {                /* B: kc pixels x 8 weight positions */
                const int kbase = kg * NR, cols = (b->K - kbase < NR) ? b->K - kbase : NR;
                for (int k = 0; k < kc; k++) {
                    const int pb = b->pbase[p0 + k];
                    float *d = bbuf + k * NR;
                    for (int j = 0; j < NR; j++) d[j] = j < cols ? xn[pb + b->koff[kbase + j]] : 0.f;
                }
                for (int cb = 0; cb < b->ncb; cb++) {
                    const int rows = (b->Cout - cb * MR < MR) ? b->Cout - cb * MR : MR;
                    float *c = b->dw + (size_t)cb * MR * b->K + kbase;
                    const float *ap = abuf + (size_t)cb * MR * kc;
                    if (rows == MR && cols == NR) micro_12x8_f32(kc, ap, bbuf, c, b->K);
                    else micro_edge(kc, ap, bbuf, c, b->K, rows, cols);
                }
            }
        }
    }
    free(abuf); free(bbuf);
}

int h618conv_backward_weight(const float *x, const float *dy, float *dw,
                             int N, int Cin, int H, int W, int Cout, int KH, int KW,
                             int sh, int sw, int ph, int pw, int dh, int dwl, int OH, int OW, int nthreads)
{
    const int Hp = H + 2 * ph, Wp = W + 2 * pw;
    if (ph < 0 || pw < 0 || (Hp - dh * (KH - 1) - 1) / sh + 1 != OH || (Wp - dwl * (KW - 1) - 1) / sw + 1 != OW) return -1;
    const float *xp = x;
    float *pad = NULL;
    if (ph || pw) {
        pad = calloc((size_t)N * Cin * Hp * Wp, sizeof(float));
        if (!pad) return -2;
        for (size_t nc = 0; nc < (size_t)N * Cin; nc++)
            for (int y = 0; y < H; y++)
                memcpy(pad + (nc * Hp + y + ph) * Wp + pw, x + (nc * H + y) * W, (size_t)W * sizeof(float));
        xp = pad;
    }
    const int K = Cin * KH * KW, P = OH * OW;
    int *tab = malloc(((size_t)K + P) * sizeof(int));
    if (!tab) { free(pad); return -2; }
    int *koff = tab, *pbase = tab + K;
    for (int ci = 0, k = 0; ci < Cin; ci++)
        for (int ky = 0; ky < KH; ky++)
            for (int kx = 0; kx < KW; kx++, k++) koff[k] = ci * Hp * Wp + ky * dh * Wp + kx * dwl;
    for (int oy = 0; oy < OH; oy++)
        for (int ox = 0; ox < OW; ox++) pbase[oy * OW + ox] = oy * sh * Wp + ox * sw;
    memset(dw, 0, (size_t)Cout * K * sizeof(float));
    bw_t b = { xp, dy, dw, N, Cin, Hp, Wp, Cout, K, P, (K + NR - 1) / NR, (Cout + MR - 1) / MR, koff, pbase };
    int nth = nthreads < 1 ? 1 : nthreads;
    if (nth > b.nkg) nth = b.nkg;
    run_parallel(bw_worker, &b, nth);
    free(tab); free(pad);
    return 0;
}

/* ===================================================================================== depthwise
 * groups == channels, weights [C][KH][KW], dilation 1. Each (image, channel) plane is independent. A
 * tap (ky,kx) touches a contiguous range of output pixels per row, so the work is vectors along x. */
typedef struct {
    const float *x, *w, *bias, *dy; float *out, *dx, *dwt;
    int N, C, H, W, KH, KW, sh, sw, ph, pw, OH, OW, relu;
    long ntasks, next;
} dw_t;

static inline void tap_range(int kx, int pw, int sw, int W, int OW, int *lo, int *hi)
{   /* output columns whose input column ox*sw + kx - pw lies in [0, W) */
    int a = pw - kx; *lo = a > 0 ? (a + sw - 1) / sw : 0;
    int b = W - 1 + pw - kx; *hi = b < 0 ? 0 : b / sw + 1; if (*hi > OW) *hi = OW;
}

static void dwf_worker(void *arg, int tid, int nth)
{
    (void)tid; (void)nth;
    dw_t *d = (dw_t *)arg;
    for (;;) {
        long t = __atomic_fetch_add(&d->next, 1, __ATOMIC_RELAXED);
        if (t >= d->ntasks) break;
        const int c = (int)(t % d->C);
        const float *xp = d->x + (size_t)t * d->H * d->W, *wp = d->w + (size_t)c * d->KH * d->KW;
        float *op = d->out + (size_t)t * d->OH * d->OW, bias = d->bias ? d->bias[c] : 0.f;
        for (int oy = 0; oy < d->OH; oy++) {
            float *acc = op + (size_t)oy * d->OW;
            for (int j = 0; j < d->OW; j++) acc[j] = bias;
            for (int ky = 0; ky < d->KH; ky++) {
                const int iy = oy * d->sh - d->ph + ky;
                if (iy < 0 || iy >= d->H) continue;
                const float *row = xp + (size_t)iy * d->W;
                for (int kx = 0; kx < d->KW; kx++) {
                    int lo, hi; tap_range(kx, d->pw, d->sw, d->W, d->OW, &lo, &hi);
                    const float wv = wp[ky * d->KW + kx];
                    int j = lo;
#if defined(__aarch64__)
                    const float32x4_t wq = vdupq_n_f32(wv);
                    if (d->sw == 1) {
                        for (; j + 4 <= hi; j += 4)
                            vst1q_f32(acc + j, vfmaq_f32(vld1q_f32(acc + j), vld1q_f32(row + j + kx - d->pw), wq));
                    } else if (d->sw == 2) {
                        for (; j + 4 <= hi && 2 * j + kx - d->pw + 8 <= d->W; j += 4)
                            vst1q_f32(acc + j, vfmaq_f32(vld1q_f32(acc + j), vld2q_f32(row + 2 * j + kx - d->pw).val[0], wq));
                    }
#endif
                    for (; j < hi; j++) acc[j] += wv * row[j * d->sw + kx - d->pw];
                }
            }
            if (d->relu) for (int j = 0; j < d->OW; j++) acc[j] = acc[j] > 0.f ? acc[j] : 0.f;
        }
    }
}

static void dwbi_worker(void *arg, int tid, int nth)
{
    (void)tid; (void)nth;
    dw_t *d = (dw_t *)arg;
    for (;;) {
        long t = __atomic_fetch_add(&d->next, 1, __ATOMIC_RELAXED);
        if (t >= d->ntasks) break;
        const int c = (int)(t % d->C);
        const float *wp = d->w + (size_t)c * d->KH * d->KW, *gp = d->dy + (size_t)t * d->OH * d->OW;
        float *xp = d->dx + (size_t)t * d->H * d->W;
        memset(xp, 0, (size_t)d->H * d->W * sizeof(float));
        for (int oy = 0; oy < d->OH; oy++) {
            const float *g = gp + (size_t)oy * d->OW;
            for (int ky = 0; ky < d->KH; ky++) {
                const int iy = oy * d->sh - d->ph + ky;
                if (iy < 0 || iy >= d->H) continue;
                float *row = xp + (size_t)iy * d->W;
                for (int kx = 0; kx < d->KW; kx++) {
                    int lo, hi; tap_range(kx, d->pw, d->sw, d->W, d->OW, &lo, &hi);
                    const float wv = wp[ky * d->KW + kx];
                    int j = lo;
#if defined(__aarch64__)
                    const float32x4_t wq = vdupq_n_f32(wv);
                    if (d->sw == 1) {
                        for (; j + 4 <= hi; j += 4) {
                            float *q = row + j + kx - d->pw;
                            vst1q_f32(q, vfmaq_f32(vld1q_f32(q), vld1q_f32(g + j), wq));
                        }
                    } else if (d->sw == 2) {
                        for (; j + 4 <= hi && 2 * j + kx - d->pw + 8 <= d->W; j += 4) {
                            float *q = row + 2 * j + kx - d->pw;
                            float32x4x2_t u = vld2q_f32(q);
                            u.val[0] = vfmaq_f32(u.val[0], vld1q_f32(g + j), wq);
                            vst2q_f32(q, u);
                        }
                    }
#endif
                    for (; j < hi; j++) row[j * d->sw + kx - d->pw] += wv * g[j];
                }
            }
        }
    }
}

/* one task per channel: it owns dw[c][..] and loops over the images */
static void dwbw_worker(void *arg, int tid, int nth)
{
    (void)tid; (void)nth;
    dw_t *d = (dw_t *)arg;
    for (;;) {
        long c = __atomic_fetch_add(&d->next, 1, __ATOMIC_RELAXED);
        if (c >= d->ntasks) break;
        float *wo = d->dwt + (size_t)c * d->KH * d->KW;
        for (int i = 0; i < d->KH * d->KW; i++) wo[i] = 0.f;
        for (int n = 0; n < d->N; n++) {
            const float *xp = d->x + ((size_t)n * d->C + c) * d->H * d->W, *gp = d->dy + ((size_t)n * d->C + c) * d->OH * d->OW;
            for (int ky = 0; ky < d->KH; ky++)
                for (int kx = 0; kx < d->KW; kx++) {
                    int lo, hi; tap_range(kx, d->pw, d->sw, d->W, d->OW, &lo, &hi);
                    double total = 0.0;
                    for (int oy = 0; oy < d->OH; oy++) {
                        const int iy = oy * d->sh - d->ph + ky;
                        if (iy < 0 || iy >= d->H) continue;
                        const float *row = xp + (size_t)iy * d->W, *g = gp + (size_t)oy * d->OW;
                        int j = lo; float s = 0.f;
#if defined(__aarch64__)
                        float32x4_t acc = vdupq_n_f32(0.f);
                        if (d->sw == 1) {
                            for (; j + 4 <= hi; j += 4) acc = vfmaq_f32(acc, vld1q_f32(g + j), vld1q_f32(row + j + kx - d->pw));
                        } else if (d->sw == 2) {
                            for (; j + 4 <= hi && 2 * j + kx - d->pw + 8 <= d->W; j += 4)
                                acc = vfmaq_f32(acc, vld1q_f32(g + j), vld2q_f32(row + 2 * j + kx - d->pw).val[0]);
                        }
                        s = vaddvq_f32(acc);
#endif
                        for (; j < hi; j++) s += g[j] * row[j * d->sw + kx - d->pw];
                        total += s;
                    }
                    wo[ky * d->KW + kx] += (float)total;
                }
        }
    }
}

static int dw_setup(dw_t *d, int N, int C, int H, int W, int KH, int KW, int sh, int sw, int ph, int pw)
{
    if (N < 1 || C < 1 || H < 1 || W < 1 || KH < 1 || KW < 1 || sh < 1 || sw < 1 || ph < 0 || pw < 0) return -1;
    if (H + 2 * ph < KH || W + 2 * pw < KW) return -1;
    memset(d, 0, sizeof *d);
    d->N = N; d->C = C; d->H = H; d->W = W; d->KH = KH; d->KW = KW; d->sh = sh; d->sw = sw; d->ph = ph; d->pw = pw;
    d->OH = (H + 2 * ph - KH) / sh + 1; d->OW = (W + 2 * pw - KW) / sw + 1;
    return 0;
}

int h618dw_forward(const float *x, const float *w, const float *bias, float *out,
                   int N, int C, int H, int W, int KH, int KW, int sh, int sw, int ph, int pw, int relu, int nthreads)
{
    dw_t d; int rc = dw_setup(&d, N, C, H, W, KH, KW, sh, sw, ph, pw); if (rc) return rc;
    d.x = x; d.w = w; d.bias = bias; d.out = out; d.relu = relu; d.ntasks = (long)N * C;
    int nth = nthreads < 1 ? 1 : (nthreads > d.ntasks ? (int)d.ntasks : nthreads);
    run_parallel(dwf_worker, &d, nth);
    return 0;
}

int h618dw_backward_input(const float *dy, const float *w, float *dx,
                          int N, int C, int H, int W, int KH, int KW, int sh, int sw, int ph, int pw, int OH, int OW, int nthreads)
{
    dw_t d; int rc = dw_setup(&d, N, C, H, W, KH, KW, sh, sw, ph, pw); if (rc) return rc;
    if (d.OH != OH || d.OW != OW) return -1;
    d.dy = dy; d.w = w; d.dx = dx; d.ntasks = (long)N * C;
    int nth = nthreads < 1 ? 1 : (nthreads > d.ntasks ? (int)d.ntasks : nthreads);
    run_parallel(dwbi_worker, &d, nth);
    return 0;
}

int h618dw_backward_weight(const float *x, const float *dy, float *dwt,
                           int N, int C, int H, int W, int KH, int KW, int sh, int sw, int ph, int pw, int OH, int OW, int nthreads)
{
    dw_t d; int rc = dw_setup(&d, N, C, H, W, KH, KW, sh, sw, ph, pw); if (rc) return rc;
    if (d.OH != OH || d.OW != OW) return -1;
    d.x = x; d.dy = dy; d.dwt = dwt; d.ntasks = C;
    int nth = nthreads < 1 ? 1 : (nthreads > d.ntasks ? (int)d.ntasks : nthreads);
    run_parallel(dwbw_worker, &d, nth);
    return 0;
}
