/* Is an INT8 batch-of-1 Linear worth building for the Cortex-A53?
 *
 * y[N] = x[K] @ W[K,N] with int8 weights (one scale per output) and int8 activations (one scale
 * per call). The A53 has no SDOT, so both kernels use plain Armv8.0 SMULL:
 *
 *   widen   two k steps: SMULL + SMLAL into int16, then SADDW/SADDW2 into int32. Safe from
 *           overflow because both operands are kept inside [-127, 127].
 *   pairs   weights stored as adjacent (k, k+1) pairs per column: SMULL/SMULL2 against the
 *           repeated activation pair, then SADALP adds each pair straight into its column.
 *
 * Every int32 result is compared exactly with a scalar reference. The timing includes
 * quantizing x and scaling y back to float, so it can be set against the float kernels in
 * f16_probe.c. AArch64 uses NEON; other machines run a scalar copy of the same layouts.
 *
 *   gcc -O3 -mcpu=cortex-a53 -pthread -o int8_probe int8_probe.c -lm && ./int8_probe
 */
#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

enum { WIDEN, PAIRS, KINDS };
static const char *NAMES[KINDS] = {"int8-widen", "int8-pairs"};
#define PREFETCH 384                       /* bytes ahead in the weight stream */

/* Panels are 8 columns wide and K is a multiple of 8.
 * widen layout: w[k*8 + j].   pairs layout: w[(k/2)*16 + 2*j + (k&1)]. */
#ifdef __aarch64__
static void widen_panel(int K, const int8_t *a, const int8_t *w, int32_t *out)
{
    int32x4_t l0 = vdupq_n_s32(0), h0 = l0, l1 = l0, h1 = l0, l2 = l0, h2 = l0, l3 = l0, h3 = l0;
#define STEP(i, L, H)                                                                      \
    do {                                                                                   \
        int16x8_t t = vmull_s8(vld1_s8(w + 16 * (i)), vld1_dup_s8(a + k + 2 * (i)));       \
        t = vmlal_s8(t, vld1_s8(w + 16 * (i) + 8), vld1_dup_s8(a + k + 2 * (i) + 1));      \
        L = vaddw_s16(L, vget_low_s16(t));                                                 \
        H = vaddw_high_s16(H, t);                                                          \
    } while (0)
    for (int k = 0; k < K; k += 8, w += 64) {
        __builtin_prefetch(w + PREFETCH);
        STEP(0, l0, h0);
        STEP(1, l1, h1);
        STEP(2, l2, h2);
        STEP(3, l3, h3);
    }
#undef STEP
    vst1q_s32(out, vaddq_s32(vaddq_s32(l0, l1), vaddq_s32(l2, l3)));
    vst1q_s32(out + 4, vaddq_s32(vaddq_s32(h0, h1), vaddq_s32(h2, h3)));
}

static void pairs_panel(int K, const int8_t *a, const int8_t *w, int32_t *out)
{
    int32x4_t l0 = vdupq_n_s32(0), h0 = l0, l1 = l0, h1 = l0, l2 = l0, h2 = l0, l3 = l0, h3 = l0;
#define STEP(i, L, H)                                                                      \
    do {                                                                                   \
        int8x16_t ap = vreinterpretq_s8_u16(                                               \
            vld1q_dup_u16((const uint16_t *)(const void *)(a + k + 2 * (i))));             \
        int8x16_t wv = vld1q_s8(w + 16 * (i));                                             \
        L = vpadalq_s16(L, vmull_s8(vget_low_s8(wv), vget_low_s8(ap)));                    \
        H = vpadalq_s16(H, vmull_high_s8(wv, ap));                                         \
    } while (0)
    for (int k = 0; k < K; k += 8, w += 64) {
        __builtin_prefetch(w + PREFETCH);
        STEP(0, l0, h0);
        STEP(1, l1, h1);
        STEP(2, l2, h2);
        STEP(3, l3, h3);
    }
#undef STEP
    vst1q_s32(out, vaddq_s32(vaddq_s32(l0, l1), vaddq_s32(l2, l3)));
    vst1q_s32(out + 4, vaddq_s32(vaddq_s32(h0, h1), vaddq_s32(h2, h3)));
}

/* symmetric quantization to [-127, 127]; returns the scale (value = q * scale) */
static float quantize(const float *x, int8_t *q, int n)
{
    float32x4_t mx = vdupq_n_f32(0.f);
    for (int i = 0; i < n; i += 4) mx = vmaxq_f32(mx, vabsq_f32(vld1q_f32(x + i)));
    const float top = vmaxvq_f32(mx);
    const float inv = top > 0.f ? 127.f / top : 0.f;
    for (int i = 0; i < n; i += 8) {
        int32x4_t lo = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i), inv));
        int32x4_t hi = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i + 4), inv));
        vst1_s8(q + i, vqmovn_s16(vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi))));
    }
    return top / 127.f;
}

static void dequantize(const int32_t *acc, const float *scale, float sx, float *y)
{
    vst1q_f32(y, vmulq_f32(vcvtq_f32_s32(vld1q_s32(acc)), vmulq_n_f32(vld1q_f32(scale), sx)));
    vst1q_f32(y + 4, vmulq_f32(vcvtq_f32_s32(vld1q_s32(acc + 4)),
                               vmulq_n_f32(vld1q_f32(scale + 4), sx)));
}
#else
static void widen_panel(int K, const int8_t *a, const int8_t *w, int32_t *out)
{
    memset(out, 0, 8 * sizeof(*out));
    for (int k = 0; k < K; k++)
        for (int j = 0; j < 8; j++) out[j] += a[k] * w[k * 8 + j];
}

static void pairs_panel(int K, const int8_t *a, const int8_t *w, int32_t *out)
{
    memset(out, 0, 8 * sizeof(*out));
    for (int k = 0; k < K; k++)
        for (int j = 0; j < 8; j++) out[j] += a[k] * w[(k / 2) * 16 + 2 * j + (k & 1)];
}

static float quantize(const float *x, int8_t *q, int n)
{
    float top = 0.f;
    for (int i = 0; i < n; i++) if (fabsf(x[i]) > top) top = fabsf(x[i]);
    const float inv = top > 0.f ? 127.f / top : 0.f;
    for (int i = 0; i < n; i++) q[i] = (int8_t)lrintf(x[i] * inv);
    return top / 127.f;
}

static void dequantize(const int32_t *acc, const float *scale, float sx, float *y)
{
    for (int j = 0; j < 8; j++) y[j] = (float)acc[j] * scale[j] * sx;
}
#endif

typedef struct {
    int kind, K, first, last, reps;
    const float *x, *scale;
    const int8_t *w;
    int8_t *q;                              /* shared: written by the caller before the run */
    int32_t *acc;
    float *y, sx;
    pthread_barrier_t *start;
} job_t;

static void panels(const job_t *j, const int8_t *q, float sx)
{
    for (int p = j->first; p < j->last; p++) {
        const int8_t *w = j->w + (size_t)p * j->K * 8;
        if (j->kind == WIDEN) widen_panel(j->K, q, w, j->acc + 8 * p);
        else                  pairs_panel(j->K, q, w, j->acc + 8 * p);
        dequantize(j->acc + 8 * p, j->scale + 8 * p, sx, j->y + 8 * p);
    }
}

static void *worker(void *arg)
{
    job_t *j = arg;
    int8_t *q = malloc((size_t)j->K);       /* each thread quantizes x for itself */
    if (!q) abort();
    pthread_barrier_wait(j->start);
    for (int r = 0; r < j->reps; r++) {
        const float sx = quantize(j->x, q, j->K);
        panels(j, q, sx);
    }
    free(q);
    return NULL;
}

static double gflops(job_t base, int N, int threads, int reps)
{
    job_t jobs[4];
    pthread_t th[4];
    pthread_barrier_t start;
    pthread_barrier_init(&start, NULL, (unsigned)threads + 1);
    const int np = N / 8;
    for (int t = 0; t < threads; t++) {
        jobs[t] = base;
        jobs[t].first = np * t / threads;
        jobs[t].last = np * (t + 1) / threads;
        jobs[t].reps = reps;
        jobs[t].start = &start;
        if (pthread_create(&th[t], NULL, worker, &jobs[t])) abort();
    }
    pthread_barrier_wait(&start);
    const double t0 = now();
    for (int t = 0; t < threads; t++) pthread_join(th[t], NULL);
    const double el = now() - t0;
    pthread_barrier_destroy(&start);
    return 2.0 * N * base.K * reps / el / 1e9;
}

int main(void)
{
    const int shapes[][2] = {{256, 256}, {1024, 1024}, {2048, 2048}, {4096, 1024}, {1024, 4096}};
    int bad = 0;
    printf("# y[N] = x[K] @ W[K,N] in int8, GFLOP/s (2*N*K per call), best of 3\n");
    for (int s = 0; s < 5; s++) {
        const int N = shapes[s][0], K = shapes[s][1];
        float *x = malloc(sizeof(float) * K), *w = malloc(sizeof(float) * (size_t)N * K);
        float *scale = malloc(sizeof(float) * N), *y = malloc(sizeof(float) * N);
        int8_t *qw = malloc((size_t)N * K), *packed = malloc((size_t)N * K);
        int8_t *q = malloc((size_t)K);
        int32_t *acc = malloc(sizeof(int32_t) * N), *ref = malloc(sizeof(int32_t) * N);
        double *fref = calloc((size_t)N, sizeof(double));
        if (!x || !w || !scale || !y || !qw || !packed || !q || !acc || !ref || !fref) return 1;
        srand(5);
        for (int k = 0; k < K; k++) x[k] = (float)rand() / (float)RAND_MAX - 0.5f;
        for (long i = 0; i < (long)N * K; i++) w[i] = (float)rand() / (float)RAND_MAX - 0.5f;
        for (int j = 0; j < N; j++) {                    /* one scale per output column */
            float top = 0.f;
            for (int k = 0; k < K; k++) {
                const float v = fabsf(w[(long)k * N + j]);
                if (v > top) top = v;
            }
            scale[j] = top / 127.f;
            for (int k = 0; k < K; k++)
                qw[(long)k * N + j] =
                    (int8_t)lrintf(top > 0.f ? w[(long)k * N + j] * (127.f / top) : 0.f);
        }
        const float sx = quantize(x, q, K);
        for (int j = 0; j < N; j++) {
            int32_t sum = 0;
            for (int k = 0; k < K; k++) {
                sum += q[k] * qw[(long)k * N + j];
                fref[j] += (double)x[k] * w[(long)k * N + j];
            }
            ref[j] = sum;
        }
        for (int kind = 0; kind < KINDS; kind++) {
            for (int j = 0; j < N; j++)
                for (int k = 0; k < K; k++) {
                    const size_t panel = (size_t)(j / 8) * K * 8;
                    const size_t at = kind == WIDEN ? (size_t)k * 8 + j % 8
                                                    : (size_t)(k / 2) * 16 + 2 * (j % 8) + (k & 1);
                    packed[panel + at] = qw[(long)k * N + j];
                }
            job_t base = {kind, K, 0, N / 8, 1, x, scale, packed, q, acc, y, sx, NULL};
            memset(acc, 0x55, sizeof(int32_t) * (size_t)N);
            panels(&base, q, sx);
            int wrong = 0;
            double num = 0, den = 0;
            for (int j = 0; j < N; j++) {
                wrong += acc[j] != ref[j];
                num += (y[j] - fref[j]) * (y[j] - fref[j]);
                den += fref[j] * fref[j];
            }
            bad += wrong != 0;
            printf("N=%d K=%d kernel=%s int32=%s rel_err_vs_fp32=%.1e", N, K, NAMES[kind],
                   wrong ? "WRONG" : "exact", sqrt(num / den));
            for (int threads = 1; threads <= 4; threads *= 2) {
                const int reps = (int)(3e8 / ((double)N * K)) + 1;
                double best = 0;
                for (int r = 0; r < 3; r++) {
                    const double g = gflops(base, N, threads, reps);
                    if (g > best) best = g;
                }
                printf(" t%d=%.2f", threads, best);
            }
            printf("\n");
            fflush(stdout);
        }
        /* worst case for the int16 pair sums and the int32 totals: everything at +/-127 */
        for (int sign = -1; sign <= 1; sign += 2) {
            memset(q, 127, (size_t)K);
            memset(packed, sign * 127, (size_t)N * K);
            widen_panel(K, q, packed, acc);
            pairs_panel(K, q, packed, acc + 8);
            for (int j = 0; j < 16; j++)
                if (acc[j] != sign * 127 * 127 * K) { bad++; printf("extreme case WRONG\n"); break; }
        }
        free(x); free(w); free(scale); free(y); free(qw); free(packed); free(q); free(acc);
        free(ref); free(fref);
    }
    printf("RESULT: %s\n", bad ? "FAIL" : "OK");
    return bad != 0;
}
