/* Would fp16 weight storage speed up batch-of-1 Linear layers on the Cortex-A53?
 *
 * y[N] = x[K] @ W[K,N]. A big W does not fit in the 1 MB L2, so the time goes into reading it.
 * fp16 halves those bytes; the A53 has no fp16 arithmetic, so each value is widened to fp32
 * with FCVTL, which is plain Armv8.0. This races fp32 and fp16 kernels over 8-column panels,
 * with and without software prefetch. AArch64 only.
 *
 *   gcc -O3 -mcpu=cortex-a53 -pthread -o f16_probe f16_probe.c -lm && ./f16_probe
 */
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

#define ACC4 \
    float32x4_t p0 = vdupq_n_f32(0.f), q0 = p0, p1 = p0, q1 = p0, p2 = p0, q2 = p0, p3 = p0, q3 = p0
#define SUM8(out) do { \
    vst1q_f32((out), vaddq_f32(vaddq_f32(p0, p1), vaddq_f32(p2, p3))); \
    vst1q_f32((out) + 4, vaddq_f32(vaddq_f32(q0, q1), vaddq_f32(q2, q3))); } while (0)

/* one 8-column panel, K a multiple of 4; four k steps side by side to hide the FMA latency */
static inline __attribute__((always_inline)) void f32_panel(int K, const float *x, const float *w,
                                                            float *out, int prefetch)
{
    ACC4;
    for (int k = 0; k < K; k += 4, w += 32) {
        if (prefetch) { __builtin_prefetch(w + prefetch / 4); __builtin_prefetch(w + prefetch / 4 + 16); }
        float32x4_t a = vld1q_f32(x + k);
        float32x4_t w0 = vld1q_f32(w), w1 = vld1q_f32(w + 4), w2 = vld1q_f32(w + 8);
        float32x4_t w3 = vld1q_f32(w + 12), w4 = vld1q_f32(w + 16), w5 = vld1q_f32(w + 20);
        float32x4_t w6 = vld1q_f32(w + 24), w7 = vld1q_f32(w + 28);
        p0 = vfmaq_laneq_f32(p0, w0, a, 0); q0 = vfmaq_laneq_f32(q0, w1, a, 0);
        p1 = vfmaq_laneq_f32(p1, w2, a, 1); q1 = vfmaq_laneq_f32(q1, w3, a, 1);
        p2 = vfmaq_laneq_f32(p2, w4, a, 2); q2 = vfmaq_laneq_f32(q2, w5, a, 2);
        p3 = vfmaq_laneq_f32(p3, w6, a, 3); q3 = vfmaq_laneq_f32(q3, w7, a, 3);
    }
    SUM8(out);
}

#define LO(v) vcvt_f32_f16(vget_low_f16(vreinterpretq_f16_u16(v)))
#define HI(v) vcvt_high_f32_f16(vreinterpretq_f16_u16(v))
static inline __attribute__((always_inline)) void f16_panel(int K, const float *x,
                                                            const uint16_t *w, float *out,
                                                            int prefetch)
{
    ACC4;
    for (int k = 0; k < K; k += 4, w += 32) {
        if (prefetch) __builtin_prefetch(w + prefetch / 2);
        float32x4_t a = vld1q_f32(x + k);
        uint16x8_t h0 = vld1q_u16(w), h1 = vld1q_u16(w + 8);
        uint16x8_t h2 = vld1q_u16(w + 16), h3 = vld1q_u16(w + 24);
        p0 = vfmaq_laneq_f32(p0, LO(h0), a, 0); q0 = vfmaq_laneq_f32(q0, HI(h0), a, 0);
        p1 = vfmaq_laneq_f32(p1, LO(h1), a, 1); q1 = vfmaq_laneq_f32(q1, HI(h1), a, 1);
        p2 = vfmaq_laneq_f32(p2, LO(h2), a, 2); q2 = vfmaq_laneq_f32(q2, HI(h2), a, 2);
        p3 = vfmaq_laneq_f32(p3, LO(h3), a, 3); q3 = vfmaq_laneq_f32(q3, HI(h3), a, 3);
    }
    SUM8(out);
}

enum { F32, F32_PF, F16, F16_PF, KINDS };
static const char *NAMES[KINDS] = {"f32", "f32+prefetch", "f16", "f16+prefetch"};

typedef struct {
    int kind, N, K, first, last, reps;
    const float *x, *w32;
    const uint16_t *w16;
    float *y;
    pthread_barrier_t *start;
} job_t;

static void panels(const job_t *j)
{
    for (int p = j->first; p < j->last; p++) {
        const size_t at = (size_t)p * j->K * 8;
        float *out = j->y + 8 * p;
        switch (j->kind) {
        case F32:    f32_panel(j->K, j->x, j->w32 + at, out, 0); break;
        case F32_PF: f32_panel(j->K, j->x, j->w32 + at, out, 384); break;
        case F16:    f16_panel(j->K, j->x, j->w16 + at, out, 0); break;
        default:     f16_panel(j->K, j->x, j->w16 + at, out, 384); break;
        }
    }
}

static void *worker(void *arg)
{
    job_t *j = arg;
    pthread_barrier_wait(j->start);
    for (int r = 0; r < j->reps; r++) panels(j);
    return NULL;
}

/* each thread owns a slice of the columns, as in the library */
static double gflops(job_t base, int threads, int reps)
{
    job_t jobs[4];
    pthread_t th[4];
    pthread_barrier_t start;
    pthread_barrier_init(&start, NULL, (unsigned)threads + 1);
    const int np = base.N / 8;
    for (int t = 0; t < threads; t++) {
        jobs[t] = base;
        jobs[t].first = np * t / threads;
        jobs[t].last = np * (t + 1) / threads;
        jobs[t].reps = reps;
        jobs[t].start = &start;
        pthread_create(&th[t], NULL, worker, &jobs[t]);
    }
    pthread_barrier_wait(&start);
    double t0 = now();
    for (int t = 0; t < threads; t++) pthread_join(th[t], NULL);
    double el = now() - t0;
    pthread_barrier_destroy(&start);
    return 2.0 * base.N * base.K * reps / el / 1e9;
}

int main(void)
{
    const int shapes[][2] = {{256, 256}, {1024, 1024}, {2048, 2048}, {4096, 1024}, {1024, 4096}};
    printf("# y[N] = x[K] @ W[K,N], GFLOP/s, best of 3\n");
    for (int s = 0; s < 5; s++) {
        const int N = shapes[s][0], K = shapes[s][1];
        float *x = malloc(sizeof(float) * K), *w = malloc(sizeof(float) * (size_t)N * K);
        uint16_t *h = malloc(sizeof(uint16_t) * (size_t)N * K);
        float *y = malloc(sizeof(float) * N);
        double *ref = calloc(N, sizeof(double));
        if (!x || !w || !h || !y || !ref) return 1;
        srand(5);
        for (int k = 0; k < K; k++) x[k] = (float)rand() / (float)RAND_MAX - 0.5f;
        for (long i = 0; i < (long)N * K; i++) {
            w[i] = (float)rand() / (float)RAND_MAX - 0.5f;
            __fp16 v = (__fp16)w[i];
            __builtin_memcpy(&h[i], &v, 2);
        }
        /* panel p holds columns 8p..8p+7: w[(p*K + k)*8 + j]; compare with the fp32 weights */
        for (int j = 0; j < N; j++)
            for (int k = 0; k < K; k++) ref[j] += (double)x[k] * w[((long)(j / 8) * K + k) * 8 + j % 8];
        for (int kind = 0; kind < KINDS; kind++) {
            job_t base = {kind, N, K, 0, N / 8, 1, x, w, h, y, NULL};
            panels(&base);
            double num = 0, den = 0;
            for (int j = 0; j < N; j++) {
                num += (y[j] - ref[j]) * (y[j] - ref[j]);
                den += ref[j] * ref[j];
            }
            printf("N=%d K=%d kernel=%s rel_err_vs_fp32=%.1e", N, K, NAMES[kind], sqrt(num / den));
            for (int threads = 1; threads <= 4; threads *= 2) {
                int reps = (int)(1.5e8 / ((double)N * K)) + 1;
                double best = 0;
                for (int r = 0; r < 3; r++) {
                    double g = gflops(base, threads, reps);
                    if (g > best) best = g;
                }
                printf(" t%d=%.2f", threads, best);
            }
            printf("\n");
        }
        free(x); free(w); free(h); free(y); free(ref);
    }
    return 0;
}
