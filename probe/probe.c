/* Cortex-A53 microprobe: instruction timings, cache sizes, memory bandwidth, and a shootout
 * between candidate GEMM micro-kernels. Everything runs in user space and only touches its own
 * memory.   gcc -O3 -pthread -o probe probe.c && taskset -c 0 ./probe                       */
#define _GNU_SOURCE
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "probe_insn.h"
#include "kernels_12x8.h"

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static float scratch[1024] __attribute__((aligned(64)));

static double time_insn(void (*fn)(long, const float *), long n)
{
    double best = 1e9;
    for (int r = 0; r < 5; r++) {
        double t0 = now();
        fn(n, scratch);
        double t = now() - t0;
        if (t < best) best = t;
    }
    return best / (double)n;
}

static void insn_report(void)
{
    const long n = 2000000;
    time_insn(INSN_TESTS[0].fn, n * 4);                       /* let the governor ramp up */
    double ghz = 64.0 / time_insn(INSN_TESTS[0].fn, n) * 1e-9;
    printf("== instruction timings (clock measured at %.3f GHz)\n", ghz);
    for (size_t i = 0; i < sizeof(INSN_TESTS) / sizeof(INSN_TESTS[0]); i++) {
        double cyc = time_insn(INSN_TESTS[i].fn, n) * ghz * 1e9;
        printf("insn=\"%s\" cycles_per_block=%.1f per_fmla_or_op=%.2f\n", INSN_TESTS[i].label, cyc,
               cyc / INSN_TESTS[i].ops);
    }
}

/* dependent loads through a random cycle of cache lines: the time per load steps up each time
 * the working set stops fitting in a level of cache */
static void latency_report(void)
{
    printf("== pointer-chase latency\n");
    for (size_t kb = 8; kb <= 16384; kb *= 2) {
        for (int half = 0; half < 2; half++) {
            size_t bytes = kb * 1024 + (half ? kb * 512 : 0);
            if (half && (kb < 128 || kb > 1024)) continue;
            size_t lines = bytes / 64;
            char *buf = aligned_alloc(4096, (bytes + 4095) / 4096 * 4096);
            size_t *order = malloc(lines * sizeof(*order));
            if (!buf || !order) return;
            for (size_t i = 0; i < lines; i++) order[i] = i;
            srand(1);
            for (size_t i = lines - 1; i > 0; i--) {
                size_t j = (size_t)rand() % (i + 1), t = order[i];
                order[i] = order[j];
                order[j] = t;
            }
            for (size_t i = 0; i < lines; i++)
                *(void **)(buf + order[i] * 64) = buf + order[(i + 1) % lines] * 64;
            void **p = (void **)(buf + order[0] * 64);
            for (size_t i = 0; i < lines; i++) p = (void **)*p;
            const long steps = 2000000;
            double t0 = now();
            for (long i = 0; i < steps; i++) p = (void **)*p;
            double ns = (now() - t0) / steps * 1e9;
            if (!p) printf("?");
            printf("latency size_kb=%zu ns=%.1f\n", bytes / 1024, ns);
            free(order);
            free(buf);
        }
    }
}

typedef struct { const float *src; size_t n; int reps; float out; } bw_job;

static void *bw_worker(void *arg)
{
    bw_job *j = arg;
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    for (int r = 0; r < j->reps; r++)
        for (size_t i = 0; i + 16 <= j->n; i += 16) {
            s0 = vaddq_f32(s0, vld1q_f32(j->src + i));
            s1 = vaddq_f32(s1, vld1q_f32(j->src + i + 4));
            s2 = vaddq_f32(s2, vld1q_f32(j->src + i + 8));
            s3 = vaddq_f32(s3, vld1q_f32(j->src + i + 12));
        }
    j->out = vgetq_lane_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)), 0);
    return NULL;
}

static void bandwidth_report(void)
{
    printf("== DRAM read bandwidth (32 MiB per thread)\n");
    size_t n = 8u << 20;
    for (int threads = 1; threads <= 4; threads *= 2) {
        pthread_t th[4];
        bw_job job[4];
        for (int t = 0; t < threads; t++) {
            float *m = aligned_alloc(64, n * 4);
            if (!m) return;
            for (size_t i = 0; i < n; i++) m[i] = 1.0f;
            job[t] = (bw_job){m, n, 4, 0};
        }
        double t0 = now();
        for (int t = 0; t < threads; t++) pthread_create(&th[t], NULL, bw_worker, &job[t]);
        for (int t = 0; t < threads; t++) pthread_join(th[t], NULL);
        double s = now() - t0;
        printf("bandwidth threads=%d gb_s=%.2f\n", threads, (double)threads * n * 4 * 4 / s / 1e9);
        for (int t = 0; t < threads; t++) free((void *)job[t].src);
    }
}

/* the shape of the library's current kernel (4 rows x 8 cols, intrinsics), for comparison */
static void k4x8_intrin(int kc, const float *a, const float *b, float *c, int ldc)
{
    float32x4_t v[4][2];
    for (int r = 0; r < 4; r++) {
        v[r][0] = vld1q_f32(c + (long)r * ldc);
        v[r][1] = vld1q_f32(c + (long)r * ldc + 4);
    }
    for (int k = 0; k < kc; k++) {
        float32x4_t av = vld1q_f32(a), b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4);
        v[0][0] = vfmaq_laneq_f32(v[0][0], b0, av, 0); v[0][1] = vfmaq_laneq_f32(v[0][1], b1, av, 0);
        v[1][0] = vfmaq_laneq_f32(v[1][0], b0, av, 1); v[1][1] = vfmaq_laneq_f32(v[1][1], b1, av, 1);
        v[2][0] = vfmaq_laneq_f32(v[2][0], b0, av, 2); v[2][1] = vfmaq_laneq_f32(v[2][1], b1, av, 2);
        v[3][0] = vfmaq_laneq_f32(v[3][0], b0, av, 3); v[3][1] = vfmaq_laneq_f32(v[3][1], b1, av, 3);
        a += 4;
        b += 8;
    }
    for (int r = 0; r < 4; r++) {
        vst1q_f32(c + (long)r * ldc, v[r][0]);
        vst1q_f32(c + (long)r * ldc + 4, v[r][1]);
    }
}

static void run3x4x8(int kc, const float *a, const float *b, float *c, int ldc)
{
    for (int p = 0; p < 3; p++) k4x8_intrin(kc, a + (long)p * kc * 4, b, c + (long)p * 4 * ldc, ldc);
}

typedef void (*kern_fn)(int, const float *, const float *, float *, int);

static void kernel_report(void)
{
    printf("== 12x8 f32 micro-kernel shootout, one core, data in L1\n");
    const struct { const char *name; kern_fn fn; } k[] = {
        {"current-4x8-intrinsics", run3x4x8}, {"12x8-ldr-q", k12x8_q},
        {"12x8-d-x-ins", k12x8_dx}, {"12x8-d-x-ins-spread", k12x8_dxs}};
    const int kcs[] = {64, 128, 256};
    for (int s = 0; s < 3; s++) {
        int kc = kcs[s], ldc = 8;
        float *a = aligned_alloc(64, sizeof(float) * (12 * kc + 64));
        float *b = aligned_alloc(64, sizeof(float) * (8 * kc + 64));
        float c[96], ref[96], c0[96];
        for (int i = 0; i < 12 * kc + 64; i++) a[i] = (float)((i * 37 % 101) - 50) / 128.f;
        for (int i = 0; i < 8 * kc + 64; i++) b[i] = (float)((i * 53 % 97) - 48) / 128.f;
        for (int i = 0; i < 96; i++) c0[i] = ref[i] = (float)(i % 7);
        for (int r = 0; r < 12; r++)
            for (int j = 0; j < 8; j++) {
                double acc = ref[r * 8 + j];
                for (int q = 0; q < kc; q++)
                    acc += (double)a[(r / 4) * kc * 4 + q * 4 + r % 4] * b[q * 8 + j];
                ref[r * 8 + j] = (float)acc;
            }
        for (int i = 0; i < 4; i++) {
            memcpy(c, c0, sizeof(c));
            k[i].fn(kc, a, b, c, ldc);
            double err = 0;
            for (int q = 0; q < 96; q++) {
                double d = fabs(c[q] - ref[q]) / (fabs(ref[q]) + 1);
                if (d > err || d != d) err = d;
            }
            const int reps = 40000000 / (kc * 8);
            double best = 1e9;
            for (int r = 0; r < 5; r++) {
                memcpy(c, c0, sizeof(c));
                double t0 = now();
                for (int q = 0; q < reps; q++) k[i].fn(kc, a, b, c, ldc);
                double t = now() - t0;
                if (t < best) best = t;
            }
            printf("kernel=%s kc=%d gflops=%.2f err=%.1e ok=%d\n", k[i].name, kc,
                   2.0 * 96 * kc * reps / best / 1e9, err, err < 1e-4);
        }
        free(a);
        free(b);
    }
}

int main(void)
{
    for (int i = 0; i < 1024; i++) scratch[i] = 1e-8f * i;
    insn_report();
    fflush(stdout);
    kernel_report();
    fflush(stdout);
    latency_report();
    fflush(stdout);
    bandwidth_report();
    return 0;
}
