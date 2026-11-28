/* bench_kernels - torch-free timing and correctness of the h618_neon kernels.
 *
 *   cd csrc && gcc -O3 -mcpu=cortex-a53 -pthread -fno-math-errno -I. \
 *       h618_neon.c ../bench/bench_kernels.c -o bench_kernels -lm
 *   ./bench_kernels [--quick] [threads ...]
 *
 * One "key=value" line per case, so runs can be diffed (bench/compare_kernels.py).
 * Layout matches nn.Linear: x[M,K] @ W^T where W is stored [N,K] (transpose_b=1).
 * GFLOP/s is 2*M*N*K / best time. err is the largest absolute difference from a
 * double precision reference, over rows 0..min(M,8)-1, divided by the largest
 * reference value (for f16 it includes the rounding of the inputs to fp16).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif
#include "h618_neon.h"

static double now_s(void)
{
#ifdef _WIN32
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
#endif
}

static float frand(void)
{
    return (float)((double)rand() / (double)RAND_MAX - 0.5);
}

/* inputs only need to be valid fp16 values here: round toward zero, normals only */
static uint16_t to_h(float f)
{
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xff) - 127 + 15;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7bffu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((x >> 13) & 0x3ffu));
}

static float from_h(uint16_t h)
{
    int exp = (h >> 10) & 0x1f;
    float v = exp ? ldexpf((float)(1024 + (h & 0x3ff)), exp - 25) : 0.f;
    return (h & 0x8000) ? -v : v;
}

static double budget = 0.25;

typedef struct {
    h618_ctx *ctx;
    int M, N, K, prec, cached;
    const void *a, *w;
    float *c;
} gcase;

static int run_once(const gcase *g)
{
    if (g->cached)
        return h618_wcache_gemm(g->ctx, 1, g->M, g->N, g->K, g->a, g->K, g->prec,
                                g->c, g->N, H618_F32, 0, NULL, 0);
    return h618_gemm(g->ctx, g->M, g->N, g->K, g->a, g->K, g->prec, g->w, g->K, g->prec, 1,
                     g->c, g->N, H618_F32, 0, NULL, 0);
}

static double best_time(const gcase *g)
{
    double best = 1e30, spent = 0.0;
    int reps = 0;
    if (run_once(g) != H618_OK) return -1.0;          /* warm up */
    while (reps < 3 || spent < budget) {
        double t0 = now_s();
        run_once(g);
        double t = now_s() - t0;
        if (t < best) best = t;
        spent += t;
        if (++reps >= 2000) break;
    }
    return best;
}

static void gemm_cases(h618_ctx *ctx, int threads, int N, int K, const int *Ms, int nM)
{
    int maxM = 0;
    for (int i = 0; i < nM; i++) if (Ms[i] > maxM) maxM = Ms[i];
    float *a = malloc(sizeof(float) * (size_t)maxM * K), *w = malloc(sizeof(float) * (size_t)N * K);
    uint16_t *ah = malloc(2 * (size_t)maxM * K), *wh = malloc(2 * (size_t)N * K);
    float *c = malloc(sizeof(float) * (size_t)maxM * N);
    double *ref32 = malloc(sizeof(double) * 8 * (size_t)N);
    double *ref16 = malloc(sizeof(double) * 8 * (size_t)N);
    if (!a || !w || !ah || !wh || !c || !ref32 || !ref16) { printf("error=oom\n"); exit(1); }
    for (size_t i = 0; i < (size_t)maxM * K; i++) { a[i] = frand(); ah[i] = to_h(a[i]); }
    for (size_t i = 0; i < (size_t)N * K; i++) { w[i] = frand(); wh[i] = to_h(w[i]); }
    for (int r = 0; r < 8 && r < maxM; r++)
        for (int n = 0; n < N; n++) {
            double s = 0, sh = 0;
            for (int k = 0; k < K; k++) {
                s += (double)a[(size_t)r * K + k] * w[(size_t)n * K + k];
                sh += (double)from_h(ah[(size_t)r * K + k]) * from_h(wh[(size_t)n * K + k]);
            }
            ref32[(size_t)r * N + n] = s;
            ref16[(size_t)r * N + n] = sh;
        }

    for (int prec = H618_F32; prec <= H618_F16; prec++) {
        const void *ap = prec == H618_F32 ? (const void *)a : (const void *)ah;
        const void *wp = prec == H618_F32 ? (const void *)w : (const void *)wh;
        const double *ref = prec == H618_F32 ? ref32 : ref16;
        for (int cached = 0; cached <= 1; cached++) {
            h618_wcache_clear(ctx);
            if (cached && h618_wcache_pack(ctx, 1, N, K, wp, K, prec, 1) != H618_OK) {
                printf("error=pack %s\n", h618_last_error(ctx));
                continue;
            }
            for (int i = 0; i < nM; i++) {
                gcase g = {ctx, Ms[i], N, K, prec, cached, ap, wp, c};
                double t = best_time(&g);
                double err = 0, mx = 0;
                int rows = Ms[i] < 8 ? Ms[i] : 8;
                for (size_t j = 0; j < (size_t)rows * N; j++) {
                    double d = fabs((double)c[j] - ref[j]);
                    if (d > err || d != d) err = d;
                    if (fabs(ref[j]) > mx) mx = fabs(ref[j]);
                }
                printf("case=gemm prec=%s path=%s M=%d N=%d K=%d threads=%d ms=%.4f gflops=%.3f err=%.2e\n",
                       prec == H618_F32 ? "f32" : "f16", cached ? "cached" : "uncached",
                       Ms[i], N, K, threads, t * 1e3, t > 0 ? 2.0 * Ms[i] * N * K / t / 1e9 : 0.0,
                       err / (mx > 0 ? mx : 1));
                fflush(stdout);
            }
        }
    }
    h618_wcache_clear(ctx);
    free(a); free(w); free(ah); free(wh); free(c); free(ref32); free(ref16);
}

static void layernorm_check(h618_ctx *ctx)
{
    const int widths[] = {3, 4, 5, 127, 197, 512, 514};
    for (int t = 0; t < 7; t++) {
        int D = widths[t], rows = 3;
        float *x = malloc(sizeof(float) * (size_t)D * rows), *o = malloc(sizeof(float) * (size_t)D * rows);
        float *wt = malloc(sizeof(float) * D), *bs = malloc(sizeof(float) * D);
        for (int i = 0; i < D * rows; i++) x[i] = frand() * 4 + 1;
        for (int i = 0; i < D; i++) { wt[i] = 1 + frand(); bs[i] = frand(); }
        h618_layernorm(ctx, o, x, wt, bs, rows, D, 1e-5f);
        double err = 0;
        for (int r = 0; r < rows; r++) {
            double mean = 0, var = 0;
            for (int i = 0; i < D; i++) mean += x[r * D + i];
            mean /= D;
            for (int i = 0; i < D; i++) var += (x[r * D + i] - mean) * (x[r * D + i] - mean);
            var /= D;
            for (int i = 0; i < D; i++) {
                double want = (x[r * D + i] - mean) / sqrt(var + 1e-5) * wt[i] + bs[i];
                double d = fabs(o[r * D + i] - want);
                if (d > err || d != d) err = d;
            }
        }
        printf("case=layernorm D=%d err=%.2e ok=%d\n", D, err, err < 1e-3);
        free(x); free(o); free(wt); free(bs);
    }
}

int main(int argc, char **argv)
{
    int threads[16], nt = 0, quick = 0;
    const char *extra = "";         /* e.g. --opts "no12=1 kc=384 nc=512" */
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--quick")) quick = 1;
        else if (!strcmp(argv[i], "--opts") && i + 1 < argc) extra = argv[++i];
        else if (atoi(argv[i]) > 0 && nt < 16) threads[nt++] = atoi(argv[i]);
    }
    if (!nt) threads[nt++] = 1;
    if (quick) budget = 0.05;
    srand(1234);
    printf("# %s\n", h618_build_info());
    h618_ctx *def = h618_open(NULL);
    h618_stats st;
    h618_get_stats(def, &st);
    printf("case=default threads=%d\n", st.threads);
    layernorm_check(def);
    h618_close(def);

    const int all_M[] = {1, 2, 3, 4, 8, 16, 32, 64, 128, 256};
    const int quick_M[] = {1, 4, 32, 128};
    for (int i = 0; i < nt; i++) {
        char opt[256];
        snprintf(opt, sizeof(opt), "threads=%d,max_cache_mb=256 %s", threads[i], extra);
        h618_ctx *ctx = h618_open(opt);
        if (!ctx) return 1;
        gemm_cases(ctx, threads[i], 1024, 1024, quick ? quick_M : all_M, quick ? 4 : 10);
        if (!quick) {
            const int few[] = {1, 8, 64};
            gemm_cases(ctx, threads[i], 3072, 768, few, 3);     /* transformer FFN */
        }
        h618_close(ctx);
    }
    return 0;
}
