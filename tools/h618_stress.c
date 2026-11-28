/* h618_stress - randomized checks of the GEMM paths h618_test does not reach.
 *
 * Random shapes, strides, precisions, thread counts, cached and uncached, accumulate, bias and
 * ReLU, including batch sizes past the 1024-row A block; then LayerNorm at every width up to
 * 70, the weight-cache budget, and a GEMM in a forked child. Guard values around C catch
 * stray writes. Best run under AddressSanitizer:
 *
 *   cd csrc && gcc -O1 -g -fsanitize=address,undefined -pthread -I. h618_neon.c \
 *       ../tools/h618_stress.c -o h618_stress -lm && ./h618_stress
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif
#include "h618_neon.h"

static int checks, failures;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        checks++;                                                              \
        if (!(cond)) {                                                         \
            if (failures++ < 25) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } \
        }                                                                      \
    } while (0)

static int rnd(int lo, int hi) { return lo + rand() % (hi - lo + 1); }

/* values exactly representable in fp16 and bf16, so every precision has the same answer:
 * k/16 with |k| <= 15 */
static float value(void) { return (float)rnd(-15, 15) / 16.f; }

static uint16_t to_h(float f)
{
    uint32_t x;
    memcpy(&x, &f, 4);
    if ((x << 1) == 0) return (uint16_t)(x >> 16);
    int exp = (int)((x >> 23) & 0xff) - 127 + 15;
    return (uint16_t)(((x >> 16) & 0x8000u) | ((uint32_t)exp << 10) | ((x >> 13) & 0x3ffu));
}

static uint16_t to_bf(float f)
{
    uint32_t x;
    memcpy(&x, &f, 4);
    return (uint16_t)(x >> 16);
}

static void *store(const float *src, size_t n, int prec)
{
    void *out = malloc(n * (prec == H618_F32 ? 4 : 2));
    for (size_t i = 0; i < n; i++) {
        if (prec == H618_F32) ((float *)out)[i] = src[i];
        else ((uint16_t *)out)[i] = prec == H618_F16 ? to_h(src[i]) : to_bf(src[i]);
    }
    return out;
}

static void one_gemm(h618_ctx *ctx, int M, int N, int K, int iter)
{
    int ap = rnd(0, 2), bp = rnd(0, 3) ? ap : rnd(0, 2);
    int tb = rnd(0, 1), cached = rnd(0, 1), acc = rnd(0, 1), use_bias = rnd(0, 1), relu = rnd(0, 1);
    int lda = K + (rnd(0, 1) ? rnd(1, 5) : 0);
    int brows = tb ? N : K, bcols = tb ? K : N;
    int ldb = bcols + (rnd(0, 1) ? rnd(1, 5) : 0);
    int ldc = N + (rnd(0, 1) ? rnd(1, 5) : 0);
    /* exact allocations: AddressSanitizer sees any read past the last element */
    size_t asz = (size_t)(M - 1) * lda + K, bsz = (size_t)(brows - 1) * ldb + bcols;
    float *a = malloc(asz * 4), *b = malloc(bsz * 4);
    float *bias = malloc((size_t)N * 4);
    float *c = malloc((size_t)M * ldc * 4), *c0 = malloc((size_t)M * ldc * 4);
    for (size_t i = 0; i < asz; i++) a[i] = value();
    for (size_t i = 0; i < bsz; i++) b[i] = value();
    for (int i = 0; i < N; i++) bias[i] = value();
    /* accumulate adds into C; without it the columns past N are left alone or zeroed */
    for (size_t i = 0; i < (size_t)M * ldc; i++) c[i] = c0[i] = value();
    void *as = store(a, asz, ap), *bs = store(b, bsz, bp);

    int rc;
    if (cached) {
        rc = h618_wcache_pack(ctx, 7, N, K, bs, ldb, bp, tb);
        if (rc == H618_OK)
            rc = h618_wcache_gemm(ctx, 7, M, N, K, as, lda, ap, c, ldc, H618_F32, acc,
                                  use_bias ? bias : NULL, relu);
    } else {
        rc = h618_gemm(ctx, M, N, K, as, lda, ap, bs, ldb, bp, tb, c, ldc, H618_F32, acc,
                       use_bias ? bias : NULL, relu);
    }
    CHECK(rc == H618_OK, "rc=%d %s", rc, h618_last_error(ctx));

    int step = M > 64 ? M / 37 + 1 : 1;               /* sample the rows of big batches */
    double worst = 0;
    for (int m = 0; m < M; m += step)
        for (int n = 0; n < N; n++) {
            double s = 0;
            for (int k = 0; k < K; k++)
                s += (double)a[(size_t)m * lda + k] *
                     b[tb ? (size_t)n * ldb + k : (size_t)k * ldb + n];
            if (acc) s += c0[(size_t)m * ldc + n];
            if (use_bias) s += bias[n];
            if (relu && s < 0) s = 0;
            double d = fabs(c[(size_t)m * ldc + n] - s);
            if (d > worst || d != d) worst = d;
        }
    CHECK(worst < 2e-3, "iter %d M=%d N=%d K=%d ap=%d bp=%d tb=%d cached=%d acc=%d bias=%d relu=%d: err %g",
          iter, M, N, K, ap, bp, tb, cached, acc, use_bias, relu, worst);
    if (acc)                                          /* padding columns must be untouched */
        for (int m = 0; m < M; m++)
            for (int n = N; n < ldc; n++)
                CHECK(c[(size_t)m * ldc + n] == c0[(size_t)m * ldc + n], "wrote past N");
    free(a); free(b); free(bias); free(c); free(c0); free(as); free(bs);
}

static void layernorm_all(h618_ctx *ctx)
{
    for (int D = 1; D <= 70; D++) {
        float *x = malloc(4u * D * 2), *o = malloc(4u * D * 2), *w = malloc(4u * D), *bs = malloc(4u * D);
        for (int i = 0; i < 2 * D; i++) x[i] = value() * 3 + 1;
        for (int i = 0; i < D; i++) { w[i] = value() + 1; bs[i] = value(); }
        for (int with_w = 0; with_w <= 1; with_w++) {
            h618_layernorm(ctx, o, x, with_w ? w : NULL, with_w ? bs : NULL, 2, D, 1e-5f);
            double worst = 0;
            for (int r = 0; r < 2; r++) {
                double mean = 0, var = 0;
                for (int i = 0; i < D; i++) mean += x[r * D + i];
                mean /= D;
                for (int i = 0; i < D; i++) var += (x[r * D + i] - mean) * (x[r * D + i] - mean);
                var /= D;
                for (int i = 0; i < D; i++) {
                    double want = (x[r * D + i] - mean) / sqrt(var + 1e-5);
                    if (with_w) want = want * w[i] + bs[i];
                    double d = fabs(o[r * D + i] - want);
                    if (d > worst) worst = d;
                }
            }
            CHECK(worst < 2e-3, "layernorm D=%d weight=%d err %g", D, with_w, worst);
        }
        free(x); free(o); free(w); free(bs);
    }
}

static void cache_budget(void)
{
    h618_ctx *ctx = h618_open("max_cache_mb=5");
    float *w = calloc(1024 * 1024, 4);                 /* 4 MB packed */
    h618_stats st;
    CHECK(h618_wcache_pack(ctx, 1, 1024, 1024, w, 1024, H618_F32, 1) == H618_OK, "first fits");
    CHECK(h618_wcache_pack(ctx, 2, 1024, 1024, w, 1024, H618_F32, 1) == H618_ERR_NOMEM,
          "second must be refused: the budget is a total");
    CHECK(h618_wcache_owner(ctx, 1) == 0 && h618_wcache_owner(ctx, 2) == -1, "who is cached");
    CHECK(h618_wcache_pack(ctx, 1, 512, 1024, w, 1024, H618_F32, 1) == H618_OK, "replace own key");
    /* a refused replacement must not leave a half-made entry behind */
    CHECK(h618_wcache_pack(ctx, 1, 2048, 1024, w, 1024, H618_F32, 1) == H618_ERR_NOMEM, "too big");
    h618_get_stats(ctx, &st);
    CHECK(st.cache_entries == 0 && st.cache_bytes == 0, "entries=%lld bytes=%lld",
          st.cache_entries, st.cache_bytes);
    for (int i = 0; i < 400; i++)                      /* the 256-entry table still rotates */
        CHECK(h618_wcache_pack(ctx, 100 + i, 8, 8, w, 8, H618_F32, 1) == H618_OK, "small %d", i);
    h618_get_stats(ctx, &st);
    CHECK(st.cache_entries == 256, "entries=%lld", st.cache_entries);
    free(w);
    h618_close(ctx);
}

static void fork_check(void)
{
#ifndef _WIN32
    h618_ctx *ctx = h618_open("threads=4");
    int M = 128, N = 256, K = 256;
    float *a = calloc((size_t)M * K, 4), *b = calloc((size_t)N * K, 4), *c = calloc((size_t)M * N, 4);
    h618_gemm(ctx, M, N, K, a, K, 0, b, K, 0, 1, c, N, 0, 0, NULL, 0);
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        alarm(20);                                     /* a hang is the bug being tested */
        int rc = h618_gemm(ctx, M, N, K, a, K, 0, b, K, 0, 1, c, N, 0, 0, NULL, 0);
        h618_close(ctx);
        _exit(rc == H618_OK ? 0 : 1);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0, "GEMM in a forked child (status %d)", status);
    CHECK(h618_gemm(ctx, M, N, K, a, K, 0, b, K, 0, 1, c, N, 0, 0, NULL, 0) == H618_OK, "parent after fork");
    free(a); free(b); free(c);
    h618_close(ctx);
#endif
}

int main(int argc, char **argv)
{
    int iters = argc > 1 ? atoi(argv[1]) : 1500;
    srand(99);
    printf("%s\n", h618_build_info());
    h618_ctx *ctx = h618_open("max_cache_mb=256");
    for (int i = 0; i < iters; i++) {
        if (i % 97 == 0) h618_set_threads(ctx, rnd(1, 8));
        if (i % 211 == 0) h618_set_tiles(ctx, 4 * rnd(1, 24), 8 * rnd(1, 100), 16 * rnd(1, 20));
        int kind = i % 25;
        int M = kind == 0 ? rnd(1020, 2100) : kind < 3 ? rnd(60, 300) : rnd(1, 11);
        int N = kind == 0 ? rnd(1, 40) : kind == 1 ? rnd(180, 900) : rnd(1, 50);
        int K = kind == 0 ? rnd(1, 40) : kind == 2 ? rnd(250, 700) : rnd(1, 90);
        one_gemm(ctx, M, N, K, i);
    }
    layernorm_all(ctx);
    h618_close(ctx);
    cache_budget();
    fork_check();
    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
