/* One-row cached multiply, timed from C. argv: precision name, spin gap in microseconds. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "h618_neon.h"
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv)
{
    enum { N = 2048, K = 2048, REPS = 300 };
    const int gap_us = argc > 2 ? atoi(argv[2]) : 0;
    char opt[80];
    snprintf(opt, sizeof(opt), "threads=4,max_cache_mb=256%s", argc > 1 && !strcmp(argv[1], "wf16") ? ",wf16=1" : "");
    h618_ctx *ctx = h618_open(opt);
    float *a = malloc(sizeof(float) * K), *w = malloc(sizeof(float) * (size_t)N * K), *c = malloc(sizeof(float) * N);
    if (!ctx || !a || !w || !c) return 1;
    for (int k = 0; k < K; k++) a[k] = (float)rand() / (float)RAND_MAX - 0.5f;
    for (long i = 0; i < (long)N * K; i++) w[i] = (float)rand() / (float)RAND_MAX - 0.5f;
    if (h618_wcache_pack(ctx, 1, N, K, w, K, H618_F32, 1)) return 1;
    double wall = 0, inside = 0;
    for (int r = -20; r < REPS; r++) {
        if (gap_us) for (const double e = now() + gap_us * 1e-6; now() < e; ) { }   /* busy, like an interpreter */
        const double t0 = now();
        h618_wcache_gemm(ctx, 1, 1, N, K, a, K, H618_F32, c, N, H618_F32, 0, NULL, 0);
        const double t1 = now();
        h618_stats st;
        h618_get_stats(ctx, &st);
        if (r >= 0) { wall += t1 - t0; inside += st.total_us * 1e-6; }
    }
    printf("call_ms=%.3f inside_ms=%.3f", wall / REPS * 1e3, inside / REPS * 1e3);
    h618_close(ctx);
    return 0;
}
