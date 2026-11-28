/* Does a batch-of-1 multiply scale across cores through the library? Times the same calls at
 * 1, 2 and 4 threads and reports which CPUs the process's threads last ran on.
 *   gcc -O2 -I../csrc -o thread_diag thread_diag.c -L../csrc -lh618_neon -Wl,-rpath,'$ORIGIN/../csrc' -lm */
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "h618_neon.h"

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static void where(void)
{
    DIR *d = opendir("/proc/self/task");
    struct dirent *e;
    printf(" last_cpus=");
    while (d && (e = readdir(d))) {
        char path[300], line[1024];
        if (e->d_name[0] == '.') continue;
        snprintf(path, sizeof(path), "/proc/self/task/%s/stat", e->d_name);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        if (fgets(line, sizeof(line), f)) {
            char *p = strrchr(line, ')');
            int field = 2, cpu = -1;
            for (char *t = p ? strtok(p + 1, " ") : NULL; t; t = strtok(NULL, " "))
                if (++field == 39) { cpu = atoi(t); break; }
            printf("%d,", cpu);
        }
        fclose(f);
    }
    if (d) closedir(d);
}

int main(void)
{
    enum { N = 2048, K = 2048 };
    float *a = malloc(sizeof(float) * K), *w = malloc(sizeof(float) * (size_t)N * K);
    float *c = malloc(sizeof(float) * N), *scales = malloc(sizeof(float) * N);
    int8_t *packed = malloc((size_t)N * K);
    if (!a || !w || !c || !scales || !packed) return 1;
    for (int k = 0; k < K; k++) a[k] = (float)rand() / (float)RAND_MAX - 0.5f;
    for (long i = 0; i < (long)N * K; i++) w[i] = (float)rand() / (float)RAND_MAX - 0.5f;
    for (int threads = 1; threads <= 4; threads *= 2) {
        char opt[64];
        snprintf(opt, sizeof(opt), "threads=%d,max_cache_mb=256", threads);
        h618_ctx *ctx = h618_open(opt);
        if (!ctx || h618_i8_pack(ctx, N, K, w, N, 0, packed, scales)
            || h618_wcache_pack(ctx, 1, N, K, w, N, H618_F32, 0)) return 1;
        for (int kind = 0; kind < 2; kind++) {
            for (int gap_us = 0; gap_us <= 2000; gap_us += 2000) {   /* back to back, spaced */
                double busy = 0;
                const int reps = 200;
                for (int r = -10; r < reps; r++) {
                    if (gap_us) {
                        struct timespec s = {0, gap_us * 1000L};
                        nanosleep(&s, NULL);
                    }
                    const double t0 = now();
                    if (kind == 0) h618_i8_gemm(ctx, 1, N, K, a, K, packed, scales, c, N, NULL, 0);
                    else h618_wcache_gemm(ctx, 1, 1, N, K, a, K, H618_F32, c, N, H618_F32, 0, NULL, 0);
                    if (r >= 0) busy += now() - t0;
                }
                printf("C %s threads=%d gap_us=%d ms=%.3f", kind ? "f32 " : "int8", threads, gap_us,
                       busy / reps * 1e3);
                where();
                printf("\n");
                fflush(stdout);
            }
        }
        h618_close(ctx);
    }
    return 0;
}
