/* h618_test - self-check for the h618_neon CPU kernel library.
 *
 * Runs on any machine (x86 development box included): the reference results are computed
 * with a plain triple loop in double precision, so the same binary validates the NEON and
 * the scalar path. Build with `sh csrc/build.sh test`.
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

static int failures;
static int checks;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        checks++;                                                              \
        if (!(cond)) {                                                         \
            failures++;                                                        \
            printf("FAIL %s:%d  ", __FILE__, __LINE__);                        \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
        }                                                                      \
    } while (0)

static double now_s(void)
{
#ifdef _WIN32
    static double freq = 0.0;
    LARGE_INTEGER c;
    if (freq == 0.0) {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        freq = (double)f.QuadPart;
    }
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / freq;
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

/* ---- half precision helpers (mirror of the ones inside the library) ---- */
static uint16_t to_h(float f)
{
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xff) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) return (uint16_t)(sign | 0x7c00u | (man ? 0x200u : 0u));
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000u;
        int shift = 14 - exp;
        uint32_t r = man >> shift;
        if ((man >> (shift - 1)) & 1u) r++;
        return (uint16_t)(sign | r);
    }
    uint32_t r = ((uint32_t)exp << 10) | (man >> 13);
    if ((man >> 12) & 1u) r++;
    return (uint16_t)(sign | r);
}

static float from_h(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t out;
    if (exp == 0) {
        if (man == 0) {
            out = sign;
        } else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) { man <<= 1; exp--; }
            man &= 0x3ffu;
            out = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (man << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static uint16_t to_bf(float f)
{
    uint32_t x;
    memcpy(&x, &f, 4);
    x += 0x7fffu + ((x >> 16) & 1u);          /* round to nearest even */
    return (uint16_t)(x >> 16);
}

static float from_bf(uint16_t h)
{
    uint32_t x = (uint32_t)h << 16;
    float f;
    memcpy(&f, &x, 4);
    return f;
}

static float get_f32(const void *p, size_t i, int prec)
{
    if (prec == H618_F32) return ((const float *)p)[i];
    if (prec == H618_F16) return from_h(((const uint16_t *)p)[i]);
    return from_bf(((const uint16_t *)p)[i]);
}

static void *make_matrix(int rows, int cols, int prec, float lo, float hi)
{
    size_t n = (size_t)rows * (size_t)cols;
    void *p = malloc(n * 4);
    for (size_t i = 0; i < n; i++) {
        float v = lo + (hi - lo) * (((float)rand() / (float)RAND_MAX));
        ((float *)p)[i] = v;
    }
    if (prec == H618_F32) return p;
    uint16_t *h = (uint16_t *)malloc(n * 2);
    for (size_t i = 0; i < n; i++)
        h[i] = (prec == H618_F16) ? to_h(((float *)p)[i]) : to_bf(((float *)p)[i]);
    free(p);
    return h;
}

/* ---- GEMM ---------------------------------------------------------------- */
static void test_gemm(h618_ctx *ctx, int M, int N, int K, int a_prec, int b_prec,
                      int transpose_b, int with_bias, int with_relu)
{
    float *a = (float *)make_matrix(M, K, a_prec, -1.f, 1.f);
    float *b = (float *)make_matrix(transpose_b ? N : K, transpose_b ? K : N,
                                    b_prec, -1.f, 1.f);
    float *bias = NULL;
    if (with_bias) {
        bias = (float *)malloc(sizeof(float) * (size_t)N);
        for (int j = 0; j < N; j++) bias[j] = frand();
    }
    float *c = (float *)malloc(sizeof(float) * (size_t)M * (size_t)N);
    for (int i = 0; i < M * N; i++) c[i] = -12345.f;      /* must be fully written */

    int rc = h618_gemm(ctx, M, N, K, a, K, a_prec, b, transpose_b ? K : N, b_prec,
                       transpose_b, c, N, H618_F32, 0, bias, with_relu);
    CHECK(rc == H618_OK, "gemm rc=%d M=%d N=%d K=%d", rc, M, N, K);

    double worst = 0.0, worst_exp = 0.0, worst_got = 0.0;
    int worst_i = -1;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            double acc = 0.0, mag = 0.0;
            for (int k = 0; k < K; k++) {
                double av = get_f32(a, (size_t)i * K + k, a_prec);
                double bv = get_f32(b, transpose_b ? (size_t)j * K + k : (size_t)k * N + j,
                                    b_prec);
                acc += av * bv;
                mag += fabs(av * bv);
            }
            if (with_bias) acc += bias[j];
            if (with_relu && acc < 0) acc = 0.0;
            double got = c[(size_t)i * N + j];
            double err = fabs(got - acc) / (1.0 + mag);
            if (err > worst) {
                worst = err;
                worst_i = i * N + j;
                worst_exp = acc;
                worst_got = got;
            }
        }
    }
    /* the reference reads the stored (f16/bf16 rounded) values, so the only error left is
     * float32 accumulation order - measured against the sum of |products| */
    double tol = (a_prec == H618_F32 && b_prec == H618_F32) ? 1e-5 : 2e-5;
    CHECK(worst < tol, "gemm M=%d N=%d K=%d a=%d b=%d tb=%d bias=%d relu=%d rel_err=%.3e "
          "at %d (got %.6f want %.6f)",
          M, N, K, a_prec, b_prec, transpose_b, with_bias, with_relu, worst, worst_i,
          worst_got, worst_exp);
    free(a);
    free(b);
    free(bias);
    free(c);
}

static void test_gemm_shapes(h618_ctx *ctx)
{
    static const int shapes[][3] = {
        {1, 1, 1}, {1, 8, 1}, {4, 8, 4}, {3, 5, 7}, {7, 9, 3},
        {8, 8, 8}, {64, 192, 256}, {65, 193, 257}, {63, 191, 255},
        {128, 384, 512}, {17, 9, 1024}, {200, 100, 130}, {129, 65, 260},
    };
    int n = (int)(sizeof(shapes) / sizeof(shapes[0]));
    for (int i = 0; i < n; i++) {
        int M = shapes[i][0], N = shapes[i][1], K = shapes[i][2];
        test_gemm(ctx, M, N, K, H618_F32, H618_F32, 0, 0, 0);
        test_gemm(ctx, M, N, K, H618_F32, H618_F32, 1, 1, 1);
        test_gemm(ctx, M, N, K, H618_F32, H618_F16, 0, 0, 0);
        test_gemm(ctx, M, N, K, H618_F16, H618_F16, 0, 1, 0);
        test_gemm(ctx, M, N, K, H618_F32, H618_BF16, 0, 0, 1);
        test_gemm(ctx, M, N, K, H618_BF16, H618_F32, 0, 0, 0);
    }
}

/* ---- cached weights ------------------------------------------------------ */
static void test_wcache(h618_ctx *ctx)
{
    const int M = 33, N = 130, K = 300;
    float *a = (float *)make_matrix(M, K, H618_F32, -1.f, 1.f);
    float *b = (float *)make_matrix(N, K, H618_F32, -1.f, 1.f);   /* transposed storage */
    float *ref = (float *)calloc((size_t)M * N, sizeof(float));
    float *got = (float *)calloc((size_t)M * N, sizeof(float));

    int rc = h618_wcache_gemm(ctx, 7, M, N, K, a, K, H618_F32, got, N, H618_F32, 0, NULL, 0);
    CHECK(rc == H618_ERR_STATE, "wcache_gemm before pack should fail, rc=%d", rc);

    rc = h618_wcache_pack(ctx, 7, N, K, b, K, H618_F32, 1);
    CHECK(rc == H618_OK, "wcache_pack rc=%d (%s)", rc, h618_last_error(ctx));
    rc = h618_wcache_pack(ctx, 7, N, K, b, K, H618_F32, 1);      /* second time: hit */
    CHECK(rc == H618_OK, "wcache_pack again rc=%d", rc);

    rc = h618_gemm(ctx, M, N, K, a, K, H618_F32, b, K, H618_F32, 1, ref, N, H618_F32, 0,
                   NULL, 0);
    CHECK(rc == H618_OK, "reference gemm rc=%d", rc);
    rc = h618_wcache_gemm(ctx, 7, M, N, K, a, K, H618_F32, got, N, H618_F32, 0, NULL, 0);
    CHECK(rc == H618_OK, "wcache_gemm rc=%d", rc);

    double worst = 0.0;
    for (int i = 0; i < M * N; i++) {
        double err = fabs(got[i] - ref[i]) / (1.0 + fabs(ref[i]));
        if (err > worst) worst = err;
    }
    CHECK(worst < 1e-6, "cached gemm differs from direct gemm: %.3e", worst);

    h618_stats st;
    h618_get_stats(ctx, &st);
    CHECK(st.cache_entries >= 1, "cache should hold one packed weight, has %lld",
          st.cache_entries);
    CHECK(st.cache_bytes > 0, "cache_bytes = %lld", st.cache_bytes);

    rc = h618_wcache_drop(ctx, 7);
    CHECK(rc == H618_OK, "wcache_drop rc=%d", rc);
    h618_get_stats(ctx, &st);
    CHECK(st.cache_entries == 0, "cache should be empty, has %lld entries", st.cache_entries);
    free(a);
    free(b);
    free(ref);
    free(got);
}

/* ---- cached f16 weights: the panels follow the build's panel format ------ */
static void test_wcache_f16(h618_ctx *ctx)
{
    const int M = 17, N = 130, K = 300;
    /* what ops.linear does for an f16 weight: both operands stored as f16 */
    void *a = make_matrix(M, K, H618_F16, -1.f, 1.f);
    void *b = make_matrix(N, K, H618_F16, -1.f, 1.f);      /* transposed storage */
    float *ref = (float *)calloc((size_t)M * N, sizeof(float));
    float *got = (float *)calloc((size_t)M * N, sizeof(float));

    long long f32sz = h618_wcache_size(ctx, N, K);
    long long sz = h618_wcache_size_prec(ctx, N, K, H618_F16);
    int pp = h618_panel_prec(H618_F16);
    CHECK(sz > 0 && (pp == H618_F16 ? sz * 2 == f32sz : sz == f32sz),
          "f16 weight packs into %lld floats, panels=%s (float32 panels: %lld)",
          sz, pp == H618_F16 ? "f16" : "f32", f32sz);

    int rc = h618_gemm(ctx, M, N, K, a, K, H618_F16, b, K, H618_F16, 1, ref, N, H618_F32, 0,
                       NULL, 0);
    CHECK(rc == H618_OK, "f16 reference gemm rc=%d (%s)", rc, h618_last_error(ctx));
    rc = h618_wcache_pack(ctx, 8, N, K, b, K, H618_F16, 1);
    CHECK(rc == H618_OK, "f16 wcache_pack rc=%d (%s)", rc, h618_last_error(ctx));
    rc = h618_wcache_gemm(ctx, 8, M, N, K, a, K, H618_F16, got, N, H618_F32, 0, NULL, 0);
    CHECK(rc == H618_OK, "f16 wcache_gemm rc=%d (%s)", rc, h618_last_error(ctx));

    double worst = 0.0;
    for (int i = 0; i < M * N; i++) {
        double err = fabs(got[i] - ref[i]) / (1.0 + fabs(ref[i]));
        if (err > worst) worst = err;
    }
    CHECK(worst < 1e-6, "f16 cached gemm differs from a direct f16 gemm: %.3e", worst);

    /* export, then import and adopt it again: the panels must survive the round trip */
    long long cap = h618_wcache_size(ctx, N, K);
    float *blob = (float *)malloc((size_t)cap * sizeof(float));
    long long n = h618_wcache_export(ctx, 8, blob, cap);
    CHECK(n == sz, "f16 export is %lld floats (want %lld)", n, sz);
    h618_wcache_drop(ctx, 8);
    rc = h618_wcache_import(ctx, 8, N, K, H618_F16, 1, blob, n - 1);
    CHECK(rc == H618_ERR_INVAL, "import must reject a blob of the wrong size, rc=%d", rc);
    rc = h618_wcache_import(ctx, 8, N, K, H618_F16, 1, blob, n);
    CHECK(rc == H618_OK, "f16 import rc=%d (%s)", rc, h618_last_error(ctx));

    float *own = (float *)malloc((size_t)n * sizeof(float));   /* adopted panels stay put */
    memcpy(own, blob, (size_t)n * sizeof(float));
    free(blob);
    rc = h618_wcache_adopt(ctx, 8, N, K, H618_F16, 1, own, n, 0xABCDEF);
    CHECK(rc == H618_OK, "f16 adopt rc=%d (%s)", rc, h618_last_error(ctx));
    CHECK(h618_wcache_owner(ctx, 8) == 0xABCDEF, "adopted panels report their owner");

    float *again = (float *)calloc((size_t)M * N, sizeof(float));
    rc = h618_wcache_gemm(ctx, 8, M, N, K, a, K, H618_F16, again, N, H618_F32, 0, NULL, 0);
    CHECK(rc == H618_OK, "gemm from the adopted f16 panels rc=%d", rc);
    CHECK(memcmp(got, again, sizeof(float) * (size_t)M * N) == 0,
          "imported f16 panels give bitwise the packed result");
    h618_wcache_drop(ctx, 8);                 /* let go before freeing the panels */
    free(own);
    free(again);
    free(ref);
    free(got);
    free(a);
    free(b);
}

/* ---- INT8 linear --------------------------------------------------------- */
/* the reference quantizes the same way in plain C, so the integer sums must agree exactly */
static void ref_quant(const float *x, long step, int n, int *q, float *scale)
{
    float top = 0.f;
    for (int i = 0; i < n; i++) if (fabsf(x[i * step]) > top) top = fabsf(x[i * step]);
    const float inv = top > 1e-30f ? 127.f / top : 0.f;
    for (int i = 0; i < n; i++) q[i] = (int)lrintf(x[i * step] * inv);
    *scale = top > 1e-30f ? top / 127.f : 0.f;
}

static void test_int8(int threads)
{
    char opt[32];
    snprintf(opt, sizeof(opt), "threads=%d", threads);
    h618_ctx *ctx = h618_open(opt);
    CHECK(ctx != NULL, "open for int8");
    if (!ctx) return;
    static const int Ms[] = {1, 2, 3, 7, 33, 300};
    static const int NK[][2] = {{1, 1}, {7, 3}, {8, 8}, {9, 13}, {130, 255}, {64, 257},
                                {200, 700}, {1024, 512}};
    for (int s = 0; s < (int)(sizeof(NK) / sizeof(NK[0])); s++) {
        const int N = NK[s][0], K = NK[s][1], tw = s & 1;
        const int N8 = (N + 7) & ~7;
        float *w = (float *)make_matrix(N, K, H618_F32, -1.f, 1.f);   /* any layout */
        float *bias = (float *)make_matrix(1, N, H618_F32, -1.f, 1.f);
        const long long bytes = h618_i8_size(N, K);
        CHECK(bytes == (long long)N8 * ((K + 7) & ~7), "i8 size N=%d K=%d", N, K);
        int8_t *packed = (int8_t *)malloc((size_t)bytes + 1);
        float *scales = (float *)malloc(sizeof(float) * (size_t)(N8 + 1));
        packed[bytes] = 99;
        scales[N8] = 123.f;
        CHECK(h618_i8_pack(ctx, N, K, w, tw ? K : N, tw, packed, scales) == H618_OK, "i8 pack");
        CHECK(packed[bytes] == 99 && scales[N8] == 123.f, "i8 pack stays inside its buffers");
        int *qw = (int *)malloc(sizeof(int) * (size_t)N * K);
        float *sw = (float *)malloc(sizeof(float) * (size_t)N);
        int *tmp = (int *)malloc(sizeof(int) * (size_t)K);
        for (int j = 0; j < N; j++) {
            ref_quant(tw ? w + (long)j * K : w + j, tw ? 1 : N, K, tmp, &sw[j]);
            for (int k = 0; k < K; k++) qw[(long)j * K + k] = tmp[k];
        }
        for (int m = 0; m < (int)(sizeof(Ms) / sizeof(Ms[0])); m++) {
            const int M = Ms[m], relu = m & 1, with_bias = (m >> 1) & 1;
            const int lda = K + (m % 3), ldc = N + (m % 2) * 3;
            float *a = (float *)make_matrix(M, lda, H618_F32, -2.f, 2.f);
            float *c = (float *)malloc(sizeof(float) * (size_t)M * ldc);
            for (long i = 0; i < (long)M * ldc; i++) c[i] = 777.f;
            int rc = h618_i8_gemm(ctx, M, N, K, a, lda, packed, scales, c, ldc,
                                  with_bias ? bias : NULL, relu);
            double worst = 0.0;
            int spill = 0;
            for (int i = 0; i < M && rc == H618_OK; i++) {
                float sa;
                ref_quant(a + (long)i * lda, 1, K, tmp, &sa);
                for (int j = 0; j < N; j++) {
                    long long sum = 0;
                    for (int k = 0; k < K; k++) sum += (long long)tmp[k] * qw[(long)j * K + k];
                    float v = (float)sum * (sw[j] * sa);
                    if (with_bias) v += bias[j];
                    if (relu && v < 0) v = 0;
                    double e = fabs(c[(long)i * ldc + j] - v) / (1.0 + fabs(v));
                    if (e > worst) worst = e;
                }
                for (int j = N; j < ldc; j++) spill += c[(long)i * ldc + j] != 777.f;
            }
            CHECK(rc == H618_OK && worst < 1e-6 && !spill,
                  "i8 M=%d N=%d K=%d tw=%d relu=%d rc=%d err=%.2e spill=%d",
                  M, N, K, tw, relu, rc, worst, spill);
            free(a);
            free(c);
        }
        free(w); free(bias); free(packed); free(scales); free(qw); free(sw); free(tmp);
    }
    /* zero rows give zeros; a row with Inf or NaN must not turn into plausible numbers */
    {
        enum { N = 16, K = 24 };
        float w[N * K], a[4 * K], c[4 * N], scales[N];
        int8_t packed[N * K];
        for (int i = 0; i < N * K; i++) w[i] = 1.f;
        for (int i = 0; i < 4 * K; i++) a[i] = 1.f;
        for (int i = 0; i < K; i++) a[i] = 0.f;
        a[K + 5] = INFINITY;                     /* inside the vector part */
        a[2 * K + K - 1] = NAN;
        CHECK(h618_i8_pack(ctx, N, K, w, N, 0, packed, scales) == H618_OK, "i8 pack ones");
        CHECK(h618_i8_gemm(ctx, 4, N, K, a, K, packed, scales, c, N, NULL, 0) == H618_OK,
              "i8 special rows");
        CHECK(c[0] == 0.f && c[N - 1] == 0.f, "i8 zero row");
        CHECK(isnan(c[N]) && isnan(c[2 * N]), "i8 non-finite rows give NaN");
        CHECK(fabsf(c[3 * N] - (float)K) < 1e-3f, "i8 neighbour row is unaffected");
        w[3] = NAN;
        CHECK(h618_i8_pack(ctx, N, K, w, N, 0, packed, scales) == H618_ERR_INVAL,
              "i8 refuses a non-finite weight");
        CHECK(h618_i8_size(8, 131073) == 0 && h618_i8_size(0, 8) == 0, "i8 shape limits");
    }
    h618_close(ctx);
}

/* ---- weight-only fp16 (option wf16=1) ------------------------------------ */
/* multiples of 1/256 in [-4, 4) are exact in fp16, so a cached fp16 weight must reproduce the
 * fp32 result: anything else is an indexing or conversion bug, not rounding */
static float exact_f16_value(void)
{
    return (float)(rand() % 2048 - 1024) / 256.f;
}

static void test_wf16(int threads)
{
    char opt[64];
    snprintf(opt, sizeof(opt), "wf16=1,threads=%d,max_cache_mb=256", threads);
    h618_ctx *ctx = h618_open(opt);
    CHECK(ctx != NULL, "open with wf16");
    if (!ctx) return;
    const int fml = h618_panel_prec(H618_F16) == H618_F16;     /* FML builds ignore wf16 */
    static const int Ms[] = {1, 2, 3, 4, 5, 11, 12, 13, 25, 300};
    static const int NK[][2] = {{1, 1}, {7, 3}, {8, 4}, {9, 5}, {130, 255}, {64, 257},
                                {200, 700}, {1024, 256}};
    for (int s = 0; s < (int)(sizeof(NK) / sizeof(NK[0])); s++) {
        const int N = NK[s][0], K = NK[s][1], tb = s & 1;
        float *b = (float *)malloc(sizeof(float) * (size_t)N * K);
        float *bias = (float *)malloc(sizeof(float) * (size_t)N);
        for (long i = 0; i < (long)N * K; i++) b[i] = exact_f16_value();
        for (int j = 0; j < N; j++) bias[j] = exact_f16_value();
        CHECK(h618_wcache_pack(ctx, 77, N, K, b, tb ? K : N, H618_F32, tb) == H618_OK,
              "wf16 pack N=%d K=%d", N, K);
        if (!fml)
            CHECK(h618_ctx_panel_prec(ctx, H618_F32) == H618_F16, "wf16 panels are fp16");
        for (int m = 0; m < (int)(sizeof(Ms) / sizeof(Ms[0])); m++) {
            const int M = Ms[m], relu = m & 1;
            float *a = (float *)make_matrix(M, K, H618_F32, -1.f, 1.f);
            float *c = (float *)malloc(sizeof(float) * (size_t)M * N);
            int rc = h618_wcache_gemm(ctx, 77, M, N, K, a, K, H618_F32, c, N, H618_F32, 0,
                                      bias, relu);
            double worst = 0.0;
            for (int i = 0; i < M && rc == H618_OK; i++)
                for (int j = 0; j < N; j++) {
                    double v = bias[j];
                    for (int k = 0; k < K; k++)
                        v += (double)a[(long)i * K + k] *
                             b[tb ? (long)j * K + k : (long)k * N + j];
                    if (relu && v < 0) v = 0;
                    double e = fabs(c[(long)i * N + j] - v) / (1.0 + fabs(v));
                    if (e > worst) worst = e;
                }
            CHECK(rc == H618_OK && worst < 1e-4, "wf16 M=%d N=%d K=%d tb=%d relu=%d rc=%d err=%.2e",
                  M, N, K, tb, relu, rc, worst);
            free(a);
            free(c);
        }
        /* the blob is half the size, and adopted panels work where they lie */
        long long sz = h618_wcache_size_prec(ctx, N, K, H618_F32);
        if (!fml)
            CHECK(sz > 0 && sz <= h618_wcache_size(ctx, N, K) / 2 + 1, "wf16 blob is half size");
        float *blob = (float *)malloc((size_t)sz * sizeof(float));
        CHECK(h618_wcache_export(ctx, 77, blob, sz) == sz, "wf16 export");
        h618_wcache_drop(ctx, 77);
        CHECK(h618_wcache_adopt(ctx, 77, N, K, H618_F32, tb, blob, sz, 1) == H618_OK,
              "wf16 adopt (%s)", h618_last_error(ctx));
        h618_wcache_drop(ctx, 77);
        free(blob);
        free(b);
        free(bias);
    }
    /* retiling must not grow kc past the widened panel that wf16 keeps on the stack */
    if (!fml) {
        CHECK(h618_set_tiles(ctx, 128, 256, 2048) == H618_ERR_INVAL,
              "wf16 refuses kc above its limit");
        CHECK(h618_set_tiles(ctx, 128, 256, 1024) == H618_OK, "wf16 accepts kc at its limit");
        const int M = 12, N = 40, K = 2500;
        float *a = (float *)make_matrix(M, K, H618_F32, -1.f, 1.f);
        float *b = (float *)malloc(sizeof(float) * (size_t)N * K);
        float *c = (float *)malloc(sizeof(float) * (size_t)M * N);
        for (long i = 0; i < (long)N * K; i++) b[i] = exact_f16_value();
        int rc = h618_wcache_pack(ctx, 78, N, K, b, N, H618_F32, 0);
        if (rc == H618_OK)
            rc = h618_wcache_gemm(ctx, 78, M, N, K, a, K, H618_F32, c, N, H618_F32, 0, NULL, 0);
        double worst = 0.0;
        for (int i = 0; i < M && rc == H618_OK; i++)
            for (int j = 0; j < N; j++) {
                double v = 0.0;
                for (int k = 0; k < K; k++) v += (double)a[(long)i * K + k] * b[(long)k * N + j];
                double e = fabs(c[(long)i * N + j] - v) / (1.0 + fabs(v));
                if (e > worst) worst = e;
            }
        CHECK(rc == H618_OK && worst < 1e-4, "wf16 at kc=1024 rc=%d err=%.2e", rc, worst);
        free(a);
        free(b);
        free(c);
    }
    h618_close(ctx);
}

/* ---- element-wise -------------------------------------------------------- */
static void test_elementwise(h618_ctx *ctx)
{
    const long long n = 1001;
    float *x = (float *)malloc(sizeof(float) * (size_t)n);
    float *ref = (float *)malloc(sizeof(float) * (size_t)n);
    for (long long i = 0; i < n; i++) x[i] = 6.f * frand();
    memcpy(ref, x, sizeof(float) * (size_t)n);

    h618_silu(ctx, x, n);
    double worst = 0.0;
    for (long long i = 0; i < n; i++) {
        double e = ref[i] / (1.0 + exp(-(double)ref[i]));
        double err = fabs(x[i] - e) / (1.0 + fabs(e));
        if (err > worst) worst = err;
    }
    CHECK(worst < 3e-6, "silu rel_err=%.3e", worst);

    memcpy(x, ref, sizeof(float) * (size_t)n);
    h618_gelu(ctx, x, n, 0);
    worst = 0.0;
    for (long long i = 0; i < n; i++) {
        double e = 0.5 * ref[i] * (1.0 + erf(ref[i] / sqrt(2.0)));
        double err = fabs(x[i] - e) / (1.0 + fabs(e));
        if (err > worst) worst = err;
    }
    CHECK(worst < 1e-6, "gelu(erf) rel_err=%.3e", worst);

    memcpy(x, ref, sizeof(float) * (size_t)n);
    h618_gelu(ctx, x, n, 1);
    worst = 0.0;
    for (long long i = 0; i < n; i++) {
        double v = ref[i];
        double e = 0.5 * v * (1.0 + tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
        double err = fabs(x[i] - e) / (1.0 + fabs(e));
        if (err > worst) worst = err;
    }
    CHECK(worst < 3e-5, "gelu(tanh) rel_err=%.3e", worst);

    memcpy(x, ref, sizeof(float) * (size_t)n);
    h618_axpy(ctx, x, ref, 0.5f, n);          /* x = ref + 0.5*ref */
    h618_scale(ctx, x, 2.0f, n);              /* x = 3*ref */
    h618_relu(ctx, x, n);
    worst = 0.0;
    for (long long i = 0; i < n; i++) {
        double e = 3.0 * (double)ref[i];
        if (e < 0) e = 0;
        double err = fabs(x[i] - e) / (1.0 + fabs(e));
        if (err > worst) worst = err;
    }
    CHECK(worst < 1e-6, "axpy+scale+relu rel_err=%.3e", worst);

    const int rows = 7, D = 129;
    float *sm = (float *)malloc(sizeof(float) * (size_t)rows * D);
    for (int i = 0; i < rows * D; i++) sm[i] = 8.f * frand();
    h618_softmax(ctx, sm, rows, D);
    worst = 0.0;
    for (int r = 0; r < rows; r++) {
        double sum = 0.0, neg = 0.0;
        for (int j = 0; j < D; j++) {
            sum += sm[r * D + j];
            if (sm[r * D + j] < 0) neg = 1.0;
        }
        double err = fabs(sum - 1.0) + neg;
        if (err > worst) worst = err;
    }
    CHECK(worst < 1e-6, "softmax rows do not look like a distribution: %.3e", worst);

    const int R = 5, W = 100;
    float *h = (float *)malloc(sizeof(float) * (size_t)R * W);
    float *o = (float *)malloc(sizeof(float) * (size_t)R * W);
    float *w = (float *)malloc(sizeof(float) * (size_t)W);
    float *bw = (float *)malloc(sizeof(float) * (size_t)W);
    for (int i = 0; i < R * W; i++) h[i] = 3.f * frand();
    for (int i = 0; i < W; i++) { w[i] = 1.f + 0.2f * frand(); bw[i] = 0.1f * frand(); }

    h618_rmsnorm(ctx, o, h, w, R, W, 1e-5f);
    worst = 0.0;
    for (int r = 0; r < R; r++) {
        double ss = 0.0, inv;
        for (int j = 0; j < W; j++) ss += (double)h[r * W + j] * h[r * W + j];
        inv = 1.0 / sqrt(ss / W + 1e-5);
        for (int j = 0; j < W; j++) {
            double e = h[r * W + j] * inv * w[j];
            double err = fabs(o[r * W + j] - e) / (1.0 + fabs(e));
            if (err > worst) worst = err;
        }
    }
    CHECK(worst < 1e-5, "rmsnorm rel_err=%.3e", worst);

    h618_layernorm(ctx, o, h, w, bw, R, W, 1e-5f);
    worst = 0.0;
    for (int r = 0; r < R; r++) {
        double mean = 0.0, var = 0.0, inv;
        for (int j = 0; j < W; j++) mean += h[r * W + j];
        mean /= W;
        for (int j = 0; j < W; j++) { double d = h[r * W + j] - mean; var += d * d; }
        var /= W;
        inv = 1.0 / sqrt(var + 1e-5);
        for (int j = 0; j < W; j++) {
            double e = (h[r * W + j] - mean) * inv * w[j] + bw[j];
            double err = fabs(o[r * W + j] - e) / (1.0 + fabs(e));
            if (err > worst) worst = err;
        }
    }
    CHECK(worst < 1e-5, "layernorm rel_err=%.3e", worst);

    for (int i = 0; i < R * W; i++) o[i] = h[i];
    h618_bias_add(ctx, o, bw, R, W);
    worst = 0.0;
    for (int r = 0; r < R; r++)
        for (int j = 0; j < W; j++) {
            double e = (double)h[r * W + j] + bw[j];
            double err = fabs(o[r * W + j] - e) / (1.0 + fabs(e));
            if (err > worst) worst = err;
        }
    CHECK(worst < 1e-6, "bias_add rel_err=%.3e", worst);

    free(x); free(ref); free(sm); free(h); free(o); free(w); free(bw);
}

/* ---- timing -------------------------------------------------------------- */
static void bench_gemm(h618_ctx *ctx, int M, int N, int K, int threads)
{
    h618_set_threads(ctx, threads);
    float *a = (float *)make_matrix(M, K, H618_F32, -1.f, 1.f);
    float *b = (float *)make_matrix(K, N, H618_F32, -1.f, 1.f);
    float *c = (float *)malloc(sizeof(float) * (size_t)M * (size_t)N);
    double flops = 2.0 * (double)M * (double)N * (double)K;
    int reps = (int)(2.0e9 / flops);
    if (reps < 1) reps = 1;
    if (reps > 20) reps = 20;

    double best = 1e30;
    for (int r = 0; r < reps; r++) {
        double t0 = now_s();
        h618_gemm(ctx, M, N, K, a, K, H618_F32, b, N, H618_F32, 0, c, N, H618_F32, 0,
                  NULL, 0);
        double dt = now_s() - t0;
        if (dt < best) best = dt;
    }
    printf("  %5d x %5d x %5d   threads=%d   %9.3f ms   %8.2f GFLOP/s\n",
           M, N, K, threads, best * 1e3, flops / best / 1e9);
    free(a); free(b); free(c);
}

int main(int argc, char **argv)
{
    int threads = 4;
    if (argc > 1) threads = atoi(argv[1]);
    if (threads < 1) threads = 1;
    srand(1234);
    printf("h618_neon: %s\n", h618_build_info());

    h618_ctx *ctx = h618_open(NULL);
    CHECK(ctx != NULL, "h618_open failed");
    if (!ctx) return 1;

    /* argument checking */
    static float t[64];
    CHECK(h618_gemm(ctx, -1, 4, 4, t, 4, H618_F32, t, 4, H618_F32, 0, t, 4, H618_F32, 0,
                    NULL, 0) == H618_ERR_INVAL, "negative M must be rejected");
    CHECK(h618_gemm(ctx, 4, 4, 4, t, 4, 9, t, 4, H618_F32, 0, t, 4, H618_F32, 0,
                    NULL, 0) == H618_ERR_INVAL, "bad a_prec must be rejected");
    CHECK(h618_gemm(ctx, 4, 4, 4, t, 4, H618_F32, t, 4, 9, 0, t, 4, H618_F32, 0,
                    NULL, 0) == H618_ERR_INVAL, "bad b_prec must be rejected");
    CHECK(h618_gemm(ctx, 4, 4, 4, t, 4, H618_F32, t, 4, H618_F32, 0, t, 4, 9, 0,
                    NULL, 0) == H618_ERR_INVAL, "bad c_prec must be rejected");
    CHECK(h618_wcache_gemm(ctx, 99, 4, 4, 4, t, 4, H618_F32, t, 4, H618_F32, 0, NULL, 0) ==
          H618_ERR_STATE, "unknown cache key must be rejected");
    CHECK(h618_set_threads(ctx, 100000) == H618_OK, "clamping huge thread counts");

    /* correctness, single threaded first (exercises the edge kernels) */
    h618_set_threads(ctx, 1);
    test_gemm_shapes(ctx);
    test_wcache(ctx);
    test_wcache_f16(ctx);
    test_wf16(1);
    test_wf16(threads);
    test_int8(1);
    test_int8(threads);
    test_elementwise(ctx);

    /* and again with the worker pool */
    h618_set_threads(ctx, threads);
    test_gemm_shapes(ctx);

    /* a cached weight reused the way inference uses it */
    {
        const int M = 64, N = 512, K = 512;
        float *a = (float *)make_matrix(M, K, H618_F32, -1.f, 1.f);
        float *b = (float *)make_matrix(N, K, H618_F32, -1.f, 1.f);
        float *c = (float *)malloc(sizeof(float) * (size_t)M * N);
        CHECK(h618_wcache_pack(ctx, 42, N, K, b, K, H618_F32, 1) == H618_OK, "wcache_pack");
        for (int r = 0; r < 3; r++)
            CHECK(h618_wcache_gemm(ctx, 42, M, N, K, a, K, H618_F32, c, N, H618_F32, 0,
                                   NULL, 0) == H618_OK, "wcache_gemm run %d", r);
        h618_stats st;
        h618_get_stats(ctx, &st);
        CHECK(st.cache_hits >= 2, "cache_hits should count reuses, got %lld", st.cache_hits);
        h618_wcache_clear(ctx);
        free(a); free(b); free(c);
    }

    h618_stats st;
    h618_get_stats(ctx, &st);
    printf("stats: calls=%lld macs=%.3f G  threads=%d\n",
           st.calls, (double)st.macs / 1e9, st.threads);

    printf("\nGEMM timings (best of n):\n");
    static const int sizes[][3] = {
        {128, 128, 128}, {256, 256, 256}, {512, 512, 512},
        {1024, 1024, 1024}, {1, 4096, 4096}, {256, 1024, 1024},
    };
    int nsizes = (int)(sizeof(sizes) / sizeof(sizes[0]));
    for (int s = 0; s < nsizes; s++) {
        bench_gemm(ctx, sizes[s][0], sizes[s][1], sizes[s][2], 1);
        bench_gemm(ctx, sizes[s][0], sizes[s][1], sizes[s][2], threads);
    }

    h618_close(ctx);
    printf("\n%d checks, %d failures\n", checks, failures);
    if (failures) printf("RESULT: FAIL\n");
    else          printf("RESULT: OK\n");
    return failures ? 1 : 0;
}




