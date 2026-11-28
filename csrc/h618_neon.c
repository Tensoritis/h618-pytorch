#define _GNU_SOURCE
#include "h618_neon.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define H618_NEON 1
#else
#define H618_NEON 0
#endif

#ifdef _WIN32
#include <windows.h>
#define H618_PTHREAD 0
#else
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#define H618_PTHREAD 1
#endif

#define MR 4
#define NR 8
#define MAX_POOL 64
#define MAX_CACHE 256
#define MBLOCK 1024          /* rows of A packed at once (a multiple of MR) */
#define PAR_MIN_MACS 262144  /* below this, waking the pool costs more than it saves */

/* f16 weights are kept as fp16 panels when the CPU can multiply fp16 pairs straight into
 * float32 accumulators (Armv8.2 FP16 FML, e.g. Cortex-A55/A76; the Cortex-A53 does not have it
 * and the H618 build leaves it out). That halves the bytes every GEMM
 * streams and doubles the MACs per instruction, and the arithmetic is the documented one -
 * operands rounded to fp16, products widened exactly, accumulation in fp32. Without FML fp16
 * panels would only add conversions, so they stay float32 there and just hold rounded values.
 * The macro can be forced from the command line: the test suite builds one copy with
 * -DH618_F16_PANELS=1 on a machine without FML to exercise the scalar fp16 panel path. */
#ifndef H618_F16_PANELS
#if H618_NEON && defined(__ARM_FEATURE_FP16_FML)
#define H618_F16_PANELS 1
#else
#define H618_F16_PANELS 0
#endif
#endif

/* ------------------------------------------------------------------ time */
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

/* ------------------------------------------------------------------ packed weights */
typedef struct {
    uint64_t key;
    int n, k, prec, tb;
    int npanels, kblocks;
    int pp;             /* panel element type: H618_F32 or H618_F16 (see H618_F16_PANELS) */
    long long bytes;
    void *packed;
    int owns;           /* 0: `packed` belongs to someone else (a mapped blob) */
    uint64_t owner;     /* that someone's handle, so it can be freed in the right order */
} wc_entry;

/* ------------------------------------------------------------------ work pool */
typedef void (*task_fn)(void *arg, int task, int tid);

typedef struct {
    task_fn fn;
    void *arg;
    int ntasks;
    int next;
    int active;
    int gen;
    int stop;
} pool_shared;

typedef struct {
    struct h618_ctx *ctx;
    int tid;
} worker_arg;

struct h618_ctx {
    int threads;
    int mc, nc, kc;
    int use12;                /* the 12x8 kernel, unless opened with "no12=1" */
    int wf16;                 /* "wf16=1": keep cached weights as fp16 panels (see below) */
    int cache_mb;
    char err[256];
    h618_stats st;
    float *bufA;              /* packed A: up to MBLOCK rows x KC, shared by all threads */
    size_t bufA_bytes;
    float *bufB;              /* NC * KC */
    wc_entry cache[MAX_CACHE];
    int cache_n;
#if H618_PTHREAD
    pthread_t workers[MAX_POOL];
    int nworkers;
    pool_shared sh;
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    worker_arg wargs[MAX_POOL];
    int pool_ready;
    pid_t owner_pid;          /* a forked child inherits the pool's state, not its threads */
#endif
};

static void set_err(h618_ctx *ctx, const char *msg)
{
    if (!ctx) return;
    snprintf(ctx->err, sizeof(ctx->err), "%s", msg);
}

/* ------------------------------------------------------------------ precision conversion */
static inline float f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t out;
    if (exp == 0) {
        if (man == 0) {
            out = sign;
        } else {                        /* subnormal */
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

static inline uint16_t f32_to_f16(float f)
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
        if ((man >> (shift - 1)) & 1u) r++;                 /* round to nearest */
        return (uint16_t)(sign | r);
    }
    uint32_t r = ((uint32_t)exp << 10) | (man >> 13);
    if ((man >> 12) & 1u) r++;                              /* round to nearest */
    return (uint16_t)(sign | r);
}

static inline float ld(const void *p, size_t i, int prec)
{
    if (prec == H618_F32) return ((const float *)p)[i];
    if (prec == H618_F16) return f16_to_f32(((const uint16_t *)p)[i]);
    uint32_t bits = (uint32_t)((const uint16_t *)p)[i] << 16;   /* bf16 */
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

/* convert n values of `prec` into float32 */
static void to_f32(float *dst, const void *src, size_t n, int prec)
{
    size_t i = 0;
    if (prec == H618_F32) {
        if (dst != src) memcpy(dst, src, n * sizeof(float));
        return;
    }
#if H618_NEON
    if (prec == H618_F16) {
        const uint16_t *s = (const uint16_t *)src;
        for (; i + 8 <= n; i += 8) {
            float16x8_t h = vld1q_f16((const float16_t *)(s + i));
            vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(h)));
            vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h)));
        }
        for (; i < n; i++) dst[i] = f16_to_f32(s[i]);
        return;
    }
    {
        const uint16_t *s = (const uint16_t *)src;
        for (; i + 8 <= n; i += 8) {
            uint16x8_t h = vld1q_u16(s + i);
            vst1q_f32(dst + i, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16)));
            vst1q_f32(dst + i + 4, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h), 16)));
        }
        for (; i < n; i++) dst[i] = ld(src, i, H618_BF16);
        return;
    }
#else
    for (; i < n; i++) dst[i] = ld(src, i, prec);
#endif
}

/* ------------------------------------------------------------------ panel elements */
/* A packed panel is a matrix of `pp` elements: float32 normally, fp16 when the machine has
 * FP16 FML and the operands are fp16. Everything that walks a panel goes through these. */
static inline int pel_of(int pp)
{
    return pp == H618_F16 ? 2 : 4;
}

static inline int panel_prec(int prec)
{
#if H618_F16_PANELS
    return prec == H618_F16 ? H618_F16 : H618_F32;
#else
    (void)prec;
    return H618_F32;
#endif
}

/* one panel format per call: fp16 only when both operands are (the A side is packed too) */
static inline int panel_prec2(int a_prec, int b_prec)
{
#if H618_F16_PANELS
    return (a_prec == H618_F16 && b_prec == H618_F16) ? H618_F16 : H618_F32;
#else
    (void)a_prec;
    (void)b_prec;
    return H618_F32;
#endif
}

/* "Weight-only fp16" (option wf16=1, builds without fp16 FML such as the Cortex-A53's): a
 * cached B is stored as fp16 panels while A and all arithmetic stay fp32. It halves the bytes
 * read from DRAM, which is what limits a large Linear on one or two rows. The price is the
 * rounding of the weight to fp16 (about 2e-4 relative error on random data), so it is off
 * unless asked for. */
#define W16_MAX_KC 1024       /* a widened panel lives on the stack: kc * NR floats */

/* bytes a packed block of `elems` elements occupies, rounded so a float32 view of it is exact
 * (the Python side hands blobs around as float32 tensors) */
static inline long long panels_bytes(long long elems, int pp)
{
    return (elems * (long long)pel_of(pp) + 3) & ~(long long)3;
}

static inline float pget(const void *p, size_t i, int pp)
{
    return pp == H618_F16 ? f16_to_f32(((const uint16_t *)p)[i]) : ((const float *)p)[i];
}

static inline void pput(void *p, size_t i, float v, int pp)
{
    if (pp == H618_F16) ((uint16_t *)p)[i] = f32_to_f16(v);
    else ((float *)p)[i] = v;
}

/* convert n values of `prec` into a panel row of type `pp` */
static void to_panel(void *dst, const void *src, size_t n, int prec, int pp)
{
    if (pp == H618_F32) {
        to_f32((float *)dst, src, n, prec);
        return;
    }
    if (prec == H618_F16) {                            /* fp16 in, fp16 out: a copy */
        if (dst != src) memcpy(dst, src, n * sizeof(uint16_t));
        return;
    }
#if H618_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    if (prec == H618_F32) {
        const float *s = (const float *)src;
        uint16_t *d = (uint16_t *)dst;
        size_t i = 0;
        for (; i + 4 <= n; i += 4)
            vst1_f16((float16_t *)(d + i), vcvt_f16_f32(vld1q_f32(s + i)));
        for (; i < n; i++) d[i] = f32_to_f16(s[i]);
        return;
    }
#endif
    for (size_t i = 0; i < n; i++) ((uint16_t *)dst)[i] = f32_to_f16(ld(src, i, prec));
}


/* ------------------------------------------------------------------ packing */
#if H618_NEON
/* 4 consecutive elements of `prec`, widened to float32 */
static inline float32x4_t load4(const char *p, int prec)
{
    if (prec == H618_F32) return vld1q_f32((const float *)p);
    if (prec == H618_F16) return vcvt_f32_f16(vld1_f16((const float16_t *)p));
    return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16((const uint16_t *)p), 16));
}

/* One NR-wide panel of a transposed B (stored [N,K], the layout of nn.Linear.weight):
 * panel[k][j] = b[n0 + j][k0 + k]. Eight rows are read along k, 4 x 4 blocks are transposed
 * in registers. Returns how many k rows it wrote (a multiple of 4); the caller does the rest.
 * fp16 into fp16 panels is a pure bit copy: no trip through float32. */
static int pack_trans_neon(void *dst, const char *src, size_t row_bytes, int count,
                           int prec, int pp)
{
    const size_t esz = prec == H618_F32 ? 4 : 2;
    int k = 0;
    if (prec == H618_F16 && pp == H618_F16) {
        uint16_t *out = (uint16_t *)dst;
        for (; k + 4 <= count; k += 4) {
            for (int h = 0; h < 2; h++) {
                const char *r = src + (size_t)(4 * h) * row_bytes + (size_t)k * 2;
                uint16x4_t r0 = vld1_u16((const uint16_t *)r);
                uint16x4_t r1 = vld1_u16((const uint16_t *)(r + row_bytes));
                uint16x4_t r2 = vld1_u16((const uint16_t *)(r + 2 * row_bytes));
                uint16x4_t r3 = vld1_u16((const uint16_t *)(r + 3 * row_bytes));
                uint32x2_t t0 = vreinterpret_u32_u16(vtrn1_u16(r0, r1));
                uint32x2_t t1 = vreinterpret_u32_u16(vtrn2_u16(r0, r1));
                uint32x2_t t2 = vreinterpret_u32_u16(vtrn1_u16(r2, r3));
                uint32x2_t t3 = vreinterpret_u32_u16(vtrn2_u16(r2, r3));
                uint16_t *d = out + (size_t)k * NR + 4 * h;
                vst1_u16(d, vreinterpret_u16_u32(vtrn1_u32(t0, t2)));
                vst1_u16(d + NR, vreinterpret_u16_u32(vtrn1_u32(t1, t3)));
                vst1_u16(d + 2 * NR, vreinterpret_u16_u32(vtrn2_u32(t0, t2)));
                vst1_u16(d + 3 * NR, vreinterpret_u16_u32(vtrn2_u32(t1, t3)));
            }
        }
        return k;
    }
#if !defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    if (pp == H618_F16) return 0;
#endif
    for (; k + 4 <= count; k += 4) {
        for (int h = 0; h < 2; h++) {
            const char *r = src + (size_t)(4 * h) * row_bytes + (size_t)k * esz;
            float32x4_t r0 = load4(r, prec), r1 = load4(r + row_bytes, prec);
            float32x4_t r2 = load4(r + 2 * row_bytes, prec);
            float32x4_t r3 = load4(r + 3 * row_bytes, prec);
            float32x4_t t0 = vtrn1q_f32(r0, r1), t1 = vtrn2q_f32(r0, r1);
            float32x4_t t2 = vtrn1q_f32(r2, r3), t3 = vtrn2q_f32(r2, r3);
            float32x4_t col[4];
            col[0] = vcombine_f32(vget_low_f32(t0), vget_low_f32(t2));
            col[1] = vcombine_f32(vget_low_f32(t1), vget_low_f32(t3));
            col[2] = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
            col[3] = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
            for (int j = 0; j < 4; j++) {
                size_t at = (size_t)(k + j) * NR + 4 * (size_t)h;
                if (pp == H618_F32) vst1q_f32((float *)dst + at, col[j]);
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                else vst1_f16((float16_t *)((uint16_t *)dst + at), vcvt_f16_f32(col[j]));
#endif
            }
        }
    }
    return k;
}
#endif

/* pack B panels: dst holds np panels of NR columns; each panel is `ldp` elements apart and
 * holds kc rows of NR values (row-major inside the panel). Columns and rows past the
 * matrix are zero. */
static void pack_b(void *dst, int np, int kc, int p0, int N, int K, int k0,
                   const void *b, int ldb, int transpose_b, int prec, int ldp, int pp)
{
    const size_t esz = (size_t)pel_of(pp);
    for (int p = 0; p < np; p++) {
        int n0 = (p0 + p) * NR;
        char *out = (char *)dst + (size_t)p * (size_t)ldp * esz;
        int first = 0;
#if H618_NEON
        if (transpose_b && n0 + NR <= N) {
            const size_t bsz = prec == H618_F32 ? 4 : 2;
            int count = K - k0 < kc ? K - k0 : kc;
            if (count > 0)
                first = pack_trans_neon(out, (const char *)b +
                                        ((size_t)n0 * (size_t)ldb + (size_t)k0) * bsz,
                                        (size_t)ldb * bsz, count, prec, pp);
        }
#endif
        for (int k = first; k < kc; k++) {
            void *row = out + (size_t)k * NR * esz;
            int kk = k0 + k;
            if (kk >= K) {
                memset(row, 0, esz * (size_t)NR);
                continue;
            }
            if (n0 + NR <= N && !transpose_b) {
                const char *src = (const char *)b +
                                  ((size_t)kk * ldb + n0) * (prec == H618_F32 ? 4 : 2);
                to_panel(row, src, NR, prec, pp);
            } else {
                for (int j = 0; j < NR; j++) {
                    int nn = n0 + j;
                    pput(row, (size_t)j,
                         nn < N ? ld(b, transpose_b ? (size_t)nn * ldb + kk
                                                    : (size_t)kk * ldb + nn, prec) : 0.f,
                         pp);
                }
            }
        }
    }
}

/* `rows` rows of kc values, zero padded */
static void pack_a(void *dst, int rows, int kc, int m0, int M, int K, int k0,
                   const void *a, int lda, int prec, int pp)
{
    const size_t esz = (size_t)pel_of(pp);
    for (int r = 0; r < rows; r++) {
        void *row = (char *)dst + (size_t)r * (size_t)kc * esz;
        if (m0 + r >= M) {
            memset(row, 0, esz * (size_t)kc);
            continue;
        }
        int avail = K - k0;
        if (avail > kc) avail = kc;
        if (avail < 0) avail = 0;
        to_panel(row, (const char *)a + ((size_t)(m0 + r) * (size_t)lda + (size_t)k0) *
                          (prec == H618_F32 ? 4 : 2), (size_t)avail, prec, pp);
        if (avail < kc)
            memset((char *)row + (size_t)avail * esz, 0, esz * (size_t)(kc - avail));
    }
}

/* Three micro-panels (12 rows, all inside the matrix) in the layout of the 12x8 kernel:
 * each panel holds kc steps of 4 values, panel[k][r], where pack_a stores panel[r][k].
 * Always float32. Steps past K are zero. */
static void pack_a12(float *dst, int kc, int m0, int K, int k0, const void *a, int lda,
                     int prec)
{
    int avail = K - k0;
    if (avail > kc) avail = kc;
    if (avail < 0) avail = 0;
    for (int u = 0; u < 3; u++) {
        float *out = dst + (size_t)u * 4 * (size_t)kc;
        size_t first = (size_t)(m0 + 4 * u) * (size_t)lda + (size_t)k0;
        int k = 0;
#if H618_NEON
        {
            const size_t bsz = prec == H618_F32 ? 4 : 2;
            const char *src = (const char *)a + first * bsz;
            const size_t step = (size_t)lda * bsz;
            for (; k + 4 <= avail; k += 4) {
                float32x4x4_t v;
                const char *s = src + (size_t)k * bsz;
                v.val[0] = load4(s, prec);
                v.val[1] = load4(s + step, prec);
                v.val[2] = load4(s + 2 * step, prec);
                v.val[3] = load4(s + 3 * step, prec);
                vst4q_f32(out + 4 * (size_t)k, v);          /* interleaves the 4 rows */
            }
        }
#endif
        for (; k < avail; k++)
            for (int r = 0; r < 4; r++)
                out[4 * (size_t)k + r] = ld(a, first + (size_t)r * (size_t)lda + (size_t)k, prec);
        memset(out + 4 * (size_t)avail, 0, sizeof(float) * 4 * (size_t)(kc - avail));
    }
}

/* ------------------------------------------------------------------ micro kernels */
#if H618_NEON && defined(__ARM_FEATURE_FP16_FML)
/* the fp16 value p[i] in all 8 lanes, without a round trip through float */
static inline float16x8_t f16_bcast(const uint16_t *p, size_t i)
{
    return vreinterpretq_f16_u16(vdupq_n_u16(p[i]));
}
#endif

/* the Cortex-A53 12x8 kernel: always on aarch64 (option "no12=1" turns it off at run time) */
#if (defined(__aarch64__) && !defined(H618_NO_12X8)) || defined(H618_TEST_12X8)
#define H618_HAS_12X8 1
#include "h618_kernel_a53.h"
#else
#define H618_HAS_12X8 0
#endif

/* C[0..MR) x [0..NR) += A (MR x kc, row-major, packed as `pp`) @ B (kc x NR, packed) */
static void micro_full(int kc, const void *a, const void *b, float *c, int ldc, int pp)
{
#if H618_NEON && defined(__ARM_FEATURE_FP16_FML)
    if (pp == H618_F16) {
        /* 8 half pairs per instruction: 64 MACs per k step instead of 32, and the B panel is
         * read as 16 bytes per row instead of 32. Same arithmetic as the float32 kernel -
         * fp16 operands, fp32 accumulation - with the product itself exact (FMLAL widens
         * before it adds). */
        const uint16_t *a16 = (const uint16_t *)a;
        const uint16_t *b16 = (const uint16_t *)b;
        float32x4_t c00 = vdupq_n_f32(0.f), c01 = vdupq_n_f32(0.f);
        float32x4_t c10 = vdupq_n_f32(0.f), c11 = vdupq_n_f32(0.f);
        float32x4_t c20 = vdupq_n_f32(0.f), c21 = vdupq_n_f32(0.f);
        float32x4_t c30 = vdupq_n_f32(0.f), c31 = vdupq_n_f32(0.f);
        for (int k = 0; k < kc; k++) {
            float16x8_t bv = vld1q_f16((const float16_t *)(b16 + (size_t)k * NR));
            const uint16_t *ak = a16 + (size_t)k;
            float16x8_t a0 = f16_bcast(ak, 0);
            float16x8_t a1 = f16_bcast(ak, (size_t)kc);
            float16x8_t a2 = f16_bcast(ak, (size_t)2 * kc);
            float16x8_t a3 = f16_bcast(ak, (size_t)3 * kc);
            c00 = vfmlalq_low_f16(c00, a0, bv);  c01 = vfmlalq_high_f16(c01, a0, bv);
            c10 = vfmlalq_low_f16(c10, a1, bv);  c11 = vfmlalq_high_f16(c11, a1, bv);
            c20 = vfmlalq_low_f16(c20, a2, bv);  c21 = vfmlalq_high_f16(c21, a2, bv);
            c30 = vfmlalq_low_f16(c30, a3, bv);  c31 = vfmlalq_high_f16(c31, a3, bv);
        }
        vst1q_f32(c, vaddq_f32(vld1q_f32(c), c00));
        vst1q_f32(c + 4, vaddq_f32(vld1q_f32(c + 4), c01));
        vst1q_f32(c + ldc, vaddq_f32(vld1q_f32(c + ldc), c10));
        vst1q_f32(c + ldc + 4, vaddq_f32(vld1q_f32(c + ldc + 4), c11));
        vst1q_f32(c + 2 * ldc, vaddq_f32(vld1q_f32(c + 2 * ldc), c20));
        vst1q_f32(c + 2 * ldc + 4, vaddq_f32(vld1q_f32(c + 2 * ldc + 4), c21));
        vst1q_f32(c + 3 * ldc, vaddq_f32(vld1q_f32(c + 3 * ldc), c30));
        vst1q_f32(c + 3 * ldc + 4, vaddq_f32(vld1q_f32(c + 3 * ldc + 4), c31));
        return;
    }
#endif
    if (pp == H618_F16) {                 /* fp16 panels, no FML: widen and accumulate */
        const uint16_t *a16 = (const uint16_t *)a;
        const uint16_t *b16 = (const uint16_t *)b;
        float acc[MR][NR];
        memset(acc, 0, sizeof(acc));
        for (int k = 0; k < kc; k++) {
            const uint16_t *bk = b16 + (size_t)k * NR;
            float bv[NR], av[MR];
            /* widen each value once per k step: MR + NR conversions instead of MR * NR
             * (matters where this kernel is the one in use - no NEON, or NEON without FML) */
            for (int j = 0; j < NR; j++) bv[j] = f16_to_f32(bk[j]);
            for (int r = 0; r < MR; r++) av[r] = f16_to_f32(a16[(size_t)r * kc + k]);
            for (int r = 0; r < MR; r++)
                for (int j = 0; j < NR; j++) acc[r][j] += av[r] * bv[j];
        }
        for (int r = 0; r < MR; r++)
            for (int j = 0; j < NR; j++) c[(size_t)r * ldc + j] += acc[r][j];
        return;
    }
#if H618_NEON
    {
        const float *af = (const float *)a, *bf = (const float *)b;
        float32x4_t c00 = vdupq_n_f32(0.f), c01 = vdupq_n_f32(0.f);
        float32x4_t c10 = vdupq_n_f32(0.f), c11 = vdupq_n_f32(0.f);
        float32x4_t c20 = vdupq_n_f32(0.f), c21 = vdupq_n_f32(0.f);
        float32x4_t c30 = vdupq_n_f32(0.f), c31 = vdupq_n_f32(0.f);
        for (int k = 0; k < kc; k++) {
            const float *bk = bf + (size_t)k * NR;
            float32x4_t b0 = vld1q_f32(bk), b1 = vld1q_f32(bk + 4);
            const float *ak = af + (size_t)k;
            float32x4_t a0 = vdupq_n_f32(ak[0]);
            float32x4_t a1 = vdupq_n_f32(ak[kc]);
            float32x4_t a2 = vdupq_n_f32(ak[2 * kc]);
            float32x4_t a3 = vdupq_n_f32(ak[3 * kc]);
            c00 = vfmaq_f32(c00, a0, b0); c01 = vfmaq_f32(c01, a0, b1);
            c10 = vfmaq_f32(c10, a1, b0); c11 = vfmaq_f32(c11, a1, b1);
            c20 = vfmaq_f32(c20, a2, b0); c21 = vfmaq_f32(c21, a2, b1);
            c30 = vfmaq_f32(c30, a3, b0); c31 = vfmaq_f32(c31, a3, b1);
        }
        vst1q_f32(c, vaddq_f32(vld1q_f32(c), c00));
        vst1q_f32(c + 4, vaddq_f32(vld1q_f32(c + 4), c01));
        vst1q_f32(c + ldc, vaddq_f32(vld1q_f32(c + ldc), c10));
        vst1q_f32(c + ldc + 4, vaddq_f32(vld1q_f32(c + ldc + 4), c11));
        vst1q_f32(c + 2 * ldc, vaddq_f32(vld1q_f32(c + 2 * ldc), c20));
        vst1q_f32(c + 2 * ldc + 4, vaddq_f32(vld1q_f32(c + 2 * ldc + 4), c21));
        vst1q_f32(c + 3 * ldc, vaddq_f32(vld1q_f32(c + 3 * ldc), c30));
        vst1q_f32(c + 3 * ldc + 4, vaddq_f32(vld1q_f32(c + 3 * ldc + 4), c31));
    }
#else
    {
        const float *af = (const float *)a, *bf = (const float *)b;
        float acc[MR][NR];
        memset(acc, 0, sizeof(acc));
        for (int k = 0; k < kc; k++) {
            const float *bk = bf + (size_t)k * NR;
            for (int r = 0; r < MR; r++) {
                float av = af[(size_t)r * kc + k];
                for (int j = 0; j < NR; j++) acc[r][j] += av * bk[j];
            }
        }
        for (int r = 0; r < MR; r++)
            for (int j = 0; j < NR; j++) c[(size_t)r * ldc + j] += acc[r][j];
    }
#endif
}

/* ---- 1 and 2 row kernels (batch size 1 and 2) ----
 * With so few rows there are only 2 or 4 accumulator registers per k step, far too few to
 * keep the FMA pipes busy, so several k steps are accumulated side by side and summed at the
 * end. Both write rows of NR columns into `out`, which they add to. */
#if H618_NEON
#define H618_ACC2(lo, hi) float32x4_t lo = vdupq_n_f32(0.f), hi = vdupq_n_f32(0.f)

static inline void add8(float *out, float32x4_t lo, float32x4_t hi)
{
    vst1q_f32(out, vaddq_f32(vld1q_f32(out), lo));
    vst1q_f32(out + 4, vaddq_f32(vld1q_f32(out + 4), hi));
}

static void micro_f32_r1(int kc, const float *a, const float *b, float *out)
{
    H618_ACC2(p0, q0); H618_ACC2(p1, q1); H618_ACC2(p2, q2); H618_ACC2(p3, q3);
    int k = 0;
    for (; k + 4 <= kc; k += 4) {
        const float *bk = b + (size_t)k * NR;
        float32x4_t av = vld1q_f32(a + k);
        p0 = vfmaq_laneq_f32(p0, vld1q_f32(bk), av, 0);
        q0 = vfmaq_laneq_f32(q0, vld1q_f32(bk + 4), av, 0);
        p1 = vfmaq_laneq_f32(p1, vld1q_f32(bk + 8), av, 1);
        q1 = vfmaq_laneq_f32(q1, vld1q_f32(bk + 12), av, 1);
        p2 = vfmaq_laneq_f32(p2, vld1q_f32(bk + 16), av, 2);
        q2 = vfmaq_laneq_f32(q2, vld1q_f32(bk + 20), av, 2);
        p3 = vfmaq_laneq_f32(p3, vld1q_f32(bk + 24), av, 3);
        q3 = vfmaq_laneq_f32(q3, vld1q_f32(bk + 28), av, 3);
    }
    for (; k < kc; k++) {
        const float *bk = b + (size_t)k * NR;
        float32x4_t av = vdupq_n_f32(a[k]);
        p0 = vfmaq_f32(p0, av, vld1q_f32(bk));
        q0 = vfmaq_f32(q0, av, vld1q_f32(bk + 4));
    }
    add8(out, vaddq_f32(vaddq_f32(p0, p1), vaddq_f32(p2, p3)),
         vaddq_f32(vaddq_f32(q0, q1), vaddq_f32(q2, q3)));
}

static void micro_f32_r2(int kc, const float *a, const float *b, float *out, int ldo)
{
    H618_ACC2(r0p0, r0q0); H618_ACC2(r0p1, r0q1);
    H618_ACC2(r1p0, r1q0); H618_ACC2(r1p1, r1q1);
    int k = 0;
    for (; k + 2 <= kc; k += 2) {
        const float *bk = b + (size_t)k * NR;
        float32x2_t x = vld1_f32(a + k), y = vld1_f32(a + kc + k);
        float32x4_t b0 = vld1q_f32(bk), b1 = vld1q_f32(bk + 4);
        float32x4_t b2 = vld1q_f32(bk + 8), b3 = vld1q_f32(bk + 12);
        r0p0 = vfmaq_lane_f32(r0p0, b0, x, 0); r0q0 = vfmaq_lane_f32(r0q0, b1, x, 0);
        r1p0 = vfmaq_lane_f32(r1p0, b0, y, 0); r1q0 = vfmaq_lane_f32(r1q0, b1, y, 0);
        r0p1 = vfmaq_lane_f32(r0p1, b2, x, 1); r0q1 = vfmaq_lane_f32(r0q1, b3, x, 1);
        r1p1 = vfmaq_lane_f32(r1p1, b2, y, 1); r1q1 = vfmaq_lane_f32(r1q1, b3, y, 1);
    }
    if (k < kc) {
        const float *bk = b + (size_t)k * NR;
        float32x4_t b0 = vld1q_f32(bk), b1 = vld1q_f32(bk + 4);
        float32x4_t x = vdupq_n_f32(a[k]), y = vdupq_n_f32(a[kc + k]);
        r0p0 = vfmaq_f32(r0p0, x, b0); r0q0 = vfmaq_f32(r0q0, x, b1);
        r1p0 = vfmaq_f32(r1p0, y, b0); r1q0 = vfmaq_f32(r1q0, y, b1);
    }
    add8(out, vaddq_f32(r0p0, r0p1), vaddq_f32(r0q0, r0q1));
    add8(out + ldo, vaddq_f32(r1p0, r1p1), vaddq_f32(r1q0, r1q1));
}

#if defined(__ARM_FEATURE_FP16_FML)
#define H618_FML(lo, hi, av, bv) do { lo = vfmlalq_low_f16(lo, av, bv); \
                                      hi = vfmlalq_high_f16(hi, av, bv); } while (0)

static void micro_f16_r1(int kc, const uint16_t *a, const uint16_t *b, float *out)
{
    H618_ACC2(p0, q0); H618_ACC2(p1, q1); H618_ACC2(p2, q2); H618_ACC2(p3, q3);
    int k = 0;
    for (; k + 4 <= kc; k += 4) {
        const float16_t *bk = (const float16_t *)(b + (size_t)k * NR);
        H618_FML(p0, q0, f16_bcast(a, (size_t)k), vld1q_f16(bk));
        H618_FML(p1, q1, f16_bcast(a, (size_t)k + 1), vld1q_f16(bk + 8));
        H618_FML(p2, q2, f16_bcast(a, (size_t)k + 2), vld1q_f16(bk + 16));
        H618_FML(p3, q3, f16_bcast(a, (size_t)k + 3), vld1q_f16(bk + 24));
    }
    for (; k < kc; k++)
        H618_FML(p0, q0, f16_bcast(a, (size_t)k),
                 vld1q_f16((const float16_t *)(b + (size_t)k * NR)));
    add8(out, vaddq_f32(vaddq_f32(p0, p1), vaddq_f32(p2, p3)),
         vaddq_f32(vaddq_f32(q0, q1), vaddq_f32(q2, q3)));
}

static void micro_f16_r2(int kc, const uint16_t *a, const uint16_t *b, float *out, int ldo)
{
    H618_ACC2(r0p0, r0q0); H618_ACC2(r0p1, r0q1);
    H618_ACC2(r1p0, r1q0); H618_ACC2(r1p1, r1q1);
    int k = 0;
    for (; k + 2 <= kc; k += 2) {
        const float16_t *bk = (const float16_t *)(b + (size_t)k * NR);
        float16x8_t b0 = vld1q_f16(bk), b1 = vld1q_f16(bk + 8);
        H618_FML(r0p0, r0q0, f16_bcast(a, (size_t)k), b0);
        H618_FML(r1p0, r1q0, f16_bcast(a, (size_t)kc + k), b0);
        H618_FML(r0p1, r0q1, f16_bcast(a, (size_t)k + 1), b1);
        H618_FML(r1p1, r1q1, f16_bcast(a, (size_t)kc + k + 1), b1);
    }
    if (k < kc) {
        float16x8_t b0 = vld1q_f16((const float16_t *)(b + (size_t)k * NR));
        H618_FML(r0p0, r0q0, f16_bcast(a, (size_t)k), b0);
        H618_FML(r1p0, r1q0, f16_bcast(a, (size_t)kc + k), b0);
    }
    add8(out, vaddq_f32(r0p0, r0p1), vaddq_f32(r0q0, r0q1));
    add8(out + ldo, vaddq_f32(r1p0, r1p1), vaddq_f32(r1q0, r1q1));
}
#endif /* FML */

/* is there a vector kernel for this panel type in this build? */
static inline int has_vector_kernel(int pp)
{
#if defined(__ARM_FEATURE_FP16_FML)
    (void)pp;
    return 1;
#else
    return pp == H618_F32;
#endif
}
#endif /* NEON */

/* n fp16 values -> fp32. FCVTL is base Armv8.0, unlike fp16 arithmetic. */
static void widen_f16(float *dst, const uint16_t *src, int n)
{
    int i = 0;
#if H618_NEON && defined(__aarch64__)
    for (; i + 8 <= n; i += 8) {
        float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(dst + i + 4, vcvt_high_f32_f16(h));
    }
#endif
    for (; i < n; i++) dst[i] = f16_to_f32(src[i]);
}

/* out[NR] += a[kc] @ B, with B a kc x NR panel of fp16: the batch-of-1 kernel of wf16 mode.
 * It converts straight from memory into the FMAs, four k steps side by side. */
static void micro_w16_r1(int kc, const float *a, const uint16_t *b, float *out)
{
#if H618_NEON && defined(__aarch64__)
#define W_LO(v) vcvt_f32_f16(vget_low_f16(vreinterpretq_f16_u16(v)))
#define W_HI(v) vcvt_high_f32_f16(vreinterpretq_f16_u16(v))
    H618_ACC2(p0, q0); H618_ACC2(p1, q1); H618_ACC2(p2, q2); H618_ACC2(p3, q3);
    int k = 0;
    for (; k + 4 <= kc; k += 4) {
        const uint16_t *bk = b + (size_t)k * NR;
        __builtin_prefetch(bk + 192);                      /* 384 bytes ahead */
        float32x4_t av = vld1q_f32(a + k);
        uint16x8_t h0 = vld1q_u16(bk), h1 = vld1q_u16(bk + 8);
        uint16x8_t h2 = vld1q_u16(bk + 16), h3 = vld1q_u16(bk + 24);
        p0 = vfmaq_laneq_f32(p0, W_LO(h0), av, 0); q0 = vfmaq_laneq_f32(q0, W_HI(h0), av, 0);
        p1 = vfmaq_laneq_f32(p1, W_LO(h1), av, 1); q1 = vfmaq_laneq_f32(q1, W_HI(h1), av, 1);
        p2 = vfmaq_laneq_f32(p2, W_LO(h2), av, 2); q2 = vfmaq_laneq_f32(q2, W_HI(h2), av, 2);
        p3 = vfmaq_laneq_f32(p3, W_LO(h3), av, 3); q3 = vfmaq_laneq_f32(q3, W_HI(h3), av, 3);
    }
    for (; k < kc; k++) {
        uint16x8_t h = vld1q_u16(b + (size_t)k * NR);
        float32x4_t av = vdupq_n_f32(a[k]);
        p0 = vfmaq_f32(p0, av, W_LO(h));
        q0 = vfmaq_f32(q0, av, W_HI(h));
    }
    add8(out, vaddq_f32(vaddq_f32(p0, p1), vaddq_f32(p2, p3)),
         vaddq_f32(vaddq_f32(q0, q1), vaddq_f32(q2, q3)));
#undef W_LO
#undef W_HI
#else
    for (int k = 0; k < kc; k++)
        for (int j = 0; j < NR; j++) out[j] += a[k] * f16_to_f32(b[(size_t)k * NR + j]);
#endif
}

/* edge tiles: any row/column count */
static void micro_edge(int rows, int cols, int kc, const void *a, const void *b,
                       float *c, int ldc, int pp)
{
#if H618_NEON
    if (has_vector_kernel(pp)) {
        /* A is zero padded to MR rows and B to NR columns, so a vector kernel may compute
         * the whole tile into scratch; only the rows x cols that exist are added to C. */
        float tmp[MR * NR];
        memset(tmp, 0, sizeof(tmp));
        float *out = tmp;
        int ldo = NR;
        if (cols == NR && rows <= 2) {              /* batch 1 and 2: straight into C */
            out = c;
            ldo = ldc;
        }
        if (rows > 2) {
            micro_full(kc, a, b, tmp, NR, pp);
        } else if (pp == H618_F32) {
            if (rows == 1) micro_f32_r1(kc, (const float *)a, (const float *)b, out);
            else micro_f32_r2(kc, (const float *)a, (const float *)b, out, ldo);
        }
#if defined(__ARM_FEATURE_FP16_FML)
        else {
            if (rows == 1)
                micro_f16_r1(kc, (const uint16_t *)a, (const uint16_t *)b, out);
            else
                micro_f16_r2(kc, (const uint16_t *)a, (const uint16_t *)b, out, ldo);
        }
#endif
        if (out == tmp)
            for (int r = 0; r < rows; r++)
                for (int j = 0; j < cols; j++)
                    c[(size_t)r * ldc + j] += tmp[r * NR + j];
        return;
    }
#endif
    for (int r = 0; r < rows; r++) {
        float *row = c + (size_t)r * ldc;
        for (int j = 0; j < cols; j++) {
            float s = 0.f;
            for (int k = 0; k < kc; k++)
                s += pget(a, (size_t)r * kc + k, pp) * pget(b, (size_t)k * NR + j, pp);
            row[j] += s;
        }
    }
}

static void epilogue(float *c, int ldc, int rows, int cols, const float *bias, int relu)
{
    for (int r = 0; r < rows; r++) {
        float *row = c + (size_t)r * ldc;
        if (bias) for (int j = 0; j < cols; j++) row[j] += bias[j];
        if (relu) for (int j = 0; j < cols; j++) row[j] = row[j] > 0.f ? row[j] : 0.f;
    }
}

/* ------------------------------------------------------------------ work pool */
#if H618_PTHREAD
static void *worker_main(void *p)
{
    worker_arg *w = (worker_arg *)p;
    h618_ctx *ctx = w->ctx;
    int tid = w->tid;
    int mygen = 0;
    for (;;) {
        pthread_mutex_lock(&ctx->mu);
        while (!ctx->sh.stop && ctx->sh.gen == mygen) pthread_cond_wait(&ctx->cv_work, &ctx->mu);
        if (ctx->sh.stop) { pthread_mutex_unlock(&ctx->mu); break; }
        mygen = ctx->sh.gen;
        pthread_mutex_unlock(&ctx->mu);
        for (;;) {
            int t = __atomic_fetch_add(&ctx->sh.next, 1, __ATOMIC_ACQ_REL);
            if (t >= ctx->sh.ntasks) break;
            ctx->sh.fn(ctx->sh.arg, t, tid);
        }
        pthread_mutex_lock(&ctx->mu);
        if (--ctx->sh.active == 0) pthread_cond_signal(&ctx->cv_done);
        pthread_mutex_unlock(&ctx->mu);
    }
    return NULL;
}
#endif

static void pool_run(h618_ctx *ctx, task_fn fn, void *arg, int ntasks)
{
    if (ntasks <= 0) return;
#if H618_PTHREAD
    if (ctx->nworkers > 0 && ntasks > 1) {
        pthread_mutex_lock(&ctx->mu);
        ctx->sh.fn = fn;
        ctx->sh.arg = arg;
        ctx->sh.ntasks = ntasks;
        ctx->sh.next = 0;
        ctx->sh.active = ctx->nworkers;
        ctx->sh.gen++;
        pthread_cond_broadcast(&ctx->cv_work);
        pthread_mutex_unlock(&ctx->mu);
        for (;;) {                                  /* the calling thread works too */
            int t = __atomic_fetch_add(&ctx->sh.next, 1, __ATOMIC_ACQ_REL);
            if (t >= ntasks) break;
            fn(arg, t, 0);
        }
        pthread_mutex_lock(&ctx->mu);
        while (ctx->sh.active > 0) pthread_cond_wait(&ctx->cv_done, &ctx->mu);
        pthread_mutex_unlock(&ctx->mu);
        return;
    }
#else
    (void)ctx;
#endif
    for (int t = 0; t < ntasks; t++) fn(arg, t, 0);
}

/* ------------------------------------------------------------------ macro kernel */
typedef struct {
    int M, N, K, kc, k0, p0, np;
    int rows;                 /* rows of A in this block (<= MBLOCK) */
    void *bufA;               /* those rows, packed: ceil(rows/MR)*MR x kc */
    const void *bufB;
    int ldpb;                 /* bytes between two packed B panels */
    int pp;                   /* panel element type of A and B */
    int w16;                  /* B is fp16 although pp (A and the kernels) is fp32 */
    const void *a;            /* first row of this block */
    int lda, a_prec;
    float *c;                 /* first row of this block */
    int ldc;
    int final;
    const float *bias;
    int relu;
    int rchunk, pchunk, rtasks;   /* a task is rchunk micro-rows x pchunk panels */
    int n12;                      /* leading rows of the block done 12 at a time (0: none) */
} gemm_task;

static void gemm_task_fn(void *arg, int t, int tid)
{
    gemm_task *g = (gemm_task *)arg;
    (void)tid;
    int rt = t % g->rtasks, pt = t / g->rtasks;
    int m_begin = rt * g->rchunk * MR;
    int m_end = m_begin + g->rchunk * MR;
    if (m_end > g->rows) m_end = g->rows;
    int p_begin = pt * g->pchunk;
    int p_end = p_begin + g->pchunk;
    if (p_end > g->np) p_end = g->np;
    const size_t aes = (size_t)pel_of(g->pp);
    for (int p = p_begin; p < p_end; p++) {
        int n0 = (g->p0 + p) * NR;
        int cols = g->N - n0;
        if (cols > NR) cols = NR;
        const void *bp = (const char *)g->bufB + (size_t)p * (size_t)g->ldpb;
        float wide[W16_MAX_KC * NR];
        if (g->w16) {
            if (m_end - m_begin <= 2) {      /* so few rows: convert while multiplying */
                for (int m = m_begin; m < m_end; m++) {
                    float tmp[NR] = {0};
                    float *cp = g->c + (size_t)m * (size_t)g->ldc + n0;
                    micro_w16_r1(g->kc, (const float *)g->bufA + (size_t)m * (size_t)g->kc,
                                 (const uint16_t *)bp, tmp);
                    for (int j = 0; j < cols; j++) cp[j] += tmp[j];
                    if (g->final)
                        epilogue(cp, g->ldc, 1, cols, g->bias ? g->bias + n0 : NULL, g->relu);
                }
                continue;
            }
            widen_f16(wide, (const uint16_t *)bp, g->kc * NR);   /* once, then reused */
            bp = wide;
        }
        for (int m0 = m_begin; m0 < m_end; m0 += MR) {
            int r = m_end - m0;
            float *cp = g->c + (size_t)m0 * (size_t)g->ldc + n0;
            const void *ap = (const char *)g->bufA + (size_t)m0 * (size_t)g->kc * aes;
#if H618_HAS_12X8
            if (m0 < g->n12) {                /* pack_a_fn packed these 12 rows interleaved */
                if (cols == NR) {
                    micro_12x8_f32(g->kc, (const float *)ap, (const float *)bp, cp, g->ldc);
                } else {                      /* B's missing columns are zero: go via tmp */
                    float tmp[3 * MR * NR];
                    memset(tmp, 0, sizeof(tmp));
                    micro_12x8_f32(g->kc, (const float *)ap, (const float *)bp, tmp, NR);
                    for (int i = 0; i < 3 * MR; i++)
                        for (int j = 0; j < cols; j++)
                            cp[(size_t)i * (size_t)g->ldc + j] += tmp[i * NR + j];
                }
                if (g->final)
                    epilogue(cp, g->ldc, 3 * MR, cols, g->bias ? g->bias + n0 : NULL, g->relu);
                m0 += 2 * MR;                 /* the loop adds the third micro-row */
                continue;
            }
#endif
            if (r > MR) r = MR;
            if (r == MR && cols == NR)
                micro_full(g->kc, ap, bp, cp, g->ldc, g->pp);
            else
                micro_edge(r, cols, g->kc, ap, bp, cp, g->ldc, g->pp);
            if (g->final) epilogue(cp, g->ldc, r, cols, g->bias ? g->bias + n0 : NULL, g->relu);
        }
    }
}

/* packing is split over the pool as well: it is a real share of an uncached GEMM */
typedef struct {
    const gemm_task *g;
    int chunk;                /* micro-rows (A) or panels (B) per task */
    void *bufB;
    const void *b;
    int ldb, transpose_b, b_prec;
} pack_task;

static void pack_a_fn(void *arg, int t, int tid)
{
    pack_task *p = (pack_task *)arg;
    const gemm_task *g = p->g;
    (void)tid;
    int m0 = t * p->chunk * MR;
    int padded = (g->rows + MR - 1) / MR * MR;
    int rows = padded - m0 < p->chunk * MR ? padded - m0 : p->chunk * MR;
    void *dst = (char *)g->bufA + (size_t)m0 * (size_t)g->kc * (size_t)pel_of(g->pp);
    int done = 0;
    /* chunks start on a multiple of 12 rows whenever n12 is set */
    for (; m0 + done < g->n12 && done < rows; done += 3 * MR)
        pack_a12((float *)dst + (size_t)done * (size_t)g->kc, g->kc, m0 + done, g->K, g->k0,
                 g->a, g->lda, g->a_prec);
    /* rows past the end of the block are zero filled, not read */
    if (done < rows)
        pack_a((char *)dst + (size_t)done * (size_t)g->kc * (size_t)pel_of(g->pp), rows - done,
               g->kc, m0 + done, g->rows, g->K, g->k0, g->a, g->lda, g->a_prec, g->pp);
}

static void pack_b_fn(void *arg, int t, int tid)
{
    pack_task *p = (pack_task *)arg;
    const gemm_task *g = p->g;
    (void)tid;
    int first = t * p->chunk;
    int n = g->np - first < p->chunk ? g->np - first : p->chunk;
    void *dst = (char *)p->bufB +
                (size_t)first * (size_t)(g->kc * NR) * (size_t)pel_of(g->pp);
    pack_b(dst, n, g->kc, g->p0 + first, g->N, g->K, g->k0, p->b, p->ldb, p->transpose_b,
           p->b_prec, g->kc * NR, g->pp);
}

static inline int cdiv(int a, int b)
{
    return (a + b - 1) / b;
}

/* Cut an (nmr micro-rows) x (np panels) block into tasks. Rows are split first; when there
 * are too few of them (a small batch) the panels are split as well, so batch 1 can still use
 * every core. About 4 tasks per thread keeps the cores evenly loaded. */
static int plan_tasks(gemm_task *g, int threads, int mc, long long macs)
{
    int nmr = cdiv(g->rows, MR);
    int want = (threads > 1 && macs >= PAR_MIN_MACS) ? 4 * threads : 1;
    int max_rchunk = mc / MR > 0 ? mc / MR : 1;
    int rchunk = cdiv(nmr, want);
    if (rchunk > max_rchunk) rchunk = max_rchunk;
    if (g->n12) {                        /* whole 12-row groups; panels are split instead */
        int most = max_rchunk / 3 > 0 ? max_rchunk / 3 * 3 : 3;
        rchunk = cdiv(rchunk, 3) * 3;
        if (rchunk > most) rchunk = most;
    }
    g->rchunk = rchunk;
    g->rtasks = cdiv(nmr, rchunk);
    int psplit = g->rtasks < want ? cdiv(want, g->rtasks) : 1;
    g->pchunk = cdiv(g->np, psplit);
    return g->rtasks * cdiv(g->np, g->pchunk);
}

/* pack all of B (all N, blocked over K); the layout is the same for a one-off pack and
 * for a cached one, so the macro kernel does not care where the panel came from */
static void pack_full(void *dst, int npanels, int kc_block, int N, int K, const void *b,
                      int ldb, int transpose_b, int prec, int pp)
{
    int kblocks = (K + kc_block - 1) / kc_block;
    size_t blk_bytes = (size_t)npanels * (size_t)kc_block * NR * (size_t)pel_of(pp);
    for (int kb = 0; kb < kblocks; kb++) {
        int k0 = kb * kc_block;
        void *blk = (char *)dst + (size_t)kb * blk_bytes;
        /* always pack kc_block rows: rows past K come out zero, which keeps every panel of
         * every k block the same size */
        pack_b(blk, npanels, kc_block, 0, N, K, k0, b, ldb, transpose_b, prec, kc_block * NR,
               pp);
    }
}

/* ------------------------------------------------------------------ weight cache */
static wc_entry *wc_find(h618_ctx *ctx, uint64_t key)
{
    for (int i = 0; i < ctx->cache_n; i++)
        if (ctx->cache[i].key == key) return &ctx->cache[i];
    return NULL;
}

static void wc_free_entry(wc_entry *e)
{
    if (e->packed && e->owns) free(e->packed);
    memset(e, 0, sizeof(*e));
}

static void wc_remove(h618_ctx *ctx, int i)
{
    ctx->st.cache_bytes -= ctx->cache[i].bytes;
    wc_free_entry(&ctx->cache[i]);
    memmove(&ctx->cache[i], &ctx->cache[i + 1],
            sizeof(wc_entry) * (size_t)(ctx->cache_n - i - 1));
    ctx->cache_n--;
    ctx->st.cache_entries = ctx->cache_n;
}

static long long wc_total_bytes(const h618_ctx *ctx)
{
    long long total = 0;
    for (int i = 0; i < ctx->cache_n; i++) total += ctx->cache[i].bytes;
    return total;
}

/* an empty, allocated slot for `key` (any older panels for that key are freed); the caller
 * fills it by packing, by copying a blob in, or by adopting one (`own`=0). `rc` is H618_OK
 * or the reason there is none.
 *
 * max_cache_mb bounds the SUM of all entries. A weight that would not fit is refused rather
 * than evicting others: a model larger than the budget walks its layers in the same order
 * every step, and evicting the oldest would then repack every layer on every call. */
/* the panel format of a cached weight: fp16 for every weight in wf16 mode */
static int entry_prec(const h618_ctx *ctx, int b_prec)
{
    return ctx->wf16 ? H618_F16 : panel_prec(b_prec);
}

static wc_entry *wc_slot(h618_ctx *ctx, uint64_t key, int N, int K, int b_prec, int tb,
                         int own, uint64_t owner, int *rc)
{
    wc_entry *e = wc_find(ctx, key);
    if (e) wc_remove(ctx, (int)(e - ctx->cache));
    int npanels = (N + NR - 1) / NR;
    int kblocks = (K + ctx->kc - 1) / ctx->kc;
    int pp = entry_prec(ctx, b_prec);
    long long total = (long long)kblocks * (long long)npanels * (long long)ctx->kc * NR;
    long long bytes = panels_bytes(total, pp);
    if ((double)wc_total_bytes(ctx) + (double)bytes >
        (double)ctx->cache_mb * 1024.0 * 1024.0) {
        set_err(ctx, "packed weight does not fit: raise the weight-cache size "
                     "(max_cache_mb option / h618_set_wcache_mb / H618_WCACHE_MB)");
        *rc = H618_ERR_NOMEM;
        return NULL;
    }
    void *mem = NULL;
    if (own) {
        mem = malloc((size_t)bytes);
        if (!mem) {
            set_err(ctx, "out of memory for the packed weight");
            *rc = H618_ERR_NOMEM;
            return NULL;
        }
    }
    if (ctx->cache_n >= MAX_CACHE) wc_remove(ctx, 0);       /* table full: drop the oldest */
    e = &ctx->cache[ctx->cache_n++];
    memset(e, 0, sizeof(*e));
    e->packed = mem;
    e->key = key;
    e->n = N;
    e->k = K;
    e->prec = b_prec;
    e->tb = tb;
    e->pp = pp;
    e->npanels = npanels;
    e->kblocks = kblocks;
    e->bytes = bytes;
    e->owns = own;
    e->owner = owner;
    ctx->st.cache_bytes += e->bytes;
    ctx->st.cache_entries = ctx->cache_n;
    *rc = H618_OK;
    return e;
}

static int wc_matches(const h618_ctx *ctx, const wc_entry *e, int N, int K, int b_prec, int tb)
{
    return e && e->packed && e->n == N && e->k == K && e->prec == b_prec && e->tb == tb &&
           e->pp == entry_prec(ctx, b_prec);
}

static int wc_pack(h618_ctx *ctx, uint64_t key, int N, int K, const void *b, int ldb,
                   int b_prec, int transpose_b)
{
    if (wc_matches(ctx, wc_find(ctx, key), N, K, b_prec, transpose_b)) {
        ctx->st.cache_hits++;
        return H618_OK;
    }
    int rc = H618_OK;
    wc_entry *e = wc_slot(ctx, key, N, K, b_prec, transpose_b, 1, 0, &rc);
    if (!e) return rc;
    pack_full(e->packed, e->npanels, ctx->kc, N, K, b, ldb, transpose_b, b_prec, e->pp);
    return H618_OK;
}

/* install panels that were packed earlier (another process, another run) - the caller has to
 * guarantee they came from the same values, shape, precision, panel format and tile
 * configuration */
static int wc_import(h618_ctx *ctx, uint64_t key, int N, int K, int b_prec, int tb,
                     const float *src, long long n)
{
    if (wc_matches(ctx, wc_find(ctx, key), N, K, b_prec, tb)) return H618_OK;
    long long want = panels_bytes(
        (long long)((N + NR - 1) / NR) * (long long)((K + ctx->kc - 1) / ctx->kc) *
        (long long)ctx->kc * (long long)NR, entry_prec(ctx, b_prec)) / 4;
    if (n != want) {
        set_err(ctx, "packed blob size does not match N, K, the panel format or the tile "
                     "configuration");
        return H618_ERR_INVAL;
    }
    int rc = H618_OK;
    wc_entry *e = wc_slot(ctx, key, N, K, b_prec, tb, 1, 0, &rc);
    if (!e) return rc;
    memcpy(e->packed, src, (size_t)want * sizeof(float));
    return H618_OK;
}

/* use panels that stay where they are (a mapped blob): no copy at all, and the entry only
 * borrows them, so the library never frees `src` - `owner` identifies it instead, and
 * h618_wcache_owner() tells the caller when to let go */
static int wc_adopt(h618_ctx *ctx, uint64_t key, int N, int K, int b_prec, int tb,
                    const float *src, long long n, uint64_t owner)
{
    long long want = panels_bytes(
        (long long)((N + NR - 1) / NR) * (long long)((K + ctx->kc - 1) / ctx->kc) *
        (long long)ctx->kc * (long long)NR, entry_prec(ctx, b_prec)) / 4;
    if (n != want) {
        set_err(ctx, "packed blob size does not match N, K, the panel format or the tile "
                     "configuration");
        return H618_ERR_INVAL;
    }
    wc_entry *cur = wc_find(ctx, key);
    if (cur && cur->packed == src && cur->n == N && cur->k == K) {
        ctx->st.cache_hits++;
        return H618_OK;
    }
    int rc = H618_OK;
    wc_entry *e = wc_slot(ctx, key, N, K, b_prec, tb, 0, owner, &rc);
    if (!e) return rc;
    e->packed = (void *)src;
    return H618_OK;
}

#if H618_PTHREAD
static void pool_after_fork(h618_ctx *ctx);
#endif

/* ------------------------------------------------------------------ driver */
static void zero_stats(h618_ctx *ctx)
{
    memset(&ctx->st, 0, sizeof(ctx->st));
    ctx->st.threads = ctx->threads;
    ctx->st.cache_entries = ctx->cache_n;
    for (int i = 0; i < ctx->cache_n; i++) ctx->st.cache_bytes += ctx->cache[i].bytes;
}

static int run_gemm(h618_ctx *ctx, int M, int N, int K,
                    const void *a, int lda, int a_prec,
                    const void *b, int ldb, int b_prec, int transpose_b,
                    float *c, int ldc, int accumulate, const float *bias, int relu,
                    wc_entry *w)
{
    double t0 = now_s();
#if H618_PTHREAD
    pool_after_fork(ctx);
#endif
    if (!accumulate) memset(c, 0, sizeof(float) * (size_t)M * (size_t)ldc);

    /* the panel format follows the cached weight when there is one, else the operands */
    int pp = w ? w->pp : panel_prec2(a_prec, b_prec);
    const size_t bes = (size_t)pel_of(pp);            /* bytes per element of B's panels */
    const int w16 = !H618_F16_PANELS && pp == H618_F16;
    if (w16) pp = H618_F32;                           /* A and the kernels stay fp32 */
    int npanels = (N + NR - 1) / NR;
    /* cached panels are all there already; an uncached B is packed nc columns at a time */
    int pblock = w ? npanels : ctx->nc / NR;
    if (pblock < 1) pblock = 1;

    int mrows_max = M < MBLOCK ? M : MBLOCK;
    size_t need = (size_t)cdiv(mrows_max, MR) * MR * (size_t)(K < ctx->kc ? K : ctx->kc) *
                  (size_t)pel_of(pp);
    if (need > ctx->bufA_bytes) {
        void *grown = realloc(ctx->bufA, need);
        if (!grown) {
            set_err(ctx, "out of memory for the packed A block");
            return H618_ERR_NOMEM;
        }
        ctx->bufA = (float *)grown;
        ctx->bufA_bytes = need;
    }

    for (int mb = 0; mb < M; mb += MBLOCK) {
        int rows = M - mb < MBLOCK ? M - mb : MBLOCK;
        for (int k0 = 0; k0 < K; k0 += ctx->kc) {
            int kc = K - k0 < ctx->kc ? K - k0 : ctx->kc;
            int kb = k0 / ctx->kc;

            gemm_task g;
            g.M = M; g.N = N; g.K = K; g.kc = kc; g.k0 = k0;
            g.rows = rows; g.bufA = ctx->bufA;
            g.pp = pp;
            g.w16 = w16;
            g.n12 = H618_HAS_12X8 && ctx->use12 && pp == H618_F32 ? rows / (3 * MR) * (3 * MR) : 0;
            g.a = (const char *)a + (size_t)mb * (size_t)lda * (a_prec == H618_F32 ? 4 : 2);
            g.lda = lda; g.a_prec = a_prec;
            g.c = c + (size_t)mb * (size_t)ldc; g.ldc = ldc;
            g.final = (k0 + kc >= K);
            g.bias = bias; g.relu = relu;

            /* A is packed once per k block and reused for every column block of B */
            double p0 = now_s();
            pack_task pt;
            pt.g = &g;
            pt.chunk = cdiv(cdiv(rows, MR), ctx->threads > 1 &&
                            (long long)rows * kc >= PAR_MIN_MACS / 4 ? ctx->threads : 1);
            if (g.n12) pt.chunk = cdiv(pt.chunk, 3) * 3;
            pool_run(ctx, pack_a_fn, &pt, cdiv(cdiv(rows, MR), pt.chunk));
            ctx->st.pack_us += (now_s() - p0) * 1e6;

            for (int j0 = 0; j0 < npanels; j0 += pblock) {
                int np = npanels - j0 < pblock ? npanels - j0 : pblock;
                g.p0 = j0; g.np = np;
                if (w) {
                    g.bufB = (const char *)w->packed +
                             (size_t)((size_t)kb * (size_t)w->npanels + (size_t)j0) *
                             (size_t)ctx->kc * NR * bes;
                    g.ldpb = (int)((size_t)ctx->kc * NR * bes); /* always kc_block rows */
                } else {
                    p0 = now_s();
                    pt.bufB = ctx->bufB; pt.b = b; pt.ldb = ldb;
                    pt.transpose_b = transpose_b; pt.b_prec = b_prec;
                    pt.chunk = cdiv(np, ctx->threads > 1 &&
                                    (long long)np * NR * kc >= PAR_MIN_MACS / 4
                                    ? ctx->threads : 1);
                    pool_run(ctx, pack_b_fn, &pt, cdiv(np, pt.chunk));
                    ctx->st.pack_us += (now_s() - p0) * 1e6;
                    g.bufB = ctx->bufB;
                    g.ldpb = kc * NR * (int)bes;
                }
                double c0 = now_s();
                int ntasks = plan_tasks(&g, ctx->threads, ctx->mc,
                                        (long long)rows * np * NR * kc);
                pool_run(ctx, gemm_task_fn, &g, ntasks);
                ctx->st.compute_us += (now_s() - c0) * 1e6;
            }
        }
    }
    ctx->st.total_us = (now_s() - t0) * 1e6;
    ctx->st.calls++;
    ctx->st.macs += (long long)M * (long long)N * (long long)K;
    ctx->st.threads = ctx->threads;
    ctx->st.cache_entries = ctx->cache_n;
    return H618_OK;
}

static int arg_int(const char *opts, const char *name, int def)
{
    if (!opts) return def;
    const char *p = strstr(opts, name);
    if (!p) return def;
    p = strchr(p, '=');
    if (!p) return def;
    int v = atoi(p + 1);
    return v > 0 ? v : def;
}

/* ------------------------------------------------------------------ lifecycle */
#if H618_PTHREAD
static void pool_start(h618_ctx *ctx)
{
    if (ctx->pool_ready) return;
    ctx->nworkers = ctx->threads - 1;
    for (int i = 0; i < ctx->nworkers; i++) {
        ctx->wargs[i].ctx = ctx;
        ctx->wargs[i].tid = i + 1;
        if (pthread_create(&ctx->workers[i], NULL, worker_main, &ctx->wargs[i]) != 0) {
            ctx->nworkers = i;
            break;
        }
    }
    ctx->pool_ready = 1;
}

/* In a forked child (a DataLoader worker, say) only the calling thread exists. Joining or
 * waiting for the others would hang, so forget them and start a fresh pool. */
static void pool_after_fork(h618_ctx *ctx)
{
    if (ctx->owner_pid == getpid()) return;
    pthread_mutex_init(&ctx->mu, NULL);
    pthread_cond_init(&ctx->cv_work, NULL);
    pthread_cond_init(&ctx->cv_done, NULL);
    memset(&ctx->sh, 0, sizeof(ctx->sh));
    ctx->nworkers = 0;
    ctx->pool_ready = 0;
    ctx->owner_pid = getpid();
    pool_start(ctx);
}

static void pool_stop(h618_ctx *ctx)
{
    if (!ctx->pool_ready) return;
    pthread_mutex_lock(&ctx->mu);
    ctx->sh.stop = 1;
    pthread_cond_broadcast(&ctx->cv_work);
    pthread_mutex_unlock(&ctx->mu);
    for (int i = 0; i < ctx->nworkers; i++) pthread_join(ctx->workers[i], NULL);
    ctx->nworkers = 0;
    ctx->pool_ready = 0;
    pthread_mutex_lock(&ctx->mu);
    ctx->sh.stop = 0;
    ctx->sh.gen = 0;
    pthread_mutex_unlock(&ctx->mu);
}
#endif

h618_ctx *h618_open(const char *opts)
{
    h618_ctx *ctx = (h618_ctx *)calloc(1, sizeof(h618_ctx));
    if (!ctx) return NULL;
    ctx->threads = arg_int(opts, "threads", 1);
    ctx->mc = arg_int(opts, "mc", 64);
    ctx->nc = arg_int(opts, "nc", 768);
    ctx->kc = arg_int(opts, "kc", 256);
    ctx->use12 = !arg_int(opts, "no12", 0);
    ctx->wf16 = !H618_F16_PANELS && arg_int(opts, "wf16", 0) && ctx->kc <= W16_MAX_KC;
    ctx->cache_mb = arg_int(opts, "max_cache_mb", 128);
    if (ctx->threads < 1) ctx->threads = 1;
    if (ctx->threads > MAX_POOL) ctx->threads = MAX_POOL;
    if (ctx->mc % MR) ctx->mc += MR - (ctx->mc % MR);
    if (ctx->nc % NR) ctx->nc += NR - (ctx->nc % NR);
    ctx->bufB = (float *)malloc(sizeof(float) * (size_t)ctx->nc * ctx->kc);
    if (!ctx->bufB) {
        free(ctx);
        return NULL;
    }
#if H618_PTHREAD
    pthread_mutex_init(&ctx->mu, NULL);
    pthread_cond_init(&ctx->cv_work, NULL);
    pthread_cond_init(&ctx->cv_done, NULL);
    ctx->owner_pid = getpid();
    pool_start(ctx);
#endif
    zero_stats(ctx);
    return ctx;
}

int h618_set_threads(h618_ctx *ctx, int n)
{
    if (!ctx) return H618_ERR_INVAL;
    if (n < 1) n = 1;
    if (n > MAX_POOL) n = MAX_POOL;
    if (n == ctx->threads) return H618_OK;
#if H618_PTHREAD
    pool_after_fork(ctx);
    pool_stop(ctx);
#endif
    ctx->threads = n;
#if H618_PTHREAD
    pool_start(ctx);
#endif
    ctx->st.threads = n;
    return H618_OK;
}

int h618_set_tiles(h618_ctx *ctx, int mc, int nc, int kc)
{
    if (!ctx || mc <= 0 || nc <= 0 || kc <= 0) return H618_ERR_INVAL;
    if (mc % MR) mc += MR - (mc % MR);
    if (nc % NR) nc += NR - (nc % NR);
    if (ctx->wf16 && kc > W16_MAX_KC) {  /* a task widens one kc x NR panel on its stack */
        snprintf(ctx->err, sizeof(ctx->err), "set_tiles: wf16 needs kc <= %d, got %d",
                 W16_MAX_KC, kc);
        return H618_ERR_INVAL;
    }
    float *b = (float *)realloc(ctx->bufB, sizeof(float) * (size_t)nc * kc);
    if (!b) return H618_ERR_NOMEM;
    ctx->bufB = b;
    ctx->mc = mc;
    ctx->nc = nc;
    if (kc != ctx->kc) {                 /* panels are blocked by kc: they no longer line up */
        for (int i = 0; i < ctx->cache_n; i++) wc_free_entry(&ctx->cache[i]);
        ctx->cache_n = 0;
        ctx->st.cache_bytes = 0;
        ctx->st.cache_entries = 0;
    }
    ctx->kc = kc;
    return H618_OK;
}

void h618_close(h618_ctx *ctx)
{
    if (!ctx) return;
#if H618_PTHREAD
    pool_after_fork(ctx);
    pool_stop(ctx);
    pthread_mutex_destroy(&ctx->mu);
    pthread_cond_destroy(&ctx->cv_work);
    pthread_cond_destroy(&ctx->cv_done);
#endif
    for (int i = 0; i < ctx->cache_n; i++) wc_free_entry(&ctx->cache[i]);
    free(ctx->bufA);
    free(ctx->bufB);
    free(ctx);
}

const char *h618_last_error(h618_ctx *ctx)
{
    return ctx ? ctx->err : "no context";
}

const char *h618_build_info(void)
{
    static char info[192];
    static int done = 0;
    if (!done) {
#if H618_F16_PANELS
        const char *panels = "f16/f32";
#else
        const char *panels = "f32";
#endif
#if H618_NEON && defined(__ARM_FEATURE_FP16_FML)
        const char *fml = "fml";
#else
        const char *fml = "-";
#endif
        snprintf(info, sizeof(info), "h618_neon MR=%d NR=%d neon=%s sync=%s f16=%s panels=%s k12x8=%s",
                 MR, NR, H618_NEON ? "yes" : "no", H618_PTHREAD ? "pthread" : "serial",
                 fml, panels,
                 H618_HAS_12X8 ? "yes" : "no");
        done = 1;
    }
    return info;
}

void h618_get_stats(h618_ctx *ctx, h618_stats *out)
{
    if (!ctx || !out) return;
    *out = ctx->st;
    out->threads = ctx->threads;
    out->cache_entries = ctx->cache_n;
    out->cache_bytes = 0;
    for (int i = 0; i < ctx->cache_n; i++) out->cache_bytes += ctx->cache[i].bytes;
}

void h618_reset_stats(h618_ctx *ctx)
{
    if (!ctx) return;
    zero_stats(ctx);
}

/* ------------------------------------------------------------------ public GEMM */
static int check_args(h618_ctx *ctx, int M, int N, int K,
                      const void *a, int lda, int a_prec,
                      void *c, int ldc, int c_prec)
{
    if (!ctx) return H618_ERR_INVAL;
    if (M < 0 || N < 0 || K < 0) { set_err(ctx, "negative dimension"); return H618_ERR_INVAL; }
    if (M == 0 || N == 0) return H618_OK;
    if (!a || !c) { set_err(ctx, "null buffer"); return H618_ERR_INVAL; }
    if (a_prec < H618_F32 || a_prec > H618_BF16) { set_err(ctx, "bad A precision"); return H618_ERR_INVAL; }
    if (lda < K) { set_err(ctx, "lda < K"); return H618_ERR_INVAL; }
    if (ldc < N) { set_err(ctx, "ldc < N"); return H618_ERR_INVAL; }
    if (c_prec != H618_F32) { set_err(ctx, "only float32 output"); return H618_ERR_INVAL; }
    return H618_OK;
}

int h618_gemm(h618_ctx *ctx, int M, int N, int K,
              const void *a, int lda, int a_prec,
              const void *b, int ldb, int b_prec, int transpose_b,
              void *c, int ldc, int c_prec, int accumulate,
              const void *bias, int relu)
{
    int rc = check_args(ctx, M, N, K, a, lda, a_prec, c, ldc, c_prec);
    if (rc != H618_OK || M == 0 || N == 0) return rc;
    if (!b) { set_err(ctx, "null B"); return H618_ERR_INVAL; }
    if (b_prec < H618_F32 || b_prec > H618_BF16) { set_err(ctx, "bad B precision"); return H618_ERR_INVAL; }
    /* B is [K,N] row-major, or [N,K] row-major when transposed */
    if (ldb < (transpose_b ? K : N)) { set_err(ctx, "ldb too small"); return H618_ERR_INVAL; }
    return run_gemm(ctx, M, N, K, a, lda, a_prec, b, ldb, b_prec, transpose_b,
                    (float *)c, ldc, accumulate, (const float *)bias, relu, NULL);
}

/* ------------------------------------------------------------------ INT8 linear (inference) */
/* C = A @ B with B quantized once to int8 (one scale per output column) and each row of A
 * quantized when it arrives (one scale per row). Products and sums are exact integers; all of
 * the error is in the two roundings. The Cortex-A53 has no SDOT, so the kernel uses plain
 * Armv8.0: weights are stored as adjacent (k, k+1) pairs per column, SMULL/SMULL2 multiply
 * them by the repeated activation pair, and SADALP adds each pair into its own column.
 *
 * Panels are 8 columns wide and K is padded to a multiple of 8:
 *     packed[panel][(k/2)*16 + 2*j + (k&1)]
 * The caller owns the packed bytes and the column scales, so there is no cache to manage.
 * It is built for batches of one or a few rows, where reading B from DRAM is the limit; for
 * large batches the float32 GEMM above is the faster tool. */
#define I8_MAX_K 131072       /* K * 127 * 127 must fit in int32 */

static inline int pad8(int n)
{
    return (n + 7) & ~7;
}

#if H618_NEON && defined(__aarch64__)
#define H618_I8_NEON 1
#else
#define H618_I8_NEON 0
#endif

/* out[8] = a[0..K8) @ panel */
static void i8_panel(int K8, const int8_t *a, const int8_t *w, int32_t *out)
{
#if H618_I8_NEON
    int32x4_t l0 = vdupq_n_s32(0), h0 = l0, l1 = l0, h1 = l0, l2 = l0, h2 = l0, l3 = l0, h3 = l0;
#define I8_STEP(i, L, H)                                                                   \
    do {                                                                                   \
        int8x16_t ap = vreinterpretq_s8_u16(                                               \
            vld1q_dup_u16((const uint16_t *)(const void *)(a + k + 2 * (i))));             \
        int8x16_t wv = vld1q_s8(w + 16 * (i));                                             \
        L = vpadalq_s16(L, vmull_s8(vget_low_s8(wv), vget_low_s8(ap)));                    \
        H = vpadalq_s16(H, vmull_high_s8(wv, ap));                                         \
    } while (0)
    for (int k = 0; k < K8; k += 8, w += 64) {
        __builtin_prefetch(w + 384);
        I8_STEP(0, l0, h0);
        I8_STEP(1, l1, h1);
        I8_STEP(2, l2, h2);
        I8_STEP(3, l3, h3);
    }
#undef I8_STEP
    vst1q_s32(out, vaddq_s32(vaddq_s32(l0, l1), vaddq_s32(l2, l3)));
    vst1q_s32(out + 4, vaddq_s32(vaddq_s32(h0, h1), vaddq_s32(h2, h3)));
#else
    memset(out, 0, 8 * sizeof(*out));
    for (int k = 0; k < K8; k++)
        for (int j = 0; j < 8; j++) out[j] += a[k] * w[(k / 2) * 16 + 2 * j + (k & 1)];
#endif
}

/* Quantize one row of A into q[pad8(K)] (the tail is zero); returns the scale. A row holding
 * Inf or NaN gets a NaN scale, so its outputs are NaN instead of plausible numbers. */
static float i8_quantize_row(const float *x, int8_t *q, int K)
{
    float top = 0.f;
    int bad = 0, i = 0;
#if H618_I8_NEON
    float32x4_t mx = vdupq_n_f32(0.f);
    uint32x4_t fin = vdupq_n_u32(0xffffffffu);
    const float32x4_t inf = vdupq_n_f32(INFINITY);
    for (; i + 4 <= K; i += 4) {
        float32x4_t v = vabsq_f32(vld1q_f32(x + i));
        fin = vandq_u32(fin, vcltq_f32(v, inf));         /* false for Inf and for NaN */
        mx = vmaxq_f32(mx, v);
    }
    bad = vminvq_u32(fin) == 0;
    top = vmaxvq_f32(mx);
#endif
    for (; i < K; i++) {
        const float v = fabsf(x[i]);
        if (!(v < INFINITY)) bad = 1;
        else if (v > top) top = v;
    }
    if (bad || !(top > 1e-30f)) {                        /* nothing usable, or all zeros */
        memset(q, 0, (size_t)pad8(K));
        return bad ? NAN : 0.f;
    }
    const float inv = 127.f / top;
    i = 0;
#if H618_I8_NEON
    for (; i + 8 <= K; i += 8) {
        int32x4_t lo = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i), inv));
        int32x4_t hi = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i + 4), inv));
        vst1_s8(q + i, vqmovn_s16(vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi))));
    }
#endif
    for (; i < K; i++) q[i] = (int8_t)lrintf(x[i] * inv);
    for (; i < pad8(K); i++) q[i] = 0;
    return top / 127.f;
}

typedef struct {
    int M, N, K8, chunk, rchunk;
    const float *a;
    int lda;
    int8_t *qa;
    float *sa;
    const int8_t *packed;
    const float *scales;
    float *c;
    int ldc, K;
    const float *bias;
    int relu;
} i8_task;

static void i8_quantize_fn(void *arg, int t, int tid)
{
    i8_task *g = (i8_task *)arg;
    (void)tid;
    int end = (t + 1) * g->rchunk;
    if (end > g->M) end = g->M;
    for (int m = t * g->rchunk; m < end; m++)
        g->sa[m] = i8_quantize_row(g->a + (size_t)m * g->lda, g->qa + (size_t)m * g->K8, g->K);
}

/* a task is a run of column panels over every row: each panel is reused while it is in L1 */
static void i8_gemm_fn(void *arg, int t, int tid)
{
    i8_task *g = (i8_task *)arg;
    (void)tid;
    const int npanels = cdiv(g->N, NR);
    int end = (t + 1) * g->chunk;
    if (end > npanels) end = npanels;
    for (int p = t * g->chunk; p < end; p++) {
        const int8_t *w = g->packed + (size_t)p * (size_t)g->K8 * NR;
        const int cols = g->N - p * NR < NR ? g->N - p * NR : NR;
        for (int m = 0; m < g->M; m++) {
            int32_t acc[NR];
            float *row = g->c + (size_t)m * g->ldc + (size_t)p * NR;
            i8_panel(g->K8, g->qa + (size_t)m * g->K8, w, acc);
            for (int j = 0; j < cols; j++)
                row[j] = (float)acc[j] * (g->scales[p * NR + j] * g->sa[m]);
            epilogue(row, g->ldc, 1, cols, g->bias ? g->bias + p * NR : NULL, g->relu);
        }
    }
}

long long h618_i8_size(int N, int K)
{
    if (N <= 0 || K <= 0 || K > I8_MAX_K || N > INT32_MAX - NR) return 0;
    return (long long)pad8(N) * (long long)pad8(K);
}

int h618_i8_pack(h618_ctx *ctx, int N, int K, const float *w, int ldw, int transpose_w,
                 int8_t *packed, float *scales)
{
    if (!ctx) return H618_ERR_INVAL;
    if (!w || !packed || !scales || !h618_i8_size(N, K) || ldw < (transpose_w ? K : N)) {
        set_err(ctx, "i8_pack: bad arguments (K is limited to 131072)");
        return H618_ERR_INVAL;
    }
    /* w is [K,N], or [N,K] with transpose_w (torch's Linear layout) */
    const size_t step_k = transpose_w ? 1 : (size_t)ldw;
    const size_t step_n = transpose_w ? (size_t)ldw : 1;
    const int K8 = pad8(K);
    memset(packed, 0, (size_t)h618_i8_size(N, K));
    for (int j = 0; j < pad8(N); j++) scales[j] = 0.f;
    for (int j = 0; j < N; j++) {
        const float *col = w + (size_t)j * step_n;
        float top = 0.f;
        for (int k = 0; k < K; k++) {
            const float v = fabsf(col[(size_t)k * step_k]);
            if (!(v < INFINITY)) {
                set_err(ctx, "i8_pack: the weight holds Inf or NaN");
                return H618_ERR_INVAL;
            }
            if (v > top) top = v;
        }
        if (!(top > 1e-30f)) continue;
        scales[j] = top / 127.f;
        const float inv = 127.f / top;
        int8_t *panel = packed + (size_t)(j / NR) * (size_t)K8 * NR;
        for (int k = 0; k < K; k++)
            panel[(size_t)(k / 2) * 16 + 2 * (j % NR) + (k & 1)] =
                (int8_t)lrintf(col[(size_t)k * step_k] * inv);
    }
    return H618_OK;
}

int h618_i8_gemm(h618_ctx *ctx, int M, int N, int K, const float *a, int lda,
                 const int8_t *packed, const float *scales, float *c, int ldc,
                 const float *bias, int relu)
{
    int rc = check_args(ctx, M, N, K, a, lda, H618_F32, c, ldc, H618_F32);
    if (rc != H618_OK || M == 0 || N == 0) return rc;
    if (!packed || !scales || !h618_i8_size(N, K)) {
        set_err(ctx, "i8_gemm: bad packed weight, or K above 131072");
        return H618_ERR_INVAL;
    }
    double t0 = now_s();
#if H618_PTHREAD
    pool_after_fork(ctx);
#endif
    const int K8 = pad8(K);
    const size_t qbytes = ((size_t)M * K8 + 15) & ~(size_t)15;
    const size_t need = qbytes + (size_t)M * sizeof(float);
    if (need > ctx->bufA_bytes) {
        void *grown = realloc(ctx->bufA, need);
        if (!grown) {
            set_err(ctx, "out of memory for the quantized A");
            return H618_ERR_NOMEM;
        }
        ctx->bufA = (float *)grown;
        ctx->bufA_bytes = need;
    }
    i8_task g;
    memset(&g, 0, sizeof(g));
    g.M = M; g.N = N; g.K = K; g.K8 = K8;
    g.a = a; g.lda = lda;
    g.qa = (int8_t *)ctx->bufA;
    g.sa = (float *)(void *)((char *)ctx->bufA + qbytes);
    g.packed = packed; g.scales = scales;
    g.c = c; g.ldc = ldc;
    g.bias = bias; g.relu = relu;

    const long long macs = (long long)M * N * K;
    const int want = (ctx->threads > 1 && macs >= PAR_MIN_MACS) ? 4 * ctx->threads : 1;
    g.rchunk = (long long)M * K >= 65536 ? cdiv(M, want) : M;
    pool_run(ctx, i8_quantize_fn, &g, cdiv(M, g.rchunk));
    const int npanels = cdiv(N, NR);
    g.chunk = cdiv(npanels, want);
    pool_run(ctx, i8_gemm_fn, &g, cdiv(npanels, g.chunk));

    ctx->st.total_us = (now_s() - t0) * 1e6;
    ctx->st.calls++;
    ctx->st.macs += macs;
    ctx->st.threads = ctx->threads;
    return H618_OK;
}

/* ------------------------------------------------------------------ weight cache */
int h618_wcache_pack(h618_ctx *ctx, uint64_t key, int N, int K,
                     const void *b, int ldb, int b_prec, int transpose_b)
{
    if (!ctx || !b || N <= 0 || K <= 0) return H618_ERR_INVAL;
    if (b_prec < H618_F32 || b_prec > H618_BF16) return H618_ERR_INVAL;
    if (ldb < (transpose_b ? K : N)) return H618_ERR_INVAL;
    return wc_pack(ctx, key, N, K, b, ldb, b_prec, transpose_b);
}

int h618_wcache_gemm(h618_ctx *ctx, uint64_t key, int M, int N, int K,
                     const void *a, int lda, int a_prec,
                     void *c, int ldc, int c_prec, int accumulate,
                     const void *bias, int relu)
{
    int rc = check_args(ctx, M, N, K, a, lda, a_prec, c, ldc, c_prec);
    if (rc != H618_OK || M == 0 || N == 0) return rc;
    wc_entry *e = wc_find(ctx, key);
    if (!e || !e->packed || e->n != N || e->k != K) {
        set_err(ctx, "weight key not packed for this shape");
        return H618_ERR_STATE;
    }
    ctx->st.cache_hits++;
    return run_gemm(ctx, M, N, K, a, lda, a_prec, NULL, 0, H618_F32, 0,
                    (float *)c, ldc, accumulate, (const float *)bias, relu, e);
}

int h618_wcache_drop(h618_ctx *ctx, uint64_t key)
{
    if (!ctx) return H618_ERR_INVAL;
    for (int i = 0; i < ctx->cache_n; i++) {
        if (ctx->cache[i].key == key) {
            ctx->st.cache_bytes -= ctx->cache[i].bytes;
            wc_free_entry(&ctx->cache[i]);
            memmove(&ctx->cache[i], &ctx->cache[i + 1],
                    sizeof(wc_entry) * (size_t)(ctx->cache_n - i - 1));
            ctx->cache_n--;
            ctx->st.cache_entries = ctx->cache_n;
            return H618_OK;
        }
    }
    return H618_OK;
}

int h618_wcache_clear(h618_ctx *ctx)
{
    if (!ctx) return H618_ERR_INVAL;
    for (int i = 0; i < ctx->cache_n; i++) wc_free_entry(&ctx->cache[i]);
    ctx->cache_n = 0;
    ctx->st.cache_bytes = 0;
    ctx->st.cache_entries = 0;
    return H618_OK;
}

int h618_set_wcache_mb(h618_ctx *ctx, int mb)
{
    if (!ctx || mb < 0) return H618_ERR_INVAL;
    ctx->cache_mb = mb;
    return H618_OK;
}

/* floats a packed B[N, K] occupies with the current tile configuration and float32 panels
 * (0: bad argument). Float32 panels are the widest format, so this is also the size to
 * allocate for any precision; h618_wcache_size_prec() gives the exact count. */
long long h618_wcache_size(h618_ctx *ctx, int N, int K)
{
    if (!ctx || N <= 0 || K <= 0) return 0;
    return panels_bytes((long long)((N + NR - 1) / NR) * (long long)((K + ctx->kc - 1) / ctx->kc)
                        * (long long)ctx->kc * (long long)NR, H618_F32) / 4;
}

/* the same for a packed B stored in `b_prec`: fp16 panels on a build with FP16 FML (half the
 * floats), float32 panels everywhere else */
long long h618_wcache_size_prec(h618_ctx *ctx, int N, int K, int b_prec)
{
    if (!ctx || N <= 0 || K <= 0) return 0;
    if (b_prec < H618_F32 || b_prec > H618_BF16) return 0;
    return panels_bytes((long long)((N + NR - 1) / NR) * (long long)((K + ctx->kc - 1) / ctx->kc)
                        * (long long)ctx->kc * (long long)NR, entry_prec(ctx, b_prec)) / 4;
}

/* the element type this build keeps a packed B of `b_prec` in (H618_F16 or H618_F32) - a
 * persisted blob is only valid for the format it was written with */
int h618_panel_prec(int b_prec)
{
    if (b_prec < H618_F32 || b_prec > H618_BF16) return H618_F32;
    return panel_prec(b_prec);
}

int h618_ctx_panel_prec(h618_ctx *ctx, int b_prec)
{
    if (!ctx || b_prec < H618_F32 || b_prec > H618_BF16) return H618_F32;
    return entry_prec(ctx, b_prec);
}

/* the packed panels depend on NR and on the k tile, so a blob is only valid while both match */
int h618_wcache_layout(h618_ctx *ctx, int *kc, int *nr)
{
    if (!ctx) return H618_ERR_INVAL;
    if (kc) *kc = ctx->kc;
    if (nr) *nr = NR;
    return H618_OK;
}

/* copy the packed panels for `key` into `dst` (cap floats); returns the count or < 0 */
long long h618_wcache_export(h618_ctx *ctx, uint64_t key, float *dst, long long cap)
{
    if (!ctx || !dst) return H618_ERR_INVAL;
    wc_entry *e = wc_find(ctx, key);
    if (!e || !e->packed) {
        set_err(ctx, "weight key is not packed");
        return H618_ERR_STATE;
    }
    long long n = e->bytes / 4;
    if (cap < n) {
        set_err(ctx, "buffer too small for the packed weight");
        return H618_ERR_INVAL;
    }
    memcpy(dst, e->packed, (size_t)n * sizeof(float));
    return n;
}

/* install panels produced by h618_wcache_export() on a matching build and tile configuration */
int h618_wcache_import(h618_ctx *ctx, uint64_t key, int N, int K, int b_prec, int transpose_b,
                       const float *src, long long n)
{
    if (!ctx || !src || N <= 0 || K <= 0) return H618_ERR_INVAL;
    if (b_prec < H618_F32 || b_prec > H618_BF16) return H618_ERR_INVAL;
    return wc_import(ctx, key, N, K, b_prec, transpose_b, src, n);
}

/* the same, but the panels are borrowed instead of copied (a mapped blob stays where it is).
 * The library will never free them; `owner` is returned by h618_wcache_owner() so the caller
 * can tell when the entry is gone and the mapping can be closed. */
int h618_wcache_adopt(h618_ctx *ctx, uint64_t key, int N, int K, int b_prec, int transpose_b,
                      const float *panels, long long n, uint64_t owner)
{
    if (!ctx || !panels || N <= 0 || K <= 0) return H618_ERR_INVAL;
    if (b_prec < H618_F32 || b_prec > H618_BF16) return H618_ERR_INVAL;
    return wc_adopt(ctx, key, N, K, b_prec, transpose_b, panels, n, owner);
}

/* -1 when `key` is not packed; otherwise the owner of its panels (0: the library's own) */
long long h618_wcache_owner(h618_ctx *ctx, uint64_t key)
{
    if (!ctx) return -1;
    wc_entry *e = wc_find(ctx, key);
    if (!e || !e->packed) return -1;
    return e->owns ? 0 : (long long)e->owner;
}

/* ------------------------------------------------------------------ element-wise */
#if H618_NEON
static inline float32x4_t vexp4(float32x4_t x)
{
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(88.0f));
    float32x4_t n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.4426950408889634f)));
    float32x4_t r = vfmaq_f32(x, n, vdupq_n_f32(-0.6931471805599453f));
    float32x4_t p = vdupq_n_f32(1.0f / 5040.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 720.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t e = vcvtq_s32_f32(n);
    float32x4_t s = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(e, vdupq_n_s32(127)), 23));
    return vmulq_f32(p, s);
}

static inline float32x4_t vtanh4(float32x4_t x)
{
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-15.0f)), vdupq_n_f32(15.0f));
    float32x4_t e = vexp4(vaddq_f32(x, x));
    return vsubq_f32(vdupq_n_f32(1.0f),
                     vdivq_f32(vdupq_n_f32(2.0f), vaddq_f32(vdupq_n_f32(1.0f), e)));
}
#endif

int h618_silu(h618_ctx *ctx, float *x, long long n)
{
    if (!ctx || (!x && n > 0)) return H618_ERR_INVAL;
    long long i = 0;
#if H618_NEON
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        float32x4_t d = vaddq_f32(vdupq_n_f32(1.0f), vexp4(vnegq_f32(v)));
        vst1q_f32(x + i, vdivq_f32(v, d));
    }
#endif
    for (; i < n; i++) x[i] = x[i] / (1.0f + expf(-x[i]));
    ctx->st.calls++;
    return H618_OK;
}

int h618_gelu(h618_ctx *ctx, float *x, long long n, int approximate)
{
    if (!ctx || (!x && n > 0)) return H618_ERR_INVAL;
    const float c = 0.7071067811865476f;              /* 1/sqrt(2) */
    const float k = 0.7978845608028654f;              /* sqrt(2/pi) */
    long long i = 0;
#if H618_NEON
    if (approximate) {
        for (; i + 4 <= n; i += 4) {
            float32x4_t v = vld1q_f32(x + i);
            float32x4_t v3 = vmulq_f32(vmulq_f32(v, v), v);
            float32x4_t u = vmulq_f32(vdupq_n_f32(k),
                                      vfmaq_f32(v, v3, vdupq_n_f32(0.044715f)));
            float32x4_t t = vaddq_f32(vdupq_n_f32(1.0f), vtanh4(u));
            vst1q_f32(x + i, vmulq_f32(vmulq_f32(vdupq_n_f32(0.5f), v), t));
        }
    } else {
        for (; i + 4 <= n; i += 4) {
            float32x4_t v = vld1q_f32(x + i);
            float t[4];
            vst1q_f32(t, v);
            for (int j = 0; j < 4; j++) t[j] = 0.5f * t[j] * (1.0f + erff(t[j] * c));
            vst1q_f32(x + i, vld1q_f32(t));
        }
    }
#endif
    for (; i < n; i++)
        x[i] = approximate
            ? 0.5f * x[i] * (1.0f + tanhf(k * (x[i] + 0.044715f * x[i] * x[i] * x[i])))
            : 0.5f * x[i] * (1.0f + erff(x[i] * c));
    ctx->st.calls++;
    return H618_OK;
}

int h618_relu(h618_ctx *ctx, float *x, long long n)
{
    if (!ctx || (!x && n > 0)) return H618_ERR_INVAL;
    long long i = 0;
#if H618_NEON
    for (; i + 4 <= n; i += 4)
        vst1q_f32(x + i, vmaxq_f32(vld1q_f32(x + i), vdupq_n_f32(0.f)));
#endif
    for (; i < n; i++) if (x[i] < 0.f) x[i] = 0.f;
    ctx->st.calls++;
    return H618_OK;
}

int h618_axpy(h618_ctx *ctx, float *y, const float *x, float alpha, long long n)
{
    if (!ctx || !y || (!x && n > 0)) return H618_ERR_INVAL;
    long long i = 0;
#if H618_NEON
    float32x4_t a = vdupq_n_f32(alpha);
    for (; i + 4 <= n; i += 4)
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), a, vld1q_f32(x + i)));
#endif
    for (; i < n; i++) y[i] += alpha * x[i];
    ctx->st.calls++;
    return H618_OK;
}

int h618_scale(h618_ctx *ctx, float *x, float alpha, long long n)
{
    if (!ctx || (!x && n > 0)) return H618_ERR_INVAL;
    long long i = 0;
#if H618_NEON
    float32x4_t a = vdupq_n_f32(alpha);
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), a));
#endif
    for (; i < n; i++) x[i] *= alpha;
    ctx->st.calls++;
    return H618_OK;
}

int h618_softmax(h618_ctx *ctx, float *x, int rows, int D)
{
    if (!ctx || !x || rows < 0 || D <= 0) return H618_ERR_INVAL;
    for (int r = 0; r < rows; r++) {
        float *row = x + (size_t)r * D;
        int i = 0;
        float mx = -INFINITY;
#if H618_NEON
        float32x4_t vm = vdupq_n_f32(-INFINITY);
        for (; i + 4 <= D; i += 4) vm = vmaxq_f32(vm, vld1q_f32(row + i));
        mx = vmaxvq_f32(vm);
#endif
        for (; i < D; i++) if (row[i] > mx) mx = row[i];
        i = 0;
        float sum = 0.f;
#if H618_NEON
        float32x4_t vs = vdupq_n_f32(0.f);
        float32x4_t vmx = vdupq_n_f32(mx);
        for (; i + 4 <= D; i += 4) {
            float32x4_t ev = vexp4(vsubq_f32(vld1q_f32(row + i), vmx));
            vst1q_f32(row + i, ev);
            vs = vaddq_f32(vs, ev);
        }
        sum = vaddvq_f32(vs);
#endif
        for (; i < D; i++) { row[i] = expf(row[i] - mx); sum += row[i]; }
        float inv = 1.0f / sum;
        i = 0;
#if H618_NEON
        float32x4_t vi = vdupq_n_f32(inv);
        for (; i + 4 <= D; i += 4) vst1q_f32(row + i, vmulq_f32(vld1q_f32(row + i), vi));
#endif
        for (; i < D; i++) row[i] *= inv;
    }
    ctx->st.calls++;
    return H618_OK;
}

int h618_rmsnorm(h618_ctx *ctx, float *out, const float *x, const float *weight,
                 int rows, int D, float eps)
{
    if (!ctx || !out || !x || rows < 0 || D <= 0) return H618_ERR_INVAL;
    float invd = 1.0f / (float)D;
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * D;
        float *orow = out + (size_t)r * D;
        int i = 0;
        float sumsq = 0.f;
#if H618_NEON
        float32x4_t vs = vdupq_n_f32(0.f);
        for (; i + 4 <= D; i += 4) {
            float32x4_t v = vld1q_f32(xr + i);
            vs = vfmaq_f32(vs, v, v);
        }
        sumsq = vaddvq_f32(vs);
#endif
        for (; i < D; i++) sumsq += xr[i] * xr[i];
        float scale = 1.0f / sqrtf(sumsq * invd + eps);
        i = 0;
#if H618_NEON
        float32x4_t vsc = vdupq_n_f32(scale);
        if (weight) {
            for (; i + 4 <= D; i += 4)
                vst1q_f32(orow + i, vmulq_f32(vmulq_f32(vld1q_f32(xr + i), vsc),
                                              vld1q_f32(weight + i)));
        }
#endif
        for (; i < D; i++) orow[i] = weight ? xr[i] * scale * weight[i] : xr[i] * scale;
    }
    ctx->st.calls++;
    return H618_OK;
}

int h618_layernorm(h618_ctx *ctx, float *out, const float *x, const float *weight,
                   const float *bias, int rows, int D, float eps)
{
    if (!ctx || !out || !x || rows < 0 || D <= 0) return H618_ERR_INVAL;
    float invd = 1.0f / (float)D;
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * D;
        float *orow = out + (size_t)r * D;
        int i = 0;
        float mean = 0.f;
#if H618_NEON
        float32x4_t vsum = vdupq_n_f32(0.f);
        for (; i + 4 <= D; i += 4) vsum = vaddq_f32(vsum, vld1q_f32(xr + i));
        mean = vaddvq_f32(vsum);
#endif
        for (; i < D; i++) mean += xr[i];
        mean *= invd;                  /* after the tail, or the tail is never divided */
        i = 0;
        float var = 0.f;
#if H618_NEON
        float32x4_t vv = vdupq_n_f32(0.f);
        float32x4_t vmn = vdupq_n_f32(mean);
        for (; i + 4 <= D; i += 4) {
            float32x4_t d = vsubq_f32(vld1q_f32(xr + i), vmn);
            vv = vfmaq_f32(vv, d, d);
        }
        var = vaddvq_f32(vv);
#endif
        for (; i < D; i++) { float d = xr[i] - mean; var += d * d; }
        var *= invd;
        float inv = 1.0f / sqrtf(var + eps);
        i = 0;
#if H618_NEON
        float32x4_t vi = vdupq_n_f32(inv);
        if (weight) {
            for (; i + 4 <= D; i += 4) {
                float32x4_t v = vmulq_f32(vsubq_f32(vld1q_f32(xr + i), vmn), vi);
                v = vmulq_f32(v, vld1q_f32(weight + i));
                if (bias) v = vaddq_f32(v, vld1q_f32(bias + i));
                vst1q_f32(orow + i, v);
            }
        }
#endif
        for (; i < D; i++) {
            float v = (xr[i] - mean) * inv;
            if (weight) v *= weight[i];
            if (bias) v += bias[i];
            orow[i] = v;
        }
    }
    ctx->st.calls++;
    return H618_OK;
}

int h618_bias_add(h618_ctx *ctx, float *y, const float *bias, int rows, int D)
{
    if (!ctx || !y || !bias || rows < 0 || D <= 0) return H618_ERR_INVAL;
    for (int r = 0; r < rows; r++) {
        float *row = y + (size_t)r * D;
        int i = 0;
#if H618_NEON
        for (; i + 4 <= D; i += 4)
            vst1q_f32(row + i, vaddq_f32(vld1q_f32(row + i), vld1q_f32(bias + i)));
#endif
        for (; i < D; i++) row[i] += bias[i];
    }
    ctx->st.calls++;
    return H618_OK;
}








