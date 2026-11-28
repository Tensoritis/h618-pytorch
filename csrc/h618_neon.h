/* h618_neon.h - CPU kernel library for h618_torch.
 *
 * GEMM and a few element-wise kernels for the Allwinner H618 (4 x Cortex-A53, Armv8.0 NEON).
 * f16 and bf16 operands are accepted; on this chip they are converted to f32 panels while
 * packing and the accumulation is always f32. (The source also keeps fp16 FML paths for
 * Armv8.2 cores; they are compiled out here.)
 */
#ifndef H618_NEON_H
#define H618_NEON_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define H618_OK          0
#define H618_ERR_INVAL  -1
#define H618_ERR_NOMEM  -2
#define H618_ERR_STATE  -3

/* storage precisions */
#define H618_F32   0
#define H618_F16   1
#define H618_BF16  2

typedef struct h618_ctx h618_ctx;

typedef struct {
    double pack_us;        /* packing A and B into the kernels' layout */
    double compute_us;     /* the micro-kernels (sum over calling threads) */
    double total_us;       /* wall time of the last call */
    double mask_us;        /* element-wise work folded into the epilogue */
    long long calls;
    long long macs;
    int        threads;
    long long  cache_bytes;
    long long  cache_entries;
    long long  cache_hits;
} h618_stats;

/* opts: NULL or "threads=N,max_cache_mb=M,mc=A,nc=B,kc=C" (any subset). Also "wf16=1" (keep
 * cached weights as fp16 and widen them while multiplying; A and the sums stay fp32; needs
 * kc <= 1024) and "no12=1" (switch the 12x8 kernel off). */
h618_ctx   *h618_open(const char *opts);
void        h618_close(h618_ctx *ctx);
int         h618_set_threads(h618_ctx *ctx, int n);
int         h618_set_tiles(h618_ctx *ctx, int mc, int nc, int kc);
const char *h618_last_error(h618_ctx *ctx);
const char *h618_build_info(void);
void        h618_get_stats(h618_ctx *ctx, h618_stats *out);
void        h618_reset_stats(h618_ctx *ctx);

/* C[M,N] = A[M,K] @ B[K,N]   (transpose_b: B is stored as [N,K])
 * c_prec is H618_F32 or H618_F16. accumulate=1 adds into C. bias (length N) and relu are
 * applied while the tile is written back. */
int h618_gemm(h618_ctx *ctx, int M, int N, int K,
              const void *a, int lda, int a_prec,
              const void *b, int ldb, int b_prec, int transpose_b,
              void *c, int ldc, int c_prec, int accumulate,
              const void *bias, int relu);

/* C[M,N] = A[M,K] @ B[K,N] with B's packed form kept in the cache under `key`.
 * h618_wcache_pack() packs (and re-packs when a key's shape changes); h618_wcache_gemm()
 * uses the cached panel and fails with H618_ERR_STATE if the key is not packed. */
int h618_wcache_pack(h618_ctx *ctx, uint64_t key, int N, int K,
                     const void *b, int ldb, int b_prec, int transpose_b);
int h618_wcache_gemm(h618_ctx *ctx, uint64_t key, int M, int N, int K,
                     const void *a, int lda, int a_prec,
                     void *c, int ldc, int c_prec, int accumulate,
                     const void *bias, int relu);
int h618_wcache_drop(h618_ctx *ctx, uint64_t key);
int h618_wcache_clear(h618_ctx *ctx);
int h618_set_wcache_mb(h618_ctx *ctx, int mb);

/* Persisting packed weights: the panels of a packed B can be copied out and back in, so a
 * weight that was packed once can be restored without re-packing (no conversion, no scatter).
 * A blob is only valid for the same build, (N, K), precision, transpose flag, panel format
 * (h618_panel_prec) and tile configuration - h618_wcache_layout() reports the last two, and
 * h618_wcache_size_prec() the length in float32 slots. On a build with FP16 FML an f16 weight
 * packs to fp16 panels, so its blob is half the size of the float32 one.
 *
 * h618_wcache_adopt() does the same without copying: the panels are used where they are (map
 * the blob and never read it twice). The library does not take ownership; h618_wcache_owner()
 * returns the `owner` handle while the entry lives, so the caller knows when to unmap. */
long long h618_wcache_size(h618_ctx *ctx, int N, int K);              /* float32 panels */
long long h618_wcache_size_prec(h618_ctx *ctx, int N, int K, int b_prec);
int       h618_panel_prec(int b_prec);          /* H618_F16 or H618_F32: the build's format */
int       h618_ctx_panel_prec(h618_ctx *ctx, int b_prec);   /* ...this context's (wf16) */
int       h618_wcache_layout(h618_ctx *ctx, int *kc, int *nr);
long long h618_wcache_export(h618_ctx *ctx, uint64_t key, float *dst, long long cap);
int       h618_wcache_import(h618_ctx *ctx, uint64_t key, int N, int K, int b_prec,
                             int transpose_b, const float *src, long long n);
int       h618_wcache_adopt(h618_ctx *ctx, uint64_t key, int N, int K, int b_prec,
                            int transpose_b, const float *panels, long long n, uint64_t owner);
long long h618_wcache_owner(h618_ctx *ctx, uint64_t key);

/* INT8 linear, inference only: C[M,N] = A[M,K] @ B (+ bias) (ReLU) with B in int8.
 * h618_i8_pack() quantizes a float32 weight once ([K,N], or [N,K] with transpose_w=1) with one
 * scale per output column; `packed` takes h618_i8_size(N, K) bytes and `scales` takes N
 * rounded up to a multiple of 8 floats. Both belong to the caller. h618_i8_gemm() quantizes
 * each row of A with its own scale. K is limited to 131072. Meant for small M. */
long long h618_i8_size(int N, int K);                  /* 0 if the shape is not supported */
int h618_i8_pack(h618_ctx *ctx, int N, int K, const float *w, int ldw, int transpose_w,
                 int8_t *packed, float *scales);
int h618_i8_gemm(h618_ctx *ctx, int M, int N, int K, const float *a, int lda,
                 const int8_t *packed, const float *scales, float *c, int ldc,
                 const float *bias, int relu);

/* Fused element-wise kernels (float32, in place unless noted). */
int h618_silu(h618_ctx *ctx, float *x, long long n);
int h618_gelu(h618_ctx *ctx, float *x, long long n, int approximate);   /* 0: erf, 1: tanh */
int h618_relu(h618_ctx *ctx, float *x, long long n);
int h618_axpy(h618_ctx *ctx, float *y, const float *x, float alpha, long long n);   /* y += alpha*x */
int h618_scale(h618_ctx *ctx, float *x, float alpha, long long n);
int h618_softmax(h618_ctx *ctx, float *x, int rows, int D);
int h618_rmsnorm(h618_ctx *ctx, float *out, const float *x, const float *weight,
                 int rows, int D, float eps);
int h618_layernorm(h618_ctx *ctx, float *out, const float *x, const float *weight,
                   const float *bias, int rows, int D, float eps);
/* y[rows,D] += bias[D] */
int h618_bias_add(h618_ctx *ctx, float *y, const float *bias, int rows, int D);

#ifdef __cplusplus
}
#endif
#endif /* H618_NEON_H */
