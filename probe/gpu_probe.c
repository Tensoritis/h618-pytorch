/* Mali-G31 go/no-go probe: is the GPU worth a backend?
 *
 * Uses OpenGL ES 3.1 compute shaders through EGL, loading everything at run time, so it needs
 * no graphics headers or -dev packages. It measures dispatch latency, arithmetic rate, memory
 * read rate, matrix multiply (checked against a double-precision reference), and whether the
 * GPU adds anything while the CPU kernels are busy on all cores.
 *
 *   gcc -O2 -pthread -I../csrc -o gpu_probe gpu_probe.c ../csrc/libh618_neon.so -ldl -lm
 *   ./gpu_probe --device /dev/dri/renderD128      (the user needs access to that node)
 *   ./gpu_probe --surfaceless                     (Mesa's choice; software GL on a PC)
 *
 * Safety: kernel GPU drivers reset jobs that run too long (panfrost: about half a second), so
 * every measurement is split into short dispatches, and loop counts grow from small ones.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "h618_neon.h"

/* ---------------------------------------------------------------- the bits of EGL and GL */
typedef unsigned int GLenum, GLuint, GLbitfield;
typedef int GLint, GLsizei;
typedef long GLintptr, GLsizeiptr;
typedef void *EGLDisplay, *EGLContext;
#define EGL_PLATFORM_GBM          0x31D7
#define EGL_PLATFORM_SURFACELESS  0x31DD
#define EGL_OPENGL_ES_API         0x30A0
#define EGL_CONTEXT_MAJOR         0x3098
#define EGL_CONTEXT_MINOR         0x30FB
#define EGL_NONE                  0x3038
#define GL_VENDOR                 0x1F00
#define GL_RENDERER               0x1F01
#define GL_VERSION                0x1F02
#define GL_COMPUTE_SHADER         0x91B9
#define GL_COMPILE_STATUS         0x8B81
#define GL_LINK_STATUS            0x8B82
#define GL_SHADER_STORAGE_BUFFER  0x90D2
#define GL_DYNAMIC_DRAW           0x88E8
#define GL_MAP_READ_BIT           0x0001
#define GL_ALL_BARRIER_BITS       0xFFFFFFFFu
#define GL_MAX_SSBO_SIZE          0x90DE
#define GL_MAX_SHARED_SIZE        0x8262
#define GL_MAX_WG_INVOCATIONS     0x90EB

#define GL_FUNCS(X) \
    X(const unsigned char *, glGetString, (GLenum)) \
    X(GLenum, glGetError, (void)) \
    X(void, glGetIntegerv, (GLenum, GLint *)) \
    X(GLuint, glCreateShader, (GLenum)) \
    X(void, glShaderSource, (GLuint, GLsizei, const char *const *, const GLint *)) \
    X(void, glCompileShader, (GLuint)) \
    X(void, glGetShaderiv, (GLuint, GLenum, GLint *)) \
    X(void, glGetShaderInfoLog, (GLuint, GLsizei, GLsizei *, char *)) \
    X(GLuint, glCreateProgram, (void)) \
    X(void, glAttachShader, (GLuint, GLuint)) \
    X(void, glLinkProgram, (GLuint)) \
    X(void, glGetProgramiv, (GLuint, GLenum, GLint *)) \
    X(void, glGetProgramInfoLog, (GLuint, GLsizei, GLsizei *, char *)) \
    X(void, glUseProgram, (GLuint)) \
    X(void, glDeleteProgram, (GLuint)) \
    X(void, glDeleteShader, (GLuint)) \
    X(void, glGenBuffers, (GLsizei, GLuint *)) \
    X(void, glDeleteBuffers, (GLsizei, const GLuint *)) \
    X(void, glBindBuffer, (GLenum, GLuint)) \
    X(void, glBufferData, (GLenum, GLsizeiptr, const void *, GLenum)) \
    X(void, glBufferSubData, (GLenum, GLintptr, GLsizeiptr, const void *)) \
    X(void, glBindBufferBase, (GLenum, GLuint, GLuint)) \
    X(void *, glMapBufferRange, (GLenum, GLintptr, GLsizeiptr, GLbitfield)) \
    X(unsigned char, glUnmapBuffer, (GLenum)) \
    X(GLint, glGetUniformLocation, (GLuint, const char *)) \
    X(void, glUniform1ui, (GLint, GLuint)) \
    X(void, glDispatchCompute, (GLuint, GLuint, GLuint)) \
    X(void, glMemoryBarrier, (GLbitfield)) \
    X(void, glFinish, (void))

#define DECL(ret, name, args) static ret (*name) args;
GL_FUNCS(DECL)

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static void die(const char *msg)
{
    printf("FATAL: %s\n", msg);
    exit(2);
}

static void temps(const char *tag)
{
    printf("temps_c %s:", tag);
    for (int i = 0; i < 4; i++) {
        char p[64];
        snprintf(p, sizeof(p), "/sys/class/thermal/thermal_zone%d/temp", i);
        FILE *f = fopen(p, "r");
        int v;
        if (f) {
            if (fscanf(f, "%d", &v) == 1) printf(" %.1f", v / 1000.0);
            fclose(f);
        }
    }
    printf("\n");
}

static void gl_init(const char *device)
{
    void *egl = dlopen("libEGL.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!egl) die("cannot load libEGL.so.1");
    void *(*getProc)(const char *) = (void *(*)(const char *))dlsym(egl, "eglGetProcAddress");
    EGLDisplay (*getDisplay)(GLenum, void *, const intptr_t *) =
        (EGLDisplay (*)(GLenum, void *, const intptr_t *))dlsym(egl, "eglGetPlatformDisplay");
    unsigned (*initialize)(EGLDisplay, int *, int *) =
        (unsigned (*)(EGLDisplay, int *, int *))dlsym(egl, "eglInitialize");
    unsigned (*bindApi)(GLenum) = (unsigned (*)(GLenum))dlsym(egl, "eglBindAPI");
    EGLContext (*createCtx)(EGLDisplay, void *, EGLContext, const int *) =
        (EGLContext (*)(EGLDisplay, void *, EGLContext, const int *))dlsym(egl, "eglCreateContext");
    unsigned (*makeCurrent)(EGLDisplay, void *, void *, EGLContext) =
        (unsigned (*)(EGLDisplay, void *, void *, EGLContext))dlsym(egl, "eglMakeCurrent");
    int (*eglError)(void) = (int (*)(void))dlsym(egl, "eglGetError");
    if (!getProc || !getDisplay || !initialize || !bindApi || !createCtx || !makeCurrent)
        die("libEGL lacks EGL 1.5 entry points");

    EGLDisplay dpy;
    if (device) {
        int fd = open(device, O_RDWR);
        if (fd < 0) { perror(device); die("cannot open the render node (render group?)"); }
        void *gbm = dlopen("libgbm.so.1", RTLD_NOW);
        if (!gbm) die("cannot load libgbm.so.1");
        void *(*gbmCreate)(int) = (void *(*)(int))dlsym(gbm, "gbm_create_device");
        void *gdev = gbmCreate ? gbmCreate(fd) : NULL;
        if (!gdev) die("gbm_create_device failed");
        dpy = getDisplay(EGL_PLATFORM_GBM, gdev, NULL);
    } else {
        dpy = getDisplay(EGL_PLATFORM_SURFACELESS, NULL, NULL);
    }
    int major = 0, minor = 0;
    if (!dpy || !initialize(dpy, &major, &minor)) die("eglInitialize failed");
    if (!bindApi(EGL_OPENGL_ES_API)) die("eglBindAPI(ES) failed");
    const int attribs[] = {EGL_CONTEXT_MAJOR, 3, EGL_CONTEXT_MINOR, 1, EGL_NONE};
    EGLContext ctx = createCtx(dpy, NULL, NULL, attribs);      /* no config, no surface */
    if (!ctx || !makeCurrent(dpy, NULL, NULL, ctx)) {
        printf("egl error 0x%x\n", eglError ? eglError() : 0);
        die("cannot create an OpenGL ES 3.1 context");
    }
#define LOAD(ret, name, args) \
    name = (ret (*) args)getProc(#name); \
    if (!name) die("missing " #name);
    GL_FUNCS(LOAD)
    printf("egl %d.%d\nvendor   %s\nrenderer %s\nversion  %s\n", major, minor,
           glGetString(GL_VENDOR), glGetString(GL_RENDERER), glGetString(GL_VERSION));
    GLint v = 0;
    glGetIntegerv(GL_MAX_WG_INVOCATIONS, &v);
    printf("max_workgroup_invocations %d\n", v);
    glGetIntegerv(GL_MAX_SSBO_SIZE, &v);
    printf("max_ssbo_bytes %d\n", v);
    glGetIntegerv(GL_MAX_SHARED_SIZE, &v);
    printf("max_shared_bytes %d\n", v);
}

/* returns 0 (and prints the log) when the driver rejects the shader */
static GLuint program(const char *src)
{
    GLuint s = glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(s, 1, &src, NULL);
    glCompileShader(s);
    GLint ok = 0;
    char log[2000];
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        glGetShaderInfoLog(s, sizeof(log), NULL, log);
        printf("shader compile failed: %s\n", log);
        return 0;
    }
    GLuint p = glCreateProgram();
    glAttachShader(p, s);
    glLinkProgram(p);
    glDeleteShader(s);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        glGetProgramInfoLog(p, sizeof(log), NULL, log);
        printf("program link failed: %s\n", log);
        return 0;
    }
    return p;
}

static GLuint buffer(size_t bytes, const void *data)
{
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, b);
    glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)bytes, data, GL_DYNAMIC_DRAW);
    if (glGetError()) die("GPU buffer allocation failed");
    return b;
}

static void read_back(GLuint b, void *dst, size_t bytes)
{
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, b);
    void *p = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)bytes, GL_MAP_READ_BIT);
    if (!p) die("cannot map a GPU buffer");
    memcpy(dst, p, bytes);
    glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
}

static void run(GLuint x, GLuint y)
{
    glDispatchCompute(x, y, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glFinish();
    if (glGetError()) die("GL error during a dispatch (a GPU reset?)");
}

/* ------------------------------------------------------------------ latency, ALU, memory */
static int cmp_double(const void *a, const void *b)
{
    double d = *(const double *)a - *(const double *)b;
    return (d > 0) - (d < 0);
}

static void latency(void)
{
    GLuint p = program("#version 310 es\n"
                       "layout(local_size_x = 4) in;\n"
                       "layout(std430, binding = 0) buffer O { float o[]; };\n"
                       "void main() { o[gl_GlobalInvocationID.x] += 1.0; }\n");
    if (!p) die("latency shader");
    float zero[4] = {0};
    GLuint b = buffer(sizeof(zero), zero);
    glUseProgram(p);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, b);
    double t[200];
    for (int i = 0; i < 20; i++) run(1, 1);
    for (int i = 0; i < 200; i++) {
        double t0 = now();
        run(1, 1);
        t[i] = now() - t0;
    }
    qsort(t, 200, sizeof(double), cmp_double);
    printf("dispatch_roundtrip_us median=%.0f p90=%.0f\n", t[100] * 1e6, t[180] * 1e6);
    glDeleteBuffers(1, &b);
    glDeleteProgram(p);
}

#define ALU_INV 4096
static void alu(const char *precision)
{
    char src[1600];
    snprintf(src, sizeof(src),
        "#version 310 es\n"
        "precision %s float;\n"
        "layout(local_size_x = 64) in;\n"
        "layout(std430, binding = 0) readonly buffer I { highp vec4 seed[]; };\n"
        "layout(std430, binding = 1) writeonly buffer O { highp vec4 o[]; };\n"
        "uniform highp uint iters;\n"
        "void main() {\n"
        "  uint id = gl_GlobalInvocationID.x;\n"
        "  vec4 m = seed[0], k = seed[1];\n"
        "  vec4 a = seed[2] + float(id & 7u), b = a + k, c = b + k, d = c + k;\n"
        "  vec4 e = d + k, f = e + k, g = f + k, h = g + k;\n"
        "  for (uint i = 0u; i < iters; i++) {\n"
        "    a = a * m + k; b = b * m + k; c = c * m + k; d = d * m + k;\n"
        "    e = e * m + k; f = f * m + k; g = g * m + k; h = h * m + k;\n"
        "  }\n"
        "  o[id] = a + b + c + d + e + f + g + h;\n"
        "}\n", precision);
    GLuint p = program(src);
    if (!p) return;
    float seed[12] = {0.999f, 0.998f, 0.997f, 0.996f, 0.001f, 0.002f, 0.003f, 0.004f, 1, 2, 3, 4};
    GLuint in = buffer(sizeof(seed), seed), out = buffer(ALU_INV * 16, NULL);
    glUseProgram(p);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, in);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, out);
    GLint loc = glGetUniformLocation(p, "iters");
    unsigned iters = 4;
    double t = 0;
    glUniform1ui(loc, iters);
    run(ALU_INV / 64, 1);                        /* the first dispatch may compile: not timed */
    for (;;) {                                   /* grow until a dispatch takes 20 ms */
        glUniform1ui(loc, iters);
        double t0 = now();
        run(ALU_INV / 64, 1);
        t = now() - t0;
        if (t > 0.020 || iters >= (1u << 20)) break;
        iters *= 2;
    }
    double best = t;
    for (int r = 0; r < 5; r++) {
        double t0 = now();
        run(ALU_INV / 64, 1);
        if (now() - t0 < best) best = now() - t0;
    }
    printf("alu precision=%s gflops=%.2f dispatch_ms=%.1f\n", precision,
           (double)ALU_INV * iters * 8 * 4 * 2 / best / 1e9, best * 1e3);
    glDeleteBuffers(1, &in);
    glDeleteBuffers(1, &out);
    glDeleteProgram(p);
}

#define MEM_VEC4 (1u << 20)                       /* 16 MiB */
static void memory(void)
{
    GLuint p = program("#version 310 es\n"
        "layout(local_size_x = 64) in;\n"
        "layout(std430, binding = 0) readonly buffer I { vec4 d[]; };\n"
        "layout(std430, binding = 1) writeonly buffer O { vec4 o[]; };\n"
        "void main() {\n"
        "  uint id = gl_GlobalInvocationID.x, base = id * 64u;\n"
        "  vec4 s = vec4(0.0);\n"
        "  for (uint i = 0u; i < 64u; i += 4u)\n"
        "    s += d[base + i] + d[base + i + 1u] + d[base + i + 2u] + d[base + i + 3u];\n"
        "  o[id] = s;\n"
        "}\n");
    if (!p) return;
    float *data = malloc((size_t)MEM_VEC4 * 16);
    if (!data) die("out of memory");
    for (size_t i = 0; i < (size_t)MEM_VEC4 * 4; i++) data[i] = (float)(i & 15);
    GLuint in = buffer((size_t)MEM_VEC4 * 16, data), out = buffer((size_t)MEM_VEC4 / 64 * 16, NULL);
    glUseProgram(p);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, in);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, out);
    double best = 1e9;
    for (int r = 0; r < 6; r++) {
        double t0 = now();
        run(MEM_VEC4 / 64 / 64, 1);
        if (r && now() - t0 < best) best = now() - t0;
    }
    float first[4];
    read_back(out, first, sizeof(first));
    printf("memory_read gb_s=%.2f dispatch_ms=%.1f check=%s\n",
           (double)MEM_VEC4 * 16 / best / 1e9, best * 1e3,
           first[0] == 16 * (0 + 4 + 8 + 12) ? "ok" : "WRONG");
    free(data);
    glDeleteBuffers(1, &in);
    glDeleteBuffers(1, &out);
    glDeleteProgram(p);
}

/* ------------------------------------------------------------------------ matrix multiply */
/* C = A @ B, M and N multiples of 8. A is packed as [M/4 row groups][K] vec4 (4 rows each),
 * B as [N/4 column groups][K] vec4, so a shader walks both in memory order. One invocation
 * computes a TA x TB tile (4x4 or 8x8). C comes out as TB-wide tiles, see unpack_c(). */
typedef struct {
    int M, N, K, tile;
    float *a, *b, *c;            /* row-major host matrices, c filled by gpu_check */
    float *pa, *ct;              /* packed A, tiled C as the GPU stores it */
    double *ref;
    GLuint prog, ba, bb, bc;
    GLint row_loc;
    unsigned rows_per_dispatch;  /* tile rows */
} matmul_t;

static GLuint matmul_program(int tile, unsigned K, unsigned NT, unsigned MT)
{
    static char src[6000];
    int n = 0, g = tile / 4;
#define EMIT(...) n += snprintf(src + n, sizeof(src) - (size_t)n, __VA_ARGS__)
    EMIT("#version 310 es\nlayout(local_size_x = 4, local_size_y = 4) in;\n"
         "layout(std430, binding = 0) readonly buffer A { vec4 a[]; };\n"
         "layout(std430, binding = 1) readonly buffer B { vec4 b[]; };\n"
         "layout(std430, binding = 2) writeonly buffer C { vec4 c[]; };\n"
         "uniform uint row0;\n"
         "const uint K = %uu, NT = %uu, MT = %uu;\n"
         "void main() {\n"
         "  uint tx = gl_GlobalInvocationID.x, ty = gl_GlobalInvocationID.y + row0;\n"
         "  if (tx >= NT || ty >= MT) return;\n", K, NT, MT);
    for (int i = 0; i < tile; i++)
        for (int j = 0; j < g; j++) EMIT("  vec4 r%d_%d = vec4(0.0);\n", i, j);
    EMIT("  for (uint k = 0u; k < K; k++) {\n");
    for (int i = 0; i < g; i++)
        EMIT("    vec4 a%d = a[(ty * %uu + %du) * K + k];\n", i, (unsigned)g, i);
    for (int j = 0; j < g; j++)
        EMIT("    vec4 b%d = b[(tx * %uu + %du) * K + k];\n", j, (unsigned)g, j);
    for (int i = 0; i < tile; i++)
        for (int j = 0; j < g; j++)
            EMIT("    r%d_%d += b%d * a%d.%c;\n", i, j, j, i / 4, "xyzw"[i % 4]);
    EMIT("  }\n  uint at = (ty * NT + tx) * %uu;\n", (unsigned)(tile * g));
    for (int i = 0; i < tile; i++)
        for (int j = 0; j < g; j++) EMIT("  c[at + %du] = r%d_%d;\n", i * g + j, i, j);
    EMIT("}\n");
    return program(src);
}

static void matmul_free(matmul_t *m)
{
    free(m->a); free(m->b); free(m->c); free(m->pa); free(m->ct); free(m->ref);
    glDeleteBuffers(1, &m->ba); glDeleteBuffers(1, &m->bb); glDeleteBuffers(1, &m->bc);
    glDeleteProgram(m->prog);
}

static int matmul_init(matmul_t *m, int M, int N, int K, int tile)
{
    memset(m, 0, sizeof(*m));
    m->M = M; m->N = N; m->K = K; m->tile = tile;
    m->a = malloc(sizeof(float) * (size_t)M * K);
    m->b = malloc(sizeof(float) * (size_t)K * N);
    m->c = malloc(sizeof(float) * (size_t)M * N);
    m->pa = malloc(sizeof(float) * (size_t)M * K);
    m->ct = malloc(sizeof(float) * (size_t)M * N);
    m->ref = calloc((size_t)M * N, sizeof(double));
    float *pb = malloc(sizeof(float) * (size_t)K * N);
    if (!m->a || !m->b || !m->c || !m->pa || !m->ct || !m->ref || !pb) die("out of memory");
    for (long i = 0; i < (long)M * K; i++) m->a[i] = (float)rand() / (float)RAND_MAX - 0.5f;
    for (long i = 0; i < (long)K * N; i++) m->b[i] = (float)rand() / (float)RAND_MAX - 0.5f;
    for (int i = 0; i < M; i++)
        for (int k = 0; k < K; k++) {
            double av = m->a[(long)i * K + k];
            for (int j = 0; j < N; j++) m->ref[(long)i * N + j] += av * m->b[(long)k * N + j];
        }
    for (int j = 0; j < N; j++)
        for (int k = 0; k < K; k++) pb[((long)(j / 4) * K + k) * 4 + j % 4] = m->b[(long)k * N + j];
    unsigned NT = (unsigned)(N / tile), MT = (unsigned)(M / tile);
    m->prog = matmul_program(tile, (unsigned)K, NT, MT);
    if (!m->prog) { free(pb); return 0; }
    m->ba = buffer(sizeof(float) * (size_t)M * K, NULL);
    m->bb = buffer(sizeof(float) * (size_t)K * N, pb);      /* the "weight": uploaded once */
    m->bc = buffer(sizeof(float) * (size_t)M * N, NULL);
    m->row_loc = glGetUniformLocation(m->prog, "row0");
    m->rows_per_dispatch = 4;
    free(pb);
    return 1;
}

static void pack_a_host(matmul_t *m)
{
    for (int i = 0; i < m->M; i++)
        for (int k = 0; k < m->K; k++)
            m->pa[((long)(i / 4) * m->K + k) * 4 + i % 4] = m->a[(long)i * m->K + k];
}

static void upload_a(matmul_t *m)
{
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, m->ba);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)sizeof(float) * m->M * m->K, m->pa);
}

static void unpack_c(matmul_t *m)
{
    const int t = m->tile, g = t / 4, NT = m->N / t;
    for (int i = 0; i < m->M; i++)
        for (int j = 0; j < m->N; j++) {
            long at = (long)((i / t) * NT + j / t) * t * g + (i % t) * g + (j % t) / 4;
            m->c[(long)i * m->N + j] = m->ct[at * 4 + j % 4];
        }
}

/* the dispatches only: A and B already on the GPU, C left there */
static void gpu_compute(matmul_t *m)
{
    const unsigned MT = (unsigned)(m->M / m->tile), NT = (unsigned)(m->N / m->tile);
    glUseProgram(m->prog);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, m->ba);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, m->bb);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, m->bc);
    for (unsigned r = 0; r < MT; r += m->rows_per_dispatch) {
        unsigned rows = MT - r < m->rows_per_dispatch ? MT - r : m->rows_per_dispatch;
        glUniform1ui(m->row_loc, r);
        run((NT + 3) / 4, (rows + 3) / 4);
    }
}

/* what a PyTorch backend would pay per call: pack and upload A, compute, fetch C */
static void gpu_full(matmul_t *m)
{
    pack_a_host(m);
    upload_a(m);
    gpu_compute(m);
    read_back(m->bc, m->ct, sizeof(float) * (size_t)m->M * m->N);
    unpack_c(m);
}

static double rel_err(const matmul_t *m)
{
    double num = 0, den = 0;
    for (long i = 0; i < (long)m->M * m->N; i++) {
        double d = m->c[i] - m->ref[i];
        num += d * d;
        den += m->ref[i] * m->ref[i];
    }
    return sqrt(num / den);
}

/* one small tile row first, then grow the dispatch while it stays short */
static void gpu_tune(matmul_t *m)
{
    pack_a_host(m);
    upload_a(m);
    const unsigned MT = (unsigned)(m->M / m->tile);
    glUseProgram(m->prog);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, m->ba);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, m->bb);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, m->bc);
    glUniform1ui(m->row_loc, 0);
    const unsigned NT = (unsigned)(m->N / m->tile);
    unsigned rows = 1;
    run((NT + 3) / 4, 1);                        /* the first dispatch may compile: not timed */
    for (;;) {
        double t0 = now();
        run((NT + 3) / 4, (rows + 3) / 4);
        double t = now() - t0;
        if (t > 0.020 || rows >= MT) break;
        rows = rows < 4 ? 4 : rows * 2;
    }
    m->rows_per_dispatch = rows < 4 ? 4 : rows & ~3u;
}

static double rate(void (*fn)(matmul_t *), matmul_t *m, double seconds)
{
    fn(m);
    int n = 0;
    double t0 = now(), t;
    do { fn(m); n++; t = now() - t0; } while (t < seconds);
    return 2.0 * m->M * m->N * m->K * n / t / 1e9;
}

/* ------------------------------------------------------------------- CPU, and both at once */
typedef struct {
    h618_ctx *ctx;
    matmul_t *m;
    float *c;
    volatile int *go, *stop;
    double gflops;
} cpu_job;

static void cpu_once(cpu_job *j)
{
    matmul_t *m = j->m;
    if (h618_wcache_gemm(j->ctx, 1, m->M, m->N, m->K, m->a, m->K, H618_F32, j->c, m->N, H618_F32,
                         0, NULL, 0) != H618_OK)
        die("CPU gemm failed");
}

static void *cpu_loop(void *arg)
{
    cpu_job *j = arg;
    while (!*j->go) usleep(100);
    long n = 0;
    double t0 = now();
    while (!*j->stop) { cpu_once(j); n++; }
    j->gflops = 2.0 * j->m->M * j->m->N * j->m->K * n / (now() - t0) / 1e9;
    return NULL;
}

static void cpu_open(cpu_job *j, matmul_t *m, int threads)
{
    char opt[64];
    snprintf(opt, sizeof(opt), "threads=%d,max_cache_mb=64", threads);
    j->ctx = h618_open(opt);
    j->m = m;
    j->c = malloc(sizeof(float) * (size_t)m->M * m->N);
    if (!j->ctx || !j->c ||
        h618_wcache_pack(j->ctx, 1, m->N, m->K, m->b, m->N, H618_F32, 0) != H618_OK)
        die("cannot set up the CPU kernels");
}

static void cpu_close(cpu_job *j)
{
    h618_close(j->ctx);
    free(j->c);
}

/* both engines run their own copy of the same multiply for `seconds`: if the sum is not well
 * above the CPU alone, splitting one multiply between them cannot be either */
static void together(matmul_t *m, int threads, double seconds, double *cpu, double *gpu)
{
    cpu_job j;
    volatile int go = 0, stop = 0;
    cpu_open(&j, m, threads);
    cpu_once(&j);
    gpu_full(m);
    j.go = &go;
    j.stop = &stop;
    pthread_t th;
    if (pthread_create(&th, NULL, cpu_loop, &j)) die("pthread_create");
    go = 1;
    int n = 0;
    double t0 = now(), t;
    do { gpu_full(m); n++; t = now() - t0; } while (t < seconds);
    stop = 1;
    pthread_join(th, NULL);
    *cpu = j.gflops;
    *gpu = 2.0 * m->M * m->N * m->K * n / t / 1e9;
    cpu_close(&j);
}

int main(int argc, char **argv)
{
    const char *device = NULL;
    int surfaceless = 0, quick = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--device") && i + 1 < argc) device = argv[++i];
        else if (!strcmp(argv[i], "--surfaceless")) surfaceless = 1;
        else if (!strcmp(argv[i], "--quick")) quick = 1;
    }
    if (!device && !surfaceless) die("use --device /dev/dri/renderD128 or --surfaceless");
    setvbuf(stdout, NULL, _IOLBF, 0);
    srand(7);
    const double seconds = quick ? 0.5 : 4.0, pause = quick ? 0 : 20;
    temps("start");
    gl_init(device);
    printf("== dispatch latency\n");
    latency();
    printf("== arithmetic (8 vec4 multiply-add chains)\n");
    alu("highp");
    alu("mediump");
    printf("== memory read\n");
    memory();

    printf("== matmul C = A[M,K] @ B[K,N], fp32; CPU uses the cached-weight kernels\n");
    const int shapes[][3] = {{8, 1024, 1024}, {32, 1024, 1024}, {128, 1024, 1024}, {512, 512, 512}};
    for (int s = 0; s < 4; s++) {
        const int M = shapes[s][0], N = shapes[s][1], K = shapes[s][2];
        double best_compute = 0;
        int best_tile = 0;
        for (int tile = 4; tile <= 8; tile += 4) {
            matmul_t m;
            if (!matmul_init(&m, M, N, K, tile)) continue;
            gpu_tune(&m);
            gpu_full(&m);
            double err = rel_err(&m);
            pack_a_host(&m);
            upload_a(&m);
            double comp = rate(gpu_compute, &m, seconds / 2);
            double full = rate(gpu_full, &m, seconds / 2);
            printf("gpu M=%d N=%d K=%d tile=%d compute_gflops=%.2f with_transfers_gflops=%.2f "
                   "rows_per_dispatch=%u rel_err=%.1e %s\n", M, N, K, tile, comp, full,
                   m.rows_per_dispatch, err, err < 1e-3 ? "ok" : "WRONG");
            if (err < 1e-3 && full > best_compute) { best_compute = full; best_tile = tile; }
            matmul_free(&m);
        }
        if (!best_tile) { printf("no correct GPU result for this shape\n"); continue; }
        matmul_t m;
        matmul_init(&m, M, N, K, best_tile);
        gpu_tune(&m);
        usleep((useconds_t)(pause * 1e6));
        cpu_job j;
        volatile int go = 1, stop = 0;
        cpu_open(&j, &m, 4);
        j.go = &go;
        j.stop = &stop;
        long n = 0;
        cpu_once(&j);
        double t0 = now(), t;
        do { cpu_once(&j); n++; t = now() - t0; } while (t < seconds);
        double alone = 2.0 * M * N * K * n / t / 1e9;
        cpu_close(&j);
        printf("cpu_alone M=%d threads=4 gflops=%.2f\n", M, alone);
        for (int threads = 4; threads >= 3; threads--) {
            usleep((useconds_t)(pause * 1e6));
            double cpu, gpu;
            together(&m, threads, seconds, &cpu, &gpu);
            printf("together M=%d cpu_threads=%d cpu=%.2f gpu=%.2f sum=%.2f vs_cpu_alone=%.2fx\n",
                   M, threads, cpu, gpu, cpu + gpu, (cpu + gpu) / alone);
        }
        temps("after shape");
        matmul_free(&m);
    }
    printf("GATE: add a GPU backend only if some `together` line reaches 1.15x.\n");
    return 0;
}
