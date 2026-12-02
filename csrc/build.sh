#!/bin/sh
# Build the kernel library.   sh csrc/build.sh          the library
#                             sh csrc/build.sh test     ...plus the C tests, and run them
#                             sh csrc/build.sh bench    ...plus csrc/bench_kernels
set -eu
cd "$(dirname "$0")"
CC=${CC:-gcc}
FLAGS="-O3 -pthread -fno-math-errno -Wall -Wextra"
case "$(uname -m)" in aarch64|arm64) FLAGS="$FLAGS -mcpu=cortex-a53" ;; esac
$CC $FLAGS -fPIC -shared -o libh618_neon.so h618_neon.c -lm
# NEON training kernels (conv, batch-norm/pool, layer-norm/GELU/cross-entropy); the python side falls back to torch without them
$CC $FLAGS -fPIC -shared -o libh618_conv.so h618_conv.c
$CC $FLAGS -fopenmp -fPIC -shared -o libh618_ops.so h618_ops.c -lm
$CC $FLAGS -fopenmp -fPIC -shared -o libh618_train.so h618_train.c -lm
$CC $FLAGS -fopenmp -fPIC -shared -o libh618_elem.so h618_elem.c -lm
$CC $FLAGS -fopenmp -fPIC -shared -o libh618_elem2.so h618_elem2.c -lm
$CC $FLAGS -fopenmp -fPIC -shared -o libh618_elem3.so h618_elem3.c -lm
case "${1:-}" in
  test)
    $CC $FLAGS -I. -o h618_test ../tools/h618_test.c -L. -lh618_neon -Wl,-rpath,'$ORIGIN' -lm
    $CC $FLAGS -I. -o h618_stress ../tools/h618_stress.c h618_neon.c -lm
    $CC $FLAGS -O2 -fopenmp -I. -o h618_conv_test ../tools/h618_conv_test.c h618_conv.c -lm
    $CC $FLAGS -O2 -fopenmp -I. -o h618_ops_test ../tools/h618_ops_test.c h618_ops.c -lm
    $CC $FLAGS -O2 -fopenmp -I. -o h618_train_test ../tools/h618_train_test.c h618_train.c -lm
    ./h618_conv_test | tail -1; ./h618_ops_test | tail -1; ./h618_train_test | tail -1
    ./h618_test 4
    ./h618_stress ;;
  bench)
    $CC $FLAGS -I. -o bench_kernels ../bench/bench_kernels.c -L. -lh618_neon -Wl,-rpath,'$ORIGIN' -lm ;;
esac
