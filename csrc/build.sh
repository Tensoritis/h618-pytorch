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
case "${1:-}" in
  test)
    $CC $FLAGS -I. -o h618_test ../tools/h618_test.c -L. -lh618_neon -Wl,-rpath,'$ORIGIN' -lm
    $CC $FLAGS -I. -o h618_stress ../tools/h618_stress.c h618_neon.c -lm
    ./h618_test 4
    ./h618_stress ;;
  bench)
    $CC $FLAGS -I. -o bench_kernels ../bench/bench_kernels.c -L. -lh618_neon -Wl,-rpath,'$ORIGIN' -lm ;;
esac
