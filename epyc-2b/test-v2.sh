#!/bin/bash
set -eu
cd "$(dirname "$0")"
test -x build/cohere2b || ./build.sh
gcc -O3 -std=gnu11 -Wall -Wextra -Wno-unused-function -DTSTT_DISPATCH_X86 -DTSTT_COHERE -Isrc -march=native -U__FMA__ -ffp-contract=off -mprefer-vector-width=512 tests/test_v2.c build/{dispatch,vnni,frontend,wav,threads,kernels_avx2,kernels_base}.o -lm -pthread -o build/test_v2
./build/test_v2
