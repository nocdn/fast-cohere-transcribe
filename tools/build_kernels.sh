#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
# This code requires x86_64, AVX512F/BW/BF16/VNNI; avoid unsupported instructions on other hosts.
for flag in avx512f avx512bw avx512_bf16 avx512_vnni; do grep -qw "$flag" /proc/cpuinfo || { echo "missing CPU feature: $flag" >&2; exit 1; }; done
CC="${CC:-gcc}"
"$CC" -O3 -fPIC -shared -fopenmp -march=native src/small_vnni.c -o tools/small_vnni.so
"$CC" -O3 -fPIC -shared -fopenmp -march=native src/row_kernels.c -o tools/row_kernels.so
