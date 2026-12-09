#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
for flag in avx512f avx512bw avx512_bf16 avx512_vnni; do grep -qw "$flag" /proc/cpuinfo || { echo "missing CPU feature: $flag" >&2; exit 1; }; done
CC="${CC:-gcc}"
"$CC" -O3 -fPIC -shared -fopenmp -march=native src/small_vnni.c -o tools/small_vnni.so
"$CC" -O3 -fPIC -shared -fopenmp -march=native src/row_kernels.c -o tools/row_kernels.so
"$CC" -O3 -fPIC -shared -fopenmp -march=native src/full_decode.c src/small_vnni.c src/row_kernels.c -lm -o tools/full_decode.so
"$CC" -O3 -fPIC -shared -fopenmp -march=native src/dense_vnni.c -o tools/dense_vnni.so
"$CC" -O3 -fPIC -shared -fopenmp -march=native src/full_encode.c src/row_kernels.c -lmvec -lm -o tools/full_encode.so
