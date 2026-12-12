#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for flag in avx512f avx512bw avx512_vnni avx512vl avx2 fma; do
    grep -qw "$flag" /proc/cpuinfo || { echo "Requires $flag" >&2; exit 1; }
done
mkdir -p build
cc=(gcc -O3 -Wall -Wextra -Wno-unused-function -Isrc)
dispatch=(-DTSTT_DISPATCH_X86 -DTSTT_COHERE)
for file in frontend wav threads; do
    "${cc[@]}" -std=c99 "${dispatch[@]}" -c "src/$file.c" -o "build/$file.o"
done
"${cc[@]}" -std=c99 -DTSTT_KNAME=tstt_kernels_base -c src/kernels.c -o build/kernels_base.o
"${cc[@]}" -std=c99 -DTSTT_KNAME=tstt_kernels_avx2 -mavx2 -mfma -DTSTT_EMIT_X86_VNNI_TABLE -c src/kernels.c -o build/kernels_avx2.o
"${cc[@]}" -std=c99 -DTSTT_SCALAR -DTSTT_KNAME=tstt_kernels_scalar -c src/kernels.c -o build/kernels_scalar.o
fast=("${cc[@]}" -std=gnu11 "${dispatch[@]}" -march=native)
"${fast[@]}" -U__FMA__ -ffp-contract=off -mprefer-vector-width=512 -c src/model_matched.c -o build/model.o
"${fast[@]}" -c src/dispatch.c -o build/dispatch.o
"${fast[@]}" -DTSTT_KNAME=tstt_kernels_vnni -c src/vnni.c -o build/vnni.o
"${cc[@]}" -std=gnu11 "${dispatch[@]}" -DTSTT_NO_SERVE '-DTSTT_VERSION="epyc"' cli/main.c build/{model,dispatch,vnni,frontend,wav,threads,kernels_avx2,kernels_base}.o -lm -pthread -o build/cohere2b
gcc -O3 -march=native -fPIC -shared -fopenmp src/rebuild.c -o rebuild.so
"${cc[@]}" -std=c99 tests/test_kernels.c build/{kernels_base,kernels_avx2,vnni,kernels_scalar,dispatch,threads}.o -lm -pthread -o build/test_kernels
build/test_kernels

