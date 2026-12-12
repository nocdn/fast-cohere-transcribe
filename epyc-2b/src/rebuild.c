#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>
#include <omp.h>
#include <sys/mman.h>
#include <unistd.h>
// Recreate canonical per-channel int8 weights on a bounded memory budget.
// BF16 bits map to high half of FP32 exactly. Keep the converter's original
// row scales and exact division, not reciprocal approximations.
typedef struct { uint64_t src, dst, sc, n, k, down; } Record;
void fill(uint8_t*dst,const uint8_t *src,const Record*records,int count,int threads){
 const uintptr_t page=(uintptr_t)sysconf(_SC_PAGESIZE);
 #pragma omp parallel for num_threads(threads) schedule(dynamic,1)
 for(int o=0;o<count;o++){
    const Record *r=records+o;int n=r->n,k=r->k;
    const uint16_t *s=(const uint16_t*)(src+r->src);
    const float *sc=(const float*)(dst+r->sc);
    int8_t *q=(int8_t*)(dst+r->dst);
    __m512 g=_mm512_set1_ps(r->down?0.5f:1.0f);
    for(int j=0;j<n;j++){
      __m512 scale=_mm512_set1_ps(sc[j]);
      for(int i=0;i<k;i+=16){
        __m256i a=_mm256_loadu_si256((const __m256i*)(s+j*k+i));
        __m512 f=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(a),16));
        __m512i t=_mm512_cvtps_epi32(_mm512_div_ps(_mm512_mul_ps(f,g),scale));
        _mm_storeu_si128((__m128i*)(q+j*k+i),_mm512_cvtsepi32_epi8(t));
      }
    }
    /* Release only fully processed BF16 pages of this private read mapping.
       Their file-backed contents remain in the kernel cache if space permits. */
    const uintptr_t a=((uintptr_t)s+page-1)&~(page-1);
    const uintptr_t z=((uintptr_t)s+(size_t)n*k*2)&~(page-1);
    if(z>a)(void)madvise((void*)a,z-a,MADV_DONTNEED);
 }
}
