#include <immintrin.h>
/* Same row-wise absmax, scale, and round-to-nearest as the ordinary
   unsigned quantizer, parallel only across the feature dimension. */
static void quant_avx512(const float*X,int M,int K,int8_t*dest,float*scales){
 for(int i=0;i<M;i++){
    const float *x=X+i*K;
    int8_t *q=dest+i*K;
    __m512 s0=_mm512_setzero_ps(),s1=s0,s2=s0,s3=s0;
    for(int k=0;k<K;k+=64){
        s0=_mm512_max_ps(_mm512_abs_ps(_mm512_loadu_ps(x+k)),s0);
        s1=_mm512_max_ps(_mm512_abs_ps(_mm512_loadu_ps(x+k+16)),s1);
        s2=_mm512_max_ps(_mm512_abs_ps(_mm512_loadu_ps(x+k+32)),s2);
        s3=_mm512_max_ps(_mm512_abs_ps(_mm512_loadu_ps(x+k+48)),s3);
    }
    float amax=_mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(s0,s1),_mm512_max_ps(s2,s3)));
    float inv=amax>0.f?127.f/amax:0.f;
    scales[i]=amax/127.f;
    __m512 v=_mm512_set1_ps(inv);
    __m512i add=_mm512_set1_epi32(128);
    #pragma GCC unroll 4
    for(int k=0;k<K;k+=16){
        __m512i z=_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x+k),v));
        _mm512_mask_cvtepi32_storeu_epi8(q+k,0xffff,_mm512_add_epi32(z,add));
    }
 }
}

