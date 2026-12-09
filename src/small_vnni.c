/* Small-M W8A8 CPU projection for Zen4 AVX512/VNNI + BF16.
   Weights: [N/16][K/4][16][4] s8. One OMP region, many output blocks.
   Each K weight is loaded once per four rows, accumulate independent outputs. */
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#include <string.h>
static inline __m512 f32(const uint16_t *v) {return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)v)),16));}
#define DOT(R) {int32_t a;memcpy(&a,q+((i+R)*K+k)*1,4); accum[R]=_mm512_dpbusd_epi32(accum[R],_mm512_set1_epi32(a),wv);}
void project(const uint16_t *x,const int8_t*w,const int32_t*correction,const float*scales,const float*bias,uint16_t*result,int M,int N,int K,int nt){
 if(K%16||N%16||M<1) abort();
 uint8_t *q=(uint8_t*)aligned_alloc(64,((size_t)M*K+63)&~(size_t)63);float *row_scale=(float*)malloc(M*sizeof(float));
 for(int i=0;i<M;i++){
  const uint16_t *in=x+i*K;__m512 mx=_mm512_setzero_ps();
  for(int k=0;k<K;k+=16)mx=_mm512_max_ps(mx,_mm512_abs_ps(f32(in+k)));
  float rs=fmaxf(_mm512_reduce_max_ps(mx)/127.f,1e-12f);row_scale[i]=rs;__m512 inv=_mm512_set1_ps(1.f/rs);
  for(int k=0;k<K;k+=16){__m512i v=_mm512_cvtps_epi32(_mm512_mul_ps(f32(in+k),inv));v=_mm512_add_epi32(v,_mm512_set1_epi32(128));
    _mm_storeu_si128((__m128i*)(q+i*K+k),_mm512_cvtusepi32_epi8(v));}
 }
 int blocks=N/16;
 #pragma omp parallel for schedule(static) num_threads(nt)
 for(int blk=0;blk<blocks;blk++){
  const int8_t *wb=w+(size_t)blk*16*K;__m512i corr=_mm512_loadu_si512(correction+16*blk);
  __m512 sc=_mm512_loadu_ps(scales+16*blk),b=bias?_mm512_loadu_ps(bias+16*blk):_mm512_setzero_ps();
  for(int i=0;i<M;i+=4){int count=M-i<4?M-i:4;__m512i accum[4]={corr,corr,corr,corr};
    if(count==4){for(int k=0;k<K;k+=4){__m512i wv=_mm512_loadu_si512(wb+16*k);DOT(0);DOT(1);DOT(2);DOT(3);}}
    else{for(int k=0;k<K;k+=4){__m512i wv=_mm512_loadu_si512(wb+16*k);for(int j=0;j<count;j++)DOT(j);}}
    for(int j=0;j<count;j++){
     __m512 z=_mm512_mul_ps(_mm512_cvtepi32_ps(accum[j]),sc);
     z=_mm512_fmadd_ps(z,_mm512_set1_ps(row_scale[i+j]),b);
     _mm256_storeu_si256((__m256i*)(result+(i+j)*N+16*blk),(__m256i)_mm512_cvtneps_pbh(z));
    }
  }
 }free(q);free(row_scale);
}
