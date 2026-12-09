/* Two-pass symmetric per-row quantization and fused dequantization.
 All arrays contiguous, H a multiple of 16, input and output "bf" raw bfloat16. */
#include <immintrin.h>
#include <stdint.h>
#include <math.h>
#include <omp.h>
static inline __m512 cv(const uint16_t *v){return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)v)),16));}
static inline void pack(uint16_t *p,__m512 z){_mm256_storeu_si256((__m256i*)p,(__m256i)_mm512_cvtneps_pbh(z));}
void quant(const uint16_t*x,uint8_t*q,float*scale,int r,int h,int nt){
#pragma omp parallel for if(r>=16) num_threads(nt) schedule(static)
 for(int i=0;i<r;i++){const uint16_t*row=x+i*h;__m512 mx=_mm512_setzero_ps();
  for(int j=0;j<h;j+=16)mx=_mm512_max_ps(mx,_mm512_abs_ps(cv(row+j)));
  float sc=fmaxf(_mm512_reduce_max_ps(mx)/127.f,1e-12f);scale[i]=sc;__m512 inv=_mm512_set1_ps(1.f/sc);
  for(int j=0;j<h;j+=16){__m512i a=_mm512_cvtps_epi32(_mm512_mul_ps(cv(row+j),inv));a=_mm512_add_epi32(a,_mm512_set1_epi32(128));_mm_storeu_si128((__m128i*)(q+i*h+j),_mm512_cvtusepi32_epi8(a));}}
}
void epilogue(const float*x,const float*scale,const float*b,uint16_t*y,int r,int h,int nt){
#pragma omp parallel for if(r>=16) num_threads(nt) schedule(static)
 for(int i=0;i<r;i++){__m512 sc=_mm512_set1_ps(scale[i]);for(int j=0;j<h;j+=16){__m512 v=_mm512_mul_ps(_mm512_loadu_ps(x+i*h+j),sc);if(b)v=_mm512_add_ps(v,_mm512_loadu_ps(b+j));pack(y+i*h+j,v);}}
}
void rms(const uint16_t*x,const uint16_t*w,uint16_t*y,float eps,int r,int h,int nt){
#pragma omp parallel for if(r>=32) num_threads(nt) schedule(static)
 for(int i=0;i<r;i++){__m512 sum=_mm512_setzero_ps();for(int j=0;j<h;j+=16){__m512 v=cv(x+i*h+j);sum=_mm512_fmadd_ps(v,v,sum);}
 __m512 scale=_mm512_set1_ps(1.f/sqrtf(_mm512_reduce_add_ps(sum)/h+eps));
 for(int j=0;j<h;j+=16){__m512 norm=_mm512_mul_ps(cv(x+i*h+j),scale);__m256i rounded=(__m256i)_mm512_cvtneps_pbh(norm);__m512 rn=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(rounded),16));pack(y+i*h+j,_mm512_mul_ps(rn,cv(w+j)));}}
}
