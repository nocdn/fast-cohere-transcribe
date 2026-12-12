#define DBN 64
#include <string.h>
static inline void dpack16(int8_t *dst,const int8_t *w,int K) {
    for(int k=0;k<K;k+=64){
__m512i a0_0=_mm512_loadu_si512(w+0*K+k);
__m512i a0_1=_mm512_loadu_si512(w+1*K+k);
__m512i a0_2=_mm512_loadu_si512(w+2*K+k);
__m512i a0_3=_mm512_loadu_si512(w+3*K+k);
__m512i b0_0=_mm512_unpacklo_epi32(a0_0,a0_1);
__m512i b0_1=_mm512_unpackhi_epi32(a0_0,a0_1);
__m512i b0_2=_mm512_unpacklo_epi32(a0_2,a0_3);
__m512i b0_3=_mm512_unpackhi_epi32(a0_2,a0_3);
__m512i c0_0=_mm512_unpacklo_epi64(b0_0,b0_2);
__m512i c0_1=_mm512_unpackhi_epi64(b0_0,b0_2);
__m512i c0_2=_mm512_unpacklo_epi64(b0_1,b0_3);
__m512i c0_3=_mm512_unpackhi_epi64(b0_1,b0_3);
__m512i a1_0=_mm512_loadu_si512(w+4*K+k);
__m512i a1_1=_mm512_loadu_si512(w+5*K+k);
__m512i a1_2=_mm512_loadu_si512(w+6*K+k);
__m512i a1_3=_mm512_loadu_si512(w+7*K+k);
__m512i b1_0=_mm512_unpacklo_epi32(a1_0,a1_1);
__m512i b1_1=_mm512_unpackhi_epi32(a1_0,a1_1);
__m512i b1_2=_mm512_unpacklo_epi32(a1_2,a1_3);
__m512i b1_3=_mm512_unpackhi_epi32(a1_2,a1_3);
__m512i c1_0=_mm512_unpacklo_epi64(b1_0,b1_2);
__m512i c1_1=_mm512_unpackhi_epi64(b1_0,b1_2);
__m512i c1_2=_mm512_unpacklo_epi64(b1_1,b1_3);
__m512i c1_3=_mm512_unpackhi_epi64(b1_1,b1_3);
__m512i a2_0=_mm512_loadu_si512(w+8*K+k);
__m512i a2_1=_mm512_loadu_si512(w+9*K+k);
__m512i a2_2=_mm512_loadu_si512(w+10*K+k);
__m512i a2_3=_mm512_loadu_si512(w+11*K+k);
__m512i b2_0=_mm512_unpacklo_epi32(a2_0,a2_1);
__m512i b2_1=_mm512_unpackhi_epi32(a2_0,a2_1);
__m512i b2_2=_mm512_unpacklo_epi32(a2_2,a2_3);
__m512i b2_3=_mm512_unpackhi_epi32(a2_2,a2_3);
__m512i c2_0=_mm512_unpacklo_epi64(b2_0,b2_2);
__m512i c2_1=_mm512_unpackhi_epi64(b2_0,b2_2);
__m512i c2_2=_mm512_unpacklo_epi64(b2_1,b2_3);
__m512i c2_3=_mm512_unpackhi_epi64(b2_1,b2_3);
__m512i a3_0=_mm512_loadu_si512(w+12*K+k);
__m512i a3_1=_mm512_loadu_si512(w+13*K+k);
__m512i a3_2=_mm512_loadu_si512(w+14*K+k);
__m512i a3_3=_mm512_loadu_si512(w+15*K+k);
__m512i b3_0=_mm512_unpacklo_epi32(a3_0,a3_1);
__m512i b3_1=_mm512_unpackhi_epi32(a3_0,a3_1);
__m512i b3_2=_mm512_unpacklo_epi32(a3_2,a3_3);
__m512i b3_3=_mm512_unpackhi_epi32(a3_2,a3_3);
__m512i c3_0=_mm512_unpacklo_epi64(b3_0,b3_2);
__m512i c3_1=_mm512_unpackhi_epi64(b3_0,b3_2);
__m512i c3_2=_mm512_unpacklo_epi64(b3_1,b3_3);
__m512i c3_3=_mm512_unpackhi_epi64(b3_1,b3_3);
__m512i d0_0=_mm512_shuffle_i32x4(c0_0,c1_0,0x44);
__m512i d1_0=_mm512_shuffle_i32x4(c0_0,c1_0,0xee);
__m512i d2_0=_mm512_shuffle_i32x4(c2_0,c3_0,0x44);
__m512i d3_0=_mm512_shuffle_i32x4(c2_0,c3_0,0xee);
_mm512_store_si512(dst+(k+0)*DBN,_mm512_shuffle_i32x4(d0_0,d2_0,0x88));
_mm512_store_si512(dst+(k+16)*DBN,_mm512_shuffle_i32x4(d0_0,d2_0,0xdd));
_mm512_store_si512(dst+(k+32)*DBN,_mm512_shuffle_i32x4(d1_0,d3_0,0x88));
_mm512_store_si512(dst+(k+48)*DBN,_mm512_shuffle_i32x4(d1_0,d3_0,0xdd));
__m512i d0_1=_mm512_shuffle_i32x4(c0_1,c1_1,0x44);
__m512i d1_1=_mm512_shuffle_i32x4(c0_1,c1_1,0xee);
__m512i d2_1=_mm512_shuffle_i32x4(c2_1,c3_1,0x44);
__m512i d3_1=_mm512_shuffle_i32x4(c2_1,c3_1,0xee);
_mm512_store_si512(dst+(k+4)*DBN,_mm512_shuffle_i32x4(d0_1,d2_1,0x88));
_mm512_store_si512(dst+(k+20)*DBN,_mm512_shuffle_i32x4(d0_1,d2_1,0xdd));
_mm512_store_si512(dst+(k+36)*DBN,_mm512_shuffle_i32x4(d1_1,d3_1,0x88));
_mm512_store_si512(dst+(k+52)*DBN,_mm512_shuffle_i32x4(d1_1,d3_1,0xdd));
__m512i d0_2=_mm512_shuffle_i32x4(c0_2,c1_2,0x44);
__m512i d1_2=_mm512_shuffle_i32x4(c0_2,c1_2,0xee);
__m512i d2_2=_mm512_shuffle_i32x4(c2_2,c3_2,0x44);
__m512i d3_2=_mm512_shuffle_i32x4(c2_2,c3_2,0xee);
_mm512_store_si512(dst+(k+8)*DBN,_mm512_shuffle_i32x4(d0_2,d2_2,0x88));
_mm512_store_si512(dst+(k+24)*DBN,_mm512_shuffle_i32x4(d0_2,d2_2,0xdd));
_mm512_store_si512(dst+(k+40)*DBN,_mm512_shuffle_i32x4(d1_2,d3_2,0x88));
_mm512_store_si512(dst+(k+56)*DBN,_mm512_shuffle_i32x4(d1_2,d3_2,0xdd));
__m512i d0_3=_mm512_shuffle_i32x4(c0_3,c1_3,0x44);
__m512i d1_3=_mm512_shuffle_i32x4(c0_3,c1_3,0xee);
__m512i d2_3=_mm512_shuffle_i32x4(c2_3,c3_3,0x44);
__m512i d3_3=_mm512_shuffle_i32x4(c2_3,c3_3,0xee);
_mm512_store_si512(dst+(k+12)*DBN,_mm512_shuffle_i32x4(d0_3,d2_3,0x88));
_mm512_store_si512(dst+(k+28)*DBN,_mm512_shuffle_i32x4(d0_3,d2_3,0xdd));
_mm512_store_si512(dst+(k+44)*DBN,_mm512_shuffle_i32x4(d1_3,d3_3,0x88));
_mm512_store_si512(dst+(k+60)*DBN,_mm512_shuffle_i32x4(d1_3,d3_3,0xdd));
}}
static inline __attribute__((always_inline)) void dfast1(const int8_t*w,const uint8_t*x,int K,const float*xs, const float *ws,const int32_t *sum,const float *bias,float *y,int N) {
const uint8_t *x0=x+0*K;
__m512i c0_0=_mm512_setzero_si512();
__m512i c0_1=_mm512_setzero_si512();
__m512i c0_2=_mm512_setzero_si512();
__m512i c0_3=_mm512_setzero_si512();
for(int k=0;k<K;k+=4){
__m512i b0=_mm512_load_si512(w+k*DBN+0*64);
__m512i b1=_mm512_load_si512(w+k*DBN+1*64);
__m512i b2=_mm512_load_si512(w+k*DBN+2*64);
__m512i b3=_mm512_load_si512(w+k*DBN+3*64);
int xv0;memcpy(&xv0,x0+k,4);__m512i a0=_mm512_set1_epi32(xv0);
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_0):"v"(a0),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_1):"v"(a0),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_2):"v"(a0),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_3):"v"(a0),"v"(b3));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+0*16),7); __m512 sc=_mm512_loadu_ps(ws+0*16),v=bias?_mm512_loadu_ps(bias+0*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_0,off)),sc),_mm512_set1_ps(xs[0]),v));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+1*16),7); __m512 sc=_mm512_loadu_ps(ws+1*16),v=bias?_mm512_loadu_ps(bias+1*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_1,off)),sc),_mm512_set1_ps(xs[0]),v));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+2*16),7); __m512 sc=_mm512_loadu_ps(ws+2*16),v=bias?_mm512_loadu_ps(bias+2*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_2,off)),sc),_mm512_set1_ps(xs[0]),v));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+3*16),7); __m512 sc=_mm512_loadu_ps(ws+3*16),v=bias?_mm512_loadu_ps(bias+3*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_3,off)),sc),_mm512_set1_ps(xs[0]),v));
}
}
static inline __attribute__((always_inline)) void dfast2(const int8_t*w,const uint8_t*x,int K,const float*xs, const float *ws,const int32_t *sum,const float *bias,float *y,int N) {
const uint8_t *x0=x+0*K;
__m512i c0_0=_mm512_setzero_si512();
__m512i c0_1=_mm512_setzero_si512();
__m512i c0_2=_mm512_setzero_si512();
__m512i c0_3=_mm512_setzero_si512();
const uint8_t *x1=x+1*K;
__m512i c1_0=_mm512_setzero_si512();
__m512i c1_1=_mm512_setzero_si512();
__m512i c1_2=_mm512_setzero_si512();
__m512i c1_3=_mm512_setzero_si512();
for(int k=0;k<K;k+=4){
__m512i b0=_mm512_load_si512(w+k*DBN+0*64);
__m512i b1=_mm512_load_si512(w+k*DBN+1*64);
__m512i b2=_mm512_load_si512(w+k*DBN+2*64);
__m512i b3=_mm512_load_si512(w+k*DBN+3*64);
int xv0;memcpy(&xv0,x0+k,4);__m512i a0=_mm512_set1_epi32(xv0);
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_0):"v"(a0),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_1):"v"(a0),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_2):"v"(a0),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_3):"v"(a0),"v"(b3));
int xv1;memcpy(&xv1,x1+k,4);__m512i a1=_mm512_set1_epi32(xv1);
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_0):"v"(a1),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_1):"v"(a1),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_2):"v"(a1),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_3):"v"(a1),"v"(b3));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+0*16),7); __m512 sc=_mm512_loadu_ps(ws+0*16),v=bias?_mm512_loadu_ps(bias+0*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_0,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_0,off)),sc),_mm512_set1_ps(xs[1]),v));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+1*16),7); __m512 sc=_mm512_loadu_ps(ws+1*16),v=bias?_mm512_loadu_ps(bias+1*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_1,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_1,off)),sc),_mm512_set1_ps(xs[1]),v));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+2*16),7); __m512 sc=_mm512_loadu_ps(ws+2*16),v=bias?_mm512_loadu_ps(bias+2*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_2,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_2,off)),sc),_mm512_set1_ps(xs[1]),v));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+3*16),7); __m512 sc=_mm512_loadu_ps(ws+3*16),v=bias?_mm512_loadu_ps(bias+3*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_3,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_3,off)),sc),_mm512_set1_ps(xs[1]),v));
}
}
static inline __attribute__((always_inline)) void dfast3(const int8_t*w,const uint8_t*x,int K,const float*xs, const float *ws,const int32_t *sum,const float *bias,float *y,int N) {
const uint8_t *x0=x+0*K;
__m512i c0_0=_mm512_setzero_si512();
__m512i c0_1=_mm512_setzero_si512();
__m512i c0_2=_mm512_setzero_si512();
__m512i c0_3=_mm512_setzero_si512();
const uint8_t *x1=x+1*K;
__m512i c1_0=_mm512_setzero_si512();
__m512i c1_1=_mm512_setzero_si512();
__m512i c1_2=_mm512_setzero_si512();
__m512i c1_3=_mm512_setzero_si512();
const uint8_t *x2=x+2*K;
__m512i c2_0=_mm512_setzero_si512();
__m512i c2_1=_mm512_setzero_si512();
__m512i c2_2=_mm512_setzero_si512();
__m512i c2_3=_mm512_setzero_si512();
for(int k=0;k<K;k+=4){
__m512i b0=_mm512_load_si512(w+k*DBN+0*64);
__m512i b1=_mm512_load_si512(w+k*DBN+1*64);
__m512i b2=_mm512_load_si512(w+k*DBN+2*64);
__m512i b3=_mm512_load_si512(w+k*DBN+3*64);
int xv0;memcpy(&xv0,x0+k,4);__m512i a0=_mm512_set1_epi32(xv0);
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_0):"v"(a0),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_1):"v"(a0),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_2):"v"(a0),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_3):"v"(a0),"v"(b3));
int xv1;memcpy(&xv1,x1+k,4);__m512i a1=_mm512_set1_epi32(xv1);
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_0):"v"(a1),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_1):"v"(a1),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_2):"v"(a1),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_3):"v"(a1),"v"(b3));
int xv2;memcpy(&xv2,x2+k,4);__m512i a2=_mm512_set1_epi32(xv2);
__asm__("vpdpbusd %2,%1,%0":"+v"(c2_0):"v"(a2),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c2_1):"v"(a2),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c2_2):"v"(a2),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c2_3):"v"(a2),"v"(b3));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+0*16),7); __m512 sc=_mm512_loadu_ps(ws+0*16),v=bias?_mm512_loadu_ps(bias+0*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_0,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_0,off)),sc),_mm512_set1_ps(xs[1]),v));
_mm512_storeu_ps(y+2*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c2_0,off)),sc),_mm512_set1_ps(xs[2]),v));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+1*16),7); __m512 sc=_mm512_loadu_ps(ws+1*16),v=bias?_mm512_loadu_ps(bias+1*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_1,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_1,off)),sc),_mm512_set1_ps(xs[1]),v));
_mm512_storeu_ps(y+2*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c2_1,off)),sc),_mm512_set1_ps(xs[2]),v));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+2*16),7); __m512 sc=_mm512_loadu_ps(ws+2*16),v=bias?_mm512_loadu_ps(bias+2*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_2,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_2,off)),sc),_mm512_set1_ps(xs[1]),v));
_mm512_storeu_ps(y+2*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c2_2,off)),sc),_mm512_set1_ps(xs[2]),v));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+3*16),7); __m512 sc=_mm512_loadu_ps(ws+3*16),v=bias?_mm512_loadu_ps(bias+3*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_3,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_3,off)),sc),_mm512_set1_ps(xs[1]),v));
_mm512_storeu_ps(y+2*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c2_3,off)),sc),_mm512_set1_ps(xs[2]),v));
}
}
static inline __attribute__((always_inline)) void dfast4(const int8_t*w,const uint8_t*x,int K,const float*xs, const float *ws,const int32_t *sum,const float *bias,float *y,int N) {
const uint8_t *x0=x+0*K;
__m512i c0_0=_mm512_setzero_si512();
__m512i c0_1=_mm512_setzero_si512();
__m512i c0_2=_mm512_setzero_si512();
__m512i c0_3=_mm512_setzero_si512();
const uint8_t *x1=x+1*K;
__m512i c1_0=_mm512_setzero_si512();
__m512i c1_1=_mm512_setzero_si512();
__m512i c1_2=_mm512_setzero_si512();
__m512i c1_3=_mm512_setzero_si512();
const uint8_t *x2=x+2*K;
__m512i c2_0=_mm512_setzero_si512();
__m512i c2_1=_mm512_setzero_si512();
__m512i c2_2=_mm512_setzero_si512();
__m512i c2_3=_mm512_setzero_si512();
const uint8_t *x3=x+3*K;
__m512i c3_0=_mm512_setzero_si512();
__m512i c3_1=_mm512_setzero_si512();
__m512i c3_2=_mm512_setzero_si512();
__m512i c3_3=_mm512_setzero_si512();
for(int k=0;k<K;k+=4){
__m512i b0=_mm512_load_si512(w+k*DBN+0*64);
__m512i b1=_mm512_load_si512(w+k*DBN+1*64);
__m512i b2=_mm512_load_si512(w+k*DBN+2*64);
__m512i b3=_mm512_load_si512(w+k*DBN+3*64);
int xv0;memcpy(&xv0,x0+k,4);__m512i a0=_mm512_set1_epi32(xv0);
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_0):"v"(a0),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_1):"v"(a0),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_2):"v"(a0),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_3):"v"(a0),"v"(b3));
int xv1;memcpy(&xv1,x1+k,4);__m512i a1=_mm512_set1_epi32(xv1);
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_0):"v"(a1),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_1):"v"(a1),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_2):"v"(a1),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_3):"v"(a1),"v"(b3));
int xv2;memcpy(&xv2,x2+k,4);__m512i a2=_mm512_set1_epi32(xv2);
__asm__("vpdpbusd %2,%1,%0":"+v"(c2_0):"v"(a2),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c2_1):"v"(a2),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c2_2):"v"(a2),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c2_3):"v"(a2),"v"(b3));
int xv3;memcpy(&xv3,x3+k,4);__m512i a3=_mm512_set1_epi32(xv3);
__asm__("vpdpbusd %2,%1,%0":"+v"(c3_0):"v"(a3),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c3_1):"v"(a3),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c3_2):"v"(a3),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c3_3):"v"(a3),"v"(b3));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+0*16),7); __m512 sc=_mm512_loadu_ps(ws+0*16),v=bias?_mm512_loadu_ps(bias+0*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_0,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_0,off)),sc),_mm512_set1_ps(xs[1]),v));
_mm512_storeu_ps(y+2*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c2_0,off)),sc),_mm512_set1_ps(xs[2]),v));
_mm512_storeu_ps(y+3*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c3_0,off)),sc),_mm512_set1_ps(xs[3]),v));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+1*16),7); __m512 sc=_mm512_loadu_ps(ws+1*16),v=bias?_mm512_loadu_ps(bias+1*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_1,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_1,off)),sc),_mm512_set1_ps(xs[1]),v));
_mm512_storeu_ps(y+2*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c2_1,off)),sc),_mm512_set1_ps(xs[2]),v));
_mm512_storeu_ps(y+3*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c3_1,off)),sc),_mm512_set1_ps(xs[3]),v));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+2*16),7); __m512 sc=_mm512_loadu_ps(ws+2*16),v=bias?_mm512_loadu_ps(bias+2*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_2,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_2,off)),sc),_mm512_set1_ps(xs[1]),v));
_mm512_storeu_ps(y+2*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c2_2,off)),sc),_mm512_set1_ps(xs[2]),v));
_mm512_storeu_ps(y+3*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c3_2,off)),sc),_mm512_set1_ps(xs[3]),v));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+3*16),7); __m512 sc=_mm512_loadu_ps(ws+3*16),v=bias?_mm512_loadu_ps(bias+3*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_3,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_3,off)),sc),_mm512_set1_ps(xs[1]),v));
_mm512_storeu_ps(y+2*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c2_3,off)),sc),_mm512_set1_ps(xs[2]),v));
_mm512_storeu_ps(y+3*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c3_3,off)),sc),_mm512_set1_ps(xs[3]),v));
}
}
static inline __attribute__((always_inline)) void dfast5(const int8_t*w,const uint8_t*x,int K,const float*xs, const float *ws,const int32_t *sum,const float *bias,float *y,int N) {
const uint8_t *x0=x+0*K;
__m512i c0_0=_mm512_setzero_si512();
__m512i c0_1=_mm512_setzero_si512();
__m512i c0_2=_mm512_setzero_si512();
__m512i c0_3=_mm512_setzero_si512();
const uint8_t *x1=x+1*K;
__m512i c1_0=_mm512_setzero_si512();
__m512i c1_1=_mm512_setzero_si512();
__m512i c1_2=_mm512_setzero_si512();
__m512i c1_3=_mm512_setzero_si512();
const uint8_t *x2=x+2*K;
__m512i c2_0=_mm512_setzero_si512();
__m512i c2_1=_mm512_setzero_si512();
__m512i c2_2=_mm512_setzero_si512();
__m512i c2_3=_mm512_setzero_si512();
const uint8_t *x3=x+3*K;
__m512i c3_0=_mm512_setzero_si512();
__m512i c3_1=_mm512_setzero_si512();
__m512i c3_2=_mm512_setzero_si512();
__m512i c3_3=_mm512_setzero_si512();
const uint8_t *x4=x+4*K;
__m512i c4_0=_mm512_setzero_si512();
__m512i c4_1=_mm512_setzero_si512();
__m512i c4_2=_mm512_setzero_si512();
__m512i c4_3=_mm512_setzero_si512();
for(int k=0;k<K;k+=4){
__m512i b0=_mm512_load_si512(w+k*DBN+0*64);
__m512i b1=_mm512_load_si512(w+k*DBN+1*64);
__m512i b2=_mm512_load_si512(w+k*DBN+2*64);
__m512i b3=_mm512_load_si512(w+k*DBN+3*64);
int xv0;memcpy(&xv0,x0+k,4);__m512i a0=_mm512_set1_epi32(xv0);
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_0):"v"(a0),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_1):"v"(a0),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_2):"v"(a0),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_3):"v"(a0),"v"(b3));
int xv1;memcpy(&xv1,x1+k,4);__m512i a1=_mm512_set1_epi32(xv1);
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_0):"v"(a1),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_1):"v"(a1),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_2):"v"(a1),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_3):"v"(a1),"v"(b3));
int xv2;memcpy(&xv2,x2+k,4);__m512i a2=_mm512_set1_epi32(xv2);
__asm__("vpdpbusd %2,%1,%0":"+v"(c2_0):"v"(a2),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c2_1):"v"(a2),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c2_2):"v"(a2),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c2_3):"v"(a2),"v"(b3));
int xv3;memcpy(&xv3,x3+k,4);__m512i a3=_mm512_set1_epi32(xv3);
__asm__("vpdpbusd %2,%1,%0":"+v"(c3_0):"v"(a3),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c3_1):"v"(a3),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c3_2):"v"(a3),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c3_3):"v"(a3),"v"(b3));
int xv4;memcpy(&xv4,x4+k,4);__m512i a4=_mm512_set1_epi32(xv4);
__asm__("vpdpbusd %2,%1,%0":"+v"(c4_0):"v"(a4),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c4_1):"v"(a4),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c4_2):"v"(a4),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c4_3):"v"(a4),"v"(b3));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+0*16),7); __m512 sc=_mm512_loadu_ps(ws+0*16),v=bias?_mm512_loadu_ps(bias+0*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_0,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_0,off)),sc),_mm512_set1_ps(xs[1]),v));
_mm512_storeu_ps(y+2*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c2_0,off)),sc),_mm512_set1_ps(xs[2]),v));
_mm512_storeu_ps(y+3*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c3_0,off)),sc),_mm512_set1_ps(xs[3]),v));
_mm512_storeu_ps(y+4*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c4_0,off)),sc),_mm512_set1_ps(xs[4]),v));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+1*16),7); __m512 sc=_mm512_loadu_ps(ws+1*16),v=bias?_mm512_loadu_ps(bias+1*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_1,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_1,off)),sc),_mm512_set1_ps(xs[1]),v));
_mm512_storeu_ps(y+2*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c2_1,off)),sc),_mm512_set1_ps(xs[2]),v));
_mm512_storeu_ps(y+3*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c3_1,off)),sc),_mm512_set1_ps(xs[3]),v));
_mm512_storeu_ps(y+4*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c4_1,off)),sc),_mm512_set1_ps(xs[4]),v));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+2*16),7); __m512 sc=_mm512_loadu_ps(ws+2*16),v=bias?_mm512_loadu_ps(bias+2*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_2,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_2,off)),sc),_mm512_set1_ps(xs[1]),v));
_mm512_storeu_ps(y+2*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c2_2,off)),sc),_mm512_set1_ps(xs[2]),v));
_mm512_storeu_ps(y+3*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c3_2,off)),sc),_mm512_set1_ps(xs[3]),v));
_mm512_storeu_ps(y+4*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c4_2,off)),sc),_mm512_set1_ps(xs[4]),v));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+3*16),7); __m512 sc=_mm512_loadu_ps(ws+3*16),v=bias?_mm512_loadu_ps(bias+3*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_3,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_3,off)),sc),_mm512_set1_ps(xs[1]),v));
_mm512_storeu_ps(y+2*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c2_3,off)),sc),_mm512_set1_ps(xs[2]),v));
_mm512_storeu_ps(y+3*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c3_3,off)),sc),_mm512_set1_ps(xs[3]),v));
_mm512_storeu_ps(y+4*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c4_3,off)),sc),_mm512_set1_ps(xs[4]),v));
}
}
static inline __attribute__((always_inline)) void dfast6(const int8_t*w,const uint8_t*x,int K,const float*xs, const float *ws,const int32_t *sum,const float *bias,float *y,int N) {
const uint8_t *x0=x+0*K;
__m512i c0_0=_mm512_setzero_si512();
__m512i c0_1=_mm512_setzero_si512();
__m512i c0_2=_mm512_setzero_si512();
__m512i c0_3=_mm512_setzero_si512();
const uint8_t *x1=x+1*K;
__m512i c1_0=_mm512_setzero_si512();
__m512i c1_1=_mm512_setzero_si512();
__m512i c1_2=_mm512_setzero_si512();
__m512i c1_3=_mm512_setzero_si512();
const uint8_t *x2=x+2*K;
__m512i c2_0=_mm512_setzero_si512();
__m512i c2_1=_mm512_setzero_si512();
__m512i c2_2=_mm512_setzero_si512();
__m512i c2_3=_mm512_setzero_si512();
const uint8_t *x3=x+3*K;
__m512i c3_0=_mm512_setzero_si512();
__m512i c3_1=_mm512_setzero_si512();
__m512i c3_2=_mm512_setzero_si512();
__m512i c3_3=_mm512_setzero_si512();
const uint8_t *x4=x+4*K;
__m512i c4_0=_mm512_setzero_si512();
__m512i c4_1=_mm512_setzero_si512();
__m512i c4_2=_mm512_setzero_si512();
__m512i c4_3=_mm512_setzero_si512();
const uint8_t *x5=x+5*K;
__m512i c5_0=_mm512_setzero_si512();
__m512i c5_1=_mm512_setzero_si512();
__m512i c5_2=_mm512_setzero_si512();
__m512i c5_3=_mm512_setzero_si512();
for(int k=0;k<K;k+=4){
__m512i b0=_mm512_load_si512(w+k*DBN+0*64);
__m512i b1=_mm512_load_si512(w+k*DBN+1*64);
__m512i b2=_mm512_load_si512(w+k*DBN+2*64);
__m512i b3=_mm512_load_si512(w+k*DBN+3*64);
int xv0;memcpy(&xv0,x0+k,4);__m512i a0=_mm512_set1_epi32(xv0);
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_0):"v"(a0),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_1):"v"(a0),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_2):"v"(a0),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_3):"v"(a0),"v"(b3));
int xv1;memcpy(&xv1,x1+k,4);__m512i a1=_mm512_set1_epi32(xv1);
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_0):"v"(a1),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_1):"v"(a1),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_2):"v"(a1),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_3):"v"(a1),"v"(b3));
int xv2;memcpy(&xv2,x2+k,4);__m512i a2=_mm512_set1_epi32(xv2);
__asm__("vpdpbusd %2,%1,%0":"+v"(c2_0):"v"(a2),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c2_1):"v"(a2),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c2_2):"v"(a2),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c2_3):"v"(a2),"v"(b3));
int xv3;memcpy(&xv3,x3+k,4);__m512i a3=_mm512_set1_epi32(xv3);
__asm__("vpdpbusd %2,%1,%0":"+v"(c3_0):"v"(a3),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c3_1):"v"(a3),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c3_2):"v"(a3),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c3_3):"v"(a3),"v"(b3));
int xv4;memcpy(&xv4,x4+k,4);__m512i a4=_mm512_set1_epi32(xv4);
__asm__("vpdpbusd %2,%1,%0":"+v"(c4_0):"v"(a4),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c4_1):"v"(a4),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c4_2):"v"(a4),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c4_3):"v"(a4),"v"(b3));
int xv5;memcpy(&xv5,x5+k,4);__m512i a5=_mm512_set1_epi32(xv5);
__asm__("vpdpbusd %2,%1,%0":"+v"(c5_0):"v"(a5),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c5_1):"v"(a5),"v"(b1));
__asm__("vpdpbusd %2,%1,%0":"+v"(c5_2):"v"(a5),"v"(b2));
__asm__("vpdpbusd %2,%1,%0":"+v"(c5_3):"v"(a5),"v"(b3));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+0*16),7); __m512 sc=_mm512_loadu_ps(ws+0*16),v=bias?_mm512_loadu_ps(bias+0*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_0,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_0,off)),sc),_mm512_set1_ps(xs[1]),v));
_mm512_storeu_ps(y+2*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c2_0,off)),sc),_mm512_set1_ps(xs[2]),v));
_mm512_storeu_ps(y+3*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c3_0,off)),sc),_mm512_set1_ps(xs[3]),v));
_mm512_storeu_ps(y+4*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c4_0,off)),sc),_mm512_set1_ps(xs[4]),v));
_mm512_storeu_ps(y+5*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c5_0,off)),sc),_mm512_set1_ps(xs[5]),v));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+1*16),7); __m512 sc=_mm512_loadu_ps(ws+1*16),v=bias?_mm512_loadu_ps(bias+1*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_1,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_1,off)),sc),_mm512_set1_ps(xs[1]),v));
_mm512_storeu_ps(y+2*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c2_1,off)),sc),_mm512_set1_ps(xs[2]),v));
_mm512_storeu_ps(y+3*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c3_1,off)),sc),_mm512_set1_ps(xs[3]),v));
_mm512_storeu_ps(y+4*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c4_1,off)),sc),_mm512_set1_ps(xs[4]),v));
_mm512_storeu_ps(y+5*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c5_1,off)),sc),_mm512_set1_ps(xs[5]),v));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+2*16),7); __m512 sc=_mm512_loadu_ps(ws+2*16),v=bias?_mm512_loadu_ps(bias+2*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_2,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_2,off)),sc),_mm512_set1_ps(xs[1]),v));
_mm512_storeu_ps(y+2*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c2_2,off)),sc),_mm512_set1_ps(xs[2]),v));
_mm512_storeu_ps(y+3*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c3_2,off)),sc),_mm512_set1_ps(xs[3]),v));
_mm512_storeu_ps(y+4*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c4_2,off)),sc),_mm512_set1_ps(xs[4]),v));
_mm512_storeu_ps(y+5*N+2*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c5_2,off)),sc),_mm512_set1_ps(xs[5]),v));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+3*16),7); __m512 sc=_mm512_loadu_ps(ws+3*16),v=bias?_mm512_loadu_ps(bias+3*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_3,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_3,off)),sc),_mm512_set1_ps(xs[1]),v));
_mm512_storeu_ps(y+2*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c2_3,off)),sc),_mm512_set1_ps(xs[2]),v));
_mm512_storeu_ps(y+3*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c3_3,off)),sc),_mm512_set1_ps(xs[3]),v));
_mm512_storeu_ps(y+4*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c4_3,off)),sc),_mm512_set1_ps(xs[4]),v));
_mm512_storeu_ps(y+5*N+3*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c5_3,off)),sc),_mm512_set1_ps(xs[5]),v));
}
}

static int prepare_decoder(tstt_model *m) {
    cohere_model_t*c=m->cohere;
    if(c->dec_panels)return 0;
    mat_t *tab=own(m,(9*c->L_dec+1)*sizeof(mat_t));if(!tab)return -1;
    int ix=0;
    for(int i=0;i<c->L_dec;i++){
        cohere_dec_layer_t*l=&c->dec[i];
        tab[ix++]=l->s_q;tab[ix++]=l->s_k;tab[ix++]=l->s_v;
        tab[ix++]=l->s_o;tab[ix++]=l->x_q;tab[ix++]=l->x_o;
        tab[ix++]=l->m_gate;tab[ix++]=l->m_up;tab[ix++]=l->m_down;
    }
    tab[ix++]=c->d_emb;
    for(int i=0;i<ix;i++){
        mat_t*w=tab+i;int K=w->K,N=w->N;
        if(!w->q||!w->wsum||K%64||K>3072||N%DBN||!m->k->quantize_rows_u8)return -1;
        int8_t*raw=own(m,(size_t)K*N+64);if(!raw)return -1;
        int8_t*buf=(int8_t*)(((uintptr_t)raw+63)&~(uintptr_t)63);
        for(int n=0;n<N;n+=DBN)
            for(int j=0;j<DBN/16;j++)dpack16(buf+(size_t)n*K+64*j,w->q+(size_t)(n+j*16)*K,K);
        w->q=buf;
    }
    c->dec_panels=tab;return 0;
}
static inline void decmulti(const tstt_model*m,const mat_t*W,const float*x,int M,int count,float**YY,float*add) {
  int8_t buf[3072*6] __attribute__((aligned(64)));
  float xs[6];
  m->k->quantize_rows_u8(x,M,W->K,buf,xs);
  for(int j=0;j<count;j++){
    const mat_t*w=W+j;
    int N=w->N,K=w->K;
    float*y=YY[j];
    for(int n=0;n<N;n+=DBN){
#define MM(B) dfast##B(w->q+(size_t)n*K,(const uint8_t*)buf,K,xs,w->s+n,w->wsum+n,NULL,y+n,N)
        switch(M){case 6: MM(6);break;case 5:MM(5);break;case 4: MM(4);break;case 3:MM(3);break;case 2:MM(2);break;case 1:MM(1);break;}
#undef MM
    }
    if(add)for(int mp=0;mp<N*M;mp++)add[mp]+=y[mp];
  }
}
