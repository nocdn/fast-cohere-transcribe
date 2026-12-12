#define BN 32
#include <string.h>
static inline void pack16(int8_t *dst,const int8_t *w,int K) {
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
_mm512_store_si512(dst+(k+0)*BN,_mm512_shuffle_i32x4(d0_0,d2_0,0x88));
_mm512_store_si512(dst+(k+16)*BN,_mm512_shuffle_i32x4(d0_0,d2_0,0xdd));
_mm512_store_si512(dst+(k+32)*BN,_mm512_shuffle_i32x4(d1_0,d3_0,0x88));
_mm512_store_si512(dst+(k+48)*BN,_mm512_shuffle_i32x4(d1_0,d3_0,0xdd));
__m512i d0_1=_mm512_shuffle_i32x4(c0_1,c1_1,0x44);
__m512i d1_1=_mm512_shuffle_i32x4(c0_1,c1_1,0xee);
__m512i d2_1=_mm512_shuffle_i32x4(c2_1,c3_1,0x44);
__m512i d3_1=_mm512_shuffle_i32x4(c2_1,c3_1,0xee);
_mm512_store_si512(dst+(k+4)*BN,_mm512_shuffle_i32x4(d0_1,d2_1,0x88));
_mm512_store_si512(dst+(k+20)*BN,_mm512_shuffle_i32x4(d0_1,d2_1,0xdd));
_mm512_store_si512(dst+(k+36)*BN,_mm512_shuffle_i32x4(d1_1,d3_1,0x88));
_mm512_store_si512(dst+(k+52)*BN,_mm512_shuffle_i32x4(d1_1,d3_1,0xdd));
__m512i d0_2=_mm512_shuffle_i32x4(c0_2,c1_2,0x44);
__m512i d1_2=_mm512_shuffle_i32x4(c0_2,c1_2,0xee);
__m512i d2_2=_mm512_shuffle_i32x4(c2_2,c3_2,0x44);
__m512i d3_2=_mm512_shuffle_i32x4(c2_2,c3_2,0xee);
_mm512_store_si512(dst+(k+8)*BN,_mm512_shuffle_i32x4(d0_2,d2_2,0x88));
_mm512_store_si512(dst+(k+24)*BN,_mm512_shuffle_i32x4(d0_2,d2_2,0xdd));
_mm512_store_si512(dst+(k+40)*BN,_mm512_shuffle_i32x4(d1_2,d3_2,0x88));
_mm512_store_si512(dst+(k+56)*BN,_mm512_shuffle_i32x4(d1_2,d3_2,0xdd));
__m512i d0_3=_mm512_shuffle_i32x4(c0_3,c1_3,0x44);
__m512i d1_3=_mm512_shuffle_i32x4(c0_3,c1_3,0xee);
__m512i d2_3=_mm512_shuffle_i32x4(c2_3,c3_3,0x44);
__m512i d3_3=_mm512_shuffle_i32x4(c2_3,c3_3,0xee);
_mm512_store_si512(dst+(k+12)*BN,_mm512_shuffle_i32x4(d0_3,d2_3,0x88));
_mm512_store_si512(dst+(k+28)*BN,_mm512_shuffle_i32x4(d0_3,d2_3,0xdd));
_mm512_store_si512(dst+(k+44)*BN,_mm512_shuffle_i32x4(d1_3,d3_3,0x88));
_mm512_store_si512(dst+(k+60)*BN,_mm512_shuffle_i32x4(d1_3,d3_3,0xdd));
}}
static inline __attribute__((always_inline)) void fast1(const int8_t*w,const uint8_t*x,int K,const float*xs, const float *ws,const int32_t *sum,const float *bias,float *y,int N) {
const uint8_t *x0=x+0*K;
__m512i c0_0=_mm512_setzero_si512();
__m512i c0_1=_mm512_setzero_si512();
for(int k=0;k<K;k+=4){
__m512i b0=_mm512_load_si512(w+k*BN+0*64);
__m512i b1=_mm512_load_si512(w+k*BN+1*64);
int xv0;memcpy(&xv0,x0+k,4);__m512i a0=_mm512_set1_epi32(xv0);
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_0):"v"(a0),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_1):"v"(a0),"v"(b1));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+0*16),7); __m512 sc=_mm512_loadu_ps(ws+0*16),v=bias?_mm512_loadu_ps(bias+0*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_0,off)),sc),_mm512_set1_ps(xs[0]),v));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+1*16),7); __m512 sc=_mm512_loadu_ps(ws+1*16),v=bias?_mm512_loadu_ps(bias+1*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_1,off)),sc),_mm512_set1_ps(xs[0]),v));
}
}
static inline __attribute__((always_inline)) void fast4(const int8_t*w,const uint8_t*x,int K,const float*xs, const float *ws,const int32_t *sum,const float *bias,float *y,int N) {
const uint8_t *x0=x+0*K;
__m512i c0_0=_mm512_setzero_si512();
__m512i c0_1=_mm512_setzero_si512();
const uint8_t *x1=x+1*K;
__m512i c1_0=_mm512_setzero_si512();
__m512i c1_1=_mm512_setzero_si512();
const uint8_t *x2=x+2*K;
__m512i c2_0=_mm512_setzero_si512();
__m512i c2_1=_mm512_setzero_si512();
const uint8_t *x3=x+3*K;
__m512i c3_0=_mm512_setzero_si512();
__m512i c3_1=_mm512_setzero_si512();
for(int k=0;k<K;k+=4){
__m512i b0=_mm512_load_si512(w+k*BN+0*64);
__m512i b1=_mm512_load_si512(w+k*BN+1*64);
int xv0;memcpy(&xv0,x0+k,4);__m512i a0=_mm512_set1_epi32(xv0);
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_0):"v"(a0),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_1):"v"(a0),"v"(b1));
int xv1;memcpy(&xv1,x1+k,4);__m512i a1=_mm512_set1_epi32(xv1);
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_0):"v"(a1),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_1):"v"(a1),"v"(b1));
int xv2;memcpy(&xv2,x2+k,4);__m512i a2=_mm512_set1_epi32(xv2);
__asm__("vpdpbusd %2,%1,%0":"+v"(c2_0):"v"(a2),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c2_1):"v"(a2),"v"(b1));
int xv3;memcpy(&xv3,x3+k,4);__m512i a3=_mm512_set1_epi32(xv3);
__asm__("vpdpbusd %2,%1,%0":"+v"(c3_0):"v"(a3),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c3_1):"v"(a3),"v"(b1));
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
}
static inline __attribute__((always_inline)) void fast12(const int8_t*w,const uint8_t*x,int K,const float*xs, const float *ws,const int32_t *sum,const float *bias,float *y,int N) {
const uint8_t *x0=x+0*K;
__m512i c0_0=_mm512_setzero_si512();
__m512i c0_1=_mm512_setzero_si512();
const uint8_t *x1=x+1*K;
__m512i c1_0=_mm512_setzero_si512();
__m512i c1_1=_mm512_setzero_si512();
const uint8_t *x2=x+2*K;
__m512i c2_0=_mm512_setzero_si512();
__m512i c2_1=_mm512_setzero_si512();
const uint8_t *x3=x+3*K;
__m512i c3_0=_mm512_setzero_si512();
__m512i c3_1=_mm512_setzero_si512();
const uint8_t *x4=x+4*K;
__m512i c4_0=_mm512_setzero_si512();
__m512i c4_1=_mm512_setzero_si512();
const uint8_t *x5=x+5*K;
__m512i c5_0=_mm512_setzero_si512();
__m512i c5_1=_mm512_setzero_si512();
const uint8_t *x6=x+6*K;
__m512i c6_0=_mm512_setzero_si512();
__m512i c6_1=_mm512_setzero_si512();
const uint8_t *x7=x+7*K;
__m512i c7_0=_mm512_setzero_si512();
__m512i c7_1=_mm512_setzero_si512();
const uint8_t *x8=x+8*K;
__m512i c8_0=_mm512_setzero_si512();
__m512i c8_1=_mm512_setzero_si512();
const uint8_t *x9=x+9*K;
__m512i c9_0=_mm512_setzero_si512();
__m512i c9_1=_mm512_setzero_si512();
const uint8_t *x10=x+10*K;
__m512i c10_0=_mm512_setzero_si512();
__m512i c10_1=_mm512_setzero_si512();
const uint8_t *x11=x+11*K;
__m512i c11_0=_mm512_setzero_si512();
__m512i c11_1=_mm512_setzero_si512();
for(int k=0;k<K;k+=4){
__m512i b0=_mm512_load_si512(w+k*BN+0*64);
__m512i b1=_mm512_load_si512(w+k*BN+1*64);
int xv0;memcpy(&xv0,x0+k,4);__m512i a0=_mm512_set1_epi32(xv0);
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_0):"v"(a0),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c0_1):"v"(a0),"v"(b1));
int xv1;memcpy(&xv1,x1+k,4);__m512i a1=_mm512_set1_epi32(xv1);
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_0):"v"(a1),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c1_1):"v"(a1),"v"(b1));
int xv2;memcpy(&xv2,x2+k,4);__m512i a2=_mm512_set1_epi32(xv2);
__asm__("vpdpbusd %2,%1,%0":"+v"(c2_0):"v"(a2),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c2_1):"v"(a2),"v"(b1));
int xv3;memcpy(&xv3,x3+k,4);__m512i a3=_mm512_set1_epi32(xv3);
__asm__("vpdpbusd %2,%1,%0":"+v"(c3_0):"v"(a3),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c3_1):"v"(a3),"v"(b1));
int xv4;memcpy(&xv4,x4+k,4);__m512i a4=_mm512_set1_epi32(xv4);
__asm__("vpdpbusd %2,%1,%0":"+v"(c4_0):"v"(a4),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c4_1):"v"(a4),"v"(b1));
int xv5;memcpy(&xv5,x5+k,4);__m512i a5=_mm512_set1_epi32(xv5);
__asm__("vpdpbusd %2,%1,%0":"+v"(c5_0):"v"(a5),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c5_1):"v"(a5),"v"(b1));
int xv6;memcpy(&xv6,x6+k,4);__m512i a6=_mm512_set1_epi32(xv6);
__asm__("vpdpbusd %2,%1,%0":"+v"(c6_0):"v"(a6),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c6_1):"v"(a6),"v"(b1));
int xv7;memcpy(&xv7,x7+k,4);__m512i a7=_mm512_set1_epi32(xv7);
__asm__("vpdpbusd %2,%1,%0":"+v"(c7_0):"v"(a7),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c7_1):"v"(a7),"v"(b1));
int xv8;memcpy(&xv8,x8+k,4);__m512i a8=_mm512_set1_epi32(xv8);
__asm__("vpdpbusd %2,%1,%0":"+v"(c8_0):"v"(a8),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c8_1):"v"(a8),"v"(b1));
int xv9;memcpy(&xv9,x9+k,4);__m512i a9=_mm512_set1_epi32(xv9);
__asm__("vpdpbusd %2,%1,%0":"+v"(c9_0):"v"(a9),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c9_1):"v"(a9),"v"(b1));
int xv10;memcpy(&xv10,x10+k,4);__m512i a10=_mm512_set1_epi32(xv10);
__asm__("vpdpbusd %2,%1,%0":"+v"(c10_0):"v"(a10),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c10_1):"v"(a10),"v"(b1));
int xv11;memcpy(&xv11,x11+k,4);__m512i a11=_mm512_set1_epi32(xv11);
__asm__("vpdpbusd %2,%1,%0":"+v"(c11_0):"v"(a11),"v"(b0));
__asm__("vpdpbusd %2,%1,%0":"+v"(c11_1):"v"(a11),"v"(b1));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+0*16),7); __m512 sc=_mm512_loadu_ps(ws+0*16),v=bias?_mm512_loadu_ps(bias+0*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_0,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_0,off)),sc),_mm512_set1_ps(xs[1]),v));
_mm512_storeu_ps(y+2*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c2_0,off)),sc),_mm512_set1_ps(xs[2]),v));
_mm512_storeu_ps(y+3*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c3_0,off)),sc),_mm512_set1_ps(xs[3]),v));
_mm512_storeu_ps(y+4*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c4_0,off)),sc),_mm512_set1_ps(xs[4]),v));
_mm512_storeu_ps(y+5*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c5_0,off)),sc),_mm512_set1_ps(xs[5]),v));
_mm512_storeu_ps(y+6*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c6_0,off)),sc),_mm512_set1_ps(xs[6]),v));
_mm512_storeu_ps(y+7*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c7_0,off)),sc),_mm512_set1_ps(xs[7]),v));
_mm512_storeu_ps(y+8*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c8_0,off)),sc),_mm512_set1_ps(xs[8]),v));
_mm512_storeu_ps(y+9*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c9_0,off)),sc),_mm512_set1_ps(xs[9]),v));
_mm512_storeu_ps(y+10*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c10_0,off)),sc),_mm512_set1_ps(xs[10]),v));
_mm512_storeu_ps(y+11*N+0*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c11_0,off)),sc),_mm512_set1_ps(xs[11]),v));
}
{__m512i off=_mm512_slli_epi32(_mm512_loadu_si512(sum+1*16),7); __m512 sc=_mm512_loadu_ps(ws+1*16),v=bias?_mm512_loadu_ps(bias+1*16):_mm512_setzero_ps();
_mm512_storeu_ps(y+0*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c0_1,off)),sc),_mm512_set1_ps(xs[0]),v));
_mm512_storeu_ps(y+1*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c1_1,off)),sc),_mm512_set1_ps(xs[1]),v));
_mm512_storeu_ps(y+2*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c2_1,off)),sc),_mm512_set1_ps(xs[2]),v));
_mm512_storeu_ps(y+3*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c3_1,off)),sc),_mm512_set1_ps(xs[3]),v));
_mm512_storeu_ps(y+4*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c4_1,off)),sc),_mm512_set1_ps(xs[4]),v));
_mm512_storeu_ps(y+5*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c5_1,off)),sc),_mm512_set1_ps(xs[5]),v));
_mm512_storeu_ps(y+6*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c6_1,off)),sc),_mm512_set1_ps(xs[6]),v));
_mm512_storeu_ps(y+7*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c7_1,off)),sc),_mm512_set1_ps(xs[7]),v));
_mm512_storeu_ps(y+8*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c8_1,off)),sc),_mm512_set1_ps(xs[8]),v));
_mm512_storeu_ps(y+9*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c9_1,off)),sc),_mm512_set1_ps(xs[9]),v));
_mm512_storeu_ps(y+10*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c10_1,off)),sc),_mm512_set1_ps(xs[10]),v));
_mm512_storeu_ps(y+11*N+1*16,_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c11_1,off)),sc),_mm512_set1_ps(xs[11]),v));
}
}

static void packed_gemm(const mat_t*W, const float*bias,const uint8_t*X,const float*xs,int M,float*Y,int n0,int n1) {
  const int K=W->K,N=W->N;
  int8_t tmp[4096*BN] __attribute__((aligned(64)));
  for(int n=n0;n<n1;n+=BN) {
    for(int j=0;j<BN/16;j++)pack16(tmp+j*64,W->q+(size_t)(n+j*16)*K,K);
    int m=0;
for(;m+12<=M;m+=12) fast12(tmp,X+(size_t)m*K,K,xs+m,W->s+n,W->wsum+n,bias?bias+n:NULL,Y+(size_t)m*N+n,N);
for(;m+4<=M;m+=4) fast4(tmp,X+(size_t)m*K,K,xs+m,W->s+n,W->wsum+n,bias?bias+n:NULL,Y+(size_t)m*N+n,N);
for(;m+1<=M;m+=1) fast1(tmp,X+(size_t)m*K,K,xs+m,W->s+n,W->wsum+n,bias?bias+n:NULL,Y+(size_t)m*N+n,N);
}}
