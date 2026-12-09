/* Full 24-layer original Nano acoustic encoder. Per-recording workspaces, W8A8 GEMMs,
 * all heads and frames, vectorized BF16 attention, depthwise convolution and GE/GLU. */
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
typedef uint16_t bf;
typedef void (*gemm)(const uint8_t*,const int8_t*,const int32_t*,const float*,const float*,const float*,bf*,int,int,int,int);
typedef struct{const int8_t*w;const int32_t*co;const float*sc,*bi;int n,k,mr;gemm mm;} Mat;
typedef struct{Mat g1,d1,qkv,o,p1,p2,g2,d2; const bf*norm[6];const bf*dww,*dwb;} ELayer;
extern void quant(const bf*,uint8_t*,float*,int,int,int);
extern void rms(const bf*,const bf*,bf*,float,int,int,int);
extern __m512 _ZGVeN16v_expf(__m512);
static inline __m512 f16(const bf*p){return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)),16));}
static inline __m512 roundbf(__m512 x){return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(x)),16));}
static inline void wr(bf*p,__m512 x){_mm256_storeu_si256((__m256i*)p,(__m256i)_mm512_cvtneps_pbh(x));}
static void linear(const Mat*p,const bf*x,bf*y,int M,uint8_t*q,float*rows){quant(x,q,rows,M,p->k,1);int pad=(p->mr-M%p->mr)%p->mr;if(pad)memset(q+(size_t)M*p->k,128,pad*p->k);p->mm(q,p->w,p->co,rows,p->sc,p->bi,y,M,p->n,p->k,1);}
static inline void residual(bf*x,const bf*r,int N,float sc){const __m512 s=_mm512_set1_ps(sc);for(int i=0;i<N;i+=16)wr(x+i,_mm512_fmadd_ps(s,f16(r+i),f16(x+i)));}
static void gates(const bf*p,bf*y,int M,int F,int silu){for(int m=0;m<M;m++)for(int f=0;f<F;f+=16){
 const bf*g=p+2*m*F+f;__m512 a=f16(g),b=f16(g+F);__m512 one=_mm512_set1_ps(1),zero=_mm512_setzero_ps();
 if(silu){__m512 e=_ZGVeN16v_expf(_mm512_sub_ps(zero,a));__m512 gate=roundbf(_mm512_div_ps(a,_mm512_add_ps(e,one)));wr(y+m*F+f,_mm512_mul_ps(gate,b));}
 else{__m512 e=_ZGVeN16v_expf(_mm512_sub_ps(zero,b));wr(y+m*F+f,_mm512_div_ps(a,_mm512_add_ps(e,one)));}}}
static inline float inner(const bf*q,const bf*k){__m512 sum=_mm512_setzero_ps();for(int i=0;i<96;i+=32)sum=_mm512_dpbf16_ps(sum,(__m512bh)_mm512_loadu_si512(q+i),(__m512bh)_mm512_loadu_si512(k+i));return _mm512_reduce_add_ps(sum);}
static void normrot(const bf*z,bf*y,const bf*w,const bf*c,const bf*s){bf u[96];rms(z,w,u,2.44140625e-10f,1,96,1);for(int j=0;j<96;j+=16){__m512 v=f16(u+(j<48?j+48:j-48));if(j<48)v=_mm512_sub_ps(_mm512_setzero_ps(),v);wr(y+j,_mm512_add_ps(roundbf(_mm512_mul_ps(f16(u+j),f16(c+j))),roundbf(_mm512_mul_ps(v,f16(s+j)))));}}
static void attention(const bf*qkv,bf*y,int M,const bf*qw,const bf*kw,const bf*cs,const bf*sn,bf*tmp){
 const int D=768,HD=96;
 for(int h=0;h<8;h++){
  bf*q=tmp,*k=q+M*HD,*v=k+M*HD;for(int m=0;m<M;m++){
   const bf*row=qkv+m*3*D+h*HD;normrot(row,q+m*HD,qw,cs+m*HD,sn+m*HD);
   normrot(row+D,k+m*HD,kw,cs+m*HD,sn+m*HD);memcpy(v+m*HD,row+2*D,HD*2);}
  for(int t=0;t<M;t++){
   int cap=(M+15)&~15;float score[cap];float max=-1e38f;const bf*qr=q+t*HD;
   for(int s=0;s<M;s++){score[s]=inner(qr,k+s*HD)*.10206207261596575f;max=fmaxf(max,score[s]);}
   for(int s=M;s<cap;s++)score[s]=-1e38f;
   __m512 den=_mm512_setzero_ps(),mx=_mm512_set1_ps(max);for(int s=0;s<cap;s+=16){__m512 z=_ZGVeN16v_expf(_mm512_sub_ps(_mm512_loadu_ps(score+s),mx));_mm512_storeu_ps(score+s,z);den=_mm512_add_ps(den,z);}
   float inv=1.f/_mm512_reduce_add_ps(den);__m512 vals[6]={0};
   for(int s=0;s<M;s++){__m512 p=_mm512_set1_ps(score[s]*inv);for(int j=0;j<6;j++)vals[j]=_mm512_fmadd_ps(p,f16(v+s*HD+j*16),vals[j]);}
   for(int j=0;j<6;j++)wr(y+(t*8+h)*HD+j*16,vals[j]);}
 }}
static void depth(const bf*x,bf*y,const bf*w,const bf*b,int M){int H=768;for(int m=0;m<M;m++)for(int h=0;h<H;h+=16){
 __m512 v=f16(b+h);for(int j=0;j<9;j++){int k=m+j-4;if((unsigned)k<(unsigned)M)v=_mm512_fmadd_ps(f16(x+k*H+h),f16(w+j*H+h),v);}
 v=roundbf(v);wr(y+m*H+h,_mm512_div_ps(v,_mm512_add_ps(_mm512_set1_ps(1),_ZGVeN16v_expf(_mm512_sub_ps(_mm512_setzero_ps(),v)))));}}
#define A(N,T) (T*)calloc((size_t)(N),sizeof(T))
int nano_encoder(bf*x,int M,const ELayer*ls,const bf*outnorm,const bf*c,const bf*s,double*tim){
 if(M<1||M>1024)return -1;
 const int H=768,F=2304;size_t sz=(size_t)M*H;bf*z=A(sz,bf),*a=A(sz,bf),*mu=A(M*2*F,bf),*prod=A(M*F,bf),*scratch=A(3*M*96,bf);uint8_t*q=A((M+15)*F,uint8_t);float*rs=A(M+16,float);
 if(!z||!a||!mu||!prod||!scratch||!q||!rs)return -2;
 for(int i=0;i<24;i++){const ELayer*l=ls+i;double t=omp_get_wtime();
  rms(x,l->norm[0],z,2.44140625e-10f,M,H,1);linear(&l->g1,z,mu,M,q,rs);gates(mu,prod,M,F,1);linear(&l->d1,prod,z,M,q,rs);residual(x,z,sz,.5f);tim[0]+=omp_get_wtime()-t;t=omp_get_wtime();
  rms(x,l->norm[1],z,2.44140625e-10f,M,H,1);linear(&l->qkv,z,mu,M,q,rs);attention(mu,a,M,l->norm[4],l->norm[5],c,s,scratch);linear(&l->o,a,z,M,q,rs);residual(x,z,sz,1.f);tim[1]+=omp_get_wtime()-t;t=omp_get_wtime();
  rms(x,l->norm[2],z,2.44140625e-10f,M,H,1);linear(&l->p1,z,mu,M,q,rs);gates(mu,a,M,H,0);depth(a,z,l->dww,l->dwb,M);linear(&l->p2,z,a,M,q,rs);residual(x,a,sz,1.f);tim[2]+=omp_get_wtime()-t;t=omp_get_wtime();
  rms(x,l->norm[3],z,2.44140625e-10f,M,H,1);linear(&l->g2,z,mu,M,q,rs);gates(mu,prod,M,F,1);linear(&l->d2,prod,z,M,q,rs);residual(x,z,sz,.5f);tim[3]+=omp_get_wtime()-t;
 }rms(x,outnorm,z,2.44140625e-10f,M,H,1);memcpy(x,z,sz*2);free(z);free(a);free(mu);free(prod);free(scratch);free(q);free(rs);return 0;
}
