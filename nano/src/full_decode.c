/* Batched autoregressive decoder for original Nano: AVX512/BF16 attention, static K/V,
   one full-utterance C call, packed per-row W8A8 projections, BF16 residuals.
   Cross K/V already computed once with the same checkpoint. No layers skipped. */
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <stdlib.h>
typedef uint16_t bf;
extern void project(const bf*,const int8_t*,const int32_t*,const float*,const float*,bf*,int,int,int,int);
extern void rms(const bf*,const bf*,bf*,float,int,int,int);
typedef struct {const int8_t*w;const int32_t*co;const float*sc;const float*bi;int n,k;} Lin;
typedef struct {Lin qkv,so,cq,co,gu,down;const bf *nl[6];const bf*crossk,*crossv;} Layer;
typedef struct {const bf*emb,*norm;Lin output;int dim,heads,kv,hd,ff,vocab,depth;float eps;} Model;
static float fv(bf b){uint32_t u=(uint32_t)b<<16;float f;memcpy(&f,&u,4);return f;}
static bf bv(float f){uint32_t u;memcpy(&u,&f,4);return (u+0x7FFF+((u>>16)&1))>>16;}
static inline __m512 load16(const bf*v){return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)v)),16));}
static inline void store16(bf*v,__m512 x){_mm256_storeu_si256((__m256i*)v,(__m256i)_mm512_cvtneps_pbh(x));}
static float dot(const bf*x,const bf*y,int d){__m512 acc=_mm512_setzero_ps();for(int i=0;i<d;i+=32)acc=_mm512_dpbf16_ps(acc,(__m512bh)_mm512_loadu_si512(x+i),(__m512bh)_mm512_loadu_si512(y+i));return _mm512_reduce_add_ps(acc);}
static void lin(const Lin*l,const bf*x,bf*y,int b,int nt){project(x,l->w,l->co,l->sc,l->bi,y,b,l->n,l->k,nt);}
static void realproject(const Lin*l,const bf*x,bf*y,int B,int nt) {
 const int N=l->n,K=l->k;const bf*w=(const bf*)l->w;
 #pragma omp parallel for num_threads(nt) schedule(static)
 for(int block=0;block<N/16;block++){
  const bf*wb=w+(size_t)block*16*K;
  for(int b=0;b<B;b+=4){__m512 acc[4]={_mm512_setzero_ps(),_mm512_setzero_ps(),_mm512_setzero_ps(),_mm512_setzero_ps()};int n=B-b<4?B-b:4;
   for(int k=0;k<K;k+=2){__m512bh wp=(__m512bh)_mm512_loadu_si512(wb+16*k);
    for(int u=0;u<n;u++){uint32_t xx;memcpy(&xx,x+(b+u)*K+k,4);acc[u]=_mm512_dpbf16_ps(acc[u],(__m512bh)_mm512_set1_epi32(xx),wp);}}
   for(int u=0;u<n;u++)store16(y+(b+u)*N+16*block,acc[u]);
 } } }
static void projectx(const Lin*l,const bf*x,bf*y,int b,int nt){if(l->sc)lin(l,x,y,b,nt);else realproject(l,x,y,b,nt);}
static inline void add(bf*x,const bf*r,int sz){for(int i=0;i<sz;i+=16)store16(x+i,_mm512_add_ps(load16(x+i),load16(r+i)));}
static void norm(const bf*a,bf*b,const bf*w,int d,float eps){
 __m512 av=_mm512_setzero_ps();for(int k=0;k<d;k+=16){__m512 v=load16(a+k);av=_mm512_fmadd_ps(v,v,av);}
 __m512 sc=_mm512_set1_ps(1.f/sqrtf(_mm512_reduce_add_ps(av)/d+eps));
 for(int k=0;k<d;k+=16){__m512 v=_mm512_mul_ps(load16(a+k),sc);__m256i q=(__m256i)_mm512_cvtneps_pbh(v);v=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(q),16));store16(b+k,_mm512_mul_ps(v,load16(w+k)));}
}
static void normrot(const bf*in,bf*out,const bf*w,int d,const bf*c,const bf*s,float eps){
 bf v[d];norm(in,v,w,d,eps);for(int k=0;k<d;k++){int k2=k>=d/2?k-d/2:k+d/2;float r=fv(v[k2])*(k>=d/2?1:-1);out[k]=bv(fv(bv(fv(v[k])*fv(c[k])))+fv(bv(r*fv(s[k]))));}}
static void attend(const bf*q,const bf*k,const bf*v,int n,int hd,int step,bf*out){
 float logits[n];float mx=-1e38f,den=0;float sc=1.f/sqrtf(hd);
 for(int j=0;j<n;j++){float a=dot(q,k+j*step,hd)*sc;logits[j]=a;mx=fmaxf(mx,a);}
 for(int j=0;j<n;j++){logits[j]=expf(logits[j]-mx);den+=logits[j];}
 __m512 av[16];for(int u=0;u<hd/16;u++)av[u]=_mm512_setzero_ps();
 for(int j=0;j<n;j++){__m512 p=_mm512_set1_ps(logits[j]/den);const bf*vj=v+j*step;for(int k0=0;k0<hd;k0+=16){int u=k0/16;av[u]=_mm512_fmadd_ps(p,load16(vj+k0),av[u]);}}
 for(int u=0;u<hd/16;u++)store16(out+u*16,av[u]);
}
#define ALLOC(count,T) (T*)calloc((size_t)(count),sizeof(T))
int nano_decode(const Model*m,const Layer*L,const int*lens,int T,const bf*cos,const bf*sin,const int64_t*prompt,int B,int prefix,int cap,int nt,int64_t*ids,double*tim,int rerank){
 const int D=m->dim,H=m->heads,J=m->kv,Dh=m->hd,F=m->ff,V=m->vocab,LD=m->depth,KW=J*Dh;
 if(D!=H*Dh||H%J||Dh%32||Dh>256||T>4096||cap>1024||nt<1||B<1||B>128)return -1;
 bf* x=ALLOC(B*D,bf),*z=ALLOC(B*D,bf),*a=ALLOC(B*D,bf),*b=ALLOC(B*D,bf),*qkv=ALLOC(B*(D+2*KW),bf),*gu=ALLOC(B*2*F,bf),*prod=ALLOC(B*F,bf),*logits=ALLOC(B*V,bf);
 size_t ncache=(size_t)LD*B*J*cap*Dh;bf*ks=ALLOC(ncache,bf),*vs=ALLOC(ncache,bf);
 int*done=ALLOC(B,int);int len=prefix;double t0=omp_get_wtime();
 for(int bb=0;bb<B;bb++)memcpy(ids+bb*cap,prompt+bb*prefix,prefix*sizeof(*ids));
 for(int t=0;t<cap-1;t++){
  for(int bb=0;bb<B;bb++)memcpy(x+bb*D,m->emb+ids[bb*cap+t]*D,D*2);
  for(int ll=0;ll<LD;ll++){
   const Layer*l=L+ll;double st=omp_get_wtime();
   rms(x,l->nl[0],z,m->eps,B,D,nt);projectx(&l->qkv,z,qkv,B,nt);tim[0]+=omp_get_wtime()-st;st=omp_get_wtime();
   #pragma omp parallel for num_threads(nt) schedule(static)
   for(int j=0;j<B*J;j++){int bb=j/J,kj=j%J;size_t off=(((size_t)ll*B+bb)*J+kj)*cap*Dh;
    bf*row=qkv+bb*(D+2*KW);normrot(row+D+kj*Dh,ks+off+t*Dh,l->nl[4],Dh,cos+t*Dh,sin+t*Dh,m->eps);
    memcpy(vs+off+t*Dh,row+D+KW+kj*Dh,Dh*2);}
   #pragma omp parallel for num_threads(nt) schedule(static)
   for(int j=0;j<B*H;j++){int bb=j/H,h=j%H;size_t off=(((size_t)ll*B+bb)*J+h/(H/J))*cap*Dh;
    bf q[Dh];normrot(qkv+bb*(D+2*KW)+h*Dh,q,l->nl[3],Dh,cos+t*Dh,sin+t*Dh,m->eps);
    attend(q,ks+off,vs+off,t+1,Dh,Dh,a+j*Dh);}
   tim[1]+=omp_get_wtime()-st;st=omp_get_wtime();projectx(&l->so,a,b,B,nt);add(x,b,B*D);
   rms(x,l->nl[1],z,m->eps,B,D,nt);projectx(&l->cq,z,b,B,nt);tim[0]+=omp_get_wtime()-st;st=omp_get_wtime();
   #pragma omp parallel for num_threads(nt) schedule(static)
   for(int j=0;j<B*H;j++){int bb=j/H,h=j%H;bf q[Dh];norm(b+j*Dh,q,l->nl[5],Dh,m->eps);
    size_t off=((size_t)bb*H+h)*T*Dh;attend(q,l->crossk+off,l->crossv+off,lens[bb],Dh,Dh,a+j*Dh);}
   tim[2]+=omp_get_wtime()-st;st=omp_get_wtime();projectx(&l->co,a,b,B,nt);add(x,b,B*D);
   rms(x,l->nl[2],z,m->eps,B,D,nt);projectx(&l->gu,z,gu,B,nt);tim[0]+=omp_get_wtime()-st;st=omp_get_wtime();
   #pragma omp parallel for num_threads(nt) schedule(static)
   for(int bb=0;bb<B;bb++){for(int k=0;k<F;k++){float g=fv(gu[bb*2*F+k]);prod[bb*F+k]=bv(fv(bv(g/(1.f+expf(-g))))*fv(gu[bb*2*F+F+k]));}}
   tim[3]+=omp_get_wtime()-st;st=omp_get_wtime();projectx(&l->down,prod,b,B,nt);add(x,b,B*D);tim[0]+=omp_get_wtime()-st;
  }
  if(t<prefix-1)continue;
  double st=omp_get_wtime();rms(x,m->norm,z,m->eps,B,D,nt);projectx(&m->output,z,logits,B,nt);int live=0;
  for(int bb=0;bb<B;bb++){int top=0;if(!done[bb]){float mx=-1e38f;if(rerank==0){for(int v=0;v<V;v++){float f=fv(logits[bb*V+v]);if(f>mx){mx=f;top=v;}}}else{
    int ix[8]={0};float sh[8]={-1e38f,-1e38f,-1e38f,-1e38f,-1e38f,-1e38f,-1e38f,-1e38f};
    for(int v=0;v<V;v++){float f=fv(logits[bb*V+v]);if(f<=sh[7])continue;int j=7;while(j>0&&f>sh[j-1]){sh[j]=sh[j-1];ix[j]=ix[j-1];j--;}sh[j]=f;ix[j]=v;}
    for(int j=0;j<8;j++){int v=ix[j];float score=fv(bv(dot(z+bb*D,m->emb+(size_t)v*D,D)));if(score>mx||(score==mx&&v<top)){mx=score;top=v;}}
   }}else top=2;
   ids[bb*cap+t+1]=top;if(top==3)done[bb]=1;if(!done[bb])live++;}
  tim[4]+=omp_get_wtime()-st;len=t+2;if(!live)break;
 }
 tim[5]+=omp_get_wtime()-t0;free(ks);free(vs);free(done);free(x);free(z);free(a);free(b);free(qkv);free(gu);free(prod);free(logits);return len;
}
