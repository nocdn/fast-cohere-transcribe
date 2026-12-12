#include <immintrin.h>
/* Exact non-contracted Cephes exp as used by the model. Vectorise the
 * independent evaluations but keep summation in the original order. */
static inline __m512 exp16(__m512 x){
#define VSP(f) _mm512_set1_ps((f))
    x=_mm512_max_ps(x,VSP(-87.f));
    x=_mm512_min_ps(x,VSP(88.f));
    __m512i nn=_mm512_cvttps_epi32(_mm512_add_ps(
                    _mm512_mul_ps(x,VSP(1.44269504088896341f)),
                    _mm512_mask_blend_ps(_mm512_cmp_ps_mask(x,_mm512_setzero_ps(),_CMP_GE_OQ),VSP(-0.5f),VSP(0.5f))));
    __m512 n=_mm512_cvtepi32_ps(nn);
    __m512 r=_mm512_add_ps(_mm512_mul_ps(n,VSP(2.12194440e-4f)),_mm512_sub_ps(x,_mm512_mul_ps(n,VSP(0.693359375f))));
    __m512 p=VSP(1.9875691500E-4f);
#define POLY(C) p=_mm512_add_ps(_mm512_mul_ps(p,r),VSP(C))
    POLY(1.3981999507E-3f);POLY(8.3334519073E-3f);POLY(4.1665795894E-2f);
    POLY(1.6666665459E-1f);POLY(5.0000001201E-1f);
#undef POLY
    p=_mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(_mm512_mul_ps(p,r),r),r),VSP(1.f));
    return _mm512_mul_ps(p,_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(nn,_mm512_set1_epi32(127)),23)));
#undef VSP
}
static inline float exp_row(const float*s,float*a,int n,float mx){
    int j=0;
    for(;j+16<=n;j+=16)_mm512_storeu_ps(a+j,exp16(_mm512_sub_ps(_mm512_loadu_ps(s+j),_mm512_set1_ps(mx))));
    for(;j<n;j++)a[j]=tstt_fexp(s[j]-mx);
    float sum=0.f;
    for(int i=0;i<n;i++)sum+=a[i];
    return sum;
}
static inline void softmax_row_fexp(const float *s, float *a, int n) {
    __m512 mv=_mm512_set1_ps(s[0]);
    int q=0;
    for(;q+16<=n;q+=16)mv=_mm512_max_ps(mv,_mm512_loadu_ps(s+q));
    float mx=_mm512_reduce_max_ps(mv);
    for(;q<n;q++)if(s[q]>mx)mx=s[q];
    float inv=1.f/exp_row(s,a,n,mx);
    for(int i=0;i<n;i++)a[i]*=inv;
}

