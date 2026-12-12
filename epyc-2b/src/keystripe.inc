/* Reorganise the long-lived cross-attention K by 16 adjacent positions once.
   Same four non-contracted accumulators as dot_f32, one position per lane.
   Tail positions keep the original row-major representation. */
static void keystripe(stream_t *s,const cohere_model_t *c){
    float tile[16*128] __attribute__((aligned(64)));
    for(int h=0;h<c->L_dec*c->H_dec;h++){
        float *key=s->ck+(size_t)h*s->T*128;
        for(int t=0;t+16<=s->T;t+=16){
            float *block=key+t*128;
            for(int j=0;j<128;j++){
                for(int k=0;k<16;k++)tile[j*16+k]=block[k*128+j];
            }
            memcpy(block,tile,sizeof tile);
        }
    }
}
static void cross128(void *a,int hd){
    const datt_job_t *j=a;
    const int T=j->T;
    const float *qh=j->q+(size_t)hd*128;
    const float *keys=j->k+(size_t)hd*T*128;
    const float *vals=j->v+(size_t)hd*T*128;
    float *oh=j->out+(size_t)hd*128,*scores=j->scr;
    int t=0;
    __m512 vmax=_mm512_set1_ps(-1e30f);
    for(;t+16<=T;t+=16){
        __m512 a0=_mm512_setzero_ps(),a1=a0,a2=a0,a3=a0;
        const float *p=keys+t*128;
        for(int i=0;i<128;i+=4){
#define MDOT(k) a##k=_mm512_add_ps(a##k,_mm512_mul_ps(_mm512_set1_ps(qh[i+k]),_mm512_loadu_ps(p+16*(i+k))))
            MDOT(0);MDOT(1);MDOT(2);MDOT(3);
#undef MDOT
        }
        __m512 s=_mm512_add_ps(_mm512_add_ps(a0,a1),_mm512_add_ps(a2,a3));
        vmax=_mm512_max_ps(vmax,s);
        _mm512_storeu_ps(scores+t,s);
    }
    float mx=_mm512_reduce_max_ps(vmax);
    for(;t<T;t++){
        float s=dot_f32(qh,keys+t*128,128);
        scores[t]=s;if(s>mx)mx=s;
    }
    float inv=1.f/exp_row(scores,scores,T,mx);
    __m512 y[8]={0};
    for(int i=0;i<T;i++){
        __m512 w=_mm512_set1_ps(scores[i]*inv);
        #pragma GCC unroll 8
        for(int k=0;k<8;k++)y[k]=_mm512_add_ps(y[k],_mm512_mul_ps(w,_mm512_loadu_ps(vals+128*i+16*k)));
    }
    for(int k=0;k<8;k++)_mm512_storeu_ps(oh+k*16,y[k]);
}

