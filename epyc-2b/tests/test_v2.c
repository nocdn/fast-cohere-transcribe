/* Test the actual grouped decoder matmul and encoder attention, not just
 * the generic kernel table. Generated data, no checkpoint is required. */
#include "../src/model_matched.c"
extern const tstt_kernels tstt_kernels_vnni;
static uint32_t state0=0x92355a7b;
static uint32_t random32(void) {
    state0^=state0<<13;state0^=state0>>17;state0^=state0<<5;return state0;
}
static float random_f(void){return ((int)(random32()&65535)-32768)/4096.f;}
static int test_dec(int n,int k,int *checks) {
    const tstt_kernels *kt=&tstt_kernels_vnni;
    tstt_model m={.k=kt};
    int M=6;
    int8_t *w=aligned_alloc(64,n*k),*p=aligned_alloc(64,n*k);
    int32_t *sum=calloc(n,sizeof(int32_t));
    float *x=malloc(M*k*4),*ws=malloc(n*4),*r=malloc(M*n*4),*y=malloc(M*n*4);
    int8_t *qx=malloc(M*k); float xs[6];
    if(!w||!p||!x||!ws||!r||!y||!sum||!qx)return 1;
    for(int t=0;t<n;t++){
        ws[t]=(random32()%1000+1)*0.000001f;
        for(int i=0;i<k;i++){int8_t v=(int8_t)(random32()%255-127);w[t*k+i]=v;sum[t]+=v;}
    }
    for(int i=0;i<M*k;i++)x[i]=random_f();
    for(int t=0;t<n;t+=DBN)for(int j=0;j<DBN/16;j++)
        dpack16(p+(size_t)t*k+64*j,w+(size_t)(t+j*16)*k,k);
    mat_t raw={n,k,k,NULL,w,ws,NULL,sum},pack={n,k,k,NULL,p,ws,NULL,sum};
    for(int b=1;b<=6;b++){
        kt->quantize_rows_u8(x,b,k,qx,xs);
        kt->gemm_q8u(&raw,NULL,(const uint8_t*)qx,xs,b,r,0,n);
        decmulti(&m,&pack,x,b,1,&y,NULL);
        if(memcmp(y,r,b*n*4)){fprintf(stderr,"decoder mismatch: batch %d N %d K %d\n",b,n,k);return 1;}
        (*checks)++;
    }
    free(w);free(p);free(x);free(ws);free(r);free(y);free(sum);free(qx);return 0;
}
static int test_att(int rows,int k,int n,int *checks){
    int pad=(k+3)&~3;
    float *x=calloc(rows*pad,4),*a=malloc(k*n*4),*b=calloc(n*pad,4);
    float *r=malloc(rows*n*4),*y=malloc(rows*n*4);
    if(!x||!a||!b||!r||!y)return 1;
    for(int i=0;i<rows;i++)for(int j=0;j<k;j++)x[i*pad+j]=random_f();
    for(int t=0;t<k;t++)for(int i=0;i<n;i++)a[t*n+i]=b[i*pad+t]=random_f();
    mat_t w={n,pad,0,b,NULL,NULL,NULL,NULL};
    tstt_kernels_vnni.gemm_f32(&w,NULL,x,rows,r,0,n);
    asgemm(x,pad,a,n,y,n,rows,k,n);
    if(memcmp(y,r,rows*n*4)){fprintf(stderr,"attention mismatch: M %d K %d N %d\n",rows,k,n);return 1;}
    (*checks)++;
    for(int t=0;t<rows;t++){
        float *in=x+t*pad;float mx=in[0];for(int i=1;i<k;i++)if(in[i]>mx)mx=in[i];
        float *p=a,*q=b;
        softmax_row_fexp(in,p,k);
        float sum=0.f;for(int i=0;i<k;i++){q[i]=tstt_fexp(in[i]-mx);sum+=q[i];}
        float inv=1.f/sum;for(int i=0;i<k;i++)q[i]*=inv;
        if(memcmp(p,q,k*4)){fprintf(stderr,"softmax mismatch: K %d\n",k);return 1;}
        (*checks)++;
    }
    free(x);free(a);free(b);free(y);free(r);return 0;
}
static int test_cross(int *checks){
    const int d=128,h=2,dd=d*h;
    for(int t=1;t<=438;t+=7){
        cohere_model_t c={.H_dec=h,.L_dec=1};
        float *k=malloc(4*dd*t),*v=malloc(4*dd*t),*q=malloc(4*dd);
        float *a=malloc(4*dd),*b=malloc(4*dd),*tmp=malloc(4*t);
        if(!k||!v||!q||!a||!b||!tmp)return 1;
        for(int i=0;i<t*dd;i++){k[i]=random_f();v[i]=random_f();}
        for(int i=0;i<dd;i++)q[i]=random_f()*0.01f;
        datt_job_t job={q,k,v,a,tmp,t,d,t,1};
        for(int j=0;j<h;j++)dec_attn_head(&job,j,0);
        job.out=b;
        stream_t stream={.ck=k,.T=t};
        keystripe(&stream,&c);
        for(int j=0;j<h;j++)cross128(&job,j);
        if(memcmp(a,b,4*dd)){fprintf(stderr,"cross-attention mismatch: %d frames\n",t); return 1;}
        (*checks)++;
        free(k);free(v);free(q);free(a);free(b);free(tmp);
    }
    return 0;
}
#include "../src/quant.inc"
static int test_normquant(int *checks){
    int shapes[]={64,128,256,512,1024,1280,2048,3072,3840};
    for(int j=0;j<9;j++){
        int K=shapes[j],M=39;
        float *x=calloc(K*M,4),*g=malloc(K*4),*y=malloc(K*M*4),*y2=malloc(K*M*4);
        int8_t *q=malloc(M*K),*q2=malloc(M*K);
        float s[39],s2[39];
        if(!x||!g||!y||!y2||!q||!q2)return 1;
        for(int i=0;i<K;i++)g[i]=random_f();
        for(int i=K;i<M*K;i++)x[i]=random_f();
        for(int m=1;m<=M;m++){
            tstt_kernels_vnni.quantize_rows_u8(x,m,K,q,s);
            quant_avx512(x,m,K,q2,s2);
            if(memcmp(q,q2,m*K)||memcmp(s,s2,m*4)){fprintf(stderr,"unsigned quantizer mismatch: %d x %d\n",m,K);return 1;}
            rmsjob_t r={x,g,y,K,1.e-5f};rmsnorm_rows(&r,0,m);
            for(int i=0;i<m;i++)rmsnorm_vec(x+i*K,K,g,1.e-5f,y2+i*K);
            if(memcmp(y,y2,m*K*4)){fprintf(stderr,"normalization mismatch: %d x %d\n",m,K);return 1;}
            *checks+=2;
        }
        free(x);free(g);free(y);free(y2);free(q);free(q2);
    }
    return 0;
}
int main(void){
    int n=0;
    if(test_normquant(&n)||test_cross(&n))return 1;
    int shape[][2]={{512,1024},{1024,1024},{3072,1024},{1024,3072},{16384,1024}};
    for(int j=0;j<5;j++)if(test_dec(shape[j][0],shape[j][1],&n))return 1;
    for(int t=373;t<=438;t+=2)for(int r=1;r<=32;r+=5)
        if(test_att(r,160,t,&n)||test_att(r,t,160,&n))return 1;
    printf("%d extra normalization / quantization / decoder / attention / softmax checks passed\n",n);
    return 0;
}

