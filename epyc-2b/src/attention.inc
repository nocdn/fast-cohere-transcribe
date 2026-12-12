static inline __attribute__((always_inline)) void eatt_6(const float*X,int ldx,const float*W,int ldw,float*Y,int ldy,int K,int N) {
    for(int i=0;i<N;i+=16){
        __mmask16 mask=i+16<=N?0xffff:(1u<<(N-i))-1;
    __m512 a00=_mm512_setzero_ps();
    __m512 a10=_mm512_setzero_ps();
    __m512 a20=_mm512_setzero_ps();
    __m512 a30=_mm512_setzero_ps();
    __m512 a40=_mm512_setzero_ps();
    __m512 a50=_mm512_setzero_ps();
    __m512 a01=_mm512_setzero_ps();
    __m512 a11=_mm512_setzero_ps();
    __m512 a21=_mm512_setzero_ps();
    __m512 a31=_mm512_setzero_ps();
    __m512 a41=_mm512_setzero_ps();
    __m512 a51=_mm512_setzero_ps();
    __m512 a02=_mm512_setzero_ps();
    __m512 a12=_mm512_setzero_ps();
    __m512 a22=_mm512_setzero_ps();
    __m512 a32=_mm512_setzero_ps();
    __m512 a42=_mm512_setzero_ps();
    __m512 a52=_mm512_setzero_ps();
    __m512 a03=_mm512_setzero_ps();
    __m512 a13=_mm512_setzero_ps();
    __m512 a23=_mm512_setzero_ps();
    __m512 a33=_mm512_setzero_ps();
    __m512 a43=_mm512_setzero_ps();
    __m512 a53=_mm512_setzero_ps();
    int k=0;
    for(;k+4<=K;k+=4){
        __m512 b0=_mm512_maskz_loadu_ps(mask,W+(size_t)(k+0)*ldw+i);
        a00=_mm512_fmadd_ps(_mm512_set1_ps(X[0*ldx+k+0]),b0,a00);
        a10=_mm512_fmadd_ps(_mm512_set1_ps(X[1*ldx+k+0]),b0,a10);
        a20=_mm512_fmadd_ps(_mm512_set1_ps(X[2*ldx+k+0]),b0,a20);
        a30=_mm512_fmadd_ps(_mm512_set1_ps(X[3*ldx+k+0]),b0,a30);
        a40=_mm512_fmadd_ps(_mm512_set1_ps(X[4*ldx+k+0]),b0,a40);
        a50=_mm512_fmadd_ps(_mm512_set1_ps(X[5*ldx+k+0]),b0,a50);
        __m512 b1=_mm512_maskz_loadu_ps(mask,W+(size_t)(k+1)*ldw+i);
        a01=_mm512_fmadd_ps(_mm512_set1_ps(X[0*ldx+k+1]),b1,a01);
        a11=_mm512_fmadd_ps(_mm512_set1_ps(X[1*ldx+k+1]),b1,a11);
        a21=_mm512_fmadd_ps(_mm512_set1_ps(X[2*ldx+k+1]),b1,a21);
        a31=_mm512_fmadd_ps(_mm512_set1_ps(X[3*ldx+k+1]),b1,a31);
        a41=_mm512_fmadd_ps(_mm512_set1_ps(X[4*ldx+k+1]),b1,a41);
        a51=_mm512_fmadd_ps(_mm512_set1_ps(X[5*ldx+k+1]),b1,a51);
        __m512 b2=_mm512_maskz_loadu_ps(mask,W+(size_t)(k+2)*ldw+i);
        a02=_mm512_fmadd_ps(_mm512_set1_ps(X[0*ldx+k+2]),b2,a02);
        a12=_mm512_fmadd_ps(_mm512_set1_ps(X[1*ldx+k+2]),b2,a12);
        a22=_mm512_fmadd_ps(_mm512_set1_ps(X[2*ldx+k+2]),b2,a22);
        a32=_mm512_fmadd_ps(_mm512_set1_ps(X[3*ldx+k+2]),b2,a32);
        a42=_mm512_fmadd_ps(_mm512_set1_ps(X[4*ldx+k+2]),b2,a42);
        a52=_mm512_fmadd_ps(_mm512_set1_ps(X[5*ldx+k+2]),b2,a52);
        __m512 b3=_mm512_maskz_loadu_ps(mask,W+(size_t)(k+3)*ldw+i);
        a03=_mm512_fmadd_ps(_mm512_set1_ps(X[0*ldx+k+3]),b3,a03);
        a13=_mm512_fmadd_ps(_mm512_set1_ps(X[1*ldx+k+3]),b3,a13);
        a23=_mm512_fmadd_ps(_mm512_set1_ps(X[2*ldx+k+3]),b3,a23);
        a33=_mm512_fmadd_ps(_mm512_set1_ps(X[3*ldx+k+3]),b3,a33);
        a43=_mm512_fmadd_ps(_mm512_set1_ps(X[4*ldx+k+3]),b3,a43);
        a53=_mm512_fmadd_ps(_mm512_set1_ps(X[5*ldx+k+3]),b3,a53);
    }
    if(k+0<K){
        __m512 b=_mm512_maskz_loadu_ps(mask,W+(size_t)(k+0)*ldw+i);
        a00=_mm512_fmadd_ps(_mm512_set1_ps(X[0*ldx+k+0]),b,a00);
        a10=_mm512_fmadd_ps(_mm512_set1_ps(X[1*ldx+k+0]),b,a10);
        a20=_mm512_fmadd_ps(_mm512_set1_ps(X[2*ldx+k+0]),b,a20);
        a30=_mm512_fmadd_ps(_mm512_set1_ps(X[3*ldx+k+0]),b,a30);
        a40=_mm512_fmadd_ps(_mm512_set1_ps(X[4*ldx+k+0]),b,a40);
        a50=_mm512_fmadd_ps(_mm512_set1_ps(X[5*ldx+k+0]),b,a50);
    }
    if(k+1<K){
        __m512 b=_mm512_maskz_loadu_ps(mask,W+(size_t)(k+1)*ldw+i);
        a01=_mm512_fmadd_ps(_mm512_set1_ps(X[0*ldx+k+1]),b,a01);
        a11=_mm512_fmadd_ps(_mm512_set1_ps(X[1*ldx+k+1]),b,a11);
        a21=_mm512_fmadd_ps(_mm512_set1_ps(X[2*ldx+k+1]),b,a21);
        a31=_mm512_fmadd_ps(_mm512_set1_ps(X[3*ldx+k+1]),b,a31);
        a41=_mm512_fmadd_ps(_mm512_set1_ps(X[4*ldx+k+1]),b,a41);
        a51=_mm512_fmadd_ps(_mm512_set1_ps(X[5*ldx+k+1]),b,a51);
    }
    if(k+2<K){
        __m512 b=_mm512_maskz_loadu_ps(mask,W+(size_t)(k+2)*ldw+i);
        a02=_mm512_fmadd_ps(_mm512_set1_ps(X[0*ldx+k+2]),b,a02);
        a12=_mm512_fmadd_ps(_mm512_set1_ps(X[1*ldx+k+2]),b,a12);
        a22=_mm512_fmadd_ps(_mm512_set1_ps(X[2*ldx+k+2]),b,a22);
        a32=_mm512_fmadd_ps(_mm512_set1_ps(X[3*ldx+k+2]),b,a32);
        a42=_mm512_fmadd_ps(_mm512_set1_ps(X[4*ldx+k+2]),b,a42);
        a52=_mm512_fmadd_ps(_mm512_set1_ps(X[5*ldx+k+2]),b,a52);
    }
    _mm512_mask_storeu_ps(Y+0*ldy+i,mask,_mm512_add_ps(_mm512_add_ps(a00,a01),_mm512_add_ps(a02,a03)));
    _mm512_mask_storeu_ps(Y+1*ldy+i,mask,_mm512_add_ps(_mm512_add_ps(a10,a11),_mm512_add_ps(a12,a13)));
    _mm512_mask_storeu_ps(Y+2*ldy+i,mask,_mm512_add_ps(_mm512_add_ps(a20,a21),_mm512_add_ps(a22,a23)));
    _mm512_mask_storeu_ps(Y+3*ldy+i,mask,_mm512_add_ps(_mm512_add_ps(a30,a31),_mm512_add_ps(a32,a33)));
    _mm512_mask_storeu_ps(Y+4*ldy+i,mask,_mm512_add_ps(_mm512_add_ps(a40,a41),_mm512_add_ps(a42,a43)));
    _mm512_mask_storeu_ps(Y+5*ldy+i,mask,_mm512_add_ps(_mm512_add_ps(a50,a51),_mm512_add_ps(a52,a53)));
    }
}
static inline __attribute__((always_inline)) void eatt_1(const float*X,int ldx,const float*W,int ldw,float*Y,int ldy,int K,int N) {
    for(int i=0;i<N;i+=16){
        __mmask16 mask=i+16<=N?0xffff:(1u<<(N-i))-1;
    __m512 a00=_mm512_setzero_ps();
    __m512 a01=_mm512_setzero_ps();
    __m512 a02=_mm512_setzero_ps();
    __m512 a03=_mm512_setzero_ps();
    int k=0;
    for(;k+4<=K;k+=4){
        __m512 b0=_mm512_maskz_loadu_ps(mask,W+(size_t)(k+0)*ldw+i);
        a00=_mm512_fmadd_ps(_mm512_set1_ps(X[0*ldx+k+0]),b0,a00);
        __m512 b1=_mm512_maskz_loadu_ps(mask,W+(size_t)(k+1)*ldw+i);
        a01=_mm512_fmadd_ps(_mm512_set1_ps(X[0*ldx+k+1]),b1,a01);
        __m512 b2=_mm512_maskz_loadu_ps(mask,W+(size_t)(k+2)*ldw+i);
        a02=_mm512_fmadd_ps(_mm512_set1_ps(X[0*ldx+k+2]),b2,a02);
        __m512 b3=_mm512_maskz_loadu_ps(mask,W+(size_t)(k+3)*ldw+i);
        a03=_mm512_fmadd_ps(_mm512_set1_ps(X[0*ldx+k+3]),b3,a03);
    }
    if(k+0<K){
        __m512 b=_mm512_maskz_loadu_ps(mask,W+(size_t)(k+0)*ldw+i);
        a00=_mm512_fmadd_ps(_mm512_set1_ps(X[0*ldx+k+0]),b,a00);
    }
    if(k+1<K){
        __m512 b=_mm512_maskz_loadu_ps(mask,W+(size_t)(k+1)*ldw+i);
        a01=_mm512_fmadd_ps(_mm512_set1_ps(X[0*ldx+k+1]),b,a01);
    }
    if(k+2<K){
        __m512 b=_mm512_maskz_loadu_ps(mask,W+(size_t)(k+2)*ldw+i);
        a02=_mm512_fmadd_ps(_mm512_set1_ps(X[0*ldx+k+2]),b,a02);
    }
    _mm512_mask_storeu_ps(Y+0*ldy+i,mask,_mm512_add_ps(_mm512_add_ps(a00,a01),_mm512_add_ps(a02,a03)));
    }
}
static void asgemm(const float*X,int ldx,const float*W,int ldw,float*Y,int ldy,int M,int K,int N){
   int m=0;
   for(;m+6<=M;m+=6)eatt_6(X+(size_t)m*ldx,ldx,W,ldw,Y+(size_t)m*ldy,ldy,K,N);
   for(;m+1<=M;m+=1)eatt_1(X+(size_t)m*ldx,ldx,W,ldw,Y+(size_t)m*ldy,ldy,K,N);
}
