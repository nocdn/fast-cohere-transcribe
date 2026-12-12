/* Work sharing on wide GEMMs. Jobs publish only immutable inputs and
   disjoint output-column ranges. All borrowers leave before stack reuse. */
#include <pthread.h>
#include <stdatomic.h>
typedef struct offer {
    const mat_t*w; const float*bias; const uint8_t*X; const float*xs;
    int M; float *Y; int next,end,inflight;
    void (*fn)(void*,int);void *arg; int factor;
} offer;
static _Thread_local int share_factor=1;
void epy_bias(int factor){share_factor=factor;}
static pthread_mutex_t mux=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t work_cv=PTHREAD_COND_INITIALIZER;
static pthread_cond_t done_cv=PTHREAD_COND_INITIALIZER;
static offer *slots[12];
static int live=0,strip=64;
static _Atomic int helpers=0;
void epy_start(int n,int width){live=n;strip=width;}
static offer *choose(void){
    offer *sel=NULL;
    int64_t best=0;
    for(int i=0;i<12;i++){
        offer *r=slots[i];
        if(!r||r->end-r->next<=(r->fn ? 1 : strip))continue;
        int64_t sz=(int64_t)(r->end-r->next)*r->factor*(r->fn ? 196608 : r->w->K);
        if(sz>best){sel=r;best=sz;}
    }
    return sel;
}
void epy_serve(int decrease){
    pthread_mutex_lock(&mux);
    live-=decrease;
    ++helpers;
    if(live==0)pthread_cond_broadcast(&work_cv);
    while(live>0){
        offer *r=choose();
        if(!r){pthread_cond_wait(&work_cv,&mux);continue;}
        int a=r->next;r->next+=r->fn ? 1 : strip;r->inflight++;
        pthread_mutex_unlock(&mux);
        if(r->fn) r->fn(r->arg,a);
        else packed_gemm(r->w,r->bias,r->X,r->xs,r->M,r->Y,a,a+strip);
        pthread_mutex_lock(&mux);
        if(!--r->inflight)pthread_cond_broadcast(&done_cv);
    }
    --helpers;
    pthread_mutex_unlock(&mux);
}
static void lend_gemm(const mat_t*w,const float*b,const uint8_t*x,const float*xs,int m,float*y,int n,int end){
    if(!atomic_load_explicit(&helpers,memory_order_relaxed)||m<32||end-n<256){
        packed_gemm(w,b,x,xs,m,y,n,end);return;
    }
    offer r={w,b,x,xs,m,y,n,end,0,NULL,NULL,share_factor};
    int idx=0;
    pthread_mutex_lock(&mux);
    while(idx<12&&slots[idx])idx++;
    if(idx==12){pthread_mutex_unlock(&mux);packed_gemm(w,b,x,xs,m,y,n,end);return;}
    slots[idx]=&r;
    pthread_cond_signal(&work_cv);
    while(r.end>r.next){
        int z=r.end;
        int a=(r.end-r.next)/2;a-=a%32;if(a<strip)a=strip;
        if(a>r.end-r.next)a=r.end-r.next;
        r.end-=a;
        pthread_mutex_unlock(&mux);
        packed_gemm(w,b,x,xs,m,y,z-a,z);
        pthread_mutex_lock(&mux);
    }
    slots[idx]=NULL;
    while(r.inflight)pthread_cond_wait(&done_cv,&mux);
    pthread_mutex_unlock(&mux);
}


void epy_heads(void (*fn)(void*,int), void *arg,int count) {
    if(!atomic_load_explicit(&helpers,memory_order_relaxed)){
        for(int i=0;i<count;i++)fn(arg,i);
        return;
    }
    offer r={.end=count,.fn=fn,.arg=arg,.factor=share_factor};
    int idx=0;
    pthread_mutex_lock(&mux);
    while(idx<12&&slots[idx])idx++;
    if(idx==12){
        pthread_mutex_unlock(&mux);
        for(int i=0;i<count;i++)fn(arg,i);
        return;
    }
    slots[idx]=&r;
    pthread_cond_signal(&work_cv);
    while(r.end>r.next){
        int j=--r.end;
        pthread_mutex_unlock(&mux);
        fn(arg,j);
        pthread_mutex_lock(&mux);
    }
    slots[idx]=NULL;
    while(r.inflight)pthread_cond_wait(&done_cv,&mux);
    pthread_mutex_unlock(&mux);
}

/* Lanes finishing a noticeably shorter share of the recording can lend
   bounded compute to remaining encoders before starting their own decoder.
   Stop at a 2ms gap in work; this is only for the end of an input. */
void epy_fill(int64_t budget) {
    if(budget<=0)return;
    pthread_mutex_lock(&mux);
    ++helpers;
    while(budget>0){
        offer *r=choose();
        if(!r){
            struct timespec until;
            clock_gettime(CLOCK_REALTIME,&until);
            until.tv_nsec+=2000000;
            if(until.tv_nsec>=1000000000L){until.tv_sec++;until.tv_nsec-=1000000000L;}
            if(pthread_cond_timedwait(&work_cv,&mux,&until))break;
            continue;
        }
        int a=r->next;
        r->next+=r->fn?1:strip;
        r->inflight++;
        budget-=r->fn ? 100000000LL : (int64_t)strip*r->w->K*r->M;
        pthread_mutex_unlock(&mux);
        if(r->fn)r->fn(r->arg,a);
        else packed_gemm(r->w,r->bias,r->X,r->xs,r->M,r->Y,a,a+strip);
        pthread_mutex_lock(&mux);
        if(!--r->inflight)pthread_cond_broadcast(&done_cv);
    }
    --helpers;
    pthread_mutex_unlock(&mux);
}

