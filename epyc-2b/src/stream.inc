#include <pthread.h>
#include <time.h>
#define PIP_MAX (TSTT_MAX_SAMPLES/(30*16000)+2)
#define PIP_WIDTH 6
static int pip_width;
typedef struct {
    tstt_model *m;
    float *audio;
    chunk_span_t jobs[PIP_MAX];
    char *out[PIP_MAX];
    int ready,claimed,closed,failed,nread;
    pthread_mutex_t lock;
    pthread_cond_t cv;
} pip_t;
static inline double profile_now(void){
    struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+t.tv_nsec*1e-9;
}
static void *read_pcm(void *arg) {
    pip_t*p=arg;
    int n=p->nread,start=0,err=0;
    const int width=35*16000;
    while(1){
        int take=width+1-(n-start);
        if(n+take>TSTT_MAX_SAMPLES+1)take=TSTT_MAX_SAMPLES+1-n;
        size_t got=fread(p->audio+n,sizeof(float),take,stdin);
        if(ferror(stdin)||n+(int)got>TSTT_MAX_SAMPLES){err=1;break;}
        for(int i=0;i<(int)got;i++)if(!isfinite(p->audio[n+i])){err=1;break;}
        if(err)break;
        n+=got;
        if(start==n)break;
        int len=n-start;
        if(len>width){
            double best=INFINITY;
            for(int t=30*16000;t<width-1600;t+=1600){
                double e=0;
                for(int j=0;j<1600;j++){double a=p->audio[start+t+j];e+=a*a;}
                if(e<best){best=e;len=t;}
            }
        }
        pthread_mutex_lock(&p->lock);
        if(p->ready==PIP_MAX||p->failed){pthread_mutex_unlock(&p->lock);err=1;break;}
        p->jobs[p->ready++]=(chunk_span_t){start,len};
        pthread_cond_broadcast(&p->cv);
        pthread_mutex_unlock(&p->lock);
        start+=len;
        if(start==n)break;
    }
    pthread_mutex_lock(&p->lock);
    p->closed=1;p->failed|=err;p->nread=n;
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->lock);
    return NULL;
}
extern void epy_bias(int factor);
extern void epy_fill(int64_t budget);
extern void epy_start(int n,int width);
extern void epy_serve(int decrease);
static int grants;
static void consume_pcm(void*arg,int task,int th){
    pip_t*p=arg;
    const tstt_model *m=p->m;
    if(task>=grants){epy_serve(0);return;}
    tstt_state*st[PIP_WIDTH]={0};
    int ids[PIP_WIDTH]={0},count=0;
    stream_t parts[PIP_WIDTH]={0};
    int done=0,failed=0;
    double t0=profile_now(),tenc=0,tgen=0;
    int nclip=0,nframes=0,ngen=0,maxgen=0;
    while(!done){
        pthread_mutex_lock(&p->lock);
        while(!p->closed&&!p->failed&&p->claimed==p->ready)pthread_cond_wait(&p->cv,&p->lock);
        done=p->failed||p->claimed==p->ready;
        int idx=done?-1:p->claimed++;
        int normal_end=done&&!p->failed;
        /* If a partial final wave contains very few full-size windows, a
           couple of lanes should pull ahead soon enough to claim those.
           Derive the skew from only timing and duration, not audio content. */
        if(!done && p->closed && p->ready>grants){
            int full=p->ready-1+(p->jobs[p->ready-1].len>=16*16000);
            int extra=full%grants;
            const char *v=getenv("EPYC_BIAS");
            int f=v?atoi(v):4;
            if(f<1 || f>64)f=4;
            epy_bias(extra<=grants/2 && task<extra?f:1);
        }
        pthread_mutex_unlock(&p->lock);
        if(!done){
            chunk_span_t sp=p->jobs[idx];
            int b=count;
            if(!st[b]){
                st[b]=tstt_state_new(m);
                if(!st[b]){failed=1;break;}
                memcpy(st[b]->cohere_lang,m->def->cohere_lang,sizeof st[b]->cohere_lang);
                st[b]->cohere_clean=m->def->cohere_clean;
            }
            double q=profile_now();
            parts[b]=(stream_t){0};
            int ret=cohere_forward(m,st[b],p->audio+sp.start,sp.len,NULL,0,parts+b);
            if(ret<0){failed=1;break;}
            if(!parts[b].tokens){
                p->out[idx]=calloc(1,1);
                if(!p->out[idx]){failed=1;break;}
                continue;
            }
            ids[count++]=idx;
            nclip++;nframes+=parts[b].T;
            tenc+=profile_now()-q;
        }
        if(count&&(done||count==pip_width)){
            double q=profile_now();
            if(normal_end && p->ready<=grants*pip_width){
                const char *v=getenv("EPYC_FILL");
                double scale=v?atof(v):1.0;
                if(scale>0.0&&scale<=3.0){
                    int gap=p->nread/(1280*grants)-nframes;
                    epy_fill((int64_t)(gap*2000000000.0*scale));
                }
            }
            if(grouped_generate(m,st[0],parts,count)){failed=1;break;}
            for(int i=0;i<count;i++){
                int id=ids[i];
                ngen+=parts[i].n;
                if(maxgen<parts[i].n)maxgen=parts[i].n;
                size_t cap=(size_t)p->jobs[id].len/100+1024;
                char*buf=malloc(cap);
                if(!buf){failed=1;break;}
                cohere_decode_tokens(m,parts[i].tokens,parts[i].n,buf,cap);
                p->out[id]=buf;
            }
            if(failed)break;
            tgen+=profile_now()-q;
            count=0;
        }
    }
    if(failed){
        pthread_mutex_lock(&p->lock);p->failed=1;pthread_cond_broadcast(&p->cv);pthread_mutex_unlock(&p->lock);
    }
    if(getenv("EPYC_PROFILE"))
        fprintf(stderr,"lane %d clips %d T %d tok %d max %d enc %.3f dec %.3f total %.3f\n",th,nclip,nframes,ngen,maxgen,tenc,tgen,profile_now()-t0);
    for(int k=0;k<PIP_WIDTH;k++)if(st[k])tstt_state_free(st[k]);
    epy_serve(1);
}
int transcribe_f32le_stdin(tstt_model*m,char*out,size_t cap,int *length){
    pip_t p={.m=m,.lock=PTHREAD_MUTEX_INITIALIZER,.cv=PTHREAD_COND_INITIALIZER};
    if(!m->cohere||!out||!cap||m->def->nthreads>9)return -1;
    p.audio=malloc(sizeof(float)*(TSTT_MAX_SAMPLES+1ULL));
    if(!p.audio)return -1;
    p.nread=(int)fread(p.audio,sizeof(float),35*16000+1,stdin);
    if(p.nread<=35*16000){
        int r=(p.nread&& !ferror(stdin)) ? tstt_transcribe_state(m,m->def,p.audio,p.nread,out,cap) : -1;
        *length=p.nread;free(p.audio);
        pthread_mutex_destroy(&p.lock);pthread_cond_destroy(&p.cv);
        return r;
    }
    pthread_t reader;
    if(pthread_create(&reader,NULL,read_pcm,&p)){free(p.audio);return -1;}
    grants=m->def->nthreads;
    const char* g=getenv("EPYC_LANES");
    if(g&&atoi(g)>0&&atoi(g)<=grants)grants=atoi(g);else if(grants>=8)grants=7;
    const char* width=getenv("EPYC_STRIPE");
    int sw=width?atoi(width):32;
    if(sw<32||sw>256||sw%32)sw=64;
    const char* batch=getenv("EPYC_WIDTH");pip_width=batch?atoi(batch):6;
    if(pip_width<1||pip_width>PIP_WIDTH)pip_width=5;
    epy_start(grants,sw);
    if(prepare_decoder(m)){
        pthread_join(reader,NULL);
        pthread_mutex_destroy(&p.lock);pthread_cond_destroy(&p.cv);
        free(p.audio);return -1;
    }
    tstt_pool_run(m->def->ctx.pool,m->def->nthreads,consume_pcm,&p);
    pthread_join(reader,NULL);
    pthread_mutex_destroy(&p.lock);pthread_cond_destroy(&p.cv);
    *length=p.nread;
    size_t pos=0;
    int sep=-1;
    for(int j=0;j<p.ready;j++){
        char*s=p.out[j];
        if(!s)p.failed=1;
        else if(*s&&!p.failed){
            size_t len=strlen(s);
            if(sep<0)sep=!cohere_no_space_join(m->def,s);
            if(pos+len+2>cap)p.failed=1;
            else{
                if(pos&&sep)out[pos++]=' ';
                memcpy(out+pos,s,len);pos+=len;
            }
        }
        free(s);
    }
    out[pos]=0;
    free(p.audio);
    return p.failed||!p.nread?-1:(int)pos;
}

