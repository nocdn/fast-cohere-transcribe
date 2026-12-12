typedef struct {chunk_job_t j; int nsp,groups;} group_job_t;
static void group_worker(void*val,int task,int th){
 group_job_t *g=val;chunk_job_t*j=&g->j;
 int cnt=(g->nsp+g->groups-1-task)/g->groups;
 if(cnt<1||cnt>COHERE_NPROMPT)return;
 if(cnt==1){chunk_worker(j,task,th);return;}
 tstt_state *st[COHERE_NPROMPT]={j->states[th]};
 stream_t stream[COHERE_NPROMPT]={0};
 for(int i=0;i<cnt;i++){
    int id=task+i*g->groups;
    const chunk_span_t sp=j->spans[id];
    if(i){
       st[i]=tstt_state_new(j->m);if(!st[i])goto finish;
       memcpy(st[i]->cohere_lang,st[0]->cohere_lang,sizeof st[i]->cohere_lang);
       st[i]->cohere_clean=st[0]->cohere_clean;
    }
    if(cohere_forward(j->m,st[i],j->audio+sp.start,sp.len,NULL,0,&stream[i])<0||!stream[i].tokens)goto finish;
 }
 if(grouped_generate(j->m,st[0],stream,cnt))goto finish;
 for(int i=0;i<cnt;i++){
   int id=task+i*g->groups;
   const size_t cap=(size_t)j->spans[id].len/100+1024;
   char *buf=malloc(cap);if(!buf)goto finish;
   cohere_decode_tokens(j->m,stream[i].tokens,stream[i].n,buf,cap);j->texts[id]=buf;
 }
 finish:
 for(int i=1;i<cnt;i++)if(st[i])tstt_state_free(st[i]);
}
