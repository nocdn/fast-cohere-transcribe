/* Multiple independent clips share the decoder's integer matrix reads; each
 * retains its own position, EOS, cross-attention and autoregressive KV. */
typedef struct {
    float *ck,*cv,*sk,*sv,*cs,*sn,*dx,*dh,*tmp,*dq,*dk,*dv,*att,*mg,*mu,*scr;
    int *tokens,T,n,cur;
} stream_t;
#include "keystripe.inc"
static int grouped_generate(const tstt_model *m, tstt_state *st, stream_t *streams, int count) {
 const cohere_model_t *c=m->cohere;
 const int d=c->d_dec, h=c->H_dec, kh=c->H_kv_dec, dk=c->dk_dec, kd=kh*dk, half=dk/2, f=c->dff_dec;
 const int mx=c->max_length, V=c->V;
 stream_t *live[COHERE_NPROMPT];int B=0;
 for(int i=0;i<count;i++)if(streams[i].cur!=c->eos_id)live[B++]=&streams[i];
 if(dk==128)for(int i=0;i<B;i++)keystripe(live[i],c);
 stream_t *p=streams;
 float *x=p->dx,*y=p->dh,*q=p->dq,*k=p->dk,*v=p->dv,*tmp=p->tmp,*att=p->att,*g=p->mg,*u=p->mu;
 float *logits=malloc((size_t)count*V*sizeof(float));
 if(!logits)return -1;
 const float *b[3]={NULL,NULL,NULL};
 for(int pos=COHERE_NPROMPT;B&&pos<mx;pos++){
   const float *cs=p->cs+pos*half,*sn=p->sn+pos*half;
   for(int i=0;i<B;i++)cohere_embed_row(&c->d_emb,live[i]->cur,x+i*d);
   for(int li=0;li<c->L_dec;li++){
      const cohere_dec_layer_t *dl=&c->dec[li];
      for(int i=0;i<B;i++)rmsnorm_vec(x+i*d,d,dl->s_ln,c->rms_eps_dec,y+i*d);
      const mat_t *W[3]={&dl->s_q,&dl->s_k,&dl->s_v};
      float *Y[3]={q,k,v};
      if(c->dec_panels)decmulti(m,c->dec_panels+9*li,y,B,3,Y,NULL);else if(tstt_gemm_multi(&st->ctx,3,W,b,y,B,Y))goto error;
      for(int i=0;i<B;i++){
        stream_t *a=live[i];
        for(int hd=0;hd<h;hd++){
          float *qh=q+i*d+hd*dk;
          rmsnorm_vec(qh,dk,dl->s_qn,c->rms_eps_dec,qh);
          rope_apply(qh,half,cs,sn);
        }
        float *sk=a->sk+(size_t)li*kd*mx,*sv=a->sv+(size_t)li*kd*mx;
        for(int hh=0;hh<kh;hh++){
          float *zz=sk+((size_t)hh*mx+pos)*dk;
          rmsnorm_vec(k+i*kd+hh*dk,dk,dl->s_kn,c->rms_eps_dec,zz);
          rope_apply(zz,half,cs,sn);
          memcpy(sv+((size_t)hh*mx+pos)*dk,v+i*kd+hh*dk,sizeof(float)*dk);
        }
        datt_job_t dj={q+i*d,sk,sv,att+i*d,a->scr,pos+1,dk,mx,h/kh};
        for(int hd=0;hd<h;hd++)dec_attn_head(&dj,hd,0);
      }
      if(c->dec_panels)decmulti(m,c->dec_panels+9*li+3,att,B,1,&tmp,x);else if(tstt_gemm_ex(&st->ctx,&dl->s_o,NULL,att,NULL,B,tmp,x))goto error;
      for(int i=0;i<B;i++)rmsnorm_vec(x+i*d,d,dl->x_ln,c->rms_eps_dec,y+i*d);
      if(c->dec_panels)decmulti(m,c->dec_panels+9*li+4,y,B,1,&q,NULL);else if(tstt_gemm(&st->ctx,&dl->x_q,NULL,y,B,q))goto error;
      for(int i=0;i<B;i++){
         stream_t *a=live[i];
         for(int hd=0;hd<h;hd++){
           float *qh=q+i*d+hd*dk;
           rmsnorm_vec(qh,dk,dl->x_qn,c->rms_eps_dec,qh);
         }
         size_t off=(size_t)li*a->T*d;
         datt_job_t dj={q+i*d,a->ck+off,a->cv+off,att+i*d,a->scr,a->T,dk,a->T,1};
         for(int hd=0;hd<h;hd++){if(dk==128)cross128(&dj,hd);else dec_attn_head(&dj,hd,0);}
      }
      if(c->dec_panels)decmulti(m,c->dec_panels+9*li+5,att,B,1,&tmp,x);else if(tstt_gemm_ex(&st->ctx,&dl->x_o,NULL,att,NULL,B,tmp,x))goto error;
      for(int i=0;i<B;i++)rmsnorm_vec(x+i*d,d,dl->m_ln,c->rms_eps_dec,y+i*d);
      const mat_t *U[2]={&dl->m_gate,&dl->m_up};float *Z[2]={g,u};
      if(c->dec_panels)decmulti(m,c->dec_panels+9*li+6,y,B,2,Z,NULL);else if(tstt_gemm_multi(&st->ctx,2,U,b,y,B,Z))goto error;
      m->k->silu(g,B*f);
      for(int i=0;i<B*f;i++)g[i]*=u[i];
      if(c->dec_panels)decmulti(m,c->dec_panels+9*li+8,g,B,1,&tmp,x);else if(tstt_gemm_ex(&st->ctx,&dl->m_down,NULL,g,NULL,B,tmp,x))goto error;
   }
   for(int i=0;i<B;i++)rmsnorm_vec(x+i*d,d,c->d_final_ln,c->rms_eps_dec,y+i*d);
      if(c->dec_panels)decmulti(m,c->dec_panels+9*c->L_dec,y,B,1,&logits,NULL);else if(tstt_gemm(&st->ctx,&c->d_emb,NULL,y,B,logits))goto error;
   int next=0;
   for(int i=0;i<B;i++){
     stream_t *a=live[i];float *row=logits+i*V;
     int best=0;
     for(int j=1;j<V;j++)if(row[j]>row[best])best=j;
     if(best==c->eos_id)continue;
     int *tok=a->tokens;
     if(a->n<mx)tok[a->n++]=best;
     if(a->n>=24){
        int r=1;for(;r<24;r++)if(tok[a->n-1-r]!=best)break;
        if(r==24){a->n-=23;continue;}
     }
     if(a->n>=32){
        int r=0;for(;r<28;r++)if(tok[a->n-1-r]!=tok[a->n-5-r])break;
        if(r==28){a->n-=28;continue;}
     }
     a->cur=best;live[next++]=a;
   }
   B=next;
 }
 free(logits);return 0;
 error: free(logits);return -1;
}
