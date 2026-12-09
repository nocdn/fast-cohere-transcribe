"""Original Nano through a lightweight CPU pipeline, with model, audio decode and dependencies overlapped."""
from pathlib import Path as P
import sys,os,json,time,subprocess,resource,argparse
st=time.monotonic()
ap=argparse.ArgumentParser();ap.add_argument('input');ap.add_argument('prefix');ap.add_argument('--model',default='models/nano');ap.add_argument('--weights',default='models/lite.safetensors');ap.add_argument('--lang',default='en');ap.add_argument('--threads',type=int,default=8);ap.add_argument('--batch',type=int,default=16);ap.add_argument('--srt',action='store_true');ap.add_argument('--json',action='store_true');ap.add_argument('--engine',default='lite');ap.add_argument('--output-log',default='');ap.add_argument('--sort',action='store_true');ap.add_argument('--no-emit',action='store_true');ap.add_argument('--dynamic',action='store_true');ap.add_argument('--densemode',default='onednn');ap.add_argument('--encbatch',type=int,default=1);ap.add_argument('--encworkers',type=int,default=1);ap.add_argument('--prepack-size',type=int,default=0);ap.add_argument('--profile-ops',action='store_true');ap.add_argument('--rerank',action='store_true');ap.add_argument('--stream',action='store_true');ap.add_argument('--exact-front',action='store_true');ap.add_argument('--encprec',choices=['w8','all','first','last','down','gate','conv','attn'],default='w8');ap.add_argument('--precision',choices=['w8','dfull','dattn','dff','head','esafe','mixed'],default='w8');args=ap.parse_args()
from concurrent.futures import ThreadPoolExecutor
stream=None
if args.stream:
 from stream_pcm import start
 stream=start(args.input)
io=ThreadPoolExecutor(1);audio=None if args.stream else io.submit(subprocess.check_output,['ffmpeg','-nostdin','-loglevel','error','-i',args.input,'-map','0:a:0','-ac','1','-ar','16000','-f','f32le','-'])
import torch,numpy as np,ctypes as C
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from direct import Lin,Layer,Model,dll,addr,vp
from rows import call_quant,epi,L
from segments import spans,fmt
torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
class Lite:
 def __init__(self):
  self.t=t={};self.dense={};self.small={};self.hand={}
  with safe_open(args.weights,framework='pt')as blob:
   meta=blob.metadata();assert meta['format']=='fast-nano-v1'and meta['weight_sha256']=='4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14';self.prompts=json.loads(meta['prompts'])
   for k in blob.keys():t[k]=blob.get_tensor(k)
   pol=json.loads(meta.get('native_policy','{}'))
   if pol and args.engine!='c24':raise ValueError('native-prepacked cache requires c24')
   for d,kind,n,k in json.loads(meta['projs']):
    w,sc,bi=t[d+'.w'],t[d+'.s'],t.get(d+'.b')
    if d in pol:
     from types import SimpleNamespace as Box
     from mdense import L as dl
     ker=pol[d];mr,nr=map(int,ker.split('x'));fun=getattr(dl,'dense'+ker)
     self.hand[d]=Box(w=w,correct=t[d+'.corr'],scale=sc,bias=bi,N=n,K=k,mr=mr,c=fun)
    elif kind=='dense':self.dense[d]=(torch.ops.onednn.qlinear_prepack(w,[args.prepack_size,k] if args.prepack_size else None),sc,torch.zeros(n,dtype=torch.int32),bi)
    else:self.small[d]=Lin(addr(w),addr(t[d+'.corr']),addr(sc),addr(bi),n,k)
  for i in (0,2,3,5,6):t[f'conv{i}.weight']=t[f'conv{i}.weight'].to(memory_format=torch.channels_last)
  if args.densemode!='onednn':
   from mdense import Dense
   pol=json.loads(P(args.densemode).read_text())
   for name,(ow,sc,z,bi) in self.dense.items():
    w=t[name+'.w'];n,k=w.shape;which=pol.get(f'{k}x{n}','onednn')
    if which!='onednn':self.hand[name]=Dense(w,sc,bi,which)
  if args.precision not in ('w8',):
   with safe_open(str(P(args.weights).with_name('hq.safetensors')),framework='pt')as f:
    for name in f.keys():
     if name in self.small and (args.precision=='dfull' or (args.precision=='head' and name=='vocab') or (args.precision in ('dattn','mixed') and name.rsplit('.',1)[-1]in ('qkv','cq','co','so'))or(args.precision=='dff' and name.rsplit('.',1)[-1]in ('gu','down'))):
      w=f.get_tensor(name);t['high.'+name]=w
      l=self.small[name];self.small[name]=Lin(addr(w),None,None,None,l.n,l.k)
     if name.startswith('e') and args.precision in ('mixed','esafe') and name in self.dense:
      w=f.get_tensor(name);t['high.'+name]=torch.ops.mkldnn._reorder_linear_weight(w)
  if args.engine=='c24':
   from cencode import prepare
   self.encdesc=prepare(self)
  if args.encprec!='w8':
   from fidelity import elevate
   elevate(args.model,t,args.encprec)
  self.ls=(Layer*4)()
  for i in range(4):
   p=f'd{i}.';self.ls[i]=Layer(*(self.small[p+k] for k in ('qkv','so','cq','co','gu','down')),(vp*6)(*(addr(t[p+k])for k in ('self_norm','cross_norm','ffn_norm','self_attention.q_norm','self_attention.k_norm','cross_attention.q_norm'))),None,None)
  self.m=Model(addr(t['emb']),addr(t['dnorm']),self.small['vocab'],1024,8,4,128,3072,16384,4,2.44140625e-10)
  self.tok=Tokenizer.from_file(str(P(args.model)/'tokenizer.json'))
  self.caches={}
 def lin(self,n,x):
  w,sc,z,bi=self.dense[n];shape=x.shape;xf=x.reshape(-1,shape[-1]).contiguous()
  if 'high.'+n in self.t:
   bi16=bi.to(torch.bfloat16) if bi is not None else None
   return torch.ops.mkldnn._linear_pointwise(xf,self.t['high.'+n],bi16,'none',[],None).view(*shape[:-1],-1)
  if n in self.hand:return self.hand[n](x)
  q,s=call_quant(xf)
  v=torch.ops.onednn.qlinear_pointwise(q,1.,128,w,sc,z,None,1.,0,torch.float32,'none',[],'none')
  return epi(v,s,bi).view(*shape[:-1],-1)
 def norm(self,x,key):
  z=x.contiguous();o=torch.empty_like(z);h=x.shape[-1];L.rms(addr(z),addr(self.t[key]),addr(o),2.44140625e-10,z.numel()//h,h,torch.get_num_threads());return o
 def trig(self,n,d):
  if (n,d)not in self.caches:
   u=(torch.arange(n,dtype=torch.float32)[:,None]*(1./10000.**(torch.arange(0,d,2,dtype=torch.float32)/d))[None,:]).repeat(1,2)
   self.caches[n,d]=(u.cos().to(torch.bfloat16).contiguous(),u.sin().to(torch.bfloat16).contiguous())
  return self.caches[n,d]
 def front(self,a):
  t=self.t;ll=len(a);
  if ll<320:raise ValueError('audio shorter than two valid 10 ms analysis frames')
  x=torch.from_numpy(a.copy());g=torch.Generator().manual_seed(ll);x+=.00001*torch.randn(ll,generator=g)
  x[1:]=x[1:]-.97*x[:-1];fs=torch.stft(x,512,160,400,torch.hann_window(400,periodic=False),return_complex=True,pad_mode='constant').abs().square()
  f=(t['filters']@fs+2**-24).log().T[:ll//160];mu=f.sum(0)/len(f) if args.exact_front else f.mean(0);std=((f-mu).square().sum(0)/(len(f)-1)).sqrt() if args.exact_front else f.std(0);f=(f-mu)/(std+1e-5);return f.to(torch.bfloat16).contiguous()
 def subsample(self,feats):
  t=self.t;x=feats[None,None]
  for i in (0,2,3,5,6):
   x=F.conv2d(x,t[f'conv{i}.weight'],t[f'conv{i}.bias'],1 if i in (3,6) else 2,0 if i in (3,6)else 1,groups=256 if i in (2,5)else 1)
   if i in (0,3,6):x=F.silu(x)
  return self.lin('sub',x.transpose(1,2).reshape(1,x.shape[2],-1))
 def encode(self,frames):
  if args.engine=='c24':
   from cencode import run
   return [run(self,f) for f in frames]
  t=self.t;hs=[self.subsample(f) for f in frames];lens=[x.shape[1] for x in hs];n=len(hs);x=hs[0] if n==1 else torch.cat(hs,1)
  length=x.shape[1];cs=[self.trig(nn,96)for nn in lens]
  c=(torch.cat([v[0]for v in cs]) if n>1 else cs[0][0])[None,None]
  s=(torch.cat([v[1]for v in cs]) if n>1 else cs[0][1])[None,None]
  for i in range(24):
   p=f'e{i}.'
   def ff(x,ii):
    z=self.norm(x,p+'norm_feed_forward'+ii);g,u=self.lin(p+'gu'+ii,z).chunk(2,-1);return self.lin(p+'down'+ii,F.silu(g)*u)
   x=x+.5*ff(x,'1')
   a=self.norm(x,p+'norm_self_att')
   q,k,v=self.lin(p+'qkv',a).view(1,length,3,8,96).unbind(2)
   def rotate(z):return z*c+torch.cat((-z[...,48:],z[...,:48]),-1)*s
   q=rotate(self.norm(q,p+'self_attn.q_norm').transpose(1,2));k=rotate(self.norm(k,p+'self_attn.k_norm').transpose(1,2))
   v=v.transpose(1,2)
   if n==1:att=F.scaled_dot_product_attention(q,k,v)
   else:att=torch.cat([F.scaled_dot_product_attention(qq,kk,vv)for qq,kk,vv in zip(q.split(lens,2),k.split(lens,2),v.split(lens,2))],dim=2)
   att=att.transpose(1,2).reshape(1,length,768)
   x=x+self.lin(p+'o',att);a=self.norm(x,p+'norm_conv');a=F.glu(self.lin(p+'pw1',a),dim=-1)
   dw=lambda y:F.conv1d(y.transpose(1,2),t[p+'dw.w'],t[p+'dw.b'],padding=4,groups=768).transpose(1,2)
   a=dw(a) if n==1 else torch.cat([dw(y) for y in a.split(lens,1)],dim=1)
   x=x+self.lin(p+'pw2',F.silu(a));x=x+.5*ff(x,'2')
  return self.norm(x,'outnorm')[0].split(lens,0)
 def decode(self,encs,prompt):
  lens=torch.tensor([len(x)for x in encs],dtype=torch.int32)
  enc=F.linear(torch.nn.utils.rnn.pad_sequence(encs,batch_first=True),self.t['bridge']);B,T,D=enc.shape;ls=self.ls;refs=[]
  for i,l in enumerate(ls):
   p=f'd{i}.';k,v=self.lin(p+'ckv',enc).view(B,T,2,8,128).unbind(2)
   k=self.norm(k,p+'cross_attention.k_norm').transpose(1,2).contiguous();v=v.transpose(1,2).contiguous()
   ls[i].ck,ls[i].cv=addr(k),addr(v);refs.extend([k,v])
  cap=512;co,si=self.trig(cap,128);ids=torch.full((B,cap),2,dtype=torch.int64);ppt=torch.tensor([prompt]*B,dtype=torch.int64);tim=(C.c_double*6)()
  n=dll.nano_decode(C.byref(self.m),ls,addr(lens),T,addr(co),addr(si),addr(ppt),B,len(prompt),cap,args.threads,addr(ids),C.cast(tim,vp),int(args.rerank));assert n>0
  print('decoder stages',*[round(q,3)for q in tim],flush=True)
  return self.tok.decode_batch(ids[:,:n].tolist(),skip_special_tokens=True)
@torch.inference_mode()
def main():
 m=Lite();rt=time.monotonic();txt={};elapsed=[0.,0.,0.]
 def task(js):
  with torch.inference_mode():
   t=time.monotonic();frames=[m.front(raw)for raw in js];v=time.monotonic();ans=m.encode(frames);return list(ans),v-t,time.monotonic()-v
 def dec(encs,ii):
  t=time.monotonic();tr=m.decode(encs,m.prompts[args.lang]);elapsed[2]+=time.monotonic()-t
  for i,s in zip(ii,tr):txt[i]=s.strip()
 if args.stream:
  from collections import deque
  assert not args.sort, "stream keeps chronological chunks"
  parts=[];encs=[];js=[];active=deque();ix=0
  # Bounded queue: stream decode + fbank + encoder overlap, while decoded states retain true global order.
  torch.set_num_threads(max(1,args.threads//args.encworkers))
  def collect():
   hs,ft,et=active.popleft().result();encs.extend(hs);elapsed[0]+=ft;elapsed[1]+=et
  with ThreadPoolExecutor(args.encworkers)as pool:
   for aa,bb,buf in stream:
    parts.append((aa,bb));js.append(buf)
    if len(js)==args.encbatch:
     active.append(pool.submit(task,js));js=[]
    if len(active)>=args.encworkers*2:collect()
    if len(parts)-ix>=args.batch and not js:
     while active:collect()
     torch.set_num_threads(args.threads);dec(encs,range(ix,ix+len(encs)));ix+=len(encs);encs=[]
     torch.set_num_threads(max(1,args.threads//args.encworkers))
   if js:active.append(pool.submit(task,js))
   while active:collect()
  torch.set_num_threads(args.threads)
  if encs:dec(encs,range(ix,ix+len(encs)))
 else:
  raw=np.frombuffer(audio.result(),dtype='<f4');parts=spans(raw);ii=list(range(len(parts)))
  if args.sort:ii.sort(key=lambda j:-(parts[j][1]-parts[j][0]))
  for i in range(0,len(ii),args.batch):
   batch=ii[i:i+args.batch];encs=[]
   groups=[[raw[parts[j][0]:parts[j][1]]for j in batch[k:k+args.encbatch]]for k in range(0,len(batch),args.encbatch)]
   if args.encworkers>1:
    torch.set_num_threads(max(1,args.threads//args.encworkers))
    with ThreadPoolExecutor(args.encworkers)as pool:rows=list(pool.map(task,groups))
    torch.set_num_threads(args.threads)
   else:rows=list(map(task,groups))
   for h,ft,et in rows:encs.extend(h);elapsed[0]+=ft;elapsed[1]+=et
   dec(encs,batch)
 tr=' '.join(txt[i]for i in range(len(parts))if txt[i]);assert tr.strip()
 out=args.prefix
 if not args.no_emit:
  P(out+'.txt').write_text(tr+'\n')
  seg=[{'start_ms':round(a/16),'end_ms':round(b/16),'text':txt[i]}for i,(a,b)in enumerate(parts)if txt[i]]
  if args.json:P(out+'.json').write_text(json.dumps(dict(model='CohereLabs/cohere-transcribe-2.0-nano',timing='model audio windows, not word alignment',language=args.lang,segments=seg,text=tr),ensure_ascii=False))
  if args.srt:P(out+'.srt').write_text('\n\n'.join(f"{i+1}\n{fmt(v['start_ms'])} --> {fmt(v['end_ms'])}\n{v['text']}"for i,v in enumerate(seg))+'\n')
 row=dict(tag=P(out).name,threads=args.threads,batch=args.batch,encbatch=args.encbatch,encworkers=args.encworkers,prepack_size=args.prepack_size,input=P(args.input).name,precision=args.precision,rerank=args.rerank,stream=args.stream,ready=rt-st,process_elapsed=time.monotonic()-st,feat=elapsed[0],enc=elapsed[1],dec=elapsed[2],peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,nchunks=len(parts));print(json.dumps(row),flush=True)
 if args.output_log:open(args.output_log,'a').write(json.dumps(row)+'\n')
main()
