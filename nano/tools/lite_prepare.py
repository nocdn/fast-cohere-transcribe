"""Compile an mmap-safe CPU model cache directly from the genuine Nano BF16 safetensors.
Output is derived data, never a pickled executable or remote code. No fp8/pruning/hidden layers omitted.
"""
from pathlib import Path as P
import os,json,sys,torch,hashlib
from safetensors.torch import load_file,save_file
torch.set_num_threads(3)
root=P(__file__).resolve().parents[1]
def build(model,dst):
 model=P(model);dst=P(dst); f=model/'model.safetensors'
 correct='4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14'
 with f.open('rb') as src:
  if hashlib.file_digest(src,'sha256').hexdigest()!=correct: raise ValueError('wrong Nano checkpoint SHA-256')
 h=load_file(str(f));out={};fmt=[];bf=torch.bfloat16
 def take(n):return h[n].to(bf)
 def keep(name,x):out[name]=x.contiguous()
 def lin(d,stems,small=False,bias=False):
  if isinstance(stems,str):stems=[stems]
  w=torch.cat([take(s+'.weight').squeeze(-1) if h[s+'.weight'].ndim==3 else take(s+'.weight')for s in stems])
  fl=w.float();sc=(fl.abs().amax(-1)/127).clamp(min=1e-12);q=(fl/sc[:,None]).round().clamp(-127,127).to(torch.int8);N,K=q.shape
  if small:
   keep(d+'.corr',q.sum(-1,dtype=torch.int32)*-128);q=q.view(N//16,16,K//4,4).permute(0,2,1,3)
  keep(d+'.w',q);keep(d+'.s',sc)
  if bias:keep(d+'.b',torch.cat([take(s+'.bias').float()for s in stems]))
  fmt.append((d,'small'if small else'dense',N,K))
 for i in (0,2,3,5,6):
  for k in ('weight','bias'):keep(f'conv{i}.{k}',take(f'encoder.pre_encode.conv.{i}.{k}'))
 lin('sub','encoder.pre_encode.out',bias=True)
 for i in range(24):
  sk=f'encoder.layers.{i}.';dk=f'e{i}.'
  for k in ['norm_conv','norm_feed_forward1','norm_feed_forward2','norm_self_att','self_attn.q_norm','self_attn.k_norm']:keep(dk+k,take(sk+k+'.weight'))
  for idx in ('1','2'):
   k=sk+'feed_forward'+idx+'.'
   lin(dk+'gu'+idx,[k+'gate_proj',k+'up_proj'],bias=True);lin(dk+'down'+idx,k+'down_proj',bias=True)
  lin(dk+'qkv',[sk+'self_attn.linear_'+k for k in 'qkv']);lin(dk+'o',sk+'self_attn.linear_out',bias=True)
  lin(dk+'pw1',sk+'conv.pointwise_conv1',bias=True);lin(dk+'pw2',sk+'conv.pointwise_conv2',bias=True)
  # Match torch's fused eval BN, cast each intermediate as in its helper.
  p=sk+'conv.';bn=p+'batch_norm.';rsqrt=torch.rsqrt(take(bn+'running_var')+1e-5)
  keep(dk+'dw.w',take(p+'depthwise_conv.weight')*(take(bn+'weight')*rsqrt).reshape(-1,1,1))
  keep(dk+'dw.b',((take(p+'depthwise_conv.bias')-take(bn+'running_mean'))*rsqrt*take(bn+'weight')+take(bn+'bias')))
 keep('outnorm',take('encoder.final_norm.weight'));d='transf_decoder._decoder.'
 keep('bridge',take(d+'encoder_bridge.weight'));keep('emb',take(d+'embedding.token_embedding.weight'));keep('dnorm',take(d+'final_norm.weight'))
 lin('vocab',d+'embedding.token_embedding',True)
 for i in range(4):
  s=d+f'layers.{i}.';k=f'd{i}.'
  for key in ('self_norm','cross_norm','ffn_norm','self_attention.q_norm','self_attention.k_norm','cross_attention.q_norm','cross_attention.k_norm'):keep(k+key,take(s+key+'.weight'))
  lin(k+'qkv',[s+'self_attention.'+p+'_proj'for p in 'qkv'],True);lin(k+'so',s+'self_attention.o_proj',True)
  lin(k+'cq',s+'cross_attention.q_proj',True);lin(k+'ckv',[s+'cross_attention.k_proj',s+'cross_attention.v_proj'])
  lin(k+'co',s+'cross_attention.o_proj',True);lin(k+'gu',[s+'ffn.gate_proj',s+'ffn.up_proj'],True);lin(k+'down',s+'ffn.down_proj',True)
 from transformers import AutoProcessor
 p=AutoProcessor.from_pretrained(str(model),local_files_only=True)
 keep('filters',p.feature_extractor.mel_filters);prompts={}
 import numpy as np
 for lang in ('en','pl','ar','de','el','es','fr','it','ja','ko','nl','pt','vi','zh'):
  prompts[lang]=p.apply_transcription_request(np.zeros(3200,dtype=np.float32),language=lang,transcript_mode='verbatim')['decoder_input_ids'][0].tolist()
 sha=hashlib.sha256(P(__file__).read_bytes()).hexdigest()
 save_file(out,str(dst)+'.new',metadata={'format':'fast-nano-v1','weight_sha256':correct,'preparer_sha256':sha,'projs':json.dumps(fmt),'prompts':json.dumps(prompts)})
 os.replace(str(dst)+'.new',dst);print('packed',dst,len(out),dst.stat().st_size)
if __name__=='__main__':build(sys.argv[1],sys.argv[2])
