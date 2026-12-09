import json,torch,time,statistics,random,sys
from mdense import Dense
from rows import call_quant,epi
from safetensors.torch import load_file
torch.set_num_threads(int(sys.argv[1]));torch.set_num_interop_threads(1);t=load_file('models/lite.safetensors');rng=random.Random(3);torch.manual_seed(22);best={}
for d in ('e0.gu1','e0.down1','e0.qkv','e0.o','e0.pw1','sub','d0.ckv'):
 w,s,b=t[d+'.w'],t[d+'.s'],t.get(d+'.b');N,K=w.shape;x=torch.randn(403,K,dtype=torch.bfloat16);pw=torch.ops.onednn.qlinear_prepack(w,None);z=torch.zeros(N,dtype=torch.int32)
 def ref(x):
  q,rat=call_quant(x);v=torch.ops.onednn.qlinear_pointwise(q,1.,128,pw,s,z,None,1.,0,torch.float32,'none',[],'none');return epi(v,rat,b)
 dic={'onednn':ref};ans=ref(x)
 for name in ['4x64','3x64','8x32','4x96','6x64','6x32','6x48','4x48','3x96','8x16','12x32']:
  if N%int(name.split('x')[1]):continue
  cand=Dense(w,s,b,name);out=cand(x);err=float((out.float()-ans.float()).norm()/ans.float().norm());assert err<.0005,(d,name,err);dic[name]=cand
 timings={n:[]for n in dic};names=list(dic)
 for rep in range(4):
  rng.shuffle(names)
  for name in names:
   g=time.perf_counter();dic[name](x);timings[name].append(1000*(time.perf_counter()-g))
 p50={n:round(statistics.median(v),4) for n,v in timings.items()};top=min(p50,key=p50.get)
 best[f'{K}x{N}']=top if p50[top]<p50['onednn']*.95 else 'onednn'
 print(d,K,N,sorted(p50.items(),key=lambda v:v[1])[:5],'ref',p50['onednn'],flush=True)
from pathlib import Path
d = Path('results'); d.mkdir(exist_ok=True)
(d / ('densepolicy'+sys.argv[1]+'.json')).write_text(json.dumps(best,indent=2)+'\n')
