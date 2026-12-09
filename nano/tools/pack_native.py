"""Produce an alternative mmapable safe checkpoint with prepacked single-thread C acoustic encoder weights."""
from pathlib import Path as P
import os,sys,torch,json
from safetensors import safe_open
from safetensors.torch import save_file
torch.set_num_threads(3);src,policy,dst=sys.argv[1:];pol=json.loads(P(policy).read_text());out={}
with safe_open(src,framework='pt')as f:
 meta=f.metadata();desc=json.loads(meta['projs']);out={n:f.get_tensor(n)for n in f.keys()};npol={}
 for name,kind,n,k in desc:
  if name.startswith('e')and kind=='dense':
   kernel=pol.get(f'{k}x{n}','onednn')
   if kernel=='onednn':kernel='4x64'
   mr,nr=map(int,kernel.split('x'));w=out[name+'.w'];out[name+'.corr']=(w.sum(-1,dtype=torch.int32)*-128).contiguous();out[name+'.w']=w.view(n//nr,nr,k//4,4).permute(0,2,1,3).contiguous();npol[name]=kernel
meta['native_policy']=json.dumps(npol);save_file(out,dst+'.new',metadata=meta);os.replace(dst+'.new',dst);print('packed native',len(npol),'acoustic matrices',P(dst).stat().st_size)
