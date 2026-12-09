from pathlib import Path
import ctypes,torch
from torch import nn
from rows import call_quant
L=ctypes.CDLL(str(Path(__file__).resolve().parent/'dense_vnni.so'))
class Dense(nn.Module):
 def __init__(self,lin,mr=6,cols=64):
  super().__init__();wf=lin.weight.detach().float();scale=(wf.abs().amax(-1)/127).clamp(min=1e-12)
  w=(wf/scale[:,None]).round().clamp(-127,127).to(torch.int8);self.N,self.K=w.shape;assert self.N%cols==0 and self.K%16==0
  self.w=w.view(self.N//cols,cols,self.K//4,4).permute(0,2,1,3).contiguous();self.scale=scale;self.correct=(w.sum(-1,dtype=torch.int32)*-128).contiguous();self.mr=mr
  self.bias=lin.bias.detach().float().contiguous()if lin.bias is not None else None;self.c=getattr(L,f'dense{mr}x{cols}');self.c.argtypes=[ctypes.c_void_p]*7+[ctypes.c_int]*4;self.c.restype=None
 def forward(self,x):
  s=x.shape;flat=x.reshape(-1,self.K).contiguous();M=len(flat);assert flat.dtype==torch.bfloat16
  q,rat=call_quant(flat);pad=(-M)%self.mr
  if pad:q=torch.nn.functional.pad(q,(0,0,0,pad),value=128)
  y=flat.new_empty((M,self.N))
  self.c(q.data_ptr(),self.w.data_ptr(),self.correct.data_ptr(),rat.data_ptr(),self.scale.data_ptr(),self.bias.data_ptr()if self.bias is not None else None,y.data_ptr(),M,self.N,self.K,torch.get_num_threads())
  return y.view(*s[:-1],self.N)
