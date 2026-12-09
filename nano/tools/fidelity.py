"""Restore true unquantized BF16 weights in any encoder half or projection family. All tensor values come from the original checkpoint."""
from pathlib import Path as P
from safetensors import safe_open
import torch
def elevate(modeldir,t,tag):
 desc={'qkv':['self_attn.linear_'+x for x in 'qkv'],'o':['self_attn.linear_out'],'pw1':['conv.pointwise_conv1'],'pw2':['conv.pointwise_conv2']}
 for a in ['1','2']:desc['gu'+a]=['feed_forward'+a+'.gate_proj','feed_forward'+a+'.up_proj'];desc['down'+a]=['feed_forward'+a+'.down_proj']
 with safe_open(str(P(modeldir)/'model.safetensors'),framework='pt') as h:
  for i in range(24):
   for k,ns in desc.items():
    if tag=='first' and i>=12 or tag=='last'and i<12 or tag=='down'and not k.startswith('down')or tag=='gate'and not k.startswith('gu')or tag=='conv'and not k.startswith('pw')or tag=='attn'and k not in ('qkv','o'):continue
    arr=[h.get_tensor(f'encoder.layers.{i}.'+n+'.weight').to(torch.bfloat16).squeeze(-1)for n in ns]
    t['high.'+f'e{i}.'+k]=torch.ops.mkldnn._reorder_linear_weight(torch.cat(arr) if len(arr)>1 else arr[0])
  if tag=='all':t['high.sub']=torch.ops.mkldnn._reorder_linear_weight(h.get_tensor('encoder.pre_encode.out.weight').to(torch.bfloat16))
