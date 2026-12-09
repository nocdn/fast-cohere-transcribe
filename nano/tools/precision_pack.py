from pathlib import Path as P
import os,torch
from safetensors.torch import load_file,save_file
torch.set_num_threads(3);s=load_file('models/nano/model.safetensors')
# Fixed projection subset from the benchmark calibration, not newly calibrated on input.
outlier_keys = [(12,2),(13,1),(15,1),(19,1),(19,2),(20,1),(20,2),(21,1),(21,2),(22,1),(22,2),(23,1),(23,2)]
o={}
def small(k,l):
 w=torch.cat([s[n+'.weight'].to(torch.bfloat16)for n in l]);N,K=w.shape;o[k]=w.view(N//16,16,K//2,2).permute(0,2,1,3).contiguous()
d='transf_decoder._decoder.'
small('vocab',[d+'embedding.token_embedding'])
for i in range(4):
 pre=d+f'layers.{i}.';k=f'd{i}.'
 for den,names in [('qkv',['self_attention.'+x+'_proj'for x in 'qkv']),('so',['self_attention.o_proj']),('cq',['cross_attention.q_proj']),('co',['cross_attention.o_proj']),('gu',['ffn.gate_proj','ffn.up_proj']),('down',['ffn.down_proj'])]:small(k+den,[pre+n for n in names])
for i,ff in outlier_keys:
 key=f'e{i}.down{ff}';o[key]=s[f'encoder.layers.{i}.feed_forward{ff}.down_proj.weight'].contiguous().to(torch.bfloat16)
save_file(o,'models/hq.new',metadata={'format':'Nano precision overlay v1'});os.replace('models/hq.new','models/hq.safetensors');print(len(o),P('models/hq.safetensors').stat().st_size)
