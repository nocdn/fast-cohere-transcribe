"""One native call per batch; no dynamic Torch cache allocs, Python per layer or per token."""
import ctypes as C,torch,time
from torch import nn
from native import VNNI
vp=C.c_void_p;i=C.c_int
class Lin(C.Structure):_fields_=[('w',vp),('corr',vp),('sc',vp),('bi',vp),('n',i),('k',i)]
class Layer(C.Structure):_fields_=[(x,Lin)for x in ('qkv','so','cq','co','gu','down')]+[('nl',vp*6),('ck',vp),('cv',vp)]
class Model(C.Structure):_fields_=[('emb',vp),('norm',vp),('out',Lin)]+[(x,i) for x in ['d','h','kv','hd','f','v','l']]+[('eps',C.c_float)]
dll=C.CDLL('tools/full_decode.so')
dll.nano_decode.argtypes=[C.POINTER(Model),C.POINTER(Layer),vp,i,vp,vp,vp,i,i,i,i,vp,vp,i];dll.nano_decode.restype=i
def addr(v):return None if v is None else v.data_ptr()
def aslin(z):return Lin(addr(z.w),addr(z.corr),addr(z.sc),addr(z.bias),z.N,z.K)
def pack(m):
 dec=m.model.decoder;c=dec.config; layers=[]
 # Fuse already-packed q/k/v along the output dimension; weights remain bit-identical.
 for p in dec.layers:
  att=p.self_attn;cross=p.encoder_attn;ws=(att.q_proj,att.k_proj,att.v_proj)
  class F:pass
  q=F();q.w=torch.cat([x.w for x in ws]);q.corr=torch.cat([x.corr for x in ws]);q.sc=torch.cat([x.sc for x in ws]);q.bias=None;q.K=ws[0].K;q.N=sum(w.N for w in ws)
  p._direct_qkv=q
  layers.append(Layer(*map(aslin,(q,att.o_proj,cross.q_proj,cross.o_proj,p.mlp.gu,p.mlp.down_proj)),
     (vp*6)(*(addr(y.weight)for y in [p.input_layernorm,p.post_attention_layernorm,p.final_layernorm,att.q_norm,att.k_norm,cross.q_norm])),None,None))
 desc=Model(addr(dec.embed_tokens.weight),addr(dec.norm.weight),aslin(m.proj_out),c.hidden_size,c.num_attention_heads,c.num_key_value_heads,c.head_dim,c.intermediate_size,c.vocab_size,len(layers),c.rms_norm_eps)
 m._direct_params=(desc,(Layer*len(layers))(*layers))
def decode(m,enc,valid,prompt):
 if not hasattr(m,'_direct_params'):pack(m)
 desc,ls=m._direct_params;dec=m.model.decoder;B,T,D=enc.shape;cap=512;ref=[]
 for i,l in enumerate(dec.layers):
  ca=l.encoder_attn;shape=(B,T,-1,desc.hd)
  k=ca.k_norm(ca.k_proj(enc).view(shape)).transpose(1,2).contiguous();v=ca.v_proj(enc).view(shape).transpose(1,2).contiguous();ls[i].ck=addr(k);ls[i].cv=addr(v);ref.extend([k,v])
 co,si=dec.rotary_emb(enc,torch.arange(cap).view(1,-1));lens=valid.sum(dim=-1).int().contiguous();p=prompt.contiguous();ids=torch.full((B,cap),2,dtype=torch.int64);tim=(C.c_double*6)()
 n=dll.nano_decode(C.byref(desc),ls,addr(lens),T,addr(co),addr(si),addr(p),B,p.shape[1],cap,torch.get_num_threads(),addr(ids),C.cast(tim,vp),0);assert n>0
 print('C decoder stages',*[round(t,3)for t in tim],flush=True);return ids[:,:n]
