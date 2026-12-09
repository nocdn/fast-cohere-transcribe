"""Native acoustic block wrapper. Single-thread per stream, one call for all 24 blocks."""
import ctypes as C,torch
from types import SimpleNamespace as Box
vp=C.c_void_p;i=C.c_int;addr=lambda x:x.data_ptr()if x is not None else None
class Mat(C.Structure):_fields_=[(k,vp)for k in ['w','corr','sc','bi']]+[(k,i)for k in ['n','k','mr']]+[('mm',vp)]
class ELayer(C.Structure):_fields_=[(k,Mat)for k in ['g1','d1','qkv','o','p1','p2','g2','d2']]+[('norm',vp*6),('dww',vp),('dwb',vp)]
L=C.CDLL('tools/full_encode.so');L.nano_encoder.argtypes=[vp,i,C.POINTER(ELayer),vp,vp,vp,vp];L.nano_encoder.restype=i
def prepare(m):
 a=(ELayer*24)()
 for j in range(24):
  p=f'e{j}.';mats=[]
  for k in ('gu1','down1','qkv','o','pw1','pw2','gu2','down2'):
   v=m.hand[p+k];mats.append(Mat(addr(v.w),addr(v.correct),addr(v.scale),addr(v.bias),v.N,v.K,v.mr,C.cast(v.c,vp)))
  n=(vp*6)(*(addr(m.t[p+k])for k in ('norm_feed_forward1','norm_self_att','norm_conv','norm_feed_forward2','self_attn.q_norm','self_attn.k_norm')))
  dw=m.t[p+'dw.w'].squeeze(1).T.contiguous();m.t[p+'c-dw']=dw
  a[j]=ELayer(*mats,n,addr(dw),addr(m.t[p+'dw.b']))
 return a
def run(m,f):
 x=m.subsample(f).contiguous();c,s=m.trig(x.shape[1],96);tim=(C.c_double*4)();r=L.nano_encoder(addr(x),x.shape[1],m.encdesc,addr(m.t['outnorm']),addr(c),addr(s),C.cast(tim,vp));assert r==0;return x[0]
