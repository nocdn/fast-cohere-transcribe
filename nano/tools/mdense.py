from dense import Dense as D,L
import ctypes,torch
class Dense(D):
 def __init__(self,w,sc,bi,kernel):
  torch.nn.Module.__init__(self);self.N,self.K=w.shape;self.mr,cols=map(int,kernel.split('x'))
  self.w=w.view(self.N//cols,cols,self.K//4,4).permute(0,2,1,3).contiguous();self.scale=sc;self.correct=w.sum(-1,dtype=torch.int32)*-128;self.bias=bi;self.c=getattr(L,'dense'+kernel)
  self.c.argtypes=[ctypes.c_void_p]*7+[ctypes.c_int]*4;self.c.restype=None
