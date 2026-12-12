"""Cache non-encoder weights and all Q8 scales; rebuild large matrices from local BF16 in parallel."""
import os,mmap,sys,ctypes as c,hashlib,json,struct,re,time,stat
from pathlib import Path as P
wd=P(__file__).resolve().parent
default=wd/'model'
model=P(os.environ.get('COHERE_2B_DIR',default))/'model.safetensors'
meta=wd/'cache.json'; side=wd/'cache.bin'
sha='b209e03665cf6bbe3451945778721e4a817636b5500727cae1a37786f4bb94e7'
size=2146686844
def sourceinfo():
 with model.open('rb')as f:
  hlen,=struct.unpack('<Q',f.read(8));h=json.loads(f.read(hlen))
  st=os.fstat(f.fileno())
 return h,8+hlen,[st.st_size,st.st_mtime_ns,st.st_ino]
def plan(head):
 src,start,stamp=sourceinfo()
 count=struct.unpack_from('<I',head,8)[0]
 if count!=2224:raise ValueError('Unexpected directory')
 rec=[]
 for i in range(count):
  name,dt,ndim,n,k,_,_,g,_,dst,ln,sc,scbytes=struct.unpack_from('<64s8I4Q',head,76+i*128)
  name=name.rstrip(b'\0').decode()
  match=re.fullmatch(r'e(\d+)\.(.*)\.w',name)
  if dt!=1 or not match:continue
  block,proj=match.groups()
  if proj.startswith('ffn'):
   key='feed_forward'+proj[3]+'.'+proj.split('.')[1]+'_proj'
  elif proj.startswith('att.'):key='self_attn.linear_'+('out' if proj.endswith('.o') else proj[-1])
  else:key='conv.pointwise_conv'+proj[-1]
  p=src['encoder.layers.'+block+'.'+key+'.weight'];a,b=p['data_offsets']
  if min(a,b)<0 or p['dtype']!='BF16' or b-a!=2*ln or n*k!=ln or k%16 or g!=k or scbytes!=n*4 or dst+ln>size or sc+n*4>size or start+b>stamp[0]:raise ValueError(name)
  rec.append([start+a,dst,sc,n,k,int(proj.endswith('.down'))])
 if len(rec)!=48*12:raise ValueError('Unexpected projection count')
 rec.sort(key=lambda r:r[1]);segments=[];lo=0
 for _,dst,_,n,k,_ in rec:
  if dst<lo:raise ValueError('Invalid offsets')
  segments.append([lo,dst]);lo=dst+n*k
 segments.append([lo,size]); return rec,segments,stamp
def prepare():
 from base import convert
 fd=convert();rec,segs,stamp=plan(os.pread(fd,76+2224*128,0))
 h=hashlib.sha256()
 with side.with_suffix('.tmp').open('wb')as f:
  for a,b in segs:
   chunk=os.pread(fd,b-a,a);h.update(chunk);f.write(chunk)
 os.close(fd)
 side.with_suffix('.tmp').replace(side)
 meta.write_text(json.dumps({'stamp':stamp,'hash':h.hexdigest()}))
 print('Side cache bytes',side.stat().st_size)
def restore(nt=8,verify=False):
 m=json.loads(meta.read_text())
 with side.open('rb')as f:
  digest=hashlib.file_digest(f,'sha256').hexdigest()
  if digest!='ebc8357bee48ba30a88a5bc4d228177f4127128e8831db9917b1155dc06cacfe' or digest!=m['hash']:
   raise ValueError('Cache checksum failed. Prepare again.')
  f.seek(0);data=f.read(76+2224*128);f.seek(0)
  rec,segs,stamp=plan(data)
  if stamp!=m['stamp']:raise ValueError('Model changed; run prepare again.')
  fd=os.memfd_create('cohere-2b-q8');os.ftruncate(fd,size)
  with mmap.mmap(fd,size)as dst,model.open('rb')as srcf,mmap.mmap(srcf.fileno(),0,access=mmap.ACCESS_COPY)as src:
   for a,b in segs:
    if f.readinto(memoryview(dst)[a:b])!=b-a:raise ValueError('Cache truncated')
   rr=(c.c_uint64*(6*len(rec)))(*(v for row in rec for v in row))
   lib=c.CDLL(str(wd/'rebuild.so'));lib.fill.restype=None
   lib.fill.argtypes=[c.c_void_p,c.c_void_p,c.c_void_p,c.c_int,c.c_int]
   lib.fill(c.addressof(c.c_char.from_buffer(dst)),c.addressof(c.c_char.from_buffer(src)),rr,len(rec),nt)
   if verify:
    digest=hashlib.sha256(dst).hexdigest()
    if digest!=sha:raise ValueError('Mismatched rebuilt model '+digest)
 return fd
if __name__=='__main__':
 if '--prepare' in sys.argv:prepare()
 for i in range(3):
  t=time.monotonic();fd=restore();print('Rebuild',time.monotonic()-t,'s')
  with mmap.mmap(fd,size)as f:
   digest=hashlib.sha256(f).hexdigest();print('SHA256',digest)
   if digest!=sha:raise ValueError('Rebuild mismatch')
  os.close(fd)
