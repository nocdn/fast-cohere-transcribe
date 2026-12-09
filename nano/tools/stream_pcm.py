"""Bounded local streaming PCM. Emits the same energy-minimum boundaries as on the whole waveform."""
import subprocess,threading,queue
def start(src):
 q=queue.Queue(maxsize=10);err=[]
 def producer():
  import numpy as np
  p=None
  try:
   p=subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-threads','1','-i',str(src),'-map','0:a:0','-vn','-sn','-dn','-filter_threads','1','-ac','1','-ar','16000','-f','f32le','-'],stdout=subprocess.PIPE)
   buf=bytearray();start=0;limit=560000;step=1600
   while True:
    raw=p.stdout.read(262144)
    if raw:buf.extend(raw)
    else:
     if p.wait()!=0:raise RuntimeError('audio decoder failed')
    while len(buf)>limit*4 or (not raw and buf):
     if len(buf)>limit*4:
      x=np.frombuffer(buf,dtype='<f4',count=49*step,offset=480000*4).astype(np.float64).reshape(-1,step)
      cut=480000+int(np.argmin(np.einsum('ij,ij->i',x,x)))*step
     else:cut=len(buf)//4
     if not cut:raise RuntimeError('truncated audio sample')
     data=bytes(buf[:cut*4]);del buf[:cut*4]
     q.put((start,start+cut,np.frombuffer(data,dtype='<f4')));start+=cut
    if not raw:break
   if not start:raise ValueError('empty audio stream')
  except BaseException as e:err.append(e)
  finally:
   if p and p.poll()is None:p.terminate();p.wait()
   if p and p.stdout:p.stdout.close()
   q.put(None)
 threading.Thread(target=producer,daemon=True).start()
 def result():
  while True:
   item=q.get()
   if item is None:break
   yield item
  if err:raise err[0]
 return result()
