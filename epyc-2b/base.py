"""One-time bounded canonical Q8 conversion, requiring torch, numpy and safetensors."""
import hashlib, os, sys, subprocess, time
from side import model, wd, sha

def convert():
    fd=os.memfd_create('cohere2b')
    t=time.monotonic()
    subprocess.run([sys.executable, str(wd/'tools/bounded_converter.py'), str(model.parent),
                    '/proc/self/fd/'+str(fd), '--quant','q8','--rowsums'],
                   pass_fds=(fd,), check=True, env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1'))
    print('Converter took', round(time.monotonic()-t,3),'s',flush=True)
    os.lseek(fd,0,0)
    with os.fdopen(os.dup(fd),'rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=sha:
            raise ValueError('Unexpected Q8 model. Use the pinned checkpoint and converter dependencies.')
    return fd

