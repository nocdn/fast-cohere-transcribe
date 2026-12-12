"""Run a pinned upstream converter with identical formulae and output order but bounded working memory.
No inference changes. Lazy source tensors and immediate quantization rather than retaining all parameters as fp32.
"""
from pathlib import Path as P
import hashlib
src=P(__file__).resolve().parents[1]/'tools/convert_cohere.py'
s=src.read_text()
assert hashlib.sha256(s.encode()).hexdigest()=='4b82c72cf0cbe674b5c2dae55a0f8ad49912d46508e263f1793ddcd8e3d8a506'
start=s.index('def load_safetensors(path: str):');end=s.index('\ndef q8(',start)
s=s[:start]+'''def load_safetensors(path):
    from safetensors import safe_open
    class Lazy:
        def __init__(self):
            self.f = safe_open(path,framework='pt')
        def __getitem__(self,k):
            return self.f.get_tensor(k).float().numpy()
        def __len__(self):
            return len(self.f.keys())
    return Lazy()
''' + s[end:]
a=s.index('    T = {}');b=s.index('    # Exact FP32 frontend',a)
c=s.index('    # Quantize & serialize');d=s.index('    if stats["f16"] > 0:',c)
q=s[c:d];q=q.replace('    for name, (a, quant) in T.items():','''    def put(name, a, q=False):
        nonlocal f16_subnorm
        quant = q
        a = np.ascontiguousarray(a, dtype=np.float32)''')
s=s[:a]+q+s[b:c]+s[d:]
exec(compile(s,str(src),'exec'),{'__name__':'__main__','__file__':str(src)})
