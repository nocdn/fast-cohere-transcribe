import ctypes, torch
from torch import nn

L = ctypes.CDLL("tools/small_vnni.so")
L.project.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4
L.project.restype = None


class VNNI(nn.Module):
    def __init__(self, lin, key=None):
        super().__init__()
        from pack_cache import get

        self.N, self.K = lin.weight.shape
        assert self.N % 16 == 0 and self.K % 16 == 0

        def make():
            v = lin.weight.detach().float()
            sc = (v.abs().amax(-1) / 127).clamp(min=1e-12)
            w = (v / sc[:, None]).round().clamp(-127, 127).to(torch.int8)
            packed = (
                w.view(self.N // 16, 16, self.K // 4, 4)
                .permute(0, 2, 1, 3)
                .contiguous()
            )
            corr = (w.sum(-1, dtype=torch.int32) * -128).contiguous()
            return {"w": packed, "sc": sc, "corr": corr}

        d = get(key, make)
        self.w, self.sc, self.corr = d["w"], d["sc"], d["corr"]
        self.bias = (
            lin.bias.detach().float().contiguous() if lin.bias is not None else None
        )

    def forward(self, x):
        z = x.contiguous()
        assert z.dtype == torch.bfloat16
        out = z.new_empty((*z.shape[:-1], self.N))
        M = z.numel() // self.K
        L.project(
            z.data_ptr(),
            self.w.data_ptr(),
            self.corr.data_ptr(),
            self.sc.data_ptr(),
            self.bias.data_ptr() if self.bias is not None else None,
            out.data_ptr(),
            M,
            self.N,
            self.K,
            torch.get_num_threads(),
        )
        return out
