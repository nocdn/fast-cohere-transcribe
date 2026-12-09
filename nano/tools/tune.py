import torch, types
from torch import nn
from torch.nn import functional as F


class PW(nn.Module):
    def __init__(self, lin, quant, key=None):
        super().__init__()
        w = lin.weight.detach()
        self.bias = lin.bias
        self.quant = quant
        self.rows = False
        self.bias32 = (
            lin.bias.detach().float().contiguous() if lin.bias is not None else None
        )
        if quant:
            from pack_cache import get

            def make():
                master = w.float()
                sc = (master.abs().amax(-1) / 127).clamp(min=1e-12)
                qw = (master / sc[:, None]).round().clamp(-127, 127).to(torch.int8)
                return {"sc": sc, "qw": qw}

            blob = get(key, make)
            sc, qw = blob["sc"], blob["qw"]
            self.qw = torch.ops.onednn.qlinear_prepack(qw, None)
            self.register_buffer("sc", sc)
            self.register_buffer("z", torch.zeros(sc.numel(), dtype=torch.int))
        else:
            self.pw = torch.ops.mkldnn._reorder_linear_weight(w)

    def forward(self, x):
        size = x.shape
        flat = x.reshape(-1, size[-1]).contiguous()
        if self.quant:
            if self.rows:
                from rows import call_quant, epi

                q, sc = call_quant(flat)
                d = torch.ops.onednn.qlinear_pointwise(
                    q,
                    1.0,
                    128,
                    self.qw,
                    self.sc,
                    self.z,
                    None,
                    1.0,
                    0,
                    torch.float32,
                    "none",
                    [],
                    "none",
                )
                return epi(d, sc, self.bias32).view(*size[:-1], -1)
            fl = flat.float()
            sc = (fl.abs().amax(-1, keepdim=True) / 127).clamp(min=1e-12)
            q = (fl / sc).round().clamp_(-127, 127).add_(128).to(torch.uint8)
            out = (
                torch.ops.onednn.qlinear_pointwise(
                    q,
                    1.0,
                    128,
                    self.qw,
                    self.sc,
                    self.z,
                    None,
                    1.0,
                    0,
                    torch.float32,
                    "none",
                    [],
                    "none",
                )
                * sc
            )
            if self.bias is not None:
                out += self.bias.float()
            out = out.to(x.dtype)
        else:
            out = torch.ops.mkldnn._linear_pointwise(
                flat, self.pw, self.bias, "none", [], None
            )
        return out.view(*size[:-1], -1)


class Pointwise(nn.Module):
    def __init__(self, cv, quant, key=None):
        super().__init__()
        tmp = nn.Linear(1, 1, bias=False)
        tmp.weight = nn.Parameter(cv.weight[:, :, 0])
        tmp.bias = cv.bias
        self.pw = PW(tmp, quant, key)

    def forward(self, x):
        return self.pw(x.transpose(1, 2)).transpose(1, 2)


def fuse_pair(a, b):
    tmp = nn.Linear(1, 1, bias=False)
    tmp.weight = nn.Parameter(torch.cat((a.weight, b.weight)))
    if a.bias is not None:
        tmp.bias = nn.Parameter(torch.cat((a.bias, b.bias)))
    return tmp


def fused_mlp(self, x):
    g, u = self.gu(x).chunk(2, dim=-1)
    return self.down_proj(self.act_fn(g) * u)


@torch.no_grad()
def tune(m, mode):
    kw = set(mode.split("+"))
    q = "int8" in kw
    if kw.issubset({"bridge", "greedy", "split"}):
        return

    def walk(mod, name):
        for n, child in list(mod.named_children()):
            fullname = name + "." + n
            if "row" in kw:
                from rows import fastnorm, attention

                if type(child).__name__ == "CohereAsrV2RMSNorm":
                    child.forward = types.MethodType(fastnorm, child)
                if type(child).__name__ == "CohereAsrV2EncoderAttention":
                    ps = [child.q_proj, child.k_proj, child.v_proj]
                    child._ds = [j.weight.shape[0] for j in ps]
                    child.qkv = fuse_pair(fuse_pair(ps[0], ps[1]), ps[2])
                    del child.q_proj, child.k_proj, child.v_proj
                    child.forward = types.MethodType(attention, child)
                if (
                    type(child).__name__ == "CohereAsrV2EncoderConvolutionModule"
                    and "fold" in kw
                ):
                    child.depthwise_conv = nn.utils.fusion.fuse_conv_bn_eval(
                        child.depthwise_conv, child.norm
                    )
                    child.norm = nn.Identity()
                if isinstance(child, nn.Conv2d) and "nhwc" in kw:
                    child.to(memory_format=torch.channels_last)
            if (
                ("encoder" in fullname or ("dec" in kw and "decoder" in fullname))
                and hasattr(child, "gate_proj")
                and hasattr(child, "up_proj")
                and "fuse" in kw
            ):
                child.gu = fuse_pair(child.gate_proj, child.up_proj)
                del child.gate_proj, child.up_proj
                child.forward = types.MethodType(fused_mlp, child)
            if (
                ("encoder." in fullname)
                or (
                    "dec" in kw
                    and (
                        "decoder." in fullname
                        or (
                            fullname.endswith("lm_head")
                            or ("head" in kw and fullname.endswith("proj_out"))
                        )
                    )
                )
            ) and isinstance(child, nn.Linear):
                if (
                    "vnni" in kw
                    and "encoder." not in fullname
                    and not ("cross" in fullname and n in ("k_proj", "v_proj"))
                ):
                    from native import VNNI

                    setattr(mod, n, VNNI(child, fullname))
                else:
                    wrapped = PW(child, q, fullname)
                    wrapped.rows = "row" in kw
                    setattr(mod, n, wrapped)
            elif (
                "encoder." in fullname
                and isinstance(child, nn.Conv1d)
                and child.kernel_size == (1,)
                and child.groups == 1
            ):
                wrapped = Pointwise(child, q, fullname)
                wrapped.pw.rows = "row" in kw
                setattr(mod, n, wrapped)
            else:
                walk(child, fullname)

    walk(m, "")
