# The attention adapter below is adapted from the Cohere ASR v2 Transformers implementation.
# Copyright 2026 Cohere and the HuggingFace Inc. team. Apache-2.0.
# Modified: fused the Q/K/V projections and made native CPU normalization available.
import ctypes as C, torch

L = C.CDLL("tools/row_kernels.so")
vp = C.c_void_p
i = C.c_int
L.quant.argtypes = [vp] * 3 + [i] * 3
L.epilogue.argtypes = [vp] * 4 + [i] * 3
L.rms.argtypes = [vp] * 3 + [C.c_float] + [i] * 3


def call_quant(flat):
    r, h = flat.shape
    assert h % 16 == 0 and flat.dtype == torch.bfloat16 and flat.is_contiguous()
    q = torch.empty((r, h), dtype=torch.uint8)
    scale = torch.empty((r, 1))
    L.quant(
        flat.data_ptr(), q.data_ptr(), scale.data_ptr(), r, h, torch.get_num_threads()
    )
    return q, scale


def epi(x, s, b):
    r, h = x.shape
    assert h % 16 == 0 and x.dtype == torch.float32 and x.is_contiguous()
    out = torch.empty((r, h), dtype=torch.bfloat16)
    L.epilogue(
        x.data_ptr(),
        s.data_ptr(),
        b.data_ptr() if b is not None else None,
        out.data_ptr(),
        r,
        h,
        torch.get_num_threads(),
    )
    return out


def fastnorm(self, x):
    z = x.contiguous()
    h = x.shape[-1]
    assert h % 16 == 0 and x.dtype == torch.bfloat16
    y = torch.empty_like(z)
    L.rms(
        z.data_ptr(),
        self.weight.data_ptr(),
        y.data_ptr(),
        self.variance_epsilon,
        z.numel() // h,
        h,
        torch.get_num_threads(),
    )
    return y


def attention(self, hidden_states, position_embeddings, attention_mask=None, **kwargs):
    from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import (
        apply_rotary_pos_emb,
        ALL_ATTENTION_FUNCTIONS,
        eager_attention_forward,
    )

    shape = hidden_states.shape[:-1]
    hs = (*shape, -1, self.head_dim)
    q, k, v = self.qkv(hidden_states).split(self._ds, dim=-1)
    q, k = (
        self.q_norm(q.reshape(hs)).transpose(1, 2),
        self.k_norm(k.reshape(hs)).transpose(1, 2),
    )
    v = v.reshape(hs).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
    op = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )
    o, aw = op(self, q, k, v, attention_mask, dropout=0, scaling=self.scaling, **kwargs)
    return self.o_proj(o.reshape(*shape, -1).contiguous()), aw
