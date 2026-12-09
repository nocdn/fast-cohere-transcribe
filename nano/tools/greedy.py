"""Local greedy encoder-decoder: encode real lengths, compute immutable bridge once, batch cached decode."""

import torch
from torch.nn.utils.rnn import pad_sequence


def generate(m, xx, kind):
    enc = m.model.encoder
    dec = m.model.decoder
    features, mask = xx["input_features"], xx["attention_mask"]
    bsz = len(features)
    if "split" in kind:
        encs = []
        for i in range(bsz):
            length = int(mask[i].sum())
            x = features[i : i + 1, :length, :].contiguous()
            encs.append(enc(x, attention_mask=None).last_hidden_state[0])
        hidden = pad_sequence(encs, batch_first=True)
        length = torch.tensor([len(y) for y in encs])
        encmask = torch.arange(hidden.shape[1])[None, :] < length[:, None]
    else:
        output = enc(features, attention_mask=mask)
        hidden = output.last_hidden_state
        encmask = output.attention_mask
    projected = m.model.multi_modal_projector(hidden)
    ids = xx["decoder_input_ids"].contiguous()
    if "direct" in kind:
        from direct import decode
        return decode(m,projected,encmask,ids)
    ids_out = [ids]
    done = torch.zeros(bsz, dtype=torch.bool)
    cache = None
    for _ in range(512 - ids.shape[1]):
        d = dec(
            input_ids=ids,
            cache=cache,
            use_cache=True,
            encoder_hidden_states=projected,
            encoder_attention_mask=encmask,
        )
        new = m.proj_out(d.last_hidden_state[:, -1:, :]).argmax(-1)
        new = torch.where(done[:, None], 2, new)
        ids_out.append(new)
        done |= new[:, 0].eq(3)
        if done.all():
            break
        ids = new.contiguous()
        cache = d.cache
    return torch.cat(ids_out, dim=-1)
