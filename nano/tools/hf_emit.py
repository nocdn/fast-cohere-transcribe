"""SRT uses real model input window boundaries; this is not word alignment."""

from pathlib import Path as P
import json
import torch
from segments import fmt


def emit(p, a, y, tr, out, lang, js, srt, engine="local-Transformers-BF16"):
    out = P(out)
    P(str(out) + ".txt").write_text(tr.strip() + "\n")
    if not (js or srt):
        return
    chunks = p.feature_extractor._split_audio_chunks_energy(torch.from_numpy(a))
    lex = p.decode(y, skip_special_tokens=True)
    if isinstance(lex, str):
        lex = [lex]
    if len(lex) != len(chunks):
        raise RuntimeError(f"chunk output mismatch ({len(lex)} vs {len(chunks)})")
    pos = 0
    parts = []
    for text, chunk in zip(lex, chunks):
        stop = pos + len(chunk)
        if text.strip():
            parts.append(
                dict(
                    start_ms=round(pos / 16), end_ms=round(stop / 16), text=text.strip()
                )
            )
        pos = stop
    assert pos == len(a)
    if js:
        P(str(out) + ".json").write_text(
            json.dumps(
                dict(
                    model="CohereLabs/cohere-transcribe-2.0-nano",
                    engine=engine,
                    language=lang,
                    duration_s=len(a) / 16000,
                    timing="native audio chunk boundaries, not word timings",
                    text=tr,
                    segments=parts,
                ),
                ensure_ascii=False,
            )
        )
    if srt:
        P(str(out) + ".srt").write_text(
            "\n\n".join(
                f"{i + 1}\n{fmt(z['start_ms'])} --> {fmt(z['end_ms'])}\n{z['text']}"
                for i, z in enumerate(parts)
            )
            + "\n"
        )
