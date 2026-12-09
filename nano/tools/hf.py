import argparse, os, time, json, resource, subprocess, sys
from pathlib import Path

t0 = time.monotonic()
ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--mode", default="stock")
ap.add_argument("--model", default="models/nano")
ap.add_argument("--out", required=True)
ap.add_argument("--precision", default="bfloat16")
ap.add_argument("--rep", type=int, default=1)
ap.add_argument("--overlap-io", action="store_true")
ap.add_argument("--packed-cache")
ap.add_argument("--build-cache", action="store_true")
ap.add_argument("--prepare-only", action="store_true")
ap.add_argument("--emit")
ap.add_argument("--srt", action="store_true")
ap.add_argument("--json", action="store_true")
ap.add_argument("inputs", nargs="+", help="lang=path.wav")
args = ap.parse_args()


def decode_bytes(path):
    return subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-",
        ]
    )


ahead = None
if args.overlap_io and len(args.inputs) == 1 and not args.prepare_only:
    from concurrent.futures import ThreadPoolExecutor

    io_pool = ThreadPoolExecutor(max_workers=1)
    ahead = io_pool.submit(decode_bytes, args.inputs[0].split("=", 1)[1])
import numpy as np, torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

torch.set_num_threads(args.threads)
torch.set_num_interop_threads(1)
dtype = getattr(torch, args.precision)
p = AutoProcessor.from_pretrained(args.model, local_files_only=True)
m = AutoModelForSpeechSeq2Seq.from_pretrained(
    args.model, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
).eval()
tic = time.monotonic()
print("loaded", round(tic - t0, 2), flush=True)
if args.mode != "stock":
    from tune import tune
    from pack_cache import init, finish

    init(args.packed_cache, args.mode, args.model, args.build_cache)
    tune(m, args.mode)
    finish()
print("ready", round(time.monotonic() - t0, 2), flush=True)
if args.prepare_only:
    sys.exit(0)
tenc = [0.0]
td = 0.0


def pre(mod, arg):
    mod._tic = time.monotonic()


def post(mod, arg, out):
    tenc[0] += time.monotonic() - mod._tic


m.model.encoder.register_forward_pre_hook(pre)
m.model.encoder.register_forward_hook(post)


def load_audio(path):
    return np.frombuffer(
        ahead.result() if ahead is not None else decode_bytes(path), dtype="<f4"
    ).copy()


with torch.inference_mode():
    for rep in range(args.rep):
        for inp in args.inputs:
            lang, path = inp.split("=", 1)
            start = time.monotonic()
            a = load_audio(path)
            tenc[0] = 0.0
            m._packed_encoding_time = 0.0
            x = p.apply_transcription_request(
                a, language=lang, transcript_mode="verbatim"
            ).to(m.device, dtype=m.dtype)
            pretime = time.monotonic() - start
            n = len(x.input_features)
            yy = []
            tic = time.monotonic()
            for i in range(0, n, args.batch):
                xx = {
                    k: v[i : i + args.batch] for k, v in x.items() if torch.is_tensor(v)
                }
                mx = int(xx["attention_mask"].sum(dim=-1).max())
                xx["attention_mask"] = xx["attention_mask"][:, :mx].contiguous()
                xx["input_features"] = xx["input_features"][:, :mx, :].contiguous()
                if "greedy" in args.mode:
                    from greedy import generate

                    outs = generate(m, xx, args.mode)
                else:
                    outs = m.generate(**xx)
                yy += list(outs.cpu())
                if n > 5:
                    print(
                        "segment",
                        i,
                        "of",
                        n,
                        "t",
                        round(time.monotonic() - tic, 2),
                        flush=True,
                    )
            y = torch.nn.utils.rnn.pad_sequence(
                yy, batch_first=True, padding_value=m.config.pad_token_id
            )
            tr = p.decode(
                y,
                skip_special_tokens=True,
                audio_chunk_index=x.get("audio_chunk_index"),
            )[0]
            if args.emit:
                from hf_emit import emit

                emit(p, a, y, tr, args.emit, lang, args.json, args.srt)
            rec = dict(
                input=inp,
                rep=rep,
                duration_s=len(a) / 16000,
                preprocess_s=pretime,
                encode_s=tenc[0] + getattr(m, "_packed_encoding_time", 0.0),
                total_s=time.monotonic() - start,
                process_elapsed_s=time.monotonic() - t0,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                text=tr,
                nchunks=n,
                batch=args.batch,
                threads=args.threads,
                mode=args.mode,
            )
            print(json.dumps({k: v for k, v in rec.items() if k != "text"}), flush=True)
            open(args.out, "a").write(json.dumps(rec, ensure_ascii=False) + "\n")
