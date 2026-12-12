#!/usr/bin/env python3
"""Time the full media-to-text path with an already converted Q8 file.

An optional trusted local baseline executable accepts the older tstt CLI
with a PCM float WAV. It must use the same transcript cut policy/format.
"""
import argparse
import hashlib
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time
from side import restore, wd

def trial(fd, executable, src, dst, lang, threads, stream):
    args = [str(executable), "-m", f"/proc/self/fd/{fd}", "--lang", lang,
            "--verbatim", "-t", str(threads), "--chunk-s", "30"]
    ffargs = ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(src),
              "-map", "0:a:0", "-ar", "16000", "-ac", "1", "-c:a", "pcm_f32le"]
    ff = None
    t = time.monotonic()
    if stream:
        ff = subprocess.Popen(ffargs + ["-f", "f32le", "pipe:1"], stdout=subprocess.PIPE)
        args.append("-")
    else:
        wav = dst.parent / "decoded.wav"
        subprocess.run(ffargs + [str(wav)], check=True)
        args.append(str(wav))
    try:
        with dst.open("xb") as out:
            proc = subprocess.Popen(args, stdin=ff.stdout if ff else None,
                                    stdout=out, pass_fds=(fd,))
            if ff:
                ff.stdout.close()
            if proc.wait():
                raise RuntimeError("Transcription failed.")
            if ff and ff.wait():
                raise RuntimeError("Decoding failed.")
    finally:
        if ff:
            ff.stdout.close()
            if ff.poll() is None:
                ff.terminate()
                ff.wait()
    elapsed = time.monotonic() - t
    return elapsed, hashlib.sha256(dst.read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path)
    p.add_argument("--baseline", type=Path, help="trusted matched-cut tstt executable")
    p.add_argument("--repeats", type=int, default=3, choices=range(1,21))
    p.add_argument("--lang", default="en")
    a = p.parse_args()
    src = a.audio.resolve(strict=True)
    if not src.is_file():
        p.error("Expected a local media file.")
    paths = [("candidate", wd / "build/cohere2b", 8, True)]
    if a.baseline:
        paths.insert(0, ("control", a.baseline.resolve(strict=True), 8, False))
    rows = {label: [] for label, *_ in paths}
    hashes = set()
    fd = restore()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for rep in range(a.repeats):
                for label, binary, nt, stream in paths:
                    dst = Path(tmp) / f"{label}-{rep}.txt"
                    seconds, digest = trial(fd, binary, src, dst, a.lang, nt, stream)
                    rows[label].append(seconds)
                    hashes.add(digest)
                    print(label, rep+1, round(seconds,4), digest, flush=True)
    finally:
        os.close(fd)
    med = {k: statistics.median(v) for k,v in rows.items()}
    print("Median wall seconds:", med)
    if len(hashes)!=1:
        raise SystemExit("Output mismatch. Inspect transcript differences before using times.")
    if a.baseline:
        print(f"Elapsed reduction: {100*(1-med['candidate']/med['control']):.2f}%")

if __name__ == "__main__":
    main()

