#!/usr/bin/env python3
"""Time fresh invocations, including model reconstruction, raw PCM decoding and text write."""
import argparse, hashlib, json, os, statistics, subprocess, tempfile, time
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio",type=Path)
    p.add_argument("--lang",default="en")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--threads",type=int,default=8)
    a=p.parse_args()
    if not 1<=a.repeats<=100: p.error("repeats must be 1 through 100")
    cmd=Path(__file__).resolve().parent/"transcribe"
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(a.repeats):
            output=Path(tmp)/f"{i}.txt"
            t=time.monotonic()
            proc=subprocess.Popen([cmd,a.audio,output,"--lang",a.lang,"--threads",str(a.threads)])
            _,sts,ru=os.wait4(proc.pid,0)
            elapsed=time.monotonic()-t
            proc.returncode=os.waitstatus_to_exitcode(sts)
            if proc.returncode: raise SystemExit(proc.returncode)
            digest=hashlib.sha256(output.read_bytes()).hexdigest()
            row={"wall_s":round(elapsed,4),"peak_mib":round(ru.ru_maxrss/1024,2),"sha256":digest}
            rows.append(row);print(json.dumps(row),flush=True)
    if len(set(x["sha256"] for x in rows))!=1: raise SystemExit("Output changed between runs.")
    print("Median seconds:",statistics.median(x["wall_s"] for x in rows))

if __name__=="__main__": main()

