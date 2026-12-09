"""Fetch ONLY public, pinned, digest-checked runtime/weights (no audio input).
Separate downloads for the tuned or word-times profile. No inference network calls.
"""

from pathlib import Path as P
import argparse, hashlib, urllib.request, tarfile, zipfile, json, os, sys

PTH = P(__file__).resolve().parent.parent


def fetch(a):
    dest = PTH / a["dest"]
    dest.parent.mkdir(parents=True, exist_ok=True)

    def check(p):
        if not p.is_file() or p.stat().st_size != a["size"]:
            return False
        with p.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == a["sha256"]

    if not check(dest):
        req = urllib.request.Request(
            a["url"], headers={"User-Agent": "cohere-local-cpu-reproduction/1"}
        )
        tmp = P(str(dest) + ".partial")
        with urllib.request.urlopen(req, timeout=180) as r, tmp.open("wb") as f:
            while b := r.read(4 << 20):
                f.write(b)
        if not check(tmp):
            raise RuntimeError("size/SHA256 mismatch for " + dest.name)
        os.replace(tmp, dest)
    print("verified", dest.name, flush=True)
    if a.get("tar"):
        with tarfile.open(dest) as arc:
            arc.extractall(PTH / a["tar"], filter="data")
    if a.get("wheel"):
        with zipfile.ZipFile(dest) as z:
            for n in z.namelist():
                if n.startswith("transcribe_cpp/") and ".." not in P(n).parts:
                    z.extract(n, PTH / a["wheel"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["tuned", "word-times"])
    profile = parser.parse_args().profile
    items = (
        json.loads((PTH / "recipes_hf.json").read_text())["files"]
        if profile == "tuned"
        else json.loads((PTH / "recipes_fast.json").read_text())
    )
    for item in items:
        fetch(item)
