"""Optional trusted local cache of prepared public-model weights, encoded as safetensors (no pickle)."""

from pathlib import Path as P
import os, json, hashlib
from safetensors.torch import load_file, save_file
import torch

active = False
build = False
folder = None
manifest = None
seen = []


def init(directory, mode, model, write=False):
    global folder, manifest, build, active
    if not directory:
        return
    cfg = json.loads((P(model) / "config.json").read_text())
    assert (
        cfg["encoder_config"]["num_hidden_layers"] == 24
        and cfg["encoder_config"]["hidden_size"] == 768
    )
    p = P(model) / "model.safetensors"
    bits = [
        k
        for k in mode.split("+")
        if k not in ("greedy", "split", "ragged", "shrink", "nhwc")
    ]
    # This is a derived cache for this checkpoint only; file identity + revision and algorithm revisions guard against stale data.
    here = P(__file__).resolve().parent
    meta = {
        "format": 1,
        "checkpoint": "CohereLabs/cohere-transcribe-2.0-nano",
        "raw_size": p.stat().st_size,
        "raw_mtime_ns": p.stat().st_mtime_ns,
        "torch": str(torch.__version__),
        "bits": sorted(bits),
        "implementation": hashlib.sha256(
            b"".join(
                (here / (f + ".py")).read_bytes()
                for f in ("tune", "native", "pack_cache")
            )
        ).hexdigest(),
    }
    folder = (
        P(directory)
        / hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:18]
    )
    manifest = folder / "manifest.json"
    if not write and not manifest.is_file():
        print("prepared cache not present; recomputing", flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    build = write and not manifest.is_file()
    active = True
    if not build:
        m = json.loads(manifest.read_text())
        assert m["meta"] == meta and m["count"] > 150
    globals()["metadata"] = meta
    print("prepared cache:", folder, "build" if build else "reuse", flush=True)


def get(name, make):
    if not active or not name:
        return make()
    assert name and all(c.isalnum() or c in "._-" for c in name)
    p = folder / (name.strip(".") + ".safetensors")
    seen.append(name)
    if not build:
        return load_file(str(p), device="cpu")
    tensors = make()
    tmp = p.with_suffix(".new")
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(tmp))
    os.replace(tmp, p)
    return tensors


def finish():
    if active and build:
        assert len(seen) == len(set(seen)) and len(seen) > 150
        tmp = manifest.with_suffix(".new")
        tmp.write_text(
            json.dumps(
                {
                    "meta": metadata,
                    "count": len(seen),
                    "bytes": sum(
                        x.stat().st_size for x in folder.glob("*.safetensors")
                    ),
                }
            )
        )
        os.replace(tmp, manifest)
