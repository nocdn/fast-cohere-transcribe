"""Rebuild public evaluation subsets in supplied order, with no inference service or uploads."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.parse
import urllib.request
import wave
from metric import words

ROOT = Path(__file__).resolve().parents[1]
IDS = json.loads((ROOT / "eval_ids.json").read_text())
LIBRI = "hf-internal-testing/librispeech_asr_dummy"
FLEURS = "rasgaard/fleurs_test"
REVISIONS = {LIBRI: "5be91486e11a2d616f4ec5db8d3fd248585ac07a", FLEURS: "34796466bf999eeb4658c895dba00069dc9e810c"}
API = "https://datasets-server.huggingface.co/rows?"


def load_public(key):
    lang = key.rsplit("-", 1)[1]
    recent = key.startswith("new-")
    libri = lang == "en" and not recent
    dataset = LIBRI if libri else FLEURS
    config = "clean" if libri else {"en": "en_us", "pl": "pl_pl"}[lang]
    split = "validation" if libri else "train"  # mirror's test data is named "train"
    query = dict(dataset=dataset, config=config, split=split, offset=105 if recent else 0, length=38 if recent else (30 if libri else 24))
    with urllib.request.urlopen(API + urllib.parse.urlencode(query), timeout=60) as r:
        rows = {str(x["row"]["id"]): x["row"] for x in json.load(r)["rows"]}

    def download(ident):
        row = rows[ident]
        url = row["audio"][0]["src"]
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme != "https" or parsed.hostname != "datasets-server.huggingface.co" or f"/--/{REVISIONS[dataset]}/" not in parsed.path:
            raise ValueError("Unexpected source or dataset revision; review before fetching.")
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read(16 << 20)
        pcm = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "pipe", "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], input=data, capture_output=True, check=True).stdout
        ref = row["text"] if libri else (row.get("raw_transcription") or row["transcription"] if recent else row["transcription"])
        return pcm, ref

    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        return list(pool.map(download, IDS[key]))


def write_subset(parts, out, key):
    out.mkdir(parents=True, exist_ok=True)
    audio, transcript = out / (key + ".wav"), out / (key + ".txt")
    if audio.exists() or transcript.exists():
        raise FileExistsError(f"choose an empty output directory for {key}")
    text = "\n".join(ref for _, ref in parts) + "\n"
    # The four original fixtures include a final 250 ms tail; the two later sets do not.
    trailing = not key.startswith("new-")
    digest = hashlib.sha256()
    with wave.open(str(audio), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        for i, (pcm, _) in enumerate(parts):
            if i:
                w.writeframes(bytes(8000)); digest.update(bytes(8000))  # 0.25 s of 16 kHz signed mono PCM
            w.writeframes(pcm); digest.update(pcm)
        if trailing:
            w.writeframes(bytes(8000)); digest.update(bytes(8000))
    transcript.write_text(text, encoding="utf-8")
    return {"subset":key,"clips":len(parts),"reference_words":len(words(text)),"pcm_frames":sum(len(pcm)//2 for pcm,_ in parts)+4000*(len(parts)-1+trailing),"pcm_sha256":digest.hexdigest(),"normalized_reference_sha256":hashlib.sha256(" ".join(words(text)).encode()).hexdigest()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("subset", choices=[*IDS, "all"])
    p.add_argument("--out", type=Path, default=ROOT / "eval-data")
    args = p.parse_args()
    for key in IDS if args.subset == "all" else [args.subset]:
        stats=write_subset(load_public(key),args.out,key)
        expected=json.loads((ROOT/"eval-checks.json").read_text())[key]
        if any(stats[k]!=v for k,v in expected.items()): raise RuntimeError(f"dataset drift for {key}: {stats}")
        print(json.dumps(stats), flush=True)
