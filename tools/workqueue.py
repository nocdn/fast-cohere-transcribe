"""Full-2B Linux CPU: persistent pinned native actors, shared COW PCM, longest-first balanced chunks.
Without timestamps the only output is text. For timestamps, trust only native word alignment.
"""

from pathlib import Path as P
import os, json, time, sys, ctypes, multiprocessing as mp, subprocess, traceback, queue
import numpy as np
from segments import spans, subs

root = P(__file__).resolve().parent.parent


def run(
    source,
    out,
    model,
    threads=9,
    workers=2,
    lang="en",
    srt=False,
    js=False,
    balanced=True,
    batch=1,
):
    t = time.monotonic()
    out = P(out)
    model = P(model).resolve(strict=True)
    src = P(source).resolve(strict=True)
    pcm = bytearray(
        subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(src),
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "f32le",
                "-",
            ]
        )
    )
    arr = np.frombuffer(pcm, dtype="<f4")
    parts = spans(arr)
    N = len(parts)
    if N < 1:
        raise RuntimeError("empty audio")
    cp = sorted(os.sched_getaffinity(0))[:threads]
    W = min(workers, N, len(cp))
    groups = [v.tolist() for v in np.array_split(cp, W)]

    def est(i):
        a, b = parts[i]
        v = arr[a:b:32]
        frame = (len(v) // 10) * 10
        # Approximate decoder load using voiced 20ms slices; most CPU is encoder and scales with duration.
        e = np.mean(v[:frame].reshape(-1, 10) ** 2, axis=1) if frame else np.zeros(1)
        return (b - a) * (
            1.0 + 0.18 * float(np.mean(e > max(float(e.max()) * 0.0025, 1e-7)))
        )

    order = sorted(range(N), key=est, reverse=True) if balanced else list(range(N))
    ctx = mp.get_context("fork")
    counter = ctx.Value("i", 0)
    q = ctx.Queue()
    stamps = "word" if (srt or js) else "none"

    def worker(idx):
        try:
            os.sched_setaffinity(0, groups[idx])
            os.environ.update(
                OMP_NUM_THREADS=str(len(groups[idx])), OPENBLAS_NUM_THREADS="1"
            )
            sys.path.insert(0, str(root / "pydeps_tiny"))
            os.environ["TRANSCRIBE_LIBRARY"] = str(
                root
                / "tools/tiny/transcribe-native-linux-x86_64-cpu-vulkan/libtranscribe.so"
            )
            import transcribe_cpp as tr

            with (
                tr.Model(model, backend="cpu") as m,
                m.session(n_threads=len(groups[idx])) as session,
            ):
                while True:
                    with counter.get_lock():
                        at = counter.value
                        if at >= N:
                            break
                        k = min(batch, N - at)
                        counter.value += k
                    inds = order[at : at + k]
                    vals = [
                        (ctypes.c_float * (parts[ii][1] - parts[ii][0])).from_buffer(
                            pcm, parts[ii][0] * 4
                        )
                        for ii in inds
                    ]
                    opt = dict(
                        language=lang, transcript_style="verbatim", timestamps=stamps
                    )
                    res = (
                        [session.run(vals[0], **opt)]
                        if len(vals) == 1
                        else session.run_batch(vals, **opt)
                    )
                    for ii, r in zip(inds, res):
                        off = round(parts[ii][0] / 16)
                        w = [
                            dict(text=v.text, t0_ms=v.t0_ms + off, t1_ms=v.t1_ms + off)
                            for v in r.words
                        ]
                        if stamps == "word" and r.text.strip() and not w:
                            raise RuntimeError("native timestamps missing")
                        q.put(("result", ii, r.text.strip(), w))
            q.put(("end", idx))
        except BaseException:
            q.put(("error", idx, traceback.format_exc()))

    ps = [ctx.Process(target=worker, args=(i,)) for i in range(W)]
    for p in ps:
        p.start()
    pieces = {}
    finished = 0
    maxpss = 0.0
    maxrss = 0.0
    next_scan = 0.0
    parent = os.getpid()
    try:
        while finished < W:
            if time.monotonic() > next_scan:
                rss = pss = 0
                for pid in [parent] + [o.pid for o in ps]:
                    try:
                        d = {
                            x.split(":")[0]: int(x.split()[1])
                            for x in P(f"/proc/{pid}/smaps_rollup")
                            .read_text()
                            .splitlines()
                            if x.startswith(("Pss:", "Rss:"))
                        }
                        rss += d.get("Rss", 0)
                        pss += d.get("Pss", 0)
                    except OSError:
                        pass
                maxrss = max(maxrss, rss / 1024)
                maxpss = max(maxpss, pss / 1024)
                next_scan = time.monotonic() + 0.5
            try:
                r = q.get(timeout=0.25)
            except queue.Empty:
                if any(p.exitcode not in (None, 0) for p in ps):
                    raise RuntimeError("worker terminated before output")
                continue
            if r[0] == "error":
                raise RuntimeError(r[2])
            if r[0] == "end":
                finished += 1
            else:
                _, i, text, w = r
                pieces[i] = (text, w)
    finally:
        for p in ps:
            if p.is_alive() and finished != W:
                p.terminate()
            p.join()
    if len(pieces) != N:
        raise RuntimeError("incomplete chunk results")
    text = " ".join(pieces[i][0] for i in range(N) if pieces[i][0])
    words = [w for i in range(N) for w in pieces[i][1]]
    if not text:
        raise RuntimeError("empty transcript")
    if any(
        w["t0_ms"] < 0 or w["t1_ms"] < w["t0_ms"] or w["t1_ms"] > len(arr) / 16 + 1000
        for w in words
    ):
        raise RuntimeError("invalid native word times")
    P(str(out) + ".txt").write_text(text + "\n")
    if js:
        P(str(out) + ".json").write_text(
            json.dumps(
                dict(
                    engine="transcribe.cpp-0.6.0",
                    model=model.name,
                    language=lang,
                    duration_s=len(arr) / 16000,
                    text=text,
                    words=words,
                ),
                ensure_ascii=False,
            )
        )
    if srt:
        P(str(out) + ".srt").write_text(subs(words))
    return dict(
        total_s=time.monotonic() - t,
        clip_s=len(arr) / 16000,
        workers=W,
        threads=threads,
        batch=batch,
        native_chunks=N,
        words=len(text.split()),
        timed_words=len(words),
        pss_mib_sampled=maxpss,
        rss_mib_sampled=maxrss,
    )
