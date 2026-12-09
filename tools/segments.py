"""Quiet-window segmentation and subtitle rendering utilities."""

import numpy as np


def spans(x):
    s = 0
    n = len(x)
    res = []
    chunk = 35 * 16000
    window = 1600
    while s < n:
        if s + chunk >= n:
            res.append((s, n))
            break
        lo = s + chunk - 5 * 16000
        hi = s + chunk
        a = x[lo : hi - window].reshape(-1, window).astype(np.float64)
        best = int(np.argmin(np.einsum("ij,ij->i", a, a)))
        split = lo + best * window
        res.append((s, split))
        s = split
    return res


def fmt(ms):
    ms = max(0, int(ms))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def subs(w):
    groups = []
    row = []
    for z in w:
        if row and (
            z["t1_ms"] - row[0]["t0_ms"] > 5200
            or sum(len(a["text"]) + 1 for a in row) + len(z["text"]) > 76
            or (row[-1]["text"].endswith((".", "?", "!")) and len(row) > 3)
        ):
            groups.append(row)
            row = []
        row.append(z)
    if row:
        groups.append(row)
    return (
        "\n\n".join(
            f"{i + 1}\n{fmt(r[0]['t0_ms'])} --> {fmt(max(q['t1_ms'] for q in r))}\n"
            + " ".join(q["text"] for q in r)
            for i, r in enumerate(groups)
        )
        + "\n"
    )
