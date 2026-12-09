import re, unicodedata


def words(s):
    return re.findall(
        r"[^\W_]+", unicodedata.normalize("NFKC", s).casefold(), re.UNICODE
    )


def dist(a, b):
    d = list(range(len(b) + 1))
    for i, aw in enumerate(a):
        u = [i + 1]
        for j, bw in enumerate(b):
            u.append(min(u[-1] + 1, d[j + 1] + 1, d[j] + (aw != bw)))
        d = u
    return d[-1]


def score(ref, hyp):
    a, b = words(ref), words(hyp)
    n = dist(a, b)
    return n, len(a), 100 * n / max(1, len(a))
