"""Normalized word-level edit distance. A real reference is required to call it WER."""

from pathlib import Path as P
import argparse
from metric import score

a = argparse.ArgumentParser(description=__doc__)
a.add_argument("reference", type=P)
a.add_argument("candidate", type=P)
q = a.parse_args()
ed, n, p = score(q.reference.read_text(), q.candidate.read_text())
if not n:
    raise SystemExit("Reference has no normalized words")
print(f"{ed}/{n} normalized word edits ({p:.3f}%).")
