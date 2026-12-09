# CPU benchmark

Nine AMD EPYC 9V74 Zen 4 vCPUs, 9.73 GiB available system RAM, Linux; no GPU. The input was one 944.8335-second English video. Fresh process per trial; elapsed time includes opening the MP4, decoding the audio, model preparation, inference and writing the text. Filesystem page caches may be warm.

| Full 2B configuration | Original-video time (s) | Normalized word differences vs BF16 |
|---|---:|---:|
| Stock Transformers BF16, 8 threads, batch 8 | 139.96 (one trial) | Reference |
| Tuned W8A8, 8 threads, batch 8 | 86.77, 87.46, 91.24; **median 87.46** | 0/3,106 |
| Lower-bit GGUF, 4 pinned workers across 9 cores | 82.95, 84.94; **midpoint 83.95** | 3/3,106 |

The tuned result was **1.60× faster** than stock in this comparison (37.5% less elapsed time, 10.8× realtime). The tuned process peaked at 6.51–6.71 GiB RSS after caching. The fast path used ~2.50 GiB sampled aggregate proportional-set size, which avoids double-counting worker-shared pages. These memory metrics are not interchangeable. With TXT, SRT and JSON enabled, a separate original-file run took 87.34 s with the tuned profile (30 chunk spans) and 88.73 s with the fast profile (2,991 native word times).

**Accuracy:** the video has no human reference, so word disagreements there are **not WER**. On 27 LibriSpeech English and 24 FLEURS Polish labeled clips (544/389 normalized reference words), tuned and stock both had 16 English errors (2.94%) and 12 Polish errors (3.08%). The low-memory profile had 15/544 and 12/389. Small subsets, one machine: these are not promises of identical accuracy or optimal speed elsewhere. Normalization: NFKC, case-folding, runs of letters/digits preserving diacritics, word Levenshtein distance.

**Reproduce on your own data:** run the CLI on the same local media with `--profile baseline`, `--profile tuned` and `--profile fast`, fresh process per invocation, same output options; distinguish startup-inclusive from model-ready timing. Use `python3 tools/score_words.py reference.txt hyp.txt` for labeled evaluation. No benchmark recordings, reference transcriptions or model predictions are distributed. See [dependencies and evaluation sources](THIRD_PARTY.md).
