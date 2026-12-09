# Cohere Transcribe 2.0 Nano: CPU benchmark
**Recommended text profile: 12.03 s to transcribe a 15:44.8335 MP4.** On this machine that is 78.6× real time, 3.43× faster than the best unmodified BF16 configuration and 5.39× faster than the 8-thread Rust rerun. All 24 encoder and four decoder layers run. This is Nano, not the 2B.

| Actual fresh-process MP4 → output | Wall seconds | Notes |
|---|---:|---|
| Original Rust/libtorch, 6/8 threads | 69.83 / 64.86 | FFmpeg decode included, 1 sample each; ~3.5 GiB child peak RSS. Previously 55.72 s for six threads starting from **WAV**; not directly comparable. |
| Official Nano BF16, 8 threads, batch 30 | 40.92, 41.65 (midpoint 41.28) | Same offline CLI, decoding overlapped with imports, writes TXT. ~4.3 GiB peak RSS. |
| Tuned local profile, 8 workers, batched C decoder | 12.16, 12.03, 11.69 (median **12.03**) | 1.73–1.76 GiB max RSS. **1/3112** normalized video word edits. |
| All 24 acoustic blocks + decoder in C (frontend/subsampling still uses PyTorch) | 12.03, 10.83, 11.76 (median **11.76**) | 1.24–1.32 GiB max RSS; 3/3112 edits. |
| Tuned text + window SRT + JSON | 11.87 | 30 ordered true model windows, 0–944,834 ms. These are **not word times**. |
| Native GGUF Q4_K_M + true word alignments + SRT + JSON | 30.25 | 2,996 estimated word intervals; 90–944,610 ms; 1.65 GiB sampled summed PSS; 5/3112 edits. |

All timed final entry-point calls were made from outside the project and waited through FFmpeg, model loading, computation, writing outputs and process exit. They are fresh **processes**, not a promise about cold cloud startup or kernel disk-cache flushes. The files may be in the OS page cache. One-time model preparation/download (481 MB safe cache; separately 482 MB for native-C) is excluded, not silently treated as part of every transcription. The optional native path reports PSS for its full process tree when using multiple processes; single-process runs report RSS and these are not the same metric. Wall-clock noise on this VM matters; do not treat tiny differences as stable across machines.

## Quality
The full video lacks a human transcript. The single default-vs-official difference was one omitted repeated word; disagreement is not WER. SRT intervals verified monotonic and in range, not judged against manual word timestamps. WER used lowercased Unicode NFKC alphanumeric word sequences; punctuation/hyphens/apostrophes split, Polish accents preserved, no semantic or numeral rewriting. Levenshtein edit counts divided by total human reference words.

| Runner | English errors/words | Polish errors/words |
|---|---:|---:|
| Official BF16 | 48/1160 (4.14%) | 82/1015 (8.08%) |
| Tuned | 49/1160 (4.22%) | 82/1015 (8.08%) |
| Native-C | 47/1160 (4.05%) | 86/1015 (8.47%) |

115 public reference clips: initial 27 LibriSpeech English (544 words) + 24 FLEURS Polish (389); then 32 English and 32 Polish FLEURS clips (616 and 626 words), collected **after** selecting the recommended configuration. New FLEURS selections start at row 105 and skip duplicate normalized references, including any already used for that language. Clips were concatenated by language and subset with 0.25 s gaps (the first four concatenations also included a final 0.25 s silence), then each runner did its own regular energy-boundary splitting. This is a small reading-speech test, not proof of model quality across languages, noise, calls or all recording lengths. The tests are fresh relative to tuning, not asserted unseen during original model training. On the 64 new clips the recommended runner matched the original error counts: 30/616 English, 58/626 Polish. On the initial 51, BF16 achieved 18/544 English and 24/389 Polish, versus 19/544 and 24/389 for tuned. Difference across all 2,175 words: one additional net word edit, not “zero loss.”

## What worked
1. The stock eight-thread BF16 model became faster when the 30 real acoustic splits shared a decoder batch; six-thread unbatched results are not a fair upper bound for the reference. Initial stock B8 took ~53.7 s through generation; B30 and overlap were both kept on the matched CLI.
2. OneDNN dense W8A8 encoder projections, per-output weight scales and dynamic per-row input scales, fused gate/up and QKV, original BF16 residuals, attention and depthwise layers. Reducing padded encoder frames and avoiding Transformer-level per-token calls mattered.
3. A new single-call autoregressive C decoder: preallocated self/cross caches, fused QKV and gate/up, AVX-512 VNNI packed GEMM, BF16 attention over all original heads; the decoder itself took around 2 s on the 30 video chunks. Re-ranking a quantized top-eight shortlist with **unquantized** BF16 tied vocabulary weights improved video agreement almost for free.
4. Prepared verified safetensors, mmap-backed weights, lightweight inference without importing Transformers, streaming local PCM during startup, and **eight single-thread encoders over independent original chunks**. A single eight-thread encoder took ~20 s end-to-end; 4×2 took ~15 s and 8×1 brought it to the numbers above. The decoder still uses eight threads.
5. An optional full native acoustic search: eleven hand-unrolled AVX-512 VNNI register tiles with fused dequantization, hand-written normalization/rotary attention, temporal depthwise convolution and vectorized gating, one native call for all 24 blocks. A one-time natively packed checkpoint removes 192 run-time encoder transpositions. Its small speed/quality differences are reported rather than quietly swapping it in.

## What didn't beat the recommendation
- Independent transcribe.cpp and CrispASR GGUFs (Q4, Q8, single process and 2/4 workers, some 2-chunk decoder batches). Full Q4 text with four workers took ~27.9 / 30.1 s. Q8 was slower on the 156 s screening clip; Q4 is still useful for true word times.
- Independent three-graph 4-bit ONNX Runtime export with persistent cross- and self-attention cache: 12.59 s (3 workers × 3 threads) or 16.53 s (8 threads × 1) on the 156 s English fixture including setup, versus ~4–5 s for text-optimized local CPU. Not promoted.
- Experiments pinned/varied single-thread, multithread, multi-utterance fusion and ragged grouping, batch sizes 8 and 30, matrix prepack hints, separate original BF16 decoder attention, feedforward and vocabulary weights, BF16 acoustic block halves and outlier-safe FFN projections. Whole BF16 acoustic restoration with the C decoder is an opt-in numerical control; it added time and did not win every language.
- Dense kernel microbenchmarks beat oneDNN on several Nano shapes, but replacing every projection in Python didn't reliably translate; only complete end-to-end measurements determined candidates. Likewise, 9 encoding threads did not reliably beat 8. No claim of a global optimum.

**Hardware**: AMD EPYC 9V74, Zen 4 with AVX512 BF16/VNNI, 9 visible vCPUs, 9.73 GiB RAM, no accelerator. **Software**: Linux x86-64, FFmpeg, GCC/OpenMP, Python 3.12, PyTorch 2.15.0+cpu, pinned Transformers 5.27.0.dev0. No external inference; published model/runtime downloads only. See README.md for exact invocations, THIRD_PARTY.md for source/license links and nano-benchmark.json for machine-readable aggregates.
