# Full 2B v2: CPU benchmark

Tested on nine shared virtual CPUs, AMD EPYC 9V74 (Zen 4), roughly 9.7 GiB of RAM. The input was a 944.8335-second English MP4. These are **elapsed times**, not model-only compute. Every pass starts fresh FFmpeg and inference processes, loads the model and writes the transcript. No GPU, no speech skipping or prefix caching, no reuse of a transcript, no timestamps. The OS page cache was not forcibly cleared. Background contention and clock changes affect results.

| Path | Individual seconds | Median |
|---|---|---:|
| Older matched-cut Q8 control, prior session | 45.38, 40.67, 40.39 | 40.67 s |
| v1 grouped decoder, prior session | 33.43, 33.97, 34.59 | 33.97 s |
| Same control, this session | 43.28, 48.71, 44.94 | 44.94 s |
| v2 with Q8 ready, this session | 27.65, 30.73, 28.20 | 28.20 s |
| v2 standalone wrapper including Q8 restore | 31.73, 32.99, 29.43 | 31.73 s |

**Comparisons.** A single identical Q8 memfd was ready before the timer started on each side in the matched tests. Old and new runs alternated, three each; the old runner used its own tuned eight-thread path and decoded a fresh temporary float32 WAV, while v2 also used eight threads but overlapped the same untrimmed FFmpeg mono 16 kHz float32 PCM with inference. Both transcribed the complete file. The median elapsed reduction was 37.24% vs the contemporaneous control, 30.65% vs the prior 40.67 s reference, and 16.98% vs the prior 33.97 s v1. That is 33.50× real time with Q8 ready and 29.78× real time via the standalone wrapper. The standalone timer includes Python, side-cache validation, reconstructing the in-memory file from the BF16 checkpoint, FFmpeg, inference and TXT export. These are independent runs; the difference between medians is not the cost of reconstruction.

**Preparation and memory.** The same, unchanged one-time conversion and cache generation took 24.96 s in the prior session (16.04 s converting and three SHA-verification passes over reconstructed weights). Conversion alone in this session took 11.94 s; the isolated reconstructions took 0.61, 0.48 and 0.44 s with all three digests matching. The canonical Q8 file has 2,146,686,844 bytes, SHA-256 `b209e03665cf6bbe3451945778721e4a817636b5500727cae1a37786f4bb94e7`. The local side cache has 180,606,844 bytes. Peak inference-process RSS was about 3.83 GiB, compared with 2.54 GiB on the old control. This is not whole-system or converter memory.

## Fidelity and limits

All six labelled concatenations and all full-video checks yielded byte-identical text to the previous matched-cut Q8 runner. The six inputs comprise 115 clips: 27 LibriSpeech English, 32 FLEURS English, 56 FLEURS Polish. Order and 250 ms gaps were unchanged. Scored via Unicode NFKC, case-folding, splitting on non-alphanumerics and word Levenshtein distance.

| Labelled speech | Earlier control | v2 |
|---|---:|---:|
| English (1,160 words) | 38 errors, 3.28% | 38 errors, 3.28% |
| Polish (1,015 words) | 42 errors, 4.14% | 42 errors, 4.14% |

On the video, the Q8 output shared the previous model's one normalized stutter-spelling difference against a separate BF16 transcript (3,106 words); that comparison is **not** a human-labelled WER. Three further short English clips outside the concatenations retained the same one proper-name error over 12 words. No general quality guarantee is implied. No language beyond English and Polish was evaluated.

## Development checks

The initial five-lane streaming approach measured 33.20 s median (33.20, 34.04, 33.04) against 43.03 s in its own comparison, below the requested improvement. Further work included sharing attention heads, aligning query tiles with six-row kernels, cross-attention key packing, reducing the tail when lanes finish at different times, preserving the per-feature reduction order when normalising eight rows together, and AVX-512 activation quantization. The nine-thread version reduced 42.12 s to 31.04 s on a different interleaved series, but missed the stricter original 30.50 s goal. The eight-thread build uses seven lanes and a helper to reduce the final straggler. An isolated 28.90 s pass during earlier screening was **not** used as the headline. Building checks the generic kernels (10,843 cases); `./test-v2.sh` checks normalisation, activation quantisation, decoder panels, attention, cross-attention and softmax against the original operations (8,649 cases).
