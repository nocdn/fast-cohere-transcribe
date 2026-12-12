# Full-size Cohere Transcribe 2.0 on EPYC: streaming v2 (experimental)

Local CPU-only 2B **verbatim text** runner, built around [SPE Labs tstt, 80bf37c](https://github.com/spelabs-ai/tstt/tree/80bf37cd3f38eb57f4d6ce142cf9ebc86f6988e4). This is an independent adaptation for full-size 2B on AVX-512 hardware. It is not stock tstt and is not Nano. It is opt-in: no existing default is changed. See [measurements](BENCHMARKS.md).

### Requirements

* Linux x86-64, AVX-512F/BW/VL/VNNI, AVX2/FMA, GCC and binutils, OpenMP, bash, FFmpeg, Python 3.11+. Rebuild on the target CPU (`-march=native`). Tested with GCC 14.2, Python 3.12, 9 virtual CPUs on AMD EPYC 9V74 (Zen 4) and ~9.7 GiB RAM. No GPU, and no external transcription service is needed. Use trusted, self-contained media files. Enough memory for a 2.15 GB memfd, local BF16 pages, parallel state and streamed mono 16 kHz float32 audio is required.
* Supply your own [CohereLabs/cohere-transcribe-2.0, revision 48365bd](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/48365bd792a8542f8a833ee468c261106a9dc80d) under its license. Required: `model.safetensors`, `config.json`, `generation_config.json`, `processor_config.json`, `tokenizer.json`. Model files, caches, audio and transcripts are **not** distributed.
* One-time preparation only: a Python environment with CPU PyTorch, NumPy, and safetensors. Tested versions: torch 2.15.0+cpu, numpy 2.5.5, safetensors 0.8.0. Build and prepare in a private, writable directory. The pinned model hashes intentionally reject non-identical conversions; do not disable them.

### Usage

```sh
export COHERE_2B_DIR=/absolute/path/to/the/checkpoint
./build.sh
./test-v2.sh
python3 side.py --prepare
./transcribe input.mp4 transcript.txt --lang en
./transcribe polish.wav polish.txt --lang pl
```

The input must be a local file; the output must not exist. Use `--threads 8` (default), or test 1–9 on another host. The first audio stream is decoded, without trimming speech. One-hour maximum per call, no timestamps or alignment head; use a timestamp-capable runner for those. Output must be UTF-8 and is not created until both FFmpeg and the model have completed successfully. During subsequent calls keep the same checkpoint available at `$COHERE_2B_DIR` (or place it at `./model`). No PyTorch import at inference. If you move or replace the checkpoint, rerun preparation, without simultaneous transcription. The side cache is model data; keep it private and do not check it in.

### What changed

* Exact signed-int8 dot products via unsigned activations, row-sum correction, 512-bit VNNI, and small cache-local transposed panels. The main tile uses 24 vector accumulators (12 rows × 32 output channels). Dedicated 4- and 1-row tails plus a generic fallback for unsupported dimensions. No lower-bit model, omitted layers or transcript-specific behavior.
* Up to six independent windows share weight reads during greedy decoding. Prompt processing, self- and cross-attention keys and values, stop tokens, repetition guards and output order stay separate. For recordings of at most 35 seconds the original ungrouped path is retained. Cuts remain the earlier 30–35 second windows, preferring the quietest 100 ms span near the end.
* FFmpeg writes raw float32 samples to the inference process. Long files are split at the same sample indices as v1. As soon as there are enough samples to select the next quiet cut, an encoder worker can start that window. The eight-thread preset uses seven active encoder lanes, each with up to six streams, plus a helper. Lanes can share non-overlapping GEMM output columns and complete attention heads with independent scratch space. Shorter lanes may carry out a bounded amount of shared encoder work before decoding. When a short final wave would otherwise cause a straggler, the pool can prioritise a few lanes to claim those windows earlier, using durations only. Lanes that finish can continue helping the rest. The specialised CLI is single-file; it does not support concurrent transcription calls within one process.
* Attention uses unrolled six-row AVX-512 code while retaining four ordered FP32 partial sums per result. Softmax evaluates 16 independent exponentials at once with the same coefficients and retains the original order of the sum. Decoder projections are packed once in 64-channel panels for the duration of each long recording. The original token embeddings remain available for lookup. In grouped generation, each cross-attention key block is striped by 16 positions; time tails keep the original layout. This accelerates repeated key reads without changing the four-way sum or arithmetic precision.
* The unsigned activation quantizer vectorises the absmax and int8 stores with AVX-512 and preserves the earlier per-row scale and round-to-nearest rule. Independent rows are normalised eight at a time without changing each row's accumulation order.
* Encoder matrices are rebuilt byte-identically from the original BF16 checkpoint and saved Q8 row scales. A 180,606,844-byte private cache stores the remaining weights, scales, row sums and metadata, rather than keeping a second 2.15 GB model on disk. FFmpeg is launched alongside rebuilding; a full pipe can back-pressure decoding until the model is ready. Explicit preparation verifies the canonical Q8 SHA-256 three times; normal calls check the cache digest and source file identity before use. Preparation is separate from inference.
* `src/`, `cli/`, `tests/` and `tools/` contain adapted or unchanged code from the pinned upstream project; see its included MIT license. This kit is limited to this checkpoint and CPU target; it is not a drop-in generic tstt build.


### Reproducing the timing

* Run `python3 benchmark.py input.mp4 --repeats 3` for end-user time including reconstruction and text-file export. No temporary transcript is retained by this measurement command.
* Run `python3 ready.py input.mp4 --repeats 3` for the model-ready measurement, still including FFmpeg, a fresh inference process, loading and text export. The Q8 file is rebuilt once before the clock starts. With `--baseline /path/to/trusted/matched-cut-tstt`, the script alternates the old eight-thread path (float WAV temporary file) and the new eight-thread path (same float32 samples via a pipe). It expects the earlier locally patched binary, not an arbitrary upstream version. Do not point it at an untrusted binary. A hash mismatch is a failed comparison.
* Keep the machine otherwise quiet and the same checkpoint and source media on both sides. The scheduling settings are defaults; leave `EPYC_LANES`, `EPYC_WIDTH`, `EPYC_STRIPE`, `EPYC_FILL` and `EPYC_BIAS` unset. The paired measurements enabled `EPYC_PROFILE=1` for per-lane diagnostics on the candidate, while the standalone wrapper used the default off. On shared hardware repeat measurements; individual runs are sensitive to CPU scheduling, memory contention and frequency.

