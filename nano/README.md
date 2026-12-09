# Fast local Cohere Transcribe 2.0 Nano on Zen 4
This is the original **CohereLabs/cohere-transcribe-2.0-nano**, approximately 456M parameters, not the 2B, an API, or a distilled substitute. It keeps all 24 acoustic encoder and four text decoder layers. The optimized path uses the actual pretrained model, but quantization and numerical kernels can change words. See [timings and quality results](BENCHMARK.md).

## Setup
Run these commands from the repository’s **nano/** directory (not the repository root).
Tested on Linux x86-64 with AVX512F/BW/BF16/VNNI (AMD EPYC Zen 4), GCC/OpenMP, glibc libmvec, FFmpeg, util-linux unshare, Python 3.12. Local CPU inference runs with its own network namespace and offline flags. The downloads below fetch only public dependency/model files. The default needs ~1.8 GiB measured peak RSS at eight threads on the benchmark; preparation and other profiles can need more. The first 912 MB checkpoint is reused to construct a **481 MB** safetensors cache once.
```sh
python3.12 -m venv venv
venv/bin/pip install 'torch==2.15.0+cpu' --index-url https://download.pytorch.org/whl/cpu
venv/bin/pip install 'https://github.com/huggingface/transformers/archive/99072df78023800debf516bf7f37b92ba39ebfeb.tar.gz' 'numpy==2.5.5' 'safetensors==0.8.0' 'tokenizers==0.23.3'
python3.12 tools/bootstrap.py tuned
./tools/build_kernels.sh
tools/offline venv/bin/python tools/lite_prepare.py models/nano models/lite.safetensors
./transcribe_nano input.mp4 results/transcript -l en --srt --json
```
The second argument is an output prefix; the CLI refuses to overwrite requested files unless given `--force`. Choose `-l pl` for Polish. `NANO_PYTHON` and `NANO_MODELS` can point at a compatible interpreter and models directory. The inference process has no network access. For unsupported CPUs use another implementation; these kernels explicitly require the advertised ISA. The 14 model languages are supported by the CLI; only English/Polish were evaluated in this experiment. Text is verbatim-style greedy output; there is no streaming recognition UI, diarization or silence detector.

The compiler and libc must support the instructions used in the native sources; compilation is for the local CPU, not a universal binary. A host/container must allow unprivileged user + network namespaces. The wrapper intentionally fails rather than silently using networked inference when they are disabled.

## Alternative profiles
- `--profile reference`: official Transformers/BF16 baseline, all acoustic features and standard greedy generation, up to 30 chunks per batch (the strongest measured stock setup). The default and reference SRT/JSON use **real audio-window** intervals, not word timings.
- `--profile bf16-encoder`: restore unquantized original BF16 dense acoustic projections and use the fused decoder. Slower, a useful quality comparison. No extra weights to download.
- `--profile native-c`: alternative full acoustic encoder and autoregressive decoder in C, with eight concurrent native-length chunks. Uses the same checkpoint, not GGUF. Before first use: `tools/offline venv/bin/python tools/pack_native.py models/lite.safetensors native-policy.json models/lite-native.safetensors`. This requires about another 485 MB. See benchmark for the small speed/word tradeoff.
- `--profile word-times -l en --srt --json`: **real estimated word intervals** from the separate transcribe.cpp v0.6.0 native Q4_K_M alignment head. Install its dependencies separately with `python3.12 tools/bootstrap.py word-times`; this route uses system `/usr/bin/python3` with NumPy and does not require Torch. It is slower than the text-optimized default; no claim of manual timestamp accuracy.

In long files the pipeline streams local PCM while loading model weights, splits only at the checkpoint's energy-minimum boundaries, runs independent encodes across cores and decodes up to 30 chunks together. It emits output after inference; the full input never has to be uploaded. True short-file end-to-end latency includes interpreter and model startup. No OS page cache purge was performed in the reported repeated timings. There is no claim of hardware-independent or globally optimal performance.

## Reproduce the measurements
The long-form test media is not redistributed. To measure fresh processes on your own recording, run:
```sh
venv/bin/python -m unittest discover -s tests -v
venv/bin/python tools/bench_media.py input.mp4 --profile reference --reps 3
venv/bin/python tools/bench_media.py input.mp4 --profile tuned --reps 3
```
To reproduce the public quality subsets, run `python3 tools/eval_subset.py all` (uses Hugging Face's public datasets server to retrieve the recordings, **not** for inference). It checks the original dataset revisions, exact clip IDs and order, audio lengths and PCM digests, normalized reference digests and word counts. Example:
```sh
venv/bin/python tools/bench_media.py eval-data/fixture-en.wav --lang en --profile tuned --reps 1 --reference-text eval-data/fixture-en.txt
```
Repeat for the other fixture names in [eval_ids.json](eval_ids.json); add word errors across each language, then divide by that language's total reference words. Use `--profile reference` for BF16 comparison. The CLI does not supply a human reference for arbitrary recordings; comparing one model's transcript to another measures **disagreement**, not WER.

**Optional CPU experiments.** From this directory and after the normal setup:
- `tools/offline venv/bin/python tools/micro_dense.py 1` checks candidate VNNI register tiles against oneDNN, then writes a shape policy under `results/`. Change the thread count to benchmark a different allocation. Use `tools/pack_native.py` with a chosen policy to test it through the native-C profile rather than relying on a kernel-only win.
- `tools/offline venv/bin/python tools/precision_pack.py` builds an optional BF16 overlay for decoder attention, feed-forward, vocabulary and a fixed subset of acoustic down-projections, outside the regular setup. Explore with `tools/offline venv/bin/python tools/lite.py --help`. The recommended public profile uses neither this overlay nor the external GGUF model.
