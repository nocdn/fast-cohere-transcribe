# fast-cohere-transcribe

Local CPU inference for **Cohere Transcribe 2.0**. This repository contains separate runners for the full 2B model and Nano.

| Model | Tuned runtime on the same 15:45 recording | Setup |
|---|---:|---|
| Full 2B | **87.46 s** | [Setup below](#full-2b-tuned-profile-default) · [Benchmark](BENCHMARK.md) |
| Full 2B (EPYC, experimental, text only) | **31.73 s** | [Setup](epyc-2b/README.md) · [Benchmark](epyc-2b/BENCHMARKS.md) |
| Nano | **12.03 s** | [Setup](nano/README.md) · [Benchmark](nano/BENCHMARK.md) |

These are fresh-process wall times on the same nine Zen 4 vCPUs. Compare each runner against its own stock model for accuracy; Nano and 2B are separate checkpoints. The full 2B path matched its stock BF16 transcript on this recording after word normalisation. Models and local recordings are not included. The opt-in EPYC runner also measured **28.20 s** with Q8 weights ready, 30.7% less time than the prior 40.67 s matched benchmark. Its text was identical to the prior Q8 build on the video and 115 labelled English and Polish clips. Use the default runner for timestamps.

## Full 2B tuned profile (default)

Tested on Linux x86-64 with AMD Zen 4 AVX512F/BW/BF16/VNNI, GCC with OpenMP, FFmpeg, Python 3.12 and working unprivileged user/network namespaces (`unshare -Urn`). Uses roughly 6.5–7.5 GiB RAM here. Other CPUs, OSes and PyTorch versions are unverified.

```sh
python3.12 -m venv venv
venv/bin/pip install 'torch==2.15.0+cpu' --index-url https://download.pytorch.org/whl/cpu
venv/bin/pip install 'https://github.com/huggingface/transformers/archive/99072df78023800debf516bf7f37b92ba39ebfeb.tar.gz' 'safetensors==0.8.0' numpy
python3.12 tools/bootstrap.py tuned
./tools/build_kernels.sh
./transcribe_2b input.mp4 outputs/result -l en --srt --json
```

Use `-l pl` for Polish, or another language supported by the upstream model. The second positional argument is an output **prefix**. The command always writes `.txt`; `--srt` and `--json` are optional. Existing requested files are refused unless you pass `--force`. The tuned profile returns genuine audio-window timestamps, **not** word timings. Use `--profile baseline` to compare with unmodified BF16 generation.

The first run can prepare weights in memory. To avoid repeating quantization, build the optional 2.13 GB local safetensors cache once (no audio needed):
```sh
tools/offline venv/bin/python tools/hf.py --model models/2b --mode int8+fuse+dec+vnni+head+row+greedy+split+nhwc --threads 8 --packed-cache models/prepared-int8 --build-cache --prepare-only --out /dev/null en=unused
```

## Fast profile: lower RAM and word timings

This alternative uses a separately downloaded, checksum-pinned native GGUF runtime and model. It requires distro `/usr/bin/python3` with NumPy (Python 3.12+ for the bootstrap script), FFmpeg and util-linux. The tuned profile's Torch installation is not needed.

```sh
python3.12 tools/bootstrap.py fast
./transcribe_2b input.wav outputs/words --profile fast -l pl --srt --json
```

On the same recording this took about **84 seconds**, used ~2.5 GiB aggregate proportional memory and differed by three normalized words from BF16. It produces model-estimated word times, not manually verified alignments.

## What runs locally

The tuned path uses oneDNN INT8 matrix products, AVX512 decoder and normalization kernels, fused encoder projections, a cached encoder-to-decoder projection and batched greedy decoding. The fast path keeps pinned workers alive, shares PCM and balances chunks without crossing native segment boundaries. All 48 encoder and 8 decoder layers remain active. Weight/runtime downloads use pinned SHA-256 checks; the inference subprocess runs without a network interface. This is an independent project, not an official Cohere release.

`COHERE_2B_PYTHON` can point to an existing compatible Torch environment; `COHERE_2B_MODELS` can point to the models directory. Run `python3 -m unittest discover -s tests -v` for the lightweight smoke tests. See [third-party notices](THIRD_PARTY.md).
