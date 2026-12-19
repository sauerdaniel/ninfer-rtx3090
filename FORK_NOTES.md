# RTX 3090 290 W / 400K profile fork

This repository is a clean fork of
[`schlambos/ninfer-nemochonk-3090`](https://github.com/schlambos/ninfer-nemochonk-3090),
which continues [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all)
(Apache-2.0). Model weights are not included.

## Profile

Target configuration:

- Single RTX 3090 (`sm_86`), fixed 290 W power limit, 24 GiB VRAM
- Mistral 5 Nano MXFP4 `v4` `.ninfer` artifact, 400,128-token context
- 48 GiB pinned host experts, 8 GiB host cache, elastic adaptive expert cache
- `--dense-bits mixed --lm-head-q6 --kv-dtype fp8 --expert-lock --spec none`
- Single sequence (`--max-concurrency 1`)

Artifact (download separately; not redistributed here):

`WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all`
`NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer`
sha256 `338618b4d8ea0ba27971d6a056d34973370f1146a64d50aefc6ea2430c1f4792`

The model weights are under the Mistral 5 Ecosystem Open-Weight License, not
Apache-2.0. Check that license before using or redistributing the weights.

## Branch contents

`main` starts from the fork's `cdf2cee47` baseline plus the following selected
upstream/fork changes that passed A/B validation on the profile above:

- prompt prefetch resume after short span tails
- SSE2 stream copy for table mirror staging
- opt-in dense `--fast-prefill` support (off by default)
- RTX 3090 / 5090 / V100 / RTX 6000 profile keys
- fixed-VA disjoint workspace aliasing
- delivery route/doorbell launched before forked products
- batched asynchronous expert delivery copies and diagnostics
- 8192-token prompt chunks with elastic-cache borrowing, adapted for the
  fixed-VA workspace arena (port of upstream `0d64a7ee2`)

Changes that regressed cold prefill or long-context decode in this 290 W
host-pinned profile were intentionally excluded (Flashbang ports, the
three-pass radix attention selector, and permanent prompt-span workspace
borrowing). See the commit messages for details.

## Verified measurements

Measured on the target profile against the validated baseline
(`cdf2cee47` + selected delivery/profile commits):

| Metric | Baseline | Current `main` | Time change |
|---|---:|---:|---:|
| Cold prefill 4K | 1.198 s | 1.065 s | -11.1% |
| Cold prefill 32K | 8.104 s | 7.309 s | -9.8% |
| Cold prefill 64K | 16.188 s | 14.887 s | -8.0% |
| Cold prefill 128K | 33.384 s | 30.729 s | -8.0% |
| Cold prefill 262K | 68.252 s | 62.873 s | -7.9% |
| Cold prefill 399K | 109.663 s | 101.481 s | -7.5% |
| Warm decode 4K | 120.4–121.4 tok/s | 120.9–121.3 tok/s | parity |
| Warm decode 64K | 114.7–115.2 tok/s | 114.4–116.5 tok/s | parity |
| Warm decode 128K | 111.9–112.5 tok/s | 111.5–111.8 tok/s | parity |
| Warm decode 262K | 98.7 tok/s | 93.1 tok/s* | single sample / noise |
| Warm decode 399K | 94.3 tok/s | 95.0 tok/s | parity |
| Held-out PPL | 5.831038705569265 | 5.831038705569265 | exact |

*Changed-turn TTFT was ~0–5 ms mixed across 64K/128K interleaved stress runs;
exact repeats were within ~1–2 ms. VRAM peak was 23,632–23,638 MiB; minimum
host headroom during tests was >=20.7 GiB; max sampled draw 291.8 W; max temp
72 °C.

Quality gates passed: smoke/tool calls, mini quality 13/13, long-context
recall 5/5 at 262K and 399K, held-out PPL exact, native agent 2/2, and
Pi/OMP/Hermes verifier smokes.

## Build

Requires CUDA 13 / sm_86, CMake + Ninja, and the pinned media source archives
(`scripts/fetch-media-sources.sh` or `-DNINFER_MEDIA_SOURCES_DIR=...`). Example:

```bash
cmake -S . -B build-sm86 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DNINFER_BUILD_APPS=ON \
  -DNINFER_MEDIA_SOURCES_DIR=/path/to/media-sources
ninja -C build-sm86 -j 16 ninfer-serve ninfer-perplexity
```

## Licensing

Repository root and core engine: Apache-2.0. `kernel/ninfer-direct` carries
its own GPL-2.0 `LICENSE`, and `third_party/` components retain their own
licenses. No API keys, private host paths, server logs, or benchmark outputs
are tracked in this repository.
