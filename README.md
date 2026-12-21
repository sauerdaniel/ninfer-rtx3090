# NInfer RTX 3090 — 290 W / 400K profile

Custom [NInfer](https://github.com/iamwavecut/ninfer-all) fork tuned for running
Mistral 5 Nano on one **RTX 3090 (24 GB, sm_86)** under a fixed **290 W** power limit
and a **400,128-token** context, with routed experts pinned in host RAM.

This repository is based on
[`schlambos/ninfer-nemochonk-3090`](https://github.com/schlambos/ninfer-nemochonk-3090),
which continues [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all)
and the original [NInfer](https://github.com/Neroued/ninfer) project.

Model weights are **not** included. See [Model artifact](#model-artifact) below.

## Profile

- GPU: one RTX 3090, 24 GB usable VRAM, fixed 290 W power limit, CUDA 13 / sm_86
- Model: Mistral 5 Nano MXFP4 `v4` `.ninfer` artifact
- Context: 400,128 tokens; single sequence (`--max-concurrency 1`)
- Routed experts: host resident, `--expert-host-mib 48000` (~46.9 GiB),
  `--expert-lock`, `--expert-cache-adaptive`
- Host cache: `--host-cache-mib 8192`
- Dense weights / head: `--dense-bits mixed --lm-head-q6`
- KV cache: `--kv-dtype fp8`
- Speculation: `--spec mtp --draft-tokens 2 --lookup-ngram 8 --draft-min-p 0.5`
  (validated MTP profile; `--spec none` remains the no-MTP baseline)
- Structured output enabled; bearer authentication required for API routes

Example server flags (the model path, API key, and chat template are deployment-specific):

```text
--model /models/NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer
--model-id mistral5-nano-preview
--host 0.0.0.0 --port 18060
--api-key <secret>
--max-concurrency 1
--max-context 400128
--expert-residency host
--expert-host-mib 48000
--host-cache-mib 8192
--kv-dtype fp8
--expert-lock
--dense-bits mixed
--lm-head-q6
--expert-cache-adaptive
--spec mtp --draft-tokens 2 --lookup-ngram 8 --draft-min-p 0.5
--structured-output
```

## What is in this fork

`main` is the validated baseline (`cdf2cee47` plus selected upstream/fork changes)
with the following changes that passed A/B and quality gates on this profile:

- resume expert prefetch after short same-layer span tails
- SSE2 `stream_copy.h` for table mirror staging
- opt-in dense `--fast-prefill` support (off by default)
- RTX 3090 / 5090 / V100 / RTX 6000 device-profile keys
- fixed-VA disjoint workspace arena aliasing
- delivery route/doorbell launched before forked products
- batched asynchronous expert delivery copies and diagnostics
- 8192-token prompt chunks with elastic-cache borrowing, adapted to the
  fixed-VA workspace arena (port of upstream `0d64a7ee2`)
- AVX2/F16C single-input MXFP4 CPU-expert decode (port of upstream `2f9e760f8`)
- Mistral 5 reasoning-history drop before the current turn and closed-thought
  opened-answer frontend fixes (ports of upstream `f04e119e8` and `965986ff9`)

Changes that regressed cold prefill or long-context decode in this 290 W,
host-pinned profile were intentionally excluded, including the Flashbang ports,
the three-pass radix attention selector, and permanent prompt-span workspace
borrowing. See `git log` for the exact commit sequence and messages.

## Verified results

Measured on the profile above against the validated baseline on the same
artifact and configuration:

| Metric | Baseline | Current `main` | Time change |
|---|---:|---:|---:|
| Cold prefill 4K | 1.198 s | 1.065 s | **−11.1%** |
| Cold prefill 32K | 8.104 s | 7.309 s | **−9.8%** |
| Cold prefill 64K | 16.188 s | 14.887 s | **−8.0%** |
| Cold prefill 128K | 33.384 s | 30.729 s | **−8.0%** |
| Cold prefill 262K | 68.252 s | 62.873 s | **−7.9%** |
| Cold prefill 399K | 109.663 s | 101.481 s | **−7.5%** |

- Warm decode: parity over 4K–128K and 399K (roughly 111.5–121.3 tok/s);
  single-sample 262K variation was 93–99 tok/s across runs.
- Changed-turn TTFT: within roughly 0–5 ms in interleaved stress runs;
  exact repeats within ~1–2 ms.
- Held-out perplexity: **5.831038705569265** — identical to the baseline.
- Quality/recall/agent gates: smoke and streamed tool calls pass, mini quality
  **13/13**, long-context recall **5/5** at 262K and 399K, native agent **2/2**
  with streamed tools and zero errors, Pi/OMP/Hermes client checks pass.
- Resources: VRAM peak 23,632–23,638 MiB; minimum host `MemAvailable`
  ≥20,738 MiB during tests; max sampled draw 291.8 W; max temperature 72 °C;
  startup ~36 s.

### MTP + context lookup profile

With `--spec mtp --draft-tokens 2 --lookup-ngram 8 --draft-min-p 0.5` on the
same build and artifact, target verification remains lossless while decode and
changed-turn generation improve substantially:

| Metric | No MTP | MTP + lookup | Change |
|---|---:|---:|---:|
| Warm decode 4K code/prose | 121.3 / 120.9 tok/s | 127.6 / 117.2 tok/s | +5.2 / −3.1% |
| Warm decode 32K code/prose | 117.3 / 116.2 | 133.6 / 126.8 | +13.9 / +9.1% |
| Warm decode 64K code/prose | 114.4 / 116.5 | 120.8 / 122.8 | +5.6 / +5.4% |
| Warm decode 128K code/prose | 111.5 / 111.8 | 119.2 / 118.3 | +6.9 / +5.8% |
| Warm decode 262K | 93.1 | 120.9 | **+29.9%** |
| Warm decode 399K | 95.0 | 110.6 | **+16.4%** |
| Changed-turn decode 4K–128K | 99–115 tok/s | 130–141 tok/s | **+20–33%** |

Tradeoffs: changed-turn TTFT is ~0–9 ms higher at 4K–128K and ~22–54 ms
higher at 262K/399K; cold prefill is ~0.3–0.8% slower at 32K–399K (4K single
run −4.3%) because MTP adds ~678 MiB of state and reduces the expert cache
from ~15.2 GiB to ~14.5 GiB. MTP gates pass: mini quality **13/13**, recall
**5/5** at 262K and 399K, native agent **2/2** (17 turns, 15 streamed tools,
zero errors), Pi/OMP/Hermes pass; VRAM peak 23,664–23,666 MiB, host
`MemAvailable` ≥16.5 GiB, max sampled draw 291.8 W, temp ≤72 °C.

MTP/lookup/min-p sweep on `edae06aa6` (4K–128K speed plus 262K/399K deep;
all arms 5/5 recall at both depths): fixed-2 remains the best overall setting.
Fixed-1 loses 10–15% deep/changed-turn decode (262K/399K warm 112.6/105.4 vs
124.6/124.0 tok/s); fixed-3 is inconsistent (399K 127.9 but 262K 120.7, changed
100.0 vs 112.9, worse prefill/4K). Adaptive-2 ties fixed-2 deep (124.8/124.7)
but shrinks to 1 draft on some changed turns, lowering changed decode (126.4 vs
146.7 tok/s avg) with no TTFT gain; adaptive-3 mirrors fixed-3. Lookup-8 stays
on: on a 2,362-token copy/edit probe it decodes **233.3 vs 182.0 tok/s**
(+28%, identical correct output). `draft-min-p` stays 0.5: 0 was slower and
0.75 was within noise at deep. Final fixed-2 soak: **421/421 requests**, 0
failed, VRAM 23,612 MiB, max draw 288.7 W, 70 °C.

Not adopted after testing: `--kv-dtype nvfp4` (slower prefill/decode here),
the upstream 4 MiB expert-round copy cap (inconsistent/regressive in our
full matrix), larger 65,536-token spans, a recorded workload-specific
expert profile (no gain), and a dense `--fast-prefill` retest with 8192-token
chunks (64K 15.75 vs 14.65 s; 128K 32.63 vs 30.41 s). The upstream shared
multi-slot recurrent verification-state change (`4ac269347`) is also not needed
for this single-sequence profile: its verification trail fits without replay.

### Small upstream fixes validation (2026-12-20)

On the MTP profile with the AVX2 and frontend ports above: full held-out corpus
perplexity **4.604185084190407** (376,740 scored tokens; `wikipedia_en`
**5.831038705569265**, bit-identical to the no-fix baseline). The AVX2 path
affects only ~0.03–0.19% of expert routes on this profile, so the speed matrix
is parity. Frontend checks: old `reasoning_content` is dropped
(35 vs 35 prompt tokens), `preserve_thinking` keeps it (3,399 tokens), and
`/v1/rerank` returns 200 with Paris ranked first (score 0.9993). Quality mini
**13/13**, smoke/tool calls pass, native agent **2/2** (13 turns, 11 streamed
tools, 0 errors, model wall 50.4 s), Pi/OMP/Hermes pass; VRAM peak 23,668 MiB,
host `MemAvailable` ≥19.9 GiB, max sampled draw 291.6 W, temp ≤70 °C.

### Upstream/fork scan (2026-12-21)

Adopted two new upstream fixes after A/B validation on the production MTP profile:

- **Long-reply tool-call checkpoint** (`c4669d593`, port of upstream `b136c7e47`):
  when a reusable reply reaches its first tool call, its state is saved so a
  continuation whose serialized tool arguments differ can reuse the generated
  reply. In the changed-tool-argument replay test, cached prompt tokens rose from
  **205/3,618 (5.7%, TTFT 1.07 s)** to **3,590/3,618 (99.2%, TTFT 0.13 s)**.
- **Second-bank reclaim before prompt prefetch resume** (`3a9e326f6`, port of
  upstream `58dddbf1a`): a full layer resuming a known prompt order takes back the
  other lent bank before binding rows. Combined speed matrix: cold prefill
  4K/32K/64K/128K **1.118/7.295/14.794/30.712 s**; deep warm decode 262K/399K
  **127.3/124.7 tok/s**; recall 5/5 at both depths; mini 13/13, native agent 2/2,
  Pi/OMP/Hermes and frontend checks pass.

Reviewed and not adopted: the fork's per-request lookup gate (our always-on MTP
profile needs a different MTP-round baseline), NMR1/compressed expert tiers and
32 GB-host/disk paths (this profile pins experts in host RAM with no file misses),
and the fork's prompt-span borrow fixes (our fixed-VA arena borrow is a different
implementation and already validates at 262K–399K). Upstream single-token CPU row
balancing is already represented by this fork's combined decode partition;
SM120-only recurrence changes and non-Mistral families were skipped. Mistral 5
DFlash2 remains unsupported upstream and was assessed as a poor VRAM trade on
this 24 GB/400K profile. Skill and model artifact revisions are unchanged.

## Model artifact

Download separately from Hugging Face:

- `WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all`
- `NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer`
- Size: 61,109,582,336 bytes
- SHA256: `338618b4d8ea0ba27971d6a056d34973370f1146a64d50aefc6ea2430c1f4792`

The weights are governed by the **Mistral 5 Ecosystem Open-Weight License**
(modified MIT, with commercial-license conditions for MaaS businesses or
entities above the revenue threshold), not by the repository's Apache-2.0
license. Review that license before using or redistributing the weights.

## Building

Requirements: CUDA 13 toolkit, GCC 15, CMake, Ninja, and the pinned media
source archives (`scripts/fetch-media-sources.sh` or
`-DNINFER_MEDIA_SOURCES_DIR=/path/to/media-sources`).

```bash
cmake -S . -B build-sm86 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DNINFER_BUILD_APPS=ON \
  -DNINFER_MEDIA_SOURCES_DIR=/path/to/media-sources
ninja -C build-sm86 -j 16 ninfer-serve ninfer-perplexity
```

The binaries are written to `build-sm86/apps/`. The full upstream
documentation for CLI flags, server endpoints, artifacts, and model support is
available at <https://iamwavecut.github.io/ninfer-all/docs/>.

## License and attribution

- NInfer core and this fork: **Apache-2.0**, continuing NInfer and the
  NInfer-3090/fork contributors. See `LICENSE`, `CONTRIBUTORS.md`, and the
  upstream documentation for credits.
- `kernel/ninfer-direct/LICENSE`: **GPL-2.0** (separate bundled component).
- `third_party/` components retain their own licenses and notices.
- No API keys, private host paths, server logs, benchmark outputs, or model
  weights are tracked in this repository.
