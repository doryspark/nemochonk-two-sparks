# Why the MXFP4 experts compress

A 4-bit value has only 16 possible codes. On this checkpoint, the useful question is **which of those codes can occur at a given position?** In a W2 column whose 1,536 entries all have zero magnitude, only two codes occur. R04 tells the decoder where these columns are, then preserves the sign of every zero.

The [original Mistral revision](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/9f04c09b0444936bcae65aff4709310582a5650a) is the reference throughout. The census covers 36 routed text layers with 512 experts each. We exclude draft experts, shared experts, vision and dense weights unless explicitly stated. MoE ordinals start at one. L05, L16 and similar labels are the checkpoint's layer IDs.

## The zero-column census

An expert maps 1,536 inputs through W1 to 7,168 intermediate channels. W2 maps those channels back to 1,536 outputs. We count a channel when **every** FP4 code in its W2 column passes `(code & 7) == 0`. This accepts both +0 and −0. A tiny nonzero value disqualifies the column. This is a structural property of the released weights. It cannot identify when or why the zeros arose during training or conversion.

| Routed text layers | All-zero W2 columns | Share of channels | Nominal paired size |
|---|---:|---:|---:|
| First 16 (L05–L40) | 21,891,505 | 37.281% | 33.2733 GiB |
| Last 20 (L42–L86) | 254,198 | 0.346% | 0.3864 GiB |
| All 36 | 22,145,703 | 16.762% | 33.6597 GiB |

![Layer-by-layer W2 zero-column share above the corresponding fraction of expert bytes saved](experts.svg)

The peak is L16, the sixth MoE layer. Across its 512 experts, **75.65%** of W2 columns are zero. An earlier raw-code census counted 17,009,593,194 negative zeros among 34,015,799,808 zero-column entries across all 36 layers. The negative share is 50.005%. Dropping those signs would prevent an exact byte-for-byte reconstruction.

The layer count and the absence of fully dead 32-channel groups agree with the Flash observations attributed to [Aktor Lab](https://x.com/lasse_ai/status/2134574528747774328) in [the Basalt discussion](https://github.com/jesdga95/basalt/issues/3690). The table above comes from our own packed masks. The Basalt thread also discusses a separate Nano scan and a different activation quantizer.

### What 33.27 GiB measures

For each zero W2 column, count its 1,536 weights and a further 1,536 weights in the corresponding W1 row. At 4 bits per weight plus an 8-bit scale shared by 32 weights, the nominal paired size is 3,072 × 4.25 / 8 = **1,632 bytes**. Multiplying by 21,891,505 gives 33.2733 GiB in the first 16 layers.

Three qualifications matter.

1. The W1 row can contain real, nonzero weights. The pairing estimates the original footprint of both sides of a channel.
2. Scale sharing, alignment, live-channel indices and kernel layout determine how much a compact runtime would actually save. Of 4,128,768 aligned groups, 1,703,285 mixed zero and live columns, and **zero groups were entirely dead**.
3. R04 already compresses zero columns. Adding 33.27 GiB to its measured savings would double count data. The published engine retains all channels.

## Reversible coding and the byte budget

The [CPU table builder](../packing/header.cpp#L51-L75) creates a 7,168-bit mask per W2 matrix. The [warp encoder](../packing/warp.cu#L7-L10) selects a dedicated two-symbol table for these positions. Other weights select a table using the E8M0 scale. The [decoder](../engine_v4/codec.hpp#L109-L119) reads the same mask. Each zero-column entry costs roughly one sign bit before metadata, alignment and state overhead.

| Stored stream | Original GB | Packed GB | Saved |
|---|---:|---:|---:|
| W1 FP4 | 101.469 | 98.543 | 2.88% |
| W2 FP4 | 101.469 | 86.206 | 15.04% |
| W1 E8M0 | 6.342 | 1.674 | 73.61% |
| W2 E8M0 | 6.342 | 0.829 | 86.92% |
| Record directories | 0 | 0.00236 | — |
| **Text experts** | **215.621** | **187.255** | **13.1554%** |

Decimal GB are used here. The totals include segment padding, coding tables and a 128-byte directory per expert. The external shard indices are excluded. The two FP4 streams saved **18.19 GB**. Scale streams saved another **10.18 GB**. Including directories, the effective cost per text-expert weight fell from 4.25 to 3.69089 bits. This number describes storage, not a new quantization level.

### How much does the mask explain?

The first 12 MoE layers account for 81.47% of W2 byte savings. Their W2 matrices contain 54.95% individual zeros, compared with 11.08% in the remaining layers. A zero element alone does not imply a zero column.

An earlier full symbol census estimated the cost of signed FP4 codes under two empirical models. For each matrix, bin symbols by exact scale, then split each bin by whether the paired W2 column is all zero. Each bin contributes the sum of count × log₂(bin size / count) over present symbols. For W1 the corresponding W2 flag applies to the paired row. The historical script floored each matrix total and subtracted one bit, with a floor of zero. The [layer data](../results/experts/layers.csv) retain these totals as `scale_bits` and `scale_and_mask_bits`.

| FP4 values only | GB |
|---|---:|
| Original nibbles | 202.937 |
| Empirical cost given scale | 188.127 |
| Empirical cost given scale and zero-column flag | 182.946 |
| Actual packed W1 and W2 streams | 184.749 |

The conditional estimate drops by about 5.18 GB. The actual streams are about 0.03553 bits per value above the second estimate. That reference assumes free side information and exact conditioning. R04 uses coarser tables and stores decoding metadata. This comparison does not establish a universal entropy bound or an isolated 5.18 GB saving in the runtime.

## Matched comparison with PTWM and Zstandard

We selected one expert per layer with a fixed hash before comparing sizes. The 36 records contain 421,134,336 raw bytes, about 0.195% of the routed text experts. We checked the stored hashes before and after R04 decoding and verified the PTWM and Zstd round trips byte for byte.

| Codec | Encoded bytes | Saved | Median CPU time per expert | Pooled decoded GB/s |
|---|---:|---:|---:|---:|
| R04 | 366,556,672 | 12.96% | 53.26 ms | 0.167 |
| [PTWM 1.1.0](https://pypi.org/project/ptwm/1.1.0/) | 376,463,910 | 10.61% | 35.02 ms | 0.296 |
| [Zstandard 1.5.5](https://github.com/facebook/zstd/releases/tag/v1.5.5), level 1 | 378,187,900 | 10.20% | 10.49 ms | 1.100 |

R04 used fewer total bytes in all 36 pairs. It saved 2.63% relative to PTWM's encoded size. The first 12 layers contributed 77.54% of this gap. R04's W2 stream was smaller for every sample. PTWM's scale payloads were smaller for both matrices on every sample. Future work could test more expressive scale prediction against the cost of random GPU access.

**CPU trade-off.** Zstd decoded fastest in this test. The CPU host exposed four logical Skylake cores. R04 used four OpenMP threads, PTWM a four-thread Rayon pool, and Zstd one native call. Each time is a median of three calls after a checked warm-up. Python boundary crossing and output materialization are included. Disk I/O and external hash checks are excluded. The median column summarizes the 36 record medians. Pooled throughput divides total decoded bytes by their summed median times. Scheduling and copy paths differ. No GPU speed ranking follows from this table.

**Configuration.** The sample ID is the integer SHA-256 digest of ASCII `nc422-eval-v1-{k}` modulo 512, where k is the zero-based MoE ordinal. PTWM used its native Rust core with production packed-value and scale-block chains, method hint 3, payload hash and plane CRC enabled. The measurement loaded the wheel's chain builders directly and supplied dtype IDs 31 and 13. Zstd used one frame per expert. The [paired table](../results/experts/paired.csv) includes the full container in `ptwm_B`. Its lowercase p-prefixed columns count individual plane payloads. R04 columns W1, W2, S1 and S2 include segment padding but exclude the directory. This is one configuration per alternative on one model.

## Why compaction can change an answer

For a finite hidden value and an all-zero W2 column, the direct contribution to the final matrix product is zero. However, [R04 quantizes hidden activations in groups of 32](../engine_v4/kernels_v4.cu#L1110-L1126). A value can influence its neighbors' scale before the multiply. Packing live channels together can also change their neighbors.

We used four real expert records and the same 128 synthetic input vectors for each. The CPU simulation uses NumPy 2.3.5, seed 422, standard normal FP32 inputs, block-32 MXFP8, decoded MXFP4 weights and capped squared ReLU. For each trial we held W2 and the final matrix multiplication shape fixed. Every zero W2 column in these four experts had a nonzero paired W1 row.

| Change to the intermediate values | Expert output vectors with any numerical difference |
|---|---:|
| Zero the dead positions after quantization | 0 / 512 |
| Zero them before quantization, preserving positions | 0 / 512 |
| Gather live channels, pad to 32, quantize and scatter back | **491 / 512** |

The relative L2 difference for each regrouped output matrix ranged from **1.69 × 10⁻⁷ to 5.35 × 10⁻⁷**. Counts detect any change, however small. These are four experts reusing 128 inputs. No end-to-end model quality change was measured. The experiment isolates activation grouping, omitting W2 repacking and any change in summation order. See [all 12 measurements](../results/experts/regroup.csv).

## Comparison with related work

The closest comparisons depend on which bytes are eligible for compression.

| Work | What it measures | Connection to this experiment |
|---|---|---|
| [Low-precision ZipNN, §4.4](https://arxiv.org/html/2508.19263v1) | The tested bit rearrangement did not usefully compress the FP4 data stream. The authors found savings in scales. | R04 conditions on both the scale and the exact W2 column structure. The checkpoints and coding methods differ. |
| [DeepSeek V4.1 Flash CSF](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-lossless-CSF) | The published scale encoding reduced 16.99 GB to 2.84 GB while retaining packed FP4 weight bytes. | This is a useful scale-only design. A comparison of whole-model percentages would mix different eligible tensors. |
| [Lossless Compression of NVFP4 Expert Scales](https://arxiv.org/html/2612.19178v1) | The authors measured the capacity and throughput trade-off relative to a working uncompressed serving baseline. | R04 lacks an equivalent full, uncompressed two-node baseline. A controlled per-layer replay would help quantify overhead. |
| [Approaching Shannon Bound](https://arxiv.org/abs/2606.15789) and [ZipServ](https://arxiv.org/abs/2603.17435) | GPU-aware formats and integration of decompression with matrix operations. | These are precedents for compute-aware compression. Their reported speedups do not measure this model or GB10 setup. |

For a different deployment strategy, [TTGAI's single-B300 build](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300) narrows early expert layers using an energy proxy, repacks W2 and converts eligible dense projections to MXFP8. Its end-to-end results combine those changes. They cannot isolate the effect of removing exact-zero columns.

## Reproduce the checks

Run `python3 tools/expert_report.py` for aggregate numbers without model files. Add `--svg docs/experts.svg` to regenerate the chart. [The tests](../tests/test_experts.py) reconcile the layer tables with the published packing tariff.

For local reproduction with two trusted, previously verified [R04 shards](setup.md), set `SHARD_ROOT` to their parent. The mask scan uses only Python and reads the existing W2 bitmaps. The numeric probes require the compiled CPU decoder. The paired run additionally needs libzstd and PTWM 1.1.0 with its Python dependencies. The regrouping run uses NumPy. Run from the repository root.

```sh
mkdir -p build
python3 bench/expert_probe.py masks "$SHARD_ROOT/node1" "$SHARD_ROOT/node2" > build/masks.csv
g++ -O3 -std=c++17 -fopenmp -fPIC -shared bench/expert_decode.cpp -o build/expert_decode.so
OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4 python3 bench/expert_probe.py paired "$SHARD_ROOT/node1" "$SHARD_ROOT/node2" > build/paired.csv
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 python3 bench/expert_probe.py regroup "$SHARD_ROOT/node1" "$SHARD_ROOT/node2" > build/regroup.csv
```

The mask scan returns per-expert counts and lengths. It does not repeat the raw sign and entropy census. The public probe imports the installed PTWM package. The original test harness used its native wheel without importing PyTorch. CPU timings and small numerical differences may vary with the host and numerical libraries.

For this update we replayed the probe with a read-only in-memory adapter for the two remote shard files and the original PTWM wheel bridge. All 18,432 mask counts and segment lengths reconciled at layer level. All 36 paired byte counts and all 12 synthetic probe rows matched the published results. We retained the original CPU timings. The installed-package import path and local two-directory setup were not exercised together on the complete checkpoint.
