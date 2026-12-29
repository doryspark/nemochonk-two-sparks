# R04 · How the two nodes share the model

The original tensors occupy about 258.26 GB. Even before allocating any inference buffers, that leaves less than 3 GB across both hosts. The design uses different representations for weights with different access patterns.

```mermaid
flowchart TD
  M[Original checkpoint] --> P[Pack and verify tensor bytes]
  P --> S1[Shard 1]
  P --> S2[Shard 2]
  S1 --> N1[Node 1 · GB10]
  S2 --> N2[Node 2 · GB10]
  N1 <-->|RoCE v2 and TCP control| N2
  A[Chat client] --> H[Local HTTP adapter]
  H -->|SSH to loopback RPC| N1
```

## Weight format

The [expert study](experts.md) measures the impact of exact-zero columns and compares stored bytes against PTWM and Zstandard. The [engineering notes](engineering.md) trace the trade-offs from packing to serving.

Each routed expert contains two MXFP4 matrices and their scales. The packed input record holds 11,698,176 bytes. A 128-byte directory stores four signed segment lengths. Negative lengths indicate raw data. Compressed segments use 32 interleaved rANS states per stream, with 336 streams for a matrix and 42 for its scales. Decoding restores the scale symbols first. The weight decoder uses them to select the frequency table for each group.

BF16 blocks store sign and fraction separately from exponent deltas. Each 128-value group retains enough bit planes to reconstruct every exponent. The CPU decoder preserves the exact BF16 bit pattern. MTP banks store their matrix bytes directly and compress the scales.

See [the packing kernels](../packing/warp.cu), [the BF16 transform](../packing/codec.cu) and [the inverse codec](../engine_v4/codec.hpp).

## Startup and decode

1. The plan generator converts tensor and block metadata into one binary plan per node. The loader verifies packed data and reconstructed keys against the plan.
2. The nodes rebalance the experts over the direct link. The stored split of 8,563 and 9,869 text experts becomes 8,856 and 9,576 at runtime. Each node also owns 256 draft experts.
3. Dense weights stay expanded. The compressed pool is marked read-only and the weight file descriptors close. CUDA allocations have separate protection semantics.
4. The model routes each token to ten experts per routed layer. A cache hit uses expanded FP4 data. Decode misses can fuse rANS decoding with computation. Long prefill batches use a temporary eight-expert workspace.
5. The draft model proposes up to three tokens. Batched target evaluation accepts a prefix and restores recurrent state on rejection. See [paired output differences](results.md#paired-decoding).

## Attention and memory

The engine has 40 recurrent GDP layers and 12 sparse DSA layers. Each DSA layer stores 528 bytes of FP8 keys, values and scales plus 132 bytes of index data per token. The current tensor-parallel layout replicates that history across both nodes.

| Context | Main attention history per node, before page rounding and output reservation |
|---|---:|
| 32,768 | 0.242 GiB |
| 131,072 | 0.967 GiB |
| 262,144 | 1.934 GiB |
| 524,288 | 3.867 GiB |
| 1,048,576 | 7.734 GiB |

The engine allocates 8,192-token pages. A 32-slot reduction releases about 374 MB of expert cache. The 256K follow-up used 33 pages and 192 slots per node. Short requests subsequently returned to two pages and 416 / 384 slots. The last two table rows are capacity calculations only.

## Engineering progression

The early CPU path spent much of its time decoding fixed weights and repeatedly checking hashes. Moving validation into startup, expanding frequently accessed dense weights and using GPU compute brought the first prototype to roughly 1.77 tok/s. Batched expert processing reached about 4.24 tok/s. Tensor parallelism, RDMA, specialized GPU kernels and speculation led to the V4.6 measurements. Earlier runs used different configurations and workloads. They do not isolate the contribution of any one change.
