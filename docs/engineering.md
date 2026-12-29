# R04 · Engineering notes from the dual-Spark runs

The deployment had two distinct goals. The checkpoint had to fit alongside two operating systems, CUDA and the attention history. It also had to generate text quickly enough for a person to use. A format that achieved the first goal could still miss the second.

## 1. Fit a model that takes 98.88% of physical memory

The raw tensor payload was 258.26 GB against roughly 261.18 GB of combined physical memory. That left about 2.92 GB across both hosts. The [expert study](experts.md) explains where R04 found redundancy even in the 4-bit codes. Together with BF16 bit planes and other storage choices, the two shards reached 221.79 GB.

An earlier CPU block codec priced the full payload at 220.42 GB, about 1.37 GB smaller. That experiment verified block round trips and used an index budget, with no complete serving run. R04 spent extra bytes on GPU-readable packets. At startup, it expanded frequently read dense layers and rebalanced experts. The measured weight pools then occupied 230.46 GB before dynamic caches.

## 2. Make the stored bytes usable at decode time

The early CPU prototype repeatedly decoded fixed layers, checked hashes on the hot path and performed many small cross-node synchronizations. A diagnostic measured roughly 58.9 seconds per generated token. The next implementation moved validation to startup and retained dense weights in their expanded form. The initial GPU implementation produced roughly 1.77 tokens/s over five short prompts.

The first five-prompt suite finished about 29 minutes after the R04 handoff. At that point the project already had the full model inventory, verified packed shards, the codec work and a working CPU reference path. The later V4.6 decode suite and long-context follow-up ran in separate stages. Elapsed time included service interruptions and benchmark waits.

The following historical measurements answer different questions.

| Test | Result | Scope |
|---|---:|---|
| CPU restore, 16 OpenMP threads | 8.567 ms | Early GB10 host diagnostic, one 11.70 MB expert |
| GPU restore from host memory | 0.844 ms | Same diagnostic, about 13.86 GB/s of decoded bytes |
| GPU restore, ten experts | 1.994 / 2.022 ms | Earlier batch experiment, about 58.7 / 57.9 GB/s on the two nodes |
| W1 unpack then multiply, one token | 363.19 µs | Separate kernels |
| W1 fused decode and multiply, one token | 355.57 µs | About 2.1% faster |
| W1 unpack then multiply, four tokens | 391.52 µs | Separate kernels |
| W1 fused decode and multiply, four tokens | 393.89 µs | About 0.6% slower |

The [W1 microbenchmark](../bench/test_fused_rans.cu) illustrates why a fused kernel needs measurement at each batch size. The timing excludes W2, routing and the rest of the model. The 58 GB/s batch result uses another revision. None of these rates describes sustained V4.6 token generation.

## 3. Keep both nodes busy

The original split concentrated many layers on one node at a time. Balancing experts within layers allowed both devices to work on a request. Splitting dense matrices also made inter-node synchronization frequent. The code uses [double-buffered RDMA exchanges](../engine_v4/rdma_link.hpp) and overlaps eligible expert work with attention.

A V4.4 experiment improved individual dense operations but decreased full-model throughput. The engineering diagnosis pointed to high register use in the fused kernel and restrictive cache admission. The next revision specialized the kernel for batches of up to 1, 4 or 8 tokens and changed admission behavior. Multiple changes landed together, so these measurements cannot assign the gain to one change.

| Version | Speculation off, range (tok/s) | Speculation on, range (tok/s) |
|---|---:|---:|
| V4.3 | 7.38–7.86 | 10.40–13.09 |
| V4.4 | 4.86–5.87 | 7.11–9.10 |
| V4.5 | 8.42–8.79 | 11.65–15.48 |
| V4.6 | 8.37–8.87 | 11.26–15.58 |

The [six-case traces](../results/experts/revisions.csv) cover V4.4 through V4.6. V4.3 is an earlier summary range. Cache state was uncontrolled and outputs could differ. These runs are historical observations, not independent repetitions.

## 4. Trade cache capacity for context

V4.6 uses an eight-expert scratch area during long prompt processing. Initial processing of 32,768 tokens took 379.35 seconds, down from 606.87 seconds in V4.5. The [recorded runs](../results/context.csv) also show decode throughput for that prompt fell from 12.11 to 11.11 tok/s. The faster prefill and the slower decode both matter to a user.

For the 256K follow-up, each node retained 192 hot-expert slots while attention history occupied 33 pages. The next short workload released the extra pages and returned to 416 / 384 slots. See the [memory calculation](architecture.md#attention-and-memory) and [test scope](results.md#long-context-retrieval).
