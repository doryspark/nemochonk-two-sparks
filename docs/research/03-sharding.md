# Splitting attention history across two GB10s

The baseline uses tensor parallelism across two devices. Both keep every main sparse-attention key, value and index row. V5.4 can instead store even token positions on one node and odd positions on the other. Position 17 becomes local row 8 on the odd node. The global position still determines causal visibility and the tie-breaking order.

## Memory accounting

Each of twelve sparse layers uses 528 bytes for a KV row and 132 for the index. With 8,192 global positions per page, one node allocates 61.875 MiB per page in replicated mode or 30.9375 MiB in sharded mode. Round up **each sequence** to a whole page. At sixteen one-page slots the calculated gross saving is 495 MiB per node. The draft cache, recurrent state, snapshots, workspaces, weights and network buffers are separate.

![Calculated main attention history in MiB per node](../figures/pages.svg)

The [sharded kernels](../../engine_v5/cp2_kernels.cuh) exchange query data, score local history and merge candidates using score and global position. Each device computes a partial attention result. Exchanging maxima, normalization sums and weighted outputs lets the pair combine them with a common softmax scale. This saves duplicated history at the cost of extra synchronization and work per local position.

## What changed in the measurements?

With 256 expert slots per node, single-request decode was slower with sharding in all four 8K/32K cases. For 32,000 input tokens and D3, the rates were 11.383 and 10.510 tokens/s. Each answer contained just 50 tokens. The isolated communication probe measured 50 microseconds per layer at one query position, or 0.60 ms for twelve layers. That subtotal omits much of the engine.

For batches the direction reversed. Across the four fixed-cache cases sharding reduced wall time by 12.26–12.74%. Both sides retained 512 total slots. More expert cache alone cannot explain that difference. With elastic allocation the range was 10.81–13.30% over six cases. In the sixteen-request D1 case the final cache contained 608 slots across both devices versus 480. Those are endpoint snapshots. We did not continuously measure peak savings.

At 4,850 tokens per request, the eight-request D2 batch finished in 353.51 s with sharding versus 396.81 s with replication. The approximate decode rates went the opposite way, 19.07 versus 20.27 tokens/s. More than 2,048 local positions can trigger local top-K selection. The two lengths alone cannot establish a crossover point.

## Numerical limits and confounders

The [standalone layer probe](../../bench/cp2_rdma_and_dsa_ab.cu) matched the selected position sets in 13/13 synthetic cases. Eleven had nonzero output differences, with maximum absolute difference about 3.05 × 10⁻⁵. It has its own score kernel. Six further [threshold tests](../../bench/test_eq_overflow.cu) exercise the sharded selector's overflow handling. The replicated selector still caps candidates in its threshold bucket at 16,384. The six passes apply only to the sharded selector.

The first elastic transition from multi-request to long single-request inference exposed an invalid buffer release. The sharded run was repeated after fixing the buffer lifetime. The fixed-cache runs and earlier long retrieval predate that fix. Treat each comparison as one observation per configuration in a development series. Whole-series binary identity, confidence intervals and causal attribution to one kernel remain open.

[Measured pairs](../measurements.md) · [Probe data](../../results/r05/dsa.json) · [Run the comparison](../r05.md)
