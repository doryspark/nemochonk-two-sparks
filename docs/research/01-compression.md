# Fitting 258 GB of weights

The two systems expose about 261.2 GB of physical memory together. Loading the original 258,257,436,246 bytes would leave about 2.9 GB for both operating systems, CUDA, activations and all attention history. The useful quantity here is the space left **after** loading.

| Stage | Combined bytes | How to interpret it |
|---|---:|---|
| Original tensor payload | 258,257,436,246 | Sum of 77,432 entries in the pinned inventory |
| Packed shards | 221,786,147,350 | File payload before expansion |
| Loaded weight pools | 230,455,440,384 | Runtime allocation counters for weights |
| Example cache, 416 slots per node | 9,732,882,432 | Optional expanded experts in addition to the pools |

Packing saved 36.47 GB on disk. Startup expansion spent 8.67 GB of that saving to keep frequently used tensors ready. The remaining difference from the original payload is 27.80 GB. These figures exclude the page tables, attention history, snapshots, working buffers and OS.

## Why a zero still costs a bit

Across 36 routed layers, 22,145,703 out of 132,120,576 W2 columns contained only zero-valued entries. Roughly half of those entries carried a negative sign. A bit mask identifies these columns. An entropy decoder can then choose between two zero codes instead of the full FP4 alphabet. Other positions use coding tables conditioned on block scales. The implementation retains the paired W1 rows.

![Fraction of original bytes retained for four expert streams](../figures/weights.svg)

The 18,432 text experts occupy 187.255 GB after packing, down from 215.621 GB. That works out to 3.69089 stored bits per weight including scales, alignment and directories. The original quantization grid is unchanged. The first twelve layers account for most W2 savings. Scale coding alone saves about 10.18 GB across both matrices.

## Why the same pattern is hard to exploit for compute

None of 4,128,768 aligned groups of 32 columns was entirely zero. Removing only the dead columns changes group membership. With shared activation scales, that can change other channels. A four-expert CPU experiment changed 491 of 512 output vectors after regrouping. The largest relative L2 change was small, about 5.35 × 10⁻⁷. That experiment cannot establish downstream quality.

A matched sample of one expert per layer put the packed records 2.63% below PTWM in total size. PTWM produced smaller scale payloads and Zstandard had the fastest CPU decode on the test host. The sample covers 36 of 18,432 experts. A GPU restore benchmark under a fixed memory budget would answer a different question from CPU decompression speed.

## Reproduce

Run `python3 tools/expert_report.py` to total the [layer census](../../results/experts/layers.csv), [paired codecs](../../results/experts/paired.csv) and [regrouping experiment](../../results/experts/regroup.csv). The [original expert study](../experts.md) describes sampling, padding, signed-zero accounting and the limits of the entropy estimate. [Setup](../setup.md) describes byte verification for a new pack.
