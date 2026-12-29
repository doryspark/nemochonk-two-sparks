# Counting simultaneous requests

A client can start 16 requests while a server processes them one by one. To distinguish the two cases, R05 records the peak number of live sequences seen by each request and the steps it shared with at least one other sequence.

## A misleading early result

The V5.3 client launched one, two, four, eight and sixteen requests. Each fixed-length trial asked for 128 tokens per request. Two rounds ran in opposite configuration order. At sixteen requests and one draft token, the mean client rate reached 31.12 tokens/s. Those rounds generated 3,712 of 4,096 requested tokens. Separate natural-stop tasks passed 30/32. At depth zero the counts were 3,968/4,096 and 29/32.

The streaming adapter omitted a counter and the old client substituted one. A separate evaluator read the wrong field for shared steps. Those data establish submitted concurrency only. The [original sweep](../../results/r05/exploratory.csv) remains useful for diagnosing incomplete runs. It cannot rank sustained 16-way decoding.

## Rebuilding the test

The adapter sends inputs longer than 4,096 tokens through a temporary file. The old admission check counted only inline tokens. A generator targeting 3,800 actually produced 4,839–4,877 tokens. All 48 intended multi-request inputs took the serial path. The first group returned eight correct results in 388.9 seconds. A correctness check alone would have missed the problem.

V5.4 counts file-backed inputs before admission. We calibrated the prompts with the checkpoint tokenizer, then checked both response formats. In both layouts the observed input ranges were 4,094–4,095, 4,094–4,096 and 4,097–4,097. The last pair entered together. The input plus output budget plus eight reserved positions must fit in 8,192 positions. With a budget of 160, two 8,024-token inputs shared steps. At 8,025 they ran separately as expected.

![Elapsed seconds by workload and layout](../figures/batch.svg)

For each row, the [report generator](../../tools/r05_report.py) requires complete counters, the full requested peak on every slot, positive shared steps, matching KV mode and draft depth, expected answer markers and zero foreign test markers. That verifies overlap at some point in the run. It does not measure how long all slots were occupied or guarantee general isolation.

## Three rates with different meanings

The sharded 16 × 3,750 D1 run generated 832 tokens in 531 seconds. Its end-to-end throughput was **1.567 tokens/s**. The median time to first token was 497.436 seconds. Dividing 832 by the remaining 33.564 seconds gives **24.79 tokens/s**, an approximate decode-phase rate. Some streams began before that median, so it is an estimate. Summing instantaneous per-stream rates would ignore when each stream actually ran.

The V5.4 two-request quality check processed six tasks in 281.21 s, versus 276.09 s with single-request drafting. All six passed in each mode. The paired run generated 3,931 tokens versus 3,497. Shared computation did not shorten this task set.

For each configuration, see [wall times and totals](../measurements.md). The next useful test would hold output length fixed, repeat with randomized order and record active sequences on every decode step.
