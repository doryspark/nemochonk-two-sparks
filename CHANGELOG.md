# Research snapshots

## R10 · Report

- [Method and results](docs/r10.md), including a comparison with the official engine on 2× B200 over 178,279 positions.
- Up to 32 users, pictures, tool calls, contexts of up to one million tokens and the official vLLM front end.
- [Known issues](docs/r10-known-issues.md) lists eleven errors in the measured build g3, how far their fixes in g4 were tested, and what is still open.
- [Prompt speed](docs/r10.md#reading-a-prompt) of build g4 from 8K to 256K tokens.
- [Engine source](r10/) of build g4, with build and start scripts. Built from this repository and run on our two systems. Two helper files that only affect speed are not included.

## R05 · Concurrency and context sharding

[Front page of that snapshot](docs/r05-overview.md).

- V5.3 provides replicated KV, up to sixteen short slots, selectable draft depth, full-vocabulary sampling and a guarded draft limit. The final mixed test used an API concurrency limit of four.
- V5.4 adds a replicated/sharded switch, file-backed batch admission and fixed expert-cache budgets. The sharded path includes a buffer lifetime fix and a fallback for overflowing top-K threshold buckets.
- The [new adapter](api/server_v5.py) exposes shared steps and peak batch size for both response formats. It defaults to a single active request on loopback. The public adapter requires local tokenizer files and embedded images.
- The [data release](results/r05/README.md) separates exploratory throughput, matched batches, a cold retrieval, two long tasks, functional checks and timeouts. The current R04 export keeps the recorded first mismatch positions instead of raw generated sequences.

## R04 · Expert study

[Layer census, codec comparisons and regrouping experiment](docs/experts.md). Historical tag `r04-expert-study`.

## R04 · V4.6

[Original two-node measurements](docs/results.md) and [packing instructions](docs/setup.md). Historical tag `r04-v4.6`.
