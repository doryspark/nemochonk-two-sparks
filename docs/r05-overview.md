> Historical front page of the R05 snapshot (2026-12-22). The current one is [here](../README.md).

# NemoChonk Flash 422B on two DGX Sparks

A pair of GB10 systems ran the full **NemoChonk Flash 422B-A24B Preview** from unified memory. The runtime preserves the checkpoint's MXFP4 codes, scales and signed zeros without pruning or requantizing the weights. It expands some weights on startup and decodes routed experts on demand.

**R05 research snapshot** · [Build and run](r05.md) · [All measurements](measurements.md) · [Limitations](r05.md#limits-and-failures) · [Version history](../CHANGELOG.md) · [Source terms](../NOTICE.md)

The central question in R05 was where to put attention history when memory is tight. Each device can keep a complete copy or store alternating tokens and exchange partial results. **Sharding cut wall time by 10.8–13.3% across six synthetic batches.** Keeping a full copy gave faster single-request decoding in all four fixed-cache comparisons.

![V5.4 wall time on identical batches of eight or sixteen requests. Sharding finished sooner in all six comparisons.](figures/batch.svg)

Each row is one paired measurement including prompt processing. Each prompt contained 3,750 or 4,850 tokens. The answers were short. D1 and D2 mean one or two draft tokens per proposal. See [how we verified concurrency](research/02-concurrency.md) and [how the layouts differ](research/03-sharding.md).

## What ran on the hardware

| Question | Observation | Scope |
|---|---|---|
| Does the model fit? | 258.26 GB original → 221.79 GB packed → 230.46 GB loaded weight pools | R04 accounting across both nodes. Allow additional memory for caches, scratch and the OS. |
| How fast is one stream? | 8.62 → 12.48 tokens/s with three-token drafting | R04 pooled decoding over six prompts. Four of six output pairs matched token for token. |
| Can 16 requests share a decode step? | All 16 reported a peak of 16 active sequences | V5.4 sharded, 3,750 input tokens each, D1. All passed the retrieval checks in 531 s. |
| How long a prompt was tested? | 312,707 tokens, 63.9 min to first token. A different follow-up reused the full prefix and began in 2.6 s. | V5.4 sharded, synthetic retrieval, 77 generated tokens on the cold request. |
| Can it finish a long answer? | 129,269 input and 24,898 generated, including 6,357 answer tokens | V5.3 synthetic report. First answer text at 60.1 min, complete at 73.1 min. |
| How reliable was mixed service? | 38/42 checks passed in 47.9 minutes | V5.3. All four short probes inserted during 32K requests timed out. |

**Lossless describes weight storage.** Generated sequences can differ across runs. Output counts include reasoning and control tokens. The data do not establish quality parity with an upstream deployment or a production service guarantee.

## Inspect the evidence in a minute

Python 3.11+ can recompute tables, verify all five figures and run the offline tests without a checkpoint, CUDA or a network connection.

```sh
python3 -B tools/r05_report.py
python3 -B tools/summarize.py
python3 -B tools/expert_report.py
python3 -B -m unittest discover -s tests -v
```

[Measurement files and definitions](../results/r05/README.md) explain which claims you can recompute. [Reproduction instructions](r05.md) cover the CPU sampler, tokenizer, CUDA builds and optional hardware probes. The included measurements come from the original hardware runs. The distribution has build and offline test coverage. A clean two-node rerun is still open.

## Five research notes

1. [Fitting 258 GB of weights](research/01-compression.md) examines the value of a signed-zero mask, including the cost of keeping the original bits.
2. [Counting simultaneous requests](research/02-concurrency.md) shows why an early 31.12 tokens/s result needed a second test.
3. [Splitting attention history](research/03-sharding.md) compares equal cache budgets and elastic allocation on the same pair of devices.
4. [Reading and writing long documents](research/04-context.md) separates cold input, prefix reuse, internal reasoning and usable answer text.
5. [What the checks establish](research/05-quality.md) examines truncation, repeatability and a grading error found by swapping two numbers.

## Code map

| Location | Contents |
|---|---|
| [packing](../packing/) and [meta](../meta/) | Reversible encoder and layout tables for the pinned revision |
| [engine_v4](../engine_v4/) | R04 baseline, shared transport, CPU codec and plan generator |
| [engine_v5](../engine_v5/) | V5.3 replicated baseline and V5.4 dual-layout research engine |
| [api](../api/) and [control](../control/) | Local inference adapters and configurable SSH transport |
| [bench](../bench/) | Synthetic workloads, boundary cases and numerical probes |
| [tests](../tests/) and [tools](../tools/) | Offline tests, summaries and reproducible charts |

For R04, see [setup](setup.md), [architecture](architecture.md), [kernel experiments](engineering.md), [results](results.md) and [limits](limitations.md). Obtain the [model](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) separately. This project is independent of the model publisher and hardware vendor.
