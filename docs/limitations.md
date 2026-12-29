# R04 · Validation boundaries

## What the evidence supports

The original engine loaded both packed shards, verified the reconstructed tensor keys, closed the weight files and generated text using two GB10 GPUs. The two-node inventory matches the source dimensions, types and sizes. This is strong evidence of weight retention. It does not prove equal model behavior under every numerical implementation.

## Scope of the expert experiments

The [expert study](experts.md) uses a full structural census, 36 paired compression samples and four synthetic expert probes. The 33.27 GiB estimate counts paired bytes in the original representation. It overlaps with the savings already achieved by R04. The experiments do not establish quality parity for a pruned model or identify a cause for the zero columns. No runtime pruning was added.

## What remains open

| Area | Evidence and next test |
|---|---|
| Numerical agreement | Compare the current runtime with a trusted reference on identical forced token histories. Measure full residual differences, router choices, attention selections and logits. The existing BOS test is from an early version. |
| Speculation | Four of six greedy pairs matched. Repeat with cache state, batch size and draft mode controlled. Check accepted prefixes and rejected-state restoration. |
| Sampling | Each node contributes at most 128 candidates. A nominally unrestricted sample can still be truncated. Penalty history does not fully track new tokens. Test these distributions separately. |
| Context | One retrieval code at one depth succeeded on a 256K follow-up. Test multiple depths, distractors and cross-document reasoning. 512K and 1M remain unverified. |
| Vision | The historical run identified a colored square. OCR, charts and multi-image reasoning require separate work. |
| Structured output | Schema and forced-tool requests depend on prompting. Validate outputs before using them. The demo does not execute tools automatically. |
| Serving | Generation is serialized. Health checks can wait behind a long request. Cancellation latency, sustained concurrency and multi-day operation have not been characterized. |
| I/O | The measured counters cover all process reads and cannot identify individual files. Do not interpret a missing counter or an early stop as measured zero I/O. |

## Differences in the published source

Historical measurements predate the following packaging changes. The live research installation was left unchanged.

- The original packing kernels are paired with a new single-host, sequential builder that consumes a separately obtained checkpoint. The original fleet orchestration and recovery logic are excluded.
- Paths are relative or configurable. RDMA devices, addresses and SSH aliases are supplied by the operator. The API and UI default to local access.
- The API accepts the upstream `low`, `high` and `max` settings and defaults to `high`. The historical interface used `medium` and silently mapped `max` to `low`. The revised encoder was checked locally. Quality by effort has not been remeasured.
- The API rejects outputs above 8,192 tokens. Direct engine requests above this limit disable speculation. The original draft cache allocated only 16,384 positions and its position counter grew during generation. The new conservative guard needs a two-node boundary test.
- The API accepts one embedded image per prompt. The original path could silently use only the first image. The published UI uses English and avoids external script downloads. Default message rendering uses escaped text.
- The public prompt set includes substitutions. Treat the six original measurements as historical. The current export omits generated token sequences.

## Reproduction status

CPU-side layout generation matched the original 23,336 block descriptors for group, encoding, index, raw offset and size. With the original two indices and model configuration, regenerated binary plans matched both running-node plan checksums. The CPU fixtures, evidence checks, tokenizer settings and local HTTP routing were tested separately. A new full checkpoint repack, CUDA build, two-node deployment and full quality evaluation are pending for this distribution.
