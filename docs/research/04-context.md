# Reading a long document and writing a long answer

Three questions require different tests. Can a long input fit? How long until the first useful answer? What happens to another user who arrives during that wait?

## A cold request with 312,707 input tokens

An early V5.4 sharded build read a synthetic log with two numbers and a release tag near 14%, 53% and 89% of the lines. The request asked for the fields and the sum. The generator used a nominal length of 250,000. The tokenizer measured **312,707** including chat formatting. The engine allocated 319,488 positions.

| Request | First token | Total time | Observation |
|---|---:|---:|---|
| Cold, drafting off | 3,833.553 s | 3,843.711 s | 77 generated tokens, expected fields and sum present |
| Follow-up | 2.600 s | 19.974 s | Reused 312,707 input tokens and answered a different question |
| Subsequent short request | — | — | Passed after capacity returned to 16,384 positions |

The two long requests used different questions. Dividing their times would overstate the benefit for arbitrary documents. At the end of the cold request available memory was 2.983 and 3.144 GiB. This run establishes capacity and one retrieval pattern. No matched 312K replicated run is available. There is no 1M result.

## Six runs across two task families

V5.3 also worked on a multi-file repair and a decision report with conflicting records. Repeated length variants share the same core problems. Each was allowed up to 32,768 output tokens. All six stopped naturally. All five runs that started with drafting switched to ordinary decoding before the end.

![Time to first token, time spent before answer text and remaining time to completion](../figures/latency.svg)

The largest report used 129,269 input tokens. The first token came at 27.0 minutes, the first formal answer text at 60.1 minutes, and completion at 73.1 minutes. Of 24,898 generated tokens, 18,538 were reasoning, 6,357 were answer text and three were control tokens. The total sequence reached 154,167 positions.

For the 33,441-token repair, enabling drafting cut elapsed time from 3,856.6 to 2,760.8 seconds. The drafted run also generated 7,077 fewer tokens and its submitted regression test failed. Treating the full time difference as a decoding improvement would mix three different outcomes.

## A healthy process can still make users wait

A V5.3 mixed replay ran for 2,871.95 seconds. It completed 38 of 42 checks successfully. The four 32K requests took about 443 seconds each. **All four short probes inserted during those requests hit a 360-second client timeout.** Ordinary short requests, code tasks, tool/JSON cases and the long reasoning check passed. Both cancellation probes recovered.

There were zero errors in 522 health checks. Minimum sampled available memory was 2.631 and 2.865 GiB. The maximum reported model swap was zero. These observations describe a responsive health endpoint while queued work could still miss its deadline. A useful next comparison is to interleave short work between prefill chunks and measure both short-request tail latency and long-request completion.

[Retrieval](../../results/r05/retrieval.json) · [Long outputs](../../results/r05/long_form.json) · [Mixed replay](../../results/r05/mixed.json)
