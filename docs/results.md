# R04 · Measurements and interpretation

The data here describe the original two-node experiments. Each node had an NVIDIA GB10 with approximately 130.59 GB of unified physical memory. The nodes communicated over a direct 200 GbE ConnectX-7 link. The V4.6 runs used a GPU clock range of 300–2100 MHz and a 3.30 GHz limit for the large CPU cores.

## Paired decoding

The original workload used greedy decoding, no prefix reuse and the same prompt IDs within each pair. The non-speculative run always came first. Expert cache state was not randomized. Output counts include reasoning and special tokens.

| Case | Tokens off / on | Rate off / on (tok/s) | First different token |
|---|---:|---:|---:|
| Short arithmetic | 21 / 21 | 8.37 / 13.70 | Identical |
| Multiplication | 20 / 20 | 8.48 / 11.26 | Identical |
| Geography A | 50 / 58 | 8.78 / 12.43 | 13 |
| Geography B | 38 / 38 | 8.78 / 13.38 | Identical |
| Train speed | 73 / 73 | 8.87 / 15.58 | Identical |
| Binary search | 220 / 220 | 8.51 / 11.62 | 53 |

For each run, divide generated tokens after the first by the recorded decode rate to recover elapsed decode time. Sum those token counts and divide by the sum of those times. This gives 8.62 and 12.48 tok/s, or 1.45×. The binary-search answers both hit the output cap. The two answers for Geography A gave the same city with different wording. There was one trial per configuration per case.

The [paired records](../results/decode.json) retain timings, scores, counts and the first mismatch position from the original comparison. We omit generated token sequences. All six pairs already show differences in their first prediction scores, before draft verification. The measurements cannot attribute all differences to speculation.

## Long-context retrieval

A single passkey was placed near 52% of an archive composed of repeated, numbered paragraphs. The model was asked to recover the code. Each reported case returned the code in the final answer. This test covers one retrieval pattern at one depth.

| Version | Prompt tokens | Reused | Engine time to first token | Decode tok/s |
|---|---:|---:|---:|---:|
| 4.5 | 32,768 | 0 | 606.87 s | 12.11 |
| 4.5 | 65,536 | 0 | 1,243.26 s | 10.50 |
| 4.5 | 131,072 | 0 | 2,574.06 s | 10.81 |
| 4.6 | 32,768 | 0 | 379.35 s | 11.11 |
| 4.6 | 262,160 | 261,120 | 17.42 s | 8.33 |

The V4.5 rows were recovered from preserved benchmark output. The V4.6 initial 256K run left a populated 262,144-token cache but no complete response record. The recorded follow-up rebuilt the same archive, changed the ending and reused 261,120 tokens. No initial 256K time or answer is imputed. See [context.csv](../results/context.csv).

## Storage and process counters

Both processes reported zero swap in the captured runs. The weight file descriptors closed after startup. The V4.6 process read counters showed 684,032 bytes above the post-warmup baseline across the original paired and retrieval runs. A later observation reached 815,104 bytes. The counters include all process I/O and are cumulative. They cannot establish file attribution or a zero-byte claim for every request.

## Other checks

- [Early BOS diagnostic](../results/bos.json) compares the first prototype with a separate PyTorch implementation. The five leading token IDs matched in order. The maximum relative difference between scalar layer norms was 0.0016927. This measures change in length, not the norm of the vector difference. A single start token cannot exercise long-context sparse selection.
- [API measurements](../results/api.json) include a single color-and-shape image and ten short conversation turns. The last prompt had 254 cached tokens after processing. These were smoke tests.
- A separate English sorting request produced 51 tokens in both settings. The client received the full response in 7.50 s without speculation and 4.82 s with it. First nonempty streamed text arrived after 1.66 s and 1.73 s. Engine timing excludes client overhead and may precede visible answer text.
