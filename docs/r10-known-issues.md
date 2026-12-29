# R10 · Known issues

**This engine suits testing and personal use. It is not ready to serve many people.** Two systems leave very little free memory, and most of these problems appear when it runs out.

## Errors in g3, fixed in g4

Several AI models reviewed the code independently and found eleven errors in g3. The speed and quality results were measured with g3. Almost all of these errors need several users and a shortage of memory.

| Error in g3 | Effect | How far the fix in g4 was tested |
|---|---|---|
| A request gives way before its state is stored, then continues from an older state | Possible wrong answer without a warning | On hardware: g3 wrong, g4 right |
| Only one system moves a page to the SSD, then space shrinks | Possible wrong answer without a warning | On hardware: g3 wrong, g4 right |
| A shared page is not recorded when a request returns from the SSD | Possible wrong answer without a warning | Simulation only |
| A failed network-card query is taken for received data | Possible wrong answer without a warning | Simulated network card only |
| Text marked as private is reused by another request after giving way | Breaks isolation | On hardware: g3 does it, g4 does not |
| SSD space shrinks while a record is being written | Damaged record, engine may stop | Simulation only. The hardware test did not reach this case |
| Repeated prompts, returning picture requests and three cases of very low memory (five errors) | Engine may stop | Simulation only |

## What g4 was tested on

- **Identical to g3** on all 178,279 comparison positions, and on six long answers with 45,525 tokens in total. Single-user speed was unchanged at 34 tok/s.
- **Mixed load passed**, but no request gave way during it.
- **Longest waits need work.** Compared with g3, the longest wait for a first token was clearly longer in 7 of 14 kinds of request and shorter in 6. Follow-up turns went from 64 s to 138 s. Total output was similar. Each build ran once, and the cause is unknown. One step took 4.6 s, also unexplained.
- **Not repeated with g4:** the 80 questions, GSM8K, short-answer speeds, large picture batches and the forced give-way test.

## The million-token result

The score of 23 of 25 comes from **g3**. The other two answers reached the output limit of 26,000 tokens. All 25 questions shared one text, so we cannot rule out that the shared-page error above affected them.

**The test was not finished with g4.** It read the text but then worked on one question at a time, and the waiting ones timed out. g3 had answered six at a time. The likely reason is the fix for shared pages, which makes each additional user need more memory. We have not proved that. Several people asking about the same very long text may have to queue.

## Still open in g4

**Reviews are not finished.** The latest one listed 23 more items, and g4 was not changed for any of them. By reading the code we checked 19. We found no case that gives a wrong answer silently with default settings. The other four are still unchecked.

| Situation | Effect |
|---|---|
| Free memory was below our 2,048 MiB limit in 4 of about 10,700 samples (lowest 1,915 MiB, g3) | No failure seen, but the margin is thin |
| Four users each send twenty 1540×1540 pictures after long texts were processed | All refused for lack of memory (g3). After a fresh start all were answered, with 78 of 80 colours right |
| An interrupted reply during a picture upload | Later requests with several pictures may wait until the front end is restarted |
| About 262,000 different pictures since loading | New pictures are refused until the engine is reloaded |
| `ignore_eos` in chat requests | Returns an error. Text completions work |
| `min_tokens` with JSON or tool rules that finish early | Returns an error |
| Prompts of 1,048,568 to 1,048,575 tokens | Returns an error |
| Follow-up turn after a long answer | The previous answer is read again, so it takes longer |
| Many users for days | SSD writes may be heavy. We have not measured them over a long period |
| Free memory falls below 1,536 MiB, or any swap is used | The engine stops itself on purpose. All requests fail until it is loaded again |
| Either system or the front-end computer stops | Service stops. Reloading the engine takes about five minutes |

## Limits of the evidence

- One pair of machines, with reduced clocks.
- Most speeds were measured once.
- No scored benchmark for tool calls, and no picture question among the 80.
- No official reference at 250K or 1M tokens.
- No test longer than 66 minutes under mixed load.
