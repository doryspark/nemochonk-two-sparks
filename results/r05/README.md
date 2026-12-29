# R05 measurement dictionary

These files are projections of archived synthetic runs. The release keeps numerical measurements, categorical labels, ordinal case codes and pass flags. It omits original infrastructure metadata, timestamps, input and output text, token IDs, tool arguments, system logs, image payloads and sequence hashes. No weights or conversation transcripts are included.

| File | Unit and interpretation |
|---|---|
| [elastic.json](elastic.json) | V5.4 per layout. Initial slot counts, five boundary groups, one 32K request and six paired batch workloads. |
| [fixed8.json](fixed8.json) | V5.4 with eight slabs of 32 expert slots **per node**. Four single and four batch cases per layout. |
| [exploratory.csv](exploratory.csv) | V5.3 submitted request count, depth and round. Fixed and natural-stop tests are separate. Missing peak occupancy was excluded. |
| [retrieval.json](retrieval.json) | Earlier sharded single requests, token counts, follow-ups and post-request capacity. |
| [long_form.json](long_form.json) | Six V5.3 long-answer attempts, revised grading flags and a separate physical draft-boundary run. |
| [capability.csv](capability.csv) | One row per distinct test case. The paired suite has a second column for drafting off. Blank fields were unavailable or inapplicable. |
| [verification.json](verification.json) | Retests, six paired tasks, repeat counts, length comparisons and a single CPU diagnostic. The order in each length pair is extended run then overlapping rerun. |
| [mixed.json](mixed.json) | V5.3 synthetic tasks in replay order. Paired requests overlap in time. Recovery and health probes are separate. |
| [dsa.json](dsa.json) | Communication and single-layer diagnostics. Each selector triple is input count, threshold bucket count and match count out of 2,048. |

`wall_s` is elapsed time on the client. Batch throughput is total completion tokens divided by that time. The decode-phase estimate divides by wall seconds minus the median per-request first-token time in seconds. This assumes simultaneous starts. It is particularly unreliable when starts are staggered. `ttft` includes waiting for the first streamed output, which may be internal reasoning. `decode_tok_s` on single requests is the engine's estimate. `first_formal_s` measures time to the first answer text.

`paired_2way_steps_range` is the minimum and maximum shared-step count across slots. The historical field name also applies to groups larger than two. `max_batch_seen_per_slot` is a peak. `leaks` counts foreign synthetic markers detected by a substring check. `passed_slots` also requires the designated markers and expected numbers. These checks do not establish general isolation.

`after` is an endpoint sample. Paired arrays are ordered by node. `swap_B` covers model processes. `delta_cache_hit_pct` uses differences in hit and miss counters. One slot is 11,698,176 bytes. GB is decimal, GiB is binary, and K in a case name is nominal. Use measured prompt lengths or ranges. Retained counts, timings and pass flags allow arithmetic checks. They cannot independently reconstruct the original grader decisions.

From the repository root run `python3 tools/r05_report.py` to compare the generated tables and figures with the files in Git. Use `--write` only to regenerate them after an intentional data change.
