# R10 data

Summary figures behind the [R10 report](../../docs/r10.md). `python3 -B tools/r10_report.py` recomputes the rates and percentages that can be derived from them.

| File | Contents |
|---|---|
| [agreement.csv](agreement.csv) | Next-token comparison with the official engine |
| [speed.csv](speed.csv) | Output speed. `tok_s` is the total of all users |
| [prefill.csv](prefill.csv) | Every run of the prompt-reading test, build g4 |
| [quality.csv](quality.csv) | Scored questions. `difference_*` is the 95% interval in points |
| [checks.csv](checks.csv) | Mixed-load runs |

These are summaries, not raw records. Questions, answers and per-position records are not included, partly because some question sets ask not to be republished. You therefore cannot recompute the agreement figures from this repository.
