# Other public projects

Figures come from each project's own page, read on **29 December 2026**. Prompts, answer lengths, temperatures and clocks differ, so **these are rough bearings, not a ranking**. This was a web search, not a complete survey.

## Speed in tokens per second

| Project | Hardware | Weights, as described there | One user | Several users, total |
|---|---|---|---:|---:|
| **This project, short answers** | **2× GB10** | **Original, stored losslessly** | **36.5** | **200 (16 users), 276 (32)** |
| **This project, hard questions** | **2× GB10** | **Original, stored losslessly** | **34** | **253 (32), 126 over the whole run** |
| [avifenesh](https://github.com/avifenesh/mistral5-flash-spark-recipe) | 2× Spark | Quantized further | 39.3 | One user only |
| [MiaAI-Lab](https://github.com/MiaAI-Lab/NemoChonk-Engine) | 2× Spark | Quantized to 3.5 bits | 50.2 | 111.7 (4) |
| [BKF-Gitty](https://github.com/BKF-Gitty/mistral5-flash-4x-dgx-spark-vllm) | 4× Spark | Original | 41.5–44.2 | 120–126 (4) |
| [local-ai-registry #753](https://github.com/sybil-solutions/local-ai-registry/pull/753) | 4× Spark | Original | 40.3 | 166 (8) |
| [cswenor](https://github.com/cswenor/mistral5-flash-4x-dgx-spark-flare) | 4× Spark | Settings labelled lossless | 38.5 | 161 (8) |
| [getrefined](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark) | 4× Spark | Full precision, tuned | 35.3 | 216 (16) |
| [getrefined](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark) | 4× Spark | Main layers in 8 bits, 6-bit copies for decoding | 71–73 | 281–285 (16) |
| [MiaAI-Lab](https://github.com/MiaAI-Lab/NemoChonk-Engine) | 4× Spark | Labelled lossless, listed as MXFP8/MXFP4 | 62.3 | 283 (16) |
| [oMLX #6626](https://github.com/jundot/omlx/pull/6626) | 256 GB M5 Ultra | Quantized (oQ4e) | 52–62 | 60 (2) |

[JordiPosthumus](https://github.com/JordiPosthumus/spark-nemochonk) runs the original weights on three systems. We found no speed on its front page.

## Reading long prompts

Prompt tokens per second, original weights only. Lengths are approximate.

| Prompt | This project, 2× GB10 | Others, 4× Spark |
|---|---:|---|
| 32K | 2,042 | 2,627–2,641 at 37K (BKF-Gitty), 2,773 at 32K (cswenor) |
| 120K | 2,027 at 128K | 2,132 (getrefined) |
| 256K | 1,995 | 2,448 (BKF-Gitty) |

Our figures at all lengths are in the [R10 report](r10.md#reading-a-prompt).

## Where others do better

- **One user.** Four systems, or smaller weights, are faster.
- **Long prompts.** Four systems read faster at every length above. BKF-Gitty also reports 2,211 tok/s at 507K. We read about 1,570 at one million, and have no result in between.
- **Installation.** Most build on vLLM and load the released weights directly. This one needs its own weight files, and nobody else has installed it yet.
- **Repeated measurements.** BKF-Gitty reports ranges over six cold starts. Most of our speeds are single runs.
- **Task coverage.** getrefined scores 130 tool-call cases and 120 coding tasks. We have no comparable test.

## What this project adds

- Original weights on **two** systems.
- A position-by-position comparison with the official engine on 2× B200, using the official engine's own variation as the yardstick.
- Published errors, including ones that affect the reported build.
