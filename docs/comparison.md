# Other public projects

Figures come from each project's own page, read on **29 December 2026**. Prompts, answer lengths, temperatures and clocks differ, so **these are rough bearings, not a ranking**. This was a web search, not a complete survey.

## Speed in tokens per second

| Project | Hardware | Weights, as described there | One user | Several users, total |
|---|---|---|---:|---:|
| **This project, short answers** | **2× GB10** | **Original, stored losslessly** | **36.5** | **97 (4 users), 200 (16), 276 (32)** |
| **This project, hard questions** | **2× GB10** | **Original, stored losslessly** | **34** | **253 (32), 126 over the whole run** |
| [PwnPeter](https://github.com/PwnPeter/Mistral5-Flash-422B-GB10-TP1-TP4) | 2× GB10, experts read from SSD | Described as 100% native, see below | 25.9 | 37.3 (4) |
| [avifenesh](https://github.com/avifenesh/mistral5-flash-spark-recipe) | 2× Spark | Quantized further | 39.3 | One user only |
| [MiaAI-Lab](https://github.com/MiaAI-Lab/NemoChonk-Engine) | 2× Spark | Quantized to 3.5 bits | 50.2 | 111.7 (4) |
| [JordiPosthumus](https://github.com/JordiPosthumus/spark-nemochonk) | 3× Spark | Original, stored losslessly | 32.5 | 80 (4), 149 (16), prompt reading included |
| [BKF-Gitty](https://github.com/BKF-Gitty/mistral5-flash-4x-dgx-spark-vllm) | 4× Spark | Original | 41.5–44.2 | 120–126 (4) |
| [local-ai-registry #753](https://github.com/sybil-solutions/local-ai-registry/pull/753) | 4× Spark | Original | 40.3 | 166 (8) |
| [cswenor](https://github.com/cswenor/mistral5-flash-4x-dgx-spark-flare) | 4× Spark | Settings labelled lossless | 38.5 | 161 (8) |
| [getrefined](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark) | 4× Spark | Full precision, tuned | 35.3 | 216 (16) |
| [getrefined](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark) | 4× Spark | Main layers in 8 bits, 6-bit copies for decoding | 71–73 | 281–285 (16) |
| [MiaAI-Lab](https://github.com/MiaAI-Lab/NemoChonk-Engine) | 4× Spark | Labelled lossless, listed as MXFP8/MXFP4 | 62.3 | 283 (16) |
| [PwnPeter](https://github.com/PwnPeter/Mistral5-Flash-422B-GB10-TP1-TP4) | 4× GB10 | Described as 100% native, see below | 69.3 | 205 (4) |
| [mlx-serve #1938](https://github.com/ddalcu/mlx-serve/pull/1938) | 2× 256 GB M5 Ultra | Original | 32 | One request at a time |
| [oMLX #6626](https://github.com/jundot/omlx/pull/6626) | 256 GB M5 Ultra | Quantized (oQ4e) | 52–62 | 60 (2) |

- **PwnPeter:** the experts keep their released format, but the [launcher](https://github.com/PwnPeter/Mistral5-Flash-422B-GB10-TP1-TP4/blob/HEAD/ml5_spark/launch.py) converts the dense layers to 8 bits by default, on two systems as well as four. An option keeps them at 16 bits. The GPU clock was capped at 2,000 MHz.
- **JordiPosthumus:** from its [benchmark file](https://github.com/JordiPosthumus/spark-nemochonk/blob/HEAD/manifests/benchmarks/2026-12-29-0.1.0-tp3-triangle.json).
- **mlx-serve:** measured without speculative decoding. Our figures use it.

## Reading long prompts

Prompt tokens per second, original weights only. Lengths are approximate.

| Prompt | This project, 2× GB10 | Others |
|---|---:|---|
| 8K | 2,026 | 1,560–1,697 (mlx-serve, 2× M5 Ultra), 2,746 (cswenor, 4× Spark) |
| 32K | 2,042 | 2,627–2,641 at 37K (BKF-Gitty), 2,773 at 32K (cswenor), both 4× Spark |
| 120K | 2,027 at 128K | 2,132 (getrefined, 4× Spark) |
| 256K | 1,995 | 2,448 (BKF-Gitty, 4× Spark) |

PwnPeter, with 8-bit dense layers, reports 2,033 tok/s on two systems and 3,933 on four, both at 25K.

Our figures at all lengths are in the [R10 report](r10.md#reading-a-prompt).

## Where others do better

- **One user.** Four systems, or smaller weights, are faster.
- **Long prompts.** Four systems read faster at every length above. BKF-Gitty also reports 2,211 tok/s at 507K. We read about 1,570 at one million, and have no result in between.
- **Installation.** Most build on vLLM and load the released weights directly. This one needs its own weight files, and nobody else has installed it yet.
- **Repeated measurements.** BKF-Gitty reports ranges over six cold starts. Most of our speeds are single runs.
- **Task coverage.** getrefined scores 130 tool-call cases and 120 coding tasks. We have no comparable test.

## What this project adds

- All original weights **in memory on two** GB10 systems.
- A position-by-position comparison with the official engine on 2× B200, using the official engine's own variation as the yardstick.
- Published errors, including ones that affect the reported build.
