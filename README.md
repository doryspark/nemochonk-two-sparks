# NemoChonk Flash 422B on two GB10 systems, with the original weights

This project runs **Mistral 5 NemoChonk Flash 422B-A24B Preview** on two 128 GB GB10 desktops (the DGX Spark platform). The released weights are kept bit for bit: nothing is pruned and nothing is quantized further. We then compared it with Mistral's own vLLM fork on 2× B200, position by position.

> **Experimental.** The [complete engine source](r10/) is here, with build instructions. We built it from this repository and ran it on our two systems, with weight files we had prepared earlier. Nobody has yet installed it on other machines. [What has and has not been tested](#what-is-here-and-what-is-missing)

| | Result | Conditions |
|---|---|---|
| Agreement with 2× B200 | **98.02%** same first choice | 178,279 positions. The official engine agrees with itself 97.96–98.05% of the time |
| One user | **34 tok/s** | Six hard questions, answers of any length |
| 32 users, all busy | **253 tok/s** in total | First 33 minutes of an 80-question run, about 8 tok/s each |
| 32 users, whole run | **126 tok/s** in total | Same run from the first question to the last answer, 2 h 58 min |
| Reading a prompt | **about 2,000 tok/s** | 8K to 256K tokens, build g4. [All lengths](docs/r10.md#reading-a-prompt) |
| Longest prompt | **1.02 million tokens** | Read in 651 s, then 23 of 25 questions right. [Read the caveat](docs/r10-known-issues.md#the-million-token-result) |
| GSM8K | **97.65%** | 1,288 of 1,319. No official run for comparison |

**The output speeds above include two optional files missing from this repository** (`head_dirs.bin` and `draft_head.bin`). In a [separate short test](r10/README.md#two-optional-files-that-are-not-included) with 160 tokens per answer, generation without them was 20% slower for one user and 7% slower for 32 users. The slowdown for the longer answers above has not been measured.

**Apart from the prompt speed at 8K to 256K, the table above shows results from build g3.** Its successor g4 fixes eleven errors, three of them confirmed fixed on hardware and the rest only in simulation. g4 gave identical output on all 178,279 comparison positions and on the six hard questions, at the same single-user speed. The 32-user speeds, the million-token test and GSM8K have no completed g4 result.

**Not ready for many users.** Memory is very tight, and problems remain when it runs short. They are listed in [known issues](docs/r10-known-issues.md).

[Build and run](r10/README.md) · [Method and full results](docs/r10.md) · [Known issues](docs/r10-known-issues.md) · [Other projects](docs/comparison.md) · [Data](results/r10/) · [Version history](CHANGELOG.md) · [Source terms](NOTICE.md)

## How close is it to the official engine?

We ran Mistral's vLLM fork on 2× B200 and had it read 124 fixed texts three times. The two GB10 systems then read the same texts. The official engine does not give identical results on every pass either, so its distance from itself is the yardstick.

| | Same first choice | Approx. KL (top 40) | Expert overlap | All ten experts equal |
|---|---:|---:|---:|---:|
| **This engine vs official (token by token)** | **98.02%** | **0.0063** | **97.83%** | **80.40%** |
| Official: token by token vs whole-text pass | 97.96% | 0.0064 | 97.79% | 79.96% |
| Official: two whole-text passes, different batches | 98.04% | 0.0063 | 97.81% | 80.09% |

On these positions, moving to the two GB10 systems changes the next-token prediction about as much as running the official engine a different way.

**This is not bitwise equality, and it is not proof for every input.** Pictures (six) and 100K-token text (one) are thinly covered. There is no official data at 250K or 1M tokens. [Details](docs/r10.md#comparison-with-2-b200)

## Does it answer as well?

We cannot tell yet. On 80 hard questions it scored **83.8%**, against **88.8%** for the official engine. The 95% interval of the difference is −10.9 to +0.2 points, which is too wide to decide. One answer fell into a loop and ran to the length limit. [Details](docs/r10.md#answer-quality)

## How does it fit?

The original weights take 258.26 GB, and two systems have about 261 GB of physical memory for everything. The engine stores them losslessly in **221.79 GB** and checks all **77,432 tensor keys** by SHA-256 when it loads.

```mermaid
flowchart LR
    U[Client] --> F["Official vLLM front end<br/>on a separate computer, no GPU"]
    F --> A[GB10 system 1]
    A <-->|"RDMA, one 200 Gb/s cable"| B[GB10 system 2]
    A -.->|"when memory is short"| S1[(SSD)]
    B -.-> S2[(SSD)]
```

Both systems work on every layer together. Expert outputs are added as integers, so the order of addition, and therefore who else is using the engine, does not change an answer. [Engine design](docs/r10.md#engine-design)

## Compared with other projects

Projects that use four systems, or quantize the weights further, are **faster for one user**. The published native-weight setups we found use three or four systems. We did not find another public one that keeps the original weights on two, but our search was not exhaustive. [Comparison and sources](docs/comparison.md)

## What is here, and what is missing

| Part | State |
|---|---|
| [R10 engine](r10/) (build g4) | Complete source. Built from here, it loaded in 278 seconds and gave the same tokens as the accepted g4 build in all 46 comparison answers |
| [Front end](r10/README.md#4-start-the-front-end) | Installed from nothing and started. It uses Mistral's vLLM fork unchanged |
| [Lossless weight packer](packing/) | From R04. Its recorded output size equals that of the files R10 loads. This cleaned-up version has **not yet been run** on the full checkpoint |
| Two small helper files for speed | **Not included.** Without them, writing was [7% to 20% slower](r10/README.md#two-optional-files-that-are-not-included) in a short test |
| Installation by somebody else, start to finish | **Never tested** |
| [R04](engine_v4/) and [R05](engine_v5/) engines | For reference only. Much slower, and without the R10 fixes |

[Build and run R10](r10/README.md)

You can check the published tables and the older data without a GPU or the model:

```sh
python3 -B tools/r10_report.py
python3 -B -m unittest discover -s tests -v
```

The model is available from [Mistral on Hugging Face](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) under its own license. Development, testing and review relied heavily on AI models. This is an independent project, not affiliated with Mistral AI or NVIDIA.
