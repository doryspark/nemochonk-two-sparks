# R10 engine

Source of build **g4**, with instructions for building and starting it.

> **What has been tested.** The engine compiles on both of our systems from a new folder. Its 355 GPU functions have exactly the same instructions as the g4 build we tested. The CPU code differs only in two neighbouring instructions that swapped places without a change in effect. The front end was installed from nothing.
>
> We then followed steps 2 to 4 below on our own two systems. The model loaded in 278 seconds with all 77,432 tensor keys checked. All 46 comparison answers had the same tokens as those of the accepted g4 build. Text, JSON, tool and picture requests worked.
>
> **What has not.** Nobody has installed the whole system on other machines. That run used weight files we had prepared earlier: the weight packer (step 1) has not been run on the full checkpoint in this form. The long tests for stability and quality were not repeated with this build. Expect to solve some problems yourself.

Read the [known issues](../docs/r10-known-issues.md) first.

## Requirements

| Part | Tested with |
|---|---|
| Two GB10 systems, 128 GB each | OEM units of the DGX Spark platform, driver 580.178.04 |
| Direct link | One 200 Gb/s cable, RoCE v2, a fixed address on each side |
| Build tools on both | CUDA 13.0.3, g++ 13.3, cuBLAS, and the development files of libibverbs, OpenSSL, zstd and liburing |
| Locked memory on both | `ulimit -l` must print `unlimited` |
| Disk on each | 112 GB for the weights. Up to 200 GB more for stored conversations |
| Front-end computer | x86-64, Ubuntu 24.04, Python 3.12, no GPU, 6 GB of free memory |
| To build the rule library | Rust, on any computer |

The engine has no authentication. **Keep the link between the systems private.** The engine port and the front end listen on the local machine only.

## 1. Prepare the weights

Follow sections 2 and 3 of the [R04 setup guide](../docs/setup.md#2-prepare-the-two-shards-offline). They produce `weights.bin` and `plan.bin` for each system. The engine accepts only the plan files whose digests are listed there, and it checks all 77,432 tensor keys while loading.

## 2. Build

Copy this `r10` directory to both systems. Then build the library for output rules, on any computer with Rust:

```sh
scripts/build_rules.sh aarch64-unknown-linux-gnu
```

Copy `lib/libnc422_llg.a` to `r10/lib` on both systems. On **each** of them, with no engine loaded:

```sh
python3 scripts/make_table.py /path/to/tekken.json lib/tekken_llg.bin
scripts/build_engine.sh
```

Building took about 35 seconds. The digest of the program changes with every build because the compiler puts random names into it.

## 3. Start the engine

On each system, copy `scripts/cluster.example.env` to `scripts/cluster.env` and fill it in. `SHARD_DIR` is the directory with this system's `weights.bin` and `plan.bin`. Then start both halves within a few seconds:

```sh
scripts/start_node.sh 1     # on system 1
scripts/start_node.sh 2     # on system 2
```

Loading takes about five minutes. **Do not run other large programs on these systems**, because very little memory is left. `RESTART=1` in front of the command makes a half start again after it stops, at most three times an hour.

## 4. Start the front end

On the third computer, set up a password-free SSH login to system 1 and name it in `scripts/cluster.env`. Then:

```sh
scripts/setup_api.sh /path/to/model     # needs params.json and tekken.json
scripts/start_api.sh
```

It downloads about 3 GB, including Mistral's vLLM fork at the tested commit. `cluster.env` needs only the front-end part here.

```sh
curl http://127.0.0.1:8422/health              # 200: ready, 503: no engine
curl http://127.0.0.1:8422/nc422/status        # checked keys, mode, free space, waiting requests
```

The endpoints are those of vLLM: `/v1/chat/completions`, `/v1/completions`, `/v1/messages` and `/v1/responses`. Send Mistral's recommended `min_p` of 0.005 yourself.

## Settings

| Variable | Default | Effect |
|---|---|---|
| `NC422_MODE` | `precise` | `official` rounds more like the official engine. It is an approximation |
| `NC422_PARK_GB` | 200 | SSD space for conversations that give way, per system. 0 turns it off |
| `NC422_MAX_CONCURRENT` | 32 | Requests at the same time |

## Two optional files that are not included

The published speeds used two small helper files made from the model and recorded text. They affect **speed only**, since every draft and every choice is still decided by the full weights.

| File in `lib/` | Without it |
|---|---|
| `head_dirs.bin` | The output layer is computed completely |
| `draft_head.bin` | Drafts use the complete output layer |

**Expect lower speeds than in the report without them.** We measured both cases with this build, and the answers in the comparison above were made without the files:

| Users | Without, tok/s | With, tok/s | Difference |
|---:|---:|---:|---:|
| 1 | 29.3 | 36.7 | -20% |
| 4 | 82.1 | 97.2 | -16% |
| 16 | 185.4 | 200.0 | -7% |
| 32 | 257.7 | 276.7 | -7% |

This was one short run of each: 160 tokens per answer, sent directly to the engine, temperature 1. Do not compare these numbers with the speed table in the report, which used longer answers through the front end.

The formats are described in `nc422_r10.cu`, in `head_dirs` and `init_draft_head`.

## Test without a GPU

This runs the engine's real scheduling code in a simulation. The second command also puts 17 old errors back one at a time and checks that each is found. It takes a few minutes.

```sh
python3 -B tests/sched_sim.py
python3 -B tests/sched_sim.py --spoil all
```

## Code map

| Location | Contents |
|---|---|
| `src/engine/nc422_r10.cu` | Engine: loading, scheduling, generation |
| `src/engine/canon*` | Calculation with a fixed order, so that other users do not change an answer |
| `src/engine/r10_*.inc` | SSD storage, very long contexts and pictures |
| `src/shared/rdma_link.hpp` | Connection between the two systems |
| `src/api/official/` | Connects the official vLLM front end to the engine |
| `lib/llg_c_src/` | C interface to llguidance |
