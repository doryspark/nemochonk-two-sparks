# R04 · Build and run

This is an experimental, revision-specific two-node runtime. Start with the [CPU checks](r05-overview.md#inspect-the-evidence-in-a-minute). Read [known limits](limitations.md) before reserving hardware.

## Hardware and software

- Two dedicated GB10 systems with approximately 130.59 GB physical memory each and a direct ConnectX-7 RoCE v2 link. The original run used CUDA 13 and `sm_121a`.
- Linux, CUDA toolkit including NVRTC and cuBLAS, a C++17 compiler with OpenMP, libibverbs, OpenSSL and zstd development libraries.
- Python 3.11+ with a GB10-compatible CUDA build of PyTorch and NumPy for preparing shards. The API host uses the packages in [requirements.txt](../requirements.txt).
- A local copy of the [pinned model revision](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/9f04c09b0444936bcae65aff4709310582a5650a), obtained separately under the upstream terms. Preserve the original names of the 13 consolidated files. Use the matching `params.json` and `tekken.json`.

Only use the engine on an isolated, trusted link. The peer protocol is unauthenticated. The two web services default to loopback. Use trusted local input and keep the UI database private.

## 1. Build the engine on both nodes

Run commands from the repository root.

```sh
make check
make engine
```

Node 1 needs a verified SSH alias on the API host. The two engine processes communicate directly. TCP port 19422 handles peer setup and control. The local inference endpoint uses loopback port 18422.

## 2. Prepare the two shards offline

The builder reads the original checkpoint from a directory you supply. Each invocation verifies all 13 source files. The same input can be used for both invocations, run sequentially. Allow space for the originals, 221.79 GB of outputs and at least 16 GiB of free reserve. You may place the outputs on separate volumes. Do this before starting inference.

Set `NC422_MODEL` to the source directory and `SHARD_ROOT` to an existing output parent. The individual node directories must be new. Keep all three outside Git.

```sh
make packer
python3 packing/build.py 1 --model "$NC422_MODEL" --out "$SHARD_ROOT/node1"
python3 packing/build.py 2 --model "$NC422_MODEL" --out "$SHARD_ROOT/node2"
```

The wrapper uses the earlier encoding kernels, checks each batch after decoding and compares the final byte count and SHA-256 to the original packed artifact. It writes `index.json` last. A partial file cannot be resumed by this wrapper. Do not use a failed run. The release wrapper has not yet been exercised on the full checkpoint.

## 3. Generate plans

For each node, make its corresponding directory available locally. Supply the original model configuration alongside the repository's tensor tables. Generated data and model files are ignored by Git.

```sh
cp "$NC422_MODEL/params.json" meta/params.json
# Set NODE to 1 or 2 on the corresponding host.
python3 engine_v4/prep_plan_v4.py "$NODE" meta "$SHARD_ROOT/node$NODE" "$SHARD_ROOT/node$NODE/plan.bin"
```

Compare the generated plans with these digests when using the pinned artifacts.

| Node | Plan SHA-256 |
|---|---|
| 1 | `434d08d3f296642180f5fc6f11cbb3e52cd46ad97a9e766ebcf595042b80287a` |
| 2 | `0e9ccd6db46e5c1aca58fd16dc7d0bb82c9af4cdb140edc5c283f5aab33048ae` |

## 4. Start the engine

Verify available memory, locked-memory limits and RDMA configuration on both systems first. Use a dedicated cgroup with swap disabled for the model processes. The original service used `MemorySwapMax=0`. The binary checks process swap and low system memory but does not configure the cgroup.

Set `NODE`, `SHARD_ROOT`, `NODE1_IPV4` (the direct-link address of node 1) and `NC422_RDMA_DEVICE` (the local verbs device) on each machine. Set `NC422_GID` to the appropriate GID index on port 1. It defaults to 3. Start node 1 first, then node 2.

```sh
export NC422_RDMA_DEVICE NC422_GID
./build/nc422 --node "$NODE" --spark1 "$NODE1_IPV4" \
  --plan "$SHARD_ROOT/node$NODE/plan.bin" \
  --shard "$SHARD_ROOT/node$NODE/weights.bin"
```

Check the startup output on both nodes for transport, key counts, swap and available memory. Confirm all 77,432 keys across the pair. The original startup took about 332 seconds.

## 5. API and optional UI

On the controller, configure a trusted SSH alias named `spark-1`, or export `NC422_SSH_1` with another alias. The bridge uses batch-mode SSH with host-key checking. Node 1 needs Python 3 and a writable shared-memory directory. No SSH material belongs in the repository.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
cp "$NC422_MODEL/tekken.json" meta/tekken.json
python api/server_v4.py
```

In another shell on the controller, use the loopback API.

```sh
curl -fsS http://127.0.0.1:8422/health
curl -fsS http://127.0.0.1:8422/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"NemoChonk-Flash-422B-A24B-Preview","temperature":0,"reasoning_effort":"low","max_tokens":128,"messages":[{"role":"user","content":"Sort 83, 37 and 62 in ascending order."}]}'
```

Run `python3 chat_ui/server.py` and visit <http://127.0.0.1:8423/> for the optional UI. It saves chat history to SQLite. Set `NC422_UI_DB` to a private writable path to change the default.

## 6. Benchmark

Only benchmark on an idle system. Use the API environment on the controller. The generation and retrieval scripts contact the engine over SSH directly. The API checks use HTTP.

```sh
python bench/bench_v4.py status
python bench/bench_v4.py
python bench/test_api_v4.py
python bench/bench_niah.py 32
```

Logs are written under the ignored `logs/` directory. Inspect the final answer separately from the benchmark's substring test. A code in a reasoning trace alone is insufficient. Larger retrieval tests can take over an hour. The translated prompts differ from the original benchmark, so compare new runs with their own paired controls.
