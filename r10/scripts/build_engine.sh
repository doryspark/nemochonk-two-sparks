#!/usr/bin/env bash
# Build the engine. Run this on each GB10 system, with no engine loaded.
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); B=$R/build; NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}; LIB=${LLG_LIB:-$R/lib/libnc422_llg.a}
[ -s "$LIB" ] || { echo "missing $LIB: run scripts/build_rules.sh first" >&2; exit 1; }
free=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
[ "$free" -ge 8192 ] || { echo "only $free MiB of memory available: stop the engine before building" >&2; exit 1; }
mkdir -p "$B"; cd "$R/src"
F="-O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a --use_fast_math -w -Xcompiler -fopenmp -Iengine -Ishared"
# canon.cu must not merge multiplication and addition: its order of operations is part of the result
"$NVCC" $F --fmad=false -c engine/canon.cu -o "$B/canon.o" & p1=$!
"$NVCC" $F -c engine/kernels_v4_v62.cu -o "$B/kernels.o" & p2=$!
"$NVCC" $F -DNC422_MAX_CHUNK=1024 -c engine/nc422_r10.cu -o "$B/main.o" & p3=$!
wait $p1; wait $p2; wait $p3
"$NVCC" "$B/canon.o" "$B/kernels.o" "$B/main.o" -Xcompiler -fopenmp -o "$B/nc422_r10" \
  -lcublas -libverbs -lcrypto -lpthread -lzstd "$LIB" -ldl -lm -l:liburing.a
sha256sum "$B/nc422_r10"
