#!/usr/bin/env bash
# Start or stop this system's half of the engine as a systemd user service.
# usage: start_node.sh 1|2 [stop]     Start both halves within a few seconds of each other. Loading takes about five minutes.
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); n=${1:-}; [[ $n = 1 || $n = 2 ]] || { echo 'usage: start_node.sh 1|2 [stop]' >&2; exit 2; }
U=nc422-node$n.service
if [ "${2:-}" = stop ]; then systemctl --user stop "$U"; exit; fi
set -a; . "$R/scripts/cluster.env"; set +a
: "${SPARK1_IP:?}" "${RDMA_DEVICE:?}" "${RDMA_DEVICE2:?}" "${SHARD_DIR:?}"
[ "$(ulimit -l)" = unlimited ] || { echo 'the limit for locked memory (ulimit -l) must be unlimited' >&2; exit 1; }
for f in "$R/build/nc422_r10" "$SHARD_DIR/plan.bin" "$SHARD_DIR/weights.bin" "$R/lib/tekken_llg.bin"; do [ -s "$f" ] || { echo "missing $f" >&2; exit 1; }; done
mkdir -p "$R/logs" "$R/park"; opt=()
# Optional helper files that only change speed (see r10/README.md)
[ -s "$R/lib/head_dirs.bin" ] && opt+=(-E "NC422_HEAD_DIRS=$R/lib/head_dirs.bin")
[ -s "$R/lib/draft_head.bin" ] && opt+=(-E "NC422_DRAFT_HEAD=$R/lib/draft_head.bin")
[ -n "${NC422_MODE:-}" ] && opt+=(-E "NC422_MODE=$NC422_MODE")
[ -n "${NC422_GID:-}" ] && opt+=(-E "NC422_GID=$NC422_GID")
[ "${RESTART:-0}" = 1 ] && opt+=(-p Restart=always -p RestartSec=10 -p StartLimitIntervalSec=3600 -p StartLimitBurst=3)
systemctl --user reset-failed "$U" 2>/dev/null || true
systemd-run --user --unit="$U" -p MemorySwapMax=0 -p LimitCORE=0 -p NotifyAccess=main \
  -p WatchdogSec=60 -p WatchdogSignal=SIGKILL -p TimeoutStopSec=30 \
  -p StandardOutput=append:"$R/logs/node$n.log" -p StandardError=append:"$R/logs/node$n.log" \
  -E NC422_RDMA_DEVICE="$RDMA_DEVICE" -E NC422_RDMA_DEVICE2="$RDMA_DEVICE2" \
  -E NC422_GRAMMAR_TABLE="$R/lib/tekken_llg.bin" -E NC422_PARK_DIR="$R/park" -E NC422_PARK_GB="${NC422_PARK_GB:-200}" "${opt[@]}" \
  "$R/build/nc422_r10" --node "$n" --plan "$SHARD_DIR/plan.bin" --shard "$SHARD_DIR/weights.bin" --spark1 "$SPARK1_IP" \
  --kv-mode sharded --interleave-long --interleave-decode-steps 8
echo "started; follow $R/logs/node$n.log"
