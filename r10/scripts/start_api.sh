#!/usr/bin/env bash
# Start the front end. It listens on 127.0.0.1 only. usage: start_api.sh [vllm serve options]
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
[ -f "$R/scripts/cluster.env" ] && { set -a; . "$R/scripts/cluster.env"; set +a; }
export PYTHONPATH=$R/official/vllm
exec "$R/official/venv/bin/python" -B "$R/src/api/official/server.py" "$@"
