#!/usr/bin/env bash
# Prepare the front end on an ordinary x86-64 computer without a GPU. usage: setup_api.sh MODEL_DIR (with params.json and tekken.json)
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); M=${1:?usage: setup_api.sh MODEL_DIR}; O=$R/official; C=16916ca8d880553d3fa46e40715654c1b6d2f2c3
mkdir -p "$O/model_meta"
cp "$M/params.json" "$M/tekken.json" "$O/model_meta/"
[ -s "$M/consolidated.safetensors.index.json" ] && cp "$M/consolidated.safetensors.index.json" "$O/model_meta/"
if [ ! -d "$O/vllm/.git" ]; then git init -q "$O/vllm"; git -C "$O/vllm" remote add origin https://github.com/mistral/Mistral5-NemoChonk-Preview.git; fi
git -C "$O/vllm" fetch -q --depth 1 origin "$C"; git -C "$O/vllm" checkout -q "$C"
python3 -m venv "$O/venv"
"$O/venv/bin/pip" install -q --no-deps --extra-index-url https://download.pytorch.org/whl/cpu -r "$R/requirements-api.txt"
# The front end runs from the source tree. Some packages ask for vLLM's version, so leave a note of it.
d=$("$O/venv/bin/python" -c 'import site; print(site.getsitepackages()[0])')/vllm-0.0.0+cpu.dist-info
mkdir -p "$d"; printf 'Metadata-Version: 2.1\nName: vllm\nVersion: 0.0.0+cpu\n' > "$d/METADATA"
PYTHONPATH=$O/vllm VLLM_TARGET_DEVICE=cpu "$O/venv/bin/python" -c 'import vllm.entrypoints.cli.main' && echo 'front end ready'
